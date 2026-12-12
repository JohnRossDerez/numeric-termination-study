"""Regression checks using only archived token IDs and the Python standard library."""

import json
import tarfile
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from numeric_stop.artifacts import ROOT
from numeric_stop.data import load_cases
from numeric_stop.width import matched_cases, original_loops
from scripts import resume_3b
from scripts.verify_extension import contrast, load, mechanism_result, pieces, summarize, width_result

SOURCE = ROOT / "evidence/extension"


class ExtensionTests(unittest.TestCase):
    def test_design(self):
        used = {
            c.group
            for sample in ("original", "fresh")
            for c in load_cases(ROOT / f"data/{sample}.jsonl")
        }
        self.assertEqual(len(used), 4500)
        for replication, n, widths in [(False, 1000, [6, 7, 8]), (True, 500, [6, 7, 8, 9])]:
            cases = matched_cases(replication)
            self.assertEqual(len({c.id for c in cases}), n * 2 * len(widths))
            groups = {c.group for c in cases}
            self.assertEqual(len(groups), n)
            self.assertFalse(used & groups)
            used.update(groups)
            step = 2 * len(widths)
            for i in range(0, len(cases), step):
                block = cases[i : i + step]
                self.assertEqual([len(c.answer) for c in block], widths * 2)
                payloads = [c.question.split()[6].rstrip(".") for c in block]
                self.assertEqual(len(set(payloads)), 2)
                self.assertEqual(Counter(payloads[0]), Counter(payloads[-1]))
                self.assertEqual(payloads[0][:9], payloads[-1][:9])
                self.assertTrue(
                    all(p.startswith(c.answer) for p, c in zip(payloads, block, strict=True))
                )

    def test_release(self):
        stats = summarize(SOURCE)
        self.assertEqual(stats, json.loads((SOURCE / "summary.json").read_bytes()))
        primary = stats["width-1B-frozen"]["stats"]
        self.assertEqual([primary[w]["loop"] for w in "678"], [5, 56, 276])
        self.assertEqual(primary["7-6"]["interval_95"], [0.0185, 0.033])
        self.assertEqual(primary["7-6"]["joint_entry"], [271, 5, 38])
        self.assertEqual(sum(primary[w]["choice_mismatches"] for w in "678"), 25)
        repl = stats["replication-1B-frozen"]["stats"]
        self.assertEqual(repl["9-8"]["loop_to_no_entry"], 40)
        self.assertEqual(repl["9"]["forced_three"]["stop"], 0)
        probes = stats["mechanism-1B-frozen"]["stats"]
        self.assertEqual(
            probes["forty_triples_paired"], {"both": 25, "full_only": 74, "masked_only": 1, "neither": 5}
        )
        self.assertEqual(probes["masked"]["rollout"]["one_triple_then_stop"], 61)
        for arm in ("full", "masked"):
            self.assertEqual(probes[arm]["swap"]["adopted"], 0)
            self.assertEqual(probes[arm]["swap"]["discordant"], 13)
            self.assertEqual(probes[arm]["rollout"]["first_changed"], 0)

    def test_reject_unpaired_or_incomplete_data(self):
        info, rows = load(SOURCE / "width-1B-frozen")
        for invalid in (rows[1:], rows[:1] * 2, rows[:-1]):
            with self.assertRaises(ValueError):
                width_result(invalid, info["pieces"], False, False)
        a = {"group": "a", "tail": "periodic", "loop": False}
        with self.assertRaises(ValueError):
            contrast([(a, a), (a, a)])
        with self.assertRaises(ValueError):
            contrast([(a, dict(a, group="b"))])
        info, rows = load(SOURCE / "mechanism-1B-frozen")
        for invalid in (
            rows + rows[:1],
            rows[:-1],
            [r for r in rows if r["condition"] != "masked_random_0"],
        ):
            with self.assertRaises(ValueError):
                mechanism_result(invalid, info["pieces"])

    def test_reject_bad_stops_and_caps(self):
        vocab = {"931": "000"}
        for invalid in ([], [931], [128009, 931], [931] * 41, [931] * 40 + [128009]):
            with self.assertRaises(ValueError):
                pieces({"id": "a", "ids": invalid}, vocab, 40)
        self.assertEqual(pieces({"id": "a", "ids": [931] * 40}, vocab, 40), ["000"] * 40)
        self.assertEqual(pieces({"id": "a", "ids": [128009]}, vocab, 40), [])

    def test_compare_archived_and_new_mask_by_id(self):
        with tarfile.open(ROOT / "evidence/archive/records.tar.xz", "r|xz") as archive:
            entry = next(m for m in archive if m.name == "1B-replay/ablation.jsonl")
            old = [json.loads(line) for line in archive.extractfile(entry)]
        historical = {
            r["id"]: r["top"]
            for r in old
            if r["tail"] == "zero" and r["access"] == "earlier_zeros_masked"
        }
        _, rows = load(SOURCE / "mechanism-1B-frozen")
        current = {r["id"]: r["top"] for r in rows if r["condition"] == "masked"}
        changes = Counter(
            (historical[c.id], current[c.id])
            for c in original_loops()
            if historical[c.id] != current[c.id]
        )
        self.assertEqual(changes, {(931, 128009): 3, (128009, 931): 2})

    def test_resume_skips_completed_stages(self):
        # No downloads or model execution. Exercise stage selection with simulated receipts.
        with (
            TemporaryDirectory() as temp,
            patch.object(resume_3b, "weights") as fetch,
            patch.object(resume_3b.subprocess, "run") as launch,
            patch.object(
                resume_3b,
                "load",
                return_value=(
                    {"batch_size": 4, "pieces": {}, "sha256": "test", "identity": "model"},
                    [],
                ),
            ),
            patch.object(resume_3b, "width_result", return_value={}),
            patch.object(resume_3b, "mechanism_result", return_value={}),
            patch("builtins.print"),
            patch("sys.argv", ["resume_3b", "--out", temp]),
        ):
            (Path(temp) / "mechanism-3B-frozen").mkdir()
            resume_3b.main()
            fetch.assert_called_once_with(False)
            self.assertEqual(launch.call_count, 2)
            self.assertIn("width", launch.call_args.args[0])
            (Path(temp) / "width-3B-frozen").mkdir()
            fetch.reset_mock()
            launch.reset_mock()
            resume_3b.main()
            fetch.assert_not_called()
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
