"""CPU-only checks for case joins, token choices and report denominators."""
import unittest
from io import BytesIO
from itertools import product
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from scripts.summarize_paper import mask_results, probe_summary
from scripts.verify_archive import checked_responses, unpack, verify_release


class ArchiveTests(unittest.TestCase):
    def test_full_release(self):
        summary = verify_release()
        self.assertEqual(summary["checkpoints"]["45-250"]["shared_exact_boundaries"], 5834)
        self.assertEqual(summary["checkpoints"]["46-250"]["shared_exact_boundaries"], 5714)
        self.assertEqual(summary["blog"]["3B"]["pieces"], ["881", "743", "88"])
        self.assertEqual(summary["stress"]["stress42-1B-digit"]["7"]["exact"], 1867)
        self.assertEqual(summary["last_token_control"]["3B"], {"prompts": 174, "stops": 172})
        self.assertEqual(summary["mask_by_width"]["3B"]["7"]["earlier_zeros_masked"],
                         {"000": 15, "0": 83, "stop": 0, "other": 0})

    def test_reject_unexpected_or_incomplete_archive(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("../outside", "1B-original/responses.jsonl"):
                with tarfile.open(root / "test.tar.xz", "w:xz") as archive:
                    entry = tarfile.TarInfo(name)
                    entry.size = 2
                    archive.addfile(entry, BytesIO(b"{}"))
                with self.assertRaises(ValueError):
                    unpack(root / "test.tar.xz", root / "runs")
                self.assertFalse((root / "outside").exists())

    def test_mask_tracks_single_zeros_and_net_stops(self):
        rows = [{"id": i, "tail": "zero", "access": access, "top": token}
                for i, pair in enumerate([(931, 15), (128009, 15), (931, 128009), (931, 931)])
                for access, token in zip(("all", "earlier_zeros_masked"), pair)]
        summary = mask_results(rows[::-1], {0, 1, 2, 3}, [128009])
        self.assertEqual(summary["mask_outcomes"]["earlier_zeros_masked"],
                         {"000": 1, "0": 2, "stop": 1, "other": 0})
        self.assertEqual(summary["mask_transitions"]["000"]["0"], 1)
        self.assertEqual(summary["mask_transitions"]["stop"]["0"], 1)
        with self.assertRaises(ValueError):
            mask_results(rows + rows[:1], {0, 1, 2, 3}, [128009])

    def test_reject_duplicate_or_missing_probe(self):
        rows = [{"id": name, "n_zeros": n, "top": 931, "zero_margin": 1}
                for name, n in product(["loop", "twin"], [0, 1])]
        cohorts = {"loop": {"loop"}, "twin": {"twin"}}
        for invalid in [rows[:-1], rows[:-1] + rows[:1], rows + rows[:1]]:
            with self.assertRaises(ValueError):
                probe_summary(invalid, cohorts, ("n_zeros",), [(0,), (1,)])

    def test_reject_changed_boundary_and_wrong_prompt(self):
        case = {"id": "a", "answer": "1234"}
        row = {**case, "ids": [123, 4, 56, 128009], "pieces": ["123", "4", "56"],
               "raw": "123456", "stop_id": 128009, "capped": False, "exact": False,
               "leading_digit_run": 6, "aligned_prefix_reached": True,
               "continued_after_answer": True, "within_token_overshoot": False}
        checked_responses([row], [case], {})
        for changed in [{"id": "b"}, {"continued_after_answer": False}, {"stop_id": None},
                        {"pieces": ["123", "456"]}]:
            with self.assertRaises(ValueError):
                checked_responses([{**row, **changed}], [case], {})


if __name__ == "__main__":
    unittest.main()
