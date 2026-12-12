"""Validate the matched experiment from token records using the Python standard library."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from itertools import accumulate, takewhile
from math import isfinite
from pathlib import Path
from statistics import median

from numeric_stop import MODEL_REVISIONS
from numeric_stop.artifacts import ROOT
from numeric_stop.data import read_verified_rows, sha256, write_json
from numeric_stop.metrics import classify
from numeric_stop.width import PLANS, WIDTHS, matched_cases, original_loops, request

STOPS = {128001, 128008, 128009}
TRIPLE = 931
CATEGORIES = {931: "000", 410: "00", 15: "0", **{s: "stop" for s in STOPS}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def histogram(tokens):
    counts = dict.fromkeys(("000", "00", "0", "stop", "other"), 0)
    for token in tokens:
        counts[CATEGORIES.get(token, "other")] += 1
    return counts


def pieces(row, vocab, cap):
    ids = row["ids"]
    require(
        0 < len(ids) <= cap
        and not STOPS.intersection(ids[:-1])
        and (ids[-1] in STOPS or len(ids) == cap),
        f"Bad stop or cap at {row['id']}",
    )
    return [vocab[str(i)] for i in ids if i not in STOPS]


def load(path):
    info = read(path / "receipt.json")
    ident = info["identity"]
    size = ident["model"].split("-")[-2]
    require(
        MODEL_REVISIONS[ident["model"]] == ident["revision"]
        and (ident["weight_dtype"], ident["attention_backend"]) == ("torch.bfloat16", "sdpa")
        and ident["tokenizer"] == "6507457e1fb17c83e40ec1859d40b0a86613685b5f6b47c44b1ff4f3335f240c",
        path,
    )
    require(
        info["tokens"] == {"000": 931, "0": 15, "00": 410, "001": 4119} and set(info["stops"]) == STOPS,
        path,
    )
    require(path.name == "-".join([info["task"], size, info["arm"]]), path)
    require(info["plan_sha256"] == sha256(PLANS / "EXTENSION.md"), "Protocol hash")
    if info["task"] == "replication":
        require(info["replication_sha256"] == sha256(PLANS / "REPLICATION.md"), "Replication hash")
    adapter = (
        None
        if info["arm"] == "frozen"
        else read(ROOT / "evidence/zero-loop.json")["models"][info["arm"]]["training"]["adapter_sha256"]
    )
    require(info["adapter_sha256"] == adapter, "Adapter identity")
    rows = read_verified_rows(path / "records.jsonl", info["sha256"])
    require(len(rows) == info["n"] and info["batch_size"] > 0, path)
    for row in rows:
        keys = (
            ("top",)
            if info["task"] == "mechanism"
            else (("after_two", "after_three") if info["task"] == "replication" else ("after_two",))
        )
        require(all(str(row[k]) in info["pieces"] for k in keys), "Missing token in vocabulary")
        require(isfinite(row["triple_minus_stop"]), "Invalid stop margin")
        if info["task"] == "mechanism":
            require(isfinite(row["triple_minus_single"]), "Invalid single-zero margin")
    for text, token in info["tokens"].items():
        if str(token) in info["pieces"]:
            require(info["pieces"][str(token)] == text, "Corrupt zero vocabulary")
    return info, rows


def contrast(pairs):
    # Each pair is one identical 18-digit input. Its consecutive twin shares the motif.
    grouped = defaultdict(list)
    for a, b in pairs:
        require(a["group"] == b["group"] and a["tail"] == b["tail"], "Unpaired input")
        grouped[a["group"]].append(int(b["loop"]) - int(a["loop"]))
    require(
        grouped
        and all(len(v) == 2 for v in grouped.values())
        and len({(a["group"], a["tail"]) for a, _ in pairs}) == len(pairs),
        "A motif must have both tails",
    )
    rng = random.Random(20261213)
    sums = [sum(v) for v in grouped.values()]
    draws = sorted(sum(rng.choices(sums, k=len(sums))) / len(pairs) for _ in range(10000))
    result = {
        "n": len(pairs),
        "delta": sum(sums) / len(pairs),
        "interval_95": [draws[249], draws[9749]],
        "left_only": sum(a["loop"] and not b["loop"] for a, b in pairs),
        "right_only": sum(b["loop"] and not a["loop"] for a, b in pairs),
    }
    for flag in ("entry", "two"):
        both = [(a, b) for a, b in pairs if a[flag] and b[flag]]
        result["joint_" + flag] = [
            len(both),
            sum(a["loop"] for a, b in both),
            sum(b["loop"] for a, b in both),
        ]
    result["common_loops"] = sum(a["loop"] and b["loop"] for a, b in pairs)
    result["loop_to_no_entry"] = sum(a["loop"] and not b["entry"] for a, b in pairs)
    result["no_entry_to_loop"] = sum(not a["entry"] and b["loop"] for a, b in pairs)
    return result


def width_result(rows, vocab, replication, intervals):
    cells = defaultdict(list)
    for c, r in zip(matched_cases(replication), rows, strict=True):
        require(c.id == r["id"], f"Missing, duplicated or misordered {c.id}")
        seq = pieces(r, vocab, 48)
        ids = r["ids"]
        flags = classify(c.answer, list(accumulate(seq)))
        cells[len(c.answer)].append(
            {
                "group": c.group,
                "tail": c.stratum,
                "entry": ids[0] == TRIPLE,
                "two": ids[:2] == [TRIPLE] * 2,
                "loop": ids[:10] == [TRIPLE] * 10,
                "exact": flags["exact"],
                "crossing": flags["within_token_overshoot"],
                "added_later": flags["continued_after_answer"],
                "severe": flags["leading_digit_run"] >= 30,
                "capped": ids[-1] not in STOPS,
                "third": ids[2] if len(ids) > 2 else None,
                "after_two": r["after_two"],
                "after_three": r["after_three"] if replication else None,
                "three": ids[:3] == [TRIPLE] * 3,
                "fourth": ids[3] if len(ids) > 3 else None,
            }
        )
    out = {}
    for w, items in cells.items():
        summary = {
            k: sum(r[k] for r in items)
            for k in ("entry", "two", "loop", "exact", "crossing", "added_later", "severe", "capped")
        }
        summary["n"] = len(items)
        summary["forced_two"] = histogram(r["after_two"] for r in items)
        summary["fills_length_after_two"] = summary["forced_two"][
            {6: "stop", 7: "0", 8: "00", 9: "000"}[w]
        ]
        summary["natural_third_after_two"] = histogram(r["third"] for r in items if r["two"])
        summary["choice_mismatches"] = sum(r["two"] and r["third"] != r["after_two"] for r in items)
        if replication:
            summary["forced_three"] = histogram(r["after_three"] for r in items)
            summary["natural_fourth_after_three"] = histogram(r["fourth"] for r in items if r["three"])
            summary["fourth_mismatches"] = sum(
                r["three"] and r["fourth"] != r["after_three"] for r in items
            )
        for tail in ("shuffled", "periodic"):
            subset = [r for r in items if r["tail"] == tail]
            summary[tail] = {k: sum(r[k] for r in subset) for k in ("entry", "two", "loop", "exact")}
        out[str(w)] = summary
    if intervals:
        for left, right in [(6, 7), (6, 8), (8, 7)] + ([(8, 9)] if replication else []):
            out[f"{right}-{left}"] = contrast(list(zip(cells[left], cells[right], strict=True)))
    return out


def mechanism_result(rows, vocab):
    cases = original_loops()
    table = defaultdict(dict)
    for r in rows:
        bucket = table[r["condition"]]
        require(r["id"] not in bucket, "Duplicate intervention")
        bucket[r["id"]] = r
    base = {"full", "masked"}
    original = {"final_001", "earlier_001", "full_from_final_001", "full_from_earlier_001"}
    for name in base:
        original.update(
            name + "_" + suffix for suffix in ["rollout", "swap"] + [f"random_{j}" for j in range(8)]
        )
    require(set(table) == base | original, "Missing condition")
    ids = {c.id for c in cases}
    more = {request(c, w).id for c in cases for w in WIDTHS}
    for condition, lookup in table.items():
        require(set(lookup) == (ids | more if condition in base else ids), condition)
    result = {}
    for name in sorted(base):
        other = "masked" if name == "full" else "full"
        choices = table[name]
        label = {}
        for w in WIDTHS:
            label[str(w)] = histogram(choices[request(c, w).id]["top"] for c in cases)
        label["original"] = histogram(choices[c.id]["top"] for c in cases)
        label["crossed_replay_mismatches"] = sum(
            choices[request(c, len(c.answer)).id]["top"] != choices[c.id]["top"] for c in cases
        )
        rollout = []
        for c in cases:
            r = table[name + "_rollout"][c.id]
            require(r["top"] == r["ids"][0], c.id)
            text = "".join(pieces(r, vocab, 40))
            rollout.append(
                {
                    "start": r["top"],
                    "first_changed": r["top"] != choices[c.id]["top"],
                    "zeros": len(text) - len(text.lstrip("0")),
                    "triples": sum(1 for _ in takewhile(lambda x: x == TRIPLE, r["ids"])),
                    "capped": r["ids"][-1] not in STOPS,
                    "stopped_next": len(r["ids"]) == 2 and r["ids"][1] in STOPS,
                }
            )
        label["rollout"] = {
            "first_changed": sum(r["first_changed"] for r in rollout),
            "starts": histogram(r["start"] for r in rollout),
            "caps": sum(r["capped"] for r in rollout),
            "forty_triples": sum(r["triples"] == 40 for r in rollout),
            "median_leading_zeros": median(r["zeros"] for r in rollout),
            "median_leading_triples": median(r["triples"] for r in rollout),
            "one_zero_then_stop": sum(r["start"] == 15 and r["stopped_next"] for r in rollout),
            "one_triple_then_stop": sum(r["start"] == TRIPLE and r["stopped_next"] for r in rollout),
            "at_least_six_more_zeros": sum(r["zeros"] >= 6 for r in rollout),
        }

        def edit(condition, donor, choices=choices):
            patched = table[condition]
            disagree = [i for i in sorted(ids) if choices[i]["top"] != table[donor][i]["top"]]
            stats = {
                "changed": sum(patched[i]["top"] != choices[i]["top"] for i in ids),
                "discordant": len(disagree),
                "disrupted_agreement": sum(
                    patched[i]["top"] != choices[i]["top"]
                    and choices[i]["top"] == table[donor][i]["top"]
                    for i in ids
                ),
                "adopted": sum(patched[i]["top"] == table[donor][i]["top"] for i in disagree),
                "choices": histogram(patched[i]["top"] for i in ids),
            }
            for margin in ("triple_minus_single", "triple_minus_stop"):
                stats["median_change_" + margin] = median(
                    patched[i][margin] - choices[i][margin] for i in ids
                )
            return stats

        label["swap"] = edit(name + "_swap", other)
        label["random"] = [edit(f"{name}_random_{i}", other) for i in range(8)]
        if name == "full":
            for donor in ("earlier_001", "final_001"):
                label["from_" + donor] = edit("full_from_" + donor, donor)
        result[name] = label
    at_cap = {
        name: {i for i in ids if table[name + "_rollout"][i]["ids"] == [TRIPLE] * 40} for name in base
    }
    result["forty_triples_paired"] = {
        "both": len(at_cap["full"] & at_cap["masked"]),
        "full_only": len(at_cap["full"] - at_cap["masked"]),
        "masked_only": len(at_cap["masked"] - at_cap["full"]),
        "neither": len(ids - at_cap["full"] - at_cap["masked"]),
    }
    return result


def summarize(source):
    paths = [
        "width-1B-frozen",
        "width-1B-native",
        "width-1B-digit",
        "replication-1B-frozen",
        "mechanism-1B-frozen",
    ]
    if (source / "width-3B-frozen").exists() or (source / "mechanism-3B-frozen").exists():
        paths.extend(["width-3B-frozen", "mechanism-3B-frozen"])
    result = {}
    for key in paths:
        info, rows = load(source / key)
        if key == "width-1B-frozen":
            baseline = info["identity"], info["batch_size"]
        if key.startswith("width-1B"):
            require(
                (info["identity"], info["batch_size"]) == baseline, "Matched arms need the same runtime"
            )
        if info["task"] == "mechanism":
            stats = mechanism_result(rows, info["pieces"])
        else:
            stats = width_result(
                rows, info["pieces"], info["task"] == "replication", key.endswith("1B-frozen")
            )
        result[key] = {"ledger_sha256": info["sha256"], "stats": stats}
        print(key, len(rows), "rows", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "evidence/extension")
    parser.add_argument(
        "--out", type=Path, help="Write a new summary instead of comparing with the published one."
    )
    args = parser.parse_args()
    data = summarize(args.source)
    if args.out:
        if args.out.exists():
            parser.error("Choose a new output file.")
        write_json(args.out, data)
    else:
        require(data == read(args.source / "summary.json"), "Summary disagrees with token records")
        print("Verified extension summary.")
