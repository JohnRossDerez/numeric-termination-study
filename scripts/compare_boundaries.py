"""Score continuations on the shared exact-boundary set of two or four arms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from numeric_stop import MODEL_REVISIONS
from numeric_stop.artifacts import ARMS
from numeric_stop.data import read_verified_rows, write_json
from numeric_stop.metrics import bootstrap_delta


def verified_rows(folder: Path) -> tuple[dict, list[dict]]:
    info = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    return info, read_verified_rows(folder / "responses.jsonl", info["responses_sha256"])


def shared_boundary_rows(*folders: Path) -> tuple[list[dict], list[tuple[dict, ...]], list[tuple[dict, ...]]]:
    arms = [verified_rows(folder / arm) for folder in folders for arm in ARMS]
    headers = [item[0] for item in arms]
    for header, expected in zip(headers, ARMS * len(folders), strict=True):
        if not header["training"] or header["training"]["encoding"] != expected:
            raise ValueError(f"Expected a trained {expected} adapter.")
    for native, digit in zip(headers[::2], headers[1::2], strict=True):
        if native["identity"] != digit["identity"]:
            raise ValueError("The native and digit arms must use the same checkpoint and runtime.")
    settings = ("cases_sha256", "updates", "batch_size", "accumulate", "rank", "lr", "seed", "stop_weight")
    for key in settings:
        if any(item["training"][key] != headers[0]["training"][key] for item in headers):
            raise ValueError(f"The scale comparison differs in training setting {key}.")
    for key in ("cases_sha256", "stop_ids", "max_new_tokens", "batch_size"):
        if any(item[key] != headers[0][key] for item in headers):
            raise ValueError(f"The scale comparison differs in evaluation setting {key}.")
    rows = list(zip(*(item[1] for item in arms), strict=True))
    if not rows or len({r[0]["id"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty evaluation ledgers with unique prompt IDs.")
    for matched in rows:
        if len({(r["id"], r["group"], r["question"], r["answer"]) for r in matched}) != 1:
            raise ValueError("The comparison requires the same ordered cases in every arm.")
    shared = [matched for matched in rows if all(row["aligned_prefix_reached"] for row in matched)]
    return headers, rows, shared


def two_arm_reference(folder: Path) -> dict:
    headers, rows, shared = shared_boundary_rows(folder)
    return {
        "seed": headers[0]["training"]["seed"], "updates": headers[0]["training"]["updates"],
        "shared_exact_boundaries": len(shared), "all_cases": len(rows),
        "continuations": {arm: sum(row[i]["continued_after_answer"] for row in shared) for i, arm in enumerate(ARMS)},
        "severe_runs": {arm: sum(row[i]["leading_digit_run"] >= 30 for row in rows) for i, arm in enumerate(ARMS)},
        "response_hashes": [header["responses_sha256"] for header in headers],
    }


def four_arm_reference(small: Path, large: Path) -> dict:
    headers, rows, shared = shared_boundary_rows(small, large)
    for header, size in zip(headers[::2], ("1B", "3B"), strict=True):
        if header["identity"]["revision"] != MODEL_REVISIONS[f"meta-llama/Llama-3.2-{size}-Instruct"]:
            raise ValueError(f"Expected the pinned {size} checkpoint for this pair.")
    comparison = []
    for a, b, c, d in shared:
        comparison.append((
            {"group": a["group"], "encoding_effect": int(b["continued_after_answer"]) - int(a["continued_after_answer"])},
            {"group": c["group"], "encoding_effect": int(d["continued_after_answer"]) - int(c["continued_after_answer"])},
        ))
    names = ("1b_native", "1b_digit", "3b_native", "3b_digit")
    return {
        "shared_exact_boundaries": len(shared), "all_cases": len(rows),
        "continuations": dict(zip(names, [sum(q[i]["continued_after_answer"] for q in shared) for i in range(4)], strict=True)),
        "exact": dict(zip(names, [sum(q[i]["exact"] for q in rows) for i in range(4)], strict=True)),
        "encoding_effect_difference": bootstrap_delta(comparison, "encoding_effect", 2000, 9719),
        "response_hashes": [header["responses_sha256"] for header in headers],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", type=Path, help="1B directory with native/ and digit/ evaluation outputs.")
    parser.add_argument("--three", type=Path, help="3B directory with native/ and digit/ evaluation outputs.")
    parser.add_argument("--pair", type=Path, help="Score only the two encodings in this evaluation directory.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.pair and not (args.one or args.three):
        result = two_arm_reference(args.pair)
    elif args.one and args.three and not args.pair:
        result = four_arm_reference(args.one, args.three)
    else:
        parser.error("Provide --pair, or both --one and --three.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
