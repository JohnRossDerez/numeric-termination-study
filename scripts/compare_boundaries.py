"""Score the shared exact-boundary set for one four-arm training checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from numeric_stop.artifacts import ARMS
from numeric_stop.data import read_rows, sha256, write_json
from numeric_stop.metrics import bootstrap_delta


def verified_rows(folder: Path) -> tuple[dict, list[dict]]:
    info = json.loads((folder / "evaluation.json").read_text())
    path = folder / "responses.jsonl"
    if sha256(path) != info["responses_sha256"]:
        raise ValueError(f"Response ledger changed at {path}.")
    return info, read_rows(path)


def four_arm_reference(small: Path, large: Path) -> dict:
    arms = [verified_rows(folder / arm) for folder in (small, large) for arm in ARMS]
    headers = [item[0] for item in arms]
    settings = ("cases_sha256", "updates", "batch_size", "accumulate", "rank", "lr", "seed", "stop_weight")
    for key in settings:
        if any(item["training"][key] != headers[0]["training"][key] for item in headers):
            raise ValueError(f"The scale comparison differs in training setting {key}.")
    for key in ("cases_sha256", "stop_ids", "max_new_tokens", "batch_size"):
        if any(item[key] != headers[0][key] for item in headers):
            raise ValueError(f"The scale comparison differs in evaluation setting {key}.")
    rows = list(zip(*(item[1] for item in arms), strict=True))
    for quartet in rows:
        if len({(r["id"], r["question"], r["answer"]) for r in quartet}) != 1:
            raise ValueError("The scale comparison requires the same ordered cases for all four arms.")
    shared = [quartet for quartet in rows if all(row["aligned_prefix_reached"] for row in quartet)]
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
    parser.add_argument("--one", type=Path, required=True, help="1B directory with native/ and digit/ evaluation outputs.")
    parser.add_argument("--three", type=Path, required=True, help="3B directory with native/ and digit/ evaluation outputs.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = four_arm_reference(args.one, args.three)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
