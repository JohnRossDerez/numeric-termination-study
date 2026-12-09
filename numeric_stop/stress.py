"""Paired prefix-copy prompts with periodic and shuffled unused tails."""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict

from .data import Case, read_rows, sha256, write_json, write_rows
from .metrics import bootstrap_delta


QUESTION = "Return the first {width} digits of {payload}. Answer with only the number."
PAYLOAD = re.compile(r"Return the first [67] digits of ([0-9]{18})\. Answer with only the number\.")


def stress_cases(count: int, seed: int) -> list[Case]:
    if not 1 <= count <= 100_000:
        raise ValueError("Generate between 1 and 100,000 distinct stress pairs.")
    rng = random.Random(seed)
    rows = []
    used = set()
    while len(used) < count:
        motif = str(rng.randrange(100_000, 1_000_000))
        if motif in used or len(set(motif)) < 4:
            continue
        periodic = motif * 3
        shared, tail = periodic[:9], list(periodic[9:])
        while True:
            rng.shuffle(tail)
            shuffled = shared + "".join(tail)
            if not any(shuffled[i:i + 6] == shuffled[i + 6:i + 12] for i in range(7)):
                break
        width = 6 + (len(used) % 2)
        used.add(motif)
        group = f"copy-stress:{motif}"
        for kind, payload in (("shuffled", shuffled), ("periodic", periodic)):
            rows.append(Case(
                f"{group}:{kind}", group, "copy-stress",
                QUESTION.format(width=width, payload=payload),
                shared[:width], kind,
            ))
    return rows


def save_stress(args) -> None:
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.out, [asdict(case) for case in stress_cases(args.pairs, args.seed)])


def report_stress(args) -> None:
    evaluation = json.loads((args.evaluation / "evaluation.json").read_text())
    ledger = args.evaluation / "responses.jsonl"
    if sha256(ledger) != evaluation["responses_sha256"]:
        raise ValueError("Response bytes do not match the evaluation receipt.")
    groups = defaultdict(dict)
    for row in read_rows(ledger):
        group = groups[row["group"]]
        if row["task"] != "copy-stress" or row["stratum"] in group:
            raise ValueError("Expected a paired copy-stress ledger.")
        length = row["leading_digit_run"]
        width = len(row["answer"])
        group[row["stratum"]] = {
            **row, "onset": length > width, "six_extra": length >= width + 6,
            "leading_30": length >= 30,
        }
    pairs = []
    for group in groups.values():
        if set(group) != {"periodic", "shuffled"}:
            raise ValueError("Each payload needs one periodic and one shuffled prompt.")
        shuffled, periodic = group["shuffled"], group["periodic"]
        match_left, match_right = (PAYLOAD.fullmatch(row["question"]) for row in (shuffled, periodic))
        if match_left is None or match_right is None:
            raise ValueError("Expected the 18-digit stress prompt format.")
        left, right = match_left[1], match_right[1]
        answer = periodic["answer"]
        if (shuffled["answer"] != answer or not right.startswith(answer)
                or left == right or left[:9] != right[:9] or Counter(left) != Counter(right)):
            raise ValueError("Paired prompts must share the answer, first nine digits and digit histogram.")
        pairs.append((shuffled, periodic))
    if not pairs:
        raise ValueError("Expected at least one complete stress pair.")

    results = {}
    metrics = ("exact", "onset", "within_token_overshoot", "continued_after_answer",
               "six_extra", "leading_30", "run_30", "capped")
    for name, index in (("shuffled", 0), ("periodic", 1)):
        rows = [pair[index] for pair in pairs]
        extreme = sorted((row for row in rows if row["run_30"]),
                         key=lambda row: row["longest_digit_run"], reverse=True)
        results[name] = {
            "n": len(rows), **{key: sum(row[key] for row in rows) for key in metrics},
            "max_leading_digits": max(row["leading_digit_run"] for row in rows),
            "max_consecutive_digits": max(row["longest_digit_run"] for row in rows),
            "by_width": {str(width): {
                "n": sum(len(row["answer"]) == width for row in rows),
                **{key: sum(len(row["answer"]) == width and row[key] for row in rows) for key in metrics},
            } for width in (6, 7)},
            "long_run_examples": extreme[:3],
        }
    comparisons = {
        metric: bootstrap_delta(pairs, metric, args.iterations, args.seed) for metric in metrics
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    write_json(args.out, {
        "identity": evaluation["identity"], "training": evaluation["training"],
        "cases_sha256": evaluation["cases_sha256"], "responses_sha256": evaluation["responses_sha256"],
        "max_new_tokens": evaluation["max_new_tokens"], "bootstrap_seed": args.seed,
        "bootstrap_iterations": args.iterations, "results": results, "periodic_minus_shuffled": comparisons,
    })
