"""Recompute paper aggregates from the run directories in REPRODUCE.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from numeric_stop.data import read_verified_rows, write_json
from numeric_stop.metrics import bootstrap_delta
from scripts.compare_boundaries import four_arm_reference, verified_rows

ARMS = ("shuffled", "periodic")
STEPS = (100, 250, 500, 1000)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def by_group(rows: list[dict]) -> dict[str, dict[str, dict]]:
    groups: dict[str, dict[str, dict]] = {}
    for row in rows:
        recorded = {
            "group": row["group"],
            "first_zero": row["pieces"][:1] == ["000"],
            "ten_zeros": row["pieces"][:10] == ["000"] * 10,
            "severe": row["leading_digit_run"] >= 30,
        }
        arms = groups.setdefault(row["group"], {})
        if row["stratum"] in arms:
            raise ValueError(f"Duplicate arm for {row['group']}")
        arms[row["stratum"]] = recorded
    return groups


def natural(rows: list[dict]) -> dict:
    groups = by_group(rows)
    pairs = [(arms["shuffled"], arms["periodic"]) for arms in groups.values()]
    endpoints = ("first_zero", "ten_zeros", "severe")
    return {
        "n_pairs": len(groups),
        **{arm: {key: sum(arms[arm][key] for arms in groups.values()) for key in endpoints}
           for arm in ARMS},
        "periodic_minus_shuffled": {key: bootstrap_delta(pairs, key, 2000, 315) for key in endpoints},
    }


def forced_counts(rows: list[dict]) -> dict:
    out = {}
    for condition in ("zero", "001", "gold"):
        arm = [row for row in rows if row["condition"] == condition]
        out[condition] = {
            "n": len(arm),
            "next_zero": sum(row["next_zero_run"] > 0 for row in arm),
            "nine_more": sum(row["next_zero_run"] >= 9 for row in arm),
        }
    return out


def patch_counts(rows: list[dict], zero_id: int, stop_ids: list[int], ids: set[str]) -> dict:
    out = {}
    for component in ("clean", "0-mlp", "random-0-mlp", "embedding"):
        out[component] = {}
        for tail in ("zero", "001"):
            arm = [r for r in rows if r["component"] == component and r["tail"] == tail]
            if len(arm) != len(ids) or {r["id"] for r in arm} != ids:
                raise ValueError("The patch rows must match the natural 1B loop cohort.")
            out[component][tail] = {
                "n": len(arm),
                "immediate_stop": sum(r["greedy_first"] in stop_ids for r in arm),
                "next_zero": sum(r["greedy_first"] == zero_id for r in arm),
                "repeat_two": sum(r["greedy_zero_run"] >= 2 for r in arm),
                "repeat_cap": sum(r["greedy_zero_run"] == 40 for r in arm),
            }
    return out


def check_source(receipt: dict, evaluation: dict, history: dict) -> None:
    frozen_hash = receipt["frozen_ledger_sha256"]
    if (frozen_hash != evaluation["responses_sha256"]
            or receipt.get("history_ledger_sha256", frozen_hash) != history["responses_sha256"]
            or receipt["cases_sha256"] != evaluation["cases_sha256"]
            or receipt["identity"]["tokenizer"] != evaluation["identity"]["tokenizer"]):
        raise ValueError("Replay or swap receipt does not match its frozen evaluation and history.")


def summarize_figures(runs: Path) -> tuple[dict, dict]:
    frozen = {
        size: {cohort: verified_rows(runs / f"{size.upper()}-{cohort}") for cohort in ("original", "fresh")}
        for size in ("1b", "3b")
    }
    for cohort in ("original", "fresh"):
        (small, left), (large, right) = (frozen[size][cohort] for size in ("1b", "3b"))
        if (small["cases_sha256"] != large["cases_sha256"]
                or small["identity"]["tokenizer"] != large["identity"]["tokenizer"]
                or small["stop_ids"] != large["stop_ids"]
                or any((a["id"], a["question"], a["answer"]) != (b["id"], b["question"], b["answer"])
                       for a, b in zip(left, right, strict=True))):
            raise ValueError(f"Frozen evaluations do not cover the same {cohort} prompts.")

    original, original_rows = frozen["1b"]["original"]
    fresh, fresh_rows = frozen["1b"]["fresh"]
    if {r["group"] for r in original_rows} & {r["group"] for r in fresh_rows}:
        raise ValueError("Fresh motifs overlap the discovery set.")
    original_loops = {r["id"] for r in original_rows if r["pieces"][:10] == ["000"] * 10}
    fresh_loops = [r for r in fresh_rows if r["pieces"][:10] == ["000"] * 10]
    fresh_ids = {r["id"] for r in fresh_loops}

    forced, models = {}, {}
    reference_keys = None
    zero_id = None
    replay_folders = {
        "frozen": "1B-replay", "native": "seed42-native-replay",
        "digit": "seed42-digit-replay", "3b": "3B-replay",
    }
    for arm, name in replay_folders.items():
        folder = runs / name
        report = read_json(folder / "zero-loop.json")
        evaluation = frozen["3b"]["original"][0] if arm == "3b" else original
        check_source(report, evaluation, original)
        if zero_id is not None and report["zero_id"] != zero_id:
            raise ValueError("Replay arms use different IDs for 000.")
        zero_id = report["zero_id"]
        training = report["training"]
        if arm in ("native", "digit"):
            if not training or (training["encoding"], training["seed"], training["updates"]) != (arm, 42, 1000):
                raise ValueError(f"Expected the 1B seed-42 {arm} adapter at 1,000 updates.")
        elif training is not None:
            raise ValueError(f"Expected a frozen replay for {arm}.")
        rows = read_verified_rows(folder / "rollouts.jsonl", report["ledgers"]["rollouts"])
        keys = [(r["id"], r["condition"], r["forced_id"]) for r in rows]
        if reference_keys is not None and keys != reference_keys:
            raise ValueError("Unmatched prompt IDs, conditions or forced tokens across replay arms.")
        reference_keys = keys
        forced[arm] = forced_counts(rows)
        models[arm] = {key: report[key] for key in ("training", "trajectories", "ablation", "forced_rollouts")}

        trajectories = read_verified_rows(folder / "trajectories.jsonl", report["ledgers"]["trajectories"])
        long = [r for r in trajectories if r["n_zeros"] == 32 and r["id"] in original_loops]
        observed = report["trajectories"]["loop"]["32"]
        if (len(long) != len(original_loops) or {r["id"] for r in long} != original_loops
                or observed["n"] != len(long)
                or observed["chose_zero"] != sum(r["top"] == report["zero_id"] for r in long)):
            raise ValueError(f"The 32-copy trace differs from its original 1B loop cohort or receipt in {arm}.")

    patch = {}
    for size in ("1b", "3b"):
        folder = runs / f"{size.upper()}-swap"
        receipt = read_json(folder / "feedback.json")
        check_source(receipt, frozen[size]["fresh"][0], fresh)
        rows = read_verified_rows(folder / "feedback.jsonl", receipt["ledger_sha256"])
        patch[size] = patch_counts(rows, zero_id, fresh["stop_ids"], fresh_ids)

    paper = {
        "natural": {size: {name: natural(rows) for name, (_, rows) in cohorts.items()}
                    for size, cohorts in frozen.items()},
        "example": next(r for r in original_rows if r["id"] == "copy-stress:824434:periodic"),
        "forced": forced,
        "patch": patch,
        "fresh_loop_groups": len({r["group"] for r in fresh_loops}),
    }
    return paper, {"models": models}


def summarize_table(runs: Path) -> dict:
    table = {}
    for step in STEPS:
        one = runs / "eval-1B" / f"step-{step}"
        three = runs / "eval-3B" / f"step-{step}"
        training = read_json(one / "native/evaluation.json")["training"]
        if (training["seed"], training["updates"]) != (43, step):
            raise ValueError(f"Expected seed 43 at {step} updates in {one}.")
        table[str(step)] = four_arm_reference(one, three)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New directory for recomputed JSON.")
    parser.add_argument("--only", choices=("figures", "table", "all"), default="all")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    outputs = {}
    if args.only != "table":
        outputs["paper.json"], outputs["zero-loop.json"] = summarize_figures(args.runs)
    if args.only != "figures":
        outputs["boundaries.json"] = summarize_table(args.runs)
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, data in outputs.items():
        write_json(args.out / filename, data)


if __name__ == "__main__":
    main()
