"""Recompute paper aggregates from the run directories in REPRODUCE.md."""
from __future__ import annotations

import argparse
import json
import random
from itertools import product, takewhile
from pathlib import Path
from statistics import median

from numeric_stop.artifacts import ROOT
from numeric_stop.data import read_rows, read_verified_rows, sha256, write_json
from numeric_stop.metrics import bootstrap_delta
from scripts.compare_boundaries import four_arm_reference, verified_rows

ARMS = ("shuffled", "periodic")
STEPS = (100, 250, 500, 1000)
ZERO, SINGLE, NEARBY = 931, 15, 4119
ACCESS = ("all", "earlier_zeros_masked")
CONDITIONS = ("zero", "001", "gold")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require_grid(rows: list[dict], ids: set, fields: tuple, conditions: list[tuple]) -> None:
    expected = {(case, *condition) for case in ids for condition in conditions}
    actual = {(row["id"], *(row[field] for field in fields)) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError(f"Expected one row per prompt and condition for {fields}.")


def probe_summary(rows: list[dict], cohorts: dict, fields: tuple, conditions: list[tuple]) -> dict:
    require_grid(rows, set.union(*cohorts.values()), fields, conditions)
    result = {}
    for role, ids in cohorts.items():
        result[role] = {}
        for condition in conditions:
            subset = [r for r in rows if r["id"] in ids and tuple(r[k] for k in fields) == condition]
            result[role]["/".join(map(str, condition))] = {
                "n": len(subset), "chose_zero": sum(r["top"] == ZERO for r in subset),
                "median_zero_margin": median(r["zero_margin"] for r in subset) if subset else None,
            }
    return result


def mask_results(rows: list[dict], ids: set, stops: list[int] | tuple[int, ...]) -> dict:
    labels = ("000", "0", "stop", "other")
    names = {ZERO: "000", SINGLE: "0", **dict.fromkeys(stops, "stop")}
    choices = {case: {} for case in ids}
    subset = [r for r in rows if r["tail"] == "zero" and r["id"] in ids]
    require_grid(subset, ids, ("access",), [(access,) for access in ACCESS])
    for row in subset:
        choices[row["id"]][row["access"]] = names.get(row["top"], "other")
    counts = {access: dict.fromkeys(labels, 0) for access in ACCESS}
    transitions = {source: dict.fromkeys(labels, 0) for source in labels}
    for pair in choices.values():
        for access in ACCESS:
            counts[access][pair[access]] += 1
        transitions[pair["all"]][pair["earlier_zeros_masked"]] += 1
    return {"mask_outcomes": counts, "mask_transitions": transitions}


def replay_summary(folder: Path, report: dict, original: list[dict], loops: set[str],
                   stops: list[int]) -> tuple[list[dict], dict]:
    def ledger(name):
        return read_verified_rows(folder / f"{name}.jsonl", report["ledgers"][name])

    if (report["zero_id"], report["nearby_id"], report["seed"]) != (ZERO, NEARBY, 82241):
        raise ValueError(f"Unexpected supplied tokens or sample seed in {folder}.")
    groups = sorted({r["group"] for r in original})
    selected = set(random.Random(report["seed"]).sample(groups, 192))
    sampled = {r["id"]: r for r in original if r["group"] in selected}
    rows = ledger("rollouts")
    require_grid(rows, set(sampled), ("condition",), [(c,) for c in CONDITIONS])
    supplied = {"zero": ZERO, "001": NEARBY}
    for row in rows:
        case = sampled[row["id"]]
        ids = row["generated_ids"]
        run = sum(1 for _ in takewhile(lambda x: x == ZERO, ids))
        if ((case["group"], case["stratum"]) != (row["group"], row["stratum"])
                or (row["condition"] in supplied and row["forced_id"] != supplied[row["condition"]])
                or run != row["next_zero_run"] or len(ids) > 47 or set(ids).intersection(stops)
                or (row["at_least_nine"], row["at_least_ten"], row["all_47_zero"]) != (run >= 9, run >= 10, run == 47)
                or row["stopped"] != (len(ids) < 47)):
            raise ValueError(f"Invalid forced history or rollout in {folder}.")
    for condition in CONDITIONS:
        by_arm = {arm: {r["group"]: r for r in rows if r["condition"] == condition and r["stratum"] == arm}
                  for arm in ARMS}
        check = {}
        for arm, entries in by_arm.items():
            check[arm] = {
                "n": len(entries), "continued_with_000": sum(r["next_zero_run"] > 0 for r in entries.values()),
                **{key: sum(r[key] for r in entries.values()) for key in ("at_least_nine", "at_least_ten", "all_47_zero")},
            }
        pairs = [(by_arm["shuffled"][group], row) for group, row in by_arm["periodic"].items()]
        check["periodic_minus_shuffled"] = bootstrap_delta(pairs, "at_least_nine", 2000, report["seed"])
        if check != report["forced_rollouts"][condition]:
            raise ValueError(f"Rollout statistics differ from the receipt in {folder}.")
    loop_groups = {r["group"] for r in original if r["id"] in loops}
    twins = {r["id"] for r in original if r["group"] in loop_groups} - loops
    cohorts = {"loop": loops, "twin": twins}
    ablation = ledger("ablation")
    probes = {
        "ablation": probe_summary(ablation, cohorts, ("tail", "access"), list(product(("zero", "001"), ACCESS))),
        "trajectories": probe_summary(ledger("trajectories"), cohorts, ("n_zeros",),
                                      [(n,) for n in (0, 1, 2, 4, 8, 16, 32)]),
    }
    for name, values in probes.items():
        if values != report[name]:
            raise ValueError(f"The {name} rows differ from the replay receipt in {folder}.")
    return rows, {"training": report["training"], "forced_rollouts": report["forced_rollouts"],
                  **probes, **mask_results(ablation, loops, stops)}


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
    for condition in CONDITIONS:
        arm = [row for row in rows if row["condition"] == condition]
        out[condition] = {
            "n": len(arm),
            "next_zero": sum(row["next_zero_run"] > 0 for row in arm),
            "nine_more": sum(row["next_zero_run"] >= 9 for row in arm),
        }
    return out


def patch_counts(rows: list[dict], zero_id: int, stop_ids: list[int], ids: set[str]) -> dict:
    out = {}
    components = ("clean", "0-mlp", "random-0-mlp", "embedding")
    require_grid(rows, ids, ("component", "tail"), list(product(components, ("zero", "001"))))
    for component in components:
        out[component] = {}
        for tail in ("zero", "001"):
            arm = [r for r in rows if r["component"] == component and r["tail"] == tail]
            if any((r["greedy_first"] == zero_id) != (r["greedy_zero_run"] > 0)
                   or not 0 <= r["greedy_zero_run"] <= 40 for r in arm):
                raise ValueError("Inconsistent first token and repetition length.")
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
            or receipt["identity"] != evaluation["identity"]):
        raise ValueError("Replay or swap receipt does not match its frozen evaluation and history.")


def summarize_figures(runs: Path) -> tuple[dict, dict]:
    frozen = {
        size: {cohort: verified_rows(runs / f"{size.upper()}-{cohort}") for cohort in ("original", "fresh")}
        for size in ("1b", "3b")
    }
    for cohort in ("original", "fresh"):
        (small, left), (large, right) = (frozen[size][cohort] for size in ("1b", "3b"))
        path = ROOT / "data" / f"{cohort}.jsonl"
        if (small["cases_sha256"] != large["cases_sha256"] or small["cases_sha256"] != sha256(path)
                or small["training"] is not None or large["training"] is not None
                or small["identity"]["tokenizer"] != large["identity"]["tokenizer"]
                or small["stop_ids"] != large["stop_ids"]
                or any(a[k] != case[k] or b[k] != case[k] for a, b, case in
                       zip(left, right, read_rows(path), strict=True) for k in case)):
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
    replay_folders = {
        "frozen": "1B-replay", "native": "seed42-native-replay",
        "digit": "seed42-digit-replay", "3b": "3B-replay",
    }
    for arm, name in replay_folders.items():
        folder = runs / name
        report = read_json(folder / "zero-loop.json")
        evaluation = frozen["3b"]["original"][0] if arm == "3b" else original
        check_source(report, evaluation, original)
        training = report["training"]
        if arm in ("native", "digit"):
            if not training or (training["encoding"], training["seed"], training["updates"]) != (arm, 42, 1000):
                raise ValueError(f"Expected the 1B seed-42 {arm} adapter at 1,000 updates.")
        elif training is not None:
            raise ValueError(f"Expected a frozen replay for {arm}.")
        rows, models[arm] = replay_summary(folder, report, original_rows, original_loops, original["stop_ids"])
        keys = [(r["id"], r["condition"], r["forced_id"]) for r in rows]
        if reference_keys is not None and keys != reference_keys:
            raise ValueError("Unmatched prompt IDs, conditions or forced tokens across replay arms.")
        reference_keys = keys
        forced[arm] = forced_counts(rows)

    patch = {}
    for size in ("1b", "3b"):
        folder = runs / f"{size.upper()}-swap"
        receipt = read_json(folder / "feedback.json")
        check_source(receipt, frozen[size]["fresh"][0], fresh)
        rows = read_verified_rows(folder / "feedback.jsonl", receipt["ledger_sha256"])
        patch[size] = patch_counts(rows, ZERO, fresh["stop_ids"], fresh_ids)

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
