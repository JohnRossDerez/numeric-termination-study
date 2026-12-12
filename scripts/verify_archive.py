"""Verify archived prompt-level evidence with Python's standard library."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from itertools import accumulate, product
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from numeric_stop import MODEL_REVISIONS
from numeric_stop.artifacts import ROOT, ARMS
from numeric_stop.data import make_splits, read_rows, read_verified_rows, sha256, write_rows
from numeric_stop.metrics import classify
from scripts.compare_boundaries import four_arm_reference, verified_rows
from scripts.summarize_paper import (
    STEPS, ZERO, SINGLE, NEARBY, check_source, mask_results, read_json, require_grid, summarize_figures,
)

EVIDENCE = ROOT / "evidence"
ARCHIVE = EVIDENCE / "archive"
SIZES = ("1B", "3B")
SEEDS = {42: STEPS, 43: STEPS, 44: (500, 1000), 45: (250,), 46: (250,)}
STOPS = (128001, 128008, 128009)
BLOG_ID = "copy-stress:881743:periodic"
REPLAYS = {"frozen": "1B", "3b": "3B", "native": "seed42-native", "digit": "seed42-digit"}


@dataclass
class Evaluations:
    frozen: dict = field(default_factory=lambda: {"original": {}, "fresh": {}})
    stress: dict = field(default_factory=dict)
    blog: dict = field(default_factory=dict)
    vocabulary: dict[int, str] = field(default_factory=dict)
    adapters: dict[tuple, str] = field(default_factory=dict)
    severe: dict[str, int] = field(default_factory=dict)


def checkpoint(seed: int, size: str, step: int) -> str:
    prefix = "eval" if seed == 43 else f"seed{seed}"
    return f"{prefix}-{size}/step-{step}"


def evaluations():
    for size, cohort in product(SIZES, ("original", "fresh")):
        yield f"{size}-{cohort}", size, cohort, None
    for seed, steps in SEEDS.items():
        for size, step, arm in product(SIZES, steps, ARMS):
            yield f"{checkpoint(seed, size, step)}/{arm}", size, "test", (seed, step, arm)
    for seed, size in ((42, "1B"), (42, "3B"), (43, "1B")):
        for arm in ARMS:
            yield f"stress{seed}-{size}-{arm}", size, "original", (seed, 1000, arm)


def unpack(source: Path, runs: Path) -> None:
    expected = {f"{name}/{file}" for name, *_ in evaluations()
                for file in ("evaluation.json", "responses.jsonl")}
    expected.update(f"{name}-replay/{file}" for name in REPLAYS.values()
                    for file in ("zero-loop.json", "trajectories.jsonl", "rollouts.jsonl", "ablation.jsonl"))
    expected.update(f"{name}/feedback.{ext}" for name in ("1B-discovery", "1B-swap", "3B-swap")
                    for ext in ("json", "jsonl"))
    with tarfile.open(source, mode="r|xz") as archive:
        for entry in archive:
            if entry.name not in expected or not entry.isfile() or entry.size > 16_000_000:
                raise ValueError(f"Unexpected or duplicate file in the archive: {entry.name}")
            expected.remove(entry.name)
            target = runs / entry.name
            target.parent.mkdir(exist_ok=True, parents=True)
            with archive.extractfile(entry) as src, target.open("xb") as dest:
                dest.write(src.read())
    if expected:
        raise ValueError(f"Missing archive members: {sorted(expected)}")


def checked_responses(rows: list[dict], cases: list[dict], vocabulary: dict) -> None:
    """Re-score the recorded token pieces. Reject reordered or incomplete cases."""
    for row, case in zip(rows, cases, strict=True):
        ids, pieces = row["ids"], row["pieces"]
        if not ids or len(ids) > 48:
            raise ValueError(f"Invalid response length for {case['id']}.")
        stop = ids[-1] if ids[-1] in STOPS else None
        visible = ids if stop is None else ids[:-1]
        if (any(row[k] != value for k, value in case.items())
                or stop != row["stop_id"] or row["capped"] != (stop is None)
                or (stop is None and len(ids) != 48) or set(visible).intersection(STOPS)
                or "".join(pieces) != row["raw"]):
            raise ValueError(f"Prompt or token trace mismatch for {case['id']}.")
        for token, piece in zip(visible, pieces, strict=True):
            if vocabulary.setdefault(token, piece) != piece:
                raise ValueError(f"Inconsistent decoded piece for token {token}.")
        scored = classify(case["answer"], list(accumulate(pieces)))
        for name in ("exact", "leading_digit_run", "aligned_prefix_reached",
                     "within_token_overshoot", "continued_after_answer"):
            if row[name] != scored[name]:
                raise ValueError(f"Incorrect {name} for {case['id']}.")


def scores(rows: list[dict]) -> dict:
    return {
        "prompts": len(rows),
        "entries": sum(r["ids"][0] == ZERO for r in rows),
        "two_copies": sum(r["ids"][:2] == [ZERO] * 2 for r in rows),
        "stop_after_two": sum(r["ids"][:2] == [ZERO] * 2 and r["ids"][2] in STOPS for r in rows),
        "loops": sum(r["ids"][:10] == [ZERO] * 10 for r in rows),
        "severe": sum(r["leading_digit_run"] >= 30 for r in rows),
        "exact": sum(r["exact"] for r in rows),
        "crossing": sum(r["within_token_overshoot"] for r in rows),
        "added_later": sum(r["continued_after_answer"] for r in rows),
    }


def by_width(rows: list[dict]) -> dict:
    return {"all": scores(rows), **{str(n): scores([r for r in rows if len(r["answer"]) == n]) for n in (6, 7)}}


def benchmark_cases() -> tuple[dict, dict, str]:
    cases = {key: read_rows(ROOT / "data" / f"{key}.jsonl") for key in ("original", "fresh")}
    receipts = read_json(ROOT / "data/case-receipts.json")
    for cohort, rows in cases.items():
        if (len({r["id"] for r in rows}) != len(rows) or len(rows) != receipts[cohort]["n"]
                or sha256(ROOT / "data" / f"{cohort}.jsonl") != receipts[cohort]["sha256"]):
            raise ValueError(f"Unexpected cases in {cohort}.")
    splits = make_splits(600, 60, 1000, 97531)
    cases["test"] = [asdict(c) for c in splits["test"]]
    with TemporaryDirectory() as temp:
        path = Path(temp) / "cases.jsonl"
        write_rows(path, cases["test"])
        receipts["test"] = {"sha256": sha256(path)}
        write_rows(path, [asdict(c) for c in splits["train"]])
        train_hash = sha256(path)
    return cases, receipts, train_hash


def verify_evaluations(runs: Path) -> Evaluations:
    cases, receipts, train_hash = benchmark_cases()
    result = Evaluations()
    for name, size, cohort, expected in evaluations():
        info, rows = verified_rows(runs / name)
        training = info["training"]
        observed = (training["seed"], training["updates"], training["encoding"]) if training else None
        model = f"meta-llama/Llama-3.2-{size}-Instruct"
        if (info["identity"]["revision"] != MODEL_REVISIONS[model] or observed != expected
                or info["cases_sha256"] != receipts[cohort]["sha256"]
                or info["stop_ids"] != list(STOPS) or info["max_new_tokens"] != 48):
            raise ValueError(f"Wrong model, settings or cases in {name}.")
        if training:
            if training["cases_sha256"] != train_hash or training["identity"] != info["identity"]:
                raise ValueError(f"Wrong training data or model in {name}.")
            key = (size, *observed)
            if result.adapters.setdefault(key, training["adapter_sha256"]) != training["adapter_sha256"]:
                raise ValueError(f"Adapter mismatch across evaluations in {name}.")
        checked_responses(rows, cases[cohort], result.vocabulary)
        if cohort == "test":
            result.severe[name] = sum(r["leading_digit_run"] >= 30 for r in rows)
        elif training:
            result.stress[name] = by_width(rows)
        else:
            result.frozen[cohort][size] = by_width(rows)
            if cohort == "fresh":
                example, = [r for r in rows if r["id"] == BLOG_ID]
                result.blog[size] = {"pieces": example["pieces"], "stop_id": example["stop_id"]}

    if any(result.vocabulary[token] != piece for token, piece in ((ZERO, "000"), (SINGLE, "0"), (NEARBY, "001"))):
        raise ValueError("The token IDs differ from the decoded benchmark pieces.")
    return result


def verify_interventions(runs: Path, evaluations: Evaluations) -> dict:
    paper, replay = summarize_figures(runs)
    if paper != read_json(EVIDENCE / "paper.json") or replay != read_json(EVIDENCE / "zero-loop.json"):
        raise ValueError("Recomputed figures or replay statistics differ from the release.")

    base, original = verified_rows(runs / "1B-original")
    loops = [r for r in original if r["ids"][:10] == [ZERO] * 10]
    if [r["id"] for r in loops] != read_json(ARCHIVE / "loop-ids.json"):
        raise ValueError("The original loop IDs must follow benchmark order.")
    mask_by_width, last_token_control, blog = {}, {}, {}
    for size in SIZES:
        folder = runs / f"{size}-replay"
        receipt = read_json(folder / "zero-loop.json")
        ablation = read_verified_rows(folder / "ablation.jsonl", receipt["ledgers"]["ablation"])
        mask_by_width[size] = {
            str(n): mask_results(ablation, {r["id"] for r in loops if len(r["answer"]) == n}, STOPS)["mask_outcomes"]
            for n in (6, 7)
        }
        control = [r for r in ablation if r["tail"] == "001" and r["access"] == "all"]
        last_token_control[size] = {"prompts": len(control), "stops": sum(r["top"] in STOPS for r in control)}
        folder = runs / f"{size}-swap"
        swaps = read_verified_rows(folder / "feedback.jsonl", read_json(folder / "feedback.json")["ledger_sha256"])
        if any(r["top"] != r["greedy_first"] for r in swaps):
            raise ValueError(f"Archived {size} swaps disagree between the first pass and generation.")
        example, = [r for r in swaps if r["id"] == BLOG_ID and r["component"] == "clean" and r["tail"] == "zero"]
        blog[size] = {**evaluations.blog[size], "after_eight": example["greedy_zero_run"]}

    demo = read_json(ROOT / "data/loop-example.json")
    trace, = [r for r in original if r["id"] == demo["case"]["id"]]
    if (trace["ids"] != demo["frozen_unaided_ids"] or demo["forced_id"] != ZERO
            or any(trace[k] != v for k, v in demo["case"].items())):
        raise ValueError("The adapter demo prompt differs from the frozen recording.")
    by_id = {r["id"]: r for r in original}
    for arm, name in REPLAYS.items():
        folder = runs / f"{name}-replay"
        receipt = read_json(folder / "zero-loop.json")
        if arm in ARMS and receipt["training"]["adapter_sha256"] != evaluations.adapters["1B", 42, 1000, arm]:
            raise ValueError(f"Adapter differs for {arm}.")
        trials = read_verified_rows(folder / "rollouts.jsonl", receipt["ledgers"]["rollouts"])
        for trial in trials:
            if (trial["condition"] == "gold"
                    and evaluations.vocabulary[trial["forced_id"]] != by_id[trial["id"]]["answer"][:3]):
                raise ValueError("Incorrect gold replay token.")
        if arm != "3b":
            example, = [r for r in trials if r["id"] == trace["id"] and r["condition"] == "zero"]
            if any(example[k] != value for k, value in demo["expected"][arm].items()):
                raise ValueError(f"Demo output differs for {arm}.")

    folder = runs / "1B-discovery"
    receipt = read_json(folder / "feedback.json")
    check_source(receipt, base, base)
    discovery = read_verified_rows(folder / "feedback.jsonl", receipt["ledger_sha256"])
    sites = ["clean", "embedding"] + [f"{i}-{site}" for i in range(16) for site in ("attention", "mlp")]
    require_grid(discovery, {r["id"] for r in loops}, ("component", "tail"), list(product(sites, ("zero", "001"))))
    scan = {}
    for site in sites:
        samples = [r for r in discovery if r["component"] == site]
        scan[site] = {"stopped": sum(r["tail"] == "zero" and r["top"] in STOPS for r in samples),
                      "reverse_zero": sum(r["tail"] == "001" and r["top"] == ZERO for r in samples)}
    return {"mask_by_width": mask_by_width, "last_token_control": last_token_control, "scan": scan, "blog": blog}


def verify_runs(runs: Path) -> dict:
    """Reconstruct the archival comparisons from individual responses."""
    evaluations = verify_evaluations(runs)
    interventions = verify_interventions(runs, evaluations)
    checkpoints = {}
    table = read_json(EVIDENCE / "boundaries.json")
    for seed, steps in SEEDS.items():
        for step in steps:
            names = [checkpoint(seed, size, step) for size in SIZES]
            result = four_arm_reference(*(runs / name for name in names))
            if seed == 43 and result != table[str(step)]:
                raise ValueError(f"The boundary comparison differs at update {step}.")
            result["severe_runs"] = {f"{size.lower()}_{arm}": evaluations.severe[f"{name}/{arm}"]
                                     for name, size in zip(names, SIZES) for arm in ARMS}
            checkpoints[f"{seed}-{step}"] = result
    return {"frozen": evaluations.frozen, "stress": evaluations.stress,
            "checkpoints": checkpoints, **interventions}


def verify_release() -> dict:
    summary = read_json(ARCHIVE / "summary.json")
    source = ARCHIVE / "records.tar.xz"
    if sha256(source) != summary.pop("archive_sha256"):
        raise ValueError("The archive checksum differs from the release.")
    with TemporaryDirectory() as temp:
        runs = Path(temp)
        unpack(source, runs)
        actual = verify_runs(runs)
    if summary != actual:
        raise ValueError("The archived breakdowns differ from the release.")
    return actual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unpack", type=Path, help="Keep the verified ledgers in a new directory.")
    args = parser.parse_args()
    result = verify_release()
    if args.unpack:
        args.unpack.mkdir(parents=True, exist_ok=False)
        unpack(ARCHIVE / "records.tar.xz", args.unpack)
    print(f"Verified {sum(1 for _ in evaluations())} evaluation ledgers, all replay and intervention conditions, "
          f"and {len(result['checkpoints'])} four-arm comparisons.")
    print("3B next choices after masking, by requested width:", result["mask_by_width"]["3B"])


if __name__ == "__main__":
    main()
