"""Trace and perturb the frozen Llama 000 repetition loop."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import takewhile
import json
from pathlib import Path
import random
from statistics import median

import torch
from transformers import GenerationConfig

from . import BASE_MODEL, MODEL_REVISIONS
from .__main__ import cuda_selector
from .data import Case, load_cases, read_rows, sha256, write_json, write_rows
from .experiment import load_for_analysis
from .metrics import bootstrap_delta
from .model import left_pad, stop_ids


@dataclass(frozen=True)
class Prompt:
    case: Case
    ids: list[int]
    recorded_first: int
    recorded_zeros: int
    gold_first: int


def run_length(ids: list[int], token: int) -> int:
    return sum(1 for _ in takewhile(lambda emitted: emitted == token, ids))


def first_choices(model, inputs, zero: int, stops: list[int], *, mask=None) -> list[dict]:
    position = (inputs["attention_mask"].cumsum(-1) - 1).clamp_min(0)
    logits = model(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"] if mask is None else mask,
        position_ids=position, use_cache=False, logits_to_keep=1,
    ).logits[:, -1].float()
    zero_logit = logits[:, zero]
    nonzero = logits.clone()
    nonzero[:, zero] = -torch.inf
    rival, rival_id = nonzero.max(-1)
    columns = (logits.argmax(-1), zero_logit - rival, zero_logit - logits[:, stops].amax(-1), rival_id)
    return [dict(top=top, zero_margin=margin, zero_vs_stop=gap, rival_id=other)
            for top, margin, gap, other in zip(*(column.tolist() for column in columns), strict=True)]


def observations(model, rows: list[Prompt], tokenizer, device, batch_size: int,
                 zero: int, stops: list[int]) -> list[dict]:
    records = []
    for count in (0, 1, 2, 4, 8, 16, 32):
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            inputs = left_pad([r.ids + [zero] * count for r in batch], tokenizer.pad, device)
            scores = first_choices(model, inputs, zero, stops)
            records.extend({"id": r.case.id, "n_zeros": count, **item}
                           for r, item in zip(batch, scores, strict=True))
    return records


def forced_rollouts(model, rows: list[Prompt], tokenizer, device, batch_size: int,
                    zero: int, nearby: int, stops: list[int], *,
                    conditions: tuple[str, ...] = ("zero", "001", "gold")) -> list[dict]:
    generation = GenerationConfig(do_sample=False, use_cache=True, max_new_tokens=47,
                                  eos_token_id=stops, pad_token_id=tokenizer.pad)
    records = []
    for name in conditions:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            fixed = [row.gold_first if name == "gold" else (zero if name == "zero" else nearby)
                     for row in batch]
            inputs = left_pad([row.ids + [piece] for row, piece in zip(batch, fixed, strict=True)],
                              tokenizer.pad, device)
            suffix = model.generate(**inputs, generation_config=generation)[:, inputs["input_ids"].size(1):]
            for row, forced, tail in zip(batch, fixed, suffix.tolist(), strict=True):
                stopped = next((i for i, token in enumerate(tail) if token in stops), len(tail))
                tail = tail[:stopped]
                zeros = run_length(tail, zero)
                records.append({
                    "id": row.case.id, "group": row.case.group, "stratum": row.case.stratum,
                    "condition": name, "forced_id": forced, "generated_ids": tail,
                    "next_zero_run": zeros, "at_least_nine": zeros >= 9, "at_least_ten": zeros >= 10,
                    "all_47_zero": zeros == 47, "stopped": stopped < suffix.size(1),
                })
    return records


def history_ablation(model, rows: list[Prompt], tokenizer, device, batch_size: int,
                     zero: int, nearby: int, stops: list[int]) -> list[dict]:
    """Remove preceding generated tokens as attention keys, keeping position IDs fixed."""
    records = []
    for tail_name, tail_id in (("zero", zero), ("001", nearby)):
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            inputs = left_pad([r.ids + [zero] * 7 + [tail_id] for r in batch], tokenizer.pad, device)
            masked = inputs["attention_mask"].clone()
            masked[:, -8:-1] = 0
            for access, mask in (("all", None), ("earlier_zeros_masked", masked)):
                scores = first_choices(model, inputs, zero, stops, mask=mask)
                records.extend({"id": row.case.id, "tail": tail_name, "access": access, **score}
                               for row, score in zip(batch, scores, strict=True))
    return records


def interchange_entry(model, pairs, tokenizer, device, batch_size: int,
                      zero: int, stops: list[int]) -> list[dict]:
    """Swap a matched input tail or a component's assistant-position contribution."""
    layers = model.model.layers
    hooks = [("clean", None, False), ("tail_embeddings", model.model.embed_tokens, True)]
    for i in (0, 3, 7, 11, 14):
        hooks.extend(((f"{i}-assistant_attention", layers[i].self_attn, False),
                      (f"{i}-assistant_mlp", layers[i].mlp, False)))
    records = []
    for start in range(0, len(pairs), max(1, batch_size // 2)):
        rows = [row for pair in pairs[start:start + max(1, batch_size // 2)] for row in pair]
        inputs = left_pad([row.ids for row in rows], tokenizer.pad, device)
        original = inputs["input_ids"]
        twins = torch.arange(len(rows), device=device) ^ 1
        changes = original != original[twins]
        if any(len(left.ids) != len(right.ids) for left, right in zip(rows[::2], rows[1::2], strict=True)):
            raise ValueError("The two prompts in each entry pair must align by token position.")

        def swap(_block, _args, output):
            state = output[0] if isinstance(output, tuple) else output
            if tail:
                replacement = torch.where(changes[..., None], state[twins], state)
            else:
                replacement = state.clone()
                replacement[:, -1] = state[twins, -1]
            return (replacement, *output[1:]) if isinstance(output, tuple) else replacement

        for name, module, tail in hooks:
            with module.register_forward_hook(swap) if module else nullcontext():
                scores = first_choices(model, inputs, zero, stops)
            records.extend({
                "id": row.case.id, "group": row.case.group, "stratum": row.case.stratum,
                "role": "loop" if row.recorded_zeros >= 10 else "twin", "component": name, **score,
            } for row, score in zip(rows, scores, strict=True))
    return records


def summarize_rollouts(rollouts: list[dict], seed: int) -> dict:
    report = {}
    for condition in ("zero", "001", "gold"):
        rows = [r for r in rollouts if r["condition"] == condition]
        cells = {name: [r for r in rows if r["stratum"] == name] for name in ("periodic", "shuffled")}
        shuffled = {r["group"]: r for r in cells["shuffled"]}
        paired = [(shuffled[r["group"]], r) for r in cells["periodic"]]
        report[condition] = {
            name: {"n": len(items), "continued_with_000": sum(r["next_zero_run"] > 0 for r in items),
                   **{key: sum(r[key] for r in items) for key in ("at_least_nine", "at_least_ten", "all_47_zero")}}
            for name, items in cells.items()
        }
        report[condition]["periodic_minus_shuffled"] = bootstrap_delta(paired, "at_least_nine", 2000, seed)
    return report


def feedback_swaps(model, rows: list[Prompt], tokenizer, device, batch_size: int,
                   zero: int, nearby: int, stops: list[int], *, confirm: bool = False) -> list[dict]:
    """Use the 001 exit state as donor while keeping the recipient's token IDs fixed."""
    layers = model.model.layers
    modules = [("clean", None), ("embedding", model.model.embed_tokens)]
    if confirm:
        modules.extend((("0-mlp", layers[0].mlp), ("random-0-mlp", layers[0].mlp)))
    else:
        for i, block in enumerate(layers):
            modules.extend(((f"{i}-attention", block.self_attn), (f"{i}-mlp", block.mlp)))
    rng = torch.Generator(device=device).manual_seed(82242)
    direction = torch.randn(model.config.hidden_size, generator=rng, device=device)
    direction /= direction.norm()
    generation = GenerationConfig(do_sample=False, use_cache=True, max_new_tokens=40,
                                  eos_token_id=stops, pad_token_id=tokenizer.pad)
    records = []
    for start in range(0, len(rows), max(1, batch_size // 2)):
        batch = rows[start:start + max(1, batch_size // 2)]
        inputs = left_pad([row.ids + [zero] * 7 + [tail] for row in batch for tail in (zero, nearby)],
                          tokenizer.pad, device)
        twins = torch.arange(2 * len(batch), device=device) ^ 1

        def swap(_module, _args, output):
            state = output[0] if isinstance(output, tuple) else output
            if state.size(1) != inputs["input_ids"].size(1):
                return output  # Generation after the initial intervention proceeds naturally.
            edited = state.clone()
            if name == "random-0-mlp":
                change = state[twins, -1].float() - state[:, -1].float()
                edited[:, -1] = (state[:, -1].float() + direction * change.norm(dim=-1, keepdim=True)).to(state.dtype)
            else:
                edited[:, -1] = state[twins, -1]
            return (edited, *output[1:]) if isinstance(output, tuple) else edited

        for name, module in modules:
            with module.register_forward_hook(swap) if module else nullcontext():
                scores = first_choices(model, inputs, zero, stops)
                rollout = model.generate(**inputs, generation_config=generation) if confirm else None
            if rollout is not None:
                suffix = rollout[:, inputs["input_ids"].size(1):].tolist()
                for item, tokens in zip(scores, suffix, strict=True):
                    item["greedy_first"] = tokens[0]
                    item["greedy_zero_run"] = run_length(tokens, zero)
            records.extend({
                "id": batch[i // 2].case.id, "group": batch[i // 2].case.group,
                "stratum": batch[i // 2].case.stratum, "component": name,
                "tail": "zero" if i % 2 == 0 else "001", "stops": row["top"] in stops, **row,
            } for i, row in enumerate(scores))
    return records


def frozen_ledger(directory: Path, cases_sha256: str) -> tuple[dict, Path]:
    evaluation = json.loads((directory / "evaluation.json").read_text())
    ledger = directory / "responses.jsonl"
    if evaluation["training"] is not None or sha256(ledger) != evaluation["responses_sha256"]:
        raise ValueError("Use the verified frozen stress ledger.")
    if cases_sha256 != evaluation["cases_sha256"]:
        raise ValueError("Cases differ from the frozen evaluation.")
    return evaluation, ledger


@torch.inference_mode()
def analyze(args) -> None:
    cases_sha256 = sha256(args.cases)
    evaluation, ledger = frozen_ledger(args.evaluation, cases_sha256)
    history, history_path = (frozen_ledger(args.history_evaluation, cases_sha256)
                             if args.history_evaluation else (evaluation, ledger))
    if any(history["identity"][key] != evaluation["identity"][key] for key in ("tokenizer", "weight_dtype")):
        raise ValueError("The model and history source must share the tokenizer and weight precision.")
    device, tokenizer, model, receipt, identity = load_for_analysis(args)
    if identity != evaluation["identity"]:
        raise ValueError("The loaded model differs from the recorded base.")
    vocab = tokenizer.tokenizer.get_vocab()
    zero, nearby = vocab["000"], vocab["001"]
    stops = stop_ids(model, tokenizer)
    rows = read_rows(ledger)
    cases = {case.id: case for case in load_cases(args.cases)}
    groups = defaultdict(list)
    for item in read_rows(history_path) if history_path != ledger else rows:
        case = cases[item["id"]]
        groups[case.group].append(Prompt(case, tokenizer.prompt(case), item["ids"][0],
                                          run_length(item["ids"], zero),
                                          tokenizer.tokenizer.encode(case.answer, add_special_tokens=False)[0]))
    if not all({row.case.stratum for row in pair} == {"periodic", "shuffled"} and len(pair) == 2
               for pair in groups.values()):
        raise ValueError("Expected one periodic and one shuffled prompt per pair.")
    sampled = random.Random(args.seed).sample(sorted(groups), args.pairs)
    background = [row for name in sampled for row in groups[name]]
    pairs = [pair for pair in groups.values()
             if any(row.recorded_zeros >= 10 for row in pair)
             and any(row.recorded_first != zero for row in pair)]
    hist = list({row.case.id: row for pair in groups.values()
                 if any(case.recorded_zeros >= 10 for case in pair) for row in pair}.values())

    if args.feedback_only or args.confirm_feedback:
        loops = [row for row in hist if row.recorded_zeros >= 10]
        records = feedback_swaps(model, loops, tokenizer, device, args.batch_size, zero, nearby, stops,
                                 confirm=args.confirm_feedback)
        args.out.mkdir(parents=True, exist_ok=False)
        path = args.out / "feedback.jsonl"
        write_rows(path, records)
        def summarize(rows):
            summary = {}
            for component in dict.fromkeys(row["component"] for row in rows):
                summary[component] = {}
                for tail in ("zero", "001"):
                    hits = [row for row in rows if row["component"] == component and row["tail"] == tail]
                    item = {
                    "n": len(hits), "stopped": sum(r["stops"] for r in hits),
                    "chose_zero": sum(r["top"] == zero for r in hits),
                    "median_zero_margin": median(r["zero_margin"] for r in hits) if hits else None,
                    }
                    if args.confirm_feedback:
                        item.update({
                            "greedy_stopped_immediately": sum(r["greedy_first"] in stops for r in hits),
                            "greedy_repeated_at_least_twice": sum(r["greedy_zero_run"] >= 2 for r in hits),
                            "greedy_repeated_to_cap": sum(r["greedy_zero_run"] == 40 for r in hits),
                        })
                    summary[component][tail] = item
            return summary

        clean = {tail: {r["id"] for r in records if r["component"] == "clean" and r["tail"] == tail
                        and (r.get("greedy_first", r["top"]) == zero if tail == "zero"
                             else r.get("greedy_first", r["top"]) in stops)}
                 for tail in ("zero", "001")}
        eligible = clean["zero"] & clean["001"]
        write_json(args.out / "feedback.json", {
            "identity": identity, "cases_sha256": evaluation["cases_sha256"],
            "frozen_ledger_sha256": evaluation["responses_sha256"], "ledger_sha256": sha256(path),
            "history_ledger_sha256": history["responses_sha256"], "history_model": history["identity"]["model"],
            "candidate_prompts": len(loops), "eligible_prompts": len(eligible),
            "results": summarize(records),
            "eligible_results": summarize([row for row in records if row["id"] in eligible]),
        })
        return

    rollout = forced_rollouts(model, background, tokenizer, device, args.batch_size, zero, nearby, stops)
    print("Finished fixed-first-token rollouts", flush=True)
    trajectories = observations(model, hist, tokenizer, device, args.batch_size, zero, stops)
    ablated = history_ablation(model, hist, tokenizer, device, args.batch_size, zero, nearby, stops)
    swapped = interchange_entry(model, pairs, tokenizer, device, args.batch_size, zero, stops) if not receipt else []
    ids = {row.case.id: row for row in hist}

    def summary(items):
        return {"n": len(items), "chose_zero": sum(item["top"] == zero for item in items),
                "median_zero_margin": median(item["zero_margin"] for item in items) if items else None}

    def subset(items, role):
        return [item for item in items if (ids[item["id"]].recorded_zeros >= 10) == (role == "loop")]

    clean = {row["id"]: row for row in swapped if row["component"] == "clean"}
    selected = {
        row.case.id for pair in pairs
        if clean and all((clean[row.case.id]["top"] == zero) == (row.recorded_zeros >= 10) for row in pair)
        for row in pair
    }
    results = {
        "identity": identity, "training": receipt, "frozen_ledger_sha256": evaluation["responses_sha256"],
        "history_ledger_sha256": history["responses_sha256"], "observed_model": evaluation["identity"]["model"],
        "cases_sha256": evaluation["cases_sha256"], "seed": args.seed, "zero_id": zero, "nearby_id": nearby,
        "observed": {name: {
            "n": sum(r["stratum"] == name for r in rows),
            "started_000": sum(r["stratum"] == name and r["ids"][0] == zero for r in rows),
            "ten_leading_000": sum(r["stratum"] == name and run_length(r["ids"], zero) >= 10 for r in rows),
        } for name in ("periodic", "shuffled")},
        "forced_rollouts": summarize_rollouts(rollout, args.seed),
        "trajectories": {
            role: {str(count): summary(subset([r for r in trajectories if r["n_zeros"] == count], role))
                   for count in (0, 1, 2, 4, 8, 16, 32)} for role in ("loop", "twin")
        },
        "ablation": {
            role: {f"{tail_name}/{access}": summary(subset([
                r for r in ablated if r["tail"] == tail_name and r["access"] == access
            ], role)) for tail_name in ("zero", "001") for access in ("all", "earlier_zeros_masked")}
            for role in ("loop", "twin")
        },
        "entry_replay_pairs": len(selected) // 2,
        "entry_candidate_pairs": len(pairs),
        "entry_swaps": {
            component: {role: {
                **summary(items),
                "median_margin_change": median(row["zero_margin"] - clean[row["id"]]["zero_margin"]
                                               for row in items),
            } for role in ("loop", "twin")
                if (items := [r for r in swapped if r["component"] == component and r["role"] == role
                              and r["id"] in selected])
            } for component in dict.fromkeys(r["component"] for r in swapped)
        },
    }
    args.out.mkdir(parents=True, exist_ok=False)
    ledgers = {"rollouts": rollout, "trajectories": trajectories, "ablation": ablated, "entry-swaps": swapped}
    for name, data in ledgers.items():
        path = args.out / f"{name}.jsonl"
        write_rows(path, data)
        results.setdefault("ledgers", {})[name] = sha256(path)
    write_json(args.out / "zero-loop.json", results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--history-evaluation", type=Path,
                        help="Select looping histories from another frozen checkpoint on the same prompts.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--pairs", type=int, default=192)
    parser.add_argument("--seed", type=int, default=82241)
    parser.add_argument("--batch-size", type=int, default=32)
    feedback = parser.add_mutually_exclusive_group()
    feedback.add_argument("--feedback-only", action="store_true",
                          help="Scan attention and MLP contribution swaps at the eighth answer token.")
    feedback.add_argument("--confirm-feedback", action="store_true",
                          help="Confirm the fixed block-zero MLP edit and random control with greedy continuations.")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--device", type=cuda_selector, default="cuda")
    args = parser.parse_args()
    if args.revision is None:
        args.revision = MODEL_REVISIONS.get(args.model)
    if args.pairs < 1 or args.batch_size < 1:
        parser.error("Use positive pair and batch counts.")
    if (args.feedback_only or args.confirm_feedback) and args.run is not None:
        parser.error("The feedback scan uses the frozen checkpoint.")
    analyze(args)


if __name__ == "__main__":
    main()
