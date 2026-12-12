"""Run the matched-width experiment or original-prompt mechanism probes."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import GenerationConfig

from . import BASE_MODEL, MODEL_REVISIONS
from .__main__ import positive
from .artifacts import verified_adapters
from .data import sha256, write_json, write_rows
from .experiment import model_identity
from .model import NumericTokenizer, left_pad, load_model, require_native_cuda, stop_ids
from .width import PLANS, REPLICATION_WIDTHS, WIDTHS, matched_cases

MODELS = {"1B": BASE_MODEL, "3B": "meta-llama/Llama-3.2-3B-Instruct"}


def check_tokens(tokenizer, rows, prompts, requested):
    widths = [tokenizer.tokenizer.encode(str(w), add_special_tokens=False) for w in requested]
    if any(len(ids) != 1 for ids in widths):
        raise ValueError("Widths must be single tokens.")
    for i in range(0, len(rows), len(widths)):
        columns = zip(*prompts[i : i + len(widths)], strict=True)
        differences = [v for v in columns if len(set(v)) > 1]
        if differences != [tuple(w[0] for w in widths)]:
            raise ValueError(f"Only the request token should change for {rows[i].id}.")


@torch.inference_mode()
def measure_width(model, tokenizer, device, stops, batch_size, tokens, replication=False):
    cases = matched_cases(replication)
    prompts = [tokenizer.prompt(c) for c in cases]
    check_tokens(tokenizer, cases, prompts, REPLICATION_WIDTHS if replication else WIDTHS)
    config = GenerationConfig(
        do_sample=False,
        use_cache=True,
        max_new_tokens=48,
        eos_token_id=stops,
        pad_token_id=tokenizer.pad,
    )
    rows = []
    zero = tokens["000"]
    for start in range(0, len(cases), batch_size):
        batch = prompts[start : start + batch_size]
        unforced = left_pad(batch, tokenizer.pad, device)
        generated = model.generate(**unforced, generation_config=config)
        generated = generated[:, unforced["input_ids"].size(1) :].tolist()
        fixed = left_pad([p + [zero, zero] for p in batch], tokenizer.pad, device)
        scores = model(**fixed, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        top = scores.argmax(-1).tolist()
        delta = (scores[:, zero] - scores[:, stops].amax(-1)).tolist()
        if replication:
            three = left_pad([p + [zero] * 3 for p in batch], tokenizer.pad, device)
            after_three = (
                model(**three, use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .float()
                .argmax(-1)
                .tolist()
            )
        for i, ids in enumerate(generated):
            end = next((j + 1 for j, t in enumerate(ids) if t in stops), len(ids))
            rows.append(
                {
                    "id": cases[start + i].id,
                    "ids": ids[:end],
                    "after_two": top[i],
                    "triple_minus_stop": delta[i],
                }
            )
            if replication:
                rows[-1]["after_three"] = after_three[i]
        if start % (20 * batch_size) == 0 or len(rows) == len(cases):
            print(f"{len(rows)}/{len(cases)}", flush=True)
    return rows


def save(directory, info, rows, tokenizer):
    directory.parent.mkdir(parents=True, exist_ok=True)
    ids = set()
    for row in rows:
        ids.update(row.get("ids", []))
        for name in ("top", "after_two", "after_three"):
            if name in row:
                ids.add(row[name])
    decoder = tokenizer.tokenizer
    info["pieces"] = {
        str(i): decoder.decode([i], clean_up_tokenization_spaces=False) for i in sorted(ids)
    }
    info["n"] = len(rows)
    # Expose a stage to the resume command only when both files are complete.
    with TemporaryDirectory(dir=directory.parent) as work:
        stage = Path(work) / directory.name
        stage.mkdir()
        path = stage / "records.jsonl"
        write_rows(path, rows)
        info["sha256"] = sha256(path)
        write_json(stage / "receipt.json", info)
        stage.rename(directory)
    print(directory, len(rows), info["sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=MODELS, required=True)
    parser.add_argument("--task", choices=("width", "mechanism", "replication"), required=True)
    parser.add_argument(
        "--adapters-dir", type=Path, help="Also run both published 1B adapters for width."
    )
    parser.add_argument("--batch-size", type=positive, default=32)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.adapters_dir and (args.size != "1B" or args.task != "width"):
        parser.error("Published adapters are for the 1B width comparison only.")
    device = require_native_cuda("cuda")
    args.model = MODELS[args.size]
    args.revision = MODEL_REVISIONS[args.model]
    tokenizer = NumericTokenizer.load(args.model, args.revision, local_files_only=args.offline)
    tokens = {s: tokenizer.tokenizer.get_vocab()[s] for s in ("0", "00", "000", "001")}
    if tokens != {"000": 931, "00": 410, "0": 15, "001": 4119}:
        raise ValueError("Unexpected digit vocabulary.")
    arms = {"frozen": None}
    if args.adapters_dir:
        arms.update(verified_adapters(args.adapters_dir))
    for arm, adapter in arms.items():
        dest = args.out / f"{args.task}-{args.size}-{arm}"
        if dest.exists():
            raise FileExistsError(dest)
        print("Loading", args.size, arm, flush=True)
        model = load_model(
            args.model, args.revision, device, adapter, local_files_only=args.offline
        ).eval()
        identity = model_identity(args, tokenizer, model)
        if (
            identity["revision"] != args.revision
            or identity["weight_dtype"] != "torch.bfloat16"
            or identity["attention_backend"] != "sdpa"
        ):
            raise ValueError(identity)
        stops = stop_ids(model, tokenizer)
        info = {
            "identity": identity,
            "arm": arm,
            "task": args.task,
            "tokens": tokens,
            "stops": stops,
            "batch_size": args.batch_size,
            "plan_sha256": sha256(PLANS / "EXTENSION.md"),
            "adapter_sha256": sha256(adapter / "adapter_model.safetensors") if adapter else None,
        }
        if args.task in ("width", "replication"):
            if args.task == "replication":
                info["replication_sha256"] = sha256(PLANS / "REPLICATION.md")
            rows = measure_width(
                model, tokenizer, device, stops, args.batch_size, tokens, args.task == "replication"
            )
        else:
            from .mechanism import measure_mechanism

            rows = measure_mechanism(model, tokenizer, device, stops, args.batch_size, tokens)
        save(dest, info, rows, tokenizer)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
