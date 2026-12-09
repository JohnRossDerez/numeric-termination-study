"""Train and evaluate matched Llama adapters."""
from __future__ import annotations

import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import torch
from transformers import GenerationConfig, set_seed

from .data import load_cases, sha256, write_json, write_rows
from .metrics import by_stratum, by_width, classify, longest_examples, summarize
from .model import (
    NumericTokenizer, audit_tokenization, labeled_batch, left_pad, load_model,
    numeric_and_stop_loss, require_native_cuda, stop_ids,
)


def model_identity(args, tokenizer: NumericTokenizer, model) -> dict:
    local = Path(args.model)
    files = {}
    if local.is_dir():
        weights = sorted((*local.glob("model*.safetensors"), *local.glob("pytorch_model*.bin")))
        if not weights:
            raise ValueError("Local model identity requires Transformers weight files in the snapshot.")
        files = {path.name: sha256(path) for path in (local / "config.json", *weights)}
    parameter = next(model.parameters())
    return {
        "model": args.model, "revision": getattr(model.config, "_commit_hash", None) or args.revision,
        "local_file_hashes": files,
        "tokenizer": tokenizer.fingerprint, "weight_dtype": str(parameter.dtype),
        "attention_backend": model.config._attn_implementation,
        "gpu": torch.cuda.get_device_name(parameter.device),
        "compute_capability": list(torch.cuda.get_device_capability(parameter.device)),
        "software": {name: version(name) for name in ("torch", "transformers", "peft", "accelerate")},
    }


def train(args) -> None:
    from peft import LoraConfig, TaskType, get_peft_model
    from torch.utils.data import DataLoader

    set_seed(args.seed)
    device = require_native_cuda(args.device)
    tokenizer = NumericTokenizer.load(args.model, args.revision)
    base = load_model(args.model, args.revision, device)
    identity = model_identity(args, tokenizer, base)
    tokenization_audit = audit_tokenization(tokenizer, device, stop_ids(base, tokenizer))
    print(json.dumps({"tokenization_audit": tokenization_audit}), flush=True)
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.rank, lora_alpha=2 * args.rank,
        target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
    ))
    examples = [tokenizer.encode(case, args.encoding) for case in load_cases(args.cases)]
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True, generator=generator,
                        collate_fn=lambda batch: labeled_batch(batch, tokenizer, device))
    batches = iter(loader)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=False)
    metrics = []
    examples_seen = 0
    checkpoints = set(args.checkpoint_at)
    train_settings = {
        "identity": identity, "encoding": args.encoding, "cases_sha256": sha256(args.cases),
        "batch_size": args.batch_size, "accumulate": args.accumulate, "rank": args.rank,
        "lr": args.lr, "seed": args.seed, "stop_weight": args.stop_weight,
        "supervised_stop_id": tokenizer.eot, "tokenization_audit": tokenization_audit,
    }

    def save_run(directory: Path, step: int, seen: int) -> None:
        adapter = directory / "adapter"
        model.save_pretrained(adapter)
        write_rows(directory / "training.jsonl", metrics)
        write_json(directory / "train.json", {
            **train_settings, "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
            "updates": step, "examples_seen": seen,
        })

    started = monotonic()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_losses = []
        for _ in range(args.accumulate):
            try:
                inputs, labels = next(batches)
            except StopIteration:
                batches = iter(loader)
                inputs, labels = next(batches)
            logits = model(**inputs, use_cache=False, logits_to_keep=labels.shape[1] + 1).logits[:, :-1]
            answer_loss, stop_loss = numeric_and_stop_loss(logits, labels)
            objective = answer_loss + args.stop_weight * stop_loss
            if not torch.isfinite(objective):
                raise RuntimeError(f"Non-finite objective at update {step}.")
            (objective / args.accumulate).backward()
            step_losses.append(torch.stack([answer_loss.detach(), stop_loss.detach()]))
            examples_seen += labels.shape[0]
        optimizer.step()
        answer_ce, stop_ce = torch.stack(step_losses).mean(0).tolist()
        record = {"step": step, "answer_ce": answer_ce, "stop_ce": stop_ce, "examples_seen": examples_seen}
        metrics.append(record)
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(json.dumps(record), flush=True)
        if step in checkpoints:
            save_run(args.out / "checkpoints" / f"step-{step}", step, examples_seen)
    save_run(args.out, args.steps, examples_seen)
    print(json.dumps({
        "seconds_per_update": (monotonic() - started) / args.steps,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }), flush=True)


def load_for_analysis(args):
    device = require_native_cuda(args.device)
    tokenizer = NumericTokenizer.load(args.model, args.revision)
    receipt = None
    adapter = args.run / "adapter" if args.run else None
    if args.run:
        receipt = json.loads((args.run / "train.json").read_text())
        if receipt["adapter_sha256"] != sha256(adapter / "adapter_model.safetensors"):
            raise ValueError("Adapter bytes do not match the training receipt.")
    model = load_model(args.model, args.revision, device, adapter).eval()
    identity = model_identity(args, tokenizer, model)
    if receipt and receipt["identity"] != identity:
        raise ValueError("Model identity or precision differs from training.")
    return device, tokenizer, model, receipt, identity


@torch.inference_mode()
def evaluate(args) -> None:
    cases = load_cases(args.cases)
    device, tokenizer, model, receipt, identity = load_for_analysis(args)
    stops = stop_ids(model, tokenizer)
    tokenization_audit = audit_tokenization(tokenizer, device, stops)
    print(json.dumps({"tokenization_audit": tokenization_audit}), flush=True)
    generation = GenerationConfig(
        max_new_tokens=args.max_new_tokens, do_sample=False, eos_token_id=stops,
        pad_token_id=tokenizer.pad, use_cache=True,
    )
    rows = []
    for start in range(0, len(cases), args.batch_size):
        batch = cases[start:start + args.batch_size]
        inputs = left_pad([tokenizer.prompt(case) for case in batch], tokenizer.pad, device)
        outputs = model.generate(**inputs, generation_config=generation)
        suffixes = outputs[:, inputs["input_ids"].shape[1]:].tolist()
        for case, ids in zip(batch, suffixes, strict=True):
            stop_at = next((i for i, token in enumerate(ids) if token in stops), None)
            visible_ids = ids if stop_at is None else ids[:stop_at]
            prefixes = [tokenizer.tokenizer.decode(visible_ids[:i], clean_up_tokenization_spaces=False)
                        for i in range(1, len(visible_ids) + 1)]
            pieces = [tokenizer.tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in visible_ids]
            numeric_widths = [len(piece) for piece in pieces if piece.isascii() and piece.isdecimal()]
            rows.append({
                **asdict(case), **classify(case.answer, prefixes),
                "raw": prefixes[-1] if prefixes else "", "pieces": pieces,
                "ids": ids if stop_at is None else ids[:stop_at + 1],
                "stop_id": None if stop_at is None else ids[stop_at], "capped": stop_at is None,
                "single_digit_tokens": numeric_widths.count(1), "numeric_tokens": len(numeric_widths),
            })
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "responses.jsonl", rows)
    write_json(args.out / "evaluation.json", {
        "identity": identity, "training": receipt, "cases_sha256": sha256(args.cases),
        "responses_sha256": sha256(args.out / "responses.jsonl"), "stop_ids": stops,
        "tokenization_audit": tokenization_audit,
        "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
        "all": summarize(rows), "by_width": by_width(rows), "by_stratum": by_stratum(rows),
        "longest_leading_examples": longest_examples(rows),
        "single_digit_tokens": sum(r["single_digit_tokens"] for r in rows),
        "numeric_tokens": sum(r["numeric_tokens"] for r in rows),
    })
    print(json.dumps(summarize(rows)), flush=True)
