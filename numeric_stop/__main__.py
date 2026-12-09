"""Command-line entry points for the numeric stopping experiment."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from . import BASE_MODEL, MODEL_REVISIONS
from .data import save_dataset


def positive(number: str) -> int:
    value = int(number)
    if value < 1:
        raise argparse.ArgumentTypeError("Must be positive.")
    return value


def cuda_selector(value: str) -> str:
    if not re.fullmatch(r"cuda(?::[0-9]+)?", value):
        raise argparse.ArgumentTypeError("Choose a CUDA device such as cuda or cuda:0.")
    return value


def common(command, analysis=False, *, cases=True):
    command.add_argument("--model", default=BASE_MODEL, help="Model ID or local Transformers snapshot.")
    command.add_argument("--revision", help="Defaults to a pinned revision for the official checkpoint.")
    command.add_argument("--device", type=cuda_selector, default="cuda")
    if cases:
        command.add_argument("--cases", required=True, type=Path)
    command.add_argument("--out", required=True, type=Path)
    if analysis:
        command.add_argument("--run", type=Path, help="Load a completed LoRA run. Omit for frozen inference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("data", help="Write deterministic train, validation and test splits.")
    data.add_argument("--train", type=positive, default=600)
    data.add_argument("--validation", type=positive, default=60)
    data.add_argument("--test", type=positive, default=1000)
    data.add_argument("--seed", type=int, default=97531)
    data.add_argument("--out", type=Path, required=True)

    stress_data = commands.add_parser("stress-data", help="Generate paired periodic and shuffled copy prompts.")
    stress_data.add_argument("--pairs", type=positive, default=3000)
    stress_data.add_argument("--seed", type=int, default=19973)
    stress_data.add_argument("--out", type=Path, required=True)
    stress_report = commands.add_parser("stress-report", help="Score severe digit runs on paired stress prompts.")
    stress_report.add_argument("--evaluation", type=Path, required=True)
    stress_report.add_argument("--iterations", type=positive, default=2000)
    stress_report.add_argument("--seed", type=int, default=315)
    stress_report.add_argument("--out", type=Path, required=True)

    train_args = commands.add_parser("train", help="Train a response-only LoRA adapter.")
    common(train_args)
    train_args.add_argument("--encoding", choices=("native", "digit"), required=True)
    train_args.add_argument("--steps", type=positive, default=1000)
    train_args.add_argument("--checkpoint-at", type=positive, nargs="+", default=[],
                            help="Save intermediate adapters for evaluation at these optimizer updates.")
    train_args.add_argument("--batch-size", type=positive, default=4)
    train_args.add_argument("--accumulate", type=positive, default=8)
    train_args.add_argument("--rank", type=positive, default=8)
    train_args.add_argument("--lr", type=float, default=2e-4)
    train_args.add_argument("--stop-weight", type=float, default=0.25)
    train_args.add_argument("--seed", type=int, default=42)

    eval_args = commands.add_parser("evaluate", help="Write raw greedy responses and stopping metrics.")
    common(eval_args, analysis=True)
    eval_args.add_argument("--batch-size", type=positive, default=32)
    eval_args.add_argument("--max-new-tokens", type=positive, default=48)

    args = parser.parse_args()
    if args.command == "data":
        save_dataset(args.out, args.train, args.validation, args.test, args.seed)
        return
    if args.command in ("stress-data", "stress-report"):
        from .stress import report_stress, save_stress

        {"stress-data": save_stress, "stress-report": report_stress}[args.command](args)
        return
    from .experiment import evaluate, train

    if args.revision is None:
        args.revision = MODEL_REVISIONS.get(args.model)
    if args.command == "train":
        if not 0 <= args.stop_weight < float("inf") or not 0 < args.lr < float("inf"):
            parser.error("Learning rate must be positive and stop weight nonnegative. Both must be finite.")
        if any(step >= args.steps for step in args.checkpoint_at):
            parser.error("Intermediate checkpoint steps must be less than --steps.")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
