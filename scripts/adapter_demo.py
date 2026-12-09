"""Replay one archived loop prompt with the frozen checkpoint and both adapters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from numeric_stop import BASE_MODEL, BASE_REVISION
from numeric_stop.__main__ import cuda_selector
from numeric_stop.artifacts import ROOT, verified_adapters
from numeric_stop.data import Case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters-dir", required=True, type=Path, help="Directory with native/ and digit/.")
    parser.add_argument("--device", type=cuda_selector, default="cuda")
    parser.add_argument("--offline", action="store_true", help="Use the pinned Hub snapshot already cached locally.")
    args = parser.parse_args()
    adapters = verified_adapters(args.adapters_dir)
    example = json.loads((ROOT / "data/loop-example.json").read_text(encoding="utf-8"))
    case = Case(**example["case"])

    import torch

    from numeric_stop.model import NumericTokenizer, load_model, require_native_cuda, stop_ids
    from numeric_stop.zero_loop import Prompt, forced_rollouts

    device = require_native_cuda(args.device)
    tokenizer = NumericTokenizer.load(BASE_MODEL, BASE_REVISION, local_files_only=args.offline)
    decoder = tokenizer.tokenizer
    zero = decoder.encode("000", add_special_tokens=False)
    if zero != [example["forced_id"]]:
        raise RuntimeError("The supplied token does not match the archived case.")
    prompt = Prompt(case, tokenizer.prompt(case), zero[0], len(example["frozen_unaided_ids"]),
                    decoder.encode(case.answer, add_special_tokens=False)[0])
    print(case.question, flush=True)
    print(f"Expected answer {case.answer}. The replay supplies one incorrect 000 first.", flush=True)

    matches = []
    for arm, folder in {"frozen": None, **adapters}.items():
        model = load_model(BASE_MODEL, BASE_REVISION, device, folder, local_files_only=args.offline).eval()
        with torch.inference_mode():
            result, = forced_rollouts(
                model, [prompt], tokenizer, device, 1, zero[0],
                decoder.encode("001", add_special_tokens=False)[0], stop_ids(model, tokenizer),
                conditions=("zero",),
            )
        expected = example["expected"][arm]
        matched = all(result[key] == value for key, value in expected.items())
        matches.append(matched)
        print(json.dumps({
            "arm": arm,
            "completion_after_forced_token": decoder.decode(result["generated_ids"]),
            "new_leading_000_tokens": result["next_zero_run"],
            "archived_new_leading_000_tokens": expected["next_zero_run"],
            "matches_archived_replay": matched,
        }), flush=True)
        del model
        torch.cuda.empty_cache()

    if not all(matches):
        raise SystemExit("At least one live rollout differed from the archived token trace.")


if __name__ == "__main__":
    main()
