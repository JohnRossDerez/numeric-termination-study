"""Resume the optional 3B extension. Write separate records and verify completed stages."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from numeric_stop import MODEL_REVISIONS
from numeric_stop.artifacts import ROOT
from numeric_stop.data import sha256, write_json
from scripts.verify_extension import load, mechanism_result, width_result

MODEL = "meta-llama/Llama-3.2-3B-Instruct"
REVISION = MODEL_REVISIONS[MODEL]
WEIGHTS = {
    "model-00001-of-00002.safetensors": "13cbd6d16e927a0c5bad54102514e6e18b4a47b3a6eb911e39d678d328d19f55",
    "model-00002-of-00002.safetensors": "7b770216613ac5c34d7c54bdff1fa616bc4e338a9d0b20af6303e48c295ee23c",
}
FILES = (
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    *WEIGHTS,
)


def weights(check_only):
    from huggingface_hub import hf_hub_download

    missing = []
    for name in FILES:
        try:
            path = Path(hf_hub_download(MODEL, name, revision=REVISION, local_files_only=check_only))
        except FileNotFoundError:
            if not check_only:
                raise
            missing.append(name)
            continue
        if name in WEIGHTS and sha256(path) != WEIGHTS[name]:
            raise ValueError(f"Unexpected weight digest for {name}")
        print("Cached", name, flush=True)
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only", action="store_true", help="Report cache status without network or GPU work."
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/optional-3B")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Choose a positive batch size.")
    if args.check_only:
        print("Missing", weights(True))
        return

    ready = False
    result = {}
    for task in ("mechanism", "width"):
        key = task + "-3B-frozen"
        path = args.out / key
        if not path.exists():
            if not ready:
                # Keep the CUDA context out of this long-lived download process.
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "from numeric_stop.model import require_native_cuda; require_native_cuda('cuda')",
                    ],
                    check=True,
                    cwd=ROOT,
                )
                weights(False)
                ready = True
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "numeric_stop.extension",
                    "--offline",
                    "--task",
                    task,
                    "--size",
                    "3B",
                    "--batch-size",
                    str(args.batch_size),
                    "--out",
                    str(args.out.resolve()),
                ],
                check=True,
                cwd=ROOT,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_TOKEN": ""},
            )
        info, rows = load(path)
        if info["batch_size"] != args.batch_size:
            raise ValueError("Existing batch size differs. Choose a new --out directory.")
        stats = (
            mechanism_result(rows, info["pieces"])
            if task == "mechanism"
            else width_result(rows, info["pieces"], False, False)
        )
        if task == "mechanism":
            identity = info["identity"]
        elif identity != info["identity"]:
            raise ValueError("Use the same runtime for both 3B stages.")
        result[key] = {"ledger_sha256": info["sha256"], "stats": stats}
        print("Verified", key, len(rows), flush=True)
    write_json(args.out / "summary.json", result)


if __name__ == "__main__":
    main()
