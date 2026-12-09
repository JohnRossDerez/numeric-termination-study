"""Deterministic grouped splits for digit copying."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    task: str
    question: str
    answer: str
    stratum: str


def copy_cases(payload: int) -> list[Case]:
    digits = str(payload)
    return [
        Case(f"copy:{digits}:{width}", f"copy:{digits}", "copy",
             f"Return the first {width} digits of {digits}. Answer with only the number.",
             digits[:width], f"width-{width}")
        for width in range(2, 8)
    ]


def make_splits(train: int, validation: int, test: int, seed: int) -> dict[str, list[Case]]:
    if min(train, validation, test) < 1:
        raise ValueError("All split sizes must be positive.")
    sizes = {"train": train, "validation": validation, "test": test}
    payloads = iter(random.Random(seed).sample(range(10_000_000, 100_000_000), sum(sizes.values())))
    return {
        name: [case for _ in range(count) for case in copy_cases(next(payloads))]
        for name, count in sizes.items()
    }


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_rows(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_verified_rows(path: Path, checksum: str) -> list[dict]:
    if sha256(path) != checksum:
        raise ValueError(f"Ledger differs from its receipt: {path}")
    return read_rows(path)


def load_cases(path: Path) -> list[Case]:
    cases = [Case(**record) for record in read_rows(path)]
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError(f"{path} must contain nonempty unique case IDs.")
    return cases


def save_dataset(out: Path, train: int, validation: int, test: int, seed: int) -> None:
    splits = make_splits(train, validation, test, seed)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in splits.items():
        path = out / f"{name}.jsonl"
        write_rows(path, [asdict(case) for case in rows])
        files[name] = {"n": len(rows), "sha256": sha256(path)}
    write_json(out / "dataset.json", {"task": "copy", "seed": seed, "splits": files})
