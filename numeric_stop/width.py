"""Design shared by CUDA generation and the standard-library audit."""

import json
from collections import Counter
from dataclasses import replace

from .artifacts import ROOT
from .data import Case, load_cases
from .stress import PAYLOAD, QUESTION, stress_cases

WIDTHS = (6, 7, 8)
PLANS = ROOT / "evidence/extension"
REPLICATION_WIDTHS = (6, 7, 8, 9)
SEED = 20261212
MOTIFS = 1000


def request(case: Case, width: int) -> Case:
    digits = PAYLOAD.fullmatch(case.question)[1]
    return replace(
        case,
        id=f"{case.id}:{width}",
        answer=digits[:width],
        question=QUESTION.format(width=width, payload=digits),
    )


def matched_cases(replication=False) -> list[Case]:
    excluded = {
        r.group for name in ("original", "fresh") for r in load_cases(ROOT / f"data/{name}.jsonl")
    }
    if len(excluded) != 4500:
        raise ValueError("Unexpected size of prior benchmark.")
    widths, count, seed = WIDTHS, MOTIFS, SEED
    if replication:
        excluded.update(c.group for c in matched_cases())
        widths, count, seed = REPLICATION_WIDTHS, 500, 20261214
    candidates = stress_cases(count + 100, seed)
    rows = []
    for a, b in zip(candidates[::2], candidates[1::2], strict=True):
        if a.group in excluded:
            continue
        x, y = (PAYLOAD.fullmatch(r.question)[1] for r in (a, b))
        if (
            x[:9] != y[:9]
            or Counter(x) != Counter(y)
            or a.group != b.group
            or (a.stratum, b.stratum) != ("shuffled", "periodic")
        ):
            raise ValueError(a.id)
        rows.extend(request(c, w) for c in (a, b) for w in widths)
        if len(rows) == 2 * len(widths) * count:
            return rows
    raise ValueError("Insufficient unused motifs.")


def original_loops() -> list[Case]:
    ids = json.loads((ROOT / "evidence/archive/loop-ids.json").read_text(encoding="utf-8"))
    selected = set(ids)
    rows = [c for c in load_cases(ROOT / "data/original.jsonl") if c.id in selected]
    if len(rows) != 105 or [c.id for c in rows] != ids or len({r.group for r in rows}) != 87:
        raise ValueError("Expected 105 original archived loop prompts in benchmark order.")
    return rows
