"""Character and token boundary metrics, paired by held-out prompt."""
from __future__ import annotations

import random
import re
from collections import defaultdict

LEADING = re.compile(r"\s*([0-9]+)")
LEADING_DECIMAL = re.compile(r"\s*([0-9]+(?:\.[0-9]+)?)")
DIGIT_RUN = re.compile(r"[0-9]+")


def leading_digits(raw: str) -> str:
    match = LEADING.match(raw)
    return match[1] if match else ""


def classify(answer: str, prefixes: list[str]) -> dict:
    raw = prefixes[-1] if prefixes else ""
    leading = leading_digits(raw)
    decimal = "." in answer
    match = LEADING_DECIMAL.match(raw) if decimal else None
    numeral = match[1] if match else leading
    aligned = next((index for index, prefix in enumerate(prefixes) if prefix.strip() == answer), None)
    has_extra = numeral.startswith(answer) and len(numeral) > len(answer)
    longest = max(map(len, DIGIT_RUN.findall(raw)), default=0)
    form = r"(?:0|[1-9][0-9]*)\.[0-9]{2}" if decimal else r"[1-9][0-9]*"
    return {
        "exact": raw.strip() == answer,
        "correct_character_prefix": numeral.startswith(answer),
        "aligned_prefix_reached": aligned is not None,
        "within_token_overshoot": has_extra and aligned is None,
        "continued_after_answer": has_extra and aligned is not None,
        "extra_digits": len(numeral) - len(answer) if has_extra else 0,
        "leading_digit_run": len(leading),
        "longest_digit_run": longest,
        "run_30": longest >= 30,
        "over_seven": len(leading) > 7,
        "shorter_numeral": bool(numeral) and len(numeral) < len(answer),
        "malformed": re.fullmatch(form, raw.strip()) is None,
    }


FIELDS = ("exact", "correct_character_prefix", "aligned_prefix_reached", "within_token_overshoot",
          "continued_after_answer", "shorter_numeral", "malformed", "over_seven", "run_30", "capped")


def leading_width(row: dict) -> int:
    # Accept ledgers written before the leading run length was recorded.
    width = row.get("leading_digit_run")
    return len(leading_digits(row["raw"])) if width is None else width


def summarize(rows: list[dict]) -> dict:
    widths = [leading_width(row) for row in rows]
    return {
        "n": len(rows),
        **{key: sum(row[key] for row in rows) for key in FIELDS},
        "leading_run_30": sum(width >= 30 for width in widths),
        "max_leading_digits": max(widths, default=0),
        "max_consecutive_digits": max((row["longest_digit_run"] for row in rows), default=0),
    }


def longest_examples(rows: list[dict], limit: int = 5) -> list[dict]:
    ranked = sorted(rows, key=lambda row: (leading_width(row), row["longest_digit_run"]), reverse=True)
    fields = ("id", "question", "answer", "raw", "ids", "pieces", "leading_digit_run",
              "longest_digit_run", "stop_id", "capped")
    return [{field: row[field] for field in fields} for row in ranked[:limit]]


def answer_width(row: dict) -> int:
    return len(row["answer"].split(".")[0])


def by_width(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[answer_width(row)].append(row)
    return {str(width): summarize(groups[width]) for width in sorted(groups)}


def by_stratum(rows: list[dict]) -> dict:
    strata = sorted({row["stratum"] for row in rows})
    return {stratum: summarize([row for row in rows if row["stratum"] == stratum])
            for stratum in strata}


def bootstrap_delta(pairs: list[tuple[dict, dict]], metric: str, iterations: int, seed: int) -> dict:
    grouped: dict[str, list[int]] = defaultdict(list)
    for native, digit in pairs:
        grouped[native["group"]].append(int(digit[metric]) - int(native[metric]))
    if not grouped:
        return {"n": 0, "delta": None, "interval_95": None}
    totals = [(sum(values), len(values)) for values in grouped.values()]
    rng = random.Random(seed)
    draws = []
    for _ in range(iterations):
        sample = rng.choices(totals, k=len(totals))
        draws.append(sum(delta for delta, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return {
        "n": len(pairs),
        "delta": sum(delta for delta, _ in totals) / len(pairs),
        "interval_95": [draws[int((iterations - 1) * p)] for p in (0.025, 0.975)],
    }
