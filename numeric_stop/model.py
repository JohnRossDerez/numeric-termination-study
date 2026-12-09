"""Llama chat rendering, explicit answer labels, and model loading."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast
from torch.nn import functional as F

from .data import Case, copy_cases

IGNORE = -100
CHAT_DATE = "26 Jul 2024"


@dataclass(frozen=True)
class Encoded:
    prompt: list[int]
    answer: list[int]


@dataclass(frozen=True)
class NumericTokenizer:
    tokenizer: PreTrainedTokenizerFast
    digit_ids: dict[str, int]
    eot: int
    pad: int

    @classmethod
    def load(cls, model: str, revision: str | None, *, local_files_only: bool = False) -> NumericTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
            model, revision=revision, use_fast=True, local_files_only=local_files_only,
        )
        vocabulary = tokenizer.get_vocab()
        digit_ids = {str(digit): vocabulary[str(digit)] for digit in range(10)}
        if any(tokenizer.decode([token]) != digit for digit, token in digit_ids.items()):
            raise ValueError("The tokenizer must contain literal single-digit pieces.")
        return cls(tokenizer, digit_ids, vocabulary["<|eot_id|>"], vocabulary["<|finetune_right_pad_id|>"])

    @property
    def fingerprint(self) -> str:
        config = self.tokenizer.backend_tokenizer.to_str() + (self.tokenizer.chat_template or "")
        return sha256(config.encode()).hexdigest()

    def prompt(self, case: Case) -> list[int]:
        messages = [{"role": "user", "content": case.question}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, date_string=CHAT_DATE,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode(self, case: Case, encoding: str) -> Encoded:
        prefix = self.prompt(case)
        native = self.tokenizer.encode(case.answer, add_special_tokens=False)
        messages = [{"role": "user", "content": case.question}, {"role": "assistant", "content": case.answer}]
        full = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, date_string=CHAT_DATE,
        )
        expected = [*prefix, *native, self.eot]
        if self.tokenizer.encode(full, add_special_tokens=False)[:len(expected)] != expected:
            raise ValueError(f"Native chat template does not preserve the supervised boundary for {case.id}.")
        answer = native if encoding == "native" else [
            self.tokenizer.convert_tokens_to_ids(piece) if piece == "." else self.digit_ids[piece]
            for piece in case.answer
        ]
        if self.tokenizer.decode(answer, clean_up_tokenization_spaces=False) != case.answer:
            raise ValueError(f"Answer tokens do not round-trip for {case.id}.")
        return Encoded(prefix, answer)


def left_pad(rows: list[list[int]], pad: int, device: torch.device) -> dict[str, torch.Tensor]:
    width = max(map(len, rows))
    ids = [[pad] * (width - len(row)) + row for row in rows]
    mask = [[0] * (width - len(row)) + [1] * len(row) for row in rows]
    return {"input_ids": torch.tensor(ids, device=device), "attention_mask": torch.tensor(mask, device=device)}


def labeled_batch(
    rows: list[Encoded], tokenizer: NumericTokenizer, device: torch.device
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    sequences = [[*row.prompt, *row.answer, tokenizer.eot] for row in rows]
    inputs = left_pad(sequences, tokenizer.pad, device)
    keep = max(len(row.answer) for row in rows) + 1
    targets = [[IGNORE] * (keep - len(row.answer) - 1) + row.answer + [tokenizer.eot] for row in rows]
    inputs["position_ids"] = (inputs["attention_mask"].cumsum(-1) - 1).clamp_min(0)
    return inputs, torch.tensor(targets, device=device)


def numeric_and_stop_loss(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    losses = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none", ignore_index=IGNORE)
    digit_mask = targets[:, :-1].ne(IGNORE)
    answer_loss = (losses[:, :-1].sum(-1) / digit_mask.sum(-1)).mean()
    return answer_loss, losses[:, -1].mean()


def require_native_cuda(selector: str) -> torch.device:
    """Keep the two arms on an identical native BF16 CUDA path."""
    device = torch.device(selector)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Model execution requires a CUDA GPU with native BF16 support.")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {index} is unavailable.")
    device = torch.device("cuda", index)
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError(f"{device} lacks native BF16 support.")
    return device


def load_model(model: str, revision: str | None, device: torch.device, adapter: Path | None = None,
               *, local_files_only: bool = False):
    # Fixed backend and base-weight precision for the controlled comparison.
    base = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device}, local_files_only=local_files_only,
    )
    if adapter is not None:
        from peft import PeftModel
        return PeftModel.from_pretrained(base, adapter, local_files_only=local_files_only)
    return base


def stop_ids(model, tokenizer: NumericTokenizer) -> list[int]:
    configured = model.generation_config.eos_token_id
    ids = [configured] if isinstance(configured, int) else list(configured or [])
    return sorted({*ids, tokenizer.eot})


def audit_tokenization(tokenizer: NumericTokenizer, device: torch.device, accepted_stops: list[int]) -> dict:
    """Verify the answer boundary, including the causal shift in a padded batch."""
    if tokenizer.pad in accepted_stops or tokenizer.eot not in accepted_stops:
        raise ValueError("Inference must accept the supervised turn-end ID and keep padding separate.")
    cases = copy_cases(47291865)
    native = [tokenizer.encode(case, "native") for case in cases]
    digit = [tokenizer.encode(case, "digit") for case in cases]
    rows = native + digit
    batch, labels = labeled_batch(rows, tokenizer, device)
    input_ids = batch["input_ids"].tolist()
    attention = batch["attention_mask"].tolist()
    targets = labels.tolist()
    for row, ids, mask, target in zip(rows, input_ids, attention, targets, strict=True):
        real_start = mask.index(1)
        if ids[real_start:] != [*row.prompt, *row.answer, tokenizer.eot]:
            raise ValueError("The padded training input changed the prompt or answer.")
        answer_start = real_start + len(row.prompt)
        active = [(index, token) for index, token in enumerate(target, start=len(ids) - len(target))
                  if token != IGNORE]
        expected = list(enumerate([*row.answer, tokenizer.eot], start=answer_start))
        if active != expected or answer_start <= real_start:
            raise ValueError("Active labels must cover the answer and one turn-end, after the prompt.")
        if any(ids[position] != token or mask[position - 1] != 1 for position, token in active):
            raise ValueError("The causal training shift or its attention mask is misaligned.")

    examples = []
    decoder = tokenizer.tokenizer
    for case, chunked, unchunked in zip(cases, native, digit, strict=True):
        if chunked.prompt != unchunked.prompt:
            raise ValueError("The training encodings changed the input prompt IDs.")
        native_pieces = [decoder.decode([token], clean_up_tokenization_spaces=False)
                         for token in chunked.answer]
        expected = [case.answer[i:i + 3] for i in range(0, len(case.answer), 3)]
        if native_pieces != expected:
            raise ValueError(f"Expected native Llama chunks {expected}, got {native_pieces}.")
        examples.append({
            "answer": case.answer, "native_pieces": native_pieces,
            "native_ids": chunked.answer, "digit_ids": unchunked.answer,
        })
    return {"prompt_date": CHAT_DATE, "pad_id": tokenizer.pad, "supervised_stop_id": tokenizer.eot,
            "generation_stop_ids": accepted_stops, "examples": examples}
