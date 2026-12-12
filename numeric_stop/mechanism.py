"""Fixed-position interventions. A cached rollout retains the same seven hidden keys."""

from __future__ import annotations

import torch

from .model import left_pad
from .width import WIDTHS, original_loops, request


@torch.inference_mode()
def measure_mechanism(model, tokenizer, device, stops, batch_size, tokens):
    original = original_loops()
    crossed = [request(r, w) for r in original for w in WIDTHS]
    module = model.model.layers[0].mlp
    zero, single, alt = (tokens[t] for t in ("000", "0", "001"))
    directions = []
    for seed in range(82242, 82250):
        rng = torch.Generator(device=device).manual_seed(seed)
        vector = torch.randn(model.config.hidden_size, generator=rng, device=device)
        directions.append(vector / vector.norm())
    rows = []

    def score(cases, label, logits, **details):
        values = torch.stack(
            [logits[:, zero] - logits[:, single], logits[:, zero] - logits[:, stops].amax(-1)], dim=1
        ).tolist()
        for i, (item, choice, margins) in enumerate(
            zip(cases, logits.argmax(-1).tolist(), values, strict=True)
        ):
            rows.append(
                dict(
                    id=item.id,
                    condition=label,
                    top=choice,
                    triple_minus_single=margins[0],
                    triple_minus_stop=margins[1],
                    **{k: v[i] for k, v in details.items()},
                )
            )

    def forward(inputs, edit=None):
        activation = []

        def hook(_module, _args, output):
            activation.append(output[:, -1].detach().clone())
            if edit is not None:
                replaced = output.clone()
                replaced[:, -1] = edit
                return replaced

        with module.register_forward_hook(hook):
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        return logits, activation[0]

    def rollout(inputs):
        mask = inputs["attention_mask"].clone()
        pos = inputs["position_ids"]
        out = model(**inputs, use_cache=True, logits_to_keep=1)
        ids = []
        first = out.logits[:, -1].float()
        done = torch.zeros(len(mask), device=device, dtype=torch.bool)
        stop_values = torch.tensor(stops, device=device)
        for step in range(40):
            newest = out.logits[:, -1].float().argmax(-1)
            ids.append(newest)
            done |= (newest[:, None] == stop_values).any(-1)
            if step == 39 or done.all():
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            out = model(
                input_ids=newest[:, None],
                attention_mask=mask,
                position_ids=pos[:, -1:] + step + 1,
                past_key_values=out.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
        generated = []
        for seq in torch.stack(ids, dim=1).tolist():
            end = next((i + 1 for i, t in enumerate(seq) if t in stops), len(seq))
            generated.append(seq[:end])
        return first, generated

    for cohort, items in (("crossed", crossed), ("original", original)):
        for start in range(0, len(items), batch_size):
            cases = items[start : start + batch_size]
            base = left_pad([tokenizer.prompt(c) + [zero] * 8 for c in cases], tokenizer.pad, device)
            base["position_ids"] = (base["attention_mask"].cumsum(-1) - 1).clamp_min(0)
            masked = dict(base, attention_mask=base["attention_mask"].clone())
            masked["attention_mask"][:, -8:-1] = 0
            full_logits, full_out = forward(base)
            masked_logits, masked_out = forward(masked)
            score(cases, "full", full_logits)
            score(cases, "masked", masked_logits)
            if cohort == "crossed":
                continue

            other_ids = base["input_ids"].clone()
            other_ids[:, -8:-1] = alt
            check, _ = forward(dict(masked, input_ids=other_ids))
            if not torch.equal(check, masked_logits):
                raise ValueError("Changing hidden tokens changed logits with fixed positions.")
            final_ids = base["input_ids"].clone()
            final_ids[:, -1] = alt
            donor_logits, donor = forward(dict(base, input_ids=final_ids))
            different_logits, different = forward(dict(base, input_ids=other_ids))
            score(cases, "final_001", donor_logits)
            score(cases, "earlier_001", different_logits)
            score(cases, "full_from_final_001", forward(base, donor)[0])
            score(cases, "full_from_earlier_001", forward(base, different)[0])
            for label, inputs, clean, state, source in (
                ("full", base, full_logits, full_out, masked_out),
                ("masked", masked, masked_logits, masked_out, full_out),
            ):
                sham, _ = forward(inputs, state)
                if not torch.equal(sham, clean):
                    raise ValueError(f"Identity patch changed {label} logits.")
                first, ids = rollout(inputs)
                score(cases, label + "_rollout", first, ids=ids)
                score(cases, label + "_swap", forward(inputs, source)[0])
                length = (source.float() - state.float()).norm(dim=-1, keepdim=True)
                for i, unit in enumerate(directions):
                    change = (state.float() + length * unit).to(state.dtype)
                    score(cases, f"{label}_random_{i}", forward(inputs, change)[0])
            print(
                cohort,
                start + len(cases),
                "/",
                len(items),
                "identity and hidden-token controls passed",
                flush=True,
            )
    return rows
