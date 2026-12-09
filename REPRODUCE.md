# Reproduce

Use Python 3.10+, native BF16 CUDA, and the [pinned checkpoints](numeric_stop/__init__.py). The paper used an NVIDIA L4 and PyTorch 2.5.1+cu121. The two case files contain all 9,000 benchmark prompts.

## Frozen benchmark and interventions

```bash
for size in 1B 3B; do
  model="meta-llama/Llama-3.2-${size}-Instruct"
  for cohort in original fresh; do
    python -m numeric_stop evaluate --model "$model" --cases "data/${cohort}.jsonl" --out "runs/${size}-${cohort}"
  done
  python -m numeric_stop.zero_loop --model "$model" --cases data/original.jsonl \
    --evaluation "runs/${size}-original" --history-evaluation runs/1B-original --out "runs/${size}-replay"
  python -m numeric_stop.zero_loop --model "$model" --cases data/fresh.jsonl \
    --evaluation "runs/${size}-fresh" --history-evaluation runs/1B-fresh \
    --confirm-feedback --out "runs/${size}-swap"
done
```

## Figure 5 adapters

```bash
python -m numeric_stop data --out runs/copy
for arm in native digit; do
  python -m numeric_stop train --encoding "$arm" --cases runs/copy/train.jsonl --out "runs/seed42-${arm}"
  python -m numeric_stop.zero_loop --cases data/original.jsonl --evaluation runs/1B-original \
    --run "runs/seed42-${arm}" --out "runs/seed42-${arm}-replay"
done
```

## Table 1

Train both encodings for both sizes with `--seed 43 --checkpoint-at 100 250 500`. Evaluate on `runs/copy/test.jsonl` and group the evaluations by size and update, with a `native/` and `digit/` subdirectory in each group.

```bash
python -m scripts.compare_boundaries --one runs/eval-1B/step-100 --three runs/eval-3B/step-100 --out runs/table-1-step-100.json
```

## Paper

```bash
python -m pip install -e ".[report]"
python -m scripts.plot_paper
typst compile --root . paper/paper.typ paper/paper.pdf
```
