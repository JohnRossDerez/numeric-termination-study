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

The original replay records the attention mask. Run the original 1B activation scan separately.

```bash
python -m numeric_stop.zero_loop --cases data/original.jsonl --evaluation runs/1B-original \
  --feedback-only --out runs/1B-discovery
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

Train both encodings at seed 43 and evaluate each checkpoint on the same held-out split.

```bash
for size in 1B 3B; do
  model="meta-llama/Llama-3.2-${size}-Instruct"
  for arm in native digit; do
    run="runs/seed43-${size}-${arm}"
    python -m numeric_stop train --model "$model" --encoding "$arm" --seed 43 \
      --cases runs/copy/train.jsonl --checkpoint-at 100 250 500 --out "$run"
    for step in 100 250 500 1000; do
      checkpoint="$run"
      if [ "$step" -lt 1000 ]; then checkpoint="$run/checkpoints/step-$step"; fi
      python -m numeric_stop evaluate --model "$model" --cases runs/copy/test.jsonl \
        --run "$checkpoint" --out "runs/eval-${size}/step-${step}/${arm}"
    done
  done
done
```

The two follow-ups in §4.3 use 3B at 250 updates with seeds 45 and 46. For either seed, train and evaluate both encodings as above with `--steps 250` and no intermediate checkpoints. Group the evaluations under one directory and score the prompts that reached the boundary in both arms.

```bash
python -m scripts.compare_boundaries --pair runs/eval-3B/seed-45 --out runs/seed45-boundaries.json
```

## Rebuild the exhibits

The summarizer reads the run folders above. Use `--only figures` or `--only table` to build just those inputs. The PDF command below combines the regenerated exhibits with the published prose.

```bash
python -m pip install -e ".[report]"
python -m scripts.summarize_paper --runs runs --out runs/rebuilt-evidence
python -m scripts.plot_paper --evidence-dir runs/rebuilt-evidence --figures-dir runs/rebuilt-figures
typst compile --root . --input evidence=/runs/rebuilt-evidence --input figures=/runs/rebuilt-figures \
  paper/paper.typ runs/paper-with-rebuilt-exhibits.pdf
```

To compile from the published aggregates and figures, run `typst compile --root . paper/paper.typ runs/paper.pdf`.
