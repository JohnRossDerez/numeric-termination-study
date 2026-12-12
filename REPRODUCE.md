# Reproducing the digit-copy experiments

## Recompute the results from saved predictions

Run the following commands from the repository root with Python 3.10 or later. They use the standard library and about 230 MB of temporary storage.

```bash
python -m scripts.verify_archive
python -m scripts.verify_extension
python -m unittest discover -s tests -v
```

The first verifier matches 342,000 [responses](evidence/archive/records.tar.xz) to their prompts and recomputes the copying and stopping measures. It also checks the forced histories, attention masks and activation swaps. To inspect the individual files, run `python -m scripts.verify_archive --unpack runs/archive` with a new destination.

The second verifier regenerates the matched prompts, checks the saved predictions against the run receipts and recomputes the [length and intervention results](evidence/extension/summary.json). The receipts include the hashes of the [matched-length protocol](evidence/extension/EXTENSION.md) and [nine-digit comparison](evidence/extension/REPLICATION.md). Both verifiers report an error if the results differ from the saved summaries.

| Paper | Input records |
| --- | --- |
| Figure 3 and Figure 4 | The [benchmark and intervention records](evidence/archive/records.tar.xz) include the individual responses, replays and swaps. The blog example is `copy-stress:881743:periodic` in both `*-fresh/responses.jsonl` files and the `clean`, `zero` rows of `*-swap/feedback.jsonl`. |
| Table 1 | [Matched requests](evidence/extension/width-1B-frozen/) and [replication](evidence/extension/replication-1B-frozen/). Each input has one row per requested length. |
| Table 2 | [Mask transitions](evidence/zero-loop.json) on the [105 discovery prompts](evidence/archive/loop-ids.json). Join the `tail=zero` rows in each model's `ablation.jsonl` by prompt ID across attention conditions. These rows record only the next choice. |
| Sections 4.5 and 4.6 | [1B generation and activation swaps](evidence/extension/mechanism-1B-frozen/). Rollouts record up to 40 additional tokens. |
| Figure 5 and Table 3 | [1B replay](evidence/zero-loop.json) and [four-model comparisons](evidence/boundaries.json). |
| Table 4 | [Frozen model](evidence/extension/width-1B-frozen/), [native targets](evidence/extension/width-1B-native/) and [single-digit targets](evidence/extension/width-1B-digit/). |

## Interpreting the records

In the benchmark files, `original` denotes the discovery sample and `fresh` denotes the confirmation sample. Token 931 decodes to `000`, 410 to `00` and 15 to `0`. The stop tokens are 128001, 128008 and 128009. The response field `ids` includes the first stop if present. A run at the token limit gives a lower bound on its duration.

The matched cases are ordered by motif, input form and requested length. Use `numeric_stop.width.matched_cases()` for the primary sample and `matched_cases(replication=True)` for the replication. In the intervention files, an ID without a length suffix denotes the benchmark request. A suffixed ID denotes a separate forward pass.

For a difference `b-a`, `right_only` counts loops unique to b and `left_only` loops unique to a. The field `joint_entry` lists the number of inputs that began with `000` at both lengths, then the loop counts at a and b within that subset. The bootstrap interval uses ordered draws 250 and 9,750 of 10,000, counting from one.

For the activation swaps, `adopted` counts donor matches where the two unedited predictions differed. The field `disrupted_agreement` counts changes where both unedited predictions agreed. The model checks identity swaps and masked-token invariance before saving the choices and margins.

### Differences between decoding paths

The fields `after_two` and `after_three` record predictions with a supplied prefix. For responses that reached the same prefix through cached generation, `choice_mismatches` and `fourth_mismatches` count disagreements on the next token. After two copies, the choices differed on 25 of 1,685 matching prefixes in the primary sample and 16 of 1,139 in the replication. After three copies, the replication had 36 disagreements on 919 matching prefixes.

The 1B next-token and generation experiments used different GPU and PyTorch configurations. Three of the 105 masked predictions changed from `000` to a stop and two changed from a stop to `000`. Repeating the benchmark requests in a different batch layout changed one masked prediction.

## Run the models on a GPU

Install CUDA PyTorch and run `python -m pip install -e .`. Use a GPU with native BF16 support and obtain access to the [model checkpoints](numeric_stop/__init__.py) required by the experiment. Use new output directories for each run.

All experiments used Transformers 4.56.2, PEFT 0.19.1, Accelerate 1.13.0 and scaled dot-product attention. The benchmark and training runs used PyTorch 2.5.1+cu121. The matched-length and masked generation runs used PyTorch 2.11.0+cu128. Individual receipts record the GPU and software versions.

## Matched lengths and masked generation in 1B

Download the adapters as described in the [README](README.md#replay-one-prompt). These experiments require only the 1B model.

```bash
python -m numeric_stop.extension --task width --size 1B --adapters-dir runs/adapters --batch-size 32 --out runs/extension
python -m numeric_stop.extension --task replication --size 1B --batch-size 32 --out runs/extension
python -m numeric_stop.extension --task mechanism --size 1B --batch-size 16 --out runs/extension
python -m scripts.verify_extension --source runs/extension --out runs/recomputed-extension.json
```

This produces 18,000 generations with a forced two-copy probe, 4,000 independent-cohort generations with two- and three-copy probes, and 3,360 intervention records. Keep one batch size across the three matched arms. Use new output paths for reruns. Compare the recomputed statistics to the bundled results, including any differences in greedy choices.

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

Run the activation scan on the 1B discovery sample.

```bash
python -m numeric_stop.zero_loop --cases data/original.jsonl --evaluation runs/1B-original \
  --feedback-only --out runs/1B-discovery
```

## Training the adapters for Figure 5

```bash
python -m numeric_stop data --out runs/copy
for arm in native digit; do
  python -m numeric_stop train --encoding "$arm" --cases runs/copy/train.jsonl --out "runs/seed42-${arm}"
  python -m numeric_stop.zero_loop --cases data/original.jsonl --evaluation runs/1B-original \
    --run "runs/seed42-${arm}" --out "runs/seed42-${arm}-replay"
done
```

## Stopping at a token boundary in Table 3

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

## Additional training seeds at 250 updates

For each seed, include only prompts where all four adapters reached the correct prefix at a token boundary. Repeat the training for both model sizes and both encodings. Seed 45 uses the 250-update checkpoint of the 500-update 1B run. The other runs end at 250 updates.

```bash
for seed in 45 46; do
  for size in 1B 3B; do
    model="meta-llama/Llama-3.2-${size}-Instruct"
    for arm in native digit; do
      run="runs/seed${seed}-${size}-${arm}"
      checkpoint="$run"
      schedule=(--steps 250)
      if [ "$seed" = 45 ] && [ "$size" = 1B ]; then
        schedule=(--steps 500 --checkpoint-at 250)
        checkpoint="$run/checkpoints/step-250"
      fi
      python -m numeric_stop train --model "$model" --encoding "$arm" --seed "$seed" \
        --cases runs/copy/train.jsonl "${schedule[@]}" --out "$run"
      python -m numeric_stop evaluate --model "$model" --cases runs/copy/test.jsonl \
        --run "$checkpoint" --out "runs/seed${seed}-${size}/step-250/${arm}"
    done
  done
  python -m scripts.compare_boundaries \
    --one "runs/seed${seed}-1B/step-250" --three "runs/seed${seed}-3B/step-250" \
    --out "runs/seed${seed}-boundaries.json"
done
```

The eligible prompt counts are 5,834 at seed 45 and 5,714 at seed 46. The `--pair` option answers a separate question. Restricting eligibility to the 3B adapters yields 5,968 and 5,979, respectively.

## Compile the paper

To rebuild the figures and boundary table, run the following commands after the evaluations. The paper reads the matched results from `evidence/extension/summary.json` by default. To use your own results, add `--input extension=/runs/recomputed-extension.json` to the Typst command. The numbers in the prose are fixed.

```bash
python -m pip install -e ".[report]"
python -m scripts.summarize_paper --runs runs --out runs/rebuilt-evidence
python -m scripts.plot_paper --evidence-dir runs/rebuilt-evidence --figures-dir runs/rebuilt-figures
typst compile --root . --input evidence=/runs/rebuilt-evidence --input figures=/runs/rebuilt-figures \
  paper/paper.typ runs/paper-with-rebuilt-exhibits.pdf
```

To compile the paper from the bundled aggregates and figures with Typst 0.15.1, run `typst compile --root . paper/paper.typ paper/local-copy.pdf`.
