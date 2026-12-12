# Autoregressive Repetition Loops in Digit Copying

[Paper](paper/paper.pdf) · [Blog post](https://portfolio.jrderez24.workers.dev/llama-zero-loops) · [Reproduction guide](REPRODUCE.md)

This repository contains the prompts, model outputs and analysis code for a study of repetition in Llama 3.2 Instruct 1B and 3B. The task was to copy the first few digits of a number. We counted a zero loop when an answer began with at least ten consecutive `000` tokens.

On 9,000 prompts, 1B began 1,496 answers with `000` and produced 140 loops. None of the 3B answers began with `000`. To measure how long 3B could sustain a repetition, we supplied eight copies of `000` on 35 prompts where 1B had looped. On 28 of them, 3B repeated the token for all 40 remaining steps.

In a separate experiment, we varied the number of digits requested from 1B while keeping the same 2,000 source numbers.

| Digits requested | Answers starting with `000` | Loops | Loop rate |
| ---: | ---: | ---: | ---: |
| 6 | 284 | 5 | 0.25% |
| 7 | 413 | 56 | 2.80% |
| 8 | 988 | 276 | 13.80% |

The difference between the seven- and six-digit requests was 2.55 percentage points. The 95% bootstrap interval was 1.85 to 3.30 points, resampling the 1,000 pairs of source numbers together.

## Reproduce the results

Run these commands from the repository root with Python 3.10 or later. They use the standard library and the saved predictions. The first command needs about 230 MB of temporary space.

```bash
python -m scripts.verify_archive
python -m scripts.verify_extension
```

The first command checks the [copy benchmark](evidence/archive/summary.json), [attention masks and activation swaps](evidence/zero-loop.json) and [adapter comparisons](evidence/boundaries.json). The second checks the [length comparisons and masked generations](evidence/extension/summary.json). The [reproduction guide](REPRODUCE.md) describes each measurement and how to run the models.

## Replay one prompt

Install CUDA PyTorch for your GPU and obtain access to Llama 3.2 Instruct. The example uses the 1B model with BF16 weights and the [native](https://huggingface.co/jrderez24/Llama-3.2-1B-Instruct-numeric-copy-native) and [digit](https://huggingface.co/jrderez24/Llama-3.2-1B-Instruct-numeric-copy-digit) adapters.

```bash
python -m pip install -e .
hf download jrderez24/Llama-3.2-1B-Instruct-numeric-copy-native --local-dir runs/adapters/native
hf download jrderez24/Llama-3.2-1B-Instruct-numeric-copy-digit --local-dir runs/adapters/digit
python -m scripts.adapter_demo --adapters-dir runs/adapters
```

On the [example prompt](data/loop-example.json), the frozen model generated 47 more copies after one supplied `000`. The native-target adapter generated one more copy and the single-digit adapter generated none.

**Built with Llama.**
