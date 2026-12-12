# Matched requests and zero continuation

## Protocol fixed before the new runs, 12 December 2026

The archived comparison of six and seven digits used different inputs. It suggested a much higher 1B loop rate for seven digits. The original 3B ablation showed that a single zero often replaced the three-zero token. These are exploratory observations. The plan below was written after inspecting those records and before scoring the new conditions. This is a local time-stamped plan, with no external registration.

### Primary test

Generate 1,000 new six-digit motifs with seed 20261212 using the original stress generator and excluding all 4,500 earlier motifs. Use the first 1,000 eligible pairs in generation order. For each motif use one periodic and one shuffled string, each unchanged across requests for 6, 7 and 8 digits. Check that the first nine digits and histogram match within the pair and that only the request token changes across widths. This yields 6,000 distinct prompts. Keep the original template, vocabulary, greedy decoding, native BF16 and SDPA.

The primary outcome is at least ten leading tokens with ID 931 under unaided frozen Llama 3.2 1B Instruct generation. The primary contrast is the absolute loop rate for seven minus six digits averaged over both tails. Compute a percentile interval from 10,000 resamples of whole motifs with replacement, seed 20261213. Each draw keeps all six cells together. Treat a lower 95% bound above zero as evidence for the predicted increase in this prompt distribution. A bound spanning zero is inconclusive. Report both discordant counts. Include every motif. No early stopping based on results, no replacement of failed cells.

### Secondary questions

- Report the 8 versus 6 and 7 versus 8 contrasts, tail strata, first-token entry, two-copy reach, loop counts among joint entrants and among prompts reaching two copies at both widths. These conditional subsets are descriptive.
- Force two copies of `000` on every prompt, independent of generation. Count next choices of `000`, `00`, `0`, stop and other. Measure how often the next token fills the six-, seven- or eight-digit length with a stop, one zero or two zeros. This tests a response to the requested length even when the copied digits are wrong. A forced prefix is a separate intervention.
- Check generalization with the released seed-42 native and digit 1B adapters on the identical prompts. Score exactness, within-token overshoot and later continuation alongside unaided loops. Use a 48-token budget for full answers. Treat this as a comparison of training recipes. Eight-digit requests extend beyond the adapter training widths. Repeat frozen probes on 3B if native BF16 fits.
- Use the same case order and batch shape within a checkpoint family. Record all visible IDs, stop IDs and caps. Full generation may finish batches early when all items stop. Compare the forced decision with generation wherever the unaided prefix agrees. Keep discrepancies visible.

### Mechanism probes on selected original prompts

Use all 105 archived 1B loop prompts from 87 motifs regardless of whether a new run loops. Retain the original width for direct replay and report separately the same 105 inputs crossed with widths 6, 7, 8. After eight supplied `000` tokens, compare full attention with masking the first seven copies. Preserve positions and the mask through 40 further greedy steps at the original widths. Count first token, leading triple-zero tokens, leading zero characters, immediate stops and budget hits. Capped durations are right-censored. Check that changing the seven masked token IDs leaves the prediction invariant.

At the original width, replace the first block's MLP output at position eight in both directions between visible and masked histories. The last token is identical. Keep the recipient's attention pattern. Use identity edits, a final-`001` donor positive control, a visible seven-`001` prefix ending in `000`, and eight norm-matched Gaussian directions per model with seeds 82242 to 82249. Record the next choice, the `000` minus `0` logit margin and `000` minus best stop margin. Report donor agreement on discordant cases and total changes. These tests address sufficiency at one site. They cannot establish necessity, a unique circuit or generality across models.

### Reproducibility boundaries

Use the pinned model revisions. Do not change precision to make a checkpoint fit. If memory requires a smaller batch, rerun the affected comparison at a common batch size and log the change. Keep hardware, versions and input/output hashes with the results. Treat numerical differences across hardware and full-prefix versus cached decoding as diagnostics. No confirmatory inference is planned for the secondary contrasts or selected-cohort tests. Report deviations explicitly.

