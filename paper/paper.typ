#import "figures/prompt-figure.typ": prompt-figure
#import "figures/intervention-figure.typ": intervention-figure
#import "figures/lora-figure.typ": lora-targets
#import "table-style.typ": tbl

#set document(title: "Autoregressive Repetition Loops in Digit Copying", author: "John Ross Derez")
#set page(
  paper: "us-letter",
  margin: (top: 0.73in, bottom: 0.68in, x: 0.84in),
  footer: context [
    #set text(font: "DejaVu Sans", size: 8pt, fill: rgb("#53656c"))
    Numeric Termination Study #h(1fr) #counter(page).display()
  ],
)
#set text(font: "Libertinus Serif", size: 11pt, lang: "en", fill: rgb("#20292e"))
#set par(leading: 0.49em, spacing: 0.78em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 15pt, fill: rgb("#173d49"))
#show heading.where(level: 2): set text(size: 11.5pt, fill: rgb("#173d49"))
#show link: set text(fill: rgb("#246779"))
#set figure(gap: 0.5em)
#show figure.caption: set text(size: 9.5pt, fill: rgb("#384b54"))
#set raw(theme: none)
#show raw: set text(font: "DejaVu Sans Mono", size: 0.86em)

#let evidence = sys.inputs.at("evidence", default: "../evidence")
#let figures = sys.inputs.at("figures", default: "figures")
#let scale = json(evidence + "/boundaries.json")
#let ext = json(sys.inputs.at("extension", default: "../evidence/extension/summary.json"))
#let widths = ext.at("width-1B-frozen").stats
#let repl = ext.at("replication-1B-frozen").stats
#let mech = ext.at("mechanism-1B-frozen").stats
#let masks = json(evidence + "/zero-loop.json").models
#let percent(x) = str(calc.round(x * 100, digits: 2))
#let contrast = widths.at("7-6")
#let repo = "https://github.com/JohnRossDerez/numeric-termination-study"
#if not "extension" in sys.inputs {
  assert(contrast.right_only == 51 and contrast.left_only == 0)
  assert(repl.at("9-8").loop_to_no_entry == 40)
  assert(mech.masked.swap.disrupted_agreement == 87)
  assert(mech.forty_triples_paired == (both: 25, full_only: 74, masked_only: 1, neither: 5))
}
#let refs = json("sources.json")
#let ref(id, name) = link(refs.find(r => r.id == id).url_or_path)[#name]
#let chart(name) = image(figures + "/" + name + ".svg", width: 100%)

#text(size: 26pt, weight: "bold")[Autoregressive Repetition Loops #linebreak()in Digit Copying]
#v(0.26em)
#text(size: 13pt, fill: rgb("#48616a"))[Entry and persistence in Llama 3.2 Instruct 1B and 3B]
#v(0.3em)
#text(size: 10.5pt)[John Ross Derez #h(1em) 12 December 2026 #h(1em) #link(repo)[Code and evidence]]
#v(0.65em)
#text(size: 12pt, weight: "bold")[Abstract]

In numerical text, a single token can represent several digits. A language model can therefore stop repeating a token and continue writing the same digit. This study examines how the requested answer length and previously generated digits affect the onset and persistence of repeated zeros in Llama 3.2 Instruct 1B and 3B. A digit-copying task makes the intended stopping point explicit. Varying the requested length for the same source numbers tests whether the instruction affects repetition. Supplying identical sequences of zeros to both models allows a comparison of their responses to the same initial error. For 1B, increasing the request from six to seven digits raised the frequency of long zero repetitions by #percent(contrast.delta) percentage points. In 3B, blocking attention to earlier copies often changed the next token from `000` to `0`, with little effect on immediate stopping. Counting repeated tokens alone would therefore overstate how often the intervention ended the string of zeros.

= Introduction

Unwanted repetition can reinforce itself during greedy generation. In experiments with GPT-2 and BART, a sentence became more likely to recur as copies accumulated in the model's context (#ref("S06", "Xu et al., 2022")). A difference in the frequency of long repetitions between two models can arise because one starts repeating less often, or because it stops sooner once repetition begins.

In a digit-copying task, the prompt specifies both the answer and where it should end. Every source number in this study begins with a nonzero digit, so `000` as the first token is already an error. A different error occurs when a token contains the correct final digit and an extra digit. For example, the first seven digits of `881743881743881743` are `8817438`. The 3B model produced `881 | 743 | 88`, where the vertical bars mark token boundaries. The model had no opportunity to stop between the two digits of `88`.

One experiment varied the order of the digits outside the requested prefix. Another varied the requested length for each source number. To isolate the response to an initial error, both models received identical answer prefixes with varying access to earlier tokens. A separate fine-tuning experiment examined how grouping digits during training affected repetition and stopping.

= Related work

#ref("S14", "Lee et al. (2026)") distinguish the risk of entering a loop from its persistence in pruned models. This distinction also applies to digit copying, where a supplied prefix allows a direct test of persistence. #ref("S03", "Yona et al. (2025)") studied failures to sustain explicitly requested repetition. In the present task, every additional copy of `000` extends an incorrect answer.

#ref("S04", "Hiraoka and Inui (2025)") manipulated groups of feed-forward neurons during repetition. #ref("S15", "Lazaridis et al. (2026)") tested sparse weight edits on held-out generations. The activation experiments in this study replace one layer’s output at a single position and measure the effect on the next prediction.

#ref("S09", "Singh and Strouse (2024)") varied digit grouping at inference and measured arithmetic accuracy. The fine-tuning experiment here varies the grouping of digits in the training answers while holding the vocabulary and decoding rule fixed.

#pagebreak()
= Methods

== Data and splits

Each prompt asked for the first few digits of a number. One benchmark pair used `824434824434824434` (periodic, @fig-prompt) and `824434824448432344` (shuffled). Both prompts asked for the first seven digits, `8244348`. Each model received 3,000 pairs for discovery and 1,500 for confirmation, or 9,000 prompts in total. A scan on the discovery sample identified the intervention site for testing on the confirmation sample. The two samples shared no six-digit patterns.

The adapter dataset contained six prompts per eight-digit source number, one for each prefix length from two through seven. All six prompts for a given number belonged to the same split. For example, the validation split contained all six prompts for `21118892`, with answers from `21` through `2111889`. The training split contained 3,600 prompts from 600 numbers, the validation split 360 prompts from 60 numbers, and the test split 6,000 prompts from 1,000 numbers. Both training conditions used the same examples.

== Copy benchmark

For each pair, the generator drew a distinct six-digit pattern, called a motif, containing at least four different digits. It repeated the motif three times to form the periodic input. To form the paired input, it shuffled the last nine digits and rejected shuffles that left adjacent copies of a six-digit substring. Requests alternated between six and seven digits in the discovery sample. The confirmation sample had 749 six-digit and 751 seven-digit pairs. Within each pair, the requested answer, the first nine input digits and the count of each digit stayed fixed.

#block(breakable: false)[
  Llama 3.2 Instruct 1B and 3B shared the same tokenizer and chat template (#ref("S13", "Meta, 2024")). The term _frozen_ refers to each checkpoint without a task-specific adapter.

  #figure(
    prompt-figure(),
    kind: image,
    caption: [A prompt as the model received it. The 1B answer contained 48 copies of `000`, or 144 zeros.],
  ) <fig-prompt>
]

The tokenizer groups consecutive ASCII digits from left to right, taking three whenever possible before byte-pair encoding (#ref("S10", "Meta’s Llama 3 tokenizer")). The correct answer in @fig-prompt is `8244348`, which tokenizes as #box[`824 | 434 | 8`]. After #box[`824 | 434`], a token such as `812` would supply the correct seventh digit and cross the boundary by two digits. Both models ran in BF16 with scaled dot-product attention. Greedy decoding ended on stop token 128001, 128008, or 128009, or at a cap of 48 new tokens.

An _entry_ is an answer that begins with the token `000`. A _zero loop_ begins with at least ten consecutive `000` tokens. The broader category of _severe runs_ includes any answer beginning with at least 30 consecutive ASCII digits after optional whitespace. Both cutoffs correspond to 30 digits, several times the requested length. Percentile intervals for the benchmark comparisons used 2,000 bootstrap resamples of whole motif pairs.

== Supplied answer tokens and activation swaps

To test whether the first wrong token encouraged another copy, both checkpoints replayed the same 384 prompts from 192 randomly sampled discovery pairs. Each replay supplied `000`, `001`, or the correct first token and allowed up to 47 new tokens. The `001` control differed from `000` only in the final digit and occupied one token, keeping the supplied answer the same length in digits and tokens. The correct first token served as a separate control for starting the requested answer. The outcomes were an immediate `000` and a run of at least nine additional copies, enough to meet the zero-loop cutoff after a supplied `000`.

#pagebreak()

The eight-token experiment used the same control at the end of an otherwise identical history. Both histories began with seven copies of `000`. The eighth token was either `000` or `001`. Both checkpoints received the same 105 discovery prompts on which 1B looped and their 69 partners on which it did not. The mask blocked attention to the first seven answer positions and preserved all position IDs. The outcome was the ninth answer token.

An activation swap replaces one output in the recipient run with the corresponding output from a donor run (#ref("S05", "Heimersheim and Nanda, 2024")). Each history served in turn as the donor and the recipient. On the 105 discovery prompts, the scan tested the embedding output and the self-attention and feed-forward (MLP) outputs of all 16 blocks in 1B. Each swap affected a single site at answer position eight.

The confirmation experiment tested the embedding and the first block’s MLP in both models on 35 prompts from 33 motifs where 1B had looped. A forward hook replaced the MLP output before residual addition (@fig-architecture, #ref("S11", "Transformers v4.56.2")).

#figure(intervention-figure(), kind: image, caption: [Llama decoder architecture and the first-block MLP intervention at answer position eight.]) <fig-architecture>

The edit occurred once, on the pass that scored token nine. The rollout used that pass’s cache and allowed up to 40 new tokens, including token nine. An immediate stop means that token nine is one of the configured stop tokens. The other endpoint was the length of the leading run of new `000` tokens. Controls were the unedited pass and one pseudorandom edit direction per model at the first-block MLP, scaled to the size of each corresponding swap.

== Training with single-digit targets

The native condition used the tokenizer's usual answer tokens. The digit condition used existing single-digit tokens for the same answer. Both used identical prompt tokens. The end-of-turn target followed the final answer token.

#block(breakable: false)[#lora-targets(json(evidence + "/zero-loop.json").models.native.training)]

Both conditions used rank-8 LoRA adapters on the query and value projections (#ref("S12", "Hu et al., 2022")). AdamW used a learning rate of $2 times 10^(-4)$ and an effective batch size of 32. LoRA scaling used $alpha = 16$ and zero dropout. The loss averaged numeric-token cross-entropy within each answer and added 0.25 times the end-of-turn cross-entropy. Evaluation used the full vocabulary and greedy decoding.

#pagebreak()
= Results

== Repetition with and without a supplied prefix

On the 9,000 benchmark prompts, 1B began 1,496 answers with at least two copies of `000`. Of these, 140 reached ten copies. In total, 150 answers began with at least 30 digits. No 3B answer began with `000` or reached 30 leading digits.

Relative to shuffled inputs, periodic inputs increased the 1B entry rate by 12.2 percentage points in the discovery sample (95% bootstrap interval 11.0 to 13.6) and 11.4 points in the confirmation sample (9.6 to 13.1).

After one supplied `000`, 1B repeated it on all 384 prompts and 3B on 274. Including the supplied token, 24 answers reached ten copies in 1B and none in 3B. After `001`, the next token was `000` on four prompts in 1B and six in 3B. After the correct first token, the counts were 12 and zero. Neither control elicited nine consecutive copies.

#figure(chart("entry-feedback"), caption: [First answer token on 9,000 prompts and next token after one supplied copy on 384 prompts from 192 pairs.]) <fig-feedback>

After eight supplied copies on the 35 confirmation prompts where 1B looped, both models wrote a ninth copy on every prompt. The 3B model wrote 40 more copies on 28 prompts.

== Activation swaps between different final tokens

After seven copies of `000` and one `001`, 1B stopped on all 174 discovery prompts tested and 3B on 172. Among the block outputs tested in 1B, the first MLP had the largest effect in both directions. Its output from the `001` history stopped 103 of 105 `000` recipients. The reverse swap elicited `000` on all 105 prompts.

In the confirmation sample, the same swap produced 34 immediate stops in 1B and 35 in 3B. The reverse swap elicited at least two copies on all 35 prompts in 1B and 26 in 3B.

#figure(chart("swap-outcomes"), caption: [Additional copies following each intervention on the 35 confirmation prompts. Forty copies reached the limit.]) <fig-swap>

The random edit produced no immediate stops in 1B and six in 3B. It reduced the number of 1B runs reaching the limit from 31 to 23. Swapping the embedding stopped both models on all 35 `000` histories. The reverse embedding swap elicited at least two copies on all 35 `001` histories in each model.

#pagebreak()
== Effect of requested length

In the benchmark, 1B began 672 answers to six-digit requests and 824 answers to seven-digit requests with `000`. Of these, 626 stopped after two copies at six digits and 158 at seven. Nine reached ten copies at six digits and 131 at seven. Since each motif appeared at only one requested length, this comparison could reflect differences between source numbers.

The matched comparison used 1,000 additional motifs, each with one periodic and one shuffled number. For each number, 1B received requests for six, seven and eight digits. Only the token specifying the requested length changed. Each correct answer lay within the nine digits shared by the pair.

The protocol specified the difference in loop rates between seven and six digits as the primary comparison before generation began. The analysis used 10,000 bootstrap samples, each containing 1,000 motifs drawn with replacement. Each draw kept both numbers and all six prompts for a motif together.

#let width-rows = {
  let rows = ()
  for (name, data, ws) in (("Matched", widths, ("6","7","8")), ("Replication", repl, ("6","7","8","9"))) {
    for w in ws {
      let result = data.at(w)
      rows += (name, w, result.n, result.entry, result.loop, percent(result.loop / result.n) + "%", result.forced_two.stop)
    }
  }
  rows
}
#figure(
  tbl((1.3fr,0.85fr,1fr,1fr,0.8fr,0.95fr,1.5fr),
    ([Sample],[Digits],[Prompts],[Entries],[Loops],[Rate],[Stops after two]),
    width-rows, (left + horizon,..(right + horizon,)*6)),
  kind: table, caption: [Frozen 1B. Entries and loops are unaided. The rate divides loops by all prompts at each width. The last column counts immediate stops in a separate probe that supplied two copies on every prompt.],
) <tab-width>

The loop rate increased by #percent(contrast.delta) percentage points between six and seven digits (95% interval #percent(contrast.interval_95.first()) to #percent(contrast.interval_95.last())). All five inputs that elicited loops at six digits also elicited loops at seven. Of the 51 additional loops at seven, 18 occurred on inputs where the six-digit answer had started with a different token. The other 33 occurred on inputs where both answers began with `000`.

The highest rate occurred at eight digits, with 276 loops. The periodic inputs produced more entries than the shuffled inputs at this length (595 versus 393 of 1,000) and fewer loops (129 versus 147).

== Requested length after two or three supplied copies

After two supplied copies of `000`, an answer already contains six digits. On six-digit requests, 1B stopped immediately on 1,889 of 2,000 prompts. On seven-digit requests, it filled the remaining position with `0` on 238 prompts. On eight-digit requests, it filled both positions with `00` on 57 prompts and exceeded the requested length with another `000` on 1,938 prompts.

The result at eight digits motivated an exploratory comparison at nine digits, the longest prefix shared by both numbers in a pair. In a separate sample of 500 motifs, each input appeared with requests for six through nine digits. The loop rate fell by 4.0 percentage points at nine relative to eight (95% interval −5.5 to −2.5). Of the 298 inputs that elicited `000` at both lengths, 85 looped at each length and 77 looped at both. The net decline came from 40 inputs that elicited a loop at eight and a different first token at nine.

Three supplied copies of `000` gave the nine-digit requests an answer of the correct length. None of the 1,000 responses stopped immediately. The next token was `000` on 806 prompts, `0` on 193 and `7` on one.

#pagebreak()
== Attention to earlier copies

Both models received eight copies of `000` on each of the 105 discovery prompts where 1B had looped. One condition allowed attention to all eight copies. The other masked attention to the first seven. The last copy remained visible at the same position in both conditions.

#let mask-rows = {
  let cells = ()
  for (key, label) in (("3b","3B"),("frozen","1B")) {
    for (access, name) in (("all","Visible"),("earlier_zeros_masked","Masked")) {
      let d = masks.at(key).mask_outcomes.at(access)
      cells += (label,name,d.at("000"),d.at("0"),d.stop,d.at("000")+d.at("0"))
    }
  }
  cells
}
#figure(
  tbl((0.8fr,1.3fr,1fr,1fr,1fr,1.65fr),
    ([Model],[First seven],[`000`],[`0`],[Stop],[Any more zeros]),
    mask-rows, (left + horizon,left + horizon,..(right + horizon,)*4)),
  kind: table, caption: [Next token after eight copies of `000`. Each row covers the same 105 prompts. The final column counts both `000` and `0`.],
) <tab-mask>

For 3B, 79 of the 101 predictions of `000` changed to `0`, five changed to a stop and 17 stayed the same. All four predictions that had been stops changed to `0`. The number of prompts on which 3B added at least one more zero therefore fell from 101 to 100. All 83 single-zero predictions occurred on seven-digit requests, which accounted for 98 of the 105 prompts. The 3B mask experiment measured only the ninth token.

For 1B, all 12 changes in the next-token comparison were immediate stops. A separate experiment measured how long the zeros continued by allowing 1B to generate up to 40 more tokens on the same 105 prompts from 87 motifs. Each condition preserved its attention mask over the eight supplied tokens as the position IDs advanced one step at a time.

During generation with the mask, 1B added another `000` on 92 prompts and stopped immediately on 13. Of the 92 answers, 61 stopped after that one additional copy. The median observed number of additional leading zeros was 120 with full attention and three with masking. At the 40-token limit, 25 prompts had produced 40 copies in both conditions, 74 only with full attention and one only with masking. The limit gives a lower bound on the length of these runs.

Five of the 105 masked predictions differed between the single-step and generation experiments. Changing the batch layout changed one masked prediction. The #link(repo + "/blob/main/REPRODUCE.md")[reproduction guide] reports the decoding settings and comparisons for identical prefixes.

A further comparison varied the requested length on each of the 105 inputs. With the mask in place, 1B chose another `000` on 57 six-digit requests, 95 seven-digit requests and all 105 eight-digit requests. On the benchmark requests, replacing the seven hidden copies with `001` left the masked logits unchanged.

== Activation swaps with the final token held fixed

The swaps in @fig-swap used histories with different final tokens. To test whether the first block’s MLP could transfer the effect of earlier copies, a second experiment exchanged its output at position eight between the masked and unmasked 1B runs. Both histories ended in `000`. Each recipient retained its own attention mask. Replacing an output with itself preserved the logits exactly.

The two runs predicted different tokens on 13 of the 105 prompts. On these 13 prompts, neither direction of the swap made the recipient predict the donor's token. On the 92 prompts where both runs predicted `000`, replacing the masked run's MLP output with the unmasked output produced 87 immediate stops. The reverse swap changed one prediction.

Eight random edits provided a comparison. Each edit used a random direction scaled to the length of the corresponding activation change. These edits changed between 9 and 62 predictions in the masked runs. Three directions produced `000` on all 105 prompts and therefore matched the unmasked prediction on all 13 disagreements.

A visible donor history ending in `001` induced 103 stops. With `001` in the first seven positions and `000` in the eighth, the donor changed no predictions in the unmasked recipient.

#pagebreak()
== Training with different target encodings

After 1,000 training updates with seed 42, both 1B adapters received one supplied `000` on each of the 384 replay prompts. The model trained on native tokens repeated it on 355 prompts. The model trained on single digits did so on 91. Neither produced a run of ten copies.

After 32 supplied copies on the 105 discovery prompts, the native and single-digit adapters predicted another `000` on 105 and 103 prompts, respectively. This test measured only the next token.

#figure(chart("lora-repetition"), caption: [Frozen 1B and seed-42 1B adapters at 1,000 updates. The one-copy replay reused the 384 prompts in @fig-feedback and counted leading copies. The 32-copy test used the 105 discovery prompts where 1B looped.]) <fig-lora>

== Stopping at the correct answer

The stopping comparison used the same 6,000 held-out prompts for both model sizes and both target encodings, with training seed 43. At each checkpoint, a prompt was eligible only if all four models reached the correct answer at a token boundary. The outcome was the addition of digits after that boundary. Eligibility could change across checkpoints.

#let continuation-rows = {
  let rows = ()
  for step in (100, 250, 500, 1000) {
    let comparison = scale.at(str(step))
    rows += (step, comparison.shared_exact_boundaries, comparison.continuations.at("1b_native"),
      comparison.continuations.at("1b_digit"), comparison.continuations.at("3b_native"),
      comparison.continuations.at("3b_digit"))
  }
  rows
}
#figure(
  tbl((0.8fr, 1.4fr, 1fr, 1fr, 1fr, 1fr),
    ([Updates], [Eligible prompts], [1B native], [1B digit], [3B native], [3B digit]),
    continuation-rows, right + horizon),
  kind: table, caption: [Number of eligible answers extended with extra digits after reaching the correct prefix at a token boundary.],
) <tab-continuation>


At 1,000 updates, none of the four models added digits on the 5,935 eligible prompts. Two further evaluations of 3B at 250 updates applied the same four-model criterion within each seed. With single-digit targets, 3B added digits on zero of 5,834 eligible prompts at seed 45 and two of 5,714 at seed 46. With native targets, both counts were zero. No 3B answer in these four evaluations reached 30 consecutive leading digits.

== Transfer to longer inputs

The two 1B adapters trained with seed 42 also received the 2,000 numbers in the matched length comparison. The source numbers were 18 digits long, compared with eight during training. The eight-digit request exceeded the longest training request by one digit. Neither adapter started an answer with `000`.

#let transfer-rows = {
  let rows = ()
  for w in ("6","7","8") {
    rows += (w,)
    for key in ("frozen","native","digit") {
      let r = ext.at("width-1B-" + key).stats.at(w)
      rows += ([#r.exact / #r.crossing / #r.added_later],)
    }
  }
  rows
}
#figure(
  tbl((0.7fr,1.1fr,1.1fr,1.1fr),
    ([Digits],[Frozen],[Native targets],[Digit targets]),
    transfer-rows, center + horizon),
  kind: table, caption: [Of 2,000 inputs per cell, counts are *exact / crossed inside a token / added digits later*. Crossings complete the correct prefix inside a longer token. Later additions extend it after a token boundary. Other errors are omitted.],
) <tab-transfer>

#pagebreak()
= Discussion

The requested length affected both the first answer token and the persistence of repetition in 1B. Of the 51 additional loops at seven digits relative to six, 33 occurred on inputs where both answers started with `000`. The other 18 involved a change in the first token. At eight digits, periodic inputs produced more `000` starts than shuffled inputs but fewer loops. The effect of input order on the first token therefore gives an incomplete account of its effect on long runs.

Two copies of `000` occupy six digit positions. If the remaining position on a seven-digit request were the main reason for continued repetition, the higher loop rate at eight digits would be difficult to explain. The exploratory comparison at nine digits also showed that matching the requested length did not ensure a stop after three supplied copies. Each length changes both the instruction token and the correct answer, so the experiment cannot isolate the effect of divisibility by three. The bootstrap intervals describe variation across motifs, with the prompt wording and model held fixed.

Masking earlier copies reduced the duration of 1B repetitions on prompts selected for 1B failures. In 3B, the same intervention often changed how many zeros the next token added. Since the 3B experiment measured only one step, the duration of those continuations remains unknown. These prompts do not estimate how often 3B would sustain a repetition on a random input.

When the last token was held fixed, exchanging the first block’s MLP output had its largest effect on prompts where the two runs already agreed. The swap failed to transfer the donor’s choice on any of the 13 disagreements. The swap therefore provides evidence that the layer can affect stopping, but leaves open what information it carries about earlier copies.

Training on single digits reduced immediate repetition after one supplied `000` in 1B. Its effect on exact copying depended on the request. The native adapter gave more exact answers at six digits, but at seven it crossed the correct boundary inside a token on 1,666 prompts. Training on single digits changed both the answer prefixes seen during training and the position of the end-of-turn signal.

= Conclusion

The 3B model never began an answer with `000` on the benchmark, yet it could repeat that token for the full generation window once the prefix was supplied. For 1B, the requested length affected how often a loop began and how long it persisted. Among inputs that elicited two copies at both lengths, more answers reached ten copies at seven digits than at six. For digit-copying tasks, the first erroneous token, the length of the resulting digit sequence and the position of the stop provide distinct information about where generation failed.

#heading(numbering: none)[References]

#text(size: 9.5pt)[
  #ref("S04", "Hiraoka, T. and Inui, K. (2025).") Repetition Neurons: How Do Language Models Produce Repetitions? _NAACL_, 483–495.

  #ref("S05", "Heimersheim, S. and Nanda, N. (2024).") How to Use and Interpret Activation Patching. _arXiv:2404.15255_.

  #ref("S12", "Hu, E. J., et al. (2022).") LoRA: Low-Rank Adaptation of Large Language Models. _ICLR_.

  #ref("S15", "Lazaridis, A., et al. (2026).") When Can One Neuron Fix Repetition Loops in LLMs? _arXiv:2606.13705_.

  #ref("S14", "Lee, J., et al. (2026).") FOCUS & RePAIR: Mitigating Text Degeneration via Token-Level Guidance for Pruned Large Language Models. _arXiv:2608.26676_.

  #ref("S13", "Meta (2024).") Llama 3.2 model card.

  #ref("S10", "Meta.") Llama 3 tokenizer source.

  #ref("S09", "Singh, A. K. and Strouse, D. (2024).") Tokenization Counts: The Impact of Tokenization on Arithmetic in Frontier LLMs. _arXiv:2402.14903_.

  #ref("S11", "Hugging Face (2025).") Llama decoder implementation in Transformers v4.56.2.

  #ref("S06", "Xu, J., Liu, X., Yan, J., Cai, D., Li, H., and Li, J. (2022).") Learning to Break the Loop: Analyzing and Mitigating Repetitions for Neural Text Generation. _NeurIPS 35_.

  #ref("S03", "Yona, I., Shumailov, I., Hayes, J., and Gandelsman, Y. (2025).") Interpreting the Repeated Token Phenomenon in Large Language Models. _ICML_, 72535–72555.
]
