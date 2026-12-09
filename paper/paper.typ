#import "figures/prompt-figure.typ": prompt-figure
#import "figures/intervention-figure.typ": intervention-figure
#import "figures/lora-figure.typ": lora-targets
#import "table-style.typ": tbl

#set document(title: "Autoregressive Repetition Loops in Digit Copying")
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
#let refs = json("sources.json")
#let ref(id, name) = link(refs.find(r => r.id == id).url_or_path)[#name]
#let chart(name) = image(figures + "/" + name + ".svg", width: 100%)

#text(size: 26pt, weight: "bold")[Autoregressive Repetition Loops #linebreak()in Digit Copying]
#v(0.26em)
#text(size: 13pt, fill: rgb("#48616a"))[Entry and persistence in Llama 3.2 Instruct 1B and 3B]

#v(0.65em)
#text(size: 12pt, weight: "bold")[Abstract]

Digit-copy experiments in Llama 3.2 Instruct separated zero-loop entry from persistence under supplied histories. Periodic prompt tails increased entry in 1B, and 3B had zero unaided entries across 9,000 matched prompts. After eight supplied `000` copies, 3B reached the rollout cap in 28 of 35 fresh cases selected for unaided 1B loops. With input tokens fixed, masking attention to earlier copies reduced continuation in 3B, and first-block MLP swaps shifted the next prediction in both checkpoints. Single-digit targets reduced immediate repetition after a supplied `000` in 1B with the decoding vocabulary fixed. At 1,000 updates, all four adapters added zero digits on prompts where they had all reached the correct answer at a token boundary.

= Introduction

Unwanted repetition can reinforce itself during greedy generation. In experiments with GPT-2 and BART, a sentence became more likely to recur as copies of it accumulated in the model’s context (#ref("S06", "Xu et al., 2022")). Repetition loops have also been documented in the base Llama 3.2 3B model (#ref("S04", "Hiraoka and Inui, 2025")). When two checkpoints produce different numbers of long repetitions, the count leaves two possibilities open. One checkpoint may start repeating less often, or it may break the repetition sooner once it starts.

Copying the first few digits of a number gives a precise place to look for the error. The prompt fixes the correct answer and where it should end. A single token can contain several digits and cross the requested boundary. The first token can also be wrong. If the requested prefix begins with a nonzero digit, `000` is an error before any repetition occurs.

If `000` helps sustain its own repetition, supplying it should elicit another `000` more often than supplying the one-token control `001` on the same prompts. The evidence that repetition strengthens as copies accumulate suggests a stronger possibility. If immediate continuation usually requires access to earlier copies, masking attention to the first seven of eight supplied copies should prevent a ninth `000` on most prompts.

The experiments compared unaided entry and persistence under matched supplied histories in Llama 3.2 Instruct 1B and 3B. An attention mask tested how much continuation depended on earlier copies. Activation swaps tested whether the next prediction could change with the input tokens fixed. A separate fine-tuning comparison examined whether changing target segmentation affected repetition after an error or stopping after a correct answer.

= Related work

Studies of degeneration in open-ended text have examined what happens once a repeat is already present. #ref("S06", "Xu et al. (2022)") varied how much repetition was in the model’s context and measured its effect on sentence continuation. In digit copying, a single token can account for a whole repeat. That makes it possible to measure a first `000`, the next copy, and a sustained run as separate outcomes.

#ref("S04", "Hiraoka and Inui (2025)") compared neuron activity before and after repetition began and induced or suppressed repetitions by editing sets of feed-forward neurons. The activation swap in this study isolated one module output at one position with the recipient’s input tokens fixed. Whether another copy is a failure also depends on the instruction. #ref("S03", "Yona et al. (2025)") studied models that abandoned an explicitly requested repetition after long runs disrupted an attention circuit. In the copy task, another `000` extends an answer that is already wrong.

#ref("S09", "Singh and Strouse (2024)") used commas to change how GPT-3.5 and GPT-4 grouped digits at inference and measured the effect on arithmetic accuracy. The grouping also matters for judging a copied answer because a token can span the requested digit boundary. The adapter comparison varied how the same answer was tokenized for training and evaluated both adapters with the shared vocabulary and decoding rule.

#pagebreak()
= Methods

== Data and splits

Both datasets asked the model to copy the first specified number of digits. In one pair from the frozen benchmark, the inputs were `824434824434824434` (periodic, @fig-prompt) and `824434824448432344` (shuffled). Both asked for the first seven digits, `8244348`. The benchmark contained 3,000 original motif pairs (6,000 prompts) and 1,500 fresh pairs (3,000 prompts). The six-digit motifs were disjoint across cohorts. Both frozen checkpoints received all 9,000 prompts. The first-token replay and 1B activation scan used the original cohort. The confirmation swaps used the fresh cohort.

In the adapter dataset, an eight-digit source number generated six prompts, one for each prefix length from two through seven. For example, all six prompts for `21118892`, with answers from `21` through `2111889`, went into the validation split. The dataset comprised 3,600 training prompts from 600 numbers, 360 validation prompts from 60, and 6,000 held-out prompts from 1,000. Both target encodings used the same training split. The exact-boundary tests used the held-out split, and the repetition tests used the frozen benchmark.

== Copy benchmark

The benchmark tested whether the order of the unused digits affected how often generation started with `000`. For each pair, the generator drew a distinct six-digit motif with at least four different digits and repeated it three times. To make the matched input, it shuffled the last nine digits and rejected shuffles that left adjacent copies of a six-digit substring. The requested length alternated between six and seven digits across pairs. Within each pair, the requested answer, the first nine input digits, and the count of each digit stayed fixed.

#block(breakable: false)[
  The benchmark used Llama 3.2 Instruct 1B and 3B for the chat task (#ref("S13", "Meta, 2024")). Comparing the two sizes kept the tokenizer and chat template fixed. @fig-prompt shows a benchmark input that led to a zero loop in 1B.

  #figure(
    prompt-figure(),
    kind: image,
    caption: [Rendered copy prompt, wrapped before the assistant header. The archived 1B output contained 48 copies of `000`, or 144 zeros.],
  ) <fig-prompt>
]

The tokenizer groups consecutive ASCII digits from left to right, taking three whenever possible before byte-pair encoding (#ref("S10", "Meta’s Llama 3 tokenizer")). The correct answer in @fig-prompt is `8244348`, which tokenizes as #box[`824 | 434 | 8`]. After #box[`824 | 434`], a token such as `812` would supply the correct seventh digit and cross the boundary by two digits. Both models ran in BF16 with scaled dot-product attention. Greedy decoding ended on stop token 128001, 128008, or 128009, or at a cap of 48 new tokens.

Entry means that the first answer token is `000`. The benchmark defines a _severe run_ as at least 30 consecutive leading ASCII digits after optional whitespace. This cutoff is a reporting convention for outputs several times longer than the requested prefix. A _zero loop_ consists of at least ten leading `000` tokens, which reaches the same 30-digit cutoff. The paired comparisons used percentile intervals from 2,000 bootstrap resamples of whole motif pairs.

== Forced histories and activation swap

To test whether the first wrong token encouraged another copy, both checkpoints replayed the same 384 prompts from 192 randomly sampled original motif pairs. Each replay supplied `000`, `001`, or the correct first token and allowed up to 47 new tokens. The `001` control differed from `000` only in the final digit and occupied one token, keeping the supplied answer the same length in digits and tokens. The correct first token served as a separate control for starting the requested answer. The outcomes were an immediate `000` and a run of at least nine new copies, enough to meet the zero-loop cutoff after a supplied `000`.

#pagebreak()

The eight-token experiment used the same control at the end of an otherwise identical history. Both histories began with seven copies of `000`. History $h_0$ ended in `000` and $h_1$ ended in `001`. Both checkpoints received the same 105 original prompts that had looped unaided in 1B and their 69 nonlooping twins. The mask blocked attention to the first seven answer positions and preserved all position IDs. The outcome was the ninth answer token.

The 1B discovery scan used the 105 original loop prompts. At answer position eight, it swapped the embedding output and each of the 16 blocks’ self-attention and MLP outputs, one site at a time. The confirmation tested the embedding and first-block MLP swaps in both checkpoints on the same 35 fresh 1B loop prompts from 33 motifs. Each swap used a forward hook to replace the recipient’s output at position eight with the donor’s in both directions. For the MLP, the replacement occurred before residual addition (@fig-architecture). #ref("S11", "Transformers v4.56.2.") #ref("S05", "Heimersheim and Nanda (2024).")

#figure(intervention-figure(), kind: image, caption: [Llama decoder architecture and the first-block MLP intervention at answer position eight.]) <fig-architecture>

The edit occurred once, on the pass that scored token nine. The rollout used that pass’s cache and allowed up to 40 new tokens, including token nine. An immediate stop means that token nine is one of the configured stop tokens. The other endpoint was the length of the leading run of new `000` tokens. Controls were the unedited pass and one pseudorandom edit direction per model at the first-block MLP, scaled to the size of each corresponding swap.

== Target-encoding adaptation

The two training conditions held the prompt IDs and decoded answer fixed. The native condition used the tokenizer’s usual answer tokens. The digit condition used existing single-digit tokens, placing the same end-of-turn target after a longer sequence.

#block(breakable: false)[#lora-targets(json(evidence + "/zero-loop.json").models.native.training)]

Both conditions used rank-8 LoRA adapters on the query and value projections. #ref("S12", "Hu et al. (2022, §7.2)") found that rank 8 performed comparably to rank 64 on WikiSQL and MultiNLI when adapting those projections in GPT-3. The frozen models could already copy some prefixes correctly, so a small update was a reasonable starting point for testing how target encoding affected stopping. The loss averages numeric-token cross-entropy within each answer and adds 0.25 times its end-of-turn cross-entropy. Evaluation used the original vocabulary and greedy decoding.

#pagebreak()
The repetition evaluation tested how training changed the response to an already incorrect answer. Both seed-42 1B adapters at 1,000 updates reused the frozen checkpoints’ 384-prompt replay after one supplied `000`. The evaluation tracked the next token and whether the run reached ten copies. A separate test scored just the next token after 32 supplied copies on the 105 original 1B loop prompts.

The other evaluation tested whether trained models added digits after reaching the correct answer. It compared both model sizes and both target encodings using seed 43, evaluating the same 6,000 held-out prompts at 100, 250, 500, and 1,000 updates. At each update, a prompt entered the comparison only if all four conditions reached the correct answer at a token boundary. The outcome was whether a later token extended that numeral with extra digits. The eligible set could change from one update to the next.

= Results

== Unaided entry and persistence

Of 9,000 unaided answers from 1B, 1,496 began with `000` and 150 met the severe-run cutoff. Both counts were zero for 3B. A periodic tail increased the 1B first-token `000` rate by 12.2 percentage points in the original cohort (95% paired bootstrap interval 11.0–13.6) and 11.4 points in the fresh cohort (9.6–13.1). Of the 1,496 1B answers that began with `000`, 140 reached ten copies.

In the separate replay, a supplied `000` led to another copy on all 384 prompts in 1B and on 274 in 3B (@fig-feedback). Counting the supplied token, 24 of the 1B runs and none of the 3B runs reached ten copies. After a supplied `001`, 1B chose `000` on 4 prompts and 3B on 6. After the correct first token, the counts were 12 and 0. No control run began with nine new copies of `000`.

#figure(chart("entry-feedback"), caption: [Unaided entry across the full 9,000-prompt benchmark and immediate repetition on 384 prompts from 192 randomly sampled original pairs. Both checkpoints received the same prompts in each comparison.]) <fig-feedback>

After eight supplied copies on the 35 fresh prompts selected for unaided loops in 1B, both checkpoints continued with `000` on every prompt. Of the 3B runs, 28 reached the 40-token cap (@fig-swap).

== History masking and activation swaps

On the same 105 original 1B loop prompts, masking the first seven copies reduced ninth-token `000` counts from 105 to 93 in 1B and from 101 to 17 in 3B. With `001` at position eight and the full history visible, immediate stops occurred on 174 of 174 loop prompts and twins in 1B and 172 of 174 in 3B.

In the 1B discovery scan, the first block’s MLP had the largest effect in both directions among block outputs. Swapping in its output from the `001` history stopped 103 of 105 `000` recipients immediately. The reverse swap produced another `000` on all 105 recipients.

On the fresh prompts, swapping in the MLP output from the `001` history produced an immediate stop on 34 of the 35 prompts in 1B and all 35 in 3B. The unedited `001` histories always stopped. The reverse swap led to at least two copies on all 35 prompts in 1B and on 26 in 3B (@fig-swap).

#pagebreak()
#figure(chart("swap-outcomes"), caption: [Stop and repeat outcomes on fresh 1B loop prompts. Each condition covers the same 35 prompts. Forty new copies reached the cap.]) <fig-swap>

On the eight-copy history, the norm-matched random edit produced zero immediate stops in 1B and six in 3B. It reduced the number of 1B runs reaching the cap from 31 to 23. Swapping the embedding output stopped both checkpoints immediately on all 35 `000` histories. Its reverse led both checkpoints to make at least two copies on all 35 `001` histories.

== Effects of target encoding

After 1,000 updates in the seed-42 1B replay, the digit-target adapter chose `000` after one supplied copy on 91 of 384 prompts. The native-target adapter did so on 355. Both adapters had zero ten-copy runs in that replay. In the separate next-token test on 105 original 1B loop prompts, a history of 32 supplied copies led the native adapter to choose `000` on all 105 and the digit adapter on 103 (@fig-lora).

#figure(chart("lora-repetition"), caption: [Frozen 1B and seed-42 1B adapters at 1,000 updates. The one-copy replay reused the 384 prompts in @fig-feedback and counted leading copies. The 32-copy test used the 105 original prompts on which frozen 1B looped unaided.]) <fig-lora>

Early extra digits in the seed-43 comparison occurred only in the digit-target arms. At 1,000 updates, all four arms had zero continuations among the 5,935 prompts eligible at that checkpoint (@tab-continuation). For 3B at 250 updates, native targets yielded zero continuations in seeds 45 and 46. Digit targets yielded zero of 5,834 eligible prompts in seed 45 and two of 5,714 in seed 46. All four 3B evaluations had zero severe runs.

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
  kind: table, caption: [Prompts with extra digits. At each update, eligibility was recomputed on the same 6,000 held-out prompts and required all four arms to reach the correct answer at a token boundary.],
) <tab-continuation>

#pagebreak()
= Discussion

The Llama 3.2 Instruct experiments distinguish a checkpoint’s tendency to produce the first `000` from its ability to sustain a zero loop. 3B never began an answer with `000` on the digit-copy benchmark and repeated to the rollout cap on most fresh 1B loop prompts after eight supplied copies. The shared tokenizer encoded `000` as one token in both checkpoints. In 1B, periodic tails increased entry relative to shuffled tails with the requested answer held fixed. The change in prompt token identity and order affected the first prediction, before any feedback from the answer.

Both checkpoints emitted `000` on more prompts after a supplied `000` than after either control, showing that the kind of repetition feedback reported at the sentence level by #ref("S06", "Xu et al. (2022)") can occur with a single token. The eight-copy mask tested the stronger prediction that continuation usually depended on access to earlier copies. On the original prompts that had looped in 1B, masking the first seven copies while holding the eighth token and its position fixed usually prevented a ninth `000` in 3B. Most 1B runs still produced a ninth copy under the same mask.

With the input history fixed, swapping the first block’s MLP output at position eight shifted the next prediction toward the behavior observed on the donor history in both directions. On the eight-copy history, the swap from the `001` donor produced more immediate stops than the norm-matched random edit in both checkpoints. The MLP output can therefore influence whether repetition continues. The embedding swap also shifted the stop-or-repeat decision toward the donor’s. The donor and recipient histories differed at their final token, so the swaps are consistent with the MLP output carrying information about that token’s identity.

Training with single-digit targets changed how 1B responded to the same supplied error. In the one-copy replay, the digit-target adapter produced another `000` less often than the native-target adapter with the decoding vocabulary held fixed. After 32 copies on the original prompts that had looped in frozen 1B, both adapters usually produced another `000`. The change to target segmentation affected both the answer prefixes seen during training and the position at which the model was supervised to end its turn.

The one-copy replay measured the response to an error already present in the answer. The stopping test in @tab-continuation asked whether target segmentation also affected stopping after a correct copy. Early in the matched seed-43 comparison, extra digits appeared only in the digit-target arms. At 1,000 updates, none of the four arms added digits on the 5,935 prompts where all four had reached the correct answer at a token boundary.

= Conclusion

The unaided zero-loop rate is the product of the probability of emitting the initial `000` and the probability of persistence conditional on that token. Reordering unused digits changed entry in 1B before any answer-token feedback. At fixed token histories, access to earlier copies in 3B and the first block’s MLP output in both checkpoints had causal effects on continuation. Digit-target training reduced immediate propagation of a supplied `000` error in 1B with the decoding vocabulary fixed. Termination at the requested digit boundary is evaluated on a disjoint set of histories that already contain the correct prefix.

#heading(numbering: none)[References]

#text(size: 9.5pt)[
  #ref("S04", "Hiraoka, T. and Inui, K. (2025).") Repetition Neurons: How Do Language Models Produce Repetitions? _NAACL_, 483–495.

  #ref("S05", "Heimersheim, S. and Nanda, N. (2024).") How to Use and Interpret Activation Patching. _arXiv:2404.15255_.

  #ref("S12", "Hu, E. J., et al. (2022).") LoRA: Low-Rank Adaptation of Large Language Models. _ICLR_.

  #ref("S13", "Meta (2024).") Llama 3.2 model card.

  #ref("S10", "Meta.") Llama 3 tokenizer source.

  #ref("S09", "Singh, A. K. and Strouse, D. (2024).") Tokenization Counts: The Impact of Tokenization on Arithmetic in Frontier LLMs. _arXiv:2402.14903_.

  #ref("S11", "Hugging Face (2025).") Llama decoder implementation in Transformers v4.56.2.

  #ref("S06", "Xu, J., Liu, X., Yan, J., Cai, D., Li, H., and Li, J. (2022).") Learning to Break the Loop: Analyzing and Mitigating Repetitions for Neural Text Generation. _NeurIPS 35_.

  #ref("S03", "Yona, I., Shumailov, I., Hayes, J., and Gandelsman, Y. (2025).") Interpreting the Repeated Token Phenomenon in Large Language Models. _ICML_, 72535–72555.
]
