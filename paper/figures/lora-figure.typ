// Compare supervision at the same prompt and decoded answer.
#let lora-targets() = {
  let training = json("../../evidence/zero-loop.json").models.native.training
  let example = training.tokenization_audit.examples.find(item => item.answer == "4729")
  let digits = example.answer.split("").filter(digit => digit != "")
  let ink = rgb("#26343a")
  let muted = rgb("#68767c")
  let teal = rgb("#246779")
  let rust = rgb("#a75236")
  let rule = rgb("#dce4e5")
  let eot = rgb("#e2eaec")
  set text(font: "DejaVu Sans", size: 8.8pt, fill: ink)

  let token(label, color, fill) = box(
    width: 100%, height: 15pt, radius: 1.8pt, fill: fill,
    align(center + horizon,
      text(font: "DejaVu Sans Mono", size: 9pt, weight: "bold", fill: color, label)),
  )
  let target-row(name, pieces, color, fill) = (
    text(fill: color, weight: "bold", name),
    ..pieces.map(piece => token(piece, color, fill)),
    token("EOT", ink, eot),
    ..range(4 - pieces.len()).map(_ => []),
    text(fill: muted)[EOT at position #(pieces.len() + 1)],
  )

  block(width: 100%, breakable: false)[
    #grid(
      columns: (1fr, auto),
      column-gutter: 10pt,
      align: (left, right),
      [*Same prompt* #h(4pt) #text(size: 8pt)[Return the first 4 digits of 47291865. Answer with only the number.]],
      [*Decoded answer* #h(3pt) #text(font: "DejaVu Sans Mono")[#example.answer]],
    )
    #v(4pt)
    #line(length: 100%, stroke: 0.55pt + rule)
    #v(3pt)
    #grid(
      columns: (109pt, 41pt, 41pt, 41pt, 41pt, 41pt, 1fr),
      column-gutter: 6pt,
      row-gutter: 2.5pt,
      align: horizon,
      text(size: 8pt, fill: muted)[Target token position],
      ..range(1, 6).map(pos => align(center, text(size: 8pt, fill: muted, str(pos)))),
      [],
      ..target-row([Native target], example.native_pieces, teal, rgb("#eef4f5")),
      ..target-row([Digit target], digits, rust, rgb("#faf0ec")),
    )
    #v(5pt)
    #grid(
      columns: (1fr, auto),
      column-gutter: 10pt,
      align: (left, right),
      text(size: 8.4pt)[Frozen Llama 3.2 Instruct · separate rank-#training.rank LoRA on query and value projections],
      text(size: 8.4pt, fill: muted)[Shared end-of-turn token (EOT)],
    )
  ]
}
