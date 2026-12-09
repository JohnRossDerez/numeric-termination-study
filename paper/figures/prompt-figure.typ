// Read the archived serialization without changing its source bytes.
#let prompt-figure() = {
  let source = read("../figure-1-prompt.txt")
  let turn-end = "<|eot_id|>"
  let assistant = "<|start_header_id|>assistant<|end_header_id|>"
  // The added line break serves only to fit the long line on the page.
  let listing = source.replace(turn-end + assistant, turn-end + "\n" + assistant)
  let rule = 0.55pt + rgb("#d4dcde")

  align(left, block(width: 100%, stroke: (top: rule, bottom: rule), inset: (y: 7pt))[
    #show raw: set text(font: "DejaVu Sans Mono", size: 8.7pt, fill: rgb("#20292e"))
    #set raw(theme: none)
    #set par(leading: 0.35em)
    #raw(listing, block: true)
  ])
}
