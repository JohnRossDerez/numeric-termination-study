// Vector schematic of the position-eight MLP-output interchange.
// Sized for the manuscript's 6.82 in text block.
#let intervention-figure() = {
  let ink = rgb("#263b44")
  let muted = rgb("#48616a")
  let rule = rgb("#b9cbd0")
  let blue = rgb("#2f6675")
  let blue-wash = rgb("#eef4f5")
  let amber = rgb("#a45b2a")
  let amber-wash = rgb("#fbf3e9")
  let width = 491pt
  let height = 211pt

  let at(x, y, body) = place(top + left, dx: x, dy: y, body)
  let label(x, y, body, size: 7.3pt, color: muted, weight: "regular") = {
    at(x, y, text(font: "DejaVu Sans", size: size, fill: color, weight: weight, body))
  }
  let box-at(x, y, w, h, body, fill: white, edge: rule, size: 7.9pt, weight: "regular") = {
    at(x, y, rect(width: w, height: h, radius: 2pt, fill: fill,
      stroke: 0.55pt + edge, inset: 1.4pt,
      align(center + horizon,
        text(font: "DejaVu Sans", size: size, fill: ink, weight: weight, body))))
  }
  let seg(x, y, len, angle: 0deg, color: blue, thick: 0.8pt) = {
    at(x, y, line(length: len, angle: angle, stroke: thick + color))
  }
  let right(x, y, len, color: blue) = {
    seg(x, y, len - 4pt, color: color)
    at(x + len - 5pt, y - 2.4pt,
      polygon((0pt, 0pt), (5pt, 2.4pt), (0pt, 4.8pt), fill: color, stroke: none))
  }
  let down(x, y, len, color: blue) = {
    seg(x, y, len - 4pt, angle: 90deg, color: color)
    at(x - 2.4pt, y + len - 5pt,
      polygon((0pt, 0pt), (4.8pt, 0pt), (2.4pt, 5pt), fill: color, stroke: none))
  }
  let up(x, y, len) = {
    seg(x, y + 4pt, len - 4pt, angle: 90deg)
    at(x - 2.4pt, y,
      polygon((2.4pt, 0pt), (4.8pt, 5pt), (0pt, 5pt), fill: blue, stroke: none))
  }
  let dot(x, y, color: blue) = at(x - 1.7pt, y - 1.7pt,
    circle(radius: 1.7pt, fill: color, stroke: none))

  box(width: width, height: height)[
    // The two source histories differ only in their eighth answer token.
    #box-at(0pt, 0pt, 174pt, 42pt, [
      #text(size: 7.1pt, weight: "bold", fill: blue)[RECIPIENT · fixed input IDs]
      #linebreak()
      prompt + `000` × 7 + {`000` or `001`}
    ], fill: blue-wash, edge: rule, size: 7.4pt)
    #box-at(183pt, 0pt, 173pt, 42pt, [
      #text(size: 7.1pt, weight: "bold", fill: amber)[DONOR · complementary tail]
      #linebreak()
      same prompt + `000` × 7 + {`001` or `000`}
      #linebreak()
      Block 0 MLP vector at answer position 8
    ], fill: amber-wash, edge: rgb("#dcc7b2"), size: 7.4pt)
    #box-at(366pt, 0pt, 125pt, 42pt, [
      #text(size: 7.1pt, weight: "bold", fill: blue)[SAME CHECKPOINT]
      #linebreak()
      1B and 3B run separately
    ], fill: blue-wash, edge: rule, size: 7.35pt)

    // Block 0: two pre-norm sublayers and two additive residuals.
    #at(0pt, 50pt, rect(width: 360pt, height: 161pt, radius: 3pt,
      fill: white, stroke: 0.7pt + rule, inset: 0pt))
    #label(42pt, 56pt, [DECODER BLOCK 0 · expanded], size: 7.45pt,
      color: muted, weight: "bold")
    #down(22pt, 42pt, 55pt)
    #label(40pt, 80pt, [token embedding], size: 7pt)

    #box-at(12pt, 97pt, 21pt, 21pt, [$x_0$], fill: blue-wash, size: 8pt)
    #box-at(44pt, 94pt, 49pt, 28pt, [RMSNorm#linebreak()input], fill: blue-wash, size: 7.5pt)
    #box-at(103pt, 94pt, 63pt, 28pt, [causal GQA#linebreak()+ RoPE], fill: blue-wash, size: 7.5pt)
    #box-at(180pt, 99pt, 17pt, 18pt, [+], fill: white, size: 10pt, weight: "bold")
    #box-at(206pt, 94pt, 48pt, 28pt, [RMSNorm#linebreak()post-attn], fill: blue-wash, size: 7.3pt)
    #box-at(264pt, 94pt, 47pt, 28pt, [SwiGLU#linebreak()MLP], fill: blue-wash, size: 7.6pt)
    #box-at(340pt, 99pt, 17pt, 18pt, [+], fill: white, size: 10pt, weight: "bold")

    #right(33pt, 108pt, 11pt)
    #right(93pt, 108pt, 10pt)
    #right(166pt, 108pt, 14pt)
    #right(197pt, 108pt, 9pt)
    #right(254pt, 108pt, 10pt)
    #right(311pt, 108pt, 6pt)
    #right(325pt, 108pt, 15pt, color: amber)

    // The hook is at the module return, before the second residual addition.
    #at(317pt, 104pt, circle(radius: 4pt, fill: amber-wash,
      stroke: 1pt + amber))
    #label(227pt, 125pt, [Forward hook at MLP output], size: 7.15pt, color: amber,
      weight: "bold")
    #label(227pt, 136pt, [down(SiLU(gate(x)) ⊙ up(x))], size: 6.6pt)
    #down(321pt, 42pt, 62pt, color: amber)

    // The lower wires represent the unchanged residual streams.
    #dot(33pt, 108pt)
    #seg(33pt, 108pt, 43pt, angle: 90deg)
    #seg(33pt, 151pt, 155pt)
    #up(188pt, 117pt, 34pt)
    #label(67pt, 138pt, [attention residual], size: 7pt)

    #dot(197pt, 108pt)
    #seg(197pt, 108pt, 67pt, angle: 90deg)
    #seg(197pt, 175pt, 151pt)
    #up(348pt, 117pt, 58pt)
    #label(215pt, 162pt, [MLP residual], size: 7pt)

    #label(12pt, 191pt,
      [Only the eighth-position MLP output is replaced. Recipient token IDs and positions stay fixed.],
      size: 7.05pt, color: muted)

    // The last position of the full initial pass scores token nine.
    #at(371pt, 50pt, rect(width: 120pt, height: 161pt, radius: 3pt,
      fill: white, stroke: 0.7pt + rule, inset: 0pt))
    #label(382pt, 56pt, [DOWNSTREAM + HEAD], size: 7.15pt,
      color: muted, weight: "bold")
    #box-at(380pt, 83pt, 102pt, 36pt, [blocks 1–15 (1B)#linebreak()blocks 1–27 (3B)],
      fill: blue-wash, size: 7.5pt)
    #box-at(380pt, 132pt, 102pt, 19pt, [final RMSNorm], fill: blue-wash,
      size: 7.5pt)
    #box-at(380pt, 163pt, 102pt, 19pt, [LM head], fill: blue-wash,
      size: 7.5pt)
    #box-at(380pt, 191pt, 102pt, 17pt, [answer token 9 logits],
      fill: amber-wash, edge: rgb("#dcc7b2"), size: 7.1pt)
    #right(357pt, 108pt, 23pt)
    #down(431pt, 119pt, 13pt)
    #down(431pt, 151pt, 12pt)
    #down(431pt, 182pt, 9pt)
  ]
}
