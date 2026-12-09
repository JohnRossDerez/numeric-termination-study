// One direction of the position-eight swap. The reverse uses the same hook.
#let intervention-figure() = {
  let ink = rgb("#263b44")
  let muted = rgb("#48616a")
  let rule = rgb("#b9cbd0")
  let blue = rgb("#2f6675")
  let blue-wash = rgb("#eef4f5")
  let amber = rgb("#a45b2a")
  let amber-wash = rgb("#fbf3e9")
  let at(x, y, body) = place(top + left, dx: x, dy: y, body)
  let label(x, y, body, size: 8pt, color: muted, weight: "regular") = {
    at(x, y, text(font: "DejaVu Sans", size: size, fill: color, weight: weight, body))
  }
  let cell(x, y, w, body, fill: blue-wash, edge: rule) = {
    at(x, y, rect(width: w, height: 23pt, radius: 2pt, fill: fill, stroke: 0.55pt + edge,
      inset: 1pt, align(center + horizon,
        text(font: "DejaVu Sans", size: 8pt, fill: ink, body))))
  }
  let right(x, y, len) = {
    at(x, y, line(length: len - 4pt, stroke: 0.8pt + blue))
    at(x + len - 5pt, y - 2.4pt,
      polygon((0pt, 0pt), (5pt, 2.4pt), (0pt, 4.8pt), fill: blue, stroke: none))
  }

  box(width: 491pt, height: 106pt)[
    #label(0pt, 0pt, [Same prompt and checkpoint in both passes], weight: "bold")
    #label(66pt, 14pt, [Positions 1–7])
    #label(152pt, 14pt, [Position 8])
    #label(0pt, 34pt, [Donor], color: amber, weight: "bold")
    #cell(62pt, 27pt, 83pt, [`000` × 7])
    #cell(151pt, 27pt, 45pt, [`001`], fill: amber-wash)
    #right(196pt, 38.5pt, 23pt)
    #cell(219pt, 27pt, 112pt, [Block 0 MLP output], fill: amber-wash)

    #label(0pt, 79pt, [Recipient], color: blue, weight: "bold")
    #cell(62pt, 72pt, 83pt, [`000` × 7])
    #cell(151pt, 72pt, 45pt, [`000`])
    #right(196pt, 83.5pt, 23pt)
    #cell(219pt, 72pt, 112pt, [Replace MLP output], fill: amber-wash, edge: amber)
    #right(331pt, 83.5pt, 14pt)
    #cell(345pt, 72pt, 70pt, [Add residual])
    #right(415pt, 83.5pt, 13pt)
    #cell(428pt, 72pt, 63pt, [Rest of model#linebreak()scores token 9])

    #at(275pt, 50pt, line(length: 18pt, angle: 90deg, stroke: 0.9pt + amber))
    #at(272.6pt, 67pt,
      polygon((0pt, 0pt), (4.8pt, 0pt), (2.4pt, 5pt), fill: amber, stroke: none))
    #label(285pt, 55pt, [Copy output at position 8], size: 7.4pt, color: amber)
    #label(62pt, 98pt, [Recipient token IDs and positions stay fixed.], size: 7.4pt)
  ]
}
