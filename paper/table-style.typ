#let tbl(cols, headers, rows, alignment) = {
  set text(size: 9.7pt)
  table(
    columns: cols,
    align: alignment,
    inset: (x: 8pt, y: 5.5pt),
    stroke: 0.44pt + rgb("#becbd0"),
    fill: (x, y) => if y == 0 { rgb("#eaf0f1") },
    table.header(..headers.map(cell => strong(cell))),
    ..rows.map(cell => if type(cell) == int { [#cell] } else { cell }),
  )
}
