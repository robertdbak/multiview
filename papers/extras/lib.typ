// Shared layout, theorem box, title banner, and bibliography helpers for
// the companion papers in `extras/` (`usability_guide.typ`, `alignment_cartography.typ`).
//
// Do NOT put `#show: conf.with(` at column 0 in this library file (entry-point
// documents own `#show: conf.with(...)`).

#let accent = rgb("#1f4e9c")

#let conf(
  title: "",
  author: ("Robert Bąk", "Gemini Carbon"),
  lang: "en",
  margin: (x: 1.96cm, y: 1.58cm),
  size: 9.8pt,
  text-fill: black,
  font: ("New Computer Modern", "Libertinus Serif"),
  leading: 0.54em,
  numbering: "1.1",
  h1: (0.48em, 0.17em),
  h2: (0.32em, 0.12em),
  raw-size: 0.90em,
  math-numbering: "(1)",
  table-inset: (x: 5pt, y: 3.1pt),
  doc,
) = {
  set document(title: title, author: author)
  set page(paper: "a4", margin: margin, numbering: "1")
  set text(font: font, size: size, lang: lang, fill: text-fill)
  set par(justify: true, leading: leading)
  set heading(numbering: numbering)
  set math.equation(numbering: math-numbering)
  show heading.where(level: 1): it => {
    v(h1.at(0))
    it
    v(h1.at(1))
  }
  show heading.where(level: 2): it => {
    v(h2.at(0))
    it
    v(h2.at(1))
  }
  show link: set text(fill: accent)
  show ref: set text(fill: accent)
  show raw.where(block: false): set text(size: raw-size)
  set table(
    stroke: (x, y) => if y == 0 { (bottom: 0.7pt) } else { none },
    inset: table-inset,
    align: left,
  )
  show table: set par(justify: false)
  show table.cell.where(y: 0): set text(weight: "bold")
  doc
}

#let thm-maker(inset, color: accent, fill: rgb("#f7f9fc")) = (title, body) => block(
  stroke: (left: 2pt + color),
  fill: fill,
  inset: inset,
  width: 100%,
)[#text(weight: "bold")[#title.] #body]

#let thm = thm-maker((x: 9pt, y: 5.8pt))

#let title-banner(
  main-title: [Algebra for Imperfect Views],
  subtitle: [],
  tagline: [Robert Bąk (#link("mailto:robert_d_bak@pm.me")[`robert_d_bak@pm.me`]), Gemini Carbon · November 2026 \ companion to `minimal_core.pdf`],
) = {
  align(center)[
    #text(size: 15.6pt, weight: "bold")[#main-title]
    #v(0.18em)
    #text(size: 11.0pt)[#subtitle]
    #v(0.38em)
    #text(size: 9.3pt)[#tagline]
  ]
}

#let render-bib(bib-path: "refs.bib", size: 8.95pt) = {
  v(0.26em)
  text(size: size)[
    #bibliography(bib-path, style: "springer-mathphys")
  ]
}
