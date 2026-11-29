// Self-contained Minimal Core edition (`minimal_core.typ` -> `minimal_core.pdf`):
// "Algebra for Imperfect Views"
//
// Sections 1–4 develop the pure linear and second-moment algebra over any ordered
// field F — zero analytic, Fourier, manifold, or distributional side-assumptions —
// with every core algebraic identity and limit constructively verified over
// `CommRing R` / `LinearOrderedCommRing R` in `lean/MinimalCore.lean`
// (`leanprover/lean4:v4.36.0`, `Init` only, `autoImplicit = false`, 0 `sorry`, 0 custom axioms);
// Appendix B records the optional continuum harmonic/manifold bridge over R.
//
// Build PDF:
//   typst compile minimal_core.typ minimal_core.pdf
// Verify Lean 4 formalisation:
//   lean lean/MinimalCore.lean


#import "minimal_core_shared.typ": *

#show: conf.with(
  title: "Algebra for Imperfect Views",
  author: ("Robert Bąk", "Gemini Carbon"),
)

#align(center)[
  #text(size: 15.2pt, weight: "bold")[Algebra for Imperfect Views]
  #v(0.14em)
  #text(size: 10.7pt)[How three views calibrate each other without a reference standard]
  #v(0.26em)
  #text(size: 9.1pt)[Robert Bąk (#link("mailto:robert_d_bak@pm.me")[`robert_d_bak@pm.me`]), Gemini Carbon · November 2026 \ self-contained algebra (`0 sorry`, zero-dependency Lean 4 Core verified)]
]


#block(
  stroke: (left: 2.2pt + accent),
  fill: rgb("#f6f8fc"),
  inset: (x: 8.5pt, y: 5.0pt),
  radius: (right: 2pt),
  width: 100%,
)[
  *Summary.* Let $M$ imperfect *views* measure one unobserved state $s$
  through separate linear lenses and private errors. Because every observation
  splits by *linear addition (`+`)* into a single shared term $A_m s$ plus a
  view-private term $epsilon_m$ (absorbing view $m$'s constant offset,
  structured private state, and instrument noise), expectations, bilinear
  covariances, precision-weighted quadratic forms, and least-squares projections
  split into two non-interfering summands. Whenever at least three views
  (or disjoint stacked groups) have pairwise uncorrelated private fluctuations,
  cross-covariances annihilate every private summand in closed form and identify
  each view's shared-signal covariance and private-noise covariance without
  a reference standard. Across Sections #ref(<sec-setting>, supplement: none)–#ref(<sec-limits>, supplement: none),
  nothing requires a continuum, densities, or square roots: every identity uses
  only `+`, `−`, `×`, and matrix inversion over any ordered field $FF$ (such as
  $QQ$ or $RR$, for discrete, finite-sample, or continuous states; plus
  finite-table independence in Limit 4) and its algebraic skeleton over
  commutative rings is constructively kernel-checked in @app-lean in pure Lean 4
  Core with zero external dependencies (@app-harmonics summarizes the continuum
  harmonic and manifold extension over $RR$).
]


#minimal-core-body()
