// Self-contained Essay + Minimal Core edition (`minimal_core_essay.typ` -> `minimal_core_essay.pdf`):
// "Algebra for Imperfect Views"
//
// Starts with an accessible essay explaining how three error-orthogonal views
// calibrate each other without a reference standard — by observing
// each other's common parts, isolating their own private errors, and translating directly
// into one another — followed by the complete self-contained algebraic core (§§1–4),
// zero-dependency Lean 4 formalisation (`lean/MinimalCore.lean`, `leanprover/lean4:v4.36.0`,
// `Init` only, 0 `sorry`, 0 custom axioms), and continuum harmonic/manifold bridge.
//
// Build PDF:
//   typst compile minimal_core_essay.typ minimal_core_essay.pdf
// Verify Lean 4 formalisation:
//   lean lean/MinimalCore.lean

#import "minimal_core_shared.typ": *

#show: conf.with(
  title: "Algebra for Imperfect Views",
  author: ("Robert Bąk", "Gemini Carbon"),
)

// Essay sections are prose, not the numbered algebraic core ("Sections 1–4"),
// so they carry no number of their own.
#let ssec(body) = heading(level: 2, numbering: none, body)
#let sh(x) = text(fill: accent, $#x$)
#let pr(x) = text(fill: limit-accent, $#x$)
#let zr = text(fill: rgb("#94a3b8"), $0$)
#let walkthrough-box = (title, body) => block(
  stroke: (
    left: 2.2pt + ex-accent,
    top: 0.45pt + rgb("#d0dbf5"),
    right: 0.45pt + rgb("#d0dbf5"),
    bottom: 0.45pt + rgb("#d0dbf5"),
  ),
  fill: rgb("#f6f8fe"),
  inset: (x: 9.5pt, y: 6.5pt),
  radius: (right: 2pt),
  above: 0.72em,
  below: 0.72em,
  width: 100%,
  breakable: true,
)[
  #set par(spacing: 0.72em)
  #text(weight: "bold", fill: ex-accent)[#title.]
  #v(0.18em)
  #body
]

#align(center)[
  #text(size: 15.5pt, weight: "bold")[Algebra for Imperfect Views]
  #v(0.18em)
  #text(size: 10.9pt)[How three views calibrate each other without a reference standard]
  #v(0.35em)
  #text(size: 8.85pt)[Robert Bąk (#link("mailto:robert_d_bak@pm.me")[`robert_d_bak@pm.me`]), Gemini Carbon · November 2026 \ essay + self-contained algebra (`0 sorry`, zero-dependency Lean 4 Core)]
]


#block(
  stroke: (left: 2.2pt + accent),
  fill: rgb("#f6f8fc"),
  inset: (x: 9pt, y: 6.2pt),
  radius: (right: 2pt),
  width: 100%,
)[
  *Summary.* How can imperfect sensors, models, or *views* calibrate each other
  without a *reference standard*? The counter-intuitive answer is that views
  never calibrate against an external standard at all — they calibrate *against
  each other*. Algebra on a single view cannot erase per-snapshot noise or
  invent missing dimensions, yet three or more views observing the same
  events through linear addition can isolate *each other's shared parts*
  whenever their *private errors are pairwise orthogonal* (uncorrelated across
  views in the population, growing sharper as snapshot count $N$ increases).
  Cross-covariances wipe out private noise between every pair of views, and a
  third view supplies a *baseline* that breaks the two-view seesaw — even when
  that third view is the noisiest in the room. Therefore every view learns how to
  translate into its partners, which part of itself is private noise, and how
  to fuse into a consensus cleaner than any individual view.


  Sections #ref(<sec-setting>, supplement: none)–#ref(<sec-limits>, supplement: none)
  develop the exact algebra over any ordered field $FF$ (such as $QQ$ or $RR$,
  requiring zero continua, densities, or square roots), @app-lean verifies its
  identities and four hard limits in pure Lean 4 Core with zero external
  dependencies, and this repository ships open-source suites for both
  multi-view scientific sensing and language-model geometry & alignment.
]

#block(
  width: 100%,
  inset: (left: 0pt, y: 0pt),
  above: 0.8em,
  below: 0.5em,
)[
  #set text(size: 0.78em)
  #set par(justify: false, leading: 0.52em, first-line-indent: 0pt)
  To my wife — for everything. \
  To Ludomir Newelski — for the topological intuitions that have stayed with me ever since. \
  To Google Gemini — for enabling experimental mathematics. \
  To open models — for letting us go down the rabbit hole.
]


#show quote.where(block: true): it => {
  align(right)[#block(
    width: 50%,
    inset: (left: 0pt, y: 0pt),
    above: 0.95em,
    below: 0.85em,
  )[
    #set text(style: "italic", size: 0.78em)
    #set par(justify: false)
    #it.body
    #v(0.2em)
    #align(right)[#text(size: 0.70em, style: "normal")[— #it.attribution]]
  ]]
}

#quote(
  block: true,
  attribution: [Lewis Carroll, _Through the Looking-Glass_, ch. XII],
)[
  “That’s very important,” the King said, turning to the jury. They were just
  beginning to write this down on their slates, when the White Rabbit
  interrupted: “Unimportant, your Majesty means, of course,” he said in a very
  respectful tone, but frowning and making faces at him as he spoke.

  “Unimportant, of course, I meant,” the King hastily said.
]

#[
#set par(leading: 0.62em, spacing: 1.15em, first-line-indent: 0pt)
#set list(spacing: 0.65em)
#set enum(spacing: 0.65em)

Our everyday intuition about calibration and learning rests on an external
*reference standard*. To check whether a thermometer drifts, we dip it beside a
calibrated reference; to grade an instrument or a model, we compare its readings
against an answer key and crown the sharpest view as reference. Formally,
textbook calibration assumes an external oracle with unit lens and zero error —
handing out the true state $s$ directly so we can subtract it from each
imperfect reading and read off every distortion and error at once.

What if no view — not even the best — is ever compared against anything outside
the group? Remove the oracle, the privileged units, and any external
coordinate frame altogether. Every view in the room is shifted, crooked, and
noisy: view 1 tilts the coordinates and blurs horizontally, view 2 shears them
and jitters vertically, and view 3 mixes both axes with heavy noise. Algebra on
a single view's stream cannot erase its raw per-snapshot noise or invent
missing dimensions: rescaling a single stream scales signal and noise together,
and any direction crushed to zero by a view's lens is gone from that stream
forever.

Yet across a co-experienced sequence of $N$ snapshots, $M >= 3$ imperfect views
measuring the same phenomenon whose private errors do not conspire with one
another *can* calibrate each other. Each view learns to translate into its
partners, each improves its own readings when fused (including the sharpest view
in the room), and each retains both coordinate-aligning _glasses_ and solo
self-denoising shrinkage when it later operates alone. This is *mutual
calibration* — with no external standard — and three caveats keep the intuition
crisp from the start:

- *No outside reference — only internal additive structure.* Beyond co-observed,
  quantifiable streams, the core assumptions are linear superposition of shared
  and private parts, private errors uncorrelated with the shared state and
  pairwise across at least three views (or disjoint view groups), and at least
  two baseline partners resolving the active shared dimensions.
- *Calibration error ($N$) versus per-snapshot noise ($M$).* Across those views,
  *relative linear distortion* and *private noise in off-diagonal
  cross-covariances* cancel *completely* in the population (tightening as
  snapshot count $N$ grows), whereas *per-snapshot private noise* on an
  individual reading is strictly *attenuated* across the $M$ fused views rather
  than driven to zero at finite $M$.
- *Never pre-filter single views before comparing them.* Truncating a single
  view by its own dominant variance (such as single-view PCA) throws away quiet
  shared axes while keeping loud private clutter — what looks biggest inside one
  view is often private noise, whereas the shared part, however small, is what
  carries cross-view structure.

#ssec[The one-line core: every view is a shared part plus a private part]

Everything in this paper hangs on a single linear $+$ sign over an ordered
field $FF$ (such as the rationals $QQ$ or reals $RR$, for $K$-dimensional
unobserved state $s in FF^K$):
#disp[$ h_m = underbrace(sh(A_m s), #text(fill: accent)[Part 1: shared]) + underbrace(pr(epsilon_m), #text(fill: limit-accent)[Part 2: private]) $]
Each view $m in {1, dots, M}$ reports a vector stream $h_m in FF^(D_m)$ (with
mean offset $mu_m := EE[h_m]$ absorbed into $epsilon_m$ when $s$ is centred to
$EE[s] = 0$); part of $h_m$ ($A_m s$) is the shared phenomenon seen through view
$m$'s own crooked linear lens $A_m$, and part of it ($epsilon_m$) is private
clutter (offset, view-specific state, and sensor noise). That single $+$ worked
across every domain we tested — hospital monitors, soil spectrometers,
single-cell multi-omics, and language-model residual streams — for five
structural reasons:

+ *Bilinearity turns $+$ into an exact quarantine wall.* Covariance is bilinear
  over $+$, so pairing two distinct views expands into four additive pieces;
  whenever private errors are uncorrelated with $s$ and with each other, all
  three private terms vanish off-diagonal. Private noise — no matter how large
  or correlated across a view's own channels — stays locked on the diagonal
  blocks and disappears between distinct views, allowing a third view to cancel
  partner lenses and isolate each view's exact shared and private covariances by
  plain subtraction.
+ *$+$ governs how views superpose, not the shape of what they see.* A circle,
  a helix, or a language model's curved concept shell is intrinsically curved,
  yet it still sits inside a finite-dimensional linear ambient span $s in FF^K$.
  Linear $+$ strips view-private noise off that ambient room without flattening
  the curved shell inside it (@app-harmonics).
+ *Real streams really do superpose by $+$.* Transformer residuals update by
  addition ($h_l = h_(l-1) + Delta_"attn" + Delta_"mlp"$); electrical heart and
  brain signals add directly across tissue; and optical absorbance, spectral
  band-powers, and multi-omics counts become additive after taking a logarithm
  (turning multiplication into $+$).
+ *Information precisions add, and arbitrary bases cancel at the boundary.*
  Because private errors enter via $+$, inverse-noise precisions (weighting
  sharp axes up and noisy axes down) sum across views so every added view
  shrinks uncertainty along the directions it sees; and any invertible change
  of coordinates on the shared core cancels identically when predicting
  observable quantities — requiring no PCA, no variance truncation, and no
  matrix square roots.
+ *Where $+$ stops working predicts its own failure modes.* Wherever a system
  violates additive separation or baseline coverage — shared normalization
  coupling (such as softmax), shared confounders hitting multiple views
  together, or world modes seen by fewer than three views — the algebra
  predicts the exact failure mode up front (@sec-limits).

#ssec[Observing each other's shared parts: what "orthogonal" really means]

The word *orthogonal* invites an immediate trap. If three views measured
*orthogonal parts of the world* — Alice tracking only temperature, Bob only
pressure, and Cara only sound, varying independently — they would have *nothing
in common* and could never calibrate one another. Nor do their lenses need to be
orthogonal matrices ($A_m^top A_m = I$); their coordinates can stretch, shear,
mix, or have unequal channel counts $D_m$.

What must be orthogonal is *not what they share, but what is private to each*.
Subtracting each view's mean offset $mu_m = EE[h_m]$ leaves centred fluctuations
$(h_m - mu_m) = A_m s + (epsilon_m - mu_m)$ with shared state covariance
$Sigma_s := "Cov"(s)$, view-space shared covariance
$cal(P)_m := "Cov"(A_m s) = A_m Sigma_s A_m^top$, and private error covariance
$Psi_m := "Cov"(epsilon_m)$. On any single snapshot $t$, shared and private
fluctuations sit summed inside $h_m (t)$ and cannot be separated. Yet when
distinct views have *orthogonal private errors* — $"Cov"(epsilon_i, epsilon_j) = 0$
for $i != j$ and $"Cov"(s, epsilon_m) = 0$, meaning their private glitches do
not conspire in step across the population (Assumption `(A1)`) —
cross-covariance annihilates every private term (Lemma 1):
#disp[$ Sigma_(i j) := "Cov"(h_i, h_j)
  = sh(underbrace("Cov"(A_i s, A_j s), A_i Sigma_s A_j^top))
  + pr(underbrace("Cov"(A_i s, epsilon_j), 0))
  + pr(underbrace("Cov"(epsilon_i, A_j s), 0))
  + pr(underbrace("Cov"(epsilon_i, epsilon_j), 0))
  = sh(A_i Sigma_s A_j^top) quad (i != j). $]
Every snapshot entering $Sigma_(i j)$ was noisy, yet *$Sigma_(i j)$ observes
purely the shared part between view $i$ and view $j$*, with zero private noise.
Private noise stays quarantined on the diagonal blocks
$Sigma_(m m) = cal(P)_m + Psi_m$, while every off-diagonal block $Sigma_(i j)$
isolates only what the two views share.

#ssec[Why one and two views fail, why three lock, and a step-by-step check]

Why isn't one view — or even a pair of views — enough to calibrate itself? We
can see the exact obstacle in high-school algebra with a single number per
snapshot ($h_m = a_m s + epsilon_m$, scaling $s$ to unit variance $"Var"(s) = 1$
so view $m$'s shared variance is $sh(p_m) = sh(a_m^2)$ and its private noise
variance is $pr(psi_m)$) before lifting to multi-dimensional matrices:

- *One view ($M = 1$) — one equation, two unknowns.* Alice can only average the
  squares of her own stream, giving one noisy total $c_(1 1) = sh(p_1) + pr(psi_1)$
  (say `302`). One sum cannot untangle two unknowns: $sh(2) + pr(300) = 302$ and
  $sh(102) + pr(200) = 302$ look identical from inside Alice's data.
- *Two views ($M = 2$) — three equations, four unknowns (the seesaw, Limit 2).*
  Bring in Bob ($m = 2$). Averaging Alice's readings times Bob's kills both
  private glitches, adding one clean cross-product $c_(1 2) = sh(a_1 a_2)$
  alongside their two noisy self-totals $c_(1 1) = sh(a_1^2) + pr(psi_1)$ and
  $c_(2 2) = sh(a_2^2) + pr(psi_2)$. That is *three equations for four unknowns*
  $(a_1, a_2, psi_1, psi_2)$: multiplying Alice's lens by any factor $alpha != 0$
  and dividing Bob's by $alpha$ leaves their cross-product
  $(alpha a_1)(alpha^(-1) a_2) = a_1 a_2 = c_(1 2)$ completely unchanged while
  trading shared signal against private noise inside $c_(1 1)$ and $c_(2 2)$.
  Like two riders on a seesaw, Alice's claimed signal can go up whenever Bob's
  goes down, and nothing in two views can pin the beam.
- *Three views ($M = 3$) — three pairwise products, three unknowns (Theorem 1).*
  Bring in Cara ($m = 3$), whose private glitches are uncorrelated with Alice's
  and Bob's. Three views form *three* distinct pairs — `(1,2)`, `(3,2)`, and
  `(3,1)` — giving three noise-free products $c_(1 2) = sh(a_1 a_2)$,
  $c_(3 2) = sh(a_3 a_2)$, and $c_(3 1) = sh(a_3 a_1)$. Dividing the first by
  the second cancels Bob ($c_(1 2) \/ c_(3 2) = a_1 \/ a_3$), and multiplying by
  the third cancels Cara:
  #disp[$ frac(c_(1 2) dot c_(3 1), c_(3 2))
    = frac((a_1 a_2)(a_3 a_1), a_3 a_2)
    = sh(a_1^2) = sh(p_1), quad
    pr(psi_1) = c_(1 1) - sh(p_1). $]
  In one dimension, this three-way cancellation is Gray and Allan's 1974
  *three-cornered hat* from atomic-clock metrology @gray1974threecornered (and
  remote sensing's *triple collocation* @stoffelen1998toward).

When each view tracks $K >= 2$ coordinates at once, lenses are matrices $A_m$
that tilt, shear, and swap axes rather than single numbers. Matrix
multiplication depends on order, so "dividing by the baseline $Sigma_(3 2)$"
means sandwiching its matrix inverse $Sigma_(3 2)^(-1)$ in the middle (or a
generalised inverse when $D_b, D_c > K$; Theorem 1):
#disp[$ Sigma_(1 2) Sigma_(3 2)^(-1) Sigma_(3 1)
  = (A_1 Sigma_s A_2^top)(A_2^(-top) Sigma_s^(-1) A_3^(-1))(A_3 Sigma_s A_1^top)
  = sh(A_1 Sigma_s A_1^top) = sh(cal(P)_1), quad
  pr(Psi_1) = Sigma_(1 1) - sh(cal(P)_1). $]
Bob's lens $A_2^top$, state covariance $Sigma_s$, and Cara's lens $A_3$ cancel
from the inside out. Better still, Cara's private covariance $Psi_3$ lives only
inside $Sigma_(3 3)$, which never enters the formula — so *Cara can be the
noisiest view in the room without biasing the population calibration* (at finite
$N$, heavier noise in Cara only asks for more snapshots to average out). Cycling
roles gives Bob's shared covariance $cal(P)_2 = A_2 Sigma_s A_2^top$, and
right-multiplying $Sigma_(1 2)$ by $cal(P)_2^(-1)$ (or $K$ anchor rows when
$D_2 > K$) cancels both $s$ and $Sigma_s$ at once:
$tilde(A)_1 = Sigma_(1 2) cal(P)_2^(-1) = A_1 A_2^(-1)$. Its inverse
$L_1 = tilde(A)_1^(-1) = A_2 A_1^(-1)$ acts as *corrective glasses* translating
Alice's coordinates directly into Bob's — and because coordinates are anchored
to a partner view rather than forcing $Sigma_s = I_K$, every step stays
rational linear algebra with no matrix square roots or noisy whitening.

#walkthrough-box([Step-by-step check in whole integers ($N = 6$ snapshots, $K = 2$ coordinates, zero reference standard)])[
  *Step 1 — Hidden world, crooked lenses, and loud private glitches.* Take
  $N = 6$ centred snapshots ($mu_m = 0$, each row summing to `0`, with hidden
  covariance $Sigma_s = frac(1, 6) S S^top = mat(delim: "[", 2, -1; -1, 2)$) in
  small #text(fill: accent)[*shared*] integers ($plus.minus 1, plus.minus 2$)
  viewed through three crooked $2 times 2$ lenses:
  #disp[$ S = sh(mat(delim: "[", 2, 2, -1, -1, -1, -1; -1, -1, 2, 2, -1, -1)), quad
          A_1 = mat(delim: "[", 1, 1; 0, 1), quad
          A_2 = mat(delim: "[", 1, 0; 1, 1), quad
          A_3 = mat(delim: "[", 0, 1; -1, -1). $]
  On each column $mat(delim: "[", s_1; s_2)$ of $S$, Alice's lens $A_1$ reports
  $mat(delim: "[", s_1 + s_2; s_2)$, Bob's $A_2$ reports
  $mat(delim: "[", s_1; s_1 + s_2)$, and Cara's $A_3$ swaps and flips into
  $mat(delim: "[", s_2; -s_1 - s_2)$. Now add much louder
  #text(fill: limit-accent)[*private glitches*] $E_m$ — $plus.minus 30$ on Alice
  at snapshots `(1,2)`, $plus.minus 30$ on Bob at `(3,4)`, and $plus.minus 60$
  on Cara at `(5,6)` (inactive `0`s dimmed). Nobody ever sees $S$, $A_m S$, or
  $E_m$ separately — only the three noisy tables $H_m = sh(A_m S) + pr(E_m)$ on
  the right:
  #disp[$ H_1 &= sh(mat(delim: "[", 1, 1, 1, 1, -2, -2; -1, -1, 2, 2, -1, -1))
            + mat(delim: "[", pr(30), pr(-30), zr, zr, zr, zr; pr(30), pr(-30), zr, zr, zr, zr)
            = mat(delim: "[", pr(31), pr(-29), sh(1), sh(1), sh(-2), sh(-2); pr(29), pr(-31), sh(2), sh(2), sh(-1), sh(-1)), \
          H_2 &= sh(mat(delim: "[", 2, 2, -1, -1, -1, -1; 1, 1, 1, 1, -2, -2))
            + mat(delim: "[", zr, zr, pr(30), pr(-30), zr, zr; zr, zr, zr, zr, zr, zr)
            = mat(delim: "[", sh(2), sh(2), pr(29), pr(-31), sh(-1), sh(-1); sh(1), sh(1), sh(1), sh(1), sh(-2), sh(-2)), \
          H_3 &= sh(mat(delim: "[", -1, -1, 2, 2, -1, -1; -1, -1, -1, -1, 2, 2))
            + mat(delim: "[", zr, zr, zr, zr, zr, zr; zr, zr, zr, zr, pr(60), pr(-60))
            = mat(delim: "[", sh(-1), sh(-1), sh(2), sh(2), sh(-1), sh(-1); sh(-1), sh(-1), sh(-1), sh(-1), pr(62), pr(-58)). $]

  *Step 2 — Average products across the six columns ($Sigma_(i j) = frac(1, 6) H_i H_j^top$).*
  Entry `(r, c)` of $Sigma_(i j)$ multiplies row `r` of $H_i$ by row `c` of $H_j$
  slot-by-slot, adds the six products, and divides by `6`. When Alice multiplies
  row 1 of $H_1$ *by itself*, squaring turns both $+30$ and $-30$ positive:
  #disp[$ Sigma_(1 1)[1, 1]
    = frac(31^2 + (-29)^2 + 1^2 + 1^2 + (-2)^2 + (-2)^2, 6)
    = frac(961 + 841 + 1 + 1 + 4 + 4, 6)
    = frac(1812, 6)
    = 302 = sh(2) + pr(300), $]
  piling private variance (`300` and `1200`) into the hundreds place of the
  three *self-tables*:
  #disp[$ Sigma_(1 1) = mat(delim: "[", 302, 301; 301, 302), quad
          Sigma_(2 2) = mat(delim: "[", 302, sh(1); sh(1), sh(2)), quad
          Sigma_(3 3) = mat(delim: "[", sh(2), sh(-1); sh(-1), 1202). $]
  Now multiply row 1 of $H_1$ by row 1 of $H_2$. On `(1,2)` Bob holds steady at
  `2` while Alice swings $plus.minus 30$, and on `(3,4)` Alice holds steady at
  `1` while Bob swings $plus.minus 30$, so every glitch cancels its twin to zero:
  #disp[$ Sigma_(1 2)[1, 1]
    = frac(overbrace(31 dot 2 + (-29) dot 2, 62 - 58 = 4) + overbrace(1 dot 29 + 1 dot (-31), 29 - 31 = -2) + (-2)(-1) + (-2)(-1), 6)
    = frac(4 - 2 + 2 + 2, 6)
    = sh(1). $]
  Every `300` and `1200` vanishes identically from all *cross-tables*:
  #disp[$ Sigma_(1 2) = sh(mat(delim: "[", 1, 2; -1, 1)), quad
          Sigma_(3 2) = sh(mat(delim: "[", -1, 1; -1, -2)), quad
          Sigma_(3 1) = sh(mat(delim: "[", 1, 2; -2, -1)). $]

  *Step 3 — Why $M = 1$ and $M = 2$ still fail on these exact numbers.*
  - *Alice alone ($M = 1$)* sees only $Sigma_(1 1) = mat(delim: "[", 302, 301; 301, 302)$,
    which could just as well be $sh(mat(delim: "[", 102, 101; 101, 102)) + pr(mat(delim: "[", 200, 200; 200, 200))$
    as $sh(mat(delim: "[", 2, 1; 1, 2)) + pr(mat(delim: "[", 300, 300; 300, 300))$.
  - *Alice and Bob ($M = 2$)* add $Sigma_(1 2)$ and $Sigma_(2 2)$, yet shifting
    `+3` from Alice's `300` noise into her shared table sets
    $cal(P)'_1 = sh(mat(delim: "[", 5, 4; 4, 5))$ and forces Bob's matching
    shared table $cal(P)'_2 = Sigma_(2 1) (cal(P)'_1)^(-1) Sigma_(1 2) = sh(mat(delim: "[", 2, 1; 1, 1))$
    (realised by $Sigma'_s = cal(P)'_2$, $A'_2 = I_2$, and
    $A'_1 = Sigma_(1 2) (Sigma'_s)^(-1) = mat(delim: "[", -1, 3; -2, 3)$),
    reproducing the *exact same* $Sigma_(1 1)$, $Sigma_(1 2)$, and $Sigma_(2 2)$:
    #disp[$ cal(P)'_1 = sh(mat(delim: "[", 5, 4; 4, 5)), thick
            Psi'_1 = pr(mat(delim: "[", 297, 297; 297, 297)), quad
            cal(P)'_2 = sh(mat(delim: "[", 2, 1; 1, 1)), thick
            Psi'_2 = mat(delim: "[", pr(300), zr; zr, pr(1)). $]
    Alice's shared variance jumped up (`2 → 5`) while Bob's dipped (`2 → 1`),
    and nothing in two views can tell which world is real.

  *Step 4 — Cara ($M = 3$) breaks the seesaw.* Recall the $2 times 2$ inverse
  rule (swap the diagonal, flip the off-diagonal signs, and divide by
  $a d - b c$): for $Sigma_(3 2) = mat(delim: "[", -1, 1; -1, -2)$,
  $a d - b c = (-1)(-2) - (1)(-1) = 3$, giving
  #disp[$ Sigma_(3 2)^(-1) = frac(1, 3) mat(delim: "[", -2, -1; 1, -1), quad
          Sigma_(1 2) Sigma_(3 2)^(-1) = frac(1, 3) sh(mat(delim: "[", 1, 2; -1, 1)) mat(delim: "[", -2, -1; 1, -1) = mat(delim: "[", 0, -1; 1, 0). $]
  Every factor of `3` cancels into whole integers! Multiplying by $Sigma_(3 1)$
  and subtracting from $Sigma_(1 1)$ locks Alice's true split — ruling out the
  fake `5, 4` seesaw split at once:
  #disp[$ cal(P)_1 = mat(delim: "[", 0, -1; 1, 0) sh(mat(delim: "[", 1, 2; -2, -1)) = sh(mat(delim: "[", 2, 1; 1, 2)), quad
          Psi_1 = Sigma_(1 1) - sh(cal(P)_1) = pr(mat(delim: "[", 300, 300; 300, 300)). $]
  Swapping who sits in the middle — $cal(P)_2 = Sigma_(2 1) Sigma_(3 1)^(-1) Sigma_(3 2)$
  for Bob and $cal(P)_3 = Sigma_(3 1) Sigma_(2 1)^(-1) Sigma_(2 3)$ for Cara —
  isolates their exact splits too (even though Cara's `1200` noise variance is
  `600×` larger than her signal, and each $Psi_m$ is rank-1 singular):
  #disp[$ cal(P)_2 = sh(mat(delim: "[", 2, 1; 1, 2)), thick
          Psi_2 = mat(delim: "[", pr(300), zr; zr, zr), quad
          cal(P)_3 = sh(mat(delim: "[", 2, -1; -1, 2)), thick
          Psi_3 = mat(delim: "[", zr, zr; zr, pr(1200)). $]

  *Step 5 — Putting on corrective glasses (with private glitches included).*
  Pick Bob's shared coordinates $tilde(s) := A_2 s$ as the common map. From
  Bob's recovered shared table $cal(P)_2 = mat(delim: "[", 2, 1; 1, 2)$
  ($2 dot 2 - 1 dot 1 = 3$, so $cal(P)_2^(-1) = frac(1, 3) mat(delim: "[", 2, -1; -1, 2)$),
  each view's distortion *relative to Bob* is $tilde(A)_m = Sigma_(m 2) cal(P)_2^(-1)$
  (with $tilde(A)_2 = cal(P)_2 cal(P)_2^(-1) = I_2$ for Bob himself), and its
  inverse $L_m = tilde(A)_m^(-1)$ gives fraction-free *corrective glasses*
  acting on each single-snapshot column $mat(delim: "[", u; v)$:
  #disp[$ tilde(A)_1 &= Sigma_(1 2) cal(P)_2^(-1) = mat(delim: "[", 0, 1; -1, 1), quad &
          L_1 &= tilde(A)_1^(-1) = mat(delim: "[", 1, -1; 1, 0), quad &
          L_1 mat(delim: "[", u; v) &= mat(delim: "[", u - v; u), \
          tilde(A)_2 &= cal(P)_2 cal(P)_2^(-1) = mat(delim: "[", 1, 0; 0, 1), quad &
          L_2 &= tilde(A)_2^(-1) = mat(delim: "[", 1, 0; 0, 1), quad &
          L_2 mat(delim: "[", u; v) &= mat(delim: "[", u; v), \
          tilde(A)_3 &= Sigma_(3 2) cal(P)_2^(-1) = mat(delim: "[", -1, 1; 0, -1), quad &
          L_3 &= tilde(A)_3^(-1) = mat(delim: "[", -1, -1; 0, -1), quad &
          L_3 mat(delim: "[", u; v) &= mat(delim: "[", -u - v; -v). $]
  Because addition is linear, multiplying each raw noisy table
  $H_m = sh(A_m S) + pr(E_m)$ from Step 1 by $L_m$ turns every view's shared
  part $L_m (A_m S)$ into Bob's shared table $sh(A_2 S)$ while carrying along
  that view's rotated glitch $pr(L_m E_m)$ ($L_m H_m = sh(A_2 S) + pr(L_m E_m)$):
  #disp[$ L_1 H_1 &= mat(delim: "[", 1, -1; 1, 0)
            mat(delim: "[", pr(31), pr(-29), sh(1), sh(1), sh(-2), sh(-2); pr(29), pr(-31), sh(2), sh(2), sh(-1), sh(-1))
            = mat(delim: "[", sh(2), sh(2), sh(-1), sh(-1), sh(-1), sh(-1); pr(31), pr(-29), sh(1), sh(1), sh(-2), sh(-2)), \
          L_2 H_2 &= mat(delim: "[", 1, 0; 0, 1)
            mat(delim: "[", sh(2), sh(2), pr(29), pr(-31), sh(-1), sh(-1); sh(1), sh(1), sh(1), sh(1), sh(-2), sh(-2))
            = mat(delim: "[", sh(2), sh(2), pr(29), pr(-31), sh(-1), sh(-1); sh(1), sh(1), sh(1), sh(1), sh(-2), sh(-2)), \
          L_3 H_3 &= mat(delim: "[", -1, -1; 0, -1)
            mat(delim: "[", sh(-1), sh(-1), sh(2), sh(2), sh(-1), sh(-1); sh(-1), sh(-1), sh(-1), sh(-1), pr(62), pr(-58))
            = mat(delim: "[", sh(2), sh(2), sh(-1), sh(-1), pr(-61), pr(59); sh(1), sh(1), sh(1), sh(1), pr(-62), pr(58)). $]
  Read down the six columns of those three aligned outputs on the right:
  - *Shared coordinates now match everywhere:* On every unglitched entry (in
    #text(fill: accent)[*blue*]), all three views now output the *exact same*
    table $sh(mat(delim: "[", 2, 2, -1, -1, -1, -1; 1, 1, 1, 1, -2, -2)) = sh(A_2 S)$
    — without ever having seen $S$ or an outside reference.
  - *Private glitches are rotated, not erased — and now stand out:* Glasses only
    align coordinate axes ($L_m E_m$). On columns `(1,2)`, Alice's $u - v$ rule
    ($31 - 29 = 2$) cancels her equal $+30$ glitch out of row 1 while leaving
    $1 plus.minus 30 = [31, -29]$ in row 2; on `(3,4)`, Bob still carries
    $-1 plus.minus 30 = [29, -31]$ in row 1; and on `(5,6)`, Cara's $-u - v$ and
    $-v$ rules add $[-60, +60]$ onto $[-1, -1]$ and $[-2, -2]$ to give
    $[-61, 59]$ and $[-62, 58]$. Yet because all three streams now share one
    coordinate frame *and* each view's noise table $Psi_m$ is known from Step 4,
    on every snapshot the two unglitched views agree ($[2, 1]^top$,
    $[-1, 1]^top$, $[-1, -2]^top$) and precision-weighted fusion (next section)
    down-weights whichever direction is noisy.
]

#ssec[What mutual calibration produces]

What the views have built is a *shared calibration* (@sec-est): not an
externally anchored reference state $s$, but an agreed $K$-dimensional
coordinate map $tilde(s) = T s$ (such as Bob's shared coordinates in Step 5,
with state covariance $tilde(Sigma)_s = "Cov"(tilde(s))$ and prior precision
$Lambda_0 := tilde(Sigma)_s^(-1)$) equipped with four exact tools:
1. *Mutual translation ($L_m$, Theorem 1.2 & Corollary 1).* Corrective glasses
   $L_m (h_m - mu_m) = tilde(s) + L_m (epsilon_m - mu_m)$ put every full-rank
   view onto the same coordinate map, and any prediction of what another
   calibrated view $m'$ (@sec-solo) or target readout $y$ (@sec-readout) will
   report ($hat(h)_(m') = mu_(m') + tilde(A)_(m') hat(s)$ or
   $hat(y)_cal(O) = mu_y + tilde(A)_y hat(s)_cal(O)$) cancels the arbitrary
   basis $T$ altogether.
2. *Solo self-denoising ($hat(s)_({m})$, @sec-solo).* Knowing from offline
   group calibration which of its own axes are shared ($cal(P)_m$) versus
   private ($Psi_m$), a *single* view operating alone afterward shrinks its
   noisy directions via the signal-to-total ratio
   $cal(P)_m Sigma_(m m)^(-1) (h_m - mu_m)$ — preserving clean axes while
   damping private noise, though still noisier than live multi-view fusion.
3. *Precision-fused consensus ($hat(s)_cal(O)$, @sec-fusion).* Across any
   active subset $cal(O) subset.eq {1, dots, M}$ with invertible noise
   covariances $Psi_m$, inverse-noise precisions add:
   $Lambda_cal(O) = Lambda_0 + sum_(m in cal(O)) tilde(A)_m^top Psi_m^(-1) tilde(A)_m$.
   Weighting each view by $Psi_m^(-1)$ trusts its sharpest axes and down-weights
   its blurry ones, so the fused ensemble is strictly cleaner along every
   direction than any solo view — even the sharpest instrument in the room
   improves when fused with a noisier third view.
4. *Label-free regime-shift vs. glitch split ($Delta^2$, @sec-fusion).* Both
   the shared dimension $K = "rank"(Sigma_(c b))$ and the joint surprise score
   $Delta^2$ are completely independent of $T$, and $Delta^2$ splits additively
   into *shared-subspace regime shift* (all views moving together into an
   unusual shared state) plus *cross-view conflict* (one view spiking against
   its calibrated partners, as on columns `(1,2)`, `(3,4)`, `(5,6)` in Step 5).

#ssec[Where it already works: scientific sensors, multi-omics, and inside language models]

Both open-source software suites built on this algebra ship in this repository:

- *Scientific & clinical multi-view workbench (`code/packages/multiobserver`, `code/packages/observer-lab`, `code/openproblems-submission`, and `papers/extras/usability_guide.pdf`).*
  The workbench has been tested across six official single-cell multi-omics
  benchmarks on #link("https://openproblems.bio")[openproblems.bio], soil
  spectroscopy, and multi-sensor clinical recordings (`VitalDB` surgical
  monitors). On four non-invasive operating-room monitors (`ECG`, optical `PPG`,
  airway `CO2`, and frontal `EEG`), cross-view calibration isolates a shared
  hemodynamic state with *zero* arterial-catheter data during state calibration,
  multiplying state precision `23.1×` over the unconditioned prior (`8.6×`
  retained afterward by a solo finger-clip `PPG`). During surgical
  electrocautery spikes, the label-free $Delta^2_"conflict"$ split catches
  `100%` of sensor glitches — achieving `5.4×` lower blood-pressure error than
  32-channel least squares and cutting false crisis alarms from `100%` to
  `5.3%` (with a one-time @sec-readout catheter fit used only to report physical
  `mmHg` units).
- *Language-model geometry & alignment (`code/packages/llm-cartography`, `code/packages/observer-llm`, `code/packages/statedrive`, `code/packages/unbundle`, and `papers/extras/alignment_cartography.pdf`).*
  Cross-comparing open language models of different sizes and training pipelines
  reveals the shape of the representations extracted from recorded human text —
  and across scales, the shared core $tilde(s) = T s$ turns out to be
  surprisingly compact. A small model already carries that same shared core at
  lower resolution (wider private error covariance $Psi_m$). Outside that
  cross-model overlap, much of a larger model's extra activation variance splits
  between private model noise (which can be discarded or aggressively
  quantized) and narrow factual world modes crushed to zero by smaller models —
  which, because models internally register unfamiliarity, can be *externalized*
  to an index rather than stored in weights. Anchoring @sec-readout linear
  readout probes (stripped of surface-word shortcuts) onto that category-blind
  geometry maps concepts
  such as emotions, term familiarity, *Veracity & Deception*, and *Instruction
  Boundary* across every word of a single forward pass — catching buried prompt
  injections and deceptive rationalizations *mid-thought* and steering along
  curved shells without pushing activations off-manifold.

#ssec[The four walls — and why interpretation happens at readout]

Seeing this algebra as *mutual calibration* rather than comparison against an
oracle makes its four hard restrictions self-evident (@sec-limits):

- *No privileged coordinates (Limit 1):* Without external landmarks, the shared
  map floats up to an invertible basis $T$ (naming a direction “mmHg” or
  “Deception” always requires an anchored @sec-readout readout), and second
  moments see $(EE[s], Sigma_s)$ alone.
- *Two views cannot self-close (Limit 2):* $M = 2$ leaves the shared-versus-private
  seesaw strictly underdetermined.
- *Whatever is shared belongs to the shared signal (Limit 3):* Any common
  disturbance $B_m c$ hitting three or more views together (breaking `(A1)`)
  *is* part of their overlap and merges into Part 1 — including internet-wide
  myths repeated across every language model's training corpus.
- *What isn't shared is invisible (Limit 4):* Any mode failing to
  vary on the dataset ($Sigma_"new" = 0$) or resolved by fewer than three views
  stays invisible or merges into diagonal private residuals (so comparing only
  one large model against smaller ones cannot separate private quirks from
  structure shared by three or more independent large models).

The above leads us to two useful insights. First, *interpretation happens at readout, never
inside the shared coordinates*: inside $tilde(s) = T s$ there are only relational
alignments and precision budgets, and $T$ cancels out the moment we translate
back into a sensor, partner view, or readout. For language models, that shared
core is the geometric shape of the data it was trained on, not an unmediated window
onto external truth. The second insight is easier to understand through
    Kuhn's concept of scientific progress. Gathering more snapshots #box[$N -> infinity$]
from the same views is what Kuhn called _normal science_ — sharpening
calibration within fixed walls — whereas adding a new view with an orthogonal error that crosses
Limit 2 ($M = 2 -> 3$) or lights up an unmeasured mode in Limit 4 (such as
bringing audio views to text-only models) is, from inside the system, a
*paradigm shift*: a change in what can be observed at all.

Sections #ref(<sec-setting>, supplement: none)–#ref(<sec-limits>, supplement: none)
now state and prove the complete ordered-field algebra from scratch in
self-contained form, followed by its zero-dependency Lean 4 formalisation
(@app-lean) and the continuum harmonic/manifold extension used for analyzing language models (@app-harmonics).
]

#pagebreak()

#minimal-core-body()
