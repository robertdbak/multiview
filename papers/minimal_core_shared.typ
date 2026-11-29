// Shared styling, helpers, algebraic core (§Setting–§Limits), Lean 4 appendix,
// harmonic/manifold extension appendix, and bibliography for `minimal_core.typ`
// and `minimal_core_essay.typ`.

#let accent = rgb("#1f4e9c")
#let cor-accent = rgb("#0f6b75")
#let assump-accent = rgb("#475569")
#let limit-accent = rgb("#9b2c2c")
#let ex-accent = rgb("#3b5bdb")

#let conf(
  title: "",
  author: ("Robert Bąk", "Gemini Carbon"),
  lang: "en",
  margin: (x: 1.88cm, y: 1.34cm),
  size: 9.75pt,
  text-fill: black,
  font: ("New Computer Modern", "Libertinus Serif"),
  leading: 0.52em,
  par-spacing: 0.62em,
  numbering: "1.1",
  h1: (0.42em, 0.15em),
  h2: (0.28em, 0.10em),
  raw-size: 0.90em,
  math-numbering: "(1)",
  table-inset: (x: 5pt, y: 2.8pt),
  doc,
) = {
  set document(title: title, author: author)
  set page(paper: "a4", margin: margin, numbering: "1")
  set text(font: font, size: size, lang: lang, fill: text-fill)
  set par(justify: true, leading: leading, spacing: par-spacing)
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

#let disp(body) = math.equation(block: true, numbering: none, body)

#let assump = (title, body) => block(
  stroke: (
    left: 2.2pt + assump-accent,
    top: 0.45pt + rgb("#dce3ec"),
    right: 0.45pt + rgb("#dce3ec"),
    bottom: 0.45pt + rgb("#dce3ec"),
  ),
  fill: rgb("#f8fafc"),
  inset: (x: 9.5pt, y: 6pt),
  radius: (right: 2pt),
  above: 0.68em,
  below: 0.68em,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: assump-accent)[#title.]
  #v(0.16em)
  #body
]

#let thm = (title, breakable: false, body) => block(
  stroke: (
    left: 2.6pt + accent,
    top: 0.5pt + rgb("#c7d6eb"),
    right: 0.5pt + rgb("#c7d6eb"),
    bottom: 0.5pt + rgb("#c7d6eb"),
  ),
  fill: rgb("#f3f7fd"),
  inset: (x: 9.5pt, y: 6.2pt),
  radius: (right: 2pt),
  above: 0.72em,
  below: 0.72em,
  width: 100%,
  breakable: breakable,
)[
  #text(weight: "bold", fill: accent)[#title.]
  #v(0.16em)
  #body
]

#let cor = (title, body) => block(
  stroke: (
    left: 2.0pt + cor-accent,
    top: 0.45pt + rgb("#cce5e7"),
    right: 0.45pt + rgb("#cce5e7"),
    bottom: 0.45pt + rgb("#cce5e7"),
  ),
  fill: rgb("#f5fbfb"),
  inset: (x: 9.5pt, y: 5.8pt),
  radius: (right: 2pt),
  above: 0.66em,
  below: 0.66em,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: cor-accent)[#title.]
  #v(0.14em)
  #body
]

#let example-box = (title, body) => block(
  stroke: (
    left: 2.2pt + ex-accent,
    top: 0.45pt + rgb("#d0dbf5"),
    right: 0.45pt + rgb("#d0dbf5"),
    bottom: 0.45pt + rgb("#d0dbf5"),
  ),
  fill: rgb("#f6f8fe"),
  inset: (x: 9.5pt, y: 6pt),
  radius: (right: 2pt),
  above: 0.68em,
  below: 0.68em,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: ex-accent)[#title.]
  #v(0.15em)
  #body
]

#let proof-block(body) = block(
  stroke: (left: 1.2pt + rgb("#94a3b8")),
  inset: (left: 10pt, right: 2pt, y: 3pt),
  above: 0.58em,
  below: 0.72em,
  width: 100%,
)[
  #text(style: "italic", weight: "bold", fill: rgb("#334155"))[Proof.]
  #v(0.12em)
  #body
]

#let limit-box = (title, body) => block(
  stroke: (
    left: 2.4pt + limit-accent,
    top: 0.45pt + rgb("#ecd2d2"),
    right: 0.45pt + rgb("#ecd2d2"),
    bottom: 0.45pt + rgb("#ecd2d2"),
  ),
  fill: rgb("#fdf7f7"),
  inset: (x: 9.5pt, y: 6pt),
  radius: (right: 2pt),
  above: 0.68em,
  below: 0.68em,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: limit-accent)[#title.]
  #v(0.15em)
  #body
]

#let code-box(title, body) = block(
  stroke: 0.6pt + rgb("#cbd5e1"),
  fill: rgb("#f8fafc"),
  inset: (x: 6.5pt, y: 3.6pt),
  above: 0.48em,
  below: 0.48em,
  radius: 2pt,
  width: 100%,
  breakable: false,
)[
  #text(size: 7.95pt, weight: "bold", fill: accent)[#title]
  #v(0.10em)
  #set text(
    font: ("DejaVu Sans Mono", "New Computer Modern Mono", "Liberation Mono"),
    size: 6.55pt,
  )
  #set par(leading: 0.34em, justify: false)
  #body
]

#let minimal-core-body() = [
= Setting <sec-setting>

Let $FF$ be any ordered field (such as the rationals $QQ$ or reals $RR$), and
let a discrete, finite-sample, or continuous system occupy a $K$-dimensional
unobserved state $s in FF^K$ ($K >= 1$) with finite first and second moments,
centred to $EE[s] = 0$ with covariance
$Sigma_s := "Cov"(s) = EE[s s^top] in FF^(K times K)$ (writing
$"Cov"(u, v) := EE[(u - EE[u])(v - EE[v])^top]$ and $"Cov"(u) := "Cov"(u, u)$).
Fix $M >= 1$ views $m in {1, dots, M}$ that do not see $s$; view $m$
reports $D_m >= 1$ coordinates $h_m in FF^(D_m)$:

$ h_m = underbrace(A_m s, "Part 1: shared") + underbrace(epsilon_m, "Part 2: private") $ <eq-obs>

Here $A_m in FF^(D_m times K)$ is view $m$'s linear lens, with shared-signal
covariance $cal(P)_m := "Cov"(A_m s) = A_m Sigma_s A_m^top$, and
$epsilon_m in FF^(D_m)$ is its private error — combining constant offset
$mu_m := EE[epsilon_m]$, structured view-specific state, and measurement
noise — with finite, possibly non-diagonal covariance
$Psi_m := "Cov"(epsilon_m) succ.eq 0$ (for symmetric matrices $U, V$, $U succ.eq 0$
means $x^top U x >= 0$ for all $x$, $U succ 0$ means $x^top U x > 0$ for all
$x != 0$, and $U succ.eq V$ [resp. $U succ V$] means $U - V succ.eq 0$ [resp. $U - V succ 0$]).
That single linear `+` between a common source $s$ (carrying no view index
$m$) and a private term $epsilon_m$ keeps the two parts non-interfering across
every linear and bilinear operation below.

#assump([Standing assumptions])[
  - *(A1) Cross-view error orthogonality.* $"Cov"(epsilon_i, epsilon_j) = 0$
    for all $i != j$, and $"Cov"(s, epsilon_m) = 0$ for all $m$ (covariance being
    invariant to constant offsets $mu_m = EE[epsilon_m]$).
  - *(A2) Baseline rank.* For target $a$, at least two distinct partners
    $b, c != a$ satisfy $"rank"(A_b) = "rank"(A_c) = K$ ($D_b, D_c >= K$);
    calibrating all $M$ views via individual partner pairs requires at least
    three views of rank $K$ (or disjoint stacked subsets of rank $K$).
  - *(A3) Non-degeneracy.* $Sigma_s succ 0$.
]

Views $cal(G) subset.eq {1, dots, M}$ whose private errors correlate
($"Cov"(epsilon_i, epsilon_j) != 0$) must be stacked into a single composite
view $h_cal(G) = A_cal(G) s + epsilon_cal(G)$, whose internal error
correlations sit inside one block covariance
$Psi_cal(G) = "Cov"(epsilon_cal(G))$ while preserving @eq-obs; calibration then
requires any three views (or three disjoint stacked groups) whose private
errors are pairwise uncorrelated across groups. Recovering $(cal(P)_a, Psi_a)$
below requires neither knowing what the views measure, nor $D_m = D_(m')$,
diagonal $Psi_m$, or any rank condition on $A_a$.

= Identifiability <sec-ident>

View $m$'s private offset $mu_m = EE[h_m]$ is identified relative to
$EE[s] = 0$ from $M = 1$ view alone. Separating shared from private
*fluctuations* uses (A1): private parts are absent from every off-diagonal
covariance block.

#thm([Lemma 1 — off-diagonal annihilation])[
  Under (A1), with $Sigma_(i j) := "Cov"(h_i, h_j)$, for all $m$ and all $i != j$,
  $ Sigma_(i j) = A_i Sigma_s A_j^top, quad
    Sigma_(m m) = cal(P)_m + Psi_m = A_m Sigma_s A_m^top + Psi_m. $ <eq-cov>
  In particular, $Sigma_(i j)$ ($i != j$) does not depend on $mu_i$, $mu_j$,
  $Psi_i$, or $Psi_j$.
]

Single-view analysis has no off-diagonal block in @eq-cov: it sees only
$Sigma_(1 1)$, in which shared and private covariances are summed and
confounded. Two views share one independent cross-block
$Sigma_(1 2) = Sigma_(2 1)^top$ with no baseline between partners, leaving the
split between $Psi_1$ and $Psi_2$ underdetermined (Limit 2). Three views
supply a baseline and close the system.

#thm([Theorem 1 — matrix three-cornered hat and aligned lenses])[
  Let $a, b, c$ be distinct, and call the partner cross-block $Sigma_(c b)$ the
  *baseline*. Under (A1)–(A3) with $A_b, A_c$ of full column rank $K$:
  1. *Basis-free signal and noise covariances.* For *every* `{1}`-generalised
      inverse $G$ of the baseline ($Sigma_(c b) G Sigma_(c b) = Sigma_(c b)$),
      $ cal(P)_a = Sigma_(a b) G Sigma_(c a) = A_a Sigma_s A_a^top, quad
        Psi_a = Sigma_(a a) - cal(P)_a. $ <eq-pencil>
      Recovering $cal(P)_a$ requires *no rank condition on $A_a$*; $cal(P)_a$ is
      invariant to the choice of `{1}`-inverse $G$, of full-rank partners
      $(b, c)$, and of every $Psi_m$ (and $Psi_a$ to every $Psi_m$ with $m != a$).
  2. *Rational aligned lenses and corrective glasses (zero square roots).* Given
      a third view $d in.not {b, c}$ of full column rank $K$ (such as $d = a$
      when $"rank"(A_a) = K$) so that $cal(P)_b = Sigma_(b c) G_(d c) Sigma_(d b)$
      is also identified by Part 1, for any $S_b in FF^(K times D_b)$ selecting
      $K$ independent rows of $cal(P)_b$ so that
      $tilde(Sigma)_s := S_b cal(P)_b S_b^top in FF^(K times K)$ is invertible
      (setting the invertible basis $T := S_b A_b in FF^(K times K)$ and
      $tilde(s) := T s$ with $"Cov"(tilde(s)) = tilde(Sigma)_s$), every lens is
      locked rationally via
      #disp[$ tilde(A)_b := cal(P)_b S_b^top tilde(Sigma)_s^(-1) = A_b T^(-1), quad
              tilde(A)_m := Sigma_(m b) S_b^top tilde(Sigma)_s^(-1) = A_m T^(-1) quad (m != b). $]
      For any matrix $L_m in FF^(K times D_m)$, left-multiplying $h_m - mu_m$
      yields
      #disp[$ L_m (h_m - mu_m) = (L_m tilde(A)_m) tilde(s) + L_m (epsilon_m - mu_m), $]
      so when $"rank"(A_m) = K$, *every* left inverse $L_m tilde(A)_m = I_K$
      (such as $L_m = (tilde(A)_m^top tilde(A)_m)^(-1) tilde(A)_m^top$) gives
      aligned "glasses"
      $L_m (h_m - mu_m) = tilde(s) + L_m (epsilon_m - mu_m) = T s + L_m (epsilon_m - mu_m)$.
]

#proof-block[
  1. *Baseline cancellation.* By @eq-cov, $Sigma_(a b) = A_a Sigma_s A_b^top$,
      $Sigma_(c b) = A_c Sigma_s A_b^top$, and $Sigma_(c a) = A_c Sigma_s A_a^top$.
      Pick left inverses $L_b A_b = L_c A_c = I_K$. Multiplying
      $Sigma_(c b) G Sigma_(c b) = Sigma_(c b)$ on the left by $Sigma_s^(-1) L_c$
      and on the right by $L_b^top Sigma_s^(-1)$ cancels the outer factors:
      #disp[$ A_b^top G A_c = Sigma_s^(-1), quad
              Sigma_(a b) G Sigma_(c a) = A_a Sigma_s (A_b^top G A_c) Sigma_s A_a^top = A_a Sigma_s A_a^top, $]
      and @eq-cov gives $Psi_a = Sigma_(a a) - cal(P)_a$.
  2. *Rational aligned lenses and glasses.* Applying Part 1 to target $b$ with
      full-rank partners $(c, d)$ identifies $cal(P)_b = A_b Sigma_s A_b^top$. Since
      $tilde(Sigma)_s = S_b cal(P)_b S_b^top = T Sigma_s T^top in FF^(K times K)$
      is invertible, $T = S_b A_b$ has full rank $K$ and inverse $T^(-1)$, giving
      $tilde(Sigma)_s^(-1) = (T^(-1))^top Sigma_s^(-1) T^(-1)$.
      - *Lens locking:* Multiplying $cal(P)_b S_b^top = A_b Sigma_s T^top$ and
        $Sigma_(m b) S_b^top = A_m Sigma_s T^top$ ($m != b$) on the right by
        $tilde(Sigma)_s^(-1)$ cancels $T^top (T^(-1))^top = I_K$ and
        $Sigma_s Sigma_s^(-1) = I_K$ to give $tilde(A)_b = A_b T^(-1)$ and
        $tilde(A)_m = A_m T^(-1)$ (whereas $Sigma_(b b)$ at $m = b$ would inject
        $Psi_b S_b^top tilde(Sigma)_s^(-1)$).
      - *Corrective glasses:* Since $tilde(A)_m tilde(s) = (A_m T^(-1))(T s) = A_m s$,
        left-multiplying $h_m - mu_m = tilde(A)_m tilde(s) + (epsilon_m - mu_m)$
        by $L_m$ gives $(L_m tilde(A)_m) tilde(s) + L_m (epsilon_m - mu_m)$;
        when $"rank"(A_m) = K$, $tilde(A)_m^top tilde(A)_m succ 0$ is invertible
        over $FF$ so $L_m = (tilde(A)_m^top tilde(A)_m)^(-1) tilde(A)_m^top$
        satisfies $L_m tilde(A)_m = I_K$. #h(1fr) $square$
]

#cor([Corollary 1 — change of basis and basis-free observables])[
  Without $EE[s] = 0$, replacing $s -> T s - c$, $A_m -> A_m T^(-1)$, and
  $epsilon_m -> epsilon_m + A_m T^(-1) c$ for any invertible $T in FF^(K times K)$
  and shift $c in FF^K$ cancels identically in @eq-obs while preserving (A1):
  #disp[$ (A_m T^(-1))(T s - c) + (epsilon_m + A_m T^(-1) c) = A_m s + epsilon_m, quad
          (EE[s], Sigma_s) |-> (T EE[s] - c, T Sigma_s T^top). $]
  View-space covariances $(cal(P)_m, Psi_m)$ do not depend on $(T, c)$, and
  once centred via $mu_m = EE[h_m]$ ($EE[s] = 0$), view-space predictions
  $mu_(m') + A_(m') hat(s)$ (§#ref(<sec-est>, supplement: none)) do not depend on the basis $T$.
]

#cor([Corollary 2 — over-identification])[
  If $M >= 4$, any $M_"full" >= 3$ full-rank partners of target $a$ yield
  $binom(M_"full", 2) >= 3$ partner pairs predicting the exact same $cal(P)_a$
  in @eq-pencil (zero spread in the population — even if $Sigma_s succ.eq 0$ has
  rank $K' < K$, since $Sigma_s = U Lambda U^top$ with $Lambda succ 0$ on
  $FF^(K')$ and $"rank"(A_b U) = "rank"(A_c U) = K'$). Any nonzero discrepancy
  between partner-pair estimates therefore refutes (A1) or (A2) within the
  tested set, while under (A1) $"rank"(Sigma_(c b)) = K$ certifies full rank $K$
  of both partners and (A3).
]

The same $M >= 3$ off-diagonal principle appears across disciplines as the
metrological three-cornered hat @gray1974threecornered, triple collocation in
remote sensing @stoffelen1998toward @mccoll2014extended, and classical $M >= 3$
factor identifiability @anderson1956statistical. The two-part formulation
clarifies what "independent" must mean: uncorrelated *private* error, not
distinct hardware.

= Precision Fusion, Deployment, and Readout <sec-est>

== Precision-weighted fusion <sec-fusion>

Assume private covariances on active coordinates are strictly positive definite
($Psi_m succ 0$) and fix prior precision $Lambda_0 := Sigma_s^(-1) succ 0$
($Lambda_0 = tilde(Sigma)_s^(-1)$ in the aligned basis of Theorem 1). For any
observed subset $cal(O) subset.eq {1, dots, M}$, precision-weighted fusion
subtracts each view's private offset $mu_m = EE[epsilon_m]$ and weights by
$Psi_m^(-1)$:

$ Lambda_cal(O) = Lambda_0 + sum_(m in cal(O)) A_m^top Psi_m^(-1) A_m, quad
  hat(s)_cal(O) = Lambda_cal(O)^(-1) sum_(m in cal(O)) A_m^top Psi_m^(-1) (h_m - mu_m). $ <eq-fusion>

Stacking $(h_m, mu_m, A_m)_(m in cal(O))$ into $(h_cal(O), mu_cal(O), A_cal(O))$
with block-diagonal $Psi_cal(O) := "diag"_(m in cal(O))(Psi_m)$ and
$Sigma_cal(O) := "Cov"(h_cal(O)) = A_cal(O) Sigma_s A_cal(O)^top + Psi_cal(O)$,
and setting $r_m (s) := h_m - mu_m - A_m s$ ($r_cal(O)(s) := h_cal(O) - mu_cal(O) - A_cal(O) s$),
under (A1) with $"Cov"(s) = Lambda_0^(-1)$, $hat(s)_cal(O)$ uniquely minimises
the quadratic precision objective

#disp[$ J(s) := s^top Lambda_0 s + sum_(m in cal(O)) r_m (s)^top Psi_m^(-1) r_m (s)
        = J(hat(s)_cal(O)) + (s - hat(s)_cal(O))^top Lambda_cal(O) (s - hat(s)_cal(O)), $]

and is unbiased ($EE[s - hat(s)_cal(O)] = 0$), satisfying error–observation
orthogonality with minimum error covariance (and unique minimum mean-squared
error at $c = 0$) among all affine estimators $s_L := c + L (h_cal(O) - mu_cal(O))$:

#disp[$ "Cov"(s - hat(s)_cal(O), h_cal(O)) = 0, quad
        "Cov"(s - hat(s)_cal(O)) = Lambda_cal(O)^(-1), quad
        "Cov"(s - s_L) = Lambda_cal(O)^(-1) + "Cov"(hat(s)_cal(O) - s_L) succ.eq Lambda_cal(O)^(-1). $]

Two structural identities hold without approximation:
1. *Missing coordinates.* On observed coordinate indices
    $J_m subset.eq {1, dots, D_m}$ (with selector
    $E_(J_m) in {0, 1}^(|J_m| times D_m)$, sub-block
    $Psi_(m, J_m J_m) := E_(J_m) Psi_m E_(J_m)^top$, and active dimension
    $D_cal(O) := sum_(m in cal(O)) |J_m|$), replacing $Psi_m^(-1)$ in @eq-fusion
    by the zero-padded sub-block inverse
    $E_(J_m)^top (Psi_(m, J_m J_m))^(-1) E_(J_m)$ produces the exact same
    precision matrix, right-hand side, and residual quadratic form as restricting
    directly to the $D_cal(O)$ active subvectors.
2. *Joint precision quadratic form and regime–conflict split.* On the active
    coordinates (where $Psi_cal(O) succ 0$), Woodbury's identity gives
    #disp[$ Sigma_cal(O)^(-1) = Psi_cal(O)^(-1) - Psi_cal(O)^(-1) A_cal(O) Lambda_cal(O)^(-1) A_cal(O)^top Psi_cal(O)^(-1), $]
    so the minimum value $Delta^2 (h_cal(O)) := J(hat(s)_cal(O))$ equals the joint
    precision quadratic form:
    $ Delta^2 (h_cal(O)) := hat(s)_cal(O)^top Lambda_0 hat(s)_cal(O) + r_cal(O)(hat(s)_cal(O))^top Psi_cal(O)^(-1) r_cal(O)(hat(s)_cal(O))
      = (h_cal(O) - mu_cal(O))^top Sigma_cal(O)^(-1) (h_cal(O) - mu_cal(O)). $ <eq-quad>
    Setting $F_cal(O) := Lambda_cal(O) - Lambda_0 = A_cal(O)^top Psi_cal(O)^(-1) A_cal(O)$,
    $b_cal(O) := A_cal(O)^top Psi_cal(O)^(-1) (h_cal(O) - mu_cal(O))$, and
    $q_"rk" := "rank"(F_cal(O)) <= K$, positivity $Psi_cal(O)^(-1) succ 0$ forces
    $ker(F_cal(O)) = ker(A_cal(O))$ over $FF$ so $b_cal(O) in "col"(F_cal(O))$.
    Hence for *any* `{1}`-inverse $G_F$ of $F_cal(O)$
    ($F_cal(O) G_F F_cal(O) = F_cal(O)$), the prior-free weighted least-squares
    state $tilde(s)_cal(O) := G_F b_cal(O)$ satisfies
    $F_cal(O) tilde(s)_cal(O) = b_cal(O)$ (while keeping $Lambda_0 = Sigma_s^(-1) succ 0$
    inside $Lambda_cal(O) = Lambda_0 + F_cal(O)$); expanding both summands cancels
    $plus.minus tilde(s)_cal(O)^top F_cal(O) tilde(s)_cal(O)$ against Woodbury and
    splits $Delta^2 (h_cal(O))$
    additively into two $G_F$-invariant quadratic forms of ranks $q_"rk"$
    (since $F_cal(O) - F_cal(O) Lambda_cal(O)^(-1) F_cal(O) = F_cal(O) Lambda_cal(O)^(-1) Lambda_0$)
    and $D_cal(O) - q_"rk"$ (preventing $D_cal(O) >> K$ from diluting
    shared-subspace shifts):
    #disp[$ Delta^2 (h_cal(O)) =
      underbrace(tilde(s)_cal(O)^top (F_cal(O) - F_cal(O) Lambda_cal(O)^(-1) F_cal(O)) tilde(s)_cal(O), "shared-subspace regime")
      + underbrace(r_cal(O)(tilde(s)_cal(O))^top Psi_cal(O)^(-1) r_cal(O)(tilde(s)_cal(O)), "cross-view conflict"). $]

== Single-view deployment <sec-solo>

Theorem 1 is needed once, at calibration. Once $(mu_j, A_j, Psi_j)$ are
calibrated in any common basis, a sample measured by view $m$ alone is
harmonised to any calibrated reference view $"ref"$ by the $|cal(O)| = 1$
specialisation of @eq-fusion:

$ hat(s)_({m}) = (Lambda_0 + A_m^top Psi_m^(-1) A_m)^(-1) A_m^top Psi_m^(-1) (h_m - mu_m), quad
  hat(h)_"ref" = mu_"ref" + A_"ref" hat(s)_({m}). $ <eq-single>

Both $hat(h)_"ref"$ and self-denoising $A_m hat(s)_({m})$ are invariant to
invertible basis changes $s -> T s, A_j -> A_j T^(-1)$. By Woodbury's identity
under $Lambda_0 = Sigma_s^(-1)$, self-denoising in view $m$'s own
coordinates reduces to the basis-free signal-to-total covariance ratio
$A_m hat(s)_({m}) = cal(P)_m Sigma_(m m)^(-1) (h_m - mu_m)$. Whenever the
remaining calibrated partners satisfy
$Delta Lambda_(-m) := sum_(j != m) A_j^top Psi_j^(-1) A_j succ 0$ (guaranteed
under (A2) with $Psi_j succ 0$), Hua's identity gives

#disp[$ Lambda_({m})^(-1) - Lambda_({1, dots, M})^(-1)
  = Lambda_({1, dots, M})^(-1) (Delta Lambda_(-m) + Delta Lambda_(-m) Lambda_({m})^(-1) Delta Lambda_(-m)) Lambda_({1, dots, M})^(-1), $]

proving $x^top (Lambda_({m})^(-1) - Lambda_({1, dots, M})^(-1)) x > 0$ for every
$x != 0$ ($Lambda_({m})^(-1) succ Lambda_({1, dots, M})^(-1)$) — strictly wider
error covariance than the full ensemble along every direction.

== Target readout <sec-readout>

Let $y in FF^(D_y)$ ($D_y >= 1$) be a target observable obeying the same
two-part linear model $y = A_y s + epsilon_y$ as @eq-obs, with offset
$mu_y := EE[epsilon_y]$, arbitrary private covariance
$Psi_y := "Cov"(epsilon_y) succ.eq 0$, and $"Cov"(epsilon_y, s) = 0$,
$"Cov"(epsilon_y, epsilon_m) = 0$ for all $m in {1, dots, M}$. Because $y$ has
the exact form of @eq-obs, $(mu_y, A_y, Psi_y)$ can be calibrated in two ways:
1. *Joint calibration as view $M + 1$.* Including $y$ alongside input
    views in Theorem 1 directly identifies $mu_y = EE[y]$,
    $cal(P)_y = A_y Sigma_s A_y^top$, $Psi_y = Sigma_(y y) - cal(P)_y$, and
    $tilde(A)_y = Sigma_(y b) S_b^top tilde(Sigma)_s^(-1)$ with no rank condition
    on $A_y$.
2. *Input-only calibration from fused states.* Calibrating $(mu_m, A_m, Psi_m)$
    on input views alone insulates the state basis from target-specific errors.
    On any training subset $cal(O)_"tr" subset.eq {1, dots, M}$
    whose fused estimate #box[$hat(s)_"tr" := hat(s)_(cal(O)_"tr")$] has invertible
    covariance $Sigma_(hat(s)) := "Cov"(hat(s)_"tr") = Sigma_s - Lambda_(cal(O)_"tr")^(-1)$
    (guaranteed whenever $sum_(m in cal(O)_"tr") A_m^top Psi_m^(-1) A_m succ 0$),
    error orthogonality $"Cov"(s - hat(s)_"tr", hat(s)_"tr") = 0$ identifies
    $(A_y, mu_y, Psi_y)$ in closed form:

$ A_y = "Cov"(y, hat(s)_"tr") Sigma_(hat(s))^(-1), quad
  mu_y = EE[y - A_y hat(s)_"tr"] = EE[y], quad
  Psi_y = "Cov"(y - A_y hat(s)_"tr") - A_y Lambda_(cal(O)_"tr")^(-1) A_y^top. $ <eq-readout>

At deployment on *any* observed input subset $cal(O) subset.eq {1, dots, M}$,
the linear readout $hat(y)_cal(O) := mu_y + A_y hat(s)_cal(O)$ is invariant to
invertible basis changes $T$ and satisfies exact error orthogonality and error
covariance for every $K >= 1$:

#disp[$ "Cov"(y - hat(y)_cal(O), h_cal(O)) = 0, quad
        "Cov"(y - hat(y)_cal(O)) = A_y Lambda_cal(O)^(-1) A_y^top + Psi_y. $]

= Four Hard Limits <sec-limits>

#limit-box([Limit 1 — unanchored coordinates and second-moment distribution blindness])[
  Without an external anchor, no origin $c$, scale, or basis $T$ on $s$
  is preferred over $(T s - c, A_m T^(-1), epsilon_m + A_m T^(-1) c)$ (or any
  invertible $T s$ once centred), so individual coordinates of $s$ carry no
  intrinsic meaning. Moreover, under (A1), $(EE[h_m], Sigma_(i j))$ depend on
  $s$ only through $(EE[s], Sigma_s)$, so any two state distributions sharing
  $(EE[s], Sigma_s)$ induce *identical* view means $EE[h_m]$ and covariance
  blocks $Sigma_(i j)$ for all $i, j$.
]

#limit-box([Limit 2 — the two-view barrier])[
  With two noisy error-orthogonal views ((A1), $Psi_1, Psi_2 succ 0$,
  $A_1 Sigma_s A_1^top != 0$), for any scalar $alpha in.not {0, plus.minus 1}$
  near $1$ keeping $Psi'_1, Psi'_2 succ 0$ (e.g. $alpha = 3\/2$ on
  $cal(P)_1 = cal(P)_2 = I_K$ and $Psi_1 = Psi_2 = 10 I_K$, giving
  $Psi'_1 = frac(35, 4) I_K succ 0$ and $Psi'_2 = frac(95, 9) I_K succ 0$),
  rescaling
  #disp[$ (A'_1, A'_2) = (alpha A_1, alpha^(-1) A_2), quad
          Psi'_1 = Psi_1 + (1 - alpha^2) cal(P)_1, quad
          Psi'_2 = Psi_2 + (1 - alpha^(-2)) cal(P)_2 $]
  leaves all four blocks $(Sigma_(1 1), Sigma_(1 2), Sigma_(2 1), Sigma_(2 2))$
  identically unchanged while scaling $cal(P)'_1 = alpha^2 cal(P)_1 != cal(P)_1$;
  a third pairwise error-orthogonal view is strictly required to close
  second-moment calibration.
]

#limit-box([Limit 3 — shared confounders (failure of (A1))])[
  Any disturbance $c in FF^(K_c)$ ($Sigma_c := "Cov"(c)$) entering views
  $i != j$ linearly via $B_m c$ ($B_m in FF^(D_m times K_c)$) with
  $B_i Sigma_c B_j^top != 0$ breaks (A1) off-diagonal annihilation when
  $"Cov"(c, (s, epsilon_1, dots, epsilon_M)) = 0$, and across $>= 3$ views
  merges directly into Part 1:
  #disp[$ Sigma_(i j) = A_i Sigma_s A_j^top + B_i Sigma_c B_j^top quad (i != j), quad
          h_m = mat(delim: "[", A_m, B_m) mat(delim: "[", s; c) + epsilon_m. $]
  Cross-moments cannot separate $B_m c$ from $A_m s$ without an anchor; genuine
  mechanistic diversity across views is the only defence.
]

#limit-box([Limit 4 — unobserved or unexcited modes (per-mode failure of (A2) or (A3) & preservation of independence)])[
  Partition $s = mat(delim: "[", s_"prev"; s_"new")$ and
  $A_m = mat(delim: "[", A_(m, "prev"), A_(m, "new"))$ with
  $s_"new" in FF^(K_"new")$ ($Sigma_"new" := "Cov"(s_"new")$) independent of
  $(s_"prev", epsilon_1, dots, epsilon_M)$, and set
  $cal(P)_(m, "prev") := "Cov"(A_(m, "prev") s_"prev")$. View $m$'s term
  $A_(m, "new") s_"new"$ vanishes either when $A_(m, "new") = 0$ (failing (A2)
  along $s_"new"$) or when $s_"new" equiv 0$ ($Sigma_"new" = 0$, failing (A3)
  along $s_"new"$):
  1. *Active in $0$ views ($A_(m, "new") = 0$ for all $m$, or $s_"new" equiv 0$).*
      When $A_(m, "new") = 0$ for all $m$, the stacked observation $h$ does not
      depend on $s_"new"$, so $s_"new" perp h$. On any finite-support law over
      $FF$ ($p(s_"new", h) = p(s_"new") p(h)$, $sum p = 1$), summing over
      preimages $h in hat(f)^(-1)(z)$ gives
      $p(s_"new", hat(f)(h) = z) = p(s_"new") p(hat(f)(h) = z)$ and
      $"Cov"(g(s_"new"), r(hat(f)(h))) = 0$ for *every* readout $hat(f)$ and
      functions $g, r$ (and over $RR$ for every measurable $hat(f)$ and
      square-integrable $g, r$). Likewise, when $s_"new" equiv 0$,
      $A_(m, "new") thin 0 = 0$ drops out of $h_m$, leaving every $A_(m, "new")$
      unconstrained.
  2. *Active in only $1$ or $2$ views.* If active in a single view $m^*$,
      $h_(m^*)$ may depend on $s_"new"$, yet $s_"new"$ vanishes identically from
      every off-diagonal block $Sigma_(i j)$ ($i != j$) and merges into the
      diagonal block
      #disp[$ Sigma_(m^* m^*) = cal(P)_(m^*, "prev") + (A_(m^*, "new") Sigma_"new" A_(m^*, "new")^top + Psi_(m^*)), $]
      making it unidentifiable from private error $epsilon_(m^*)$; if active in
      only two, Limit 2 applies.
]

#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])
#show heading.where(level: 1): it => if it.numbering == none { it } else {
  v(0.52em)
  block(sticky: true)[
    #set par(justify: false)
    #text(size: 1.24em, weight: "bold")[Appendix #counter(heading).display(it.numbering) — #it.body]
  ]
  v(0.20em)
}

= Machine-Checked Lean 4 Formalisation <app-lean>

Every algebraic identity in §§#ref(<sec-setting>, supplement: none)–#ref(<sec-limits>, supplement: none) is constructively verified
over an arbitrary `CommRing R` (`LinearOrderedCommRing R` for strict quadratic
positivity) in `lean/MinimalCore.lean` on pure Lean 4 Core
(`leanprover/lean4:v4.36.0`, `Init` only, *zero* external dependencies,
`autoImplicit = false`, *zero* `sorry`, *zero* custom `axiom`s, and *zero* use of
`Classical.choice`). Ordered-field inverses (two-sided inverses, left inverses,
`{1}`-inverses $X G X = X$, and column-space projections $F_cal(O) G_F b_cal(O) = b_cal(O)$)
enter as explicit algebraic matrix hypotheses (with field-rank deductions and
constant-offset mean shifts following directly on paper), and Limit 4's
preservation of independence is proved directly on finite product tables.

#v(0.14em)
#block(breakable: false, width: 100%)[
#text(size: 8.05pt)[
#table(
  columns: (1.06fr, 1.94fr, 2.00fr),
  table.header(
    [Paper section],
    [Verified Lean 4 declarations (`lean/MinimalCore.lean`)],
    [Kernel-checked content (`0 sorry`, `0` custom axioms)],
  ),
  [Algebraic core], [`CommRing`, `LinearOrderedCommRing`, `finSum_comm`, `finSum_ite_eq`, `Mat.mul_assoc`, `Mat.conj_isPSD`], [Constructive ring/order classes & `Int` instance, `Fin` double-sum Fubini, left & `{1}`-inverses, PSD congruence],
  [§#ref(<sec-setting>, supplement: none)–§#ref(<sec-ident>, supplement: none) Lemma 1 & Thm. 1], [`offset_identifiable_M1`, `off_diag_annihilation`, `diag_cov_split`, `matrix_three_cornered_hat`], [$M=1$ offset, off-diagonal private annihilation, universal `{1}`-inverse recovery of $(cal(P)_a, Psi_a)$],
  [§#ref(<sec-ident>, supplement: none) Rational Glasses & Basis], [`rational_aligned_lenses_and_glasses`, `self_block_lens_bias`, `full_rank_gram_left_inverse`, `coordinate_change_invariance`, `over_identification`, `singular_signal_zero_baseline_spread`], [Part 1-chained anchor-row alignment, $(tilde(A)_m^top tilde(A)_m)^(-1) tilde(A)_m^top$, $m != b$ vs. $m = b$ bias, $(cal(P)_m, Psi_m)$ & (A1) invariance, singular-$Sigma_s$ spread $= 0$],
  [§#ref(<sec-fusion>, supplement: none) Fusion & `Δ²`], [`fusion_completion_of_squares`, `fusion_unique_minimizer`, `fusion_error_orthogonality`, `fusion_error_covariance`, `fusion_linear_optimality`, `missing_coord_zero_pad_equiv`, `woodbury_precision_identity`, `joint_precision_quadForm_identity`, `inner_gen_inverse_proj_col`, `delta_sq_regime_conflict_split`], [Unique quadratic minimiser, error orthogonality, error cov $Lambda_cal(O)^(-1)$ & affine optimality, missing-coord padding, two-sided Woodbury, @eq-quad & $G_F$-invariant regime + conflict split],
  [§#ref(<sec-solo>, supplement: none)–§#ref(<sec-readout>, supplement: none) Solo & Readout], [`signal_to_total_cov_ratio`, `ensemble_cov_strictly_smaller`, `decoded_basis_invariant`, `fusion_readout_orthogonality`, `target_readout_identification`, `target_readout_deploy`], [Signal-to-total ratio $cal(P)_m Sigma_(m m)^(-1)$, Hua identity $Lambda_({m})^(-1) succ Lambda_({1, dots, M})^(-1)$, basis invariance, composed $(A_y, mu_y, Psi_y)$ & deployment cov],
  [§#ref(<sec-limits>, supplement: none) Four Hard Limits], [`limit1_second_moment_indistinguishability`, `limit2_two_view_nonidentifiability`, `limit3_universal_confounder`, `limit4_independence_preserved`, `limit4_unobserved_or_unexcited`], [Second-moment law blindness, $M=2$ rescaling, shared confounders, independence & zero-cov preservation, unexcited & $1$-view confounding],
)
]
]
#v(0.14em)

The listings below excerpt representative proofs and theorem statements from `lean/MinimalCore.lean` (which contains all 31 section-level theorems in the table above across 124 kernel-checked `theorem` declarations in total, including ring and matrix infrastructure lemmas).

#code-box([Listing 1 — Theorem 1: Universal `{1}`-inverse cancellation & rational anchor-row left inverse (`lean/MinimalCore.lean`)])[
```lean
theorem matrix_three_cornered_hat {D_a D_b D_c K : Nat} {R : Type u} [CommRing R]
    (A_a : Mat D_a K R) (A_b : Mat D_b K R) (A_c : Mat D_c K R)
    (Sigma_s Sigma_s_inv : Mat K K R) (Ψ_a : Mat D_a D_a R)
    {L_b : Mat K D_b R} {L_c : Mat K D_c R} (G : Mat D_b D_c R)
    (hLb : Mat.IsLeftInverse L_b A_b) (hLc : Mat.IsLeftInverse L_c A_c)
    (hS : Mat.IsInvertible Sigma_s Sigma_s_inv)
    (hG : Mat.IsInnerGenInverse (A_c * Sigma_s * (A_b)ᵀ) G) :
    let Sigma_ab := A_a * Sigma_s * (A_b)ᵀ; let Sigma_ca := A_c * Sigma_s * (A_a)ᵀ
    let Sigma_aa := A_a * Sigma_s * (A_a)ᵀ + Ψ_a; let P_a := Sigma_ab * G * Sigma_ca
    P_a = A_a * Sigma_s * (A_a)ᵀ ∧ Sigma_aa - P_a = Ψ_a := by
  have hCore : (A_b)ᵀ * G * A_c = Sigma_s_inv := inner_gen_inverse_core_eq_inv hLb hLc hS hG
  have hP : (A_a * Sigma_s * (A_b)ᵀ) * G * (A_c * Sigma_s * (A_a)ᵀ) = A_a * Sigma_s * (A_a)ᵀ := by
    calc (A_a * Sigma_s * (A_b)ᵀ) * G * (A_c * Sigma_s * (A_a)ᵀ)
        = A_a * Sigma_s * ((A_b)ᵀ * G * A_c) * Sigma_s * (A_a)ᵀ := by simp only [Mat.mul_assoc]
      _ = A_a * (Sigma_s * Sigma_s_inv) * Sigma_s * (A_a)ᵀ := by rw [hCore]; simp only [Mat.mul_assoc]
      _ = A_a * Sigma_s * (A_a)ᵀ := by rw [hS.1, Mat.mul_eye]
  refine ⟨hP, ?_⟩; rw [hP]; exact Mat.add_sub_cancel_left (A_a * Sigma_s * (A_a)ᵀ) Ψ_a

theorem full_rank_gram_left_inverse {D K : Nat} {R : Type u} [CommRing R]
    (A : Mat D K R) (G_inv : Mat K K R) (hG : Mat.IsInvertible (Aᵀ * A) G_inv) :
    Mat.IsLeftInverse (G_inv * Aᵀ) A := by
  unfold Mat.IsLeftInverse; rw [Mat.mul_assoc, hG.2]
```
]

#code-box([Listing 2 — Precision fusion optimality, error orthogonality & signal-to-total covariance ratio (`lean/MinimalCore.lean`)])[
```lean
theorem fusion_unique_minimizer {M K : Nat} {D : Fin M → Nat} {R : Type u} [LinearOrderedCommRing R]
    {Λ₀ : Mat K K R} (A : (m : Fin M) → Mat (D m) K R) {W : (m : Fin M) → Mat (D m) (D m) R}
    (h μ : (m : Fin M) → Vec (D m) R) (s_hat s : Vec K R)
    (hΛ₀ : Mat.IsSymm Λ₀) (hW : ∀ m, Mat.IsSymm (W m))
    (hNormal : Mat.mulVec (fusionPrecision Λ₀ A W) s_hat = fusionRHS A W h μ)
    (hPD : Mat.IsPD (fusionPrecision Λ₀ A W)) (hne : s ≠ s_hat) :
    fusionObjective Λ₀ A W h μ s_hat < fusionObjective Λ₀ A W h μ s := by
  rw [fusion_completion_of_squares A h μ s_hat s hΛ₀ hW hNormal]
  exact OrderLemmas.add_lt_of_pos_right _ (hPD (s - s_hat) (Vec.sub_ne_zero_of_ne hne))

theorem fusion_error_orthogonality {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D K : Nat}
    (A : Mat D K R) (s : Ω → Vec K R) (ε : Ω → Vec D R) (μ : Vec D R)
    (Sigma_s_inv : Mat K K R) (Ψ_inv : Mat D D R) (Λ_inv : Mat K K R)
    (hOrth1 : P.Cov s ε = 0) (hOrth2 : P.Cov ε s = 0)
    (hSs : Mat.IsInvertible (P.Cov s s) Sigma_s_inv) (hΨ : Mat.IsInvertible (P.Cov ε ε) Ψ_inv)
    (hΛ : Mat.IsInvertible (Sigma_s_inv + Aᵀ * Ψ_inv * A) Λ_inv) :
    let h := fun ω => obs A (s ω) (ε ω)
    let s_hat := fun ω => Mat.mulVec (Λ_inv * Aᵀ * Ψ_inv) (h ω - μ)
    P.Cov s_hat h = P.Cov s h ∧ P.Cov (fun ω => s ω - s_hat ω) h = 0 -- proof in lean/MinimalCore.lean

theorem signal_to_total_cov_ratio {D_m K : Nat} {R : Type u} [CommRing R]
    (A_m : Mat D_m K R) (Sigma_s Sigma_s_inv : Mat K K R)
    (Ψ_m Ψ_m_inv : Mat D_m D_m R) (Λ_m_inv : Mat K K R) (Sigma_mm_inv : Mat D_m D_m R)
    (hSs : Mat.IsInvertible Sigma_s Sigma_s_inv) (hΨ : Mat.IsInvertible Ψ_m Ψ_m_inv)
    (hΛ : Mat.IsInvertible (Sigma_s_inv + (A_m)ᵀ * Ψ_m_inv * A_m) Λ_m_inv)
    (hSmm : Mat.IsInvertible (A_m * Sigma_s * (A_m)ᵀ + Ψ_m) Sigma_mm_inv) :
    A_m * Λ_m_inv * (A_m)ᵀ * Ψ_m_inv = (A_m * Sigma_s * (A_m)ᵀ) * Sigma_mm_inv -- proof in lean/MinimalCore.lean
```
]

#code-box([Listing 3 — Limit 4: Preservation of independence ($0$ active) & unobserved/unexcited annihilation (`lean/MinimalCore.lean`)])[
```lean
theorem limit4_independence_preserved {N_x N_h N_z : Nat} {R : Type u} [CommRing R]
    (pX : Fin N_x → R) (pH : Fin N_h → R) (pXH : Fin N_x → Fin N_h → R)
    (hIndep : ∀ x y, pXH x y = pX x * pH y)
    (f_hat : Fin N_h → Fin N_z) (g : Fin N_x → R) (r : Fin N_z → R) :
    let pZ  := fun (z : Fin N_z) => finSum (fun y => if (f_hat y).1 = z.1 then pH y else 0)
    let pXZ := fun (x : Fin N_x) (z : Fin N_z) => finSum (fun y => if (f_hat y).1 = z.1 then pXH x y else 0)
    let EX  := finSum (fun x => pX x * g x); let EZ := finSum (fun z => pZ z * r z)
    (∀ x z, pXZ x z = pX x * pZ z) ∧
    finSum (fun x => finSum (fun z => pXZ x z * (g x * r z))) = EX * EZ ∧
    (finSum pX = 1 → finSum (fun x => finSum (fun z => pXZ x z * ((g x - EX) * (r z - EZ)))) = 0) -- proof in lean/MinimalCore.lean

theorem limit4_unobserved_or_unexcited {D_i D_j D_m K K_new : Nat} {R : Type u} [CommRing R]
    (A_i : Mat D_i K R) (A_j : Mat D_j K R) (A_m : Mat D_m K R)
    (A_i_new : Mat D_i K_new R) (A_j_new : Mat D_j K_new R) (A_m_new : Mat D_m K_new R)
    (Sigma_prev : Mat K K R) (Sigma_new : Mat K_new K_new R) (Ψ_m : Mat D_m D_m R)
    (s_prev : Vec K R) (ε_m : Vec D_m R)
    (hVanish : A_i_new = 0 ∨ A_j_new = 0 ∨ Sigma_new = 0) :
    (Mat.mulVec A_m s_prev + Mat.mulVec A_m_new 0 + ε_m = obs A_m s_prev ε_m) ∧
    (A_i * Sigma_prev * (A_j)ᵀ + A_i_new * Sigma_new * (A_j_new)ᵀ = A_i * Sigma_prev * (A_j)ᵀ) ∧
    ((A_m * Sigma_prev * (A_m)ᵀ + A_m_new * Sigma_new * (A_m_new)ᵀ) + Ψ_m =
      A_m * Sigma_prev * (A_m)ᵀ + (A_m_new * Sigma_new * (A_m_new)ᵀ + Ψ_m)) := by
  refine ⟨by unfold obs; rw [Mat.mulVec_zero, Vec.add_zero], ?_, Mat.add_assoc _ _ _⟩
  cases hVanish with
  | inl hi => rw [hi, Mat.zero_mul, Mat.zero_mul, Mat.add_zero]
  | inr hrest => cases hrest with
    | inl hj => have hjT : (A_j_new)ᵀ = 0 := by rw [hj]; rfl
                rw [hjT, Mat.mul_zero, Mat.add_zero]
    | inr hs => rw [hs, Mat.mul_zero, Mat.zero_mul, Mat.add_zero]
```
]

#code-box([Listing 4 — Hua's ensemble dominance, target readout identification/deployment & `#print axioms` (`lean/MinimalCore.lean`)])[
```lean
theorem ensemble_cov_strictly_smaller {K : Nat} {R : Type u} [LinearOrderedCommRing R]
    (A A_inv B AB_inv : Mat K K R) (hA : Mat.IsInvertible A A_inv)
    (hAB : Mat.IsInvertible (A + B) AB_inv) (hAB_inv_symm : Mat.IsSymm AB_inv)
    (hB_symm : Mat.IsSymm B) (hAinv_PSD : Mat.IsPSD A_inv) (hB_PD : Mat.IsPD B) :
    Mat.IsPD (A_inv - AB_inv) -- proof in lean/MinimalCore.lean

theorem target_readout_identification {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D_y K : Nat}
    (A_y : Mat D_y K R) (s s_hat : Ω → Vec K R) (ε_y : Ω → Vec D_y R)
    (Sigma_shat_inv : Mat K K R) (hEs : P.E s = 0)
    (hOrth_e_shat : P.Cov (fun ω => s ω - s_hat ω) s_hat = 0)
    (hOrth_shat_e : P.Cov s_hat (fun ω => s ω - s_hat ω) = 0)
    (hOrth_ey_shat : P.Cov ε_y s_hat = 0)
    (hOrth_e_ey : P.Cov (fun ω => s ω - s_hat ω) ε_y = 0)
    (hOrth_ey_e : P.Cov ε_y (fun ω => s ω - s_hat ω) = 0)
    (hInv : Mat.IsInvertible (P.Cov s_hat s_hat) Sigma_shat_inv) :
    let y := fun ω => obs A_y (s ω) (ε_y ω); let e := fun ω => s ω - s_hat ω
    P.E y = P.E ε_y ∧ P.Cov s_hat s_hat = P.Cov s s - P.Cov e e ∧
    P.Cov y s_hat * Sigma_shat_inv = A_y ∧
    P.Cov (fun ω => y ω - Mat.mulVec A_y (s_hat ω)) (fun ω => y ω - Mat.mulVec A_y (s_hat ω)) -
      A_y * P.Cov e e * (A_y)ᵀ = P.Cov ε_y ε_y -- proof in lean/MinimalCore.lean

theorem target_readout_deploy {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D_y D_O K : Nat}
    (A_y : Mat D_y K R) (μ_y : Vec D_y R)
    (s s_hat : Ω → Vec K R) (ε_y : Ω → Vec D_y R) (h : Ω → Vec D_O R)
    (hOrth_err_h : P.Cov (fun ω => s ω - s_hat ω) h = 0) (hOrth_ey_h : P.Cov ε_y h = 0)
    (hOrth_err_ey : P.Cov (fun ω => s ω - s_hat ω) ε_y = 0)
    (hOrth_ey_err : P.Cov ε_y (fun ω => s ω - s_hat ω) = 0) :
    let y := fun ω => obs A_y (s ω) (ε_y ω); let y_hat := fun ω => μ_y + Mat.mulVec A_y (s_hat ω)
    let e_O := fun ω => s ω - s_hat ω
    P.Cov (fun ω => y ω - y_hat ω) h = 0 ∧
    P.Cov (fun ω => y ω - y_hat ω) (fun ω => y ω - y_hat ω) = A_y * P.Cov e_O e_O * (A_y)ᵀ + P.Cov ε_y ε_y -- proof in lean/MinimalCore.lean

-- Kernel `#print axioms` check (`lean lean/MinimalCore.lean` — 0 sorry, 0 Classical.choice, 0 custom axioms):
-- 'MinimalCore.matrix_three_cornered_hat'       depends on axioms: [propext, Quot.sound]
-- 'MinimalCore.fusion_error_orthogonality'      depends on axioms: [propext, Quot.sound]
-- 'MinimalCore.ensemble_cov_strictly_smaller'   depends on axioms: [propext, Quot.sound]
-- 'MinimalCore.target_readout_identification'   depends on axioms: [Quot.sound]
```
]

= Harmonic Helices, Characteristic-Function Readout, and Manifold Flow <app-harmonics>

Sections #ref(<sec-setting>, supplement: none)–#ref(<sec-limits>, supplement: none) and @app-lean require only an ordered field $FF$ with zero
trigonometric or analytic assumptions. Historically, the empirical analysis of
curved internal representations in language models started from *manifolds and
harmonic functions* over $RR$, and only afterward distilled their rational
ordered-field skeleton (the continuum statements over $RR$ below step outside
`lean/MinimalCore.lean`). Whenever @eq-obs observes a sequential or continuous
parameter whose uniform shifts are read through *fixed* linear lenses $A_m$,
harmonic screws emerge endogenously @karkada2026symmetry @gurnee2025counting.

#thm([Theorem B.1 — discrete Laplacian skeleton and continuous $"SE"(K)$ harmonic lift], breakable: true)[
  1. *Discrete rational skeleton over $QQ$ and $FF$.* For an $N$-step random walk
     $W_n = sum_(j=1)^n xi_j$ ($n in {1, dots, N}$, $EE[xi_j] = 0$,
     $"Cov"(xi_i, xi_j) = delta_(i j)$, $K_(i j) = min(i, j)$) with centering
     projector $P_0 := I_N - frac(1, N) bold(1) bold(1)^top$, centred kernel
     $tilde(K) := P_0 K P_0$, and Neumann second-difference Laplacian $L_N$
     ($(L_N v)_n := 2 v_n - v_(n-1) - v_(n+1)$ with $v_0 := v_1, v_(N+1) := v_N$),
     $K L_N = I_N - bold(1) e_1^top$ gives the exact rational pseudoinverse
     identity $P_0 K L_N = tilde(K) L_N = P_0$ over $QQ$. Over any ordered field
     $FF$, every zero-mean Chebyshev mode $v_(n+1) + v_(n-1) = 2 c v_n$ ($c != 1$)
     satisfying $v_0 = v_1$ and $v_(N+1) = v_N$ obeys $L_N v = 2(1 - c) v$ and
     $tilde(K) v = [2(1 - c)]^(-1) v$, while rational Cayley rotations
     $R(t) := mat(delim: "[", c, -d; d, c)$ ($c = (1 - t^2)\/(1 + t^2)$,
     $d = 2 t\/(1 + t^2)$, $c^2 + d^2 = 1$) step $[u_n + Delta, R(t) z_n]$ along
     exact hollow cylindrical screws over $QQ$.
  2. *Continuous $"SE"(K)$ screw emergence over $RR$.* Let $s : RR -> RR^K$ be
     a $C^1$ curve satisfying (A3) under a non-degenerate law for $u$ on
     $[-L \/ 2, L \/ 2]$ such that shifts $u mapsto u + Delta$ act affinely,
     $s(u + Delta) = R(Delta) s(u) + b(Delta)$ ($R(Delta) in "GL"(K)$), with
     stationary chord length $norm(s(u + Delta) - s(u))_G = psi(Delta)$ under a
     metric $G succ 0$ and positive asymptotic drift
     $lim_(|u| -> infinity) norm(s(u) - s(0))_G \/ |u| > 0$
     @kolmogorov1940wiener @vonneumann1941fourier. In a $G$-orthonormal basis,
     $R(Delta) = exp(Delta J) in "SO"(K)$ ($J^top = -J$), $K = 1 + 2 r$ is odd
     with distinct frequencies $0 < omega_1 < dots < omega_r$, axial speed
     $a_0 > 0$, and harmonic radii $a_1, dots, a_r > 0$; rescaling by
     $"diag"(a_0^(-1), a_1^(-1) I_2, dots, a_r^(-1) I_2) in "GL"(K)$ (an @eq-obs
     basis change $(T, c)$) yields the centred unit-amplitude lift
     $tilde(phi)(u) := phi(u) - EE[phi(u)]$ (concatenating $K_0$ coordinate lifts
     into $RR^(K_phi)$ with $K_phi := K_0 (1 + 2 r)$ for $u in RR^(K_0)$):
     $ phi(u) = mat(delim: "[", u, cos(omega_1 u), sin(omega_1 u), dots, cos(omega_r u), sin(omega_r u))^top in RR^(1 + 2 r). $ <eq-lift>
]

*Multi-gear Vernier scaling sketch.* For $K_0 = 1$ ($K_phi = 1 + 2 r$, $u ~ "Unif"[-L\/2, L\/2]$)
under covariance trace budget $"tr"(Sigma_s) = V > 0$ and $M_"dep"$ calibrated
views of isotropic precision $A_m^top Psi_m^(-1) A_m = gamma I_(K_phi)$
($Gamma_"tot" := M_"dep" gamma V$), allocating variance $V \/ K_phi$ to the axial
ramp $z_0 (u) = sqrt(12 V \/ K_phi) thin u \/ L$ and $2 V \/ K_phi$ to each 2D
plane $z_j (u) = sqrt(2 V \/ K_phi) [cos(omega_j u), sin(omega_j u)]^top$ gives
local Gaussian Fisher information
$cal(I)(u) = M_"dep" gamma norm(z'(u))_2^2 = frac(12 Gamma_"tot", K_phi L^2) + sum_(j=1)^r frac(2 Gamma_"tot", K_phi) omega_j^2$.
Starting from axial uncertainty $sigma_0 = cal(I)_0^(-1\/2) asymp L sqrt(K_phi \/ Gamma_"tot")$
and choosing coarse-to-fine gears $omega_j = pi \/ (c_"safe" sigma_(j-1)) = q^j omega_0$
($omega_0 asymp L^(-1)$, $q := frac(pi, c_"safe") sqrt(2 Gamma_"tot" \/ K_phi) > 1$)
so each stage's half-period $pi \/ omega_j$ spans $c_"safe"$ standard deviations
of stage $j - 1$, local Fisher information scales exponentially in $r = (K_phi - 1)\/2$
as $cal(I)(u) = Theta(frac(Gamma_"tot", K_phi L^2) q^(2 r)) = Theta(frac(Gamma_"tot", K_phi L^2)(2 pi^2 Gamma_"tot" \/ [c_"safe"^2 K_phi])^((K_phi - 1)\/2))$,
with Gaussian stage-wise wrap-slip union bound $<= 2 r Phi(-c_"safe")$.

*Closed-form characteristic-function readout and Lie-harmonic manifold flow.*
When $D_b, D_c >= K_phi$, @eq-pencil and @eq-fusion apply directly to the
ambient state $s = tilde(phi)(u)$. When $D_m < K_phi$ and a curved readout
$y_n = mu_y + A_y phi(s_n) + epsilon_(y, n)$ acts on a Gaussian conditional law
$s_n | h_(n, cal(O)) ~ cal(N)(hat(s)_n, Sigma_n)$ ($Sigma_n = Lambda_cal(O)^(-1)$,
with harmonic order $r$ selected by marginal evidence @mackay2003evidence),
posterior harmonic expectations and Stein cross-covariances remain exact in
closed form without Monte Carlo sampling or errors-in-variables attenuation:

$ EE[cos(omega s_(n, k)) | h_(n, cal(O))] = e^(-frac(1, 2) omega^2 Sigma_(n, k k)) cos(omega hat(s)_(n, k)), quad
  EE[sin(omega s_(n, k)) | h_(n, cal(O))] = e^(-frac(1, 2) omega^2 Sigma_(n, k k)) sin(omega hat(s)_(n, k)), $ <eq-cf-readout>

#disp[$ "Cov"(s_(n, a), cos(omega s_(n, b)) | h_(n, cal(O))) = -omega Sigma_(n, a b) e^(-frac(1, 2) omega^2 Sigma_(n, b b)) sin(omega hat(s)_(n, b)), \
        "Cov"(s_(n, a), sin(omega s_(n, b)) | h_(n, cal(O))) = +omega Sigma_(n, a b) e^(-frac(1, 2) omega^2 Sigma_(n, b b)) cos(omega hat(s)_(n, b)), $]

automatically damping unresolved high frequencies ($omega >> Sigma_(n, k k)^(-1\/2)$)
exponentially toward zero. Likewise, when transporting curved manifolds across
views over $tau in [0, 1]$ without chordal Jensen shrinkage, lifting linear
drift $B_0$ to an $S$-step ($Delta tau = 1 \/ S$) time-reversible
implicit-midpoint (Cayley) flow $Phi$ over Lie-harmonic features,

$ dot(x)(tau) = B_0 x(tau) + U(tau) Phi_"feat" (x(tau)), quad
  Phi_"feat" (x) = mat(delim: "[", 1, x, cos(omega x), sin(omega x))^top, $ <eq-lie-flow>

preserves diffeomorphic invertibility ($det D Phi > 0$) whenever each midpoint
Jacobian $J_s (m_s) = B_0 + U_s D Phi_"feat" (m_s)$ at $m_s := (x_s + x_(s+1)) \/ 2$
satisfies $sup_(m_s) frac(Delta tau, 2) norm(J_s (m_s))_2 < 1$.

#thm([Proposition B.2 — the second-moment white-noise helical null and hollow-shell kurtosis])[
  Trajectory-centred integrated white noise
  $tilde(W)(u) = W(u) - frac(1, L) integral_0^L W(v) dif v$ ($W(u) = integral_0^u xi(tau) dif tau$)
  on $[0, L]$ (Kolmogorov's Wiener spiral @kolmogorov1940wiener, with exact
  Karhunen–Loève modes $sqrt(2 \/ L) cos(k pi u \/ L)$ and $lambda_k = L^2 \/ (k^2 pi^2)$
  for $k >= 1$) and bandpass-filtered drift @lebedev2019rotation induce, under
  matching linear lenses $A_m$, the *exact same* second-moment helical
  cross-covariances $Sigma_(i j)$ as @eq-lift (Limit 1). On an isotropic harmonic
  plane $hat(z) = frac(Gamma, Gamma + 1)(z + eta)$ at ensemble precision
  $Gamma > 0$ with $z perp eta$, $EE[z] = EE[eta] = 0$, $"Cov"(z) = I_2$,
  $"Cov"(eta) = Gamma^(-1) I_2$, isotropic noise fourth moment
  $EE[norm(eta)_2^4] = 8 Gamma^(-2)$ (satisfied over $QQ$ at $Gamma = sigma^(-2)$,
  $sigma in QQ_(>0)$, by a 5-point rational law and over $RR$ by
  $cal(N)(0, Gamma^(-1) I_2)$), and source radial kurtosis
  $kappa_0 := EE[norm(z)_2^4] \/ 4$, fourth moments separate them rationally
  over any ordered field $FF$:
  $ kappa_"rad" (hat(z)) := frac(EE[norm(hat(z))_2^4], (EE[norm(hat(z))_2^2])^2)
    = 2 + (kappa_0 - 2)(frac(Gamma, Gamma + 1))^2, $ <eq-krad>
  equalling $2$ on the solid-tube noise null ($kappa_0 = 2$) versus
  $2 - [Gamma \/ (Gamma + 1)]^2 < 2$ strictly on a hollow cylindrical shell
  ($kappa_0 = 1$; moreover, across any two Theorem-1-aligned planar views
  $y_1 = z + eta_1, y_2 = z + eta_2$ with mutually independent zero-mean
  $(z, eta_1, eta_2)$ and calibrated private covariances $tilde(Psi)_1, tilde(Psi)_2$
  over $FF$, the cross fourth moment
  $EE[norm(y_1)_2^2 norm(y_2)_2^2] = 4 kappa_0 + 2("tr" tilde(Psi)_1 + "tr" tilde(Psi)_2) + ("tr" tilde(Psi)_1)("tr" tilde(Psi)_2)$
  annihilates $EE[norm(eta_m)_2^4]$ and identifies $kappa_0$ directly).
]

#v(0.02em)
#[
#set text(size: 7.85pt)
#set par(leading: 0.37em, spacing: 0.26em)
#bibliography(
  bytes("
@inproceedings{anderson1956statistical,
  author = {Anderson, T. W. and Rubin, H.},
  title = {Statistical inference in factor analysis},
  booktitle = {Proceedings of the Third Berkeley Symposium on Mathematical Statistics and Probability, Vol. 5},
  pages = {111--150},
  publisher = {University of California Press},
  year = {1956},
}
@inproceedings{gray1974threecornered,
  author = {Gray, J. E. and Allan, D. W.},
  title = {A method for estimating the frequency stability of an individual oscillator},
  booktitle = {Proc. 28th Annual Symposium on Frequency Control},
  organization = {National Bureau of Standards, Boulder},
  pages = {243--246},
  year = {1974},
}
@article{gurnee2025counting,
  author = {Gurnee, Wes and Ameisen, Emmanuel and Kauvar, Isaac and Tarng, Julius and Pearce, Adam and Olah, Chris and Batson, Joshua},
  title = {When Models Manipulate Manifolds: The Geometry of a Counting Task},
  journal = {arXiv:2601.04480},
  year = {2026},
}
@article{karkada2026symmetry,
  author = {Karkada, Dhruva and Korchinski, Daniel J. and Nava, Andres and Wyart, Matthieu and Bahri, Yasaman},
  title = {Symmetry in language statistics shapes the geometry of model representations},
  journal = {arXiv:2602.15029},
  year = {2026},
}
@article{kolmogorov1940wiener,
  author = {Kolmogorov, A. N.},
  title = {Wienersche {S}piralen und einige andere interessante {K}urven im {H}ilbertschen {R}aum},
  journal = {Comptes Rendus (Doklady) de l'Acad{\\'e}mie des Sciences de l'URSS (N.S.)},
  volume = {26},
  pages = {115--118},
  year = {1940},
}
@article{lebedev2019rotation,
  author = {Lebedev, Mikhail A. and Ossadtchi, Alexei and Mill, Nil Adell and Urp{\\'i}, N{\\'u}ria Armengol and Cervera, Maria R. and Nicolelis, Miguel A. L.},
  title = {Analysis of neuronal ensemble activity reveals the pitfalls and shortcomings of rotation dynamics},
  journal = {Scientific Reports},
  volume = {9},
  pages = {18978},
  year = {2019},
}
@book{mackay2003evidence,
  author = {MacKay, David J. C.},
  title = {Information Theory, Inference, and Learning Algorithms},
  publisher = {Cambridge University Press},
  year = {2003},
}
@article{mccoll2014extended,
  author = {McColl, K. A. and Vogelzang, J. and Konings, A. G. and Entekhabi, D. and Piles, M. and Stoffelen, A.},
  title = {Extended triple collocation: Estimating errors and correlation coefficients with respect to an unknown target},
  journal = {Geophysical Research Letters},
  volume = {41},
  number = {17},
  pages = {6229--6236},
  year = {2014},
}
@article{stoffelen1998toward,
  author = {Stoffelen, A.},
  title = {Toward the true near-surface wind speed: Error modeling and calibration using triple collocation},
  journal = {Journal of Geophysical Research: Oceans},
  volume = {103},
  number = {C4},
  pages = {7755--7766},
  year = {1998},
}
@article{vonneumann1941fourier,
  author = {von Neumann, J. and Schoenberg, I. J.},
  title = {Fourier integrals and metric geometry},
  journal = {Transactions of the American Mathematical Society},
  volume = {50},
  number = {2},
  pages = {226--251},
  year = {1941},
}
"),
  style: "springer-mathphys",
)
]
]
