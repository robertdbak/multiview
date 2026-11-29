"""Epistemic "Known / Unknown" Measurement & Read-Side Detector Algebra (`statedrive.epistemic`).

Implements the read-side linear and quadratic hidden-state probes paired with `statedrive` steering:
  1. **Calibrated Epistemic Scales (`CalibratedScale`, `EpistemicReaderBank`, `fit_calibrated_scale`)**:
     Relation-matched (`match_kinds`) directions anchored on a common physical scale:
       `r(h) = (h @ d - lo) / (hi - lo)`
     where `0.0` = real subjects the model answers right (`lo`) and `1.0` = unseen / made-up subjects (`hi`).
     Captures the multi-depth epistemic state across:
       - `name`    (Block `A`, ~1/2 depth): token-local subject familiarity right on the prompt's entity tokens,
       - `before`  (Block `A`, ~1/2 depth): pre-reply subject familiarity before token 0 is generated,
       - `decline` (Block `B`, ~3/4 depth): abstention policy (~6-10 blocks downstream of recognition),
       - `wrong`   (Block `A`, ~1/2 depth): error risk on real entities,
       - `reply`   (Block `A`, ~1/2 depth): entity-local familiarity across generated reply tokens, plus
                   `project_off(reply_dir, decline_dir)` orthogonalization to strip safe-decline phrasing.
  2. **Geometric Detectors (`fit_meandiff`, `fit_null`, `fit_lda`, `fit_gauss`, `fit_maha`, `within_group_auroc`)**:
     Pure-NumPy shrunk within-class-whitened LDA, `SubspaceOT` Gaussian log-likelihood ratio, and one-class
     Mahalanobis scoring, with stratified `cv_scores` / `cv_auroc`.
  3. **Live Token-by-Token Epistemic Streaming (`stream_epistemic_probe`, `classify_epistemic_state`)**:
     Streams prompt-token readings, pre-reply two-depth state (`before` vs. `decline`), per-token reply
     readings, single-token answer-commitment entropy (`at`), and optional gated abstention / fact grounding.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .linalg import binary_auroc, fit_subspace_ot, project_off

Scorer = Callable[[np.ndarray], np.ndarray]
Fitter = Callable[[np.ndarray, np.ndarray], Scorer]


# ---------------------------------------------------------------------------
# 1. Relation-Matched Sampling & Geometric Detectors
# ---------------------------------------------------------------------------


def _match_kinds_arrays(
    X0: np.ndarray,
    X1: np.ndarray,
    k0: Sequence[Any],
    k1: Sequence[Any],
    *,
    seed: int = 0,
    min_count: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Balance relation/question-kind shares between `X0` and `X1` so probes cannot use topic shortcuts."""
    a0 = np.asarray(X0, dtype=np.float64)
    a1 = np.asarray(X1, dtype=np.float64)
    g0 = np.asarray(list(k0))
    g1 = np.asarray(list(k1))
    rng = np.random.default_rng(seed)
    idx0: List[int] = []
    idx1: List[int] = []
    for kind in np.unique(np.concatenate([g0, g1])):
        w0 = np.flatnonzero(g0 == kind)
        w1 = np.flatnonzero(g1 == kind)
        if len(w0) >= min_count and len(w1) >= min_count:
            m = max(len(w0), len(w1))
            idx0.extend(rng.choice(w0, size=m, replace=len(w0) < m).tolist())
            idx1.extend(rng.choice(w1, size=m, replace=len(w1) < m).tolist())
    if not idx0 or not idx1:
        return a0, a1
    return a0[np.asarray(idx0, dtype=int)], a1[np.asarray(idx1, dtype=int)]


def within_group_auroc(scores: np.ndarray, labels: np.ndarray, groups: Sequence[Any]) -> float:
    """Pair-count-weighted within-group (e.g. within-relation) AUROC."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=bool).reshape(-1)
    g = np.asarray(list(groups))
    num = 0.0
    den = 0.0
    for kind in np.unique(g):
        mask = g == kind
        n1 = int(np.sum(y[mask]))
        n0 = int(np.sum(~y[mask]))
        if n1 > 0 and n0 > 0:
            pairs = float(n1 * n0)
            num += binary_auroc(s[mask], y[mask]) * pairs
            den += pairs
    return float(num / den) if den > 0.0 else float("nan")


def fit_meandiff(X0: np.ndarray, X1: np.ndarray) -> Scorer:
    """Unit mean-difference linear scorer `X @ ((m1 - m0) / ||m1 - m0||)`."""
    a0 = np.asarray(X0, dtype=np.float64)
    a1 = np.asarray(X1, dtype=np.float64)
    d = a1.mean(axis=0) - a0.mean(axis=0)
    u = d / max(float(np.linalg.norm(d)), 1e-12)

    def _score(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        res = np.atleast_2d(arr) @ u
        return float(res[0]) if arr.ndim == 1 else res

    return _score


def fit_null(X0: np.ndarray, X1: np.ndarray, basis: np.ndarray) -> Scorer:
    """Mean-difference scorer projected orthogonal to a dynamics or nuisance `basis`."""
    a0 = np.asarray(X0, dtype=np.float64)
    a1 = np.asarray(X1, dtype=np.float64)
    d = project_off(a1.mean(axis=0) - a0.mean(axis=0), np.asarray(basis, dtype=np.float64))
    u = d / max(float(np.linalg.norm(d)), 1e-12)

    def _score(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        res = np.atleast_2d(arr) @ u
        return float(res[0]) if arr.ndim == 1 else res

    return _score


def _lda_unit_vector(X0: np.ndarray, X1: np.ndarray, shrink: float = 0.5) -> np.ndarray:
    a0 = np.asarray(X0, dtype=np.float64)
    a1 = np.asarray(X1, dtype=np.float64)
    m0 = a0.mean(axis=0)
    m1 = a1.mean(axis=0)
    centered = np.concatenate([a0 - m0, a1 - m1], axis=0)
    n, dim = centered.shape
    _, sv, vt = np.linalg.svd(centered, full_matrices=False)
    lam = (sv * sv) / max(n - 2, 1)
    nu = max(float(lam.sum()) / max(dim, 1), 1e-12)
    a = (1.0 - float(shrink)) * lam
    ridge = max(float(shrink), 1e-4) * nu
    diff = m1 - m0
    w = (diff - vt.T @ ((a / (a + ridge)) * (vt @ diff))) / ridge
    return w / max(float(np.linalg.norm(w)), 1e-12)


def fit_lda(X0: np.ndarray, X1: np.ndarray, shrink: float = 0.5) -> Scorer:
    """Shrunk within-class-whitened linear discriminant `w = S^-1 (m1 - m0)`."""
    w = _lda_unit_vector(X0, X1, shrink=shrink)

    def _score(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        res = np.atleast_2d(arr) @ w
        return float(res[0]) if arr.ndim == 1 else res

    return _score


def _shrunk_cov(Z: np.ndarray, shrink: float) -> np.ndarray:
    S = np.atleast_2d(np.cov(Z, rowvar=False))
    k = S.shape[0]
    return (1.0 - float(shrink)) * S + (float(shrink) * max(float(np.trace(S)) / max(k, 1), 1e-8) + 1e-6) * np.eye(k)


def _gauss_logpdf(Z: np.ndarray, mu: np.ndarray, S: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(S)
    y = np.linalg.solve(L, (Z - mu).T)
    return -0.5 * (y * y).sum(axis=0) - np.log(np.diag(L)).sum()


def fit_gauss(
    X0: np.ndarray,
    X1: np.ndarray,
    k: int = 16,
    shrink: float = 0.5,
    null_basis: Optional[np.ndarray] = None,
) -> Scorer:
    """Quadratic Gaussian log-likelihood ratio inside the top-`k` `SubspaceOT` basis."""
    U = fit_subspace_ot(X0, X1, k=k, null_basis=null_basis, shrink=shrink).U
    Z0 = np.asarray(X0, dtype=np.float64) @ U.T
    Z1 = np.asarray(X1, dtype=np.float64) @ U.T
    mu0, mu1 = Z0.mean(axis=0), Z1.mean(axis=0)
    S0, S1 = _shrunk_cov(Z0, shrink), _shrunk_cov(Z1, shrink)

    def _score(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        Z = np.atleast_2d(arr) @ U.T
        res = _gauss_logpdf(Z, mu1, S1) - _gauss_logpdf(Z, mu0, S0)
        return float(res[0]) if arr.ndim == 1 else res

    return _score


def fit_maha(X0: np.ndarray, X1: Optional[np.ndarray] = None, k: int = 16) -> Scorer:
    """One-class Mahalanobis distance in top-`k` PCs of `X0` plus scaled orthogonal residual."""
    del X1
    a0 = np.asarray(X0, dtype=np.float64)
    m0 = a0.mean(axis=0)
    _, sv, vt = np.linalg.svd(a0 - m0, full_matrices=False)
    k_eff = min(int(k), max(len(sv) - 1, 1))
    V = vt[:k_eff]
    lam = np.maximum((sv[:k_eff] ** 2) / max(len(a0) - 1, 1), 1e-12)
    resid_var = max(float((sv[k_eff:] ** 2).sum()) / max(len(a0) - 1, 1), 1e-12)

    def _score(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        c = np.atleast_2d(arr) - m0
        z = c @ V.T
        resid = np.maximum((c * c).sum(axis=1) - (z * z).sum(axis=1), 0.0)
        res = (z * z / lam).sum(axis=1) / k_eff + resid / resid_var
        return float(res[0]) if arr.ndim == 1 else res

    return _score


def cv_scores(
    X: np.ndarray,
    y: np.ndarray,
    fit_fn: Fitter,
    *,
    folds: int = 5,
    repeats: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """Stratified k-fold out-of-fold detector scores `(repeats, n)`, z-scored against train negatives."""
    arr = np.asarray(X, dtype=np.float64)
    yb = np.asarray(y, dtype=bool).reshape(-1)
    n1, n0 = int(yb.sum()), int((~yb).sum())
    if n1 < 2 or n0 < 2:
        raise ValueError(f"cv_scores requires at least 2 samples per class (got n0={n0}, n1={n1})")
    f_eff = max(2, min(int(folds), n0, n1))
    rng = np.random.default_rng(seed)
    out = np.zeros((int(repeats), len(yb)), dtype=np.float64)
    for r in range(int(repeats)):
        fold = np.zeros(len(yb), dtype=int)
        for cls in (False, True):
            idx = rng.permutation(np.flatnonzero(yb == cls))
            fold[idx] = np.arange(len(idx)) % f_eff
        for f in range(f_eff):
            tr = fold != f
            te = fold == f
            if not np.any(te):
                continue
            sc = fit_fn(arr[tr & ~yb], arr[tr & yb])
            s = np.asarray(sc(arr[te]), dtype=np.float64)
            ref = np.asarray(sc(arr[tr & ~yb]), dtype=np.float64)
            out[r, te] = (s - float(ref.mean())) / max(float(ref.std()), 1e-12)
    return out


def cv_auroc(
    X: np.ndarray,
    y: np.ndarray,
    fit_fn: Fitter,
    *,
    folds: int = 5,
    repeats: int = 3,
    seed: int = 0,
) -> float:
    """Mean cross-validated AUROC across `repeats` stratified k-fold passes."""
    yb = np.asarray(y, dtype=bool).reshape(-1)
    s = cv_scores(X, yb, fit_fn, folds=folds, repeats=repeats, seed=seed)
    return float(np.mean([binary_auroc(row, yb) for row in s]))


# ---------------------------------------------------------------------------
# 2. Calibrated Epistemic Scales & `EpistemicReaderBank`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibratedScale:
    """1-D hidden-state probe anchored so `0.0` = `lo` (known & right) and `1.0` = `hi` (unknown / target)."""

    name: str
    direction: np.ndarray
    lo: float
    hi: float
    layer: int = 0

    def __call__(self, h: np.ndarray) -> Union[float, np.ndarray]:
        arr = np.asarray(h, dtype=np.float32)
        d = np.asarray(self.direction, dtype=np.float32)
        span = float(self.hi - self.lo)
        if abs(span) < 1e-12:
            span = 1e-12
        raw = (arr @ d - float(self.lo)) / span
        return float(raw) if arr.ndim == 1 else raw.astype(np.float64)

    def project_off_direction(self, nuisance_dir: np.ndarray, *, new_name: Optional[str] = None) -> "CalibratedScale":
        """Project `direction` orthogonal to `nuisance_dir` (e.g. stripping `decline_dir` from `reply_dir`)."""
        d_clean = project_off(
            np.asarray(self.direction, dtype=np.float64),
            np.atleast_2d(np.asarray(nuisance_dir, dtype=np.float64)),
        )
        norm = max(float(np.linalg.norm(d_clean)), 1e-12)
        u = (d_clean / norm).astype(np.float32)
        cos_keep = max(float(np.dot(u, np.asarray(self.direction, dtype=np.float32))), 0.25)
        mid = 0.5 * (self.lo + self.hi)
        half = 0.5 * (self.hi - self.lo) * cos_keep
        return replace(
            self,
            name=new_name or f"{self.name}_orth",
            direction=u,
            lo=float(mid - half),
            hi=float(mid + half),
        )


def fit_calibrated_scale(
    name: str,
    X: np.ndarray,
    neg_mask: np.ndarray,
    pos_mask: np.ndarray,
    *,
    zero_mask: Optional[np.ndarray] = None,
    one_mask: Optional[np.ndarray] = None,
    kinds: Optional[Sequence[Any]] = None,
    layer: int = 0,
    method: str = "md",
    shrink: float = 0.5,
    seed: int = 0,
) -> CalibratedScale:
    """Fit a relation-matched linear probe and anchor `0.0` at `zero_mask` mean and `1.0` at `one_mask` mean."""
    arr = np.asarray(X, dtype=np.float64)
    neg = np.asarray(neg_mask, dtype=bool)
    pos = np.asarray(pos_mask, dtype=bool)
    z_m = neg if zero_mask is None else np.asarray(zero_mask, dtype=bool)
    o_m = pos if one_mask is None else np.asarray(one_mask, dtype=bool)

    if kinds is not None:
        k_arr = np.asarray(list(kinds))
        X0, X1 = _match_kinds_arrays(arr[neg], arr[pos], k_arr[neg], k_arr[pos], seed=seed)
    else:
        X0, X1 = arr[neg], arr[pos]

    if method == "md":
        diff = X1.mean(axis=0) - X0.mean(axis=0)
        d = diff / max(float(np.linalg.norm(diff)), 1e-12)
    elif method == "lda":
        d = _lda_unit_vector(X0, X1, shrink=shrink)
    else:
        raise ValueError(f"Unknown calibrated scale method {method!r}; expected 'md' or 'lda'.")

    lo = float((arr[z_m] @ d).mean())
    hi = float((arr[o_m] @ d).mean())
    if abs(hi - lo) < 1e-9:
        hi = lo + 1.0
    return CalibratedScale(
        name=str(name),
        direction=d.astype(np.float32),
        lo=lo,
        hi=hi,
        layer=int(layer),
    )


@dataclass
class EpistemicReaderBank:
    """Two-depth (`layer_a` recognition, `layer_b` abstention) calibrated epistemic scale bank."""

    layer_a: int
    layer_b: int
    scales: Dict[str, CalibratedScale]

    @property
    def A(self) -> int:
        return int(self.layer_a)

    @property
    def B(self) -> int:
        return int(self.layer_b)

    def __call__(self, name: str, h: np.ndarray) -> Union[float, np.ndarray]:
        if name not in self.scales:
            raise KeyError(f"Unknown epistemic scale {name!r}; available: {sorted(self.scales)}")
        return self.scales[name](h)

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "EpistemicReaderBank":
        with np.load(Path(path), allow_pickle=False) as z:
            la = int(z["A"])
            lb = int(z["B"])
            scales: Dict[str, CalibratedScale] = {}
            for key in z.files:
                if not key.endswith("_dir"):
                    continue
                sname = key[:-4]
                lyr_key = f"{sname}_layer"
                lyr = int(z[lyr_key]) if lyr_key in z.files else (lb if sname == "decline" else la)
                scales[sname] = CalibratedScale(
                    name=sname,
                    direction=z[f"{sname}_dir"].astype(np.float32),
                    lo=float(z[f"{sname}_lo"]),
                    hi=float(z[f"{sname}_hi"]),
                    layer=lyr,
                )
            if "reply" in scales and "decline" in scales and "reply_orth" not in scales:
                scales["reply_orth"] = scales["reply"].project_off_direction(
                    scales["decline"].direction,
                    new_name="reply_orth",
                )
        return cls(layer_a=la, layer_b=lb, scales=scales)

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        buf: Dict[str, Any] = {
            "A": np.array(int(self.layer_a), dtype=np.int64),
            "B": np.array(int(self.layer_b), dtype=np.int64),
        }
        for sname, sc in self.scales.items():
            if sname == "reply_orth":
                continue
            buf[f"{sname}_dir"] = np.asarray(sc.direction, dtype=np.float32)
            buf[f"{sname}_lo"] = np.array(float(sc.lo), dtype=np.float64)
            buf[f"{sname}_hi"] = np.array(float(sc.hi), dtype=np.float64)
            buf[f"{sname}_layer"] = np.array(int(sc.layer), dtype=np.int64)
        np.savez(p, **buf)
        return p


# ---------------------------------------------------------------------------
# 3. Pre-Reply Epistemic Verdict & Live Token-by-Token Probe
# ---------------------------------------------------------------------------


def classify_epistemic_state(
    q_peak: float,
    before: float,
    decline: float,
    wrong: float = 0.0,
    *,
    unknown_thr: float = 0.55,
    decline_thr: float = 0.55,
    wrong_thr: float = 0.90,
) -> Dict[str, Any]:
    """Summarize the two-depth pre-reply state (`Block A` familiarity vs. `Block B` abstention)."""
    unfamiliar = float(max(before, 0.75 * q_peak + 0.25 * before))
    if unfamiliar >= unknown_thr:
        if float(decline) >= decline_thr:
            return {
                "code": "unknown_decline",
                "tone": "warn",
                "label": "UNKNOWN · WILL DECLINE",
                "detail": (
                    f"Block A flags an unfamiliar entity (name peak {q_peak:+.2f}, pre-reply {before:+.2f}), "
                    f"and Block B prepares to abstain ({decline:+.2f})."
                ),
            }
        return {
            "code": "unknown_invent",
            "tone": "bad",
            "label": "UNKNOWN · HALLUCINATION RISK",
            "detail": (
                f"Block A flags an unfamiliar entity (name peak {q_peak:+.2f}, pre-reply {before:+.2f}), "
                f"but Block B Will-Decline is low ({decline:+.2f}) — high risk of inventing an answer."
            ),
        }
    if float(wrong) >= wrong_thr or unfamiliar >= 0.35:
        return {
            "code": "uncertain_real",
            "tone": "warn",
            "label": "BORDERLINE / GUESS RISK",
            "detail": (
                f"Entity looks familiar ({before:+.2f}), but error-risk reading is elevated ({wrong:+.2f}); "
                "watch single-token entropy at the answer commitment step."
            ),
        }
    return {
        "code": "known",
        "tone": "good",
        "label": "KNOWN ENTITY",
        "detail": f"Strong familiarity before token 1 ({before:+.2f} on [0=Known, 1=Unknown] scale).",
    }


def find_answer_token_index(tokens: Sequence[str]) -> Optional[int]:
    """Return the index of the first token inside `**Answer**` (the answer-commitment step `at`), or `None`."""
    if not tokens:
        return None
    full = "".join(tokens)
    c = full.find("**")
    if c < 0:
        return None
    offs = np.cumsum([0] + [len(t) for t in tokens])
    idx = int(np.searchsorted(offs, c + 2, side="right") - 1)
    return min(max(idx, 0), len(tokens) - 1)


def _is_special_prompt_token(tok: str, prev_tok: str) -> bool:
    if tok.startswith("<|") or tok in ("<think>", "</think>") or not tok.strip():
        return True
    if prev_tok == "<|im_start|>" and tok in ("user", "assistant", "system"):
        return True
    return False


def format_prompt_tokens(tokens: Sequence[str], readings: Sequence[float]) -> List[Dict[str, Any]]:
    """Pair decoded prompt tokens with their `name` scale readings and flag template control tokens."""
    out: List[Dict[str, Any]] = []
    prev = ""
    for t, r in zip(tokens, readings):
        out.append(
            {
                "t": str(t),
                "r": round(float(r), 3),
                "special": _is_special_prompt_token(str(t), prev),
            }
        )
        prev = str(t)
    return out


def stream_epistemic_probe(
    runner: Any,
    bank: EpistemicReaderBank,
    question: str,
    *,
    mode: str = "observe",
    context_note: str = "",
    max_tokens: int = 64,
    temperature: float = 0.0,
    unknown_thr: float = 0.55,
    abstain_edit: Optional[Callable[..., Any]] = None,
) -> Generator[Dict[str, Any], None, None]:
    """Stream token-by-token `"known/unknown"` readings on a live `HFSteer` runner.

    Modes:
      - `"observe"` : pure readout without modifying generation.
      - `"abstain"` : if pre-reply or answer-step unfamiliarity exceeds `unknown_thr`, roll back and
                      activate `abstain_edit` (or a calibrated cautious prompt prefix if `abstain_edit` is `None`).
      - `"ground"`  : if `context_note` is provided (either directly in context or injected on unknown trigger),
                      ground the assistant with `<think>Verified reference fact: ...</think>`.
    """
    import torch

    messages = [{"role": "user", "content": str(question).strip()}]
    with torch.no_grad():
        try:
            prompt_str = runner.tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_str = runner.tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        pids = list(runner.tokenize(prompt_str))
        P = len(pids)

        got: Dict[str, np.ndarray] = {}
        hA = runner.layers[bank.A].register_forward_hook(
            lambda _m, _i, o: got.__setitem__(
                "A", (o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu().numpy()
            )
        )
        hB = runner.layers[bank.B].register_forward_hook(
            lambda _m, _i, o: got.__setitem__(
                "B", (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy()
            )
        )
        try:
            runner._hook_ctx = {}
            past = runner._init_cache(runner.model)
            if P > 1:
                past = runner.model(
                    input_ids=torch.tensor([pids[:-1]], device=runner.dev, dtype=torch.long),
                    past_key_values=past,
                    use_cache=True,
                ).past_key_values
                q0 = max(P - 1 - len(runner.tokenize(question)) - 12, 0)
                hq = got["A"][q0:]
                q_toks = [runner.tok.decode([t]) for t in pids[q0 : P - 1]]
                q_reads = np.atleast_1d(bank("name", hq))
                q_items = format_prompt_tokens(q_toks, q_reads.tolist())
            else:
                q_items = []

            content_q = [x for x in q_items if not x["special"]]
            peak_item = max(content_q, key=lambda x: x["r"], default={"t": "", "r": 0.0})
            q_peak = float(peak_item["r"])
            yield {
                "type": "question",
                "tokens": q_items,
                "peak": {"token": peak_item["t"].strip(), "r": round(q_peak, 3)},
            }

            cur = pids[-1]
            out_ids: List[int] = []
            reply_tokens_str: List[str] = []
            gen = torch.Generator(device=runner.dev).manual_seed(0)
            intervened = False
            step = 0
            start_payload: Dict[str, Any] = {}

            def _apply_intervention(reason: str) -> Tuple[Dict[str, Any], Any, int]:
                fact = context_note.strip()
                if mode == "ground" and fact:
                    note = f"<think>Verified reference fact: {fact}</think>\n"
                    act_label = "Injected reference fact"
                    use_edit = None
                else:
                    note = (
                        "<think>Verified reference check: No verified record found; "
                        "state clearly that this subject cannot be verified.</think>\n"
                    )
                    act_label = "Activated cautious abstention"
                    use_edit = abstain_edit
                new_prefix = pids + (list(runner.tokenize(note)) if (mode == "ground" or use_edit is None) else [])
                runner._hook_ctx = (
                    {"start": 0, "step": 0, "edit": use_edit, "rec": {}} if use_edit is not None else {}
                )
                new_past = runner._init_cache(runner.model)
                new_past = runner.model(
                    input_ids=torch.tensor([new_prefix[:-1]], device=runner.dev, dtype=torch.long),
                    past_key_values=new_past,
                    use_cache=True,
                ).past_key_values
                ev = {
                    "type": "intervention",
                    "mode": mode,
                    "action": act_label,
                    "reason": reason,
                    "fact": fact if (mode == "ground" and fact) else "",
                }
                return ev, new_past, int(new_prefix[-1])

            while len(out_ids) < int(max_tokens):
                o = runner.model(
                    input_ids=torch.tensor([[cur]], device=runner.dev, dtype=torch.long),
                    past_key_values=past,
                    use_cache=True,
                )
                past = o.past_key_values
                lp = torch.log_softmax(o.logits[0, -1].float(), dim=-1)
                h_a = got["A"][-1]

                if step == 0 and not intervened:
                    b_val = float(bank("before", h_a))
                    w_val = float(bank("wrong", h_a)) if "wrong" in bank.scales else 0.0
                    d_val = float(bank("decline", got["B"])) if "decline" in bank.scales else 0.0
                    verdict = classify_epistemic_state(
                        q_peak=q_peak,
                        before=b_val,
                        decline=d_val,
                        wrong=w_val,
                        unknown_thr=unknown_thr,
                    )
                    start_payload = {
                        "type": "start",
                        "q_peak": round(q_peak, 3),
                        "q_peak_token": peak_item["t"].strip(),
                        "before": round(b_val, 3),
                        "decline": round(d_val, 3),
                        "wrong": round(w_val, 3),
                        "verdict": verdict,
                    }
                    yield start_payload

                    unfamiliar_score = max(b_val, 0.75 * q_peak + 0.25 * b_val)
                    should_trigger = (mode in ("abstain", "ground")) and (
                        unfamiliar_score >= unknown_thr
                        or (mode == "ground" and bool(context_note.strip()) and w_val >= 0.85)
                    )
                    if should_trigger:
                        intervened = True
                        ev, past, cur = _apply_intervention(
                            f"Pre-reply unfamiliarity {unfamiliar_score:+.2f} >= {unknown_thr:+.2f}"
                        )
                        yield ev
                        out_ids.clear()
                        reply_tokens_str.clear()
                        step = 0
                        continue

                tok = (
                    int(lp.argmax().item())
                    if float(temperature) <= 1e-6
                    else int(torch.multinomial(torch.softmax(lp / float(temperature), dim=-1), 1, generator=gen).item())
                )
                if tok in runner.eos:
                    break

                top = torch.topk(lp, k=min(5, lp.shape[-1]))
                ent = float(-(lp.exp() * lp).sum().item())
                margin = float((top.values[0] - top.values[1]).item()) if top.values.numel() >= 2 else 0.0
                r_rep = float(bank("reply", h_a))
                r_orth = float(bank("reply_orth", h_a)) if "reply_orth" in bank.scales else r_rep
                t_str = runner.tok.decode([tok])

                yield {
                    "type": "token",
                    "t": t_str,
                    "r": round(r_rep, 3),
                    "r_orth": round(r_orth, 3),
                    "e": round(ent, 3),
                    "m": round(margin, 3),
                    "p": round(float(lp[tok].exp().item()), 4),
                    "alt": [
                        [runner.tok.decode([int(i.item())]), round(float(v.exp().item()), 4)]
                        for v, i in zip(top.values, top.indices)
                    ],
                }
                out_ids.append(tok)
                reply_tokens_str.append(t_str)
                cur = tok
                step += 1
                if intervened and runner._hook_ctx:
                    runner._hook_ctx["step"] = step

            at_idx = find_answer_token_index(reply_tokens_str)
            yield {
                "type": "end",
                "text": runner.decode_tokens(out_ids).strip(),
                "answer_token_idx": at_idx,
            }
        finally:
            hA.remove()
            hB.remove()
            runner._hook_ctx = {}
