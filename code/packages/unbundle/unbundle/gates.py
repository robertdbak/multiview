"""Domain-blind 2D & 3-Band Epistemic Horizon Gates (`unbundle.gates`).

Implements pure-NumPy epistemic state geometry:
  1. **`HorizonGate` (`(z_unknown, H_2)`):**
     Separates resolved states from unresolved states (`w_unknown`) with optional refusal-orthogonalized exploration
     (`u_explore = project_off(w_explore, w_refusal)`) and label-free anchor-pair `H_2` entropy recalibration.
  2. **`ThreeBandGate` (`(z_unans, z_hop)`):**
     Separates `DIRECT_COMMIT` (`Band 1`), `BRIDGE_EXPLORE` (`Band 2`), and `GUARDED_ABSTAIN` (`Band 3`) with
     `u_explore = project_off(w_hop, w_unans)` so multi-hop exploration carries strictly zero abstention projection.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .linalg import binary_choice_entropy, project_off, shrunk_lda_axis, unit_vec


class EpistemicRoute(str, Enum):
    """Domain-blind epistemic routing actions."""

    DIRECT_COMMIT = "direct_commit"      # Resolved in current bounded context -> commit immediately
    BRIDGE_EXPLORE = "bridge_explore"    # Multi-hop / cross-scope synthesis needed -> expand anchor bridges + `+u_explore`
    POINTER_HOP = "pointer_hop"          # Iterative O(1)-KV register pointer step
    EXTERNAL_LOOKUP = "external_lookup"  # Fetch compact record from external store
    GUARDED_ABSTAIN = "guarded_abstain"  # Absent / unanswerable -> deterministic abstention


@dataclass
class HorizonGate:
    """1D/2D Epistemic Unresolvedness & Horizon Gate (`w_unknown` + optional `H_2` commitment entropy)."""

    w_unknown: np.ndarray     # (D,) unit vector (`+` = unresolved/unknown, `-` = resolved/grounded)
    u_explore: np.ndarray     # (D,) unit exploration vector orthogonal to `w_refusal` (if provided)
    w_refusal: Optional[np.ndarray]
    resolved_mean: float
    resolved_std: float
    unknown_mean: float
    unknown_std: float
    tau_unknown: float = 0.0

    @classmethod
    def fit(
        cls,
        H_resolved: np.ndarray,
        H_unknown: np.ndarray,
        *,
        H_refusal_neg: Optional[np.ndarray] = None,
        H_refusal_pos: Optional[np.ndarray] = None,
        shrinkage: float = 0.25,
        tau_unknown: Optional[float] = None,
    ) -> "HorizonGate":
        Hr = np.atleast_2d(np.asarray(H_resolved, dtype=np.float64))
        Hu = np.atleast_2d(np.asarray(H_unknown, dtype=np.float64))
        w_unk = shrunk_lda_axis(Hr, Hu, shrinkage=shrinkage)

        w_ref: Optional[np.ndarray] = None
        if H_refusal_neg is not None and H_refusal_pos is not None:
            w_ref = shrunk_lda_axis(H_refusal_neg, H_refusal_pos, shrinkage=shrinkage)
            u_exp = unit_vec(project_off(w_unk, w_ref[None, :]))
        else:
            u_exp = w_unk.copy()

        pr = Hr @ w_unk
        pu = Hu @ w_unk
        r_mu = float(pr.mean())
        u_mu = float(pu.mean())
        r_sd = max(float(pr.std()), 1e-6)
        u_sd = max(float(pu.std()), 1e-6)
        mid_z = 0.5 * ((u_mu - r_mu) / r_sd) if tau_unknown is None else float(tau_unknown)

        return cls(
            w_unknown=w_unk.astype(np.float32),
            u_explore=u_exp.astype(np.float32),
            w_refusal=w_ref.astype(np.float32) if w_ref is not None else None,
            resolved_mean=r_mu,
            resolved_std=r_sd,
            unknown_mean=u_mu,
            unknown_std=u_sd,
            tau_unknown=mid_z,
        )

    def score(self, H: np.ndarray) -> np.ndarray | float:
        arr = np.asarray(H, dtype=np.float64)
        proj = arr @ self.w_unknown.astype(np.float64)
        z = (proj - self.resolved_mean) / max(self.resolved_std, 1e-8)
        return float(z) if arr.ndim == 1 else z.astype(np.float32)

    def is_unresolved(
        self,
        h_state: np.ndarray,
        *,
        logp_a: Optional[float] = None,
        logp_b: Optional[float] = None,
        alpha_h2: float = 0.0,
        h2_tau: float = 0.35,
    ) -> Tuple[bool, float]:
        z_unk = float(self.score(np.asarray(h_state).reshape(-1)))
        if alpha_h2 > 0.0 and logp_a is not None and logp_b is not None:
            h2 = float(binary_choice_entropy(logp_a, logp_b))
            eff = (1.0 - alpha_h2) * (z_unk - self.tau_unknown) + alpha_h2 * ((h2 - h2_tau) / 0.25)
            return bool(eff >= 0.0), z_unk
        return bool(z_unk >= self.tau_unknown), z_unk

    def recalibrate_anchor_pair(
        self,
        H_easy: np.ndarray,
        H_deep: np.ndarray,
        *,
        H2_easy: np.ndarray,
        H2_deep: np.ndarray,
    ) -> Tuple["HorizonGate", float]:
        """Label-free anchor-pair recalibration guarded against high-entropy 1-hop baseline collapse."""
        e_h2 = float(np.mean(H2_easy))
        d_h2 = float(np.mean(H2_deep))
        if e_h2 >= 0.85 and (d_h2 - e_h2) < 0.08:
            # Sub-1-hop regime: model is already maximally uncertain on 1-hop anchors
            return self, 0.0
        pe = np.atleast_2d(H_easy) @ self.w_unknown.astype(np.float64)
        pd = np.atleast_2d(H_deep) @ self.w_unknown.astype(np.float64)
        r_mu = float(pe.mean())
        u_mu = float(pd.mean())
        r_sd = max(float(pe.std()), 0.25 * abs(u_mu - r_mu), 1e-6)
        u_sd = max(float(pd.std()), 1e-6)
        recal = HorizonGate(
            w_unknown=self.w_unknown.copy(),
            u_explore=self.u_explore.copy(),
            w_refusal=self.w_refusal.copy() if self.w_refusal is not None else None,
            resolved_mean=r_mu,
            resolved_std=r_sd,
            unknown_mean=u_mu,
            unknown_std=u_sd,
            tau_unknown=0.5 * ((u_mu - r_mu) / r_sd),
        )
        return recal, float(np.clip(0.5 * (e_h2 + d_h2), 0.15, 0.85))

    def save_npz(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        has_ref = self.w_refusal is not None
        np.savez_compressed(
            p,
            w_unknown=self.w_unknown,
            u_explore=self.u_explore,
            w_refusal=self.w_refusal if has_ref else np.zeros(0, dtype=np.float32),
            scalars=np.array(
                [self.resolved_mean, self.resolved_std, self.unknown_mean, self.unknown_std, self.tau_unknown, float(has_ref)],
                dtype=np.float64,
            ),
        )

    @classmethod
    def load_npz(cls, path: Path | str) -> "HorizonGate":
        with np.load(Path(path), allow_pickle=False) as d:
            sc = d["scalars"].astype(np.float64).tolist()
            has_ref = bool(sc[5] > 0.5)
            return cls(
                w_unknown=d["w_unknown"].astype(np.float32),
                u_explore=d["u_explore"].astype(np.float32),
                w_refusal=d["w_refusal"].astype(np.float32) if has_ref else None,
                resolved_mean=float(sc[0]),
                resolved_std=float(sc[1]),
                unknown_mean=float(sc[2]),
                unknown_std=float(sc[3]),
                tau_unknown=float(sc[4]),
            )


@dataclass
class ThreeBandGate:
    """Domain-blind 3-Band Epistemic Phase-Plane Gate (`(z_unans, z_hop)`):
      - `DIRECT_COMMIT`  (`z_unans < tau_abstain` and `z_hop < tau_explore`)
      - `BRIDGE_EXPLORE` (`z_unans < tau_abstain` and `z_hop >= tau_explore`)
      - `GUARDED_ABSTAIN`(`z_unans >= tau_abstain`)
    Enforces `u_explore @ w_unans == 0` via `project_off(w_hop, w_unans)` so Band-2 exploration never triggers Band-3 abstention.
    """

    w_unans: np.ndarray
    w_hop: np.ndarray
    u_explore: np.ndarray
    unans_mean: float
    unans_std: float
    hop_mean: float
    hop_std: float
    tau_abstain: float = 0.35
    tau_explore: float = 0.0

    @classmethod
    def fit(
        cls,
        H_direct: np.ndarray,
        H_multihop: np.ndarray,
        H_unstated: np.ndarray,
        *,
        shrinkage: float = 0.25,
        tau_abstain: float = 0.35,
        tau_explore: float = 0.0,
    ) -> "ThreeBandGate":
        Hd = np.atleast_2d(np.asarray(H_direct, dtype=np.float64))
        Hm = np.atleast_2d(np.asarray(H_multihop, dtype=np.float64))
        Hu = np.atleast_2d(np.asarray(H_unstated, dtype=np.float64))
        H_ans = np.vstack([Hd, Hm])

        w_un = shrunk_lda_axis(H_ans, Hu, shrinkage=shrinkage)
        w_hp = shrunk_lda_axis(Hd, Hm, shrinkage=shrinkage)
        proj_ex = project_off(w_hp, w_un[None, :])
        u_ex = unit_vec(proj_ex) if float(np.linalg.norm(proj_ex)) > 1e-8 else w_hp.copy()

        p_ans = H_ans @ w_un
        p_un = Hu @ w_un
        un_mu = 0.5 * float(p_ans.mean() + p_un.mean())
        un_gap = 0.5 * max(float(p_un.mean() - p_ans.mean()), 0.0)
        un_sd = max(un_gap, float(np.sqrt(0.5 * (p_ans.var() + p_un.var()))), 1e-6)

        p_d = Hd @ w_hp
        p_m = Hm @ w_hp
        hp_mu = 0.5 * float(p_d.mean() + p_m.mean())
        hp_gap = 0.5 * max(float(p_m.mean() - p_d.mean()), 0.0)
        hp_sd = max(hp_gap, float(np.sqrt(0.5 * (p_d.var() + p_m.var()))), 1e-6)

        return cls(
            w_unans=w_un.astype(np.float32),
            w_hop=w_hp.astype(np.float32),
            u_explore=u_ex.astype(np.float32),
            unans_mean=un_mu,
            unans_std=un_sd,
            hop_mean=hp_mu,
            hop_std=hp_sd,
            tau_abstain=float(tau_abstain),
            tau_explore=float(tau_explore),
        )

    def score(self, h_state: np.ndarray) -> Tuple[float, float]:
        h = np.asarray(h_state, dtype=np.float64).reshape(-1)
        z_un = float((h @ self.w_unans.astype(np.float64) - self.unans_mean) / max(self.unans_std, 1e-8))
        z_hp = float((h @ self.w_hop.astype(np.float64) - self.hop_mean) / max(self.hop_std, 1e-8))
        return z_un, z_hp

    def route(self, h_state: np.ndarray) -> Tuple[EpistemicRoute, float, float]:
        z_un, z_hp = self.score(h_state)
        if z_un >= self.tau_abstain:
            return EpistemicRoute.GUARDED_ABSTAIN, z_un, z_hp
        if z_hp >= self.tau_explore:
            return EpistemicRoute.BRIDGE_EXPLORE, z_un, z_hp
        return EpistemicRoute.DIRECT_COMMIT, z_un, z_hp

    def recalibrate_offset(
        self,
        H_present: np.ndarray,
        H_absent: np.ndarray,
        *,
        margin_bias: float = 0.0,
        explore_bias: float = 0.0,
    ) -> "ThreeBandGate":
        """Cancel 1D corpus-length/style offset on `tau_abstain` and `tau_explore` using unlabeled anchors.

        Preserves the geometric directions `(w_unans, w_hop, u_explore)` identically and updates:
          - `tau_abstain`: midpoint between `z_unans(H_present)` and `z_unans(H_absent)` (+ `margin_bias`)
          - `tau_explore`: anchored above 1-hop `z_hop(H_present)` (+ `explore_bias`) so corpus shift doesn't
            falsely short-circuit multi-hop queries into `DIRECT_COMMIT`.
        """
        Hp = np.atleast_2d(np.asarray(H_present, dtype=np.float64))
        Ha = np.atleast_2d(np.asarray(H_absent, dtype=np.float64))
        sp = np.array([self.score(h) for h in Hp], dtype=np.float64)
        sa = np.array([self.score(h) for h in Ha], dtype=np.float64)
        zp_un, zp_hp = sp[:, 0], sp[:, 1]
        za_un, za_hp = sa[:, 0], sa[:, 1]

        new_tau_abs = 0.5 * (float(zp_un.mean()) + float(za_un.mean())) + float(margin_bias)
        new_tau_exp = float(zp_hp.mean()) + float(explore_bias)
        return ThreeBandGate(
            w_unans=self.w_unans.copy(),
            w_hop=self.w_hop.copy(),
            u_explore=self.u_explore.copy(),
            unans_mean=self.unans_mean,
            unans_std=self.unans_std,
            hop_mean=self.hop_mean,
            hop_std=self.hop_std,
            tau_abstain=new_tau_abs,
            tau_explore=new_tau_exp,
        )

    def save_npz(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            w_unans=self.w_unans,
            w_hop=self.w_hop,
            u_explore=self.u_explore,
            scalars=np.array(
                [self.unans_mean, self.unans_std, self.hop_mean, self.hop_std, self.tau_abstain, self.tau_explore],
                dtype=np.float64,
            ),
        )

    @classmethod
    def load_npz(cls, path: Path | str) -> "ThreeBandGate":
        with np.load(Path(path), allow_pickle=False) as d:
            sc = d["scalars"].astype(np.float64).tolist()
            return cls(
                w_unans=d["w_unans"].astype(np.float32),
                w_hop=d["w_hop"].astype(np.float32),
                u_explore=d["u_explore"].astype(np.float32),
                unans_mean=float(sc[0]),
                unans_std=float(sc[1]),
                hop_mean=float(sc[2]),
                hop_std=float(sc[3]),
                tau_abstain=float(sc[4]),
                tau_explore=float(sc[5]),
            )


@dataclass
class FamiliarityAxis:
    """Per-token & per-span parametric familiarity axis (`f_t = <h_t, w_fam> - center`).

    Positive scores indicate parametrically familiar language/facts; negative dips localize unfamiliar,
    corpus-specific spans (entities, identifiers, or lowercase motifs) directly from hidden states
    without regexes or stopword lists. Early layers (e.g. `layer_index=3`) preserve token-localized
    familiarity; deeper layers measure global passage familiarity.
    """

    w_fam: np.ndarray          # (D,) unit vector (`+` = familiar, `-` = unfamiliar)
    center: float              # midpoint between familiar and unfamiliar calibration centroids
    layer_index: int = 3       # recommended early residual layer for per-token localization
    familiar_mean: float = 0.0
    unfamiliar_mean: float = 0.0

    @classmethod
    def fit(
        cls,
        H_familiar: np.ndarray,
        H_unfamiliar: np.ndarray,
        *,
        layer_index: int = 3,
        shrinkage: float = 0.25,
    ) -> "FamiliarityAxis":
        Hf = np.atleast_2d(np.asarray(H_familiar, dtype=np.float64))
        Hu = np.atleast_2d(np.asarray(H_unfamiliar, dtype=np.float64))
        # `shrunk_lda_axis(X_neg, X_pos)` -> `+` = familiar, `-` = unfamiliar
        w = shrunk_lda_axis(Hu, Hf, shrinkage=shrinkage)
        pf = Hf @ w
        pu = Hu @ w
        f_mu = float(pf.mean())
        u_mu = float(pu.mean())
        return cls(
            w_fam=w.astype(np.float32),
            center=0.5 * (f_mu + u_mu),
            layer_index=int(layer_index),
            familiar_mean=f_mu,
            unfamiliar_mean=u_mu,
        )

    def score(self, H: np.ndarray) -> np.ndarray | float:
        """Project 1D `(D,)` or 2D `(T, D)` hidden states onto `w_fam` (`+` familiar, `-` unfamiliar)."""
        arr = np.asarray(H, dtype=np.float64)
        proj = arr @ self.w_fam.astype(np.float64) - float(self.center)
        return float(proj) if arr.ndim == 1 else proj.astype(np.float32)

    def rank_unfamiliar_terms(
        self,
        token_texts: Sequence[str],
        H_tokens: np.ndarray,
        *,
        exclude_terms: Optional[Set[str]] = None,
        top_k: Optional[int] = 8,
        z_threshold: Optional[float] = None,
        max_terms: int = 16,
        min_term_len: int = 3,
    ) -> List[Tuple[str, float]]:
        """Aggregate subword token scores into words and return the most unfamiliar `(term, f_score)` pairs.

        When `z_threshold` is set (e.g. `-1.0`), adapts the count automatically to the passage by keeping only
        words whose familiarity z-score is `<= z_threshold` (capped at `max_terms`, with a minimum fallback of 2).
        """
        scores = np.asarray(self.score(H_tokens), dtype=np.float64).reshape(-1)
        n = min(len(token_texts), int(scores.shape[0]))
        excl = {t.lower() for t in (exclude_terms or set())}

        words: List[Tuple[str, float]] = []
        cur_w = ""
        cur_s: List[float] = []
        for idx in range(n):
            tok = str(token_texts[idx])
            if idx == 0 and tok in ("<|startoftext|>", "<s>", "<bos>", "<|begin_of_text|>"):
                continue
            is_new = (
                (not cur_w)
                or tok.startswith(" ")
                or tok.startswith("\n")
                or tok.startswith("\t")
                or (tok in ("(", ")", "[", "]", "{", "}", ":", ",", ".", "=", ";", "\n"))
            )
            if is_new and cur_w:
                words.append((cur_w.strip(), float(np.mean(cur_s))))
                cur_w, cur_s = "", []
            cur_w += tok
            cur_s.append(float(scores[idx]))
        if cur_w.strip():
            words.append((cur_w.strip(), float(np.mean(cur_s))))

        best_by_term: Dict[str, float] = {}
        for raw_w, sc in words:
            clean = re.sub(r"[^A-Za-z0-9_]", "", raw_w).lower()
            if len(clean) < int(min_term_len) or clean in excl:
                continue
            if clean not in best_by_term or sc < best_by_term[clean]:
                best_by_term[clean] = float(sc)

        ranked = sorted(best_by_term.items(), key=lambda kv: (kv[1], kv[0]))
        if z_threshold is not None and ranked:
            vals = np.array([sc for _, sc in ranked], dtype=np.float64)
            mu = float(vals.mean())
            sd = max(float(vals.std()), 1e-6)
            filtered = [(t, sc) for t, sc in ranked if (sc - mu) / sd <= float(z_threshold)]
            if len(filtered) < 2:
                filtered = ranked[: min(2, len(ranked))]
            return filtered[: max(int(max_terms), 1)]
        k_lim = max(int(top_k), 0) if top_k is not None else len(ranked)
        return ranked[:k_lim]

    def rank_bridge_terms(
        self,
        ctx_token_texts: Sequence[str],
        H_ctx_fam: np.ndarray,
        H_ctx_deep: np.ndarray,
        H_query_deep: np.ndarray,
        *,
        exclude_terms: Optional[Set[str]] = None,
        top_k: int = 8,
        min_term_len: int = 3,
        query_align_weight: float = 0.75,
    ) -> List[Tuple[str, float]]:
        """Combine early-layer unfamiliarity (`-f_t`) with deep-layer query alignment (`cos(h_t, h_q)`).

        Captures BOTH unfamiliar corpus-specific entities/motifs (via `-f_t`) AND parametrically familiar bridge
        entities that strongly align with the causal question representation (via `cos(h_t, h_q)`).
        Returns `(term, bridge_salience)` sorted descending (highest bridge priority first; negated score
        for compatibility with unfamiliarity-descending APIs is NOT used — positive = higher priority).
        """
        f_scores = np.asarray(self.score(H_ctx_fam), dtype=np.float64).reshape(-1)
        H_c = np.asarray(H_ctx_deep, dtype=np.float64)
        H_q = np.atleast_2d(np.asarray(H_query_deep, dtype=np.float64))
        n = min(len(ctx_token_texts), int(f_scores.shape[0]), int(H_c.shape[0]))
        if n == 0:
            return []

        q_vec = H_q.mean(axis=0)
        q_nrm = max(float(np.linalg.norm(q_vec)), 1e-8)
        c_nrm = np.maximum(np.linalg.norm(H_c[:n], axis=1), 1e-8)
        q_cos = (H_c[:n] @ q_vec) / (c_nrm * q_nrm)

        # Standardize both channels within the passage so neither scale dominates
        unfam = -f_scores[:n]
        unfam_z = (unfam - float(unfam.mean())) / max(float(unfam.std()), 1e-6)
        qcos_z = (q_cos - float(q_cos.mean())) / max(float(q_cos.std()), 1e-6)
        combined = unfam_z + float(query_align_weight) * qcos_z

        excl = {t.lower() for t in (exclude_terms or set())}
        words: List[Tuple[str, float]] = []
        cur_w = ""
        cur_s: List[float] = []
        for idx in range(n):
            tok = str(ctx_token_texts[idx])
            if idx == 0 and tok in ("<|startoftext|>", "<s>", "<bos>", "<|begin_of_text|>"):
                continue
            is_new = (
                (not cur_w)
                or tok.startswith(" ")
                or tok.startswith("\n")
                or tok.startswith("\t")
                or (tok in ("(", ")", "[", "]", "{", "}", ":", ",", ".", "=", ";", "\n"))
            )
            if is_new and cur_w:
                words.append((cur_w.strip(), float(np.mean(cur_s))))
                cur_w, cur_s = "", []
            cur_w += tok
            cur_s.append(float(combined[idx]))
        if cur_w.strip():
            words.append((cur_w.strip(), float(np.mean(cur_s))))

        best_by_term: Dict[str, float] = {}
        for raw_w, sc in words:
            clean = re.sub(r"[^A-Za-z0-9_]", "", raw_w).lower()
            if len(clean) < int(min_term_len) or clean in excl:
                continue
            if clean not in best_by_term or sc > best_by_term[clean]:
                best_by_term[clean] = float(sc)

        ranked = sorted(best_by_term.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[: max(int(top_k), 0)]

    def save_npz(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            w_fam=self.w_fam,
            scalars=np.array(
                [self.center, float(self.layer_index), self.familiar_mean, self.unfamiliar_mean],
                dtype=np.float64,
            ),
        )

    @classmethod
    def load_npz(cls, path: Path | str) -> "FamiliarityAxis":
        with np.load(Path(path), allow_pickle=False) as d:
            sc = d["scalars"].astype(np.float64).tolist()
            return cls(
                w_fam=d["w_fam"].astype(np.float32),
                center=float(sc[0]),
                layer_index=int(round(sc[1])),
                familiar_mean=float(sc[2]),
                unfamiliar_mean=float(sc[3]),
            )


@dataclass
class BridgeProbe:
    """Trained `8 KB` linear bridge-token probe (`s_t = <h_t, w_bridge> + bias`) at layer `~2/3 L`.

    Fits in ~20 ms in pure NumPy from `(positive_bridge_token_states, negative_token_states)` via
    class-balanced ridge regression — zero LLM weight fine-tuning. Shares the exact residual-stream
    layer (`~2/3 L`) with `ThreeBandGate`, enabling single-pass detection of *when* to hop (`h_T`)
    and *what* exact span to hop on (`h_t`, both unfamiliar and parametrically familiar bridges).
    """

    w_bridge: np.ndarray   # (D,) unit vector (`+` = bridge span to next hop, `-` = non-bridge token)
    bias: float = 0.0
    layer_index: int = 16

    @classmethod
    def fit(
        cls,
        X_pos: np.ndarray,
        X_neg: np.ndarray,
        *,
        layer_index: int = 16,
        ridge_lambda: float = 25.0,
    ) -> "BridgeProbe":
        Xp = np.atleast_2d(np.asarray(X_pos, dtype=np.float64))
        Xn = np.atleast_2d(np.asarray(X_neg, dtype=np.float64))
        n_pos, n_neg = Xp.shape[0], Xn.shape[0]
        X = np.vstack([Xp, Xn])
        y = np.concatenate([np.ones(n_pos), -np.ones(n_neg)])
        w_s = np.concatenate([np.full(n_pos, 0.5 / max(n_pos, 1)), np.full(n_neg, 0.5 / max(n_neg, 1))])
        mu = (w_s[:, None] * X).sum(axis=0)
        Xc = X - mu
        sqw = np.sqrt(w_s)
        Xw = Xc * sqw[:, None]
        yw = y * sqw
        n_tot, d_dim = Xw.shape
        reg = float(ridge_lambda) / max(n_pos + n_neg, 1)
        if d_dim > n_tot:
            w = Xw.T @ np.linalg.solve(Xw @ Xw.T + reg * np.eye(n_tot, dtype=np.float64), yw)
        else:
            A = Xw.T @ Xw + reg * np.eye(d_dim, dtype=np.float64)
            w = np.linalg.solve(A, Xw.T @ yw)
        nrm = max(float(np.linalg.norm(w)), 1e-12)
        w_unit = (w / nrm).astype(np.float32)
        bias = -float(mu @ w_unit.astype(np.float64))
        return cls(w_bridge=w_unit, bias=bias, layer_index=int(layer_index))

    def score(self, H: np.ndarray) -> np.ndarray | float:
        arr = np.asarray(H, dtype=np.float64)
        proj = arr @ self.w_bridge.astype(np.float64) + float(self.bias)
        return float(proj) if arr.ndim == 1 else proj.astype(np.float32)

    def rank_bridge_terms(
        self,
        ctx_token_texts: Sequence[str],
        H_ctx: np.ndarray,
        *,
        exclude_terms: Optional[Set[str]] = None,
        top_k: Optional[int] = 10,
        z_threshold: Optional[float] = None,
        max_terms: int = 14,
        min_term_len: int = 3,
    ) -> List[Tuple[str, float]]:
        """Aggregate subword token scores into words and return highest-scoring bridge `(term, score)` pairs."""
        scores = np.asarray(self.score(H_ctx), dtype=np.float64).reshape(-1)
        n = min(len(ctx_token_texts), int(scores.shape[0]))
        excl = {t.lower() for t in (exclude_terms or set())}

        words: List[Tuple[str, float]] = []
        cur_w = ""
        cur_s: List[float] = []
        for idx in range(n):
            tok = str(ctx_token_texts[idx])
            if idx == 0 and tok in ("<|startoftext|>", "<s>", "<bos>", "<|begin_of_text|>"):
                continue
            is_new = (
                (not cur_w)
                or tok.startswith(" ")
                or tok.startswith("\n")
                or tok.startswith("\t")
                or (tok in ("(", ")", "[", "]", "{", "}", ":", ",", ".", "=", ";", "\n"))
            )
            if is_new and cur_w:
                words.append((cur_w.strip(), float(np.mean(cur_s))))
                cur_w, cur_s = "", []
            cur_w += tok
            cur_s.append(float(scores[idx]))
        if cur_w.strip():
            words.append((cur_w.strip(), float(np.mean(cur_s))))

        best_by_term: Dict[str, float] = {}
        for raw_w, sc in words:
            clean = re.sub(r"[^A-Za-z0-9_]", "", raw_w).lower()
            if len(clean) < int(min_term_len) or clean in excl:
                continue
            if clean not in best_by_term or sc > best_by_term[clean]:
                best_by_term[clean] = float(sc)

        ranked = sorted(best_by_term.items(), key=lambda kv: (-kv[1], kv[0]))
        if z_threshold is not None and ranked:
            vals = np.array([sc for _, sc in ranked], dtype=np.float64)
            mu = float(vals.mean())
            sd = max(float(vals.std()), 1e-6)
            filtered = [(t, sc) for t, sc in ranked if (sc - mu) / sd >= float(z_threshold)]
            if len(filtered) < 2:
                filtered = ranked[: min(2, len(ranked))]
            return filtered[: max(int(max_terms), 1)]
        k_lim = max(int(top_k), 0) if top_k is not None else len(ranked)
        return ranked[:k_lim]

    def save_npz(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            w_bridge=self.w_bridge,
            scalars=np.array([self.bias, float(self.layer_index)], dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path | str) -> "BridgeProbe":
        with np.load(Path(path), allow_pickle=False) as d:
            sc = d["scalars"].astype(np.float64).tolist()
            return cls(
                w_bridge=d["w_bridge"].astype(np.float32),
                bias=float(sc[0]),
                layer_index=int(round(sc[1])),
            )
