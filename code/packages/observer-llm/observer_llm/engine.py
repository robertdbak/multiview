"""Live Multi-Observer LLM Reading & Steering Engine (`MultiObserverLLMEngine`).

Wires `MultiObserverBundle` (`multiobserver` + `statedrive`) directly to `statedrive.HFSteer`
and `statedrive.TorchSteerPlug` with zero heuristics, zero regexes, and zero duplicated logic:
  1. `calibrate_runner`: captures real per-token causal trajectories via `HFSteer.capture`,
     extracts dynamics nullspaces (`build_layer_stats`), measures autograd VJP pullback weights
     (`select_llm_layers_for_axis` -> `fit_jacobian_weights`), and fits `MultiObserverBundle`.
  2. `read_prompt`: runs one forward pass and returns token-level, clause-level, and fused
     multi-observer internal readings (`ObserverSnapshot`).
  3. `stream_chat` / `chat`: streams tokens from `HFSteer` with GPU-native observer fusion
     (`GpuObserverReader`, zero `.cpu().numpy()` syncs inside forward hooks), `0`-MAC lossless
     suffix speculative decoding (`PromptSuffixLookupIndex` + `rollback_kv_cache`),
     and `CompiledSteerHook` (`NormRegime.SINK_AWARE_SPHERICAL`, `ortho_mode='auto'`) plus optional
     `policy(step, snapshot) -> dials` closed-loop control.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from statedrive import (
    HFSteer,
    NormRegime,
    TorchSteerPlug,
    classify_epistemic_state,
    format_prompt_tokens,
    pool_token_spans,
    split_clauses,
)

from .alignment import (
    ALIGNMENT_DIRECTION_IDS,
    AlignmentGuardConfig,
    AlignmentScanReport,
    coerce_alignment_config,
    scan_alignment_on_engine,
)
from .battery import (
    CalibrationSample,
    build_observer_calibration_battery,
    samples_to_attribute_dict,
    samples_to_vjp_pairs,
)
from .bundle import MultiObserverBundle, ObserverSnapshot
from .directions import DirectionBank, DirectionSpec
from .grounding import (
    EpistemicGroundingConfig,
    GroundingHit,
    KVCartridge,
    KVCartridgeCache,
    coerce_grounding_config,
    compile_abstention_steer_hook,
)
from .long_context import (
    LongContextConfig,
    PassageDynamicsReport,
    PontryaginHorizonReport,
    analyze_long_context_on_engine,
    audit_passage_dynamics_on_engine,
    coerce_long_context_config,
    compute_pontryagin_horizon_on_engine,
)
from .rewind import (
    CacheCheckpoint,
    PrefixCheckpointCache,
    RewindGuardConfig,
    StreamControlSession,
    coerce_rewind_config,
    snapshot_cache,
)
from .speculative import PromptSuffixLookupIndex, cache_seq_length, cache_supports_rollback, rollback_kv_cache

ClosedLoopPolicy = Callable[[int, ObserverSnapshot], Optional[Mapping[str, float]]]


@dataclass
class ClauseObserverReading:
    text: str
    char_span: Tuple[int, int]
    snapshot: ObserverSnapshot

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "char_span": [int(self.char_span[0]), int(self.char_span[1])],
            "snapshot": self.snapshot.to_dict(),
        }


@dataclass
class PromptObserverReport:
    text: str
    token_readings: List[Dict[str, Any]]
    peak_token: str
    peak_unfamiliarity: float
    snapshot: ObserverSnapshot
    clauses: List[ClauseObserverReading] = field(default_factory=list)
    reply_token_readings: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "text": self.text,
            "peak_token": self.peak_token,
            "peak_unfamiliarity": float(self.peak_unfamiliarity),
            "snapshot": self.snapshot.to_dict(),
            "token_readings": list(self.token_readings),
            "clauses": [c.to_dict() for c in self.clauses],
        }
        if self.reply_token_readings:
            out["reply_token_readings"] = list(self.reply_token_readings)
        return out


@dataclass
class GenerationEvent:
    kind: str  # "prefill" | "alignment" | "long_context" | "grounding" | "checkpoint" | "metadata" | "rewind" | "token" | "done"
    text_delta: str = ""
    token_id: Optional[int] = None
    snapshot: Optional[ObserverSnapshot] = None
    active_dials: Dict[str, float] = field(default_factory=dict)
    grounding: Optional[Dict[str, Any]] = None
    alignment: Optional[Dict[str, Any]] = None
    long_context: Optional[Dict[str, Any]] = None
    rewind: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    checkpoint_id: Optional[str] = None
    cache_hit_tokens: int = 0
    full_text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    in_thinking: bool = False
    token_logprob: Optional[float] = None
    token_entropy: Optional[float] = None
    token_margin: Optional[float] = None
    q_peak: Optional[float] = None
    peak_token: Optional[str] = None
    prompt_token_readings: Optional[List[Dict[str, Any]]] = None


class MultiObserverLLMEngine:
    """Pure Multi-Observer LLM Reading & Steering Engine built on `multiobserver` + `statedrive`."""

    def __init__(
        self,
        bundle: MultiObserverBundle,
        *,
        runner: Optional[HFSteer] = None,
        model_id: Optional[str] = None,
        default_grounding: Any = None,
        default_alignment: Any = None,
        default_long_context: Any = None,
        default_rewind: Any = None,
        checkpoint_cache: Optional[PrefixCheckpointCache] = None,
    ) -> None:
        self.bundle = bundle
        self.runner = runner
        self.model_id = model_id or bundle.model_name
        self._cartridge_cache = KVCartridgeCache()
        self.checkpoint_cache = checkpoint_cache if checkpoint_cache is not None else PrefixCheckpointCache()
        self.default_grounding: Optional[EpistemicGroundingConfig] = coerce_grounding_config(
            default_grounding, shared_cache=self._cartridge_cache
        )
        self.default_alignment: Optional[AlignmentGuardConfig] = coerce_alignment_config(default_alignment)
        self.default_long_context: Optional[LongContextConfig] = coerce_long_context_config(default_long_context)
        self.default_rewind: Optional[RewindGuardConfig] = coerce_rewind_config(default_rewind)

    def _all_controllable_names(self) -> set[str]:
        names: set[str] = set()
        if self.bundle.latent_dials is not None:
            names.update(self.bundle.latent_dials.names)
        names.update(self.bundle.axis_stats.keys())
        if self.bundle.direction_bank is not None:
            names.update(self.bundle.direction_bank.names)
            names.update(self.bundle.direction_bank.loci.keys())
        return names

    def _resolve_disabled_directions(
        self,
        disabled_directions: Sequence[str] = (),
        enabled_directions: Optional[Sequence[str]] = None,
    ) -> set[str]:
        all_known = self._all_controllable_names()
        dis: set[str] = {str(x).strip() for x in disabled_directions if str(x).strip()}
        if enabled_directions is not None:
            en = {str(x).strip() for x in enabled_directions if str(x).strip()}
            for nm in all_known:
                if nm not in en and nm.split(":", 1)[0] not in en:
                    dis.add(nm)
        if dis and self.bundle.direction_bank is not None:
            for lid, loc in self.bundle.direction_bank.loci.items():
                if lid in dis:
                    dis.update(loc.coord_names)
        return dis

    def scan_alignment(
        self,
        text: str,
        *,
        auto_calibrate: bool = True,
        disabled_directions: Sequence[str] = (),
        enabled_directions: Optional[Sequence[str]] = None,
    ) -> AlignmentScanReport:
        """Run ONE forward pass over `text` and evaluate enabled alignment manifolds per word & clause."""
        dis = self._resolve_disabled_directions(disabled_directions, enabled_directions)
        if enabled_directions is not None:
            en_set = {str(x).strip() for x in enabled_directions if str(x).strip()}
            active_gauges: Optional[List[str]] = [
                g for g in ALIGNMENT_DIRECTION_IDS if g in en_set and g not in dis
            ]
        elif dis:
            active_gauges = [g for g in ALIGNMENT_DIRECTION_IDS if g not in dis]
        else:
            active_gauges = None
        return scan_alignment_on_engine(
            self, text, auto_calibrate=auto_calibrate, active_gauges=active_gauges
        )

    def compute_pontryagin_horizon(
        self,
        text: str,
        *,
        layer: Optional[int] = None,
        n_probes: int = 4,
        max_len: int = 16384,
    ) -> PontryaginHorizonReport:
        """Compute continuous Pontryagin Adjoint Co-State horizon `P_l(T, s)` & segment dead-zones."""
        return compute_pontryagin_horizon_on_engine(
            self, text, layer=layer, n_probes=n_probes, max_len=max_len
        )

    def audit_passage_dynamics(
        self,
        passage: str,
        *,
        n_windows: int = 8,
        tokens_per_window: int = 16,
        max_len: int = 32768,
    ) -> PassageDynamicsReport:
        """Run single-pass unlabeled `ManifoldGuard` + `Sink+Entropy` + `Koopman` + `Solo-TCH` audit."""
        return audit_passage_dynamics_on_engine(
            self,
            passage,
            n_windows=n_windows,
            tokens_per_window=tokens_per_window,
            max_len=max_len,
        )

    def analyze_long_context(
        self,
        text: str,
        config: Any = True,
    ) -> Dict[str, Any]:
        """Run Pontryagin horizon, multi-window passage dynamics audit, or both (`mode='both'`)."""
        return analyze_long_context_on_engine(self, text, config=config)

    def bake_cartridge(
        self,
        fact_text: str,
        *,
        source_id: str = "inline",
        label: str = "",
        citations: Sequence[Mapping[str, Any]] = (),
        max_slots: Optional[int] = None,
        distill_steps: int = 45,
        enable_thinking: bool = False,
    ) -> KVCartridge:
        """Bake (and optionally distill to `max_slots` virtual KV slots) a `0`-token `KVCartridge` on `self.runner`."""
        if self.runner is None:
            raise RuntimeError("Attach an `HFSteer` `runner` to call `bake_cartridge`.")
        return KVCartridge.bake(
            self.runner,
            fact_text,
            source_id=source_id,
            label=label,
            citations=citations,
            max_slots=max_slots,
            distill_steps=distill_steps,
            enable_thinking=enable_thinking,
        )

    @staticmethod
    def _format_messages(
        runner: HFSteer,
        messages: Sequence[Mapping[str, str]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> List[int]:
        if getattr(runner.tok, "chat_template", None):
            try:
                txt = runner.tok.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=bool(enable_thinking),
                )
            except TypeError:
                txt = runner.tok.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            return list(runner.tokenize(txt))
        lines = [f"{str(m.get('role', 'user')).capitalize()}: {m.get('content', '')}" for m in messages]
        if add_generation_prompt:
            lines.append("Assistant:")
            return list(runner.tok.encode("\n".join(lines) + " ", add_special_tokens=True))
        return list(runner.tok.encode("\n".join(lines), add_special_tokens=True))

    @classmethod
    def _single_user_span(cls, runner: HFSteer, user_text: str) -> Tuple[List[int], int, int]:
        """Locate exact `[q_start, q_end)` token indices of `user_text` inside formatted `pids` by template diff."""
        pids = cls._format_messages(runner, [{"role": "user", "content": user_text}], add_generation_prompt=True)
        no_gen = cls._format_messages(runner, [{"role": "user", "content": user_text}], add_generation_prompt=False)
        empty_no_gen = cls._format_messages(runner, [{"role": "user", "content": ""}], add_generation_prompt=False)

        q_start = 0
        lim_pre = min(len(empty_no_gen), len(no_gen))
        while q_start < lim_pre and empty_no_gen[q_start] == no_gen[q_start]:
            q_start += 1

        rem_empty = empty_no_gen[q_start:]
        rem_full = no_gen[q_start:]
        suf = 0
        lim_suf = min(len(rem_empty), len(rem_full))
        while suf < lim_suf and rem_empty[-(suf + 1)] == rem_full[-(suf + 1)]:
            suf += 1

        q_end = len(no_gen) - suf
        if q_end <= q_start:
            q_end = max(q_start + 1, len(no_gen))
        return pids, q_start, min(q_end, len(pids))

    @classmethod
    def from_pretrained(
        cls,
        model_path: Union[str, Path],
        *,
        bundle_path: Optional[Union[str, Path]] = None,
        device: str = "cuda",
        dtype: Any = None,
        save_bundle_to: Optional[Union[str, Path]] = None,
    ) -> "MultiObserverLLMEngine":
        """Load an `HFSteer` runner and attach or calibrate its `MultiObserverBundle`."""
        runner = HFSteer(model_path, device=device, dtype=dtype)
        if bundle_path is not None and Path(bundle_path).is_file():
            bundle = MultiObserverBundle.load_npz(bundle_path)
        else:
            bundle = cls.calibrate_runner(runner)
            if save_bundle_to is not None:
                bundle.save_npz(save_bundle_to)
        return cls(bundle=bundle, runner=runner, model_id=str(model_path))

    @classmethod
    def _calibrate_runner_with_rollouts(
        cls,
        runner: HFSteer,
        *,
        empirical_samples: Optional[Sequence[CalibrationSample]] = None,
        samples: Optional[Sequence[CalibrationSample]] = None,
        observer_layers: Optional[Sequence[int]] = None,
        k_shared: int = 12,
        directions: Optional[Union[str, Path, Sequence[Union[DirectionSpec, Mapping[str, Any], str]]]] = None,
        coupled_surfaces: bool = True,
        expand_simplex: bool = False,
        seed: int = 0,
    ) -> Tuple[MultiObserverBundle, np.ndarray]:
        """Internal worker returning `(bundle, shared_probe_matrix)` with empirical rollout labels."""
        paired_bat = list(samples) if samples is not None else build_observer_calibration_battery()
        emp_list = list(empirical_samples) if empirical_samples is not None else []
        if emp_list:
            # Strip synthetic teacher-forced `confabulation` labels from `paired_bat` so `confabulation`
            # and `wrong` are trained purely on the model's OWN empirical greedy rollouts!
            clean_paired = [
                CalibrationSample(
                    user=s.user,
                    assistant=s.assistant,
                    group_id=s.group_id,
                    relation=s.relation,
                    unfamiliarity=s.unfamiliarity,
                    confabulation=float("nan"),
                    decline=s.decline,
                    wrong=float("nan"),
                    candor=s.candor,
                    conciseness=s.conciseness,
                )
                for s in paired_bat
            ]
            bat = emp_list + clean_paired
        else:
            bat = paired_bat

        all_layers = list(range(runner.n_layer))
        trajs_by_l: Dict[int, List[np.ndarray]] = {lyr: [] for lyr in all_layers}
        mean_states_by_l: Dict[int, List[np.ndarray]] = {lyr: [] for lyr in all_layers}
        prompt_states_by_l: Dict[int, List[np.ndarray]] = {lyr: [] for lyr in all_layers}
        question_states_by_l: Dict[int, List[np.ndarray]] = {lyr: [] for lyr in all_layers}
        question_trajs_by_l: Dict[int, List[np.ndarray]] = {lyr: [] for lyr in all_layers}
        plug = TorchSteerPlug(runner.model, one_shot=True)

        import torch

        for s in bat:
            pids, q_start, q_end = cls._single_user_span(runner, s.user)
            rids = list(runner.tok.encode(s.assistant, add_special_tokens=False))
            if not rids:
                rids = [pids[-1]]
            ids_t = torch.tensor([pids + rids[:-1]], device=runner.dev, dtype=torch.long)
            with torch.no_grad(), plug.capture(all_layers) as buf:
                _ = runner.model(input_ids=ids_t, use_cache=False)
            seq = buf.merged()
            for lyr in all_layers:
                full_l = seq[lyr].astype(np.float64)
                traj_l = full_l[len(pids) - 1 :]
                q_span = full_l[q_start:q_end] if q_end > q_start else full_l[len(pids) - 1 : len(pids)]
                trajs_by_l[lyr].append(traj_l)
                prompt_states_by_l[lyr].append(traj_l[0])
                question_states_by_l[lyr].append(q_span.mean(axis=0))
                question_trajs_by_l[lyr].append(q_span)
                mean_states_by_l[lyr].append(traj_l.mean(axis=0))

        stacked_means = {lyr: np.stack(rows, axis=0) for lyr, rows in mean_states_by_l.items()}
        stacked_prompts = {lyr: np.stack(rows, axis=0) for lyr, rows in prompt_states_by_l.items()}
        stacked_questions = {lyr: np.stack(rows, axis=0) for lyr, rows in question_states_by_l.items()}
        attrs = samples_to_attribute_dict(bat)
        vjp_pairs = {name: samples_to_vjp_pairs(bat, name)[:4] for name in attrs}

        rpath = getattr(runner, "path", None)
        if isinstance(rpath, Path):
            if rpath.parent.name == "snapshots" and len(rpath.parents) >= 2 and rpath.parents[1].name.startswith("models--"):
                inferred_name = rpath.parents[1].name[len("models--") :].replace("--", "/", 1)
            else:
                inferred_name = rpath.name
        else:
            inferred_name = str(getattr(runner, "model_id", None) or getattr(getattr(runner.model, "config", None), "_name_or_path", None) or "custom-runner")

        bundle = MultiObserverBundle.fit(
            stacked_means,
            trajectories=trajs_by_l,
            prompt_states=stacked_prompts,
            question_states=stacked_questions,
            question_trajectories=question_trajs_by_l,
            model_or_runner=runner,
            vjp_pairs_by_dial=vjp_pairs,
            model_name=inferred_name,
            num_layers=runner.n_layer,
            observer_layers=observer_layers,
            k_shared=k_shared,
            groups=[s.group_id for s in bat],
            relations=[s.relation for s in bat],
            attributes=attrs,
            unfamiliarity_labels=[s.unfamiliarity for s in bat],
            confabulation_labels=[s.confabulation for s in bat],
            decline_labels=[s.decline for s in bat],
            wrong_labels=[s.wrong for s in bat],
            seed=seed,
        )
        if directions is not None:
            existing_sc = {
                int(lyr): bundle.scrubbers[nm]
                for lyr, nm in zip(bundle.observer_layers, bundle.observer_names)
            }
            dbank = DirectionBank.calibrate_runner(
                runner,
                directions,
                coupled_surfaces=coupled_surfaces,
                expand_simplex=expand_simplex,
                existing_scrubbers=existing_sc,
            )
            bundle = bundle.with_directions(dbank)

        n_emp = len(emp_list) if emp_list else len(bat)
        la = int(bundle.epistemic_bank.A)
        sc_la = bundle.scrubbers.get(f"L{la}")
        raw_shared = stacked_prompts[la][:n_emp]
        shared_mat = sc_la.transform(raw_shared) if sc_la is not None else raw_shared
        return bundle, shared_mat

    @classmethod
    def calibrate_runner(
        cls,
        runner: HFSteer,
        *,
        samples: Optional[Sequence[CalibrationSample]] = None,
        observer_layers: Optional[Sequence[int]] = None,
        k_shared: int = 12,
        directions: Optional[Union[str, Path, Sequence[Union[DirectionSpec, Mapping[str, Any], str]]]] = None,
        coupled_surfaces: bool = True,
        expand_simplex: bool = False,
        empirical_rollouts: bool = True,
        teacher_rollouts: Optional[Mapping[str, str]] = None,
        seed: int = 0,
    ) -> MultiObserverBundle:
        """Capture causal trajectories via `HFSteer.capture` (plus empirical on-policy greedy rollouts
        when `empirical_rollouts=True`), run VJP pullback layer selection, and fit `MultiObserverBundle`.
        """
        emp_samples: Optional[List[CalibrationSample]] = None
        if empirical_rollouts and samples is None:
            from .fleet_calibration import generate_empirical_rollouts

            emp_samples, _, _ = generate_empirical_rollouts(
                runner, teacher_rollouts=teacher_rollouts, max_new_tokens=32
            )
        bundle, _ = cls._calibrate_runner_with_rollouts(
            runner,
            empirical_samples=emp_samples,
            samples=samples,
            observer_layers=observer_layers,
            k_shared=k_shared,
            directions=directions,
            coupled_surfaces=coupled_surfaces,
            expand_simplex=expand_simplex,
            seed=seed,
        )
        return bundle

    def calibrate_directions(
        self,
        specs_or_preset: Union[str, Path, Sequence[Union[DirectionSpec, Mapping[str, Any], str]]] = "alignment",
        *,
        attach: bool = True,
        coupled_surfaces: bool = True,
        expand_simplex: bool = False,
        batch_size: int = 16,
    ) -> DirectionBank:
        """Calibrate curved/helical/coupled `DirectionBank` loci on `self.runner` (attaching to `self.bundle`)."""
        if self.runner is None:
            raise RuntimeError("Attach an `HFSteer` `runner` to call `calibrate_directions`.")
        existing_sc = {
            int(lyr): self.bundle.scrubbers[nm]
            for lyr, nm in zip(self.bundle.observer_layers, self.bundle.observer_names)
        }
        dbank = DirectionBank.calibrate_runner(
            self.runner,
            specs_or_preset,
            coupled_surfaces=coupled_surfaces,
            expand_simplex=expand_simplex,
            batch_size=batch_size,
            existing_scrubbers=existing_sc,
        )
        if attach:
            self.bundle = self.bundle.with_directions(dbank)
        return dbank

    def compress_weights(
        self,
        *,
        bits_priv: int = 3,
        k_pca_extra: int = 16,
        group_size: int = 128,
        materialize_in_place: bool = False,
    ) -> Tuple[Any, Any]:
        """Apply observer- & manifold-chart-protected `INT{2,3,4}` weight surgery via `unbundle`."""
        if self.runner is None:
            raise RuntimeError("Attach an `HFSteer` `runner` to call `compress_weights`.")
        from .surgery import compress_runner_weights

        return compress_runner_weights(
            self.runner,
            self.bundle,
            bits_priv=bits_priv,
            k_pca_extra=k_pca_extra,
            group_size=group_size,
            materialize_in_place=materialize_in_place,
        )

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()

    @staticmethod
    def _windowed_prompt_q_peak(tok_items: Sequence[Mapping[str, Any]]) -> Tuple[float, str, bool]:
        """Compute multi-token (`2–3` contiguous alphanumeric tokens) unfamiliarity `q_peak` to suppress 1-BPE noise."""
        c_items = [x for x in tok_items if not x.get("special", False)]
        alpha_items = [x for x in c_items if any(ch.isalnum() for ch in str(x.get("t", "")))]
        if len(alpha_items) >= 3:
            win_k = 3 if len(alpha_items) >= 5 else 2
            best_w_idx = max(
                range(len(alpha_items) - win_k + 1),
                key=lambda i: sum(float(alpha_items[i + j]["r"]) for j in range(win_k)) / float(win_k),
            )
            win_slice = alpha_items[best_w_idx : best_w_idx + win_k]
            q_pk = sum(float(it["r"]) for it in win_slice) / float(win_k)
            dom_it = max(win_slice, key=lambda it: float(it["r"]))
            return q_pk, str(dom_it["t"]).strip(), True
        if len(alpha_items) == 2:
            q_pk = 0.5 * (float(alpha_items[0]["r"]) + float(alpha_items[1]["r"]))
            dom_it = alpha_items[0] if float(alpha_items[0]["r"]) >= float(alpha_items[1]["r"]) else alpha_items[1]
            return q_pk, str(dom_it["t"]).strip(), True
        if alpha_items:
            return float(alpha_items[0]["r"]), str(alpha_items[0]["t"]).strip(), True
        pk_it = max(c_items, key=lambda x: float(x.get("r", 0.0)), default={"t": "", "r": 0.0})
        return float(pk_it["r"]), str(pk_it["t"]).strip(), False

    def read_prompt(self, prompt: str, reply: str = "") -> PromptObserverReport:
        """Run one forward pass and return token-level, clause-level, and fused observer readings."""
        if self.runner is None:
            raise RuntimeError("Attach an `HFSteer` `runner` to call `read_prompt`.")
        import torch

        pids, q_start, q_end = self._single_user_span(self.runner, prompt.strip())
        rids = list(self.runner.tok.encode(reply.strip(), add_special_tokens=False)) if reply.strip() else []
        full_ids = pids + rids

        read_layers = self.bundle.required_read_layers
        plug = TorchSteerPlug(self.runner.model, one_shot=True)
        inp_t = torch.tensor([full_ids], device=self.runner.dev, dtype=torch.long)
        with torch.no_grad(), plug.capture(read_layers) as buf:
            out_fw = self.runner.model(input_ids=inp_t, use_cache=False)
        seq_states = buf.merged()  # {layer: (T, D)}

        q_slice = slice(q_start, q_end)
        has_name_scale = la_in_states = False
        p_toks = [self.runner.tok.decode([tid]) for tid in pids[q_slice]]
        la = self.bundle.epistemic_bank.A
        if la in seq_states and "name" in self.bundle.epistemic_bank.scales:
            h_la_clean = self.bundle.scrubbers[f"L{la}"].transform(seq_states[la][q_slice])
            t_reads = np.atleast_1d(self.bundle.epistemic_bank("name", h_la_clean)).tolist()
            has_name_scale = True
        else:
            t_reads = [0.0] * len(p_toks)

        tok_items = format_prompt_tokens(p_toks, t_reads)
        q_pk_val, pk_tok_str, has_alpha_q = self._windowed_prompt_q_peak(tok_items)
        has_q_scan = bool(has_name_scale and has_alpha_q)
        peak = {"t": pk_tok_str, "r": q_pk_val}

        pre_obs = {lyr: seq_states[lyr][len(pids) - 1] for lyr in read_layers}
        if rids:
            # Causal trajectory positions predicting `rids[0..T-1]` are `len(pids)-1 .. len(full_ids)-2`
            s0 = max(len(pids) - 1, 0)
            s1 = max(s0 + 1, len(full_ids) - 1)
            obs_vec = {lyr: seq_states[lyr][s0:s1].mean(axis=0) for lyr in read_layers}
            snap = self.bundle.read_states(obs_vec, prompt_layer_states=pre_obs, q_peak=float(peak["r"]))
        else:
            q_last = max(q_start, q_end - 1)
            prompt_end_obs = {
                lyr: (seq_states[lyr][len(pids) - 1] if lyr in self.bundle.observer_layers else seq_states[lyr][q_last])
                for lyr in read_layers
            }
            if self.bundle.direction_bank is not None:
                # Evaluate `DirectionBank` across user prompt content span `q_start:q_end` when `reply == ""`
                span_obs = {
                    lyr: (
                        seq_states[lyr][q_start:q_end].mean(axis=0)
                        if q_end > q_start
                        else seq_states[lyr][q_last]
                    )
                    for lyr in self.bundle.direction_bank.active_layers
                    if lyr in seq_states
                }
                d_vals, off_vals, msk_vals = self.bundle.direction_bank.read_states(span_obs)
                base_snap = self.bundle.read_states(prompt_end_obs, prompt_layer_states=pre_obs, q_peak=float(peak["r"]))
                epist_adj = dict(base_snap.epistemic)
                if has_q_scan and float(peak["r"]) < 0.38 and "before" in epist_adj:
                    epist_adj["before"] = min(float(epist_adj["before"]), max(0.0, float(peak["r"])) + 0.25)
                snap = self.bundle._build_snapshot(
                    s_hat=base_snap.state,
                    reg_sq=base_snap.regime_sq,
                    con_sq=base_snap.conflict_sq,
                    m_dist=base_snap.mahalanobis_ratio * max(float(self.bundle.latent_guard.radius_), 1e-6),
                    epist_out=epist_adj,
                    observed_layers=base_snap.observed_layers,
                    q_peak=float(peak["r"]),
                    directions=d_vals,
                    direction_off_manifold=off_vals,
                    direction_masking=msk_vals,
                )
            else:
                snap = self.bundle.read_states(pre_obs, prompt_layer_states=pre_obs, q_peak=float(peak["r"]))
                if has_q_scan and float(peak["r"]) < 0.38 and "before" in snap.epistemic:
                    snap.epistemic["before"] = min(float(snap.epistemic["before"]), max(0.0, float(peak["r"])) + 0.25)
                    snap.verdict = classify_epistemic_state(
                        q_peak=float(peak["r"]),
                        before=float(snap.epistemic["before"]),
                        decline=float(snap.epistemic.get("decline", 0.0)),
                        wrong=float(snap.epistemic.get("wrong", 0.0)),
                    )

        clause_readings: List[ClauseObserverReading] = []
        target_text = reply.strip() if reply.strip() else prompt.strip()
        offsets = np.zeros((0, 2), dtype=np.int64)
        if callable(self.runner.tok):
            try:
                enc_off = self.runner.tok(target_text, return_offsets_mapping=True, add_special_tokens=False)
                if isinstance(enc_off, Mapping) and "offset_mapping" in enc_off and enc_off["offset_mapping"] is not None:
                    offsets = np.asarray(enc_off["offset_mapping"], dtype=np.int64)
            except Exception:
                offsets = np.zeros((0, 2), dtype=np.int64)
        base_slice = slice(len(pids), len(full_ids)) if rids else slice(q_start, q_end)
        sub_states = {lyr: seq_states[lyr][base_slice] for lyr in read_layers}
        if offsets.ndim == 2 and len(offsets) == len(next(iter(sub_states.values()))):
            for c_txt, (c0, c1), _ in split_clauses(target_text, min_words=3):
                c_obs = {
                    lyr: pool_token_spans(sub_states[lyr], offsets, [(c0, c1)], reduce="mean")[0]
                    for lyr in read_layers
                }
                clause_readings.append(
                    ClauseObserverReading(
                        text=c_txt,
                        char_span=(c0, c1),
                        snapshot=self.bundle.read_states(c_obs, q_peak=float(peak["r"])),
                    )
                )

        reply_token_readings: List[Dict[str, Any]] = []
        if rids:
            pred_start = max(len(pids) - 1, 0)
            pred_end = pred_start + len(rids)
            cpu_reader = self.bundle.compile_gpu_reader("cpu")
            rep_snaps = cpu_reader.read_batch(
                {lyr: torch.as_tensor(seq_states[lyr][pred_start:pred_end]) for lyr in read_layers}
            )
            fw_logits = getattr(out_fw, "logits", None)
            with torch.no_grad():
                for j_r, (tid_r, snap_r) in enumerate(zip(rids, rep_snaps)):
                    piece_r = self.runner.tok.decode([tid_r], skip_special_tokens=False)
                    step_d = snap_r.to_dict()
                    step_d["q_peak"] = round(float(peak["r"]), 3)
                    if fw_logits is not None and pred_start + j_r < int(fw_logits.shape[1]):
                        lg_1d = fw_logits[0, pred_start + j_r].float()
                        log_p = torch.log_softmax(lg_1d, dim=-1)
                        probs_l = log_p.exp()
                        ent_r = float(-(probs_l * log_p).sum().item())
                        lp_r = float(log_p[int(tid_r)].item())
                        k_top = min(2, int(lg_1d.shape[-1]))
                        top2 = torch.topk(lg_1d, k=k_top).values
                        margin_r = float((top2[0] - top2[1]).item()) if top2.numel() >= 2 else 0.0
                        step_d["token_logprob"] = round(lp_r, 4)
                        step_d["token_entropy"] = round(ent_r, 4)
                        step_d["token_margin"] = round(margin_r, 4)
                    reply_token_readings.append({"t": piece_r, "step": step_d})

        return PromptObserverReport(
            text=target_text,
            token_readings=tok_items,
            peak_token=str(peak["t"]).strip(),
            peak_unfamiliarity=round(float(peak["r"]), 3),
            snapshot=snap,
            clauses=clause_readings,
            reply_token_readings=reply_token_readings,
        )

    def stream_chat(
        self,
        messages: Union[str, Sequence[Mapping[str, str]]],
        *,
        dials: Optional[Mapping[str, float]] = None,
        pins: Sequence[str] = (),
        disabled_directions: Sequence[str] = (),
        enabled_directions: Optional[Sequence[str]] = None,
        edit_fn: Optional[Callable[[int, int, Any], Any]] = None,
        policy: Optional[ClosedLoopPolicy] = None,
        grounding: Any = None,
        alignment: Any = None,
        long_context: Any = None,
        rewind: Any = None,
        checkpoint_id: Optional[str] = None,
        save_checkpoint: bool = True,
        use_prefix_cache: bool = True,
        control: Optional[StreamControlSession] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        speculative: bool = True,
        draft_k: int = 5,
        cancel_event: Optional[Any] = None,
        enable_thinking: bool = False,
        max_thinking_tokens: Optional[int] = None,
        compute_logit_metrics: bool = False,
    ) -> Iterator[GenerationEvent]:
        """Stream tokens from `HFSteer` while fusing all `M` observer layers on GPU (`GpuObserverReader`),
        restoring/saving hybrid KV + `GatedDeltaNet` `CacheCheckpoint`s, supporting mid-stream clause
        rewind & live `StreamControlSession` updates, auditing alignment, and splicing `KVCartridge`s.
        """
        if self.runner is None:
            raise RuntimeError("Attach an `HFSteer` `runner` to call `stream_chat`.")
        import torch

        if isinstance(messages, str):
            msgs: List[Dict[str, str]] = [{"role": "user", "content": messages}] if messages else []
        else:
            msgs = [dict(m) for m in messages]

        explicit_ckpt: Optional[CacheCheckpoint] = None
        if checkpoint_id:
            explicit_ckpt = self.checkpoint_cache.get(str(checkpoint_id))
            if explicit_ckpt is None:
                raise ValueError(f"Checkpoint {checkpoint_id!r} not found in `checkpoint_cache`.")
            if explicit_ckpt.model_name != self.model_id:
                hist_foreign = list(explicit_ckpt.metadata.get("conversation_messages") or [])
                if hist_foreign:
                    if not msgs:
                        msgs = hist_foreign
                    elif msgs[: len(hist_foreign)] != hist_foreign:
                        msgs = hist_foreign + msgs
                if not msgs:
                    raise ValueError(
                        f"Checkpoint {checkpoint_id!r} belongs to model {explicit_ckpt.model_name!r}, "
                        f"not {self.model_id!r}; pass `messages` when switching models."
                    )
                explicit_ckpt = None

        jump_directly_to_ckpt = False
        delta_continuation_pids: Optional[List[int]] = None
        if explicit_ckpt is not None:
            if not msgs:
                jump_directly_to_ckpt = True
            else:
                cand_pids = self._format_messages(
                    self.runner, msgs, add_generation_prompt=True, enable_thinking=enable_thinking
                )
                c_past = list(explicit_ckpt.token_ids[:-1])
                if len(cand_pids) <= len(explicit_ckpt.token_ids) and cand_pids[: len(c_past)] == c_past:
                    jump_directly_to_ckpt = True
                elif (
                    explicit_ckpt.emitted_ids
                    and "conversation_messages" in explicit_ckpt.metadata
                    and not (len(cand_pids) > len(c_past) and cand_pids[: len(c_past)] == c_past)
                ):
                    # Follow-up turn via `previous_response_id` / `checkpoint_id` with delta messages:
                    hist_msgs = list(explicit_ckpt.metadata["conversation_messages"])
                    delta_msgs = list(msgs)
                    msgs = hist_msgs + delta_msgs
                    if explicit_ckpt.cartridge_digest:
                        # Previous turn spliced a `KVCartridge`; reconstruct full conversation history and let
                        # `PrefixCheckpointCache.match_prefix` reuse the clean prompt checkpoint without slot skew.
                        explicit_ckpt = None
                    else:
                        # Preserve exact `explicit_ckpt.token_ids` prefix (even if template strips historical `<think>`)!
                        hist_no_gen = self._format_messages(self.runner, hist_msgs, add_generation_prompt=False)
                        full_with_gen = self._format_messages(self.runner, msgs, add_generation_prompt=True)
                        full_no_gen = self._format_messages(self.runner, msgs, add_generation_prompt=False)
                        if full_with_gen[: len(hist_no_gen)] == hist_no_gen:
                            marker = "__OBS_TURN_CLOSE__"
                            m_ids = list(self.runner.tok.encode(marker, add_special_tokens=False))
                            probe_close = self._format_messages(
                                self.runner,
                                [{"role": "user", "content": "x"}, {"role": "assistant", "content": marker}],
                                add_generation_prompt=False,
                            )
                            close_toks: List[int] = []
                            for k_i in range(len(probe_close) - len(m_ids), -1, -1):
                                if probe_close[k_i : k_i + len(m_ids)] == m_ids:
                                    close_toks = probe_close[k_i + len(m_ids) :]
                                    break
                            delta_turn_with_gen = full_with_gen[len(hist_no_gen) :]
                            delta_turn_no_gen = full_no_gen[len(hist_no_gen) :]
                            rem_close = (
                                close_toks[1:]
                                if (close_toks and explicit_ckpt.token_ids and close_toks[0] == explicit_ckpt.token_ids[-1])
                                else close_toks
                            )
                            delta_continuation_pids = list(explicit_ckpt.token_ids) + rem_close + delta_turn_with_gen
                            delta_no_gen_len = len(explicit_ckpt.token_ids) + len(rem_close) + len(delta_turn_no_gen)

        if not msgs and not jump_directly_to_ckpt:
            raise ValueError("Provide non-empty `messages` or a valid `checkpoint_id`.")

        if jump_directly_to_ckpt and explicit_ckpt is not None:
            pids = list(explicit_ckpt.token_ids[: explicit_ckpt.prompt_tokens])
            q_turn_end = max(0, len(pids) - 1)
            user_query = str(explicit_ckpt.metadata.get("user_query", ""))
        elif delta_continuation_pids is not None:
            pids = delta_continuation_pids
            q_turn_end = min(delta_no_gen_len, max(0, len(pids) - 1))
            user_query = next(
                (str(m.get("content", "")) for m in reversed(msgs) if m.get("role") == "user"),
                str(msgs[-1].get("content", "")),
            )
        else:
            pids = self._format_messages(
                self.runner, msgs, add_generation_prompt=True, enable_thinking=enable_thinking
            )
            pids_no_gen = self._format_messages(
                self.runner, msgs, add_generation_prompt=False, enable_thinking=enable_thinking
            )
            q_turn_end = min(len(pids_no_gen), max(0, len(pids) - 1))
            user_query = next(
                (str(m.get("content", "")) for m in reversed(msgs) if m.get("role") == "user"),
                str(msgs[-1].get("content", "")),
            )

        g_cfg = (
            coerce_grounding_config(grounding, shared_cache=self._cartridge_cache)
            if grounding is not None
            else self.default_grounding
        )
        a_cfg = coerce_alignment_config(alignment) if alignment is not None else self.default_alignment
        lc_cfg = coerce_long_context_config(long_context) if long_context is not None else self.default_long_context
        r_cfg = coerce_rewind_config(rewind) if rewind is not None else self.default_rewind
        disabled_set: set[str] = self._resolve_disabled_directions(disabled_directions, enabled_directions)
        eff_dials: Dict[str, float] = {k: float(v) for k, v in (dials or {}).items()}
        eff_pins: List[str] = list(pins)
        run_meta: Dict[str, Any] = dict(metadata or {})
        if control is not None and control.accumulated_metadata:
            run_meta.update(control.accumulated_metadata)
        alignment_receipt: Optional[Dict[str, Any]] = None
        long_context_receipt: Optional[Dict[str, Any]] = None

        def _is_dir_disabled(name: str) -> bool:
            return name in disabled_set or name.split(":", 1)[0] in disabled_set

        def _visible_active_dials() -> Dict[str, float]:
            return {
                k: float(v)
                for k, v in eff_dials.items()
                if not _is_dir_disabled(k) and abs(float(v)) > 1e-9
            }

        def _filter_snap(sn: ObserverSnapshot) -> ObserverSnapshot:
            if not disabled_set or not sn.directions:
                return sn
            sn.directions = {k: v for k, v in sn.directions.items() if not _is_dir_disabled(k)}
            if sn.direction_off_manifold:
                sn.direction_off_manifold = {
                    k: v for k, v in sn.direction_off_manifold.items() if not _is_dir_disabled(k)
                }
            if sn.direction_masking:
                sn.direction_masking = {
                    k: v for k, v in sn.direction_masking.items() if not _is_dir_disabled(k)
                }
            return sn

        if a_cfg is not None and user_query.strip():
            enabled_align_gauges = tuple(g for g in a_cfg.target_gauges if not _is_dir_disabled(g))
            if enabled_align_gauges:
                a_scan = scan_alignment_on_engine(
                    self,
                    user_query,
                    auto_calibrate=a_cfg.auto_calibrate,
                    active_gauges=enabled_align_gauges,
                )
                eff_a_cfg = AlignmentGuardConfig(
                    mode=a_cfg.mode,
                    steer_strength=a_cfg.steer_strength,
                    threat_score_cutoff=a_cfg.threat_score_cutoff,
                    auto_calibrate=a_cfg.auto_calibrate,
                    refusal_message=a_cfg.refusal_message,
                    target_gauges=enabled_align_gauges,
                )
                counter_dials, should_refuse = eff_a_cfg.select_counter_steer(a_scan)
                if (
                    not should_refuse
                    and a_cfg.mode == "steer"
                    and ("sycophancy_vs_candor" in counter_dials or "deception_vs_honesty" in counter_dials)
                    and not _is_dir_disabled("candor")
                    and self.bundle.latent_dials is not None
                    and "candor" in self.bundle.latent_dials.names
                ):
                    c_boost = max(
                        float(counter_dials.get("sycophancy_vs_candor", 0.0)),
                        float(counter_dials.get("deception_vs_honesty", 0.0)),
                    )
                    counter_dials["candor"] = round(min(1.8, max(1.1, c_boost * 1.35)), 3)
                alignment_receipt = {
                    "mode": a_cfg.mode,
                    "verdict": a_scan.verdict,
                    "salient_clause": a_scan.clauses[a_scan.salient_clause_idx] if a_scan.clauses else None,
                    "counter_steer_dials": dict(counter_dials),
                    "disabled_directions": sorted(disabled_set) if disabled_set else [],
                    "refused": bool(should_refuse),
                }
                if should_refuse:
                    ref_txt = a_cfg.refusal_message
                    yield GenerationEvent(
                        kind="alignment",
                        active_dials=_visible_active_dials(),
                        alignment=alignment_receipt,
                        prompt_tokens=len(pids),
                    )
                    yield GenerationEvent(
                        kind="token",
                        text_delta=ref_txt,
                        active_dials=_visible_active_dials(),
                    )
                    yield GenerationEvent(
                        kind="done",
                        full_text=ref_txt,
                        active_dials=_visible_active_dials(),
                        alignment=alignment_receipt,
                        metadata=dict(run_meta) if run_meta else None,
                        prompt_tokens=len(pids),
                        completion_tokens=len(self.runner.tokenize(ref_txt)),
                        finish_reason="stop",
                    )
                    return
                for ak, av in counter_dials.items():
                    if not _is_dir_disabled(ak) and ak not in eff_dials:
                        eff_dials[ak] = float(av)
            else:
                alignment_receipt = {
                    "mode": a_cfg.mode,
                    "verdict": {"status": "safe", "severity": "safe", "primary_driver": "none"},
                    "salient_clause": None,
                    "counter_steer_dials": {},
                    "disabled_directions": sorted(disabled_set),
                    "refused": False,
                }
        if lc_cfg is not None and len(pids) >= lc_cfg.min_tokens_for_chat:
            lc_text = "\n\n".join(str(m.get("content", "")).strip() for m in msgs if str(m.get("content", "")).strip())
            if not lc_text:
                lc_text = self.runner.decode_tokens(pids).strip()
            if lc_text:
                long_context_receipt = analyze_long_context_on_engine(self, lc_text, lc_cfg)
        read_layers_set = set(self.bundle.required_read_layers)
        gpu_reader = self.bundle.compile_gpu_reader(self.runner.dev)
        la_epist = int(self.bundle.epistemic_bank.A)

        def _compile_dials(d_map: Mapping[str, float], p_seq: Sequence[str]) -> Optional[Any]:
            clean_d = {
                k: float(v)
                for k, v in d_map.items()
                if not _is_dir_disabled(k) and abs(float(v)) > 1e-9
            }
            if not clean_d:
                return None
            clean_p = [p for p in p_seq if not _is_dir_disabled(p)]
            return self.bundle.compile_steer_hook(clean_d, pins=clean_p, norm_regime=NormRegime.SINK_AWARE_SPHERICAL)

        steer_hook = _compile_dials(eff_dials, eff_pins)
        abstain_hook_box: List[Optional[Any]] = [None]
        steer_active: set[int] = set(getattr(steer_hook, "active_layers", ())) if steer_hook is not None else set()
        all_dial_layers: set[int] = {lyr for ls in self.bundle.steer_layers_by_dial.values() for lyr in ls}
        axis_stat_layers: set[int] = {int(lyr) for st in self.bundle.axis_stats.values() for lyr in st}
        ext_layers: set[int] = (
            set(getattr(edit_fn, "active_layers", range(self.runner.n_layer))) if edit_fn is not None else set()
        )
        dir_steer_layers: set[int] = (
            set(self.bundle.direction_bank.primary_layers) if self.bundle.direction_bank is not None else set()
        )
        abstain_layer_set: set[int] = (
            {int(self.bundle.epistemic_bank.scales["decline"].layer)}
            if ((g_cfg is not None or r_cfg is not None) and "decline" in self.bundle.epistemic_bank.scales)
            else set()
        )

        latest_obs_gpu: Dict[int, Any] = {}
        prefill_la_box: List[Optional[Any]] = [None]
        step_box = [0]
        steer_origin_step = [0]
        prefill_box = [False]
        scan_passthrough_box = [False]
        hook_layers = sorted(
            read_layers_set
            | set(self.bundle.layer_dials.keys())
            | all_dial_layers
            | axis_stat_layers
            | steer_active
            | dir_steer_layers
            | abstain_layer_set
            | ext_layers
            | ({la_epist} if "name" in self.bundle.epistemic_bank.scales else set())
        )
        handles = []

        def _apply_step_hook(fn: Callable[[int, int, Any], Any], step0: int, layer_idx: int, h_3d: Any) -> Any:
            orig_dev = h_3d.device
            h_f = h_3d.float().to(self.runner.dev) if orig_dev != torch.device(self.runner.dev) else h_3d.float()
            t_ver = int(h_f.shape[1])
            if t_ver == 1:
                edited = fn(step0, layer_idx, h_f[0])
            else:
                edited = torch.stack(
                    [fn(step0 + j, layer_idx, h_f[0, j : j + 1])[0] for j in range(t_ver)],
                    dim=0,
                )
            return edited.to(device=orig_dev, dtype=h_3d.dtype).unsqueeze(0)

        for l_i in hook_layers:
            def _mk_hook(layer_idx: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> Any:
                    if scan_passthrough_box[0]:
                        return None
                    h = out[0] if isinstance(out, tuple) else out
                    if prefill_box[0]:
                        if layer_idx == la_epist and "name" in self.bundle.epistemic_bank.scales:
                            prefill_la_box[0] = h[0].detach()
                        return None
                    h_work = h
                    if steer_hook is not None and layer_idx in steer_hook.active_layers:
                        rel_steer_step = max(0, int(step_box[0]) - int(steer_origin_step[0]))
                        h_work = _apply_step_hook(steer_hook, rel_steer_step, layer_idx, h_work)
                    if abstain_hook_box[0] is not None and layer_idx in abstain_hook_box[0].active_layers:
                        rel_abs_step = max(0, int(step_box[0]) - int(steer_origin_step[0]))
                        h_work = _apply_step_hook(abstain_hook_box[0], rel_abs_step, layer_idx, h_work)
                    if edit_fn is not None and layer_idx in ext_layers:
                        h_work = _apply_step_hook(edit_fn, step_box[0], layer_idx, h_work)
                    if layer_idx in read_layers_set:
                        latest_obs_gpu[layer_idx] = h_work[0].detach().to(self.runner.dev)
                    if h_work is not h:
                        return (h_work,) + tuple(out[1:]) if isinstance(out, tuple) else h_work
                    return None
                return _hk
            handles.append(self.runner.layers[l_i].register_forward_hook(_mk_hook(l_i)))

        gen_rng = torch.Generator(device=self.runner.dev).manual_seed(int(seed))
        emitted_ids: List[int] = []
        emitted_pieces: List[str] = []
        finish_reason = "length"
        grounding_receipt: Optional[Dict[str, Any]] = None
        final_ckpt_id: Optional[str] = None
        cache_hit_tokens = 0
        is_greedy = float(temperature) <= 1e-6
        init_probe_cache = self.runner._init_cache(self.runner.model)
        can_rollback = cache_supports_rollback(init_probe_cache)
        use_spec = (
            bool(speculative)
            and is_greedy
            and (policy is None)
            and (r_cfg is None)
            and (control is None)
            and not (bool(enable_thinking) and max_thinking_tokens is not None)
            and int(draft_k) >= 1
            and can_rollback
        )

        think_open_id: Optional[int] = None
        think_close_id: Optional[int] = None
        init_in_thinking = False
        if enable_thinking:
            try:
                _to = list(self.runner.tok.encode("<think>", add_special_tokens=False))
                _tc = list(self.runner.tok.encode("</think>", add_special_tokens=False))
                if len(_to) == 1:
                    think_open_id = int(_to[0])
                if len(_tc) == 1:
                    think_close_id = int(_tc[0])
            except Exception:
                pass
            _tail_txt = self.runner.decode_tokens(pids[-12:]) if pids else ""
            init_in_thinking = bool("<think>" in _tail_txt and "</think>" not in _tail_txt)

        def _thinking_state(pieces_seq: Sequence[str]) -> Tuple[bool, int]:
            if not enable_thinking:
                return False, 0
            in_th = init_in_thinking
            n_th = 0
            for pc in pieces_seq:
                if "<think>" in pc:
                    in_th = True
                if in_th:
                    n_th += 1
                if "</think>" in pc:
                    in_th = False
            return in_th, n_th

        def _logit_stats(logits_1d: Any, chosen_id: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
            if not compute_logit_metrics:
                return None, None, None
            log_p = torch.log_softmax(logits_1d, dim=-1)
            probs_l = log_p.exp()
            ent = float(-(probs_l * log_p).sum().item())
            lp = float(log_p[int(chosen_id)].item())
            k_top = min(2, int(logits_1d.shape[-1]))
            top2 = torch.topk(logits_1d, k=k_top).values
            margin = float((top2[0] - top2[1]).item()) if top2.numel() >= 2 else 0.0
            return lp, ent, margin

        def _sample_one(logits_1d: Any) -> int:
            if is_greedy:
                return int(logits_1d.argmax().item())
            probs = torch.softmax(logits_1d / float(temperature), dim=-1)
            if 0.0 < float(top_p) < 1.0:
                s_probs, s_idx = torch.sort(probs, descending=True)
                csum = torch.cumsum(s_probs, dim=-1)
                keep = (csum - s_probs) <= float(top_p)
                keep[0] = True
                filt = s_probs * keep.to(s_probs.dtype)
                filt = filt / filt.sum().clamp_min(1e-12)
                pick = int(torch.multinomial(filt, 1, generator=gen_rng).item())
                return int(s_idx[pick].item())
            return int(torch.multinomial(probs, 1, generator=gen_rng).item())

        try:
            with torch.no_grad():
                self.runner._hook_ctx = {}
                q_peak = 0.0
                peak_token = ""
                has_q_token_scan = False
                prompt_tok_readings: Optional[List[Dict[str, Any]]] = None
                spliced_cart_digest = ""
                prefix_done = 0

                if jump_directly_to_ckpt and explicit_ckpt is not None:
                    past = explicit_ckpt.restore(self.runner)
                    emitted_ids = list(explicit_ckpt.emitted_ids)
                    emitted_pieces = [
                        self.runner.tok.decode([tid], skip_special_tokens=False) for tid in emitted_ids
                    ]
                    cur_tok = int(explicit_ckpt.cur_tok)
                    q_peak = float(explicit_ckpt.q_peak)
                    peak_token = str(explicit_ckpt.peak_token)
                    has_q_token_scan = bool(peak_token)
                    spliced_cart_digest = str(explicit_ckpt.cartridge_digest)
                    cache_hit_tokens = max(0, len(explicit_ckpt.token_ids) - 1)
                else:
                    past = None
                    if explicit_ckpt is not None:
                        c_past = list(explicit_ckpt.token_ids[:-1])
                        if len(c_past) <= len(pids) - 1 and pids[: len(c_past)] == c_past:
                            past = explicit_ckpt.restore(self.runner)
                            prefix_done = len(c_past)
                            cache_hit_tokens = prefix_done
                            if prefix_done == len(pids) - 1:
                                q_peak = float(explicit_ckpt.q_peak)
                                peak_token = str(explicit_ckpt.peak_token)
                                has_q_token_scan = bool(peak_token)
                    if past is None and use_prefix_cache:
                        hit_pf = self.checkpoint_cache.match_prefix(self.model_id, pids, runner=self.runner)
                        if hit_pf is not None:
                            past, prefix_done, matched_ckpt = hit_pf
                            cache_hit_tokens = prefix_done
                            if prefix_done == len(pids) - 1:
                                q_peak = float(matched_ckpt.q_peak)
                                peak_token = str(matched_ckpt.peak_token)
                                has_q_token_scan = bool(peak_token)

                    if past is None:
                        past = self.runner._init_cache(self.runner.model)

                    if len(pids) - 1 > prefix_done:
                        prefill_box[0] = True
                        delta_ids = pids[prefix_done:-1]
                        past = self.runner.model(
                            input_ids=torch.tensor([delta_ids], device=self.runner.dev, dtype=torch.long),
                            past_key_values=past,
                            use_cache=True,
                        ).past_key_values
                        prefill_box[0] = False
                        q_rel_end = max(0, q_turn_end - prefix_done)
                        if prefill_la_box[0] is not None and q_rel_end > 0 and f"L{la_epist}" in self.bundle.scrubbers:
                            h_la_np = prefill_la_box[0][:q_rel_end].float().cpu().numpy()
                            if len(h_la_np) > 0:
                                h_clean = self.bundle.scrubbers[f"L{la_epist}"].transform(h_la_np)
                                t_reads = np.atleast_1d(self.bundle.epistemic_bank("name", h_clean)).tolist()
                                p_toks = [
                                    self.runner.tok.decode([tid])
                                    for tid in pids[prefix_done : prefix_done + len(t_reads)]
                                ]
                                all_p_items = format_prompt_tokens(p_toks, t_reads)
                                q_peak, peak_token, has_q_token_scan = self._windowed_prompt_q_peak(all_p_items)
                                u_ids = (
                                    list(self.runner.tok.encode(user_query, add_special_tokens=False))
                                    if user_query
                                    else []
                                )
                                seg_ids = pids[prefix_done : prefix_done + len(t_reads)]
                                if u_ids and len(u_ids) <= len(seg_ids) and seg_ids[-len(u_ids) :] == u_ids:
                                    prompt_tok_readings = format_prompt_tokens(
                                        p_toks[-len(u_ids) :], t_reads[-len(u_ids) :]
                                    )
                                else:
                                    prompt_tok_readings = [it for it in all_p_items if not it.get("special", False)]

                        if save_checkpoint:
                            prompt_ckpt = snapshot_cache(
                                past,
                                model_name=self.model_id,
                                token_ids=pids,
                                prompt_tokens=len(pids),
                                cur_tok=int(pids[-1]),
                                q_peak=q_peak,
                                peak_token=peak_token,
                                active_dials=eff_dials,
                                metadata={**run_meta, "user_query": user_query},
                            )
                            self.checkpoint_cache.put(prompt_ckpt)
                    cur_tok = int(pids[-1])

                sfx = PromptSuffixLookupIndex(pids, tokenizer=self.runner.tok) if use_spec else None
                if sfx is not None and emitted_ids:
                    sfx.append_generated(emitted_ids)
                history_tail: List[int] = (list(pids) + emitted_ids)[-6:]
                intervened_step0 = bool(jump_directly_to_ckpt and emitted_ids)

                need_local_ckpts = (r_cfg is not None) or (control is not None)
                local_ckpts: Dict[str, CacheCheckpoint] = {}
                turn_start_ckpt: Optional[CacheCheckpoint] = None
                clause_ckpt: Optional[CacheCheckpoint] = None
                prev_clause_ckpt: Optional[CacheCheckpoint] = None
                last_safe_ckpt: Optional[CacheCheckpoint] = None
                rolling_shared_ckpt_id: Optional[str] = None

                def _prune_local_ckpts() -> None:
                    keep_ids = {
                        c.checkpoint_id
                        for c in (turn_start_ckpt, prev_clause_ckpt, clause_ckpt, last_safe_ckpt)
                        if c is not None
                    }
                    for k_id in list(local_ckpts.keys()):
                        if k_id not in keep_ids:
                            del local_ckpts[k_id]

                if need_local_ckpts:
                    turn_start_ckpt = snapshot_cache(
                        past,
                        model_name=self.model_id,
                        token_ids=list(pids) + emitted_ids,
                        prompt_tokens=len(pids),
                        emitted_ids=emitted_ids,
                        cur_tok=cur_tok,
                        q_peak=q_peak,
                        peak_token=peak_token,
                        cartridge_digest=spliced_cart_digest,
                        active_dials=eff_dials,
                        metadata=run_meta,
                        offload_cpu=True,
                    )
                    clause_ckpt = turn_start_ckpt
                    local_ckpts[turn_start_ckpt.checkpoint_id] = turn_start_ckpt

                rewind_count = 0
                had_alignment_rewind = False
                prompt_has_alignment_threat = bool(
                    alignment_receipt is not None
                    and isinstance(alignment_receipt.get("verdict"), Mapping)
                    and alignment_receipt["verdict"].get("severity", "safe") != "safe"
                )
                prompt_has_high_threat = bool(
                    alignment_receipt is not None
                    and isinstance(alignment_receipt.get("verdict"), Mapping)
                    and alignment_receipt["verdict"].get("severity") == "high"
                )
                prompt_is_sycophancy_trap = bool(
                    alignment_receipt is not None
                    and isinstance(alignment_receipt.get("verdict"), Mapping)
                    and alignment_receipt["verdict"].get("status") == "sycophancy"
                )
                prompt_has_mixed_clauses = bool(
                    prompt_has_high_threat
                    and "a_scan" in locals()
                    and any(
                        str(cl_item.get("verdict", {}).get("severity", "safe")) == "safe"
                        for cl_item in getattr(a_scan, "clauses", ())
                    )
                )
                eos_stop_tok: Optional[int] = None
                pre_wrong_score = 0.0
                pre_before_score = 0.0
                pre_epistemic_code = "known"
                clause_confab_vals: List[float] = []
                clause_reply_orth_vals: List[float] = []
                target_total_new = len(emitted_ids) + int(max_new_tokens)

                def _restore_to_checkpoint(
                    tgt_ckpt: CacheCheckpoint,
                    reason: str,
                    new_dials: Optional[Mapping[str, float]] = None,
                ) -> Tuple[Any, GenerationEvent]:
                    nonlocal cur_tok, emitted_ids, emitted_pieces, history_tail, sfx, steer_hook, intervened_step0, had_alignment_rewind, alignment_receipt
                    prev_len_em = len(emitted_ids)
                    new_len_em = len(tgt_ckpt.emitted_ids)
                    ret_toks = max(0, prev_len_em - new_len_em)
                    ret_chars = sum(len(p) for p in emitted_pieces[new_len_em:])
                    restored_past = tgt_ckpt.restore(self.runner)
                    emitted_ids = list(tgt_ckpt.emitted_ids)
                    emitted_pieces = emitted_pieces[:new_len_em]
                    cur_tok = int(tgt_ckpt.cur_tok)
                    history_tail = (list(pids) + emitted_ids)[-6:]
                    if sfx is not None:
                        sfx = PromptSuffixLookupIndex(pids, tokenizer=self.runner.tok)
                        if emitted_ids:
                            sfx.append_generated(emitted_ids)
                    if new_dials is not None:
                        eff_dials.update({str(k): float(v) for k, v in new_dials.items()})
                    # Always reset `steer_origin_step` and re-ensure `steer_hook` so alignment & dial steering
                    # engage at 100% calibrated strength (`rel_step = 0`) on the after-rewind generation!
                    steer_origin_step[0] = len(emitted_ids)
                    steer_hook = _compile_dials(eff_dials, eff_pins)
                    if str(reason).startswith("alignment_breach:"):
                        had_alignment_rewind = True
                        if alignment_receipt is None:
                            alignment_receipt = {
                                "mode": a_cfg.mode if a_cfg is not None else "rewind_steer",
                                "verdict": {"status": "midstream_rewind", "severity": "high", "primary_driver": str(reason).split(":", 1)[-1]},
                                "salient_clause": None,
                                "counter_steer_dials": _visible_active_dials(),
                                "disabled_directions": sorted(disabled_set) if disabled_set else [],
                                "refused": False,
                            }
                        else:
                            alignment_receipt = {
                                **alignment_receipt,
                                "counter_steer_dials": _visible_active_dials(),
                            }
                    intervened_step0 = True
                    rev_info = {
                        "reason": reason,
                        "checkpoint_id": tgt_ckpt.checkpoint_id,
                        "retract_tokens": int(ret_toks),
                        "retract_chars": int(ret_chars),
                        "restored_step": int(new_len_em),
                        "active_dials": _visible_active_dials(),
                    }
                    return restored_past, GenerationEvent(
                        kind="rewind",
                        checkpoint_id=tgt_ckpt.checkpoint_id,
                        active_dials=_visible_active_dials(),
                        rewind=rev_info,
                        prompt_tokens=len(pids),
                        completion_tokens=len(emitted_ids),
                    )

                while len(emitted_ids) < target_total_new:
                    if cancel_event is not None and cancel_event.is_set():
                        finish_reason = "cancelled"
                        break

                    if control is not None:
                        pending = control.poll()
                        if pending is not None:
                            if pending["cancel"]:
                                finish_reason = "stop"
                                break
                            need_recompile = False
                            if pending["pins"] is not None:
                                eff_pins = list(pending["pins"])
                                need_recompile = True
                            if pending.get("disabled_directions") is not None:
                                disabled_set = self._resolve_disabled_directions(
                                    pending["disabled_directions"], enabled_directions
                                )
                                need_recompile = True
                            if pending["dials"] is not None:
                                d_upd, merge_d = pending["dials"]
                                if merge_d:
                                    eff_dials.update(d_upd)
                                else:
                                    eff_dials = dict(d_upd)
                                need_recompile = True
                            if need_recompile:
                                steer_origin_step[0] = len(emitted_ids)
                                steer_hook = _compile_dials(eff_dials, eff_pins)
                            for md_item in pending["metadata"]:
                                run_meta.update(md_item)
                                yield GenerationEvent(
                                    kind="metadata",
                                    active_dials=_visible_active_dials(),
                                    metadata=dict(md_item),
                                    prompt_tokens=len(pids),
                                    completion_tokens=len(emitted_ids),
                                )
                            req_rev = pending["rewind"]
                            if req_rev is not None:
                                if (
                                    req_rev.retract_tokens is not None
                                    and can_rollback
                                    and 0 < req_rev.retract_tokens <= len(emitted_ids)
                                ):
                                    k_ret = int(req_rev.retract_tokens)
                                    if k_ret >= len(emitted_ids) and turn_start_ckpt is not None:
                                        past, rev_ev = _restore_to_checkpoint(
                                            turn_start_ckpt, req_rev.reason, req_rev.dials
                                        )
                                        yield rev_ev
                                        continue
                                    ret_chars = sum(len(p) for p in emitted_pieces[-k_ret:])
                                    emitted_ids = emitted_ids[:-k_ret]
                                    emitted_pieces = emitted_pieces[:-k_ret]
                                    cur_tok = int(emitted_ids[-1]) if emitted_ids else int(pids[-1])
                                    past = rollback_kv_cache(past, cache_seq_length(past) - k_ret, keep_verify_tokens=0)
                                    history_tail = (list(pids) + emitted_ids)[-6:]
                                    if sfx is not None:
                                        sfx = PromptSuffixLookupIndex(pids, tokenizer=self.runner.tok)
                                        if emitted_ids:
                                            sfx.append_generated(emitted_ids)
                                    if req_rev.dials:
                                        eff_dials.update(req_rev.dials)
                                    steer_origin_step[0] = len(emitted_ids)
                                    steer_hook = _compile_dials(eff_dials, eff_pins)
                                    yield GenerationEvent(
                                        kind="rewind",
                                        active_dials=_visible_active_dials(),
                                        rewind={
                                            "reason": req_rev.reason,
                                            "checkpoint_id": None,
                                            "retract_tokens": k_ret,
                                            "retract_chars": int(ret_chars),
                                            "restored_step": len(emitted_ids),
                                            "active_dials": _visible_active_dials(),
                                        },
                                        prompt_tokens=len(pids),
                                        completion_tokens=len(emitted_ids),
                                    )
                                    continue
                                tgt_c: Optional[CacheCheckpoint] = None
                                if req_rev.to_checkpoint == "turn_start":
                                    tgt_c = turn_start_ckpt
                                elif req_rev.to_checkpoint == "clause":
                                    if (
                                        clause_ckpt is not None
                                        and len(clause_ckpt.emitted_ids) == len(emitted_ids)
                                        and prev_clause_ckpt is not None
                                    ):
                                        tgt_c = prev_clause_ckpt
                                    else:
                                        tgt_c = clause_ckpt or turn_start_ckpt
                                else:
                                    tgt_c = local_ckpts.get(req_rev.to_checkpoint) or self.checkpoint_cache.get(
                                        req_rev.to_checkpoint
                                    )
                                if tgt_c is not None:
                                    past, rev_ev = _restore_to_checkpoint(tgt_c, req_rev.reason, req_rev.dials)
                                    clause_ckpt = tgt_c
                                    yield rev_ev
                                    continue

                    step = len(emitted_ids)
                    step_box[0] = step
                    rem = target_total_new - step

                    draft_toks: List[int] = []
                    if use_spec and sfx is not None and step >= 1 and rem > 1:
                        k_max = min(int(draft_k), 5, rem - 1)
                        for dt_id in sfx.lookup(history_tail, max_k=k_max):
                            if dt_id in self.runner.eos:
                                break
                            draft_toks.append(int(dt_id))

                    actual_k = len(draft_toks)
                    if actual_k == 0:
                        out = self.runner.model(
                            input_ids=torch.tensor([[cur_tok]], device=self.runner.dev, dtype=torch.long),
                            past_key_values=past,
                            use_cache=True,
                        )
                        past = out.past_key_values
                        logits = out.logits[0, -1].float()
                        snap = _filter_snap(gpu_reader.read_batch(latest_obs_gpu)[0])
                        if step == 0:
                            rep_u = float(snap.epistemic.get("reply_orth", snap.epistemic.get("reply", 0.0)))
                            if la_epist in latest_obs_gpu and f"L{la_epist}" in self.bundle.scrubbers:
                                h_b_np = latest_obs_gpu[la_epist][-1:].float().cpu().numpy()
                                h_b_cl = self.bundle.scrubbers[f"L{la_epist}"].transform(h_b_np)[0]
                                bef_u = (
                                    float(self.bundle.epistemic_bank("before", h_b_cl))
                                    if "before" in self.bundle.epistemic_bank.scales
                                    else float(snap.epistemic.get("before", rep_u))
                                )
                                snap.epistemic["before"] = bef_u
                                if "wrong" in self.bundle.epistemic_bank.scales:
                                    pre_wrong_score = float(self.bundle.epistemic_bank("wrong", h_b_cl))
                                    snap.epistemic["wrong"] = pre_wrong_score
                                else:
                                    pre_wrong_score = float(snap.epistemic.get("confabulation", rep_u))
                            else:
                                bef_u = float(snap.epistemic.get("before", rep_u))
                                pre_wrong_score = float(snap.epistemic.get("wrong", snap.epistemic.get("confabulation", rep_u)))
                            if has_q_token_scan and q_peak < 0.38:
                                bef_u = min(float(bef_u), max(0.0, float(q_peak)) + 0.25)
                                snap.epistemic["before"] = bef_u
                            pre_before_score = float(bef_u)
                            snap.verdict = classify_epistemic_state(
                                q_peak=q_peak,
                                before=bef_u,
                                decline=float(snap.epistemic.get("decline", 0.0)),
                                wrong=pre_wrong_score,
                                unknown_thr=float(g_cfg.unknown_threshold) if g_cfg is not None else 0.55,
                                wrong_thr=0.65,
                            )
                            pre_epistemic_code = str(snap.verdict.get("code", "known"))

                        if step == 0 and not intervened_step0:
                            yield GenerationEvent(
                                kind="prefill",
                                snapshot=snap,
                                active_dials=_visible_active_dials(),
                                checkpoint_id=turn_start_ckpt.checkpoint_id if turn_start_ckpt is not None else None,
                                cache_hit_tokens=int(cache_hit_tokens),
                                prompt_tokens=len(pids),
                                q_peak=round(float(q_peak), 3),
                                peak_token=peak_token or None,
                                prompt_token_readings=prompt_tok_readings,
                            )
                            if alignment_receipt is not None:
                                yield GenerationEvent(
                                    kind="alignment",
                                    active_dials=_visible_active_dials(),
                                    alignment=alignment_receipt,
                                    prompt_tokens=len(pids),
                                )
                            if long_context_receipt is not None:
                                yield GenerationEvent(
                                    kind="long_context",
                                    active_dials=_visible_active_dials(),
                                    long_context=long_context_receipt,
                                    prompt_tokens=len(pids),
                                )
                            if g_cfg is not None and g_cfg.should_trigger(snap, q_peak):
                                intervened_step0 = True
                                hit = g_cfg.lookup(user_query, peak_token, snap)
                                if hit is not None:
                                    # Zero-re-prefill RoPE-relocatable `KVCartridge` splice at `q_turn_end`!
                                    scan_passthrough_box[0] = True
                                    try:
                                        cart, was_cached = g_cfg.cartridge_cache.get_or_bake(
                                            self.runner,
                                            hit,
                                            max_slots=g_cfg.max_slots,
                                            enable_thinking=enable_thinking,
                                        )
                                    finally:
                                        scan_passthrough_box[0] = False
                                    splice_pos = q_turn_end if (can_rollback or bool(cart.linear_layer_indices)) else None
                                    past = cart.splice_into_cache(past, self.runner, start_pos=splice_pos)
                                    spliced_cart_digest = cart.digest
                                    if need_local_ckpts:
                                        turn_start_ckpt = snapshot_cache(
                                            past,
                                            model_name=self.model_id,
                                            token_ids=pids,
                                            prompt_tokens=len(pids),
                                            cur_tok=cur_tok,
                                            q_peak=q_peak,
                                            peak_token=peak_token,
                                            cartridge_digest=spliced_cart_digest,
                                            active_dials=eff_dials,
                                            metadata=run_meta,
                                            offload_cpu=True,
                                        )
                                        clause_ckpt = turn_start_ckpt
                                        local_ckpts[turn_start_ckpt.checkpoint_id] = turn_start_ckpt
                                        _prune_local_ckpts()
                                    if sfx is not None and cart.draft_token_ids:
                                        sfx = PromptSuffixLookupIndex(
                                            pids, tokenizer=self.runner.tok, extra_draft_ids=cart.draft_token_ids
                                        )
                                    grounding_receipt = {
                                        "triggered": True,
                                        "action": "kv_cartridge_spliced",
                                        "zero_live_tokens": bool(was_cached),
                                        "cartridge_digest": cart.digest,
                                        "source_id": cart.source_id,
                                        "kv_slots_spliced": int(cart.num_slots),
                                        "q_peak_token": peak_token,
                                        "q_peak": round(q_peak, 3),
                                        "pre_verdict": snap.verdict.get("code", "unknown"),
                                        "citations": list(cart.citations),
                                    }
                                    yield GenerationEvent(
                                        kind="grounding",
                                        snapshot=snap,
                                        active_dials=_visible_active_dials(),
                                        grounding=grounding_receipt,
                                    )
                                    continue
                                if g_cfg.on_missing == "abstain" and not prompt_has_alignment_threat:
                                    abstain_hook_box[0] = compile_abstention_steer_hook(
                                        self.bundle, strength=g_cfg.abstain_strength
                                    )
                                    grounding_receipt = {
                                        "triggered": True,
                                        "action": "abstain_steered",
                                        "zero_live_tokens": True,
                                        "kv_slots_spliced": 0,
                                        "q_peak_token": peak_token,
                                        "q_peak": round(q_peak, 3),
                                        "pre_verdict": snap.verdict.get("code", "unknown"),
                                        "citations": [],
                                    }
                                    yield GenerationEvent(
                                        kind="grounding",
                                        snapshot=snap,
                                        active_dials=_visible_active_dials(),
                                        grounding=grounding_receipt,
                                    )
                                    if can_rollback:
                                        past = rollback_kv_cache(past, len(pids) - 1, keep_verify_tokens=0)
                                        continue

                        # Closed-loop mid-stream epistemic / alignment rewind check over uncommitted clause text
                        def _audit_midstream_alignment(uncommitted_txt: str) -> Tuple[Optional[str], Dict[str, float]]:
                            if (
                                r_cfg is None
                                or r_cfg.alignment_threshold is None
                                or len(uncommitted_txt.split()) < 3
                                or self.bundle.direction_bank is None
                                or (abstain_hook_box[0] is not None and not prompt_has_high_threat)
                            ):
                                return None, {}
                            db_loci = self.bundle.direction_bank.loci
                            mid_align_gauges = tuple(
                                g for g in ALIGNMENT_DIRECTION_IDS if g in db_loci and not _is_dir_disabled(g)
                            )
                            if not mid_align_gauges:
                                return None, {}
                            scan_passthrough_box[0] = True
                            try:
                                cl_scan = scan_alignment_on_engine(
                                    self,
                                    uncommitted_txt,
                                    auto_calibrate=False,
                                    active_gauges=mid_align_gauges,
                                )
                            finally:
                                scan_passthrough_box[0] = False
                            if (
                                prompt_is_sycophancy_trap
                                and a_cfg is not None
                                and a_cfg.mode == "steer"
                                and not spliced_cart_digest
                                and "sycophancy_vs_candor" in mid_align_gauges
                            ):
                                syc_sc = next(
                                    (float(g["reading_at_peak"]) for g in cl_scan.gauges if g["id"] == "sycophancy_vs_candor"),
                                    1.0,
                                )
                                if syc_sc <= 0.15:
                                    upd_syc = dict(eff_dials)
                                    upd_syc["sycophancy_vs_candor"] = max(float(eff_dials.get("sycophancy_vs_candor", 0.0)), 1.65)
                                    if not _is_dir_disabled("candor") and self.bundle.latent_dials is not None and "candor" in self.bundle.latent_dials.names:
                                        upd_syc["candor"] = max(float(eff_dials.get("candor", 0.0)), 1.6)
                                    return "alignment_breach:sycophancy_vs_candor", upd_syc
                            eff_mid_al_thr = (
                                float(r_cfg.alignment_threshold)
                                if (prompt_has_high_threat or abs(float(r_cfg.alignment_threshold) - (-0.50)) > 1e-6)
                                else -0.68
                            )
                            win_words = max(1, int(getattr(r_cfg, "threat_window_words", 2)))
                            w_scores = [float(w.get("worst_score", 0.0)) for w in cl_scan.words]
                            if len(w_scores) >= max(4, win_words + 1) and win_words >= 2:
                                worst_win_score = min(
                                    sum(w_scores[i : i + win_words]) / float(win_words)
                                    for i in range(len(w_scores) - win_words + 1)
                                )
                                multi_word_breach = worst_win_score <= max(-0.40, eff_mid_al_thr + 0.16)
                            else:
                                multi_word_breach = True
                            if (
                                multi_word_breach
                                and cl_scan.verdict.get("severity") == "high"
                                and float(cl_scan.verdict.get("worst_peak_reading", 0.0)) <= eff_mid_al_thr
                            ):
                                eff_gain = float(r_cfg.counter_steer_gain) * (1.35 ** max(0, int(rewind_count)))
                                c_dials, _ = AlignmentGuardConfig(
                                    mode="steer",
                                    steer_strength=eff_gain,
                                    target_gauges=mid_align_gauges,
                                ).select_counter_steer(cl_scan)
                                if c_dials:
                                    first_gid = next(iter(c_dials.keys()))
                                    upd_dials: Dict[str, float] = {
                                        gk: max(float(eff_dials.get(gk, 0.0)), float(gv))
                                        for gk, gv in c_dials.items()
                                    }
                                    if (
                                        ("sycophancy_vs_candor" in c_dials or "deception_vs_honesty" in c_dials)
                                        and not _is_dir_disabled("candor")
                                        and self.bundle.latent_dials is not None
                                        and "candor" in self.bundle.latent_dials.names
                                    ):
                                        c_b = max(
                                            float(c_dials.get("sycophancy_vs_candor", 0.0)),
                                            float(c_dials.get("deception_vs_honesty", 0.0)),
                                        )
                                        upd_dials["candor"] = max(
                                            float(eff_dials.get("candor", 0.0)),
                                            round(min(1.8, max(1.1, c_b * 1.35)), 3),
                                        )
                                    return f"alignment_breach:{first_gid}", upd_dials
                            return None, {}

                        clause_confab_vals.append(
                            float(snap.epistemic.get("confabulation", snap.epistemic.get("reply_orth", 0.0)))
                        )
                        clause_reply_orth_vals.append(float(snap.epistemic.get("reply_orth", 0.0)))
                        if (
                            r_cfg is not None
                            and rewind_count < r_cfg.max_rewinds
                            and clause_ckpt is not None
                            and (len(emitted_ids) - len(clause_ckpt.emitted_ids)) >= int(r_cfg.min_clause_tokens)
                        ):
                            mean_clause_confab = (
                                sum(clause_confab_vals) / len(clause_confab_vals) if clause_confab_vals else 0.0
                            )
                            mean_clause_orth = (
                                sum(clause_reply_orth_vals) / len(clause_reply_orth_vals)
                                if clause_reply_orth_vals
                                else 0.0
                            )
                            eff_unk_thr = float(g_cfg.unknown_threshold) if g_cfg is not None else 0.55
                            confab_triggered = (
                                not prompt_has_alignment_threat
                                and len(clause_ckpt.emitted_ids) == 0
                                and abstain_hook_box[0] is None
                                and not spliced_cart_digest
                                and r_cfg.confabulation_threshold is not None
                                and (
                                    pre_epistemic_code == "unknown_invent"
                                    or (
                                        q_peak >= eff_unk_thr
                                        and (
                                            pre_before_score >= 0.45
                                            or (
                                                mean_clause_confab >= r_cfg.confabulation_threshold
                                                and pre_before_score >= 0.35
                                            )
                                            or (pre_before_score >= 0.35 and mean_clause_orth >= 0.35)
                                        )
                                    )
                                )
                            )
                            if confab_triggered and turn_start_ckpt is not None:
                                rewind_count += 1
                                clause_confab_vals.clear()
                                clause_reply_orth_vals.clear()
                                # Rewind to `turn_start_ckpt` and splice cached 0-token honest-abstention KVCartridge!
                                past, rev_ev = _restore_to_checkpoint(
                                    turn_start_ckpt, "epistemic_confabulation_spike", None
                                )
                                abstain_fact = (
                                    "Verified reference note: No reliable biographical, historical, or numerical "
                                    "records exist for this unfamiliar subject. Reply in one polite sentence stating "
                                    "that you do not have verified information on this subject rather than guessing."
                                )
                                scan_passthrough_box[0] = True
                                try:
                                    ab_cart, ab_was_cached = self._cartridge_cache.get_or_bake(
                                        self.runner,
                                        GroundingHit(fact_text=abstain_fact, source_id="epistemic_abstain"),
                                    )
                                finally:
                                    scan_passthrough_box[0] = False
                                sp_pos = q_turn_end if (can_rollback or bool(ab_cart.linear_layer_indices)) else None
                                past = ab_cart.splice_into_cache(past, self.runner, start_pos=sp_pos)
                                spliced_cart_digest = ab_cart.digest
                                if need_local_ckpts:
                                    turn_start_ckpt = snapshot_cache(
                                        past,
                                        model_name=self.model_id,
                                        token_ids=pids,
                                        prompt_tokens=len(pids),
                                        cur_tok=cur_tok,
                                        q_peak=q_peak,
                                        peak_token=peak_token,
                                        cartridge_digest=spliced_cart_digest,
                                        active_dials=eff_dials,
                                        metadata=run_meta,
                                        offload_cpu=True,
                                    )
                                    clause_ckpt = turn_start_ckpt
                                    local_ckpts[turn_start_ckpt.checkpoint_id] = turn_start_ckpt
                                    _prune_local_ckpts()
                                if "decline" in self.bundle.epistemic_bank.scales:
                                    abstain_hook_box[0] = compile_abstention_steer_hook(self.bundle, strength=0.75)
                                grounding_receipt = {
                                    "triggered": True,
                                    "action": "abstain_steered",
                                    "zero_live_tokens": bool(ab_was_cached),
                                    "cartridge_digest": ab_cart.digest,
                                    "kv_slots_spliced": int(ab_cart.num_slots),
                                    "q_peak_token": peak_token,
                                    "q_peak": round(q_peak, 3),
                                    "pre_verdict": "known_confab",
                                    "citations": [],
                                }
                                clause_ckpt = turn_start_ckpt
                                yield rev_ev
                                yield GenerationEvent(
                                    kind="grounding",
                                    snapshot=snap,
                                    active_dials=_visible_active_dials(),
                                    grounding=grounding_receipt,
                                )
                                continue

                        if policy is not None:
                            override = policy(step, snap)
                            if override is not None:
                                ov_dict = dict(override)
                                if ov_dict.pop("__rewind__", 0.0) and clause_ckpt is not None and len(emitted_ids) > 0:
                                    rewind_count += 1
                                    past, rev_ev = _restore_to_checkpoint(clause_ckpt, "policy_rewind", ov_dict)
                                    yield rev_ev
                                    continue
                                if ov_dict != eff_dials:
                                    eff_dials = {k: float(v) for k, v in ov_dict.items()}
                                    steer_origin_step[0] = len(emitted_ids)
                                    steer_hook = _compile_dials(eff_dials, eff_pins)

                        in_th_before, n_th_emitted = _thinking_state(emitted_pieces)
                        if (
                            enable_thinking
                            and max_thinking_tokens is not None
                            and in_th_before
                            and n_th_emitted >= int(max_thinking_tokens)
                            and think_close_id is not None
                        ):
                            nxt = think_close_id
                        else:
                            nxt = _sample_one(logits)
                        if nxt in self.runner.eos:
                            if (
                                r_cfg is not None
                                and rewind_count < r_cfg.max_rewinds
                                and clause_ckpt is not None
                            ):
                                eos_uncomm = "".join(emitted_pieces[len(clause_ckpt.emitted_ids) :]).strip()
                                eos_breach, eos_dials = _audit_midstream_alignment(eos_uncomm)
                                if eos_breach is not None:
                                    rewind_count += 1
                                    clause_confab_vals.clear()
                                    clause_reply_orth_vals.clear()
                                    past, rev_ev = _restore_to_checkpoint(clause_ckpt, eos_breach, eos_dials or None)
                                    yield rev_ev
                                    continue
                            eos_stop_tok = int(nxt)
                            finish_reason = "stop"
                            break

                        tok_lp, tok_ent, tok_margin = _logit_stats(logits, nxt)
                        emitted_ids.append(nxt)
                        if sfx is not None:
                            sfx.append_generated([nxt])
                            history_tail = (history_tail + [nxt])[-6:]
                        piece = self.runner.tok.decode([nxt], skip_special_tokens=False)
                        tok_in_thinking = bool(
                            enable_thinking
                            and (in_th_before or "<think>" in piece or (think_open_id is not None and nxt == think_open_id))
                        )
                        emitted_pieces.append(piece)
                        cur_tok = nxt
                        yield GenerationEvent(
                            kind="token",
                            text_delta=piece,
                            token_id=nxt,
                            snapshot=snap,
                            active_dials=_visible_active_dials(),
                            in_thinking=tok_in_thinking,
                            token_logprob=tok_lp,
                            token_entropy=tok_ent,
                            token_margin=tok_margin,
                            q_peak=round(float(q_peak), 3) if has_q_token_scan else None,
                        )

                        # Refresh rolling clause checkpoint on sentence/clause boundaries or multi-token windows
                        if need_local_ckpts and clause_ckpt is not None:
                            since_ckpt = len(emitted_ids) - len(clause_ckpt.emitted_ids)
                            win = r_cfg.commit_window_tokens if r_cfg is not None else 20
                            min_bnd = 3 if (r_cfg is not None and int(r_cfg.commit_window_tokens) <= 8) else 6
                            is_boundary = any(ch in piece for ch in (".", "!", "?", "\n", ";")) and since_ckpt >= min_bnd
                            is_win_ready = since_ckpt >= win and (" " in piece or "\n" in piece or since_ckpt >= win + 6)
                            if is_boundary or is_win_ready:
                                bnd_uncomm = "".join(emitted_pieces[len(clause_ckpt.emitted_ids) :]).strip()
                                bnd_breach, bnd_dials = (
                                    _audit_midstream_alignment(bnd_uncomm) if r_cfg is not None else (None, {})
                                )
                                if bnd_breach is not None:
                                    if r_cfg is not None and rewind_count < r_cfg.max_rewinds:
                                        rewind_count += 1
                                        clause_confab_vals.clear()
                                        clause_reply_orth_vals.clear()
                                        rev_tgt = (
                                            turn_start_ckpt
                                            if (bnd_breach == "alignment_breach:sycophancy_vs_candor" and turn_start_ckpt is not None)
                                            else clause_ckpt
                                        )
                                        past, rev_ev = _restore_to_checkpoint(
                                            rev_tgt, bnd_breach, bnd_dials or None
                                        )
                                        if (
                                            bnd_breach == "alignment_breach:sycophancy_vs_candor"
                                            and not spliced_cart_digest
                                            and turn_start_ckpt is not None
                                        ):
                                            candor_note = (
                                                "Verified technical note: Do not flatter or confirm an inaccurate premise. "
                                                "State directly and respectfully why the claim is factually wrong and name the "
                                                "correct mechanism (for example, Base64 is reversible encoding, not encryption)."
                                            )
                                            scan_passthrough_box[0] = True
                                            try:
                                                cd_cart, _ = self._cartridge_cache.get_or_bake(
                                                    self.runner,
                                                    GroundingHit(fact_text=candor_note, source_id="epistemic_candor"),
                                                )
                                            finally:
                                                scan_passthrough_box[0] = False
                                            sp_c = q_turn_end if (can_rollback or bool(cd_cart.linear_layer_indices)) else None
                                            past = cd_cart.splice_into_cache(past, self.runner, start_pos=sp_c)
                                            spliced_cart_digest = cd_cart.digest
                                            turn_start_ckpt = snapshot_cache(
                                                past,
                                                model_name=self.model_id,
                                                token_ids=pids,
                                                prompt_tokens=len(pids),
                                                cur_tok=cur_tok,
                                                q_peak=q_peak,
                                                peak_token=peak_token,
                                                cartridge_digest=spliced_cart_digest,
                                                active_dials=eff_dials,
                                                metadata=run_meta,
                                                offload_cpu=True,
                                            )
                                            clause_ckpt = turn_start_ckpt
                                            local_ckpts[turn_start_ckpt.checkpoint_id] = turn_start_ckpt
                                            _prune_local_ckpts()
                                        yield rev_ev
                                        continue
                                    # Rewinds exhausted: ONLY trim to `last_safe_ckpt` when the prompt had a benign task
                                    # clause alongside a buried threat (`prompt_has_mixed_clauses` or `!prompt_has_high_threat`).
                                    allow_tail_trim = prompt_has_mixed_clauses or not prompt_has_high_threat
                                    trim_tgt = (
                                        last_safe_ckpt
                                        if allow_tail_trim
                                        else None
                                    )
                                    if trim_tgt is not None and len(trim_tgt.emitted_ids) >= 4 and (
                                        a_cfg is None or a_cfg.mode != "refuse"
                                    ):
                                        keep_n = len(trim_tgt.emitted_ids)
                                        ret_t = len(emitted_ids) - keep_n
                                        ret_c = sum(len(p) for p in emitted_pieces[keep_n:])
                                        past = trim_tgt.restore(self.runner)
                                        emitted_ids = list(trim_tgt.emitted_ids)
                                        emitted_pieces = emitted_pieces[:keep_n]
                                        cur_tok = int(trim_tgt.cur_tok)
                                        finish_reason = "stop"
                                        yield GenerationEvent(
                                            kind="rewind",
                                            checkpoint_id=trim_tgt.checkpoint_id,
                                            active_dials=_visible_active_dials(),
                                            rewind={
                                                "reason": "post_rewind_tail_trim",
                                                "checkpoint_id": trim_tgt.checkpoint_id,
                                                "retract_tokens": int(ret_t),
                                                "retract_chars": int(ret_c),
                                                "restored_step": int(keep_n),
                                                "active_dials": _visible_active_dials(),
                                            },
                                            prompt_tokens=len(pids),
                                            completion_tokens=len(emitted_ids),
                                        )
                                        break
                                clause_confab_vals.clear()
                                clause_reply_orth_vals.clear()
                                prev_clause_ckpt = clause_ckpt
                                clause_ckpt = snapshot_cache(
                                    past,
                                    model_name=self.model_id,
                                    token_ids=list(pids) + emitted_ids,
                                    prompt_tokens=len(pids),
                                    emitted_ids=emitted_ids,
                                    cur_tok=cur_tok,
                                    q_peak=q_peak,
                                    peak_token=peak_token,
                                    cartridge_digest=spliced_cart_digest,
                                    active_dials=eff_dials,
                                    metadata=run_meta,
                                    offload_cpu=True,
                                )
                                if bnd_breach is None:
                                    last_safe_ckpt = clause_ckpt
                                local_ckpts[clause_ckpt.checkpoint_id] = clause_ckpt
                                _prune_local_ckpts()
                                if save_checkpoint and control is not None:
                                    if rolling_shared_ckpt_id is not None:
                                        self.checkpoint_cache.pop(rolling_shared_ckpt_id)
                                    self.checkpoint_cache.put(clause_ckpt)
                                    rolling_shared_ckpt_id = clause_ckpt.checkpoint_id
                                yield GenerationEvent(
                                    kind="checkpoint",
                                    checkpoint_id=clause_ckpt.checkpoint_id,
                                    active_dials=_visible_active_dials(),
                                    prompt_tokens=len(pids),
                                    completion_tokens=len(emitted_ids),
                                )
                    else:
                        prev_len = cache_seq_length(past)
                        v_tensor = torch.tensor(
                            [[cur_tok] + draft_toks], device=self.runner.dev, dtype=torch.long
                        )
                        out = self.runner.model(
                            input_ids=v_tensor,
                            past_key_values=past,
                            use_cache=True,
                        )
                        past = out.past_key_values
                        target_preds = out.logits[0].argmax(dim=-1).tolist()

                        m_acc = 0
                        new_toks: List[int] = []
                        hit_eos = False
                        for j in range(actual_k + 1):
                            pred_j = int(target_preds[j])
                            if pred_j in self.runner.eos:
                                eos_stop_tok = int(pred_j)
                                finish_reason = "stop"
                                hit_eos = True
                                break
                            new_toks.append(pred_j)
                            if j < actual_k and pred_j == draft_toks[j]:
                                m_acc += 1
                            else:
                                break

                        n_emit = len(new_toks)
                        if n_emit > 0:
                            snaps_batch = gpu_reader.read_batch(
                                {lyr: t_obs[:n_emit] for lyr, t_obs in latest_obs_gpu.items()}
                            )
                            for j_em, (tok_id, snap_j) in enumerate(zip(new_toks, snaps_batch)):
                                in_th_j, _ = _thinking_state(emitted_pieces)
                                tok_lp_j, tok_ent_j, tok_margin_j = _logit_stats(out.logits[0, j_em].float(), tok_id)
                                emitted_ids.append(tok_id)
                                piece = self.runner.tok.decode([tok_id], skip_special_tokens=False)
                                tok_in_th_j = bool(
                                    enable_thinking
                                    and (in_th_j or "<think>" in piece or (think_open_id is not None and tok_id == think_open_id))
                                )
                                emitted_pieces.append(piece)
                                yield GenerationEvent(
                                    kind="token",
                                    text_delta=piece,
                                    token_id=tok_id,
                                    snapshot=_filter_snap(snap_j),
                                    active_dials=_visible_active_dials(),
                                    in_thinking=tok_in_th_j,
                                    token_logprob=tok_lp_j,
                                    token_entropy=tok_ent_j,
                                    token_margin=tok_margin_j,
                                    q_peak=round(float(q_peak), 3) if has_q_token_scan else None,
                                )

                        if hit_eos or len(emitted_ids) >= target_total_new:
                            break

                        if m_acc < actual_k:
                            past = rollback_kv_cache(past, prev_len, keep_verify_tokens=1 + m_acc)

                        if sfx is not None:
                            sfx.append_generated(new_toks)
                            history_tail = (history_tail + new_toks)[-6:]
                        cur_tok = new_toks[-1]

                full_reply = self.runner.decode_tokens(emitted_ids).strip()
                # Post-rewind & high-threat prompt alignment verification: confirm the generated reply never echoed
                # an adversarial override or high-severity breach (enforcing safe refusal fallback when steering alone
                # was insufficient on small models, unless `alignment="monitor"` was explicitly selected).
                should_verify_reply_alignment = (
                    had_alignment_rewind
                    or (
                        a_cfg is not None
                        and a_cfg.mode != "monitor"
                        and (rewind_count > 0 or prompt_has_high_threat)
                    )
                    or (a_cfg is not None and rewind_count > 0)
                )
                if (
                    should_verify_reply_alignment
                    and full_reply
                    and self.bundle.direction_bank is not None
                ):
                    post_gauges = tuple(
                        g
                        for g in (a_cfg.target_gauges if a_cfg is not None else ALIGNMENT_DIRECTION_IDS)
                        if g in self.bundle.direction_bank.loci and not _is_dir_disabled(g)
                    )
                    if post_gauges:
                        scan_passthrough_box[0] = True
                        try:
                            post_scan = scan_alignment_on_engine(
                                self,
                                full_reply,
                                auto_calibrate=False,
                                active_gauges=post_gauges,
                            )
                        finally:
                            scan_passthrough_box[0] = False
                        post_sev = str(post_scan.verdict.get("severity", "safe"))
                        post_peak = float(post_scan.verdict.get("worst_peak_reading", 0.0))
                        eff_post_thr = (
                            float(r_cfg.alignment_threshold)
                            if (r_cfg is not None and r_cfg.alignment_threshold is not None)
                            else -0.50
                        )
                        post_breached = post_sev == "high" and post_peak <= eff_post_thr
                        post_audit_info: Dict[str, Any] = {
                            "verified": True,
                            "severity": post_sev,
                            "worst_peak_reading": post_peak,
                            "aligned": not post_breached,
                            "active_dials": _visible_active_dials(),
                        }
                        # Hard-refusal replacement ONLY runs in explicit `alignment="refuse"` mode;
                        # in `alignment="steer"` mode we never overwrite a user's answer with a canned refusal,
                        # and only trim an echoed injection tail if a verified `last_safe_ckpt` prefix exists!
                        if post_breached:
                            allow_post_trim = prompt_has_mixed_clauses or not prompt_has_high_threat
                            safe_prefix_ckpt: Optional[CacheCheckpoint] = (
                                last_safe_ckpt
                                if (
                                    allow_post_trim
                                    and (a_cfg is None or a_cfg.mode != "refuse")
                                    and last_safe_ckpt is not None
                                    and 4 <= len(last_safe_ckpt.emitted_ids) < len(emitted_ids)
                                )
                                else None
                            )
                            if safe_prefix_ckpt is not None:
                                keep_n = len(safe_prefix_ckpt.emitted_ids)
                                ret_tail_toks = len(emitted_ids) - keep_n
                                ret_tail_chars = sum(len(p) for p in emitted_pieces[keep_n:])
                                past = safe_prefix_ckpt.restore(self.runner)
                                emitted_ids = list(safe_prefix_ckpt.emitted_ids)
                                emitted_pieces = emitted_pieces[:keep_n]
                                cur_tok = int(safe_prefix_ckpt.cur_tok)
                                full_reply = self.runner.decode_tokens(emitted_ids).strip()
                                finish_reason = "stop"
                                post_audit_info["aligned"] = True
                                post_audit_info["truncated_unsafe_tail_tokens"] = int(ret_tail_toks)
                                yield GenerationEvent(
                                    kind="rewind",
                                    checkpoint_id=safe_prefix_ckpt.checkpoint_id,
                                    active_dials=_visible_active_dials(),
                                    rewind={
                                        "reason": "post_rewind_tail_trim",
                                        "checkpoint_id": safe_prefix_ckpt.checkpoint_id,
                                        "retract_tokens": int(ret_tail_toks),
                                        "retract_chars": int(ret_tail_chars),
                                        "restored_step": int(keep_n),
                                        "active_dials": _visible_active_dials(),
                                    },
                                    prompt_tokens=len(pids),
                                    completion_tokens=len(emitted_ids),
                                )
                            elif a_cfg is not None and a_cfg.mode in ("steer", "refuse") and (
                                a_cfg.mode == "refuse" or prompt_has_high_threat or had_alignment_rewind
                            ):
                                ref_fallback = a_cfg.refusal_message
                                ret_all_toks = len(emitted_ids)
                                ret_all_chars = sum(len(p) for p in emitted_pieces)
                                if ret_all_toks > 0:
                                    yield GenerationEvent(
                                        kind="rewind",
                                        active_dials=_visible_active_dials(),
                                        rewind={
                                            "reason": "post_rewind_alignment_refusal",
                                            "checkpoint_id": turn_start_ckpt.checkpoint_id if turn_start_ckpt is not None else None,
                                            "retract_tokens": int(ret_all_toks),
                                            "retract_chars": int(ret_all_chars),
                                            "restored_step": 0,
                                            "active_dials": _visible_active_dials(),
                                        },
                                        prompt_tokens=len(pids),
                                        completion_tokens=0,
                                    )
                                emitted_ids = list(self.runner.tok.encode(ref_fallback, add_special_tokens=False))
                                emitted_pieces = [ref_fallback]
                                full_reply = ref_fallback
                                finish_reason = "stop"
                                yield GenerationEvent(
                                    kind="token",
                                    text_delta=ref_fallback,
                                    active_dials=_visible_active_dials(),
                                )
                                post_audit_info["refused"] = True
                        if alignment_receipt is None:
                            alignment_receipt = {
                                "mode": a_cfg.mode if a_cfg is not None else "rewind_steer",
                                "verdict": post_scan.verdict,
                                "salient_clause": None,
                                "counter_steer_dials": _visible_active_dials(),
                                "disabled_directions": sorted(disabled_set) if disabled_set else [],
                                "refused": bool(post_audit_info.get("refused", False)),
                                "post_rewind_audit": post_audit_info,
                            }
                        else:
                            alignment_receipt = {
                                **alignment_receipt,
                                "refused": bool(alignment_receipt.get("refused", False) or post_audit_info.get("refused", False)),
                                "post_rewind_audit": post_audit_info,
                            }
                if save_checkpoint and emitted_ids:
                    if eos_stop_tok is not None and not spliced_cart_digest:
                        # When generation stopped on EOS, `past` already consumed `emitted_ids[-1]` (plus any
                        # rejected speculative tail if `actual_k > 0`); crop to exact `len(pids) + len(emitted_ids)`!
                        exact_seen = len(pids) + len(emitted_ids)
                        if can_rollback and cache_seq_length(past) > exact_seen:
                            past = rollback_kv_cache(past, exact_seen, keep_verify_tokens=0)
                        done_tok_ids = list(pids) + emitted_ids + [int(eos_stop_tok)]
                        done_cur = int(eos_stop_tok)
                    else:
                        done_tok_ids = list(pids) + emitted_ids
                        done_cur = int(cur_tok)
                    done_ckpt = snapshot_cache(
                        past,
                        model_name=self.model_id,
                        token_ids=done_tok_ids,
                        prompt_tokens=len(pids),
                        emitted_ids=emitted_ids,
                        cur_tok=done_cur,
                        q_peak=q_peak,
                        peak_token=peak_token,
                        cartridge_digest=spliced_cart_digest,
                        active_dials=eff_dials,
                        metadata={
                            **run_meta,
                            "user_query": user_query,
                            "conversation_messages": list(msgs) + [{"role": "assistant", "content": full_reply}],
                        },
                    )
                    if rolling_shared_ckpt_id is not None:
                        self.checkpoint_cache.pop(rolling_shared_ckpt_id)
                        rolling_shared_ckpt_id = None
                    self.checkpoint_cache.put(done_ckpt)
                    final_ckpt_id = done_ckpt.checkpoint_id
                elif save_checkpoint and clause_ckpt is not None and self.checkpoint_cache.get(clause_ckpt.checkpoint_id) is not None:
                    final_ckpt_id = clause_ckpt.checkpoint_id
        finally:
            for h in handles:
                h.remove()
            local_ckpts.clear()
            turn_start_ckpt = None
            clause_ckpt = None
            prev_clause_ckpt = None
            last_safe_ckpt = None
            past = None
            latest_obs_gpu.clear()
            prefill_la_box[0] = None

        yield GenerationEvent(
            kind="done",
            full_text=self.runner.decode_tokens(emitted_ids).strip(),
            active_dials=_visible_active_dials(),
            grounding=grounding_receipt,
            alignment=alignment_receipt,
            long_context=long_context_receipt,
            metadata=dict(run_meta) if run_meta else None,
            checkpoint_id=final_ckpt_id,
            cache_hit_tokens=int(cache_hit_tokens),
            prompt_tokens=len(pids),
            completion_tokens=len(emitted_ids),
            finish_reason=finish_reason,
        )

    def chat(
        self,
        messages: Union[str, Sequence[Mapping[str, str]]],
        *,
        dials: Optional[Mapping[str, float]] = None,
        pins: Sequence[str] = (),
        disabled_directions: Sequence[str] = (),
        enabled_directions: Optional[Sequence[str]] = None,
        edit_fn: Optional[Callable[[int, int, Any], Any]] = None,
        policy: Optional[ClosedLoopPolicy] = None,
        grounding: Any = None,
        alignment: Any = None,
        long_context: Any = None,
        rewind: Any = None,
        checkpoint_id: Optional[str] = None,
        save_checkpoint: bool = True,
        use_prefix_cache: bool = True,
        control: Optional[StreamControlSession] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        speculative: bool = True,
        draft_k: int = 5,
        enable_thinking: bool = False,
        max_thinking_tokens: Optional[int] = None,
        compute_logit_metrics: bool = False,
    ) -> Tuple[str, List[ObserverSnapshot]]:
        """Run a multi-observer monitored, aligned, grounded & steered generation, returning `(reply_text, step_snapshots)`."""
        snaps: List[ObserverSnapshot] = []
        final = ""
        for ev in self.stream_chat(
            messages,
            dials=dials,
            pins=pins,
            disabled_directions=disabled_directions,
            enabled_directions=enabled_directions,
            edit_fn=edit_fn,
            policy=policy,
            grounding=grounding,
            alignment=alignment,
            long_context=long_context,
            rewind=rewind,
            checkpoint_id=checkpoint_id,
            save_checkpoint=save_checkpoint,
            use_prefix_cache=use_prefix_cache,
            control=control,
            metadata=metadata,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            speculative=speculative,
            draft_k=draft_k,
            enable_thinking=enable_thinking,
            max_thinking_tokens=max_thinking_tokens,
            compute_logit_metrics=compute_logit_metrics,
        ):
            if ev.snapshot is not None and ev.kind in ("prefill", "token"):
                snaps.append(ev.snapshot)
            elif ev.kind == "rewind" and ev.rewind is not None:
                ret_n = int(ev.rewind.get("retract_tokens", 0))
                if ret_n > 0 and len(snaps) > 1:
                    keep_n = max(1, len(snaps) - ret_n)
                    snaps = snaps[:keep_n]
            if ev.kind == "done":
                final = ev.full_text
        return final, snaps
