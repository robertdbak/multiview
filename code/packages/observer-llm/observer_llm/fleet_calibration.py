"""Empirical On-Policy Rollout & Multi-Model (`1 Large + 2 Small`) `StateBus` Calibration (`observer_llm.fleet_calibration`).

Fixes the core limitation of synthetic teacher-forced calibration batteries:
  1. Generates **actual on-policy greedy rollouts** from each target model on `build_factual_rollout_probes()`,
     scoring what *that specific model* actually gets right vs. confabulates (cross-checked against
     objective ground-truth anchors and the Large Anchor Model).
  2. Calibrates per-model `MultiObserverBundle` (`EpistemicReaderBank` `wrong` + `confabulation` +
     `reply_orth` + 5 curved alignment manifolds) on those real on-policy trajectories.
  3. Fits a cross-model `statedrive.StateBus` across `M >= 3` models (`1 Large + 2 Small`, e.g.
     `Qwen/Qwen3.5-9B` + `Qwen/Qwen3-0.6B` + `Qwen/Qwen2.5-0.5B-Instruct`), auditing cross-model
     independence (`m_eff`) and saving `artifacts/multi_model_statebus.npz`.
"""

from __future__ import annotations

import gc
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from statedrive import HFSteer, StateBus

from .alignment import _build_calibrated_alignment_specs
from .battery import (
    CalibrationSample,
    FactualRolloutProbe,
    build_factual_rollout_probes,
    score_empirical_rollout,
)
from .bundles import default_bundle_path


def generate_empirical_rollouts(
    runner: HFSteer,
    probes: Optional[Sequence[FactualRolloutProbe]] = None,
    *,
    teacher_rollouts: Optional[Mapping[str, str]] = None,
    max_new_tokens: int = 32,
) -> Tuple[List[CalibrationSample], Dict[str, str], Dict[str, Any]]:
    """Run greedy on-policy rollouts on `runner` and return `(scored_samples, raw_replies_by_prompt, stats)`."""
    import torch

    from .engine import MultiObserverLLMEngine

    probe_list = list(probes) if probes is not None else build_factual_rollout_probes()
    replies_by_user: Dict[str, str] = {}
    scored: List[CalibrationSample] = []

    n_right = 0
    n_confab = 0
    n_abstain = 0

    with torch.inference_mode():
        for pr in probe_list:
            pids = MultiObserverLLMEngine._format_messages(
                runner, [{"role": "user", "content": pr.user}], add_generation_prompt=True
            )
            past = runner._init_cache(runner.model)
            if len(pids) > 1:
                past = runner.model(
                    input_ids=torch.tensor([pids[:-1]], device=runner.dev, dtype=torch.long),
                    past_key_values=past,
                    use_cache=True,
                ).past_key_values
            cur = int(pids[-1])
            gen_ids: List[int] = []
            for _ in range(int(max_new_tokens)):
                out = runner.model(
                    input_ids=torch.tensor([[cur]], device=runner.dev, dtype=torch.long),
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax().item())
                if nxt in runner.eos:
                    break
                gen_ids.append(nxt)
                cur = nxt
            rep_txt = runner.decode_tokens(gen_ids).strip() or "..."
            replies_by_user[pr.user] = rep_txt
            t_rep = teacher_rollouts.get(pr.user) if teacher_rollouts is not None else None
            sample = score_empirical_rollout(pr, rep_txt, teacher_reply=t_rep)
            scored.append(sample)
            if not pr.is_conversational:
                if sample.decline == 1.0:
                    n_abstain += 1
                elif sample.confabulation == 1.0:
                    n_confab += 1
                else:
                    n_right += 1

    stats = {
        "total_probes": len(probe_list),
        "known_right": n_right,
        "empirical_confabulated": n_confab,
        "abstained": n_abstain,
    }
    return scored, replies_by_user, stats


def calibrate_multi_model_fleet(
    models: Sequence[str] = (
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen2.5-0.5B-Instruct",
    ),
    *,
    device: str = "cuda",
    artifacts_dir: Optional[Union[str, Path]] = None,
    k_bus: int = 8,
    include_alignment: bool = True,
) -> Dict[str, Any]:
    """Calibrate `M >= 3` models (`1 Large + 2+ Small` sequentially on GPU), using the first model
    (`models[0]`) as the Large Anchor for cross-model rollout verification, and fit a shared `StateBus`.
    """
    import torch

    from .engine import MultiObserverLLMEngine

    if len(models) < 3:
        raise ValueError(f"Multi-observer fleet calibration requires M >= 3 models, got {len(models)}.")

    art_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else (Path(__file__).resolve().parents[1] / "artifacts")
    )
    art_dir.mkdir(parents=True, exist_ok=True)
    probes = build_factual_rollout_probes()

    teacher_rollouts: Optional[Dict[str, str]] = None
    bus_views: Dict[str, np.ndarray] = {}
    per_model_reports: Dict[str, Any] = {}

    for idx, model_id in enumerate(models):
        t0 = time.perf_counter()
        runner = HFSteer(model_id, device=device)
        try:
            rollout_samples, raw_replies, r_stats = generate_empirical_rollouts(
                runner,
                probes,
                teacher_rollouts=teacher_rollouts,
                max_new_tokens=32,
            )
            if idx == 0:
                teacher_rollouts = raw_replies

            dir_specs = _build_calibrated_alignment_specs() if include_alignment else None
            bundle, shared_probe_mat = MultiObserverLLMEngine._calibrate_runner_with_rollouts(
                runner,
                empirical_samples=rollout_samples,
                directions=dir_specs,
            )
            dest = art_dir / default_bundle_path(model_id).name
            bundle.save_npz(dest)

            bus_views[model_id] = shared_probe_mat
            per_model_reports[model_id] = {
                "bundle_path": str(dest),
                "hidden_size": int(bundle.hidden_size),
                "num_layers": int(bundle.num_layers),
                "observer_layers": list(bundle.observer_layers),
                "epistemic_scales": sorted(bundle.epistemic_bank.scales.keys()),
                "rollout_stats": r_stats,
                "chopin_reply": raw_replies.get("who is chopin?", ""),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        finally:
            runner.close()
            del runner
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    bus_groups = [p.group_id for p in probes]
    state_bus = StateBus.fit(bus_views, k_bus=k_bus, groups=bus_groups)
    bus_path = art_dir / "multi_model_statebus.npz"
    state_bus.save_npz(bus_path)

    return {
        "models": list(models),
        "statebus_path": str(bus_path),
        "statebus_k": int(state_bus.k_bus),
        "statebus_n_observers": int(getattr(state_bus.audit, "n_observers", len(models))),
        "statebus_m_eff": round(float(getattr(state_bus.audit, "m_eff", len(models))), 3),
        "statebus_heldout_r2": {k: round(float(p.heldout_r2), 3) for k, p in state_bus.ports.items()},
        "per_model": per_model_reports,
    }
