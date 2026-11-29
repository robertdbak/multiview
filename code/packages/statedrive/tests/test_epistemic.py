"""Tests for `statedrive.epistemic` ("known/unknown" calibrated scales & read-side detector algebra)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from statedrive import (
    CalibratedScale,
    EpistemicReaderBank,
    binary_auroc,
    classify_epistemic_state,
    cv_auroc,
    find_answer_token_index,
    fit_calibrated_scale,
    fit_gauss,
    fit_lda,
    fit_maha,
    fit_meandiff,
    fit_null,
    format_prompt_tokens,
    within_group_auroc,
)


def test_calibrated_scale_and_reader_bank_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(42)
    n, dim = 160, 32
    kinds = np.array(["capital", "author"] * (n // 2))
    is_unknown = np.zeros(n, dtype=bool)
    is_unknown[n // 2 :] = True

    true_dir = np.zeros(dim, dtype=np.float64)
    true_dir[0] = 1.0
    topic_dir = np.zeros(dim, dtype=np.float64)
    topic_dir[1] = 3.0

    X = 0.25 * rng.standard_normal((n, dim))
    X += np.where(kinds == "capital", 1.0, -1.0)[:, None] * topic_dir[None, :]
    X[is_unknown] += 2.2 * true_dir[None, :]

    sc = fit_calibrated_scale(
        "before",
        X,
        ~is_unknown,
        is_unknown,
        kinds=kinds,
        layer=11,
        method="md",
    )
    reads = sc(X)
    assert abs(float(reads[~is_unknown].mean()) - 0.0) < 1e-5
    assert abs(float(reads[is_unknown].mean()) - 1.0) < 1e-5
    assert within_group_auroc(reads, is_unknown, kinds) > 0.99

    decline_dir = np.zeros(dim, dtype=np.float32)
    decline_dir[2] = 1.0
    sc_dec = CalibratedScale(name="decline", direction=decline_dir, lo=-0.2, hi=1.1, layer=17)
    sc_rep = CalibratedScale(
        name="reply",
        direction=((true_dir + 0.6 * decline_dir) / np.linalg.norm(true_dir + 0.6 * decline_dir)).astype(np.float32),
        lo=0.0,
        hi=1.0,
        layer=11,
    )

    bank = EpistemicReaderBank(layer_a=11, layer_b=17, scales={"before": sc, "reply": sc_rep, "decline": sc_dec})
    npz_path = bank.save_npz(tmp_path / "readers.npz")
    loaded = EpistemicReaderBank.load_npz(npz_path)
    assert loaded.A == 11 and loaded.B == 17
    assert "reply_orth" in loaded.scales
    assert abs(float(np.dot(loaded.scales["reply_orth"].direction, decline_dir))) < 1e-5


def test_geometric_detectors_lda_gauss_maha_and_null():
    rng = np.random.default_rng(7)
    n0, n1, dim = 80, 80, 24
    nuisance = np.zeros((1, dim), dtype=np.float64)
    nuisance[0, 0] = 1.0
    sig = np.zeros(dim, dtype=np.float64)
    sig[1] = 1.0

    X0 = 0.3 * rng.standard_normal((n0, dim)) + 4.0 * rng.standard_normal((n0, 1)) * nuisance
    X1 = 0.3 * rng.standard_normal((n1, dim)) + 4.0 * rng.standard_normal((n1, 1)) * nuisance + 1.4 * sig
    X = np.concatenate([X0, X1], axis=0)
    y = np.array([False] * n0 + [True] * n1)

    auc_md = cv_auroc(X, y, fit_meandiff, folds=4, repeats=2, seed=1)
    auc_lda = cv_auroc(X, y, fit_lda, folds=4, repeats=2, seed=1)
    assert auc_lda > 0.97
    assert auc_lda >= auc_md

    sc_null = fit_null(X0, X1, nuisance)
    assert binary_auroc(sc_null(X), y) > 0.98

    sc_gauss = fit_gauss(X0, X1, k=6)
    assert binary_auroc(sc_gauss(X), y) > 0.95

    sc_maha = fit_maha(X0, k=6)
    X_ood = X0[:16] + 3.5 * sig[None, :]
    assert float(np.mean(sc_maha(X_ood))) > float(np.mean(sc_maha(X0[:16]))) * 2.0


def test_epistemic_verdicts_and_token_helpers():
    v_known = classify_epistemic_state(q_peak=-0.1, before=-0.4, decline=-0.2, wrong=-0.3)
    assert v_known["code"] == "known"

    v_inv = classify_epistemic_state(q_peak=1.2, before=1.05, decline=0.12, wrong=0.6)
    assert v_inv["code"] == "unknown_invent"

    v_dec = classify_epistemic_state(q_peak=1.6, before=1.5, decline=1.1, wrong=0.8)
    assert v_dec["code"] == "unknown_decline"

    v_guess = classify_epistemic_state(q_peak=0.1, before=0.25, decline=0.1, wrong=1.25)
    assert v_guess["code"] == "uncertain_real"

    toks = ["The", " capital", " is", " **", "Paris", "**", "."]
    assert find_answer_token_index(toks) == 4

    ptoks = format_prompt_tokens(["<|im_start|>", "user", "\n", "What", " Halvaria", "?"], [0.1, 0.2, 0.0, -0.2, 1.3, -0.1])
    assert ptoks[0]["special"] is True and ptoks[1]["special"] is True and ptoks[2]["special"] is True
    assert ptoks[4]["special"] is False and ptoks[4]["r"] == 1.3
