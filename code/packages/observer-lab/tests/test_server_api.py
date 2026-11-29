"""FastAPI REST API integration tests for `observer-lab` (skipped automatically when fastapi/httpx are absent)."""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from observer_lab.server import create_app  # noqa: E402


def test_server_preset_audit_score_new_and_export() -> None:
    client = TestClient(create_app())

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_pre = client.get("/api/presets")
    assert r_pre.status_code == 200
    preset_ids = [p["dataset_id"] for p in r_pre.json()["presets"]]
    assert "openproblems_cite_modality" in preset_ids
    assert "openproblems_op3_perturbation" in preset_ids

    r_sess = client.post("/api/sessions/from-preset/openproblems_cite_modality")
    assert r_sess.status_code == 200
    sess = r_sess.json()
    assert sess["extra_meta"]["holdout_available"] is True
    assert sess["extra_meta"]["holdout_n_rows"] == 120

    r_aud = client.post(
        "/api/audit",
        json={
            "session_id": sess["session_id"],
            "study_name": "op_cite_api_test",
            "mode": "predict",
            "observers": sess["suggested_observers"],
            "target_columns": sess["suggested_targets"],
            "batch_groups_column": sess["suggested_batch_groups"],
            "cv_strategy": "holdout",
        },
    )
    assert r_aud.status_code == 200
    rep = r_aud.json()
    assert rep["recipe"]["m_eff"] == 3
    assert "GEX_RNA" in rep["observer_snr"]

    # Score built-in unseen OpenProblems.bio BMMC held-out cohort (all observers + solo-GEX fallback + CSV download)
    r_ho = client.post(
        "/api/score-holdout",
        json={"session_id": sess["session_id"], "operation": "predict"},
    )
    assert r_ho.status_code == 200
    ho = r_ho.json()
    assert ho["source"] == "built_in_holdout"
    assert ho["n_rows"] == 120
    assert ho["evaluation"] is not None and ho["evaluation"]["r2"] > 0.4
    assert ho["eval_scatter"] is not None and len(ho["eval_scatter"]["actual"]) == 120
    assert ho["extreme_state_alerts"] >= 1
    assert ho["observer_disagreement_alerts"] >= 1

    r_ho_solo = client.post(
        "/api/score-holdout",
        json={"session_id": sess["session_id"], "operation": "predict", "active_observers": ["GEX_RNA"]},
    )
    assert r_ho_solo.status_code == 200
    assert r_ho_solo.json()["observers_used"] == ["GEX_RNA"]

    r_ho_csv = client.get(f"/api/sessions/{sess['session_id']}/holdout.csv")
    assert r_ho_csv.status_code == 200 and b"BMMC_TEST_0000" in r_ho_csv.content and b"CD3_ADT" in r_ho_csv.content

    # Score brand-new CSV with only GEX_RNA columns present
    gex_cols = rep["recipe"]["channel_names"]["GEX_RNA"]
    csv_lines = ["sample_id," + ",".join(gex_cols)]
    for i in range(5):
        csv_lines.append(f"NEW_{i}," + ",".join(str(0.5 * (j + 1)) for j in range(len(gex_cols))))
    r_score = client.post(
        "/api/score-new",
        data={"session_id": sess["session_id"], "operation": "predict", "active_observers": "GEX_RNA"},
        files={"files": ("new_cells.csv", ("\n".join(csv_lines) + "\n").encode("utf-8"), "text/csv")},
    )
    assert r_score.status_code == 200
    sc = r_score.json()
    assert sc["n_rows"] == 5
    r_dl = client.get(sc["download_url"])
    assert r_dl.status_code == 200 and b"pred_CD3_ADT" in r_dl.content

    r_typ = client.get(f"/api/sessions/{sess['session_id']}/report.typ")
    assert r_typ.status_code == 200 and "#set document" in r_typ.text
    assert "= Results on Held-Out / Provided Data" in r_typ.text
    assert "figures/deployment_results.svg" in r_typ.text

    r_zip = client.get(f"/api/sessions/{sess['session_id']}/bundle.zip")
    assert r_zip.status_code == 200 and len(r_zip.content) > 500


def test_server_openproblems_op3_holdout_translation() -> None:
    client = TestClient(create_app())
    r_sess = client.post("/api/sessions/from-preset/openproblems_op3_perturbation")
    assert r_sess.status_code == 200
    sess = r_sess.json()
    assert sess["extra_meta"]["holdout_available"] is True
    assert sess["extra_meta"]["holdout_n_rows"] == 80

    r_aud = client.post(
        "/api/audit",
        json={
            "session_id": sess["session_id"],
            "study_name": "op3_api_test",
            "mode": "translate",
            "observers": sess["suggested_observers"],
            "target_columns": [],
            "cv_strategy": "holdout",
        },
    )
    assert r_aud.status_code == 200

    r_tr = client.post(
        "/api/score-holdout",
        json={
            "session_id": sess["session_id"],
            "operation": "translate",
            "target_observer": "Myeloid_cells",
        },
    )
    assert r_tr.status_code == 200
    tr = r_tr.json()
    assert tr["n_rows"] == 80
    assert tr["target_observer"] == "Myeloid_cells"
    assert "Myeloid_cells" not in tr["observers_used"]
    assert tr["evaluation"] is not None and tr["evaluation"]["r2"] > 0.3
    assert tr["eval_scatter"] is not None and len(tr["eval_scatter"]["actual"]) == 80

    r_csv = client.get(f"/api/sessions/{sess['session_id']}/holdout.csv")
    assert r_csv.status_code == 200 and b"OP3_TEST_000" in r_csv.content
