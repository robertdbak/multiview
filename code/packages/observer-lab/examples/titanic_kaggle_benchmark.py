"""Classic Kaggle Titanic (`yasserh/titanic-dataset`) showcase using `observer-lab` out-of-the-box.

Zero custom pre-processing, zero manual imputation, zero feature picking, zero forced `k`:
`observer_lab.load_files("Titanic-Dataset.csv")` + `ObserverStudy(cv_strategy="kfold").fit(deck)`.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import observer_lab as ol
from observer_lab.cli import main as cli_main

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
CSV_PATH = DATA_DIR / "Titanic-Dataset.csv"
CONFIG_PATH = HERE / "titanic_study.toml"
STUDY_OUT_DIR = DATA_DIR / "titanic_study_bundle"


def ensure_kaggle_titanic_csv(csv_path: Path = CSV_PATH) -> Path:
    """Download `yasserh/titanic-dataset` (`Titanic-Dataset.csv`) via Kaggle CLI if not present."""
    if csv_path.is_file():
        return csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", "yasserh/titanic-dataset", "-p", str(csv_path.parent), "--unzip"],
        check=True,
    )
    return csv_path


def main() -> None:
    ensure_kaggle_titanic_csv()
    t0 = time.perf_counter()
    cli_main(["audit", "--config", str(CONFIG_PATH), "--out", str(STUDY_OUT_DIR)])
    elapsed = time.perf_counter() - t0
    rec = ol.ObserverRecipe.load(STUDY_OUT_DIR / "observer_recipe.json")
    print(f"\nCompleted Titanic study via {CONFIG_PATH.name} in {elapsed:.2f}s (K={rec.k_shared}, M_eff={rec.m_eff})")


if __name__ == "__main__":
    main()
