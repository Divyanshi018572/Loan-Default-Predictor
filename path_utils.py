from __future__ import annotations

from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PIPELINE_DIR = PROJECT_ROOT / "pipeline"
DEFAULT_RAW_FILE = "accepted_2007_to_2018Q4.csv"


def ensure_project_dirs() -> None:
    for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PIPELINE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def get_raw_data_path(filename: str = DEFAULT_RAW_FILE) -> Path:
    ensure_project_dirs()
    return RAW_DATA_DIR / filename


def locate_raw_data(explicit_path: Optional[str] = None) -> Path:
    ensure_project_dirs()
    if explicit_path:
        path = Path(explicit_path)
        if path.exists():
            return path

    env_path = Path(str(Path.cwd())) / DEFAULT_RAW_FILE
    if env_path.exists():
        return env_path

    candidate = get_raw_data_path()
    if candidate.exists():
        return candidate

    csv_files = list(RAW_DATA_DIR.glob("*.csv"))
    if len(csv_files) == 1:
        return csv_files[0]

    raise FileNotFoundError(
        "Raw dataset not found. Download accepted_2007_to_2018Q4.csv from Kaggle and place it in data/raw/."
    )


def processed_path(filename: str) -> Path:
    ensure_project_dirs()
    return PROCESSED_DATA_DIR / filename


def model_path(filename: str) -> Path:
    ensure_project_dirs()
    return MODELS_DIR / filename


def output_path(filename: str) -> Path:
    ensure_project_dirs()
    return OUTPUTS_DIR / filename
