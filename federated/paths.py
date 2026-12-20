"""Single source of truth for repo paths (use this everywhere in `federated/`)."""

from pathlib import Path

# Repository root (parent of the `federated/` package)
REPO_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = REPO_ROOT / "pfe-dataset-main"
CLEAN_CSV: Path = DATA_DIR / "iot_dataset_clean.csv"
RAW_CSV: Path = DATA_DIR / "iot_dataset_raw.csv"

# FL outputs (create on demand)
REPORTS_FL: Path = Path(__file__).resolve().parents[0] / "reports"