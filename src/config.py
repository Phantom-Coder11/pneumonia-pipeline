"""Loads settings from params.yaml so the rest of the code never hard-codes numbers."""
from pathlib import Path
import yaml


def load_config(path: str = "params.yaml") -> dict:
    """Read params.yaml and return it as a normal Python dictionary."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dirs(cfg: dict) -> None:
    """Create the output folders (like artifacts/) if they do not exist yet."""
    for key in ("model_out", "metrics_out", "confusion_out"):
        Path(cfg["paths"][key]).parent.mkdir(parents=True, exist_ok=True)
