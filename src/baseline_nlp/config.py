from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    random_seed: int
    test_size: float
    selection_metric: str
    dataset_path: Path
    outputs_dir: Path
    tfidf: dict
    models: dict


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> ProjectConfig:
    root = project_root()
    target = Path(config_path) if config_path else root / "configs" / "defaults.json"
    with target.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    return ProjectConfig(
        random_seed=raw["random_seed"],
        test_size=raw["test_size"],
        selection_metric=raw["selection_metric"],
        dataset_path=root / raw["dataset_path"],
        outputs_dir=root / raw["outputs_dir"],
        tfidf=raw["tfidf"],
        models=raw["models"],
    )
