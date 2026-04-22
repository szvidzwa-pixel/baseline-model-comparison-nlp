import pandas as pd

from baseline_nlp.config import load_config
from baseline_nlp.dataset import ensure_dataset
from baseline_nlp.pipeline import run_pipeline


def test_dataset_generation_is_deterministic(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    ensure_dataset(first, seed=42)
    ensure_dataset(second, seed=42)
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")


def test_pipeline_runs_and_writes_outputs(tmp_path):
    config = load_config()
    dataset_path = tmp_path / "sms_spam_dataset.csv"
    outputs_dir = tmp_path / "outputs"
    adjusted = config.__class__(
        random_seed=config.random_seed,
        test_size=config.test_size,
        selection_metric=config.selection_metric,
        dataset_path=dataset_path,
        outputs_dir=outputs_dir,
        tfidf=config.tfidf,
        models=config.models,
    )

    result = run_pipeline(adjusted)
    assert result["best_model"] in {"multinomial_nb", "logistic_regression"}
    assert (outputs_dir / "metrics" / "model_metrics.json").exists()
    assert (outputs_dir / "metrics" / "model_comparison.csv").exists()
    comparison = pd.read_csv(outputs_dir / "metrics" / "model_comparison.csv")
    assert set(comparison["model"]) == {"multinomial_nb", "logistic_regression"}
