from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from baseline_nlp.config import ProjectConfig, load_config, project_root
from baseline_nlp.dataset import ensure_dataset
from baseline_nlp.evaluation import (
    evaluate_predictions,
    save_best_model,
    save_class_distribution,
    save_comparison_table,
    save_confusion_matrix_figure,
    save_dataset_profile,
    save_metrics_json,
    save_results_summary,
    save_sample_predictions,
    save_text_length_distribution,
)
from baseline_nlp.modeling import build_model_pipelines


def _docs_figure_path(filename: str) -> Path:
    return project_root() / "docs" / "figures" / filename


def run_pipeline(config: ProjectConfig | None = None) -> dict:
    active_config = config or load_config()
    ensure_dataset(active_config.dataset_path, seed=active_config.random_seed)
    frame = pd.read_csv(active_config.dataset_path)

    profile = save_dataset_profile(frame, active_config.outputs_dir / "metrics" / "dataset_profile.json")
    save_class_distribution(
        frame,
        active_config.outputs_dir / "figures" / "class_distribution.png",
        _docs_figure_path("class_distribution.png"),
    )
    save_text_length_distribution(
        frame,
        active_config.outputs_dir / "figures" / "text_length_distribution.png",
        _docs_figure_path("text_length_distribution.png"),
    )

    train_frame, test_frame = train_test_split(
        frame,
        test_size=active_config.test_size,
        random_state=active_config.random_seed,
        stratify=frame["label"],
    )

    pipelines = build_model_pipelines(active_config.models, active_config.tfidf)
    model_metrics: dict[str, dict[str, float]] = {}
    fitted_models = {}

    for model_name, pipeline in pipelines.items():
        pipeline.fit(train_frame["text"], train_frame["label"])
        predicted_labels = pipeline.predict(test_frame["text"])
        predicted_probabilities = pipeline.predict_proba(test_frame["text"])[:, 1]

        model_metrics[model_name] = evaluate_predictions(
            test_frame["label"],
            predicted_labels,
            predicted_probabilities,
        )
        fitted_models[model_name] = pipeline

        save_confusion_matrix_figure(
            test_frame["label"],
            predicted_labels,
            model_name,
            active_config.outputs_dir / "figures" / f"confusion_matrix_{model_name}.png",
            _docs_figure_path(f"confusion_matrix_{model_name}.png"),
        )

    save_metrics_json(model_metrics, active_config.outputs_dir / "metrics" / "model_metrics.json")
    comparison = save_comparison_table(
        model_metrics,
        active_config.outputs_dir / "metrics" / "model_comparison.csv",
    )
    save_results_summary(profile, comparison, active_config.outputs_dir / "metrics" / "results_summary.md")

    selected_model_name = comparison.iloc[0]["model"]
    best_model = fitted_models[selected_model_name]
    save_best_model(best_model, active_config.outputs_dir / "model" / "best_model.joblib")
    save_sample_predictions(best_model, active_config.outputs_dir / "metrics" / "sample_predictions.csv")

    return {
        "dataset_path": str(active_config.dataset_path),
        "profile": profile,
        "metrics": model_metrics,
        "best_model": selected_model_name,
    }


def run_end_to_end_with_console_story(config_path: str | None = None) -> dict:
    config = load_config(config_path)
    print("Step 1: ensuring the dataset exists with a fixed random seed...")
    print(f"Dataset path: {config.dataset_path}")
    print("Step 2: training and evaluating both baseline models...")
    result = run_pipeline(config)
    print("Step 3: writing metrics, plots, and the saved model artifact...")
    print(f"Best model by {config.selection_metric}: {result['best_model']}")
    print("Artifacts written to:")
    print(f"- {config.outputs_dir / 'metrics'}")
    print(f"- {config.outputs_dir / 'figures'}")
    print(f"- {config.outputs_dir / 'model'}")
    return result
