from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(y_true, y_pred, y_proba) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label="spam")), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label="spam")), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label="spam")), 4),
        "roc_auc": round(float(roc_auc_score((y_true == "spam").astype(int), y_proba)), 4),
        "pr_auc": round(float(average_precision_score((y_true == "spam").astype(int), y_proba)), 4),
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_dataset_profile(frame: pd.DataFrame, destination: Path) -> dict:
    profile = {
        "row_count": int(len(frame)),
        "ham_count": int((frame["label"] == "ham").sum()),
        "spam_count": int((frame["label"] == "spam").sum()),
        "spam_rate": round(float((frame["label"] == "spam").mean()), 4),
        "avg_text_length": round(float(frame["text"].str.len().mean()), 2),
    }
    _write_json(destination, profile)
    return profile


def save_comparison_table(metrics: dict[str, dict[str, float]], destination: Path) -> pd.DataFrame:
    table = pd.DataFrame.from_dict(metrics, orient="index").reset_index(names="model")
    table = table.sort_values(by=["f1", "recall", "precision"], ascending=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    return table


def save_metrics_json(metrics: dict[str, dict[str, float]], destination: Path) -> None:
    _write_json(destination, metrics)


def save_results_summary(
    profile: dict,
    comparison: pd.DataFrame,
    destination: Path,
) -> None:
    best_row = comparison.iloc[0]
    lines = [
        "# Results Summary",
        "",
        "## Dataset",
        "",
        f"- Total rows: `{profile['row_count']}`",
        f"- Ham messages: `{profile['ham_count']}`",
        f"- Spam messages: `{profile['spam_count']}`",
        f"- Spam rate: `{profile['spam_rate']}`",
        f"- Average text length: `{profile['avg_text_length']}` characters",
        "",
        "## Best Model",
        "",
        f"- Selected model: `{best_row['model']}`",
        f"- Accuracy: `{best_row['accuracy']}`",
        f"- Precision: `{best_row['precision']}`",
        f"- Recall: `{best_row['recall']}`",
        f"- F1: `{best_row['f1']}`",
        f"- ROC-AUC: `{best_row['roc_auc']}`",
        f"- PR-AUC: `{best_row['pr_auc']}`",
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_sample_predictions(model, destination: Path) -> None:
    sample_texts = [
        "free cash reward available now text CLAIM to win",
        "can you send the project update before class",
        "urgent claim your shopping voucher immediately",
        "i left the charger on your desk",
    ]
    predictions = []
    probabilities = model.predict_proba(sample_texts)[:, 1]
    labels = model.predict(sample_texts)
    for text, label, probability in zip(sample_texts, labels, probabilities):
        predictions.append(
            {
                "text": text,
                "predicted_label": label,
                "spam_probability": round(float(probability), 4),
            }
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).to_csv(destination, index=False)


def save_class_distribution(frame: pd.DataFrame, destination: Path, docs_destination: Path) -> None:
    counts = frame["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot(kind="bar", color=["#6baed6", "#fb6a4a"], ax=ax)
    ax.set_title("SMS Label Distribution")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    docs_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(destination, docs_destination)
    plt.close(fig)


def save_text_length_distribution(frame: pd.DataFrame, destination: Path, docs_destination: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    frame["text"].str.len().plot(kind="hist", bins=20, color="#3182bd", ax=ax)
    ax.set_title("Text Length Distribution")
    ax.set_xlabel("Character count")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    docs_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(destination, docs_destination)
    plt.close(fig)


def save_confusion_matrix_figure(
    y_true,
    y_pred,
    model_name: str,
    destination: Path,
    docs_destination: Path,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1], labels=["ham", "spam"])
    ax.set_yticks([0, 1], labels=["ham", "spam"])

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, int(matrix[row, column]), ha="center", va="center", color="black")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    docs_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(destination, docs_destination)
    plt.close(fig)


def save_best_model(model, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
