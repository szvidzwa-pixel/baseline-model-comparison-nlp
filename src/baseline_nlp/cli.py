from __future__ import annotations

import argparse

import joblib

from baseline_nlp.config import load_config
from baseline_nlp.dataset import ensure_dataset
from baseline_nlp.pipeline import run_end_to_end_with_console_story, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Baseline model comparison and reproducible NLP deployment."
    )
    parser.add_argument("--config", default=None, help="Optional path to a config JSON file.")

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("run", help="Run the full dataset generation, training, and evaluation workflow.")
    subparsers.add_parser("train", help="Alias for the full training and evaluation workflow.")
    subparsers.add_parser("generate-data", help="Generate the reproducible local benchmark dataset.")

    predict_parser = subparsers.add_parser("predict", help="Predict on a new text message.")
    predict_parser.add_argument("--text", required=True, help="Message text to classify.")
    return parser


def _predict(text: str, config_path: str | None) -> int:
    config = load_config(config_path)
    model_path = config.outputs_dir / "model" / "best_model.joblib"
    if not model_path.exists():
        print("Saved model not found. Run `python main.py` or `python run_end_to_end.py` first.")
        return 1

    model = joblib.load(model_path)
    probability = float(model.predict_proba([text])[0][1])
    label = model.predict([text])[0]
    print(f"predicted_label: {label}")
    print(f"spam_probability: {probability:.4f}")
    print(f"text: {text}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        run_end_to_end_with_console_story(args.config)
        return 0

    if args.command in {"run", "train"}:
        run_end_to_end_with_console_story(args.config)
        return 0

    if args.command == "generate-data":
        config = load_config(args.config)
        result = ensure_dataset(config.dataset_path, seed=config.random_seed)
        print(f"dataset_path: {result.path}")
        print(f"rows: {result.row_count}")
        print(f"ham_count: {result.ham_count}")
        print(f"spam_count: {result.spam_count}")
        return 0

    if args.command == "predict":
        return _predict(args.text, args.config)

    parser.print_help()
    return 1
