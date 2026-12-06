"""Train and save the TF-IDF + Naive Bayes message trust model from a CSV dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.classifier import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    load_dataset,
    save_model,
    train_model,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train the Fake vs. Real News & SMS Scam Checker model."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to CSV dataset (built-in messages.csv or Kaggle spam/fake-news CSV).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the trained joblib model.",
    )
    args = parser.parse_args()

    df = load_dataset(args.dataset)
    model = train_model(df, dataset_name=args.dataset.name)
    saved_path = save_model(model, args.output)

    m = model.metrics
    print(f"Trained on {len(df)} messages ({m.suspicious_count} suspicious, {m.legitimate_count} legitimate)")
    print(f"Holdout Accuracy: {m.accuracy:.1%} | Precision: {m.precision:.1%} | Recall: {m.recall:.1%} | F1: {m.f1:.1%}")
    print(f"Saved model to: {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
