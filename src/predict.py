"""Prediction script."""

import os
import sys

import pandas as pd

# When running scripts via `python src/predict.py`, the `src/` package may not be on
# sys.path. Ensure the repo root is available so `import src.*` works.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.model import load_model
from src.preprocess import clean_text, handle_missing_values


def _proba_columns(prefix: str, classes):
    return [f"{prefix}_proba_{cls}" for cls in classes]


def predict(
    input_csv: str,
    emotion_model_path: str,
    intensity_model_path: str,
    output_csv: str,
    text_col: str = "journal_text",
):
    df = pd.read_csv(input_csv)
    df = clean_text(df, text_col=text_col)
    df = handle_missing_values(df, text_col=text_col)

    emotion_pipeline = load_model(emotion_model_path)
    intensity_pipeline = load_model(intensity_model_path)

    # Emotion predictions
    emotion_proba = emotion_pipeline.predict_proba(df)
    emotion_classes = emotion_pipeline.named_steps["model"].classes_
    if hasattr(emotion_pipeline, "label_encoder"):
        emotion_classes = emotion_pipeline.label_encoder.inverse_transform(emotion_classes)
    df[[* _proba_columns("emotion", emotion_classes)]] = emotion_proba
    emotion_pred = emotion_pipeline.predict(df)
    if hasattr(emotion_pipeline, "label_encoder"):
        emotion_pred = emotion_pipeline.label_encoder.inverse_transform(emotion_pred)
    df["emotion_pred"] = emotion_pred

    # Intensity predictions
    intensity_proba = intensity_pipeline.predict_proba(df)
    intensity_classes = intensity_pipeline.named_steps["model"].classes_
    if hasattr(intensity_pipeline, "label_encoder"):
        intensity_classes = intensity_pipeline.label_encoder.inverse_transform(intensity_classes)
    df[[* _proba_columns("intensity", intensity_classes)]] = intensity_proba
    intensity_pred = intensity_pipeline.predict(df)
    if hasattr(intensity_pipeline, "label_encoder"):
        intensity_pred = intensity_pipeline.label_encoder.inverse_transform(intensity_pred)
    df["intensity_pred"] = intensity_pred

    df.to_csv(output_csv, index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate predictions")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument(
        "--emotion-model", required=True, help="Path to emotional state model file"
    )
    parser.add_argument(
        "--intensity-model", required=True, help="Path to intensity model file"
    )
    parser.add_argument("--output", required=True, help="Path to output CSV")
    args = parser.parse_args()

    predict(args.input, args.emotion_model, args.intensity_model, args.output)
