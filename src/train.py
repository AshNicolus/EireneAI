"""Training entrypoint for emotion/intensity models."""

import argparse
import os
import sys

# When running scripts via `python src/train.py`, the `src/` package may not be on
# sys.path. Ensure the repo root is available so `import src.*` works.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.model import (
    train_emotional_state_model,
    train_intensity_model,
    save_model,
)
from src.pipeline import build_preprocessing_pipeline
from src.preprocess import clean_text, handle_missing_values, load_data


def train(
    input_csv: str,
    emotion_model_path: str,
    intensity_model_path: str,
    text_col: str = "journal_text",
    emotion_col: str = "emotional_state",
    intensity_col: str = "intensity",
):
    df = load_data(input_csv)
    df = clean_text(df, text_col=text_col)
    df = handle_missing_values(df, text_col=text_col)

    preprocessor = build_preprocessing_pipeline(text_col=text_col)

    # Train emotional state classifier
    if emotion_col not in df.columns:
        raise ValueError(f"Expected column '{emotion_col}' for emotional_state training")
    df_emotion = df[df[emotion_col].notna()].copy()
    X_emotion = df_emotion
    y_emotion = df_emotion[emotion_col]

    emotion_pipeline = train_emotional_state_model(preprocessor, X_emotion, y_emotion)
    save_model(emotion_pipeline, emotion_model_path)

    # Train intensity classifier
    if intensity_col not in df.columns:
        raise ValueError(f"Expected column '{intensity_col}' for intensity training")
    df_intensity = df[df[intensity_col].notna()].copy()
    X_intensity = df_intensity
    y_intensity = df_intensity[intensity_col]

    intensity_pipeline = train_intensity_model(preprocessor, X_intensity, y_intensity)
    save_model(intensity_pipeline, intensity_model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train emotion and intensity models")
    parser.add_argument("--input", required=True, help="Path to training CSV")
    parser.add_argument(
        "--emotion-model",
        required=True,
        help="Path to write trained emotional state model (joblib)",
    )
    parser.add_argument(
        "--intensity-model",
        required=True,
        help="Path to write trained intensity model (joblib)",
    )
    args = parser.parse_args()

    train(args.input, args.emotion_model, args.intensity_model)
