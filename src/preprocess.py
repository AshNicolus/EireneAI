"""Preprocessing utilities."""

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_text(df: pd.DataFrame, text_col: str = "journal_text") -> pd.DataFrame:
    df = df.copy()
    df[text_col] = (
        df[text_col]
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    return df


def handle_missing_values(
    df: pd.DataFrame,
    text_col: str = "journal_text",
    metadata_cols=None,
) -> pd.DataFrame:
    """Handle missing values in text and metadata.

    - Ensure text is a string.
    - Fill numeric metadata missing values with median.
    - Fill categorical metadata missing values with mode.
    """
    df = df.copy()

    # Text field is required; drop rows where text is missing/null
    df = df[df[text_col].notna()].copy()
    df[text_col] = df[text_col].astype(str)

    if metadata_cols is None:
        metadata_cols = [
            "stress_level",
            "energy_level",
            "sleep_hours",
            "time_of_day",
            "duration_min",
        ]

    numeric_cols = [
        "stress_level",
        "energy_level",
        "sleep_hours",
        "duration_min",
    ]
    categorical_cols = ["time_of_day"]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode().iat[0] if not df[col].mode().empty else "")

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess dataset")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output", required=True, help="Path to output CSV")
    args = parser.parse_args()

    df = load_data(args.input)
    df = clean_text(df)
    df = handle_missing_values(df)
    df.to_csv(args.output, index=False)
