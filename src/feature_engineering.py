"""Feature engineering utilities."""

import pandas as pd


def extract_basic_text_features(df: pd.DataFrame, text_col: str = "journal_text") -> pd.DataFrame:
    """Extract simple text-based numeric features."""
    df = df.copy()
    df["length"] = df[text_col].astype(str).str.len()
    df["word_count"] = df[text_col].astype(str).str.split().str.len()
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract simple text features")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output", required=True, help="Path to output CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = extract_basic_text_features(df)
    df.to_csv(args.output, index=False)
