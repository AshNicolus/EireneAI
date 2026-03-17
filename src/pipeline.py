"""Feature pipelines for text and metadata."""

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


def build_preprocessing_pipeline(
    text_col: str = "journal_text",
    numeric_cols=None,
    categorical_cols=None,
    tfidf_kwargs=None,
):
    """Build a preprocessing pipeline that combines TF-IDF text features with metadata."""

    if numeric_cols is None:
        numeric_cols = ["stress_level", "energy_level", "sleep_hours", "duration_min"]
    if categorical_cols is None:
        categorical_cols = ["time_of_day"]
    if tfidf_kwargs is None:
        tfidf_kwargs = {"max_features": 5000, "ngram_range": (1, 2), "stop_words": "english"}

    # Text pipeline: clean + TF-IDF
    text_pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(**tfidf_kwargs)),
        ]
    )

    # Numeric metadata: impute median + scale
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical metadata: impute most frequent + one-hot
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                # sklearn >= 1.2 uses sparse_output instead of sparse
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", text_pipeline, text_col),
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )

    return preprocessor
