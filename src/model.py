"""Model training and persistence."""

import joblib
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


def build_training_pipeline(preprocessor, model):
    """Combine preprocessing and model into a single pipeline."""
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def train_emotional_state_model(preprocessor, X, y):
    """Train a LogisticRegression model for emotional_state classification."""
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    pipeline = build_training_pipeline(preprocessor, model)
    pipeline.fit(X, y)
    return pipeline


def _fit_with_label_encoding(pipeline, X, y):
    """Fit pipeline while encoding labels to a contiguous 0..n_classes-1 range."""
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    pipeline.fit(X, y_encoded)
    pipeline.label_encoder = le
    return pipeline


def train_intensity_model(preprocessor, X, y):
    """Train an intensity classification model (1-5).

    Prefer XGBoost when installed; otherwise fall back to RandomForest.
    """

    if XGBClassifier is not None:
        model = XGBClassifier(
            objective="multi:softprob",
            # XGBoost expects classes in [0, num_class-1]
            num_class=len(set(y)),
            eval_metric="mlogloss",
            use_label_encoder=False,
            random_state=42,
        )
    else:
        warnings.warn(
            "xgboost is not installed; falling back to RandomForestClassifier for intensity predictions.",
            UserWarning,
        )
        model = RandomForestClassifier(n_estimators=100, random_state=42)

    pipeline = build_training_pipeline(preprocessor, model)
    pipeline = _fit_with_label_encoding(pipeline, X, y)
    return pipeline


def save_model(model, path: str):
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)
