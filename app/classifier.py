from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "training_data.csv"


def load_training_data() -> pd.DataFrame:
    training_data = pd.read_csv(DATA_PATH)
    if not {"text", "category"}.issubset(training_data.columns):
        raise ValueError(f"Training data must include text and category: {DATA_PATH}")
    if training_data.empty or training_data[["text", "category"]].isna().any().any():
        raise ValueError(f"Training data is empty or malformed: {DATA_PATH}")
    training_data["text"] = training_data["text"].astype(str).str.strip()
    training_data["category"] = training_data["category"].astype(str).str.strip()
    if (
        (training_data[["text", "category"]] == "").any().any()
        or training_data["category"].nunique() < 2
    ):
        raise ValueError(f"Training data is empty or malformed: {DATA_PATH}")
    return training_data


def build_classifier() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    )


@lru_cache(maxsize=1)
def _load_model() -> Pipeline:
    training_data = load_training_data()
    model = build_classifier()
    model.fit(training_data["text"], training_data["category"])
    return model


def predict_category(text: str) -> dict[str, object]:
    """Return an informational skill-category prediction and class probabilities."""
    model = _load_model()
    probabilities = model.predict_proba([text])[0]
    classes = model.named_steps["classifier"].classes_
    ranked = sorted(
        zip(classes, probabilities, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )
    return {
        "category": str(ranked[0][0]),
        "confidence": float(ranked[0][1]),
        "probabilities": {
            str(category): float(probability)
            for category, probability in ranked
        },
    }
