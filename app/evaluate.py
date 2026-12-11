import json
from pathlib import Path

from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.classifier import build_classifier, load_training_data

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "evaluation.json"


def evaluate() -> dict[str, object]:
    training_data = load_training_data()
    labels = training_data["category"]
    predictions = cross_val_predict(
        build_classifier(),
        training_data["text"],
        labels,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
    )
    report = classification_report(
        labels,
        predictions,
        labels=sorted(labels.unique()),
        output_dict=True,
        zero_division=0,
    )
    return {
        "method": "5-fold stratified cross-validation",
        "samples": len(training_data),
        "warning": (
            "Scores are based on a small synthetic demonstration dataset and "
            "do not establish real-world hiring validity."
        ),
        "metrics": report,
    }


if __name__ == "__main__":
    OUTPUT_PATH.write_text(
        json.dumps(evaluate(), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote cross-validation report to {OUTPUT_PATH}")
