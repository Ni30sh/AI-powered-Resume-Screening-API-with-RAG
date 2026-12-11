from fastapi.testclient import TestClient

from app.main import app
from app.retrieval import retrieve_relevant_chunks

client = TestClient(app)


def test_health_check() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_screen_returns_category_evidence_and_grounded_summary() -> None:
    response = client.post(
        "/screen",
        json={
            "resume_text": (
                "Built machine learning models with Python and scikit-learn. "
                "Created REST APIs using FastAPI."
            ),
            "job_description": (
                "Seeking a data scientist skilled in Python, machine learning, "
                "and predictive models."
            ),
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["predicted_category"] == "data_science"
    assert body["summary_source"] == "extractive"
    assert body["evidence"]
    assert "machine learning models" in body["summary"]
    assert 0 <= body["category_confidence"] <= 1
    assert abs(sum(body["category_probabilities"].values()) - 1) < 1e-6


def test_screen_rejects_blank_resume() -> None:
    response = client.post(
        "/screen",
        json={"resume_text": "  ", "job_description": "Python developer"},
    )

    assert response.status_code == 422


def test_retrieval_omits_nonmatching_passages() -> None:
    evidence = retrieve_relevant_chunks(
        "Managed Kubernetes clusters and automated cloud deployments.\n"
        "Designed responsive interfaces using React and CSS.",
        "Looking for Kubernetes and cloud automation experience.",
    )

    assert len(evidence) == 1
    assert "Kubernetes" in evidence[0]["text"]
    assert evidence[0]["relevance"] > 0
