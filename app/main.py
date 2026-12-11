from fastapi import FastAPI, HTTPException

from app.classifier import predict_category
from app.generation import generate_summary
from app.retrieval import retrieve_relevant_chunks
from app.schemas import ScreeningRequest, ScreeningResponse

app = FastAPI(
    title="Smart Candidate Screening API",
    description=(
        "Predicts a resume skill category and returns job-relevant resume "
        "evidence with a grounded summary. Predictions are informational and "
        "must not be used as the sole basis for employment decisions."
    ),
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/screen", response_model=ScreeningResponse)
def screen_candidate(request: ScreeningRequest) -> ScreeningResponse:
    try:
        prediction = predict_category(request.resume_text)
        evidence = retrieve_relevant_chunks(
            request.resume_text,
            request.job_description,
            request.top_k,
        )
        summary, summary_source = generate_summary(
            str(prediction["category"]), evidence
        )
    except ValueError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                "An optional dependency is missing for the configured backend. "
                "Install the dependencies described in README.md."
            ),
        ) from error

    return ScreeningResponse(
        predicted_category=str(prediction["category"]),
        category_confidence=float(prediction["confidence"]),
        category_probabilities=prediction["probabilities"],
        evidence=evidence,
        summary=summary,
        summary_source=summary_source,
    )
