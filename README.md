# AI-powered Resume Screening API with RAG

A small FastAPI project that predicts a broad technical skill category from resume
text, retrieves passages relevant to a job description, and produces a summary
grounded in those passages.

> **Responsible use:** The classifier is trained on a small synthetic dataset and
> is a demonstration, not a validated hiring tool. Its prediction is informational
> and must not be used as the sole basis for employment decisions.

## Features

- TF-IDF and Logistic Regression classifier trained from `data/training_data.csv`.
- TF-IDF passage retrieval by default; optional local ChromaDB and
  SentenceTransformers semantic retrieval.
- Evidence-only extractive summaries by default; optional LangChain/OpenAI
  summaries when configured.
- Pydantic request validation and FastAPI interactive documentation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Run the API:

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

## Screen a candidate

Send resume and job-description text to `POST /screen`:

```bash
curl -X POST http://127.0.0.1:8000/screen \
  -H 'Content-Type: application/json' \
  -d '{
    "resume_text": "Built predictive models in Python with scikit-learn.",
    "job_description": "Seeking Python and machine learning experience.",
    "top_k": 3
  }'
```

The response includes the predicted category and probabilities, matching resume
passages with relevance scores, and the summary source. `GET /health` is available
for a basic liveness check.

## Optional integrations

Install the extra packages to use semantic retrieval and/or LLM summaries:

```bash
pip install -r requirements-optional.txt
```

- Set `RETRIEVAL_BACKEND=chroma` to use an ephemeral ChromaDB collection and
  SentenceTransformers. It uses `sentence-transformers/all-MiniLM-L6-v2` by
  default; set `SENTENCE_TRANSFORMER_MODEL` to choose another local model. The
  first run may download model files.
- Set `OPENAI_API_KEY` to enable LangChain/OpenAI summaries. Optionally set
  `OPENAI_MODEL` (defaults to `gpt-4o-mini`). Resume and job text are sent to the
  configured LLM provider only when this option is enabled. Without the key,
  summaries quote retrieved resume evidence and require no network access.

## Tests

```bash
pytest
```

Refresh the cross-validation report for the bundled training data:

```bash
python -m app.evaluate
```
