import os
import re
import uuid

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_MAX_CHUNK_CHARS = 900


def _split_into_chunks(text: str) -> list[str]:
    chunks: list[str] = []
    current = ""

    for paragraph in text.splitlines():
        for sentence in _SENTENCE_BOUNDARY.split(paragraph.strip()):
            sentence = sentence.strip()
            if not sentence:
                continue
            if current and len(current) + len(sentence) + 1 > _MAX_CHUNK_CHARS:
                chunks.append(current)
                current = ""
            current = f"{current} {sentence}".strip()
        if current:
            chunks.append(current)
            current = ""

    return chunks


def _tfidf_retrieve(chunks: list[str], job_description: str, top_k: int) -> list[dict[str, object]]:
    matrix = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b\w+\b",
    ).fit_transform([job_description, *chunks])
    similarities = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    ranked = sorted(enumerate(similarities), key=lambda item: item[1], reverse=True)
    return [
        {"text": chunks[index], "relevance": float(score)}
        for index, score in ranked[:top_k]
        if score > 0
    ]


def _chroma_retrieve(
    chunks: list[str], job_description: str, top_k: int
) -> list[dict[str, object]]:
    import chromadb
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        os.getenv("SENTENCE_TRANSFORMER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    embeddings = model.encode(
        [job_description, *chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    client = chromadb.EphemeralClient()
    collection = client.create_collection(name=f"resume-{uuid.uuid4().hex}")
    collection.add(
        ids=[f"chunk-{index}" for index in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings[1:].tolist(),
    )
    result = collection.query(
        query_embeddings=[embeddings[0].tolist()],
        n_results=min(top_k, len(chunks)),
        include=["documents", "distances"],
    )

    documents = result["documents"][0]
    distances = result["distances"][0]
    return [
        {"text": document, "relevance": float(1 / (1 + distance))}
        for document, distance in zip(documents, distances, strict=True)
    ]


def retrieve_relevant_chunks(
    resume_text: str, job_description: str, top_k: int = 3
) -> list[dict[str, object]]:
    chunks = _split_into_chunks(resume_text)
    if not chunks:
        return []

    backend = os.getenv("RETRIEVAL_BACKEND", "tfidf").lower()
    if backend == "tfidf":
        return _tfidf_retrieve(chunks, job_description, top_k)
    if backend == "chroma":
        return _chroma_retrieve(chunks, job_description, top_k)
    raise ValueError(
        f"Unsupported RETRIEVAL_BACKEND {backend!r}; choose 'tfidf' or 'chroma'."
    )
