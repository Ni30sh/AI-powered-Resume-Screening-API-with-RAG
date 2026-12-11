from pydantic import BaseModel, ConfigDict, Field, field_validator


class ScreeningRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    resume_text: str = Field(min_length=1, max_length=100_000)
    job_description: str = Field(min_length=1, max_length=20_000)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("resume_text", "job_description")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value:
            raise ValueError("Text must not be blank.")
        return value


class EvidenceChunk(BaseModel):
    text: str
    relevance: float = Field(ge=0, le=1)


class ScreeningResponse(BaseModel):
    predicted_category: str
    category_confidence: float = Field(ge=0, le=1)
    category_probabilities: dict[str, float]
    evidence: list[EvidenceChunk]
    summary: str
    summary_source: str
