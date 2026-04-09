from pydantic import BaseModel, Field
from typing import Optional


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=512, description="Input text (tweet or caption)")
    image_url: Optional[str] = Field(None, description="Publicly accessible image URL")


class SentimentProbabilities(BaseModel):
    negative: float
    neutral: float
    positive: float


class SentimentResponse(BaseModel):
    label: str
    confidence: float
    probabilities: SentimentProbabilities
    text: str
    modality: str = Field(description="'multimodal' | 'text_only'")


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
