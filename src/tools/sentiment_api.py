"""
C.5 — Hindi Sentiment Analyzer API (FastAPI).

Async inference endpoint wrapping the trained sentiment model.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="Hindi Sentiment Analyzer API",
    description="REST API for Hindi text sentiment analysis",
    version="1.0.0",
)


class SentimentRequest(BaseModel):
    text: str
    model_path: Optional[str] = None


class BatchSentimentRequest(BaseModel):
    texts: List[str]
    model_path: Optional[str] = None


class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


_model_pipeline = None


def _get_model(model_path: Optional[str] = None):
    global _model_pipeline
    if _model_pipeline is None:
        from transformers import pipeline

        path = model_path or "data/models/sentiment/best_model"
        if not Path(path).exists():
            raise HTTPException(404, "Sentiment model not found. Train it first.")
        _model_pipeline = pipeline("text-classification", model=path)
    return _model_pipeline


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy",
        model_loaded=_model_pipeline is not None,
    )


@app.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: SentimentRequest):
    model = _get_model(request.model_path)
    result = model(request.text)[0]
    return SentimentResponse(
        text=request.text,
        sentiment=result["label"],
        confidence=result["score"],
    )


@app.post("/predict/batch", response_model=List[SentimentResponse])
async def predict_batch(request: BatchSentimentRequest):
    model = _get_model(request.model_path)
    results = model(request.texts)
    return [
        SentimentResponse(text=text, sentiment=r["label"], confidence=r["score"])
        for text, r in zip(request.texts, results)
    ]
