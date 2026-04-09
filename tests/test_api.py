"""
API integration tests.
Run: pytest tests/test_api.py
Requires: pip install httpx
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import torch


@pytest.fixture(scope="module")
def client():
    # Patch model loading so tests don't require actual weights
    with patch("src.api.main.MultimodalSentimentClassifier") as MockModel:
        mock_instance = MagicMock()
        mock_instance.return_value = (
            torch.tensor([[0.1, 0.2, 0.7]]),  # logits → positive
            None,
        )
        mock_instance.to.return_value = mock_instance
        mock_instance.eval.return_value = mock_instance
        MockModel.return_value = mock_instance

        from src.api.main import app
        with TestClient(app) as c:
            yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


def test_predict_text_only(client):
    resp = client.post("/predict", json={"text": "This is amazing!"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["modality"] == "text_only"
    assert data["label"] in {"positive", "neutral", "negative"}
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_empty_text(client):
    resp = client.post("/predict", json={"text": ""})
    assert resp.status_code == 422  # validation error


def test_predict_text_too_long(client):
    resp = client.post("/predict", json={"text": "a" * 600})
    assert resp.status_code == 422
