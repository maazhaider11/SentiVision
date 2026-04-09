"""
FastAPI inference server for the Multimodal Sentiment Classifier.
Accepts text + optional image URL; falls back to text-only if no image provided.
"""

import io
import os
import torch
import urllib.request
from contextlib import asynccontextmanager
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import CLIPProcessor, RobertaTokenizer
from loguru import logger

from src.model.classifier import MultimodalSentimentClassifier, SENTIMENT_LABELS
from src.api.schemas import SentimentRequest, SentimentResponse, SentimentProbabilities, HealthResponse


# ── Globals ────────────────────────────────────────────────────────────────────

MODEL_CHECKPOINT = os.getenv("MODEL_CHECKPOINT", "checkpoints/best_model.pt")
MAX_TEXT_LEN = int(os.getenv("MAX_TEXT_LEN", "128"))

model: MultimodalSentimentClassifier = None
tokenizer: RobertaTokenizer = None
clip_processor: CLIPProcessor = None
device: torch.device = None


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer, clip_processor, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading model on {device} from {MODEL_CHECKPOINT}")

    model = MultimodalSentimentClassifier()
    if os.path.exists(MODEL_CHECKPOINT):
        model.load_state_dict(torch.load(MODEL_CHECKPOINT, map_location=device))
        logger.info("Loaded checkpoint.")
    else:
        logger.warning("No checkpoint found — using random weights (for testing only).")

    model.to(device).eval()

    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    yield  # app is running

    logger.info("Shutting down.")


# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Multimodal Sentiment API",
    description="Classify sentiment (positive / neutral / negative) from text and image.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def fetch_image(url: str) -> Image.Image:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not fetch image: {e}")


def blank_image() -> Image.Image:
    return Image.new("RGB", (224, 224), color=(128, 128, 128))


@torch.inference_mode()
def run_inference(text: str, image: Image.Image) -> dict:
    text_inputs = tokenizer(
        text,
        max_length=MAX_TEXT_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    clip_inputs = clip_processor(images=image, return_tensors="pt")

    input_ids = text_inputs["input_ids"].to(device)
    attention_mask = text_inputs["attention_mask"].to(device)
    pixel_values = clip_inputs["pixel_values"].to(device)

    logits, _ = model(input_ids, attention_mask, pixel_values)
    probs = torch.softmax(logits, dim=-1)[0]
    pred = probs.argmax().item()

    return {
        "label": SENTIMENT_LABELS[pred],
        "confidence": probs[pred].item(),
        "probabilities": {
            "negative": probs[0].item(),
            "neutral":  probs[1].item(),
            "positive": probs[2].item(),
        },
    }


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "ok",
        "model": "MultimodalSentimentClassifier (RoBERTa + CLIP)",
        "device": str(device),
    }


@app.post("/predict", response_model=SentimentResponse)
def predict(req: SentimentRequest):
    modality = "text_only"
    if req.image_url:
        image = fetch_image(req.image_url)
        modality = "multimodal"
    else:
        image = blank_image()

    result = run_inference(req.text, image)

    return SentimentResponse(
        label=result["label"],
        confidence=result["confidence"],
        probabilities=SentimentProbabilities(**result["probabilities"]),
        text=req.text,
        modality=modality,
    )
