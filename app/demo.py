"""
Gradio demo for Multimodal Sentiment Analysis.
Run: python app/demo.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import gradio as gr
from PIL import Image
from transformers import CLIPProcessor, RobertaTokenizer

from src.model.classifier import MultimodalSentimentClassifier, SENTIMENT_LABELS

# ── Load model ─────────────────────────────────────────────────────────────────

CHECKPOINT = os.getenv("MODEL_CHECKPOINT", "checkpoints/best_model.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MultimodalSentimentClassifier()
if os.path.exists(CHECKPOINT):
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
else:
    print("Warning: no checkpoint found — using random weights.")
model.to(device).eval()

tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


# ── Inference ──────────────────────────────────────────────────────────────────

@torch.inference_mode()
def predict(text: str, image) -> dict:
    if image is None:
        image = Image.new("RGB", (224, 224), color=(128, 128, 128))
        modality = "text-only"
    else:
        image = Image.fromarray(image).convert("RGB")
        modality = "multimodal"

    text_inputs = tokenizer(
        text, max_length=128, padding="max_length", truncation=True, return_tensors="pt"
    )
    clip_inputs = clip_processor(images=image, return_tensors="pt")

    logits, _ = model(
        text_inputs["input_ids"].to(device),
        text_inputs["attention_mask"].to(device),
        clip_inputs["pixel_values"].to(device),
    )
    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    pred = int(torch.tensor(probs).argmax())

    label = SENTIMENT_LABELS[pred]
    confidence = probs[pred]

    return {
        "label": label,
        "confidence": f"{confidence:.1%}",
        "modality": modality,
        "negative": probs[0],
        "neutral": probs[1],
        "positive": probs[2],
    }


def run_demo(text: str, image):
    if not text.strip():
        return "Please enter some text.", None
    result = predict(text, image)
    label_icons = {"positive": "😊", "neutral": "😐", "negative": "😞"}
    icon = label_icons.get(result["label"], "")
    output = (
        f"**Sentiment:** {icon} {result['label'].upper()}  \n"
        f"**Confidence:** {result['confidence']}  \n"
        f"**Modality:** {result['modality']}  \n\n"
        f"| Label | Probability |\n"
        f"|-------|-------------|\n"
        f"| 😊 Positive | {result['positive']:.1%} |\n"
        f"| 😐 Neutral  | {result['neutral']:.1%}  |\n"
        f"| 😞 Negative | {result['negative']:.1%} |"
    )
    bar = {
        "Positive": result["positive"],
        "Neutral":  result["neutral"],
        "Negative": result["negative"],
    }
    return output, bar


# ── Gradio UI ──────────────────────────────────────────────────────────────────

with gr.Blocks(title="Multimodal Sentiment Analyzer", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🧠 Multimodal Sentiment Analyzer
        Classify sentiment from **text + image** using RoBERTa × CLIP with Cross-Modal Attention.
        Image is optional — drop one to enable full multimodal mode.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Text",
                placeholder="Type a tweet or caption...",
                lines=3,
            )
            image_input = gr.Image(label="Image (optional)", type="numpy")
            submit_btn = gr.Button("Analyze Sentiment", variant="primary")

        with gr.Column(scale=2):
            output_md = gr.Markdown(label="Result")
            output_bar = gr.BarPlot(
                x="Label",
                y="Probability",
                title="Sentiment Scores",
                height=200,
            )

    examples = gr.Examples(
        examples=[
            ["This product is absolutely amazing! Best purchase I've made this year.", None],
            ["The weather is okay today, nothing special.", None],
            ["I can't believe how terrible this experience was. Total disaster.", None],
        ],
        inputs=[text_input, image_input],
    )

    submit_btn.click(fn=run_demo, inputs=[text_input, image_input], outputs=[output_md, output_bar])

if __name__ == "__main__":
    demo.launch(server_port=int(os.getenv("DEMO_PORT", 7860)), share=False)
