FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1-mesa-glx curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ src/
COPY configs/ configs/
COPY app/ app/
COPY examples/ examples/

# Download model weights (cached in the layer)
RUN python -c "\
from transformers import RobertaTokenizer, CLIPProcessor, CLIPModel, RobertaModel; \
RobertaTokenizer.from_pretrained('roberta-base'); \
RobertaModel.from_pretrained('roberta-base'); \
CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32'); \
CLIPModel.from_pretrained('openai/clip-vit-base-patch32'); \
print('Models cached.')"

EXPOSE 8000 7860

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
