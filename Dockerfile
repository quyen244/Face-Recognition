# ==============================================================================
# Dockerfile — Face Recognition Demo (Gradio, CPU-only)
# Port: 7860
# Volumes: ./embeddings:/app/embeddings   ./data:/app/data
# ==============================================================================

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System libraries required by OpenCV and MediaPipe
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY core/ ./core/
COPY strategies/ ./strategies/
COPY scripts/ ./scripts/

# Directories are volume-mounted at runtime
RUN mkdir -p /app/embeddings /app/data

HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:7860 || exit 1

EXPOSE 7860

CMD ["python", "app.py"]
