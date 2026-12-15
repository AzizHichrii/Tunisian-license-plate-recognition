# ---------- PlateReco API (FastAPI + YOLO11n + CRNN + Valley RAG), CPU image ----------
FROM python:3.11-slim

# System libraries needed by OpenCV / Ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    YOLO_CONFIG_DIR=/app/.cache/ultralytics

# 1) CPU-only PyTorch first (much smaller than the CUDA build), 2) the rest.
#    Separate layers = Docker cache: changing the code does not reinstall everything.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Application code + trained models
COPY src/ src/
COPY models/ models/

# Run as a non-root user (security)
RUN useradd --create-home appuser \
    && mkdir -p /app/.cache/huggingface /app/.cache/ultralytics \
    && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
