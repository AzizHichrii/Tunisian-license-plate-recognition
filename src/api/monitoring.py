"""Prometheus metrics for the API: HTTP traffic + what the models actually do in production.

Prometheus scrapes GET /metrics every 15 s (see monitoring/prometheus/prometheus.yml) and Grafana draws them.
"""
from fastapi import FastAPI
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

# --- Model / ML metrics -------------------------------------------------------------------
PREDICTIONS = Counter("platereco_predictions_total", "Images sent to /predict", ["result"])  # plate | no_plate
PLATES = Counter("platereco_plates_total", "Plates read", ["status", "uncertain"])  # status: valid | invalid | empty
OCR_CONFIDENCE = Histogram("platereco_ocr_confidence", "OCR confidence of each plate read",
                           buckets=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0))
DETECTION_CONFIDENCE = Histogram("platereco_detection_confidence", "YOLO confidence of each detected plate",
                                 buckets=(0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))
INFERENCE_SECONDS = Histogram("platereco_inference_seconds", "Detection + OCR time for one image",
                              buckets=(0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
# model: yolo | crnn | valley_search (bge-m3 + pgvector) | gemini_rewrite | gemini_answer
MODEL_SECONDS = Histogram("platereco_model_seconds", "Response time of each model", ["model"],
                          buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 60))
MODELS_LOADED = Gauge("platereco_models_loaded", "1 when the YOLO + CRNN weights are loaded, else 0")

# --- Valley (RAG assistant) ----------------------------------------------------------------
VALLEY_QUESTIONS = Counter("platereco_valley_questions_total", "Questions asked to Valley", ["outcome"])
VALLEY_SECONDS = Histogram("platereco_valley_seconds", "Time to answer one Valley question",
                           buckets=(1, 2, 4, 8, 15, 30, 60))

# Start the counters at 0: otherwise Prometheus misses the first event of each kind
for _result in ("plate", "no_plate"):
    PREDICTIONS.labels(result=_result)
for _status in ("valid", "invalid", "empty"):
    for _uncertain in ("true", "false"):
        PLATES.labels(status=_status, uncertain=_uncertain)
for _outcome in ("answered", "unavailable"):
    VALLEY_QUESTIONS.labels(outcome=_outcome)
for _model in ("yolo", "crnn", "valley_search", "gemini_rewrite", "gemini_answer"):
    MODEL_SECONDS.labels(model=_model)


def setup_metrics(app: FastAPI) -> None:
    """HTTP metrics (requests, status codes, latency per route) + expose GET /metrics."""
    Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(app, include_in_schema=False)


def record_prediction(result: dict) -> None:
    """Record what the pipeline returned for one image (called by POST /predict)."""
    detections = result["detections"]
    PREDICTIONS.labels(result="plate" if detections else "no_plate").inc()
    timings = result["timings_ms"]
    INFERENCE_SECONDS.observe(timings["total"] / 1000)
    MODEL_SECONDS.labels(model="yolo").observe(timings["detection"] / 1000)
    if detections:                       # no plate = the OCR did not run
        MODEL_SECONDS.labels(model="crnn").observe(timings["ocr"] / 1000)
    for d in detections:
        PLATES.labels(status=d["status"], uncertain=str(d["uncertain"]).lower()).inc()
        OCR_CONFIDENCE.observe(d["ocr_confidence"])
        DETECTION_CONFIDENCE.observe(d["detection_confidence"])


def record_valley(timings_ms: dict) -> None:
    """Record the time of each step of one Valley answer (called by POST /valley/ask)."""
    for step, model in (("rewrite", "gemini_rewrite"), ("search", "valley_search"), ("generate", "gemini_answer")):
        MODEL_SECONDS.labels(model=model).observe(timings_ms[step] / 1000)
