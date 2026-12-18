"""GET /metrics is what Prometheus scrapes: it must work without models or database."""
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.monitoring import record_prediction, record_valley


def test_metrics_endpoint_exposes_ml_metrics():
    client = TestClient(app)          # no 'with': the lifespan (models, DB) is not started
    record_prediction({
        "detections": [{"status": "valid", "uncertain": False, "ocr_confidence": 0.97,
                        "detection_confidence": 0.91}],
        "timings_ms": {"detection": 45.0, "ocr": 15.0, "total": 60.0},
    })
    record_valley({"rewrite": 800, "search": 300, "generate": 2500})
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.text
    assert 'platereco_predictions_total{result="plate"}' in body
    assert 'platereco_plates_total{status="valid",uncertain="false"}' in body
    assert "platereco_ocr_confidence_bucket" in body
    assert "platereco_models_loaded" in body
    for model in ("yolo", "crnn", "valley_search", "gemini_rewrite", "gemini_answer"):
        assert f'platereco_model_seconds_count{{model="{model}"}}' in body
