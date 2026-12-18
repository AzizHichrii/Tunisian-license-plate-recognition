# Monitoring (Prometheus + Grafana)

The API publishes its metrics on `/metrics`, Prometheus reads them every 15 s, Grafana draws them.

```powershell
docker compose up -d --build
```
| Page | Address |
|---|---|
| Grafana dashboard "PlateReco" | http://localhost:3001/d/platereco (user `admin`, password `GRAFANA_PASSWORD` from `.env`, default `admin`) |
| Prometheus targets (`platereco-api` must be UP) | http://localhost:9090/targets |
| Alert rules | http://localhost:9090/alerts |

Both are reachable from this computer only. `GRAFANA_PASSWORD` is read the first time Grafana starts.

## Files
- `src/api/monitoring.py`: the metrics
- `monitoring/prometheus/prometheus.yml`: what to read; `alerts.yml`: alert rules
- `monitoring/grafana/`: data source and dashboard, loaded automatically

## Model metrics
| Panel | Meaning |
|---|---|
| Response time by model | YOLO (detection), CRNN (reading), Valley search (bge-m3 + pgvector), Gemini (rewrite, answer) |
| Uncertain readings | share of plates with an OCR confidence under 0.9 |
| Images without plate | share of photos where YOLO found nothing |
| Average confidence | how sure the models are (a drop = possible data drift) |

## Alerts
`ApiDown`, `ModelsNotLoaded`, `HighErrorRate`, `SlowInference`, `LowOcrConfidence`, `ValleyUnavailable`.
They are only displayed: no e-mail or Slack notification is configured.

## Limits
- Prometheus does not know whether a plate was read correctly: that needs labelled images.
- A drop in confidence is a signal to investigate (possible data drift), not a proof of lower accuracy.
- Plate texts are never used in metrics (sensitive data).
