# PlateReco — Tunisian License Plate Recognition

![CI](https://github.com/AzizHichrii/Tunisian-license-plate-recognition/actions/workflows/ci.yml/badge.svg)

End-to-end deep learning + MLOps project: detect Tunisian license plates in a photo (YOLO11n), read them (CRNN + CTC),
and ask **Valley**, a RAG assistant about cars and Tunisian road law.

| Stage | Model | Test result |
|---|---|---|
| Detection | YOLO11n (640 px) | mAP50 0.994 · recall 0.976 |
| OCR | CRNN v3 (seq 64, CTC) | exact match 0.865 · CER 0.041 |
| Valley (RAG) | bge-m3 + pgvector + Gemini | cited answers, FR / EN / Tunisian |

Details and model comparisons: [`docs/experiments.md`](docs/experiments.md).

## Stack
- **Data & models**: DVC (data pipeline + versioned models), MLflow (experiment tracking)
- **Training**: Ultralytics YOLO, PyTorch (CRNN)
- **API**: FastAPI, PostgreSQL + pgvector, JWT auth
- **Frontend**: React (Vite), served by Nginx
- **Ops**: Docker Compose, GitHub Actions (ruff, pytest, frontend build, Docker build)

## Project structure
```
configs/          training configs (detection.yaml, ocr.yaml)
data/             raw / interim / processed (versioned with DVC, not git)
models/           selected weights (models.dvc)
src/data/         data pipeline: audit, dedup, clean, split, export_yolo
src/detection/    YOLO training
src/ocr/          CRNN dataset, model, training, metrics
src/pipeline/     detector + recognizer + validator + evaluation
src/rag/          Valley: ingest, index, retriever, chain
src/api/          FastAPI app (predict, auth, feedback, valley)
frontend/         React app
tests/            pytest
dvc.yaml          data pipeline   ·   params.yaml   pipeline parameters
```

## Setup
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
copy .env.example .env          # then fill GEMINI_API_KEY and JWT_SECRET
dvc pull                        # data + models from the DVC remote
```

## Data pipeline (DVC)
```powershell
dvc dag          # audit -> find_duplicates -> clean -> split -> export_yolo
dvc repro        # re-runs only the stages whose code, data or params changed
dvc status       # check that data and pipeline are in sync
dvc push         # after a change: send data/models to the remote, then git commit
```
Parameters (dedup distance, split seed/ratios) are in `params.yaml`.

## Training (GPU + MLflow)
```powershell
mlflow server --host 127.0.0.1 --port 5000
python -m src.detection.train --model yolo11n.pt
python -m src.ocr.train
python -m src.pipeline.evaluate          # one-time test evaluation
```
To promote a new model: copy it to `models/`, then `dvc add models` and `dvc push`.

## Run the app
```powershell
docker compose up -d --build
```
Website: http://localhost:8080 · API docs: http://localhost:8000/docs · see [`docs/deployment.md`](docs/deployment.md).

## Tests & lint
```powershell
ruff check src tests scripts
pytest
```
CI runs the same checks on every push and pull request (`.github/workflows/ci.yml`).
