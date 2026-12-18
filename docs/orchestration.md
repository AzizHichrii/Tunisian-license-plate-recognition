# Training orchestrator (Prefect)

`src/orchestration/flow.py` runs the training steps in order and stops at the first failure:

1. check that MLflow is running
2. `dvc repro`: update the data (only what changed)
3. train the detector (YOLO), then compare it
4. train the OCR (CRNN), then compare it

The comparison uses the MLflow run tagged `stage=production`, or else the best previous run
(detector: `val_mAP50-95`, OCR: `best_val_exact_match`). A better run gets the tag `stage=candidate` and is added to the
Model Registry (`platereco-detector` or `platereco-ocr`) with the alias `candidate`.
**The model used by the app is never replaced automatically**, and the test split is never used.

```powershell
mlflow server --host 127.0.0.1 --port 5000            # terminal 1, keep it open
python -m src.orchestration.flow --only data          # data only
python -m src.orchestration.flow --only detection --epochs 2   # quick test (GPU)
python -m src.orchestration.flow                      # everything (GPU, long)
```

## See the runs in a web page (optional)
```powershell
prefect server start                                  # terminal 2: http://127.0.0.1:4200
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"    # terminal 3, before starting the flow
```

## Promote a candidate (manual)
Download its weights from MLflow, copy them to `models/` under the current file name, run `dvc add models` and `dvc push`,
then `docker compose up -d --build`. In MLflow, move the tag `stage=production` to this run and the alias
`production` to its version.
To go back: `git checkout <old commit> -- models.dvc`, then `dvc checkout`.
