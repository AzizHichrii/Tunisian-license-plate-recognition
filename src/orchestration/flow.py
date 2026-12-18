"""Training orchestrator (Prefect): data pipeline -> detector -> OCR -> comparison with the current model.

It never replaces the model used by the app: a better run is only added to the MLflow Model Registry
with the alias "candidate" (and the tag stage=candidate).
The test split is not used here (src.pipeline.evaluate stays a manual, one-time evaluation).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import requests
import yaml
from prefect import flow, get_run_logger, task

MLFLOW_URI = "http://127.0.0.1:5000"   # same as src.detection.train (not imported: it would load PyTorch here)
DETECTION = {"config": "configs/detection.yaml", "metric": "val_mAP50-95",
             "registry": "platereco-detector"}
OCR = {"config": "configs/ocr.yaml", "metric": "best_val_exact_match", "registry": "platereco-ocr"}


def run_module(*args: str) -> None:
    """Run `python -m ...` with the current environment and send its output to the Prefect logs."""
    log = get_run_logger()
    bin_dir = str(Path(sys.executable).parent)   # the DVC stages call `python`: make it the one of this venv
    env = {**os.environ, "PATH": bin_dir + os.pathsep + os.environ.get("PATH", ""),
           "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    with subprocess.Popen([sys.executable, "-m", *args], env=env, text=True, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        for line in p.stdout:
            if line.strip():
                log.info(line.rstrip())
    if p.returncode != 0:
        raise RuntimeError(f"python -m {' '.join(args)} failed (exit code {p.returncode})")


@task
def check_mlflow() -> None:
    """Stop before a long training if the MLflow server is not running."""
    try:
        requests.get(f"{MLFLOW_URI}/health", timeout=5).raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"MLflow does not answer on {MLFLOW_URI}: start it first (see README)") from e


@task
def update_data() -> None:
    """Re-run only the DVC stages whose code, data or parameters changed."""
    run_module("dvc", "repro")


@task
def train(module: str, args: list[str], target: dict) -> str:
    """Train one model and return the id of its new MLflow run."""
    start_ms = int(time.time() * 1000)
    run_module(module, *args)
    new_runs = f"attributes.status = 'FINISHED' AND attributes.start_time >= {start_ms}"
    runs = _client().search_runs([_experiment_id(target)], filter_string=new_runs, max_results=1,
                                 order_by=["attributes.start_time DESC"])
    if not runs:
        raise RuntimeError(f"{module} ended but no finished run was found in MLflow")
    return runs[0].info.run_id


@task
def compare(run_id: str, target: dict) -> bool:
    """Compare the new run with the run tagged stage=production, or else with the best previous run."""
    log, client, metric = get_run_logger(), _client(), target["metric"]
    new = client.get_run(run_id)
    score = new.data.metrics[metric]
    finished = f"attributes.status = 'FINISHED' AND metrics.`{metric}` >= 0"
    for reference in (f"{finished} AND tags.stage = 'production'", finished):
        runs = client.search_runs([_experiment_id(target)], filter_string=reference,
                                  order_by=[f"metrics.`{metric}` DESC"])
        old = next((r for r in runs if r.info.run_id != run_id), None)
        if old:
            break
    if old is None:
        log.info("%s: %s = %.4f (nothing to compare with)", new.info.run_name, metric, score)
        return False

    old_score = old.data.metrics[metric]
    better = score > old_score
    client.set_tag(run_id, "compared_to", old.info.run_name)
    if better:
        client.set_tag(run_id, "stage", "candidate")
        version = register(new, target["registry"])
        log.info("Registered %s v%s with the alias 'candidate'", target["registry"], version)
    log.info("%s: %s = %.4f | reference %s = %.4f -> %s", new.info.run_name, metric, score, old.info.run_name,
             old_score, "CANDIDATE (check it before promoting)" if better else "keep the current model")
    return better


def register(run: mlflow.entities.Run, name: str) -> str:
    """Add the weights of this run to the Model Registry and return the new version number."""
    client = _client()
    if not client.search_registered_models(filter_string=f"name = '{name}'"):
        client.create_registered_model(name)
    v = client.create_model_version(name, source=f"{run.info.artifact_uri}/weights", run_id=run.info.run_id)
    client.set_registered_model_alias(name, "candidate", v.version)
    return v.version


def _client() -> mlflow.MlflowClient:
    return mlflow.MlflowClient(tracking_uri=MLFLOW_URI)


def _experiment_id(target: dict) -> str:
    name = yaml.safe_load(Path(target["config"]).read_text(encoding="utf-8"))["experiment"]
    return _client().get_experiment_by_name(name).experiment_id


@flow(name="platereco-training")
def training_flow(only: str | None = None, model: str = "yolo11n.pt", epochs: int | None = None) -> None:
    """only: data | detection | ocr (default: everything). epochs: detector only, for a quick test."""
    if only != "data":
        check_mlflow()
    update_data()
    if only in (None, "detection"):
        args = ["--model", model] + (["--epochs", str(epochs)] if epochs else [])
        compare(train.with_options(name="train-detection")("src.detection.train", args, DETECTION), DETECTION)
    if only in (None, "ocr"):
        compare(train.with_options(name="train-ocr")("src.ocr.train", [], OCR), OCR)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["data", "detection", "ocr"], help="run one part only (default: everything)")
    p.add_argument("--model", default="yolo11n.pt", help="YOLO model to train")
    p.add_argument("--epochs", type=int, help="override the detector epochs (quick test)")
    a = p.parse_args()
    training_flow(only=a.only, model=a.model, epochs=a.epochs)
