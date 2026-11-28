"""Every folder of the project in one place. Scripts never hard-code a path; they ask here.

Layout (repo root = the folder that holds `pipeline/`):

    pipeline/datasets/<dataset>/{raw,interim,features,preds,models,results}/
    pipeline/report/        written docs only
    final_models/           what the app loads

<dataset> is the first token of a dataset name before "_": favorita, favorita_v1, favorita_v0 and
favorita_stores_1D all live in `favorita`; m5 and m5_1D in `m5`. The functions below create the
folder if it is missing and return it as a Path. File names are chosen by the callers.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "pipeline"
FINAL_MODELS = ROOT / "final_models"
REPORT = PIPELINE / "report"


def dataset_dir(name: str) -> Path:
    d = PIPELINE / "datasets" / name.split("_")[0]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sub(name: str, kind: str) -> Path:
    d = dataset_dir(name) / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def raw(name: str) -> Path:
    return _sub(name, "raw")


def interim(name: str) -> Path:
    return _sub(name, "interim")


def features(name: str) -> Path:
    return _sub(name, "features")


def preds(name: str) -> Path:
    return _sub(name, "preds")


def models(name: str) -> Path:
    return _sub(name, "models")


def results(name: str) -> Path:
    return _sub(name, "results")
