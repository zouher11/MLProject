"""Vérifications sur les données et les artefacts réels, sans bruit synthétique."""
import csv
import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from backend.features import extract_features

ROOT = Path(__file__).resolve().parents[1]


def test_partitions_and_new_classes():
    with (ROOT / "backend/models/partitions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = {"bus","car","cyclist","motorcycle","pedestrian","traffic_light","traffic_sign","no_obstacle"}
    for s in ("train","validation","test"):
        assert {r["class"] for r in rows if r["split"]==s} == expected
    for a,b in combinations(("train","validation","test"),2):
        for field in ("image","source_group","split_group"):
            assert {r[field] for r in rows if r["split"]==a}.isdisjoint(
                {r[field] for r in rows if r["split"]==b})
    for c in expected:
        ntrain=sum(r["class"]==c and r["split"]=="train" for r in rows)
        nval=sum(r["class"]==c and r["split"]=="validation" for r in rows)
        assert .1 <= nval/(ntrain+nval) <= .5


def test_export_and_probability_contract():
    model=joblib.load(ROOT/"backend/models/classical_pipeline.joblib")
    assert set(model["binary"].classes_) == {"obstacle","no_obstacle"}
    assert set(model["obstacle_type"].classes_) == set(model["class_names"])
    for c in ("traffic_light","traffic_sign","no_obstacle"):
        p=next((ROOT/"dataset/test"/c).glob("*.png"))
        with Image.open(p) as image: x=extract_features(image)[None,:]
        assert np.isfinite(x).all()
        for task in ("binary","obstacle_type"):
            probabilities=model[task].predict_proba(x)[0]
            assert np.isclose(probabilities.sum(),1)
            assert np.all((0<=probabilities)&(probabilities<=1))


def test_model_selection_uses_validation():
    metrics=json.loads((ROOT/"backend/models/evaluation_metrics.json").read_text(encoding="utf-8"))
    assert metrics["reload_verified"]
    for task in metrics["tasks"].values():
        assert set(task["models"]) == {"SVM","Random Forest","k-NN"}
        selected=max(task["models"],key=lambda n:(task["models"][n]["validation"]["f1_macro"],task["models"][n]["validation"]["accuracy"]))
        assert task["selected"]==selected
        for result in task["models"].values():
            assert len(result["test"]["confusion_matrix"])==len(task["labels"])
