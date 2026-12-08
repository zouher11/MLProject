"""Tests d'intégration avec les modèles exportés et de vraies images du test."""
import io
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app, get_model, MAX_BYTES, analyze_image
from backend.features import extract_features

ROOT=Path(__file__).resolve().parents[1]
client=TestClient(app)


def test_health_metrics_and_frontend():
    health=client.get("/api/health")
    assert health.status_code==200
    assert {"traffic_light","traffic_sign"} <= set(health.json()["classes"])
    assert client.get("/api/metrics").json()["reload_verified"]
    assert client.get("/").status_code==200


def test_new_classes_and_binary_match_exported_model():
    examples=client.get("/api/examples").json()
    for cls in ("traffic_light","traffic_sign","no_obstacle"):
        example=next(e for e in examples if e["class_name"]==cls)
        data=client.get(example["url"]).content
        response=client.post("/api/analyze",files={"files":(example["filename"],data,"image/png")})
        assert response.status_code==200
        result=response.json()["results"][0]
        assert result["annotated_image"].startswith("data:image/jpeg;base64,")
        assert result["summary"]
        assert result["mode"]=="focus"
        assert len(result["results"])<=1
        predictions=result["results"] or [result["global_prediction"]]
        with Image.open(io.BytesIO(data)) as image:
            for prediction in predictions:
                crop=image.crop(tuple(prediction["box"])) if "box" in prediction else image
                features=extract_features(crop)[None,:]
                expected=get_model()["binary"].predict(features)[0]
                assert prediction["obstacle"]==(expected=="obstacle")
                assert np.isclose(sum(prediction["binary_probabilities"].values()),1)
                if prediction["obstacle"]:
                    assert set(prediction["type_probabilities"])==set(get_model()["class_names"])
                else:
                    assert prediction["class_name"] is None and not prediction["type_probabilities"]
        assert client.post(f"/api/examples/{example['id']}/analyze").json()["results"][0]==result


def test_upload_validation():
    assert client.post("/api/analyze",files={"files":("bad.png",b"not an image","image/png")}).status_code==400
    assert client.post("/api/analyze",files={"files":("big.png",b"x"*(MAX_BYTES+1),"image/png")}).status_code==413
    assert client.post("/api/analyze").status_code==422
    assert client.get("/api/examples/-1/image").status_code==404
    assert client.get("/api/examples/999999/image").status_code==404
    assert client.post("/api/examples/0/analyze?mode=unknown").status_code==422


def test_batch_and_rgb_conversion():
    paths=[next((ROOT/"dataset/test"/c).glob("*.png")) for c in ("traffic_light","no_obstacle")]
    uploads=[]
    for mode,path in zip(("L","RGBA"),paths):
        buffer=io.BytesIO()
        with Image.open(path) as im: im.convert(mode).save(buffer,format="PNG")
        uploads.append(("files",(path.name,buffer.getvalue(),"image/png")))
    assert len(client.post("/api/analyze",files=uploads).json()["results"])==2
    assert client.post("/api/analyze",files=uploads*5).status_code==400


def test_scene_localization_and_classification():
    path=ROOT/"dataset/demo_scenes/scene_01.jpg"
    response=client.post("/api/scene",files={"file":(path.name,path.read_bytes(),"image/jpeg")})
    assert response.status_code==200
    data=response.json()
    assert data["annotated_image"].startswith("data:image/jpeg;base64,")
    assert len(data["results"])>0
    positives=[r for r in data["results"] if r["obstacle"]]
    assert data["obstacle_count"]==len(positives)
    assert sum(data["types"].values())==len(positives)
    focus=client.post("/api/analyze?mode=focus",files={"files":(path.name,path.read_bytes(),"image/jpeg")}).json()["results"][0]
    assert len(focus["results"])==1
    assert focus["image_size"]==data["image_size"]
    assert focus["results"][0]["box"]==data["results"][0]["box"]
    vision=client.post("/api/analyze?mode=vision",files={"files":(path.name,path.read_bytes(),"image/jpeg")}).json()["results"][0]
    assert vision==data
    for result in data["results"]:
        x1,y1,x2,y2=result["box"]
        assert 0<=x1<x2 and 0<=y1<y2
        assert isinstance(result["obstacle"],bool)
        assert set(result["binary_probabilities"])=={"obstacle","no_obstacle"}


@pytest.mark.parametrize("positive",[False,True])
def test_no_detection_does_not_invent_boxes(monkeypatch,positive):
    from types import SimpleNamespace
    import backend.main as main
    detector=SimpleNamespace(predict=lambda *a,**k:[SimpleNamespace(boxes=[])])
    monkeypatch.setattr(main,"scene_detector",lambda:detector)
    monkeypatch.setattr(main,"predict",lambda *a:{"obstacle":positive,"class_label":"Voiture" if positive else None})
    path=next((ROOT/"dataset/test/no_obstacle").glob("*.png"))
    with Image.open(path) as image:
        result=analyze_image(image,path.name,"vision")
    assert result["results"]==[]
    assert result["obstacle_count"]==(None if positive else 0)
    assert result["status"]==("unlocalized" if positive else "not_detected")
    assert result["obstacle"]==positive
    assert "aucun cadre" in result["summary"] if positive else "Aucun objet cible" in result["summary"]
