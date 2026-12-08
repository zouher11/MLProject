"""API locale : recharge les modèles exportés, sans entraînement au démarrage."""
import base64
import io
import json
import warnings
from functools import lru_cache
from pathlib import Path
from threading import Lock
from collections import Counter
from typing import Literal

import joblib
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from backend.features import extract_features
from backend.signs import overlap, sign_regions

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "backend/models"
MAX_BYTES = 8 * 1024 * 1024
LABELS = {"bus":"Bus", "car":"Voiture", "cyclist":"Vélo / cycliste",
          "motorcycle":"Moto", "pedestrian":"Piéton", "traffic_light":"Feu de circulation",
          "traffic_sign":"Panneau routier", "no_obstacle":"Pas d’obstacle", "obstacle":"Obstacle"}
DETECTOR_TYPES = {"person": "pedestrian", "bicycle": "cyclist", "car": "car", "motorcycle": "motorcycle",
                  "bus": "bus", "traffic light": "traffic_light", "stop sign": "traffic_sign"}
# Seuil de présentation en cas de désaccord, distinct du seuil de détection des cadres.
MIN_DISAGREEMENT_CONFIDENCE = 0.65
app = FastAPI(title="Road ai — Objets routiers")
detector_lock = Lock()


@lru_cache(maxsize=1)
def get_model():
    path = MODELS / "classical_pipeline.joblib"
    if not path.exists():
        raise HTTPException(503,"Modèle absent. Lancer python -m backend.ml_pipeline.")
    return joblib.load(path)


def decode_image(data):
    if len(data) > MAX_BYTES:
        raise HTTPException(413,"Image trop volumineuse (maximum 8 Mo).")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.width * image.height > 20_000_000:
                    raise HTTPException(413,"Image trop grande (maximum 20 mégapixels).")
                return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(400,"Fichier image illisible. Utiliser PNG, JPEG ou WebP.")


def predict(image, filename):
    model = get_model()
    x = extract_features(image)[None,:]
    decision = str(model["binary"].predict(x)[0])
    binary_probs = dict(zip(model["binary"].classes_,map(float,model["binary"].predict_proba(x)[0])))
    kind, type_probs = None, {}
    if decision == "obstacle":
        kind = str(model["obstacle_type"].predict(x)[0])
        type_probs = dict(zip(model["obstacle_type"].classes_,map(float,model["obstacle_type"].predict_proba(x)[0])))
    return {"filename":filename, "obstacle":decision=="obstacle", "binary_label":LABELS[decision],
            "binary_confidence":binary_probs[decision], "binary_probabilities":binary_probs,
            "class_name":kind, "class_label":LABELS.get(kind), "type_probabilities":type_probs,
            "type_confidence":type_probs.get(kind),
            "binary_model":model["binary_name"], "type_model":model["obstacle_type_name"]}


@app.get("/api/health")
def health():
    model = get_model()
    return {"status":"ok","binary_model":model["binary_name"],"type_model":model["obstacle_type_name"],
            "classes":model["class_names"],"labels":LABELS}


@app.get("/api/metrics")
def metrics():
    path = MODELS / "evaluation_metrics.json"
    if not path.exists():
        raise HTTPException(503,"Métriques absentes. Entraîner les modèles.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/expanded-metrics")
def expanded_metrics():
    path = MODELS / "expanded_benchmark" / "summary.json"
    if not path.exists():
        raise HTTPException(404, "Expanded benchmark results are not available")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/analyze")
def analyze(files: list[UploadFile] = File(...), mode: Literal["focus", "vision"] = "focus"):
    if not 1 <= len(files) <= 8:
        raise HTTPException(400,"Choisir entre 1 et 8 images.")
    results=[]
    for file in files:
        data=file.file.read(MAX_BYTES+1)
        try:
            results.append(analyze_image(decode_image(data),file.filename or "image",mode))
        finally:
            file.file.close()
    return {"results":results}


@lru_cache(maxsize=1)
def example_paths():
    return sorted((ROOT/"dataset/test").glob("*/*.png"))


def example_path(index):
    paths=example_paths()
    if not 0 <= index < len(paths):
        raise HTTPException(404,"Exemple inconnu.")
    return paths[index]


@app.get("/api/examples")
def examples():
    return [{"id":i,"class_name":p.parent.name,"label":LABELS.get(p.parent.name,p.parent.name),
             "filename":p.name,"url":f"/api/examples/{i}/image"} for i,p in enumerate(example_paths())]


@app.get("/api/examples/{index}/image")
def example_image(index:int):
    return FileResponse(example_path(index))


@app.post("/api/examples/{index}/analyze")
def analyze_example(index:int, mode: Literal["focus", "vision"] = "focus"):
    path=example_path(index)
    return {"results":[analyze_image(decode_image(path.read_bytes()),path.name,mode)]}


@lru_cache(maxsize=1)
def scene_detector():
    try:
        from ultralytics import YOLO
    except ImportError:
        raise HTTPException(503,"Installer backend/requirements-scene.txt pour la localisation des objets.")
    path=MODELS/"yolo11s.pt"
    if not path.exists():
        raise HTTPException(503,"Poids YOLO absents (backend/models/yolo11s.pt).")
    return YOLO(str(path))


@lru_cache(maxsize=1)
def annotation_font():
    # Segoe UI sur Windows ; DejaVu Sans sur les systèmes qui la proposent.
    for name in ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name,18)
        except OSError:
            pass
    return ImageFont.load_default(size=18)


def scene_label(prediction, detected_class, confidence):
    """Conserver la décision binaire et associer chaque légende au bon score."""
    if not prediction["obstacle"]:
        return LABELS["no_obstacle"], prediction["binary_confidence"], "binary"
    detected_type = DETECTOR_TYPES[detected_class]
    if detected_type == prediction["class_name"] or confidence >= MIN_DISAGREEMENT_CONFIDENCE:
        return LABELS[detected_type], confidence, "detection"
    return "Type incertain", confidence, "localization_only"


def annotate_image(image, objects):
    """Conserver toute la photo ; réserver une marge au-dessus pour les légendes."""
    scale=min(1280/image.width,1600/image.height,max(1,640/image.width))
    display=image.resize((max(1,round(image.width*scale)),max(1,round(image.height*scale))))
    font=annotation_font()
    top=64
    width=max(480,display.width)
    left=(width-display.width)//2
    canvas=Image.new("RGB",(width,display.height+top),(246,248,250))
    canvas.paste(display,(left,top))
    draw=ImageDraw.Draw(canvas)
    captions=[]
    for i,result in enumerate(objects,1):
        x1,y1,x2,y2=result["box"]
        box=(round(x1*scale)+left,round(y1*scale)+top,round(x2*scale)+left,round(y2*scale)+top)
        confidence=result["display_confidence"]
        label=result["display_label"]
        text=f"{i}. {label} - {100*confidence:.1f} %"
        color="#157f69" if result["obstacle"] else "#6b7280"
        draw.rectangle(box,outline=color,width=3)
        captions.append((box,text,color))
    # Dessiner les textes après les cadres, en décalant les légendes qui se touchent.
    placed=[]
    for box,text,color in captions:
        bounds=draw.textbbox((0,0),text,font=font)
        text_width=bounds[2]-bounds[0]+16
        tx=max(0,min(box[0],width-text_width))
        ty=max(0,box[1]-32)
        position=(tx,ty,tx+text_width,ty+28)
        # Essayer d'abord juste au-dessus de l'objet, puis plus haut, puis de côté.
        candidates=[(tx,y) for y in range(ty,-1,-32)]
        candidates += [(max(0,tx-text_width-4),ty),(min(width-text_width,tx+text_width+4),ty)]
        for candidate_x,candidate_y in candidates:
            candidate=(candidate_x,candidate_y,candidate_x+text_width,candidate_y+28)
            if not any(candidate[0]<r[2]+4 and candidate[2]+4>r[0]
                       and candidate[1]<r[3]+4 and candidate[3]+4>r[1] for r in placed):
                position=candidate
                break
        placed.append(position)
        x,y,right,bottom=position
        if x!=tx or y!=ty:
            draw.line(((max(x,min(box[0],right)),bottom),(box[0],box[1])),fill=color,width=2)
        draw.rounded_rectangle(position,radius=4,fill=color)
        draw.text((x+8,y+4-bounds[1]),text,font=font,fill="white")
    buffer=io.BytesIO();canvas.save(buffer,format="JPEG",quality=90)
    return "data:image/jpeg;base64,"+base64.b64encode(buffer.getvalue()).decode()


def analyze_image(image, filename, mode="focus"):
    """Même chaîne pour les deux modes : localisation, binaire, type, résumé."""
    # COCO : person, bicycle, car, motorcycle, bus, traffic light, stop sign.
    # Une résolution plus grande conserve davantage de détails des petits objets.
    # NMS indépendante des classes : éviter deux cadres pour un même véhicule.
    with detector_lock:
        detected=scene_detector().predict(
            image,classes=[0,1,2,3,5,9,11],imgsz=960,conf=.3,iou=.55,
            agnostic_nms=True,max_det=100,device="cpu",verbose=False,
        )[0]
    results=[]
    for box in detected.boxes:
        x1,y1,x2,y2=[int(v) for v in box.xyxy[0].tolist()]
        coords=[max(0,x1),max(0,y1),min(image.width,x2),min(image.height,y2)]
        if coords[2]<=coords[0] or coords[3]<=coords[1]:
            continue
        result=predict(image.crop(tuple(coords)),"")
        result.update(box=coords,localizer_class=detected.names[int(box.cls[0])],localizer_confidence=float(box.conf[0]))
        result["display_label"], result["display_confidence"], result["score_source"] = scene_label(
            result, result["localizer_class"], result["localizer_confidence"])
        results.append(result)
    for coords in sign_regions(image):
        if any(overlap(coords, obj["box"]) > .35 for obj in results):
            continue
        prediction = predict(image.crop(tuple(coords)), "")
        if prediction["class_name"] == "traffic_sign" and prediction["type_confidence"] >= .90:
            prediction.update(box=coords, localizer_class="sign_region", localizer_confidence=None,
                              display_label=LABELS["traffic_sign"], display_confidence=prediction["type_confidence"],
                              score_source="sign_classifier")
            results.append(prediction)
    def priority(result):
        x1,y1,x2,y2 = result["box"]
        return (x2-x1)*(y2-y1), result["localizer_confidence"] or result["display_confidence"]
    results.sort(key=priority, reverse=True)
    total_localized=len(results)
    if mode=="focus":
        results=results[:1]
    for index, obj in enumerate(results,1):
        obj["filename"]=f"Objet {index}"
    positives=[r for r in results if r["obstacle"]]
    counts=Counter(r["display_label"] for r in positives)
    fallback=None
    if positives:
        detail=", ".join(f"{count} × {label.lower()}" for label,count in counts.items())
        summary=f"Obstacle : oui. {len(positives)} obstacle{'s' if len(positives)>1 else ''} identifié{'s' if len(positives)>1 else ''} : {detail}."
        status="detected"
    elif results:
        summary="Obstacle : non selon le classifieur sur les zones encadrées. Aucun objet cible reconnu dans ces zones."
        status="not_detected"
    else:
        # Un classifieur ne fournit pas de coordonnées : ne jamais inventer un cadre.
        fallback=predict(image,filename)
        if fallback["obstacle"]:
            hypothesis = f" ({fallback['class_label'].lower()})" if mode=="focus" else ""
            summary=f"Obstacle potentiel : oui selon la classification globale{hypothesis}. Aucun objet n’a pu être localisé : aucun cadre ni comptage fiable disponible."
            status="unlocalized"
        else:
            summary="Obstacle : non selon le modèle. Aucun objet cible détecté dans cette image."
            status="not_detected"
    notes=[]
    if any(r["score_source"] in ("detection","localization_only") for r in results):
        notes.append("Les cadres du détecteur affichent sa confiance.")
    if any(r["score_source"]=="sign_classifier" for r in results):
        indices = ", ".join(str(i) for i,r in enumerate(results,1) if r["score_source"]=="sign_classifier")
        notes.append(f"Pour les panneaux repérés par leur apparence (n° {indices}), le score provient du SVM.")
    if any(r["score_source"]=="localization_only" for r in results):
        notes.append("« Type incertain » indique un désaccord sur le type. Le score concerne la détection.")
    if any(not r["obstacle"] for r in results):
        notes.append("Sur les zones sans obstacle reconnu, le score provient du classifieur binaire.")
    note=" ".join(notes) if results else "Aucun cadre n’est dessiné sans localisation."
    if mode=="focus" and total_localized>1:
        note+=" Focus montre uniquement l’objet principal. Utilisez Vision pour analyser les autres objets."
    return {"filename":filename,"mode":mode,"mode_label":"Road ai Focus" if mode=="focus" else "Road ai Vision",
            "results":results,"annotated_image":annotate_image(image,results),"summary":summary,
            "obstacle":bool(positives) or bool(fallback and fallback["obstacle"]),
            "obstacle_count":None if status=="unlocalized" else len(positives),"types":dict(counts),"status":status,
            "global_prediction":fallback,"localized_count":total_localized,"note":note,
            "image_size":[image.width,image.height]}


@app.post("/api/scene")
def analyze_scene(file:UploadFile = File(...)):
    try:
        image=decode_image(file.file.read(MAX_BYTES+1))
    finally:
        file.file.close()
    return analyze_image(image,file.filename or "image","vision")


# API déclarée avant le frontend : un seul serveur et aucune configuration CORS.
dist=ROOT/"frontend/dist"
if dist.is_dir():
    app.mount("/",StaticFiles(directory=dist,html=True),name="dashboard")
