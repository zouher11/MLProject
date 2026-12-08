"""Pipeline académique : audit, HOG + HSV, validation, comparaison, export.

Lancer : python -m backend.ml_pipeline
Le test n'intervient jamais dans le choix du modèle.
"""
import csv
import hashlib
import json
import platform
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backend.features import FEATURE_CONFIG, extract_features
from backend.prepare_dataset import make_partitions, phash, pixel_hash

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
MODELS = ROOT / "backend" / "models"


def load_data():
    """Refuser les incohérences ; exclure les illisibles sans modifier les originaux."""
    with (DATASET / "sources.csv").open(encoding="utf-8-sig", newline="") as f:
        metadata = list(csv.DictReader(f))
    by_path = {r["image"]: r for r in metadata}
    if len(by_path) != len(metadata):
        raise ValueError("Provenance dupliquée.")
    paths = sorted(p for split in ("train", "validation", "test")
                   for p in (DATASET / split).glob("*/*") if p.is_file())
    if {p.relative_to(DATASET).as_posix() for p in paths} != set(by_path):
        raise ValueError("sources.csv doit décrire exactement les images du dataset.")
    rows, features, excluded, seen, hashes = [], [], [], {}, []
    parent = {r["source_group"]: r["source_group"] for r in metadata}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    near_pairs = []
    for path in paths:
        key = path.relative_to(DATASET).as_posix()
        r = dict(by_path[key])
        if (r["split"],r["class"]) != tuple(path.relative_to(DATASET).parts[:2]) or not r["source_group"]:
            raise ValueError(f"Provenance incohérente : {key}")
        try:
            with Image.open(path) as im:
                image = im.convert("RGB")
                image.load()
        except (OSError, ValueError):
            excluded.append({"image":key,"reason":"illisible"})
            continue
        digest = pixel_hash(image)
        if digest != r["pixel_sha256"]:
            raise ValueError(f"Empreinte modifiée : {key}")
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        if digest in seen or md5 in seen:
            raise ValueError(f"Doublon exact : {key}. Corriger le dataset avant entraînement.")
        seen[digest] = seen[md5] = key
        h = phash(image)
        for other, oh in hashes:
            if (h ^ oh).bit_count() <= 5:
                a,b = find(r["source_group"]),find(other["source_group"])
                parent[max(a,b)] = min(a,b)
                near_pairs.append([other["image"],key])
        hashes.append((r,h))
        features.append(extract_features(image))
        rows.append(r)
    for r in rows:
        r["split_group"] = find(r["source_group"])
    splits_by_group = defaultdict(set)
    for r in rows:
        splits_by_group[r["split_group"]].add(r["split"])
    overlap = {g:s for g,s in splits_by_group.items() if len(s)>1}
    if overlap:
        raise ValueError(f"Groupes ou images proches entre splits : {overlap}")
    if not any(r["split"] == "validation" for r in rows):
        train = [dict(r, source_group=r["split_group"]) for r in rows if r["split"] == "train"]
        validation = make_partitions(train, target=.15)
        for r in rows:
            if r["split"] == "train" and r["split_group"] in validation:
                r["split"] = "validation"
    classes = sorted({r["class"] for r in rows})
    if "no_obstacle" not in classes:
        raise ValueError("La classification binaire exige des exemples no_obstacle réels.")
    for split in ("train", "validation", "test"):
        if {r["class"] for r in rows if r["split"] == split} != set(classes):
            raise ValueError(f"Classe manquante dans {split}.")
    audit = {"excluded":excluded, "near_pairs_grouped":near_pairs,
             "exact_duplicates":0, "source_group_overlap":0,
             "counts": {s:dict(Counter(r["class"] for r in rows if r["split"]==s))
                        for s in ("train","validation","test")},
             "group_counts": {s:{c:len({r["split_group"] for r in rows if r["split"]==s and r["class"]==c})
                                for c in classes} for s in ("train","validation","test")},
             "source_counts":dict(Counter(r["source"] for r in rows))}
    return rows, np.array(features), audit


def scores(model, X, y, labels):
    predicted = model.predict(X)
    report = classification_report(y, predicted, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, predicted, labels=labels)
    errors = sorted([{"actual":labels[i], "predicted":labels[j], "count":int(cm[i,j])}
                     for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i,j]],
                    key=lambda p:p["count"], reverse=True)[:5]
    return {"accuracy":accuracy_score(y,predicted), "f1_macro":f1_score(y,predicted,average="macro"),
            "report":report, "confusion_matrix":cm.tolist(), "most_confused":errors}


def classifiers():
    return {"SVM":SVC(C=10, kernel="rbf", probability=True, class_weight="balanced", random_state=42),
            "Random Forest":RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42,n_jobs=1),
            "k-NN":KNeighborsClassifier(n_neighbors=5,weights="distance",n_jobs=1)}


def plot_dataset(rows, audit):
    classes = sorted(audit["counts"]["train"])
    fig, ax = plt.subplots(figsize=(12,4))
    x = np.arange(len(classes))
    for i,split in enumerate(("train","validation","test")):
        ax.bar(x+(i-1)*.25,[audit["counts"][split][c] for c in classes], .25,label=split)
    ax.set_xticks(x,classes,rotation=20); ax.legend();ax.set_ylabel("Images")
    fig.tight_layout();fig.savefig(MODELS/"distribution.png");plt.close(fig)
    fig, axes = plt.subplots(len(classes),4,figsize=(8,2*len(classes)))
    for i,c in enumerate(classes):
        selected = [r for r in rows if r["class"]==c and r["split"]=="train"][:4]
        for ax,r in zip(axes[i], selected):
            with Image.open(DATASET/r["image"]) as im: ax.imshow(im)
            ax.axis("off");ax.set_title(c,fontsize=9)
    fig.tight_layout();fig.savefig(MODELS/"samples.png");plt.close(fig)


def train():
    start = time.time()
    MODELS.mkdir(parents=True,exist_ok=True)
    print("Audit, groupes et extraction HOG + HSV...",flush=True)
    rows,X,audit = load_data()
    print(json.dumps(audit["counts"]),flush=True)
    y_types = np.array([r["class"] for r in rows])
    y_binary = np.where(y_types=="no_obstacle","no_obstacle","obstacle")
    masks = {s:np.array([r["split"]==s for r in rows]) for s in ("train","validation","test")}
    metrics = {"dataset":audit,"tasks":{},"selection":"F1 macro validation, puis accuracy ; test réservé à l'évaluation finale",
               "limitations":["Négatifs : fonds recadrés sans objet cible, pas des scènes routières garanties libres.",
                 "Peu de feux ; résultats par classe à interpréter avec les effectifs.",
                 "Validation des piétons concentrée dans un groupe source Penn–Fudan.",
                 "Groupes et pHash limitent les fuites connues sans garantir l'indépendance de toutes les photos.",
                 "Les probabilités ne sont pas une garantie de fiabilité ; actions de conduite uniquement illustratives."]}
    artifact = {"feature_config":FEATURE_CONFIG,"versions":{p:version(p) for p in ("numpy","scikit-learn","scikit-image","Pillow","joblib")},
                "python":platform.python_version(),"class_names":sorted(set(y_types)-{"no_obstacle"})}
    for task,y,eligible in [("binary",y_binary,np.ones(len(rows),dtype=bool)),
                            ("obstacle_type",y_types,y_binary=="obstacle")]:
        labels = sorted(set(y[eligible]))
        task_masks = {s:m & eligible for s,m in masks.items()}
        results,models = {},{}
        for name,classifier in classifiers().items():
            print(f"Entraînement {task} / {name}...",flush=True)
            model = make_pipeline(StandardScaler(),classifier)
            model.fit(X[task_masks["train"]],y[task_masks["train"]])
            models[name] = model
            results[name] = {"validation":scores(model,X[task_masks["validation"]],y[task_masks["validation"]],labels)}
        best = max(results,key=lambda n:(results[n]["validation"]["f1_macro"],results[n]["validation"]["accuracy"]))
        # Choix figé AVANT de calculer les métriques de test.
        print(f"Choix sur validation : {task} = {best}",flush=True)
        for name,model in models.items():
            results[name]["test"] = scores(model,X[task_masks["test"]],y[task_masks["test"]],labels)
            fig,ax = plt.subplots(figsize=(7,6))
            cm = np.array(results[name]["test"]["confusion_matrix"])
            ax.imshow(cm,cmap="Blues")
            for i in range(len(labels)):
                for j in range(len(labels)): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
            ax.set_xticks(range(len(labels)),labels,rotation=45,ha="right");ax.set_yticks(range(len(labels)),labels)
            ax.set_xlabel("Prédit");ax.set_ylabel("Réel");ax.set_title(f"{task} — {name} — test")
            fig.tight_layout();fig.savefig(MODELS/f"{task}_{name.replace(' ','_')}.png");plt.close(fig)
        artifact[task] = models[best]
        artifact[task+"_name"] = best
        metrics["tasks"][task] = {"labels":labels,"selected":best,"models":results}
    # Évaluation de la chaîne réellement utilisée par l'interface.
    xt = X[masks["test"]]
    binary_pred = artifact["binary"].predict(xt)
    type_pred = artifact["obstacle_type"].predict(xt)
    combined = np.where(binary_pred=="no_obstacle","no_obstacle",type_pred)
    metrics["end_to_end"] = classification_report(y_types[masks["test"]],combined,output_dict=True,zero_division=0)
    joblib.dump(artifact,MODELS/"classical_pipeline.joblib",compress=3)
    reloaded = joblib.load(MODELS/"classical_pipeline.joblib")
    for task in ("binary","obstacle_type"):
        np.testing.assert_allclose(artifact[task].predict_proba(xt[:20]),reloaded[task].predict_proba(xt[:20]))
    metrics["reload_verified"] = True
    metrics["elapsed_seconds"] = round(time.time()-start,1)
    metrics["versions"] = artifact["versions"]
    (MODELS/"evaluation_metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    with (MODELS/"partitions.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["image","class","split","source_group","split_group"])
        writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows)
    plot_dataset(rows,audit)
    print(f"Modèles exportés et rechargement vérifié ({metrics['elapsed_seconds']} s).",flush=True)
    return metrics


if __name__ == "__main__":
    train()
