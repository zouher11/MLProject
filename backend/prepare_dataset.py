"""Import reproductible de Kaggle Road Sign Detection, version 1.

Usage : python -m backend.prepare_dataset --archive CHEMIN/road-signs.zip
Sans --archive, télécharge l'archive publique dans le répertoire temporaire.
Les annotations d'origine définissent les recadrages positifs. La sélection
négative a été revue visuellement : sa liste est conservée ci-dessous.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn
from backend.features import prepare_image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://www.kaggle.com/datasets/andrewmvd/road-sign-detection/versions/1"
# Index des 400 candidats (ordre XML trié, mélangé avec random.Random(42)).
# Rejet : objet cible présent, recadrage ambigu ou image trop sombre.
REJECTED = set([2, 5, 6, 12, 18, 36, 39, 40, 41, 47, 50, 52, 58, 61,
 63, 64, 69, 70, 78, 79, 81, 99, 102, 103, 109, 115, 119, 129, 130,
 135, 140, 146, 147, 148, 149, 153, 155, 156, 158, 159, 161, 167,
 170, 171, 173, 179, 186, 189, 191, 200, 201, 206, 207, 212, 225,
 226, 236, 243, 245, 247, 250, 251, 269, 270, 273, 276, 282, 283,
 289, 290, 293, 295, 296, 298, 305, 309, 310, 313, 316, 319,
 334, 335, 338, 340, 342, 344, 345, 346, 347, 350, 353, 354, 356,
 358, 359, 360, 361, 368, 369, 372, 376, 378, 381, 385, 390, 391, 395])


def phash(image):
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    values = dctn(gray, type=2, norm="ortho")[:8, :8].ravel()
    return int("".join("1" if x else "0" for x in values > np.median(values[1:])), 2)


def pixel_hash(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def make_partitions(rows, target=0.2, seed=42):
    """Sélection de groupes indivisibles ; 10–50 % par classe au minimum."""
    classes = sorted({r["class"] for r in rows})
    groups = sorted({r["source_group"] for r in rows})
    counts = Counter((r["source_group"], r["class"]) for r in rows)
    matrix = np.array([[counts[g, c] for c in classes] for g in groups])
    totals = matrix.sum(axis=0)
    minimum, maximum = np.ceil(totals * .1), np.floor(totals * .5)
    def loss(values):
        return np.sum((values / totals - target) ** 2) + 10 * np.sum((np.maximum(minimum-values, 0)/totals)**2)
    rng = np.random.default_rng(seed)
    best, score = None, float("inf")
    for _ in range(100):
        current = np.zeros(len(classes), dtype=int)
        selected = set()
        for i in rng.permutation(len(groups)):
            candidate = current + matrix[i]
            if np.all(candidate <= maximum) and loss(candidate) < loss(current):
                current = candidate
                selected.add(groups[i])
        if np.all(current >= minimum) and loss(current) < score:
            best, score = selected, loss(current)
    if best is None:
        raise ValueError("Aucune séparation admissible sans couper les groupes.")
    return best


def main(archive, rebuild=False):
    dataset = ROOT / "dataset"
    with (dataset / "sources.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, old = reader.fieldnames, list(reader)
    imported = [r for r in old if r["source"] == "kaggle_road_sign_detection_v1"]
    if imported and not rebuild:
        print("Import déjà effectué ; aucune image modifiée.")
        return
    if archive is None:
        archive = Path(tempfile.gettempdir()) / "pacte-road-signs.zip"
        if not archive.exists():
            urllib.request.urlretrieve("https://www.kaggle.com/api/v1/datasets/download/andrewmvd/road-sign-detection/1", archive)
    z = zipfile.ZipFile(archive)
    names = sorted(n for n in z.namelist() if n.endswith(".xml"))
    random.Random(42).shuffle(names)
    candidates, entries, originals = 0, [], {}
    for name in names:
        xml = ET.fromstring(z.read(name))
        filename = xml.findtext("filename")
        image = Image.open(io.BytesIO(z.read("images/" + filename))).convert("RGB")
        originals[filename] = phash(image)
        boxes = []
        for i, obj in enumerate(xml.findall("object")):
            box = tuple(int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append(box)
            cls = "traffic_light" if obj.findtext("name") == "trafficlight" else "traffic_sign"
            if min(box[2]-box[0], box[3]-box[1]) < 12:
                continue
            entries.append(dict(filename=filename, box=box, annotation=str(i), **{"class": cls},
                                image=prepare_image(image.crop(box)), review="original_VOC_annotation"))
        if candidates >= 400:
            continue
        w, h = image.size
        size = max(40, int(min(w, h) * .28))
        for x, y in [(int((w-size)/2),h-size), (0,h-size), (w-size,h-size), (0,0), (w-size,0)]:
            box = (x, y, x+size, y+size)
            if any(box[0]<b[2]+12 and box[2]>b[0]-12 and box[1]<b[3]+12 and box[3]>b[1]-12 for b in boxes):
                continue
            if candidates not in REJECTED:
                entries.append(dict(filename=filename, box=box, annotation="background", **{"class": "no_obstacle"},
                                    image=prepare_image(image.crop(box)), review="visual_contact_sheet_review_no_target_object"))
            candidates += 1
            break
    # Réunir photos proches ET recadrages proches AVANT de répartir train/test.
    parent = {n:n for n in originals}
    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    def union(a,b):
        a,b = find(a),find(b)
        parent[max(a,b)] = min(a,b)
    original_items = list(originals.items())
    for i,(a,ha) in enumerate(original_items):
        for b,hb in original_items[:i]:
            if (ha^hb).bit_count() <= 10:
                union(a,b)
    seen = {r["pixel_sha256"] for r in old if r["source"] != "kaggle_road_sign_detection_v1"}
    kept, hashes = [], []
    for row in entries:
        digest = pixel_hash(row["image"])
        if digest in seen:
            continue
        seen.add(digest)
        row["pixel_sha256"] = digest
        h = phash(row["image"])
        for other, oh in hashes:
            if (h^oh).bit_count() <= 5:
                union(row["filename"], other)
        hashes.append((row["filename"], h))
        kept.append(row)
    for r in kept:
        r["source_group"] = "kaggle_signs_" + find(r["filename"])
    test_groups = make_partitions(kept)
    if rebuild:
        # Retirer seulement les images de CET import, après calcul de la nouvelle partition.
        for r in imported:
            path=(dataset/r["image"]).resolve()
            if not path.is_relative_to(dataset.resolve()) or path.parent.name not in {"traffic_light","traffic_sign","no_obstacle"}:
                raise ValueError("Chemin d'import inattendu.")
            path.unlink(missing_ok=True)
        old=[r for r in old if r["source"] != "kaggle_road_sign_detection_v1"]
    rows = []
    for r in kept:
        split = "test" if r["source_group"] in test_groups else "train"
        path = f"{split}/{r['class']}/krs_{Path(r['filename']).stem}_{r['annotation']}.png"
        dest = dataset / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        r["image"].save(dest)
        rows.append(dict(image=path, **{"class":r["class"]}, split=split,
            source="kaggle_road_sign_detection_v1", source_image=r["filename"],
            source_url=SOURCE, original_image_url="", annotation_id=r["annotation"],
            crop_box=json.dumps(r["box"]), license="CC0: Public Domain (Kaggle listing)",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            source_group=r["source_group"], pixel_sha256=r["pixel_sha256"], review_method=r["review"]))
    with (dataset / "sources.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(old + rows)
    print(Counter((r["split"],r["class"]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--rebuild", action="store_true", help="Recalculer uniquement l'extension Kaggle ajoutée par ce script.")
    args=parser.parse_args()
    main(args.archive,args.rebuild)
