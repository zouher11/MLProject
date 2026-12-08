"""Régression sur quelques objets visibles, sans prétendre mesurer le rappel global.

Les rectangles de référence ont été repérés visuellement dans les scènes de démo.
Ils ne constituent pas une annotation complète de ces scènes.
"""
from pathlib import Path

import pytest
from PIL import Image

from backend.main import analyze_image

ROOT = Path(__file__).resolve().parents[1]


def intersection_over_union(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


@pytest.mark.parametrize("scene, references", [
    ("scene_08.jpg", [[0, 630, 285, 985], [310, 610, 660, 950],
                      [768, 594, 1078, 965], [1200, 670, 1560, 1000]]),
    ("scene_03.jpg", [[1150, 280, 1880, 1080]]),
])
def test_visible_vehicles_are_localized_once(scene, references):
    with Image.open(ROOT / "dataset/demo_scenes" / scene) as image:
        result = analyze_image(image, scene, "vision")
    for reference in references:
        matches = [obj for obj in result["results"] if intersection_over_union(reference, obj["box"]) > .6]
        assert len(matches) == 1, f"Objet manqué ou encadré plusieurs fois : {scene}, {reference}"
        assert matches[0]["obstacle"]
        assert matches[0]["display_label"] == ("Bus" if scene=="scene_03.jpg" else "Voiture")
        assert matches[0]["display_confidence"] == matches[0]["localizer_confidence"]
    assert result["obstacle_count"] == sum(obj["obstacle"] for obj in result["results"])


def test_two_speed_limit_signs_in_one_scene():
    # Road Sign Detection v1, image et annotations VOC road734 (source CC0).
    with Image.open(ROOT / "tests/fixtures/road734.png") as image:
        result = analyze_image(image.convert("RGB"), "road734.png", "vision")
    signs = [obj for obj in result["results"] if obj["display_label"] == "Panneau routier"]
    for box in ([133,142,228,240], [144,292,241,389]):
        hits = [obj for obj in signs if intersection_over_union(box, obj["box"]) >= .5]
        assert len(hits) == 1
    assert result["types"].get("Bus", 0) == 0
