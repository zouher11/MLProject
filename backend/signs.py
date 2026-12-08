"""Proposer des panneaux par leur contour ou leur couleur, avant vérification par SVM."""
import cv2
import numpy as np


def overlap(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return intersection / (area_a + area_b - intersection)


def sign_regions(image):
    # Les jeux d'entraînement contiennent notamment des panneaux rouges et bleus.
    # Une tache de couleur est uniquement une proposition de recadrage.
    if max(image.size) <= 160:
        return []
    preview = image.copy()
    preview.thumbnail((960, 960))
    if min(preview.size) < 16:
        return []
    hsv = cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2HSV)
    mask = (cv2.inRange(hsv, (0, 82, 50), (12, 255, 255)) |
            cv2.inRange(hsv, (166, 82, 50), (179, 255, 255)) |
            cv2.inRange(hsv, (95, 100, 55), (128, 255, 255)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    sx, sy = image.width / preview.width, image.height / preview.height
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 12 or not .70 <= w/h <= 1.38:
            continue
        if cv2.contourArea(contour) < .47 * w * h:
            continue
        regions.append([round(x*sx), round(y*sy), round((x+w)*sx), round((y+h)*sy)])
    regions.sort(key=lambda b:(b[2]-b[0])*(b[3]-b[1]), reverse=True)
    # Une bordure circulaire reste visible sur des panneaux délavés ou à contre-jour.
    gray = cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(cv2.medianBlur(gray, 5), cv2.HOUGH_GRADIENT, dp=1,
                               minDist=14, param1=90, param2=29, minRadius=7,
                               maxRadius=min(120, min(gray.shape)//2))
    candidates = regions[:20]
    if circles is not None:
        for x, y, radius in circles[0][:20]:
            box = [max(0, round((x-radius)*sx)), max(0, round((y-radius)*sy)),
                   min(image.width, round((x+radius)*sx)), min(image.height, round((y+radius)*sy))]
            if not any(overlap(box, candidate) > .75 for candidate in candidates):
                candidates.append(box)
    return candidates
