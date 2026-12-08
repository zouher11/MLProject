"""Même prétraitement pour l'entraînement et les images du dashboard."""
import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

FEATURE_CONFIG = {"size": [128, 128], "orientations": 9,
                  "pixels_per_cell": [16, 16], "cells_per_block": [2, 2],
                  "histogram_bins": 16, "color_space": "HSV"}


def prepare_image(image):
    return ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"), (128, 128),
                        method=Image.Resampling.LANCZOS, color=(114, 114, 114))


def extract_features(image):
    pixels = np.asarray(prepare_image(image), dtype=np.float32) / 255.0
    edges = hog(rgb2gray(pixels), orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), block_norm="L2-Hys")
    hsv = rgb2hsv(pixels)
    colors = [np.histogram(hsv[:, :, c], bins=16, range=(0, 1))[0] / (128 * 128)
              for c in range(3)]
    return np.concatenate([edges, *colors]).astype(np.float32)
