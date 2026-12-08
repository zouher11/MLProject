# Road image analysis - project guide

## Purpose

This is a local classroom prototype for examining road images. It locates possible objects, classifies image regions, annotates the image, and compares machine learning models. It is for testing and learning; it does not provide driving advice or safety guarantees.

## How analysis works

1. Choose or drop a JPEG, PNG, or WebP photo. Up to 8 images can be opened at once; each can be up to 8 MB.
2. YOLO11s proposes object locations in the full photo.
3. Each proposed region is represented by HOG shape features and HSV color histograms.
4. A saved classifier decides whether the region matches a target. A second classifier assigns one of seven object types.
5. The interface shows the annotated image and a short summary. Focus reports the main object; Vision reports multiple objects.

The demo uses the exported pipeline at `backend/models/classical_pipeline.joblib`. The expanded benchmark is a separate experiment and does not replace the demo pipeline.

## Classes and data

The seven target types are bus, car, cyclist, motorcycle, pedestrian, traffic light, and traffic sign. The separate `no_obstacle` class teaches the binary classifier to reject regions without a target. Here, no obstacle means no target was recognized in a crop; it does not prove a whole road is clear.

The original five classes have 800 training and 200 test images each. Added data includes 115/29 traffic lights, 820/205 traffic signs, and 234/59 negative crops (train/test counts on disk). Validation examples are separated by source groups. Duplicate checks and near-image grouping reduce known overlap, but cannot prove all images are independent.

## Model comparison

Scores are percentages. Macro F1 gives each class equal weight, which helps show performance on smaller classes. Validation is used to choose models; the test set is held for final reporting.

### Existing dashboard comparison: three model families

| Task | Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---|---:|---:|---:|
| Obstacle yes/no | SVM | 95.3% | 99.5% | 97.2% |
| Obstacle yes/no | Random Forest | 93.5% | 99.5% | 96.7% |
| Obstacle yes/no | k-NN | 83.6% | 96.4% | 83.7% |
| Seven types | SVM | 84.7% | 84.0% | 84.2% |
| Seven types | Random Forest | 81.7% | 77.9% | 76.7% |
| Seven types | k-NN | 74.6% | 76.0% | 77.6% |

### Expanded benchmark: eight families

Each task evaluates 48 settings: 8 families x 3 feature selections x 2 balancing strategies. The table shows the best validation result for each family. Only the selected winner has a final test score in this experiment.

| Task | Family | Validation macro F1 | Validation accuracy | Final test macro F1 | Final test accuracy |
|---|---|---:|---:|---:|---:|
| Obstacle yes/no | MLP (selected) | 97.8% | 99.7% | 99.1% | 99.8% |
| Obstacle yes/no | RandomForest | 96.0% | 99.5% | - | - |
| Obstacle yes/no | SVM | 95.3% | 99.3% | - | - |
| Obstacle yes/no | LogisticRegression | 94.4% | 99.1% | - | - |
| Obstacle yes/no | DecisionTree | 91.5% | 98.8% | - | - |
| Obstacle yes/no | kNN | 91.3% | 98.7% | - | - |
| Obstacle yes/no | ExtraTrees | 90.4% | 98.8% | - | - |
| Obstacle yes/no | GaussianNB | 72.9% | 92.9% | - | - |
| Seven types | SVM (selected) | 84.7% | 85.3% | 85.8% | 85.7% |
| Seven types | MLP | 82.8% | 83.2% | - | - |
| Seven types | RandomForest | 82.5% | 84.4% | - | - |
| Seven types | ExtraTrees | 81.9% | 84.0% | - | - |
| Seven types | LogisticRegression | 78.2% | 78.2% | - | - |
| Seven types | kNN | 74.6% | 71.3% | - | - |
| Seven types | GaussianNB | 71.6% | 79.9% | - | - |
| Seven types | DecisionTree | 59.4% | 66.0% | - | - |

The expanded benchmark selected MLP for yes/no classification (test macro F1 99.1%) and SVM for type classification (test macro F1 85.8%). Selection uses validation macro F1, then validation accuracy. The demo pipeline remains a separate artifact.

## Try the app

1. Start the server with `Lancer_dashboard.cmd`, or follow setup steps in `README.md`.
2. Open the local address shown by the launcher, usually `http://127.0.0.1:8000`.
3. Choose a photo or drop it on the page. Use the test examples to try held-out images.
4. Switch between main-object and all-object modes, then inspect the boxes and summary.
5. Open Models to compare the original three models and the expanded eight-family results. Dataset and method explains the inputs and workflow.

## Project files

| Path | Purpose |
|---|---|
| `frontend/src/` | React interface and image review flow |
| `backend/main.py` | Local API, inference, and metric endpoints |
| `backend/features.py` | Image features used by the classifiers |
| `backend/ml_pipeline.py` | Training and evaluation of the demo pipeline |
| `backend/expanded_benchmark.py` | Expanded model and configuration comparison |
| `backend/models/` | Saved models, scores, and evaluation artifacts |
| `notebooks/PACTE_ML_Road_Objects.ipynb` | Walkthrough notebook with the expanded comparison |
| `dataset/` | Training, validation, test, and demo images |

## Limits

- Crop classification scores do not measure object localization quality across all full road scenes.
- There are only 29 traffic-light test crops, so that score can change noticeably with a few examples.
- Negative examples are cropped backgrounds, not a full collection of empty road scenes.
- Source and camera differences may affect results. Grouping and perceptual hashes reduce known overlap but cannot prove full independence.
- A confidence score is not a guarantee. Treat results as experimental.

## Reproduce the expanded comparison

From the project root, run `python -m backend.expanded_benchmark`. Saved results are in `backend/models/expanded_benchmark/summary.json`. Run the notebook section named Expanded benchmark to display family validation scores and final results for the selected winners.
