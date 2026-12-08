# Road ai — Objets routiers et classification binaire

Projet universitaire de Machine Learning classique : **HOG + histogrammes HSV**, puis comparaison **SVM, Random Forest et k-NN**.

## Ce que prédit le modèle

1. **Obstacle : oui / non**, appris avec de vrais exemples positifs et négatifs.
2. Si oui : bus, voiture, vélo/cycliste, moto, piéton, **feu de circulation** ou **panneau routier**.

« Obstacle » désigne les objets routiers cibles, signalisation comprise. Le modèle ne mesure pas si un objet bloque la trajectoire. « Pas d'obstacle » signifie aucun objet cible reconnu dans un **recadrage** ; cela ne garantit pas qu'une scène entière soit libre. Aucune recommandation de conduite n’est affichée.

## Démarrer sous Windows

Python 3.13 et Node.js sont nécessaires pour installer et reconstruire le projet.

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
cd frontend
npm install
npm run build
cd ..
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Ouvrir **http://127.0.0.1:8000**. Si l'environnement, les modèles et le frontend compilé sont déjà présents, seule la dernière commande est nécessaire. Le serveur recharge le modèle exporté sans réentraînement. Kaggle n'est pas nécessaire pour prédire.

Sur cette copie prête à tester, vous pouvez aussi **double-cliquer sur `Lancer_dashboard.cmd`**, puis ouvrir l'adresse indiquée. Garder sa fenêtre ouverte pendant la démonstration ; `Ctrl+C` arrête le serveur.

## Ordre de travail et reproduction

1. **Données** : `dataset/train`, `dataset/test`, provenance dans `dataset/sources.csv`.
2. **Notebook** : `notebooks/PACTE_ML_Road_Objects.ipynb` explique chaque étape et affiche les résultats exportés. `RETRAIN = True` relance l'entraînement.
3. **Entraînement et comparaison** : `.venv\Scripts\python.exe -m backend.ml_pipeline`.
4. **Artefacts** : `backend/models` contient le modèle, les métriques JSON, les partitions CSV, les matrices de confusion, la distribution et des exemples.
5. **Dashboard** : analyser une photo complète, lire les cadres et le résumé, puis comparer les modèles.
6. **Tests** : `.venv\Scripts\python.exe -m pytest -q`.

### Comparaison étendue de 8 modèles

`python -m backend.expanded_benchmark` lance, séparément pour la décision binaire et
pour les sept types d’obstacles, **8 modèles × 3 sélections de variables × 2 stratégies
d’équilibrage = 48 configurations par tâche**. Les huit modèles sont SVM, régression
logistique, Random Forest, Extra Trees, k-NN, arbre de décision, GaussianNB,
et MLP. SVM, Random Forest et k-NN sont les trois modèles existants ; les cinq
autres sont les ajouts retenus.

La présélection utilise uniquement la validation. Pour chaque famille, sa meilleure
configuration est ensuite réajustée sur entraînement + validation et évaluée une seule
fois sur le test. Les résultats sont écrits dans `backend/models/expanded_benchmark/`.
Les modèles déjà utilisés par le dashboard ne sont pas remplacés par cette expérience.

La validation est extraite du train par groupes source entiers, graine 42. Le scaler est ajusté uniquement sur train. Chaque tâche compare les trois modèles ; le meilleur est choisi sur le **F1 macro de validation**, puis l'accuracy. Le test sert ensuite à l'évaluation finale. Le modèle exporté reste entraîné sur train uniquement. La chaîne binaire → type est aussi évaluée de bout en bout.

## Données ajoutées

Source : [Road Sign Detection, Kaggle version 1](https://www.kaggle.com/datasets/andrewmvd/road-sign-detection/versions/1), licence annoncée CC0. Les annotations XML permettent de recadrer les objets ; les images sont en RGB 128 × 128. Les négatifs sont des fonds réels examinés visuellement, sans objet cible visible.

| Classe ajoutée | Train sur disque | Test | Total |
|---|---:|---:|---:|
| Feux de circulation | 115 | 29 | 144 |
| Panneaux routiers | 820 | 205 | 1 025 |
| Pas d'obstacle (fonds) | 234 | 59 | 293 |

Les cinq classes initiales conservent chacune 800 images train et 200 test. Les proportions après séparation de validation sont dans les métriques. Les groupes source et images proches restent ensemble ; aucun doublon exact n'est accepté. Les petites annotations de moins de 12 pixels sont exclues. On ne duplique pas les images pour équilibrer les classes.

L'import est reproductible avec `python -m backend.prepare_dataset --archive CHEMIN_ARCHIVE.zip`, ou sans argument pour télécharger Kaggle. Il ne réimporte pas les données déjà présentes. La sélection des fonds et les critères de regroupement font partie de ce script de préparation.

## Limites à présenter au jury

- Les obstacles sont majoritaires : regarder le **F1 macro**, la précision et le rappel de chaque classe, pas uniquement l'accuracy.
- Les feux et négatifs sont peu nombreux ; le test des feux ne contient que 29 images.
- Les négatifs sont des fonds, pas une collection exhaustive de routes libres. Sources et cadrages peuvent influencer les scores.
- La validation des piétons contient un grand groupe Penn–Fudan ; les images ne sont pas toutes indépendantes.
- Les pHash et groupes limitent les fuites connues, sans certifier toutes les relations entre photos.
- `dataset/demo_scenes` reste réservé à la démonstration, jamais aux mesures de performances.

Le notebook de nettoyage antérieur et les cahiers des charges sont conservés. Les exigences actuelles de classification binaire et les nouvelles classes complètent leurs descriptions historiques.

## Focus et Vision : une photo complète dans les deux modes

- **Road ai Focus** : localise puis classe l’objet principal (la plus grande boîte détectée ; confiance de localisation en départage). Les autres objets de la photo ne sont pas comptés dans ce mode.
- **Road ai Vision** : localise et classe plusieurs objets ; restitue une seule image complète annotée, le nombre d’obstacles reconnus et les types de chacun.

Les deux modes partagent **YOLO11s** pour la localisation et les modèles classiques exportés pour la classification binaire puis le type. Ce ne sont pas deux modèles entraînés séparément. La comparaison académique SVM / Random Forest / k-NN et ses métriques restent celles des recadrages du jeu de test ; elles ne mesurent pas la qualité des boîtes de détection.

Le SVM binaire décide si chaque région contient un obstacle. Pour les cadres YOLO positifs, Road ai affiche le type du détecteur si les deux modèles s’accordent ou si YOLO atteint 65 % de confiance. En cas de désaccord sous ce seuil, le type affiché est « Type incertain ». L’objet reste compté. Le pourcentage au-dessus du cadre est celui du détecteur. Les champs API `class_name` et `type_confidence` conservent la sortie du SVM. La légende, le résumé et la liste utilisent `display_label` et `display_confidence`.

Pour retrouver d’autres panneaux que les STOP reconnus par YOLO, OpenCV propose des zones rouges, bleues ou circulaires. Une proposition supplémentaire doit être positive selon le SVM binaire et classée « panneau routier » avec un score d’au moins 90 %. Le pourcentage de ce cadre vient du SVM. Les panneaux petits, partiellement cachés ou peu contrastés peuvent encore être manqués.

Si aucun objet n’est localisé, la classification globale peut indiquer un obstacle potentiel. Le comptage reste alors indéterminé. Le résumé est produit localement à partir des prédictions.

Les poids sont dans `backend/models/yolo11s.pt` et les dépendances de localisation font désormais partie de `backend/requirements.txt`. Le fichier `requirements-scene.txt` reste un alias compatible. Poids : [Ultralytics YOLO11](https://github.com/ultralytics/assets/releases/tag/v8.3.0), sous les conditions de licence Ultralytics (AGPL-3.0 / licence commerciale).

La localisation utilise `imgsz=960`, un seuil de confiance de 0,30 et jusqu’à 100 détections. La suppression des boîtes superposées utilise `iou=0.55` et `agnostic_nms=True` : une même zone ne doit pas être comptée deux fois parce que YOLO hésite entre voiture et bus. Des objets distincts très superposés peuvent encore être manqués. Ce réglage prend davantage de temps que l’ancien YOLO11n à 640 pixels ; le premier appel charge également les poids en mémoire.

Les tests de régression vérifient les quatre voitures au premier plan de `scene_08.jpg`, le bus de `scene_03.jpg` et deux panneaux sur une même photo. La photo de test `tests/fixtures/road734.png` et ses coordonnées viennent du jeu [Road Sign Detection v1](https://www.kaggle.com/datasets/andrewmvd/road-sign-detection/versions/1).

## Utiliser le tableau de bord

La navigation donne accès à l’assistant, aux modèles et aux données. Le fil conserve les huit derniers envois en mémoire dans l’onglet. On peut consulter les modèles ou les données pendant une analyse, puis revenir à ses résultats.

1. Choisir **Focus** ou **Vision**.
2. Importer ou glisser-déposer jusqu’à 8 images, puis lancer l’analyse. Au démarrage, la zone d’import est vide : aucune photo n’est présélectionnée.
3. Lire le résultat sur la photo entière, l’agrandir au clic ou télécharger sa version annotée.
4. Changer de mode conserve les images sélectionnées. **Nouvelle analyse** réinitialise la sélection et les résultats.

Le bouton **Exemples** ouvre les images du jeu de test. Lors d’un envoi multiple, chaque image reçoit son résultat ou son message d’erreur. L’interface affiche le résumé obstacle oui/non et les objets reconnus ; les tableaux scientifiques restent dans la page de comparaison.

## Pourquoi apprendre « pas d’obstacle » ?

Un classifieur entraîné seulement sur les sept types choisit forcément l’un d’eux. Un `else` ne crée pas une classe absente de son apprentissage. Les fonds `no_obstacle` lui apprennent la réponse négative requise par le jury. Ils ne constituent pas un huitième type d’obstacle. Pour le détecteur, « aucune boîte » signifie seulement « aucun objet détecté ».

Les effectifs actuels des feux sont 115 train / 29 test (98 entraînement effectif + 17 validation). Ceux des panneaux sont 820 / 205 (697 + 123 validation). Les deux respectent environ 80/20, mais les feux sont loin de l’objectif de 1 000 images : moins de variété pour apprendre et une évaluation plus incertaine sur 29 images. Les 25 panneaux supplémentaires ne constituent pas un problème d’équilibrage notable. Les poids de classes de SVM/Random Forest réduisent le biais de fréquence, sans compenser un manque d’exemples ; k-NN reste sensible aux effectifs. Lire le rappel et le F1 par classe et macro, pas seulement l’accuracy globale.

## Tests navigateur (facultatifs)

Le test navigateur nécessite Playwright et un serveur déjà démarré :

```powershell
.venv\Scripts\python.exe -m pip install playwright
.venv\Scripts\python.exe -m playwright install chromium
$env:PACTE_URL = 'http://127.0.0.1:8000'
.venv\Scripts\python.exe -m pytest -q tests/test_dashboard.py
```

Sans `PACTE_URL`, seul le test navigateur est ignoré. Les tests API vérifient Focus et Vision sur la même photo, les cas sans détection, les résumés et la cohérence avec le classifieur sauvegardé.
