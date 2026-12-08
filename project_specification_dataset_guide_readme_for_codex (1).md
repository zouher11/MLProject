# PACTE ML — Classification d'Objets Routiers pour les Véhicules Autonomes

## 1. Contexte & Validation du Projet

Ce projet (PACTE 4e année cycle ingénieur — HESTIM) consiste à concevoir, entraîner, évaluer et déployer un système complet de **Classification d'Objets Routiers par Machine Learning pour les Véhicules Autonomes**, accompagné d'un **Dashboard Web interactif (React + Backend Python)** pour la démonstration finale.

* **Statut du Dataset :** intégrité contrôlée ; les limites de provenance, les paires similaires et le déséquilibre de validation restent à documenter. Les images sont dans `dataset/train` et `dataset/test` ; la validation est affectée en mémoire.
* **Notebook principal :** `notebooks/Nettoyage_des_donnees.ipynb`.
* **Classes cibles :** `car` (Voiture), `pedestrian` (Piéton), `cyclist` (Cycliste), `motorcycle` (Moto), `bus` (Bus) — *adapter dynamiquement aux noms exacts des sous-dossiers présents dans le dataset*.

---

## 2. Instructions pour l'Agent IA (Codex) — Feuille de Route & Liberté d'Implémentation

> **INSTRUCTIONS POUR L'AGENT :** Tu as la **liberté technique** sur l'organisation interne du code, le choix des hyperparamètres, le design exact des composants UI et l'optimisation des performances, tant que tu respectes le plan académique de l'école ci-dessous et que tu livres à la fin :
> 1. Le pipeline/Notebook d'entraînement et d'évaluation complet.
> 2. Le modèle exporté prêt pour l'inférence.
> 3. Le Dashboard Web interactif fonctionnel connecté au modèle.

---

### Étape 1 & 2 : Chargement et Prétraitement des Données Validées
1. Charger automatiquement les images depuis les dossiers du dataset validé (sans jamais générer de fausses images de bruit aléatoire pour l'entraînement réel).
2. Assurer le nettoyage de base (ignorer les fichiers corrompus, redimensionner à une taille uniforme comme `128x128`, normaliser les pixels).
3. Si aucune validation n'existe, viser 15 % de `train` pour la validation, avec une stratification approchée **sous contrainte de groupes**. Conserver ensemble les groupes source et les paires similaires signalées. Utiliser une graine fixe de 42 et vérifier l'absence de chemins, groupes ou doublons exacts partagés. Conserver `test` uniquement pour l'évaluation finale.
4. Imposer comme garde-fou entre 10 % et 50 % des images de chaque classe en validation ; arrêter si la recherche ne trouve pas de solution admissible. Ces seuils sont un choix de protocole, pas une garantie statistique. Ne pas couper les groupes pour atteindre exactement 15 %. Les partitions peuvent rester en mémoire, sans déplacer les images.
5. **Cas des piétons :** les groupes actuels de 531, 256 et 13 images ne permettent pas 120 images de validation. Retenir le groupe de 256 plutôt que les 13 images, soit 544 train / 256 validation / 200 test. La cible pour chacune des autres classes est 680 / 120 / 200. La validation des piétons provient d'un seul groupe Penn–Fudan : documenter ce changement de source et ne pas assimiler 256 images à 256 observations indépendantes.

### Étape 3 : Exploration des Données (EDA)
1. Calculer et sauvegarder les statistiques du dataset : nombre d'images et de groupes source par classe, répartition `train / val / test`, provenance et analyse du déséquilibre des classes.
2. Générer automatiquement les graphiques de répartition et une grille visuelle d'exemples d'images réelles pour le rapport et le dashboard.

### Étape 4 : Extraction de Caractéristiques & Développement des Modèles
1. **Feature Extraction :** Extraire des descripteurs visuels pertinents pour le Machine Learning classique (ex: **HOG - Histogram of Oriented Gradients** + histogrammes de couleurs / statistiques spatiales). Ajuster `StandardScaler` uniquement sur train, puis appliquer la même transformation à validation et test.
2. **Phase Optionnelle / Baseline Binaire (Bonne pratique ML) :**
   * *Note : Le cahier des charges vise la classification multi-classes, mais tu peux inclure un test rapide ou une vue binaire (ex: "Véhicule Motorisé" vs "Usager Vulnérable / Piéton-Cycliste") comme baseline de vérification avant le modèle multi-classes.*
3. **Modèles Multi-Classes (Obligatoire selon le descriptif) :**
   * Implémenter, entraîner et comparer plusieurs classifieurs de Machine Learning classique (`scikit-learn`) :
     * **SVM** (`SVC` avec `probability=True`)
     * **Random Forest** (`RandomForestClassifier`)
     * **k-NN** (`KNeighborsClassifier`)
   * Tu es libre d'ajouter un classifieur supplémentaire ou d'optimiser les hyperparamètres pour maximiser les performances.

### Étape 5 : Évaluation Scientifique & Analyse des Erreurs
1. Sélectionner le modèle et les hyperparamètres sur le **F1 macro de validation**, avec l'accuracy comme départage. Figer ce choix, puis évaluer chaque modèle sur le jeu de test sans retoucher les réglages à partir de ses résultats. Rapporter les métriques suivantes :
   * **Accuracy**
   * **Precision**
   * **Recall**
   * **F1-score** (macro, pondéré et par classe), avec les effectifs par classe
   * **Matrice de confusion**
2. Identifier automatiquement **quelles classes sont les plus difficiles à reconnaître** (paires de classes les plus confondues) afin d'alimenter l'analyse du rapport et de l'afficher dans le dashboard.
3. Exporter le modèle choisi sur validation (pipeline complet avec `scaler` + extracteur + classifieur), les configurations de prétraitement, les classes et les versions des bibliothèques, ainsi qu'un fichier JSON contenant les métriques comparatives. Vérifier que le modèle rechargé produit les mêmes prédictions. Pour cette première comparaison, conserver l'entraînement sur train uniquement.

### Étape 6 : Application Finale & Dashboard Interactif (React + API Python)
Construire une application web moderne (Backend **FastAPI** + Frontend **React**) servant de démonstrateur en direct devant le jury :

1. **Mode Classification d'Objet (Exigence principale de l'école) :**
   * Permet d'uploader une ou plusieurs nouvelles images de test.
   * Produit une prédiction exploitable du type : `Image → Voiture (92%)` ou `Image → Piéton (87%)`.
   * Affiche les probabilités par classe, le type d'obstacle et la **décision simulée du véhicule autonome** (ex: *Freinage d'urgence*, *Ralentir*, *Maintenir la trajectoire*).

2. **Mode Scène Routière Multi-Objets (Fonctionnalité avancée de démonstration) :**
   * Permet d'analyser une image contenant plusieurs objets routiers, d'afficher les boîtes englobantes (*bounding boxes*) autour des obstacles détectés et d'indiquer leur classe et leur niveau de priorité/danger.

3. **Vue "Comparaison des Modèles & Métriques" dans le Dashboard :**
   * Intégrer un onglet dans l'interface React qui affiche directement les résultats de l'Étape 5 (tableau comparatif SVM vs Random Forest vs k-NN, F1-score, matrices de confusion et analyse des classes difficiles).

---

## 3. Livrables Attendus par l'Agent

Cocher les livrables uniquement après leur réalisation et leur vérification.

* [ ] **Scripts & Notebook Python** couvrant l'intégralité des étapes 1 à 6 de manière reproductible.
* [ ] **Modèle final sauvegardé** et métriques d'évaluation exportées (images des graphiques + JSON).
* [ ] **Backend API (FastAPI)** fonctionnel et documenté.
* [ ] **Frontend React Dashboard** ergonomique, réactif et prêt pour la soutenance en direct.
