# 🐞 Bug Predictor

**Bug Predictor** est une application de prédiction des défauts logiciels (*Software Defect Prediction*). Elle permet d'identifier automatiquement les fichiers Python présentant un risque élevé de contenir des défauts, à partir de leurs métriques de code et, lorsque cela est disponible, de leur historique Git.

L'application propose plusieurs modes d'analyse :
- Coller directement du code Python dans l'interface.
- Importer un fichier `.py`.
- Importer une archive `.zip` contenant plusieurs fichiers Python.
- Analyser un dépôt Git à partir d'une URL GitHub ou d'un chemin local.

**Équipe de réalisation :**
- GARBOUNE Salma
- BEN RAZZOUQ Khadija
- EL HACHEMY Fadwa

**Formation :** Master Intelligence Artificielle  
**Établissement :** Faculté des Sciences Semlalia (FSSM), Université Cadi Ayyad.

---

## 1. Structure du projet

```text
Bug_Predictor/
│
├── app/                  # Application Flask et interface web
│   ├── api.py            # API REST
│   ├── interface_web.py  # Gestion de l'interface web
│   ├── templates/        # Pages HTML
│   ├── static/           # CSS, JavaScript et ressources
│   └── __init__.py
│
├── core/                 # Composants fondamentaux du ML
│   ├── dataset.py
│   ├── model.py
│   ├── logistic_regression.py
│   ├── neural_network.py
│   ├── random_forest.py
│   ├── gradient_boosting.py
│   └── optimizer.py
│
├── pipeline/             # Chaîne de traitement
│   ├── trainer.py
│   ├── evaluator.py
│   ├── predictor.py
│   └── analysis.py
│
├── utils/                # Utilitaires et extraction des métriques
│   ├── preprocessing.py
│   ├── metrics.py
│   ├── code_metrics.py
│   └── git_miner.py
│
├── data/                 # Jeux de données
│   └── git_dataset.csv
│
├── models/               # Modèles entraînés
│   └── model.joblib
│
├── reports/              # Résultats et visualisations
│   ├── metrics.json
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── roc_pr_curves.png
│
├── scripts/              # Scripts de génération des données
│   └── build_git_dataset.py
│
├── tests/                # Tests automatisés
│
├── config.py             # Configuration du projet
├── train.py              # Entraînement des modèles
├── run.py                # Lancement de l'application
├── requirements.txt      # Dépendances Python
├── Dockerfile            # Configuration Docker
└── README.md
```

## 2. Fonctionnalités principales

| Fonctionnalité | Description | Module |
|---|---|---|
| Importation des données | Chargement de données CSV et génération de données synthétiques | `core/dataset.py` |
| Construction du dataset | Extraction des informations depuis des dépôts Git | `scripts/build_git_dataset.py` |
| Prétraitement | Nettoyage et préparation des données | `utils/preprocessing.py` |
| Extraction des métriques | Calcul des caractéristiques statiques du code | `utils/code_metrics.py` |
| Entraînement | Entraînement et comparaison de plusieurs modèles ML | `pipeline/trainer.py` |
| Prédiction | Classification des fichiers selon leur risque | `pipeline/predictor.py` |
| Analyse des fichiers | Analyse de fichiers Python, archives ZIP et dépôts Git | `pipeline/analysis.py` |
| API REST | Mise à disposition des fonctionnalités de prédiction | `app/api.py` |
| Interface web | Interface utilisateur pour soumettre du code et consulter les résultats | `app/interface_web.py` |
| Évaluation | Calcul des métriques de performance et génération de graphiques | `pipeline/evaluator.py` |

## 3. Installation

### Prérequis
- Python 3.10 ou version compatible avec les dépendances du projet.
- pip.
- Git (nécessaire pour analyser les dépôts Git).

### Cloner le dépôt

```bash
git clone https://github.com/kbenrazzouq/Bug_Predictor.git
cd Bug_Predictor
```

### Créer un environnement virtuel

**Windows :**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS :**

```bash
python -m venv .venv
source .venv/bin/activate
```

### Installer les dépendances

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Utilisation

### 4.1 Entraîner les modèles

Pour entraîner les modèles à partir du dataset fourni :

```bash
python train.py --data data/git_dataset.csv
```

Le script effectue le prétraitement, l'entraînement et l'évaluation des modèles, selon la configuration définie dans le projet.

Sans argument, le script utilise le dataset synthétique prévu pour la démonstration.

**Remarque :** les données synthétiques servent principalement à tester le fonctionnement du pipeline et ne remplacent pas un dataset réel pour évaluer la généralisation du modèle.

### 4.2 Lancer l'application

```bash
python run.py
```

L'application est ensuite accessible à l'adresse :

```text
http://127.0.0.1:5000
```

### 4.3 Exécuter les tests

```bash
pytest
```

Cette commande lance les tests automatisés du projet.

## 5. Construction d'un dataset réel

Il est possible de construire un dataset à partir de dépôts Git publics.

Exemple :

```bash
python scripts/build_git_dataset.py https://github.com/pallets/flask https://github.com/psf/requests --out data/mon_dataset.csv
```

Puis entraîner le modèle sur le dataset généré :

```bash
python train.py --data data/mon_dataset.csv
```

Le dataset fourni dans `data/git_dataset.csv` contient, selon le jeu de données utilisé, environ 1 111 fichiers provenant de 9 dépôts Python open source.

## 6. API REST

L'application expose plusieurs endpoints permettant d'utiliser les fonctionnalités de prédiction et d'analyse.

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Vérifie l'état du service et la disponibilité du modèle. |
| GET | `/api/metrics` | Retourne les informations et les performances du modèle. |
| POST | `/api/predict` | Effectue une prédiction à partir du code ou de métriques fournies. |
| POST | `/api/upload` | Analyse plusieurs fichiers Python ou une archive ZIP. |
| POST | `/api/analyze-repo` | Analyse un dépôt Git et son historique. |

### Exemple de prédiction

Requête :

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
-H "Content-Type: application/json" \
-d '{"code":"def calculate(x):\n    return x * 2"}'
```

Le service retourne les résultats de prédiction selon le format défini par l'API.

## 7. Approche méthodologique

### 7.1 Extraction des caractéristiques

Le système extrait des métriques statiques à partir du code source Python, notamment à l'aide de la bibliothèque **Radon**.

Ces caractéristiques peuvent inclure :
- Nombre de lignes de code.
- Complexité cyclomatique.
- Métriques de Halstead.
- Indice de maintenabilité.
- Nombre de fonctions et de classes.
- Autres métriques structurelles du code.

### 7.2 Construction des labels

Pour la construction du dataset issu de Git, un fichier est considéré comme potentiellement défectueux lorsqu'il est associé à au moins deux commits correctifs.

L'identification des commits correctifs repose sur des mots-clés présents dans leurs messages, tels que `fix`, `bug` ou `defect`.

Cette méthode constitue une heuristique de labellisation et ne garantit pas que chaque fichier identifié contient réellement un bug.

### 7.3 Modèles de Machine Learning

Le projet implémente et compare quatre approches de classification :

1. Régression logistique (*Logistic Regression*).
2. Forêt aléatoire (*Random Forest*).
3. Gradient Boosting.
4. Réseau de neurones (*Neural Network*).

L'architecture permet d'intégrer différents algorithmes de classification et de comparer leurs performances.

### 7.4 Évaluation

Les performances sont étudiées à l'aide de métriques adaptées à la classification, notamment :
- Accuracy.
- Precision.
- Recall.
- F1-score.
- Matrice de confusion.
- Courbes ROC et Precision-Recall.

Les résultats sont enregistrés dans le dossier `reports/`.

## 8. Architecture et conception

Le projet adopte une architecture modulaire séparant les responsabilités :

- **Core :** implémentation des composants fondamentaux et des modèles.
- **Utils :** fonctions de prétraitement, extraction des métriques et analyse Git.
- **Pipeline :** orchestration de l'entraînement, de l'évaluation et de la prédiction.
- **App :** exposition des fonctionnalités via une API Flask et une interface web.

Cette organisation facilite la maintenance, les tests et l'évolution de l'application.

## 9. Limites du projet

Certaines limites doivent être prises en considération lors de l'interprétation des résultats :

- **Labellisation heuristique :** l'utilisation des messages de commits correctifs ne permet pas de confirmer directement la présence d'un défaut dans un fichier.
- **Taille et diversité du dataset :** les résultats dépendent des dépôts et des fichiers utilisés pour l'entraînement.
- **Généralisation :** les performances obtenues sur les dépôts étudiés ne garantissent pas les mêmes résultats sur tous les projets logiciels.
- **Interprétation des prédictions :** une probabilité élevée indique un risque estimé par le modèle, et non la présence certaine d'un bug.
- **Métriques statiques :** les caractéristiques extraites du code ne représentent pas nécessairement toute la complexité du comportement logiciel.

## 10. Technologies utilisées

- **Langage :** Python.
- **Machine Learning :** Scikit-learn.
- **Analyse de code :** Radon.
- **Manipulation des données :** Pandas, NumPy.
- **API et serveur web :** Flask.
- **Persistance des modèles :** Joblib.
- **Tests :** Pytest.
- **Versionnement :** Git et GitHub.
- **Conteneurisation :** Docker.

---

**Bug Predictor — Master Intelligence Artificielle**  
Faculté des Sciences Semlalia, Université Cadi Ayyad.
