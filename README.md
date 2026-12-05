# 🐞 Bug Predictor

Application qui **prédit automatiquement les fichiers Python à risque** dans un projet logiciel
(*Software Defect Prediction*). Le code peut être collé dans l'interface, uploadé (`.py` / `.zip`)
ou analysé depuis un dépôt Git (URL GitHub ou chemin local).

**Équipe :** GARBOUNE Salma · BEN RAZZOUQ Khadija · EL HACHEMY Fadwa — Master IA, FSSM, Université Cadi Ayyad

## Structure du projet
```
bug-predictor/
├── data/        git_dataset.csv (dataset réel : 1 111 fichiers, 9 dépôts Git)
├── core/        dataset.py · model.py · logistic_regression.py · neural_network.py
│                random_forest.py · gradient_boosting.py · optimizer.py
├── pipeline/    trainer.py · evaluator.py · predictor.py · analysis.py
├── utils/       preprocessing.py · metrics.py · code_metrics.py · git_miner.py
├── app/         api.py · interface_web.py · templates/ · static/
├── scripts/     build_git_dataset.py
├── tests/       33 tests pytest
├── docs/        SCRUM, UML (sources + PNG), architecture, design patterns, recette
└── config.py · train.py · run.py · requirements.txt · Dockerfile
```
Détail et correspondance avec l'architecture de référence : `docs/00_structure_du_projet.md`.

## Fonctionnalités (cahier des charges)
| Demandé | Où dans le projet |
|---|---|
| Import dataset | `core/dataset.py` (CSV / synthétique) · `scripts/build_git_dataset.py` (dataset réel depuis Git) |
| Prétraitement et nettoyage | `utils/preprocessing.py` |
| Entraînement du modèle ML | `pipeline/trainer.py` + 4 modèles dans `core/` · `python train.py` |
| API de prédiction | `app/api.py` (Flask) |
| Évaluation du modèle | `pipeline/evaluator.py`, `utils/metrics.py` → `reports/` |
| Interface simple | `app/interface_web.py`, `app/templates/`, `app/static/` |
| SCRUM, UML, patterns, architecture, recette | dossier `docs/` |

## Installation
```bash
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation
```bash
python train.py --data data/git_dataset.csv   # entraîne sur le dataset réel fourni (≈ 1 min)
python run.py                                  # http://127.0.0.1:5000
pytest                                         # 33 tests automatisés
```
Docker : `docker build -t bug-predictor . && docker run -p 5000:5000 bug-predictor`

### Construire son propre dataset réel
```bash
python scripts/build_git_dataset.py https://github.com/pallets/flask https://github.com/psf/requests --out data/mon_dataset.csv
python train.py --data data/mon_dataset.csv
```
`python train.py` sans option utilise un dataset **synthétique** (démonstration uniquement).

## API
| Méthode | Route | Corps | Rôle |
|---|---|---|---|
| GET | `/api/health` | – | état du service / modèle |
| GET | `/api/metrics` | – | performances et infos du modèle |
| POST | `/api/predict` | `{"code": "..."}` ou `{"metrics": {...}}` | prédiction pour un fichier |
| POST | `/api/upload` | multipart `files` (.py / .zip) | classement de plusieurs fichiers |
| POST | `/api/analyze-repo` | `{"url": "https://github.com/u/r"}` ou `{"path": "..."}` | analyse + historique Git |

Exemple : `curl -X POST localhost:5000/api/predict -H "Content-Type: application/json" -d '{"code":"def f(x):\n    return x"}'`

## Méthode en bref
1. **Features** : 16 métriques extraites avec *radon* (taille, complexité cyclomatique, Halstead, maintenabilité).
2. **Label** : un fichier est « buggé » s'il a été modifié par ≥ 2 commits correctifs (messages contenant fix/bug/defect…).
3. **Modèles** comparés : régression logistique, Random Forest, Gradient Boosting, réseau de neurones (validation croisée 5 plis, GridSearch, seuil optimisé sur le F1). Ajouter un modèle = ajouter un fichier dans `core/` (pattern Strategy + Factory).
4. **Évaluation** sur un jeu de test jamais vu : voir `reports/metrics.json` et les graphiques.

## Limites (à mentionner dans le rapport)
- Le label « commits correctifs » est une heuristique : un gros fichier très modifié a plus de chances d'être étiqueté buggé.
- Le dataset fourni vient de 9 bibliothèques Python open source (≈ 1 100 fichiers) : le modèle généralise surtout à ce type de code.
- Une probabilité élevée signale un **risque**, pas la présence certaine d'un bug.
