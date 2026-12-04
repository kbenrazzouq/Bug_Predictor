"""Point d'entrée CLI de l'entraînement.

Exemples :
    python train.py                                # dataset synthétique (démo)
    python train.py --data data/git_dataset.csv    # dataset réel miné depuis Git
"""
import argparse
import json

from core.dataset import LoaderFactory
from pipeline import trainer

parser = argparse.ArgumentParser(description="Entraîner le modèle Bug Predictor")
parser.add_argument("--data", default="synthetic", help="'synthetic' ou chemin d'un CSV")
parser.add_argument("--n-samples", type=int, default=2500)
parser.add_argument("--no-tune", action="store_true", help="désactive GridSearch (plus rapide)")
args = parser.parse_args()

df = LoaderFactory.create(args.data, args.n_samples).load()
summary = trainer.train(df, data_source=args.data, tune=not args.no_tune)
print(json.dumps({k: summary[k] for k in ("model_name", "best_params", "comparison", "metrics", "cleaning")},
                 indent=2, ensure_ascii=False))
