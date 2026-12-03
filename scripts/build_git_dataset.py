"""Construit un dataset RÉEL à partir d'un ou plusieurs dépôts Git.

Exemples :
    python scripts/build_git_dataset.py https://github.com/pallets/flask https://github.com/psf/requests
    python scripts/build_git_dataset.py /chemin/vers/depot_local --min-fix 2
Le CSV produit se passe ensuite à : python train.py --data data/git_dataset.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import git_miner  # noqa: E402
from config import DATA_DIR  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("repos", nargs="+", help="URLs GitHub ou chemins de dépôts locaux")
parser.add_argument("--min-fix", type=int, default=2, help="nb min de commits correctifs => fichier buggé")
parser.add_argument("--out", default=str(DATA_DIR / "git_dataset.csv"))
args = parser.parse_args()

frames = []
for repo in args.repos:
    print(f"→ extraction de {repo} ...")
    try:
        df = (git_miner.clone_and_build(repo, min_fix_commits=args.min_fix)
              if repo.startswith("http") else git_miner.build_dataset(repo, min_fix_commits=args.min_fix))
    except Exception as exc:  # un dépôt en échec ne doit pas bloquer les autres
        print(f"   ✗ ignoré ({type(exc).__name__}) : {exc}")
        continue
    print(f"   {len(df)} fichiers, {df['defects'].mean():.1%} étiquetés buggés")
    frames.append(df)

full = pd.concat(frames, ignore_index=True)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
full.to_csv(args.out, index=False)
print(f"Dataset enregistré : {args.out} ({len(full)} lignes)")
