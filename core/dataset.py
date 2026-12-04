"""Dataset : sources de données (pattern Factory) et générateur synthétique.

Une source de données = une classe `DataLoader`. `LoaderFactory.create()` choisit
la bonne selon l'argument (chemin CSV ou « synthetic »).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from config import RANDOM_STATE, TARGET
from utils.code_metrics import FEATURES


# --------------------------------------------------------------------------
# Générateur synthétique (démonstration / tests)
# Reproduit des relations réalistes entre métriques et défauts. Pour le rendu
# final, privilégier le dataset RÉEL (scripts/build_git_dataset.py).
# --------------------------------------------------------------------------
def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


def generate(n: int = 2500, defect_rate: float = 0.2, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sloc = rng.lognormal(4.3, 0.9, n).clip(5, 3000).round()
    comment_ratio = rng.beta(2, 8, n)
    comments = (sloc * comment_ratio).round()
    blank = (sloc * rng.uniform(0.05, 0.25, n)).round()
    loc = sloc + comments + blank
    lloc = (sloc * rng.uniform(0.7, 0.95, n)).round()
    n_functions = np.maximum(1, (sloc / rng.uniform(10, 40, n)).round())
    n_classes = rng.poisson(np.clip(sloc / 150, 0.1, 10))
    cc_per_func = rng.gamma(2.0, 1.8, n) + 1
    cc_total = (n_functions * cc_per_func).round()
    cc_max = np.minimum(cc_total, (cc_per_func * rng.uniform(1.5, 4, n)).round())
    cc_mean = cc_total / n_functions
    h_volume = lloc * rng.uniform(5, 9, n)
    h_difficulty = rng.gamma(4, 3, n) + cc_mean * 1.5
    h_effort = h_volume * h_difficulty
    h_bugs = h_volume / 3000
    mi = np.clip(
        171 - 5.2 * np.log(h_volume + 1) - 0.23 * cc_total - 16.2 * np.log(sloc) + rng.normal(0, 8, n),
        0, 100,
    )

    latent = (
        0.9 * _z(np.log(sloc)) + 0.8 * _z(np.log1p(cc_max)) + 0.5 * _z(np.log1p(h_effort))
        - 0.6 * _z(comment_ratio) - 0.5 * _z(mi) + rng.normal(0, 1.3, n)
    )
    lo, hi = -10.0, 10.0
    for _ in range(60):  # bisection : calibrer le biais pour viser defect_rate
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(latent + mid)))).mean() > defect_rate:
            hi = mid
        else:
            lo = mid
    proba = 1 / (1 + np.exp(-(latent + (lo + hi) / 2)))
    defects = (rng.random(n) < proba).astype(int)

    df = pd.DataFrame({
        "loc": loc, "sloc": sloc, "lloc": lloc, "comments": comments, "blank": blank,
        "comment_ratio": comment_ratio, "n_functions": n_functions, "n_classes": n_classes,
        "cc_total": cc_total, "cc_max": cc_max, "cc_mean": cc_mean,
        "h_volume": h_volume, "h_difficulty": h_difficulty, "h_effort": h_effort,
        "h_bugs": h_bugs, "mi": mi, TARGET: defects,
    })
    # Un peu de bruit "réel" : valeurs manquantes et doublons à nettoyer
    for col in rng.choice(df.columns[:-1], 3, replace=False):
        df.loc[rng.choice(n, int(n * 0.01), replace=False), col] = np.nan
    return pd.concat([df, df.sample(15, random_state=seed)], ignore_index=True)


# --------------------------------------------------------------------------
# Sources de données
# --------------------------------------------------------------------------
class DataLoader(ABC):
    @abstractmethod
    def load(self) -> pd.DataFrame: ...


class CsvLoader(DataLoader):
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset introuvable : {self.path}")
        df = pd.read_csv(self.path)
        missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes dans le dataset : {missing}")
        return df


class SyntheticLoader(DataLoader):
    def __init__(self, n: int = 2500):
        self.n = n

    def load(self) -> pd.DataFrame:
        return generate(self.n)


class LoaderFactory:
    @staticmethod
    def create(source: str | None, n_samples: int = 2500) -> DataLoader:
        if source in (None, "", "synthetic"):
            return SyntheticLoader(n_samples)
        return CsvLoader(source)
