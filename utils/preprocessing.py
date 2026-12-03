"""Prétraitement et nettoyage des données."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE, TARGET


class Winsorizer(BaseEstimator, TransformerMixin):
    """Écrête les valeurs extrêmes aux quantiles appris sur le train
    (évite la fuite de données vers le jeu de test)."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def clean(df: pd.DataFrame, features: list[str], target: str = TARGET) -> tuple[pd.DataFrame, dict]:
    """Nettoyage de base : doublons, cible manquante, valeurs infinies."""
    report = {"rows_initial": len(df)}
    df = df.drop_duplicates().copy()
    report["duplicates_removed"] = report["rows_initial"] - len(df)
    df = df.dropna(subset=[target])
    df[target] = df[target].astype(int).clip(0, 1)
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    report["missing_values"] = int(df[features].isna().sum().sum())
    report["rows_final"] = len(df)
    report["defect_rate"] = round(float(df[target].mean()), 4)
    return df.reset_index(drop=True), report


def split(df: pd.DataFrame, features: list[str], target: str = TARGET, test_size: float = 0.2):
    """Séparation train/test stratifiée (conserve la proportion de bugs)."""
    return train_test_split(
        df[features], df[target], test_size=test_size,
        stratify=df[target], random_state=RANDOM_STATE,
    )
