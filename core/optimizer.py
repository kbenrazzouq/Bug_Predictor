"""Optimisation : hyperparamètres (GridSearch) et seuil de décision."""
from __future__ import annotations

from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline

from utils.metrics import best_threshold


class HyperparameterOptimizer:
    """Recherche exhaustive des meilleurs hyperparamètres (ROC-AUC, validation croisée)."""

    def __init__(self, param_grid: dict, cv: int = 3, scoring: str = "roc_auc"):
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring

    def optimize(self, pipeline: Pipeline, X, y) -> tuple[Pipeline, dict]:
        grid = GridSearchCV(pipeline, self.param_grid, scoring=self.scoring,
                            cv=self.cv, n_jobs=-1)
        grid.fit(X, y)
        return grid.best_estimator_, grid.best_params_


class ThresholdOptimizer:
    """Choisit le seuil maximisant le F1 sur des prédictions hors-pli (jamais sur le test)."""

    def __init__(self, cv):
        self.cv = cv

    def select(self, pipeline: Pipeline, X, y) -> float:
        oof = cross_val_predict(pipeline, X, y, cv=self.cv, method="predict_proba")[:, 1]
        return best_threshold(y, oof)
