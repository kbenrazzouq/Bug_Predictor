"""Modèle : régression logistique (baseline interprétable)."""
from sklearn.linear_model import LogisticRegression

from config import RANDOM_STATE
from core.model import BugModel, ModelFactory


@ModelFactory.register("logistic_regression")
class LogisticRegressionModel(BugModel):
    display_name = "Régression logistique"

    @property
    def param_grid(self) -> dict:
        return {"clf__C": [0.1, 1.0, 10.0]}

    def make_classifier(self):
        return LogisticRegression(max_iter=2000, class_weight="balanced",
                                  random_state=RANDOM_STATE)
