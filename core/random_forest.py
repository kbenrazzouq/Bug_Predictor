"""Modèle : forêt aléatoire (robuste, gère les relations non linéaires)."""
from sklearn.ensemble import RandomForestClassifier

from config import RANDOM_STATE
from core.model import BugModel, ModelFactory


@ModelFactory.register("random_forest")
class RandomForestModel(BugModel):
    display_name = "Random Forest"

    @property
    def param_grid(self) -> dict:
        return {"clf__n_estimators": [150, 300], "clf__max_depth": [6, 12, None],
                "clf__min_samples_leaf": [1, 3]}

    def make_classifier(self):
        return RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=RANDOM_STATE)
