"""Modèle : Gradient Boosting (arbres construits séquentiellement)."""
from sklearn.ensemble import GradientBoostingClassifier

from config import RANDOM_STATE
from core.model import BugModel, ModelFactory


@ModelFactory.register("gradient_boosting")
class GradientBoostingModel(BugModel):
    display_name = "Gradient Boosting"

    @property
    def param_grid(self) -> dict:
        return {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [2, 3]}

    def make_classifier(self):
        return GradientBoostingClassifier(random_state=RANDOM_STATE)
