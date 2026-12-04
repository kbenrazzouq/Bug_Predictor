"""Modèle : réseau de neurones (perceptron multicouche, scikit-learn)."""
from sklearn.neural_network import MLPClassifier

from config import RANDOM_STATE
from core.model import BugModel, ModelFactory


@ModelFactory.register("neural_network")
class NeuralNetworkModel(BugModel):
    display_name = "Réseau de neurones (MLP)"

    @property
    def param_grid(self) -> dict:
        return {"clf__hidden_layer_sizes": [(32, 16), (64,)], "clf__alpha": [1e-4, 1e-2]}

    def make_classifier(self):
        return MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=600,
                             early_stopping=True, random_state=RANDOM_STATE)
