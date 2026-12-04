"""Contrat commun des modèles et fabrique.

Patterns :
  * Strategy        — chaque algorithme (régression logistique, forêt aléatoire…)
                      est une sous-classe interchangeable de `BugModel`.
  * Template Method — `BugModel.build_pipeline()` fixe les étapes communes
                      (imputation → écrêtage → normalisation → classifieur) ;
                      seule `make_classifier()` change selon l'algorithme.
  * Factory         — `ModelFactory` crée le bon modèle à partir de son nom.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.preprocessing import Winsorizer


class BugModel(ABC):
    """Un algorithme de prédiction de défauts (stratégie)."""

    name: str = ""          # renseigné par @ModelFactory.register
    display_name: str = ""

    @property
    @abstractmethod
    def param_grid(self) -> dict:
        """Grille d'hyperparamètres explorée par l'optimiseur."""

    @abstractmethod
    def make_classifier(self):
        """Retourne le classifieur scikit-learn (étape variable)."""

    def build_pipeline(self) -> Pipeline:
        """Template method : étapes communes + classifieur propre au modèle."""
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("winsor", Winsorizer()),
            ("scaler", StandardScaler()),
            ("clf", self.make_classifier()),
        ])


class ModelFactory:
    """Registre et fabrique des modèles disponibles."""

    _registry: dict[str, type[BugModel]] = {}

    @classmethod
    def register(cls, name: str):
        """Décorateur : enregistre une sous-classe de BugModel sous un nom."""
        def decorator(model_cls: type[BugModel]) -> type[BugModel]:
            model_cls.name = name
            cls._registry[name] = model_cls
            return model_cls
        return decorator

    @classmethod
    def _load_all(cls) -> None:
        # L'import déclenche les décorateurs @register (import tardif : évite
        # une dépendance circulaire avec les modules d'algorithmes).
        from core import logistic_regression  # noqa: F401
        from core import random_forest  # noqa: F401
        from core import gradient_boosting  # noqa: F401
        from core import neural_network  # noqa: F401

    @classmethod
    def available(cls) -> list[str]:
        cls._load_all()
        return list(cls._registry)

    @classmethod
    def get(cls, name: str) -> BugModel:
        cls._load_all()
        if name not in cls._registry:
            raise ValueError(f"Modèle inconnu : {name}")
        return cls._registry[name]()

    @classmethod
    def create(cls, name: str) -> Pipeline:
        """Pipeline complet prêt à être entraîné."""
        return cls.get(name).build_pipeline()
