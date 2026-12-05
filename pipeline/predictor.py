"""Prédiction — pattern Singleton : le modèle n'est chargé qu'une fois en mémoire."""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import joblib
import pandas as pd

from config import MODEL_PATH
from utils.code_metrics import extract_metrics
from utils.metrics import risk_level


class ModelNotTrainedError(RuntimeError):
    pass


class Predictor:
    _instances: dict[str, "Predictor"] = {}
    _lock = Lock()

    def __init__(self, model_path: Path):
        if not Path(model_path).exists():
            raise ModelNotTrainedError(
                "Aucun modèle entraîné trouvé. Lancez d'abord : python train.py")
        self._artifact = joblib.load(model_path)
        self.pipeline = self._artifact["pipeline"]
        self.features: list[str] = self._artifact["features"]
        self.threshold: float = self._artifact["threshold"]

    @classmethod
    def instance(cls, model_path: str | Path = MODEL_PATH) -> "Predictor":
        key = str(model_path)
        with cls._lock:
            if key not in cls._instances:
                cls._instances[key] = cls(Path(model_path))
            return cls._instances[key]

    @classmethod
    def reset(cls) -> None:
        cls._instances.clear()

    @property
    def info(self) -> dict:
        a = self._artifact
        return {k: a[k] for k in ("model_name", "metrics", "comparison", "data_source", "trained_at",
                                  "n_train", "n_test", "threshold", "best_params", "cleaning")}

    def predict_metrics(self, metrics: dict) -> dict:
        missing = [f for f in self.features if f not in metrics]
        if missing:
            raise ValueError(f"Métriques manquantes : {missing}")
        X = pd.DataFrame([{f: float(metrics[f]) for f in self.features}])
        proba = float(self.pipeline.predict_proba(X)[0, 1])
        return {"probability": round(proba, 4), "risk": risk_level(proba),
                "predicted_buggy": proba >= self.threshold}

    def predict_code(self, code: str) -> dict | None:
        metrics = extract_metrics(code)
        if metrics is None:
            return None
        return {**self.predict_metrics(metrics), "metrics": metrics}
