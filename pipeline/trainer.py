"""Entraînement : comparaison de modèles, réglage, choix du seuil, sauvegarde."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
from sklearn.model_selection import StratifiedKFold, cross_validate

from core.model import ModelFactory
from core.optimizer import HyperparameterOptimizer, ThresholdOptimizer
from config import MODEL_PATH, RANDOM_STATE, REPORTS_DIR, TARGET
from pipeline.evaluator import Evaluator
from utils import preprocessing
from utils.code_metrics import FEATURES


def train(df, model_path: Path = MODEL_PATH, reports_dir: Path = REPORTS_DIR,
          data_source: str = "synthetic", tune: bool = True, plots: bool = True,
          models: list[str] | None = None) -> dict:
    df, cleaning = preprocessing.clean(df, FEATURES, TARGET)
    X_train, X_test, y_train, y_test = preprocessing.split(df, FEATURES, TARGET)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    # 1) Comparaison des modèles par validation croisée
    comparison = {}
    for name in models or ModelFactory.available():
        res = cross_validate(ModelFactory.create(name), X_train, y_train, cv=cv,
                             scoring=["roc_auc", "f1", "recall", "precision"], n_jobs=-1)
        comparison[name] = {f"{m}_cv": round(float(res[f"test_{m}"].mean()), 4)
                            for m in ["roc_auc", "f1", "recall", "precision"]}
    best_name = max(comparison, key=lambda n: comparison[n]["roc_auc_cv"])

    # 2) Réglage des hyperparamètres du meilleur modèle
    best_model = ModelFactory.get(best_name)
    pipeline = best_model.build_pipeline()
    best_params = {}
    if tune:
        pipeline, best_params = HyperparameterOptimizer(best_model.param_grid).optimize(
            pipeline, X_train, y_train)

    # 3) Seuil de décision choisi sur prédictions hors-pli (pas sur le test)
    threshold = ThresholdOptimizer(cv).select(pipeline, X_train, y_train)
    pipeline.fit(X_train, y_train)

    # 4) Évaluation finale sur le jeu de test jamais vu
    metrics = Evaluator().evaluate(pipeline, X_test, y_test, threshold, comparison,
                                   Path(reports_dir), plots=plots)

    artifact = {
        "pipeline": pipeline, "features": FEATURES, "threshold": threshold,
        "model_name": best_name, "best_params": best_params, "metrics": metrics,
        "comparison": comparison, "cleaning": cleaning, "data_source": data_source,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": len(X_train), "n_test": len(X_test),
    }
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    summary = {k: v for k, v in artifact.items() if k != "pipeline"}
    (Path(reports_dir) / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
