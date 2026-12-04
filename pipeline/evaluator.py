"""Évaluation du modèle sur le jeu de test : métriques et graphiques."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve

from config import RANDOM_STATE
from utils.code_metrics import FEATURE_LABELS
from utils.metrics import compute_metrics


class Evaluator:
    """Évalue un pipeline entraîné sur des données jamais vues."""

    def evaluate(self, pipeline, X_test, y_test, threshold: float, comparison: dict,
                 out_dir: Path, plots: bool = True) -> dict:
        proba = pipeline.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, proba, threshold)
        if plots:
            save_plots(pipeline, X_test, y_test, proba, metrics, comparison,
                       FEATURE_LABELS, Path(out_dir))
        return metrics


def save_plots(pipeline, X_test, y_test, proba, metrics: dict, comparison: dict,
               feature_labels: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = metrics["confusion_matrix"]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    ax.imshow(mat, cmap="Blues")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, v, ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["Sain", "Bug"]); ax.set_yticks([0, 1], ["Sain", "Bug"])
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.set_title("Matrice de confusion")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=130); plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, proba)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']}")
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(xlabel="Faux positifs", ylabel="Rappel", title="Courbe ROC"); axes[0].legend()
    axes[1].plot(rec, prec, label=f"AP = {metrics['pr_auc']}")
    axes[1].set(xlabel="Rappel", ylabel="Précision", title="Courbe Précision-Rappel"); axes[1].legend()
    fig.tight_layout(); fig.savefig(out_dir / "roc_pr_curves.png", dpi=130); plt.close(fig)

    imp = permutation_importance(pipeline, X_test, y_test, scoring="roc_auc", n_repeats=5,
                                 random_state=RANDOM_STATE, n_jobs=-1)
    order = np.argsort(imp.importances_mean)[-10:]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = [feature_labels.get(X_test.columns[i], X_test.columns[i]) for i in order]
    ax.barh(names, imp.importances_mean[order], color="#4f46e5")
    ax.set_title("Importance des variables (permutation, Δ AUC)")
    fig.tight_layout(); fig.savefig(out_dir / "feature_importance.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(comparison)
    ax.bar(names, [comparison[n]["roc_auc_cv"] for n in names], color="#0ea5e9")
    ax.set_ylim(0.5, 1); ax.set_title("Comparaison des modèles (ROC-AUC, validation croisée)")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout(); fig.savefig(out_dir / "model_comparison.png", dpi=130); plt.close(fig)

    top = {X_test.columns[i]: float(imp.importances_mean[i]) for i in np.argsort(imp.importances_mean)[::-1]}
    metrics["feature_importance"] = {k: round(v, 5) for k, v in top.items()}
