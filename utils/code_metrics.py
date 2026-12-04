"""Extraction de métriques logicielles depuis du code Python (via radon).

Ces métriques (taille, complexité cyclomatique, Halstead, indice de
maintenabilité) sont les variables explicatives classiques de la
prédiction de défauts logiciels.
"""
from __future__ import annotations

import ast

from radon.complexity import cc_visit
from radon.metrics import h_visit, mi_visit
from radon.raw import analyze

FEATURES = [
    "loc", "sloc", "lloc", "comments", "blank", "comment_ratio",
    "n_functions", "n_classes",
    "cc_total", "cc_max", "cc_mean",
    "h_volume", "h_difficulty", "h_effort", "h_bugs",
    "mi",
]

FEATURE_LABELS = {
    "loc": "Lignes totales",
    "sloc": "Lignes de code source",
    "lloc": "Lignes logiques",
    "comments": "Commentaires",
    "blank": "Lignes vides",
    "comment_ratio": "Ratio de commentaires",
    "n_functions": "Nombre de fonctions",
    "n_classes": "Nombre de classes",
    "cc_total": "Complexité cyclomatique totale",
    "cc_max": "Complexité cyclomatique max",
    "cc_mean": "Complexité cyclomatique moyenne",
    "h_volume": "Volume de Halstead",
    "h_difficulty": "Difficulté de Halstead",
    "h_effort": "Effort de Halstead",
    "h_bugs": "Bugs estimés (Halstead)",
    "mi": "Indice de maintenabilité",
}


def _collect_function_blocks(blocks) -> tuple[list[int], int]:
    """Retourne (complexités des fonctions/méthodes, nombre de classes).

    radon renvoie déjà les méthodes comme des blocs « Function » à plat :
    on ne descend donc pas dans Class.methods (sinon double comptage).
    """
    complexities: list[int] = []
    n_classes = 0
    for block in blocks:
        if block.__class__.__name__ == "Class":
            n_classes += 1
        else:
            complexities.append(block.complexity)
            sub, sub_classes = _collect_function_blocks(getattr(block, "closures", []))
            complexities += sub
            n_classes += sub_classes
    return complexities, n_classes


def extract_metrics(code: str) -> dict[str, float] | None:
    """Calcule les métriques d'un fichier Python.

    Retourne None si le code est vide ou syntaxiquement invalide.
    """
    if not code or not code.strip():
        return None
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return None

    raw = analyze(code)
    complexities, n_classes = _collect_function_blocks(cc_visit(code))
    halstead = h_visit(code).total
    try:
        mi = float(mi_visit(code, multi=True))
    except Exception:  # radon peut échouer sur des cas limites
        mi = 100.0

    n_functions = len(complexities)
    cc_total = sum(complexities)
    sloc = raw.sloc
    metrics = {
        "loc": raw.loc,
        "sloc": sloc,
        "lloc": raw.lloc,
        "comments": raw.comments,
        "blank": raw.blank,
        "comment_ratio": raw.comments / sloc if sloc else 0.0,
        "n_functions": n_functions,
        "n_classes": n_classes,
        "cc_total": cc_total,
        "cc_max": max(complexities) if complexities else 0,
        "cc_mean": cc_total / n_functions if n_functions else 0.0,
        "h_volume": halstead.volume,
        "h_difficulty": halstead.difficulty,
        "h_effort": halstead.effort,
        "h_bugs": halstead.bugs,
        "mi": mi,
    }
    return {k: round(float(v), 4) for k, v in metrics.items()}
