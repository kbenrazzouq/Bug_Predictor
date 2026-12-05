"""Service d'analyse : transforme des fichiers sources en classement de risque."""
from __future__ import annotations

import io
import zipfile
from collections import Counter
from pathlib import Path

from utils import git_miner
from pipeline.predictor import Predictor
from config import MAX_FILES_PER_ANALYSIS

MAX_ZIP_UNCOMPRESSED = 50 * 1024 * 1024  # protection contre les zip bombs


def analyze_sources(predictor: Predictor, sources: list[tuple[str, str]],
                    git_stats: dict | None = None) -> dict:
    """sources = [(nom_fichier, code)] -> résultats triés par probabilité décroissante."""
    results, skipped = [], []
    for name, code in sources[:MAX_FILES_PER_ANALYSIS]:
        pred = predictor.predict_code(code)
        if pred is None:
            skipped.append({"file": name, "reason": "vide ou syntaxe Python invalide"})
            continue
        item = {"file": name, **pred}
        if git_stats and name in git_stats:
            item["git"] = git_stats[name].as_dict()
        results.append(item)
    results.sort(key=lambda r: r["probability"], reverse=True)
    counts = Counter(r["risk"] for r in results)
    return {
        "summary": {"analyzed": len(results), "skipped": len(skipped),
                    "high": counts.get("élevé", 0), "medium": counts.get("moyen", 0),
                    "low": counts.get("faible", 0), "threshold": predictor.threshold},
        "results": results, "skipped": skipped,
    }


def sources_from_directory(root: str | Path) -> list[tuple[str, str]]:
    sources = []
    for rel, path in git_miner.iter_python_files(root, MAX_FILES_PER_ANALYSIS):
        sources.append((rel, path.read_text(encoding="utf-8", errors="replace")))
    return sources


def sources_from_zip(data: bytes) -> list[tuple[str, str]]:
    """Lit les .py d'un zip en refusant les chemins dangereux."""
    sources, total = [], 0
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or not name.endswith(".py"):
                continue
            if name.startswith("/") or ".." in Path(name).parts:
                continue  # path traversal
            if any(part in git_miner.IGNORED_DIRS for part in Path(name).parts):
                continue
            total += info.file_size
            if total > MAX_ZIP_UNCOMPRESSED:
                raise ValueError("Archive trop volumineuse une fois décompressée.")
            sources.append((name, zf.read(info).decode("utf-8", errors="replace")))
            if len(sources) >= MAX_FILES_PER_ANALYSIS:
                break
    return sources
