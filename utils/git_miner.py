"""Extraction de l'historique Git : commits, auteurs, corrections de bugs par fichier.

Un commit est considéré comme « correctif » si son message contient
fix / bug / defect / patch / hotfix / issue (heuristique SZZ simplifiée).
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from utils.code_metrics import extract_metrics
from config import TARGET

FIX_PATTERN = re.compile(r"\b(fix(e[sd])?|bug(s|fix)?|defect|patch|hotfix|issue|crash|regression)\b", re.I)
GITHUB_URL = re.compile(r"^https://github\.com/[\w.-]+/[\w.-]+?(\.git)?/?$")
IGNORED_DIRS = {".git", "venv", ".venv", "node_modules", "__pycache__", "build", "dist", ".tox"}


@dataclass
class GitStats:
    n_commits: int = 0
    n_fix_commits: int = 0
    authors: set = field(default_factory=set)

    @property
    def n_authors(self) -> int:
        return len(self.authors)

    def as_dict(self) -> dict:
        return {"n_commits": self.n_commits, "n_fix_commits": self.n_fix_commits, "n_authors": self.n_authors}


def is_git_repo(path: str | Path) -> bool:
    return (Path(path) / ".git").exists()


def is_valid_github_url(url: str) -> bool:
    return bool(GITHUB_URL.match(url.strip()))


def clone_repo(url: str, dest: str | Path, timeout: int = 120) -> Path:
    """Clone un dépôt GitHub public (URL validée pour éviter les abus)."""
    if not is_valid_github_url(url):
        raise ValueError("Seules les URLs https://github.com/<user>/<repo> sont acceptées.")
    subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", url, str(dest)],
                   check=True, timeout=timeout, capture_output=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet"], check=True, timeout=timeout,
                   capture_output=True)
    return Path(dest)


def mine_history(repo: str | Path, max_commits: int = 20000) -> dict[str, GitStats]:
    """Retourne {chemin_relatif.py: GitStats} pour tous les fichiers .py de l'historique."""
    out = subprocess.run(
        ["git", "-C", str(repo), "log", f"--max-count={max_commits}", "--no-merges", "--no-renames",
         "--name-only", "--pretty=format:@@%H|%an|%s"],
        check=True, capture_output=True, text=True, errors="replace", timeout=300,
    ).stdout
    stats: dict[str, GitStats] = defaultdict(GitStats)
    author, is_fix = "", False
    for line in out.splitlines():
        if line.startswith("@@"):
            _, author, subject = line.split("|", 2)
            is_fix = bool(FIX_PATTERN.search(subject))
        elif line.endswith(".py"):
            s = stats[line]
            s.n_commits += 1
            s.n_fix_commits += int(is_fix)
            s.authors.add(author)
    return dict(stats)


def iter_python_files(root: str | Path, max_files: int = 2000):
    root = Path(root)
    count = 0
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root)
        if any(part in IGNORED_DIRS for part in rel.parts):
            continue
        yield rel.as_posix(), p
        count += 1
        if count >= max_files:
            return


def build_dataset(repo: str | Path, min_fix_commits: int = 2, max_files: int = 2000) -> pd.DataFrame:
    """Construit un dataset étiqueté : métriques du code actuel + label 'defects'.

    defects = 1 si le fichier a été modifié par au moins `min_fix_commits`
    commits correctifs.
    """
    history = mine_history(repo)
    rows = []
    for rel, path in iter_python_files(repo, max_files):
        try:
            code = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        metrics = extract_metrics(code)
        if metrics is None or rel not in history:
            continue
        g = history[rel]
        rows.append({"file": f"{Path(repo).name}/{rel}", **metrics, **g.as_dict(),
                     TARGET: int(g.n_fix_commits >= min_fix_commits)})
    return pd.DataFrame(rows)


def clone_and_build(url: str, retries: int = 3, **kwargs) -> pd.DataFrame:
    """Clone (avec quelques tentatives en cas de coupure réseau) puis construit le dataset."""
    for attempt in range(retries):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                repo = clone_repo(url, Path(tmp) / "repo")
            except subprocess.CalledProcessError:
                if attempt == retries - 1:
                    raise
                continue
            return _build_from_clone(repo, url, **kwargs)


def _build_from_clone(repo: Path, url: str, **kwargs) -> pd.DataFrame:
    df = build_dataset(repo, **kwargs)
    name = url.rstrip("/").split("/")[-1].removesuffix(".git")
    df["file"] = df["file"].str.replace("^repo/", f"{name}/", regex=True)
    return df
