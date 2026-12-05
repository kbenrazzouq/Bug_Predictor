"""API REST Flask de prédiction (les pages web sont dans interface_web.py)."""
from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

from flask import Flask, jsonify, request

from app.interface_web import web
from config import BASE_DIR, MAX_UPLOAD_MB, MODEL_PATH
from pipeline import analysis
from pipeline.predictor import ModelNotTrainedError, Predictor
from utils import git_miner
from utils.code_metrics import FEATURE_LABELS


def create_app(model_path: str | Path = MODEL_PATH) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "app" / "templates"),
        static_folder=str(BASE_DIR / "app" / "static")
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    app.config["MODEL_PATH"] = str(model_path)

    def predictor() -> Predictor:
        return Predictor.instance(app.config["MODEL_PATH"])

    @app.errorhandler(ModelNotTrainedError)
    def _not_trained(e):
        return jsonify(error=str(e)), 503

    @app.errorhandler(413)
    def _too_large(_):
        return jsonify(
            error=f"Fichier trop volumineux (max {MAX_UPLOAD_MB} Mo)."
        ), 413

    @app.errorhandler(ValueError)
    def _bad_value(e):
        return jsonify(error=str(e)), 400

    app.register_blueprint(web)  # interface web : voir app/interface_web.py

    @app.get("/api/health")
    def health():
        try:
            predictor()
            return jsonify(status="ok", model_loaded=True)
        except ModelNotTrainedError:
            return jsonify(status="degraded", model_loaded=False), 503

    @app.get("/api/metrics")
    def metrics():
        return jsonify(**predictor().info, feature_labels=FEATURE_LABELS)

    @app.post("/api/predict")
    def predict():
        """Corps JSON : {"code": "..."} ou {"metrics": {...}}."""
        body = request.get_json(silent=True) or {}

        if "code" in body:
            res = analysis.analyze_sources(
                predictor(),
                [(body.get("filename", "snippet.py"), body["code"])]
            )
            if not res["results"]:
                return jsonify(
                    error="Code vide ou syntaxe Python invalide."
                ), 400
            return jsonify(res)

        if "metrics" in body:
            return jsonify(predictor().predict_metrics(body["metrics"]))

        return jsonify(error="Fournir 'code' ou 'metrics'."), 400

    @app.post("/api/upload")
    def upload():
        files = request.files.getlist("files")

        if not files:
            return jsonify(error="Aucun fichier reçu."), 400

        sources: list[tuple[str, str]] = []

        for f in files:
            name = Path(f.filename or "").name
            data = f.read()

            if name.lower().endswith(".zip"):
                try:
                    sources += analysis.sources_from_zip(data)
                except zipfile.BadZipFile:
                    return jsonify(
                        error=f"Archive ZIP invalide : {name}."
                    ), 400

            elif name.lower().endswith(".py"):
                sources.append(
                    (name, data.decode("utf-8", errors="replace"))
                )

        if not sources:
            return jsonify(
                error="Envoyez des fichiers .py ou une archive .zip."
            ), 400

        return jsonify(analysis.analyze_sources(predictor(), sources))

    @app.post("/api/analyze-repo")
    def analyze_repo():
        """Corps JSON : {"path": "/chemin/depot"} ou {"url": "https://github.com/u/r"}."""
        body = request.get_json(silent=True) or {}

        if body.get("url"):
            with tempfile.TemporaryDirectory() as tmp:
                repo = git_miner.clone_repo(
                    body["url"], Path(tmp) / "repo"
                )
                return jsonify(_analyze_repo(repo))

        if body.get("path"):
            repo = Path(body["path"])

            if not repo.is_dir() or not git_miner.is_git_repo(repo):
                return jsonify(
                    error="Chemin invalide : ce n'est pas un dépôt Git."
                ), 400

            return jsonify(_analyze_repo(repo))

        return jsonify(
            error="Fournir 'url' (GitHub) ou 'path' (dépôt local)."
        ), 400

    def _analyze_repo(repo: Path) -> dict:
        history = git_miner.mine_history(repo)
        return analysis.analyze_sources(
            predictor(),
            analysis.sources_from_directory(repo),
            history
        )

    return app