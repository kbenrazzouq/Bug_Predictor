"""Interface web : pages HTML (templates/) et accès aux graphiques d'évaluation."""
from flask import Blueprint, render_template, send_from_directory

from config import REPORTS_DIR

web = Blueprint("web", __name__)


@web.get("/")
def index():
    """Page d'accueil : analyse de code, upload, dépôt Git, performances du modèle."""
    return render_template("index.html")


@web.get("/reports/<path:name>")
def reports(name):
    """Sert les graphiques générés à l'évaluation (matrice de confusion, ROC…)."""
    return send_from_directory(REPORTS_DIR, name)
