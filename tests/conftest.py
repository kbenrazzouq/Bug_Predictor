import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.api import create_app  # noqa: E402
from core.dataset import generate as generate_dataset  # noqa: E402
from pipeline import trainer  # noqa: E402
from pipeline.predictor import Predictor  # noqa: E402


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    """Entraîne un petit modèle rapide dans un dossier temporaire."""
    d = tmp_path_factory.mktemp("model")
    path = d / "model.joblib"
    trainer.train(generate_dataset(600), model_path=path, reports_dir=d / "reports",
                  tune=False, plots=False)
    return path


@pytest.fixture()
def client(model_path):
    Predictor.reset()
    return create_app(model_path).test_client()


SAMPLE_CODE = '''
def add(a, b):
    """Additionne deux nombres."""
    return a + b


class Calc:
    def div(self, a, b):
        if b == 0:
            raise ValueError("division par zéro")
        return a / b
'''
