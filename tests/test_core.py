import pytest
from sklearn.model_selection import StratifiedKFold

from core.dataset import generate
from core.model import BugModel, ModelFactory
from core.optimizer import HyperparameterOptimizer, ThresholdOptimizer
from utils import preprocessing
from utils.code_metrics import FEATURES
from utils.metrics import best_threshold, compute_metrics


@pytest.fixture(scope="module")
def data():
    df, _ = preprocessing.clean(generate(500), FEATURES)
    return preprocessing.split(df, FEATURES)


def test_four_models_registered_as_strategies():
    names = ModelFactory.available()
    assert names == ["logistic_regression", "random_forest", "gradient_boosting", "neural_network"]
    assert all(isinstance(ModelFactory.get(n), BugModel) for n in names)


def test_template_method_gives_same_steps_for_every_model():
    for name in ModelFactory.available():
        steps = [s for s, _ in ModelFactory.create(name).steps]
        assert steps == ["imputer", "winsor", "scaler", "clf"]


def test_neural_network_trains_and_predicts_probabilities(data):
    X_train, X_test, y_train, _ = data
    pipe = ModelFactory.create("neural_network").fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_hyperparameter_optimizer_returns_best_params(data):
    X_train, _, y_train, _ = data
    model = ModelFactory.get("logistic_regression")
    pipe, params = HyperparameterOptimizer(model.param_grid, cv=3).optimize(
        model.build_pipeline(), X_train, y_train)
    assert "clf__C" in params and hasattr(pipe, "predict_proba")


def test_threshold_optimizer_returns_value_in_unit_interval(data):
    X_train, _, y_train, _ = data
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    thr = ThresholdOptimizer(cv).select(ModelFactory.create("logistic_regression"), X_train, y_train)
    assert 0 < thr < 1


def test_metrics_confusion_matrix_is_consistent():
    y = [0, 0, 1, 1]
    m = compute_metrics(y, [0.1, 0.6, 0.4, 0.9], 0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert 0 < best_threshold(y, [0.1, 0.6, 0.4, 0.9]) < 1
