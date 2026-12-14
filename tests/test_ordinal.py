import numpy as np
from sklearn.base import clone

from ordinal import CumulativeOrdinalClassifier


def ordered_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 5, n)
    X = np.column_stack([y + rng.normal(0, 0.6, n), rng.normal(0, 1, (n, 3))])
    return X, y


def test_probabilities_are_valid():
    X, y = ordered_data()
    proba = CumulativeOrdinalClassifier(C=1.0).fit(X, y).predict_proba(X)
    assert proba.shape == (len(y), 5)
    assert np.all(proba >= -1e-12)
    assert np.allclose(proba.sum(axis=1), 1)


def test_learns_an_ordered_signal():
    X, y = ordered_data()
    model = CumulativeOrdinalClassifier(C=1.0).fit(X[:300], y[:300])
    pred = model.predict(X[300:])
    assert np.mean(pred == y[300:]) > 0.6
    assert np.mean(np.abs(pred - y[300:]) <= 1) > 0.95


def test_works_with_sklearn_tools():
    X, y = ordered_data()
    model = clone(CumulativeOrdinalClassifier(C=0.5)).fit(X, y)
    assert list(model.classes_) == [0, 1, 2, 3, 4]
    assert model.get_params()["C"] == 0.5


def test_json_round_trip_gives_the_same_probabilities(tmp_path):
    from ordinal import JsonOrdinalModel
    X, y = ordered_data()
    model = CumulativeOrdinalClassifier(C=1.0).fit(X, y)
    path = tmp_path / "model.json"
    model.to_json(str(path), {"note": "test"})
    loaded = JsonOrdinalModel(str(path))
    assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))
    assert loaded.metadata == {"note": "test"}


def test_shared_model_file_loads():
    import os
    from ordinal import JsonOrdinalModel
    path = os.path.join(os.path.dirname(__file__), "..", "trained", "grader_deepdrid.json")
    model = JsonOrdinalModel(path)
    proba = model.predict_proba(np.zeros((2, 512)))
    assert proba.shape == (2, 5) and np.allclose(proba.sum(axis=1), 1)


def _drop_grade(grade):
    X, y = ordered_data()
    keep = y != grade
    return X[keep], y[keep]


def test_missing_top_grade_does_not_crash():
    X, y = _drop_grade(4)
    proba = CumulativeOrdinalClassifier(C=1.0).fit(X, y).predict_proba(X)
    assert proba.shape == (len(y), 5)
    assert np.allclose(proba.sum(axis=1), 1)
    assert np.all(proba[:, 4] == 0)


def test_missing_bottom_grade_does_not_crash():
    X, y = _drop_grade(0)
    proba = CumulativeOrdinalClassifier(C=1.0).fit(X, y).predict_proba(X)
    assert proba.shape == (len(y), 5)
    assert np.allclose(proba.sum(axis=1), 1)
    assert np.all(proba[:, 0] == 0)


def test_json_round_trip_with_a_missing_grade(tmp_path):
    from ordinal import JsonOrdinalModel
    X, y = _drop_grade(4)
    model = CumulativeOrdinalClassifier(C=1.0).fit(X, y)
    path = tmp_path / "model.json"
    model.to_json(str(path))
    loaded = JsonOrdinalModel(str(path))
    assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))
