"""
Ordinal classifier for disease grades.

DR grades are ordered (0 < 1 < 2 < 3 < 4), but a plain multinomial classifier
treats them as unrelated labels. With very few examples of one grade (only a
handful of grade 3 photos), it then learns almost nothing about that grade.

This classifier follows Frank & Hall (2001), "A Simple Approach to Ordinal
Classification": one binary logistic regression per cut point answers "is
the grade higher than k?" for k = 0..3. Each binary question uses every
photo, so the rare grade still informs the cuts on both sides of it. The
cumulative probabilities are made non-increasing and turned into one
probability per grade:

    P(grade = 0) = 1 - P(> 0)
    P(grade = k) = P(> k-1) - P(> k)
    P(grade = 4) = P(> 3)
"""

import json

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _grade_probabilities(above):
    """Turn P(grade > k) for k = 0..n-2 into one probability per grade."""
    above = np.minimum.accumulate(above, axis=1)   # P(> k) cannot rise with k
    proba = np.empty((len(above), above.shape[1] + 1))
    proba[:, 0] = 1 - above[:, 0]
    proba[:, 1:-1] = above[:, :-1] - above[:, 1:]
    proba[:, -1] = above[:, -1]
    return proba


class CumulativeOrdinalClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, C=0.1, n_grades=5):
        self.C = C
        self.n_grades = n_grades

    def _binary_model(self):
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000))

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.arange(self.n_grades)
        # A cut point needs examples on both sides. If the training data has no
        # photo above (or none at or below) grade k, the answer to "is the grade
        # higher than k?" is the same for everyone, so it is stored as a constant
        # instead of fitting a model that cannot be trained.
        self.models_ = []
        for k in range(self.n_grades - 1):
            above = (y > k).astype(int)
            if above.min() == above.max():
                self.models_.append(float(above[0]))
            else:
                self.models_.append(self._binary_model().fit(X, above))
        return self

    def predict_proba(self, X):
        above = np.column_stack([
            np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
            for m in self.models_])
        return _grade_probabilities(above)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def to_json(self, path, metadata=None):
        """Save the fitted model as plain numbers (no pickle), so it is safe to share and load."""
        cuts = []
        for model in self.models_:
            if isinstance(model, float):
                cuts.append({"constant": model})
                continue
            scaler, logistic = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
            cuts.append({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                         "coef": logistic.coef_[0].tolist(), "intercept": float(logistic.intercept_[0])})
        with open(path, "w") as f:
            json.dump({"type": "cumulative_ordinal", "C": self.C, "n_grades": self.n_grades,
                       "metadata": metadata or {}, "cuts": cuts}, f)


class JsonOrdinalModel:
    """A CumulativeOrdinalClassifier loaded from to_json(). Prediction only."""

    def __init__(self, path):
        with open(path) as f:
            data = json.load(f)
        self.metadata = data.get("metadata", {})
        self.n_grades = data["n_grades"]
        self.classes_ = np.arange(self.n_grades)
        self._cuts = [float(c["constant"]) if "constant" in c else
                      (np.array(c["mean"]), np.array(c["scale"]), np.array(c["coef"]), c["intercept"])
                      for c in data["cuts"]]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        above = np.column_stack([
            np.full(len(X), cut) if isinstance(cut, float)
            else 1 / (1 + np.exp(-(((X - cut[0]) / cut[1]) @ cut[2] + cut[3])))
            for cut in self._cuts])
        return _grade_probabilities(above)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
