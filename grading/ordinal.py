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
        self.models_ = [self._binary_model().fit(X, (y > k).astype(int))
                        for k in range(self.n_grades - 1)]
        return self

    def predict_proba(self, X):
        above = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        above = np.minimum.accumulate(above, axis=1)   # P(> k) cannot rise with k
        proba = np.empty((len(above), self.n_grades))
        proba[:, 0] = 1 - above[:, 0]
        proba[:, 1:-1] = above[:, :-1] - above[:, 1:]
        proba[:, -1] = above[:, -1]
        return proba

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def to_json(self, path, metadata=None):
        """Save the fitted model as plain numbers (no pickle), so it is safe to share and load."""
        cuts = []
        for model in self.models_:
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
        self._cuts = [(np.array(c["mean"]), np.array(c["scale"]), np.array(c["coef"]), c["intercept"])
                      for c in data["cuts"]]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        above = np.column_stack([1 / (1 + np.exp(-(((X - mean) / scale) @ coef + intercept)))
                                 for mean, scale, coef, intercept in self._cuts])
        above = np.minimum.accumulate(above, axis=1)
        proba = np.empty((len(above), self.n_grades))
        proba[:, 0] = 1 - above[:, 0]
        proba[:, 1:-1] = above[:, :-1] - above[:, 1:]
        proba[:, -1] = above[:, -1]
        return proba

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
