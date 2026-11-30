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
