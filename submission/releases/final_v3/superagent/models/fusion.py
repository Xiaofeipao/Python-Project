"""Train-only out-of-fold convex probability fusion."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.utils.validation import check_is_fitted


class OOFProbabilityBlend(ClassifierMixin, BaseEstimator):
    def __init__(self, estimators, folds=3, regularization=10., random_state=42):
        self.estimators = estimators
        self.folds = folds
        self.regularization = regularization
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_, encoded, counts = np.unique(y, return_inverse=True, return_counts=True)
        if self.folds not in (2, 3) or counts.min() < self.folds:
            raise ValueError('OOF fusion requires sufficient fitting rows per class')
        cv = StratifiedKFold(self.folds, shuffle=True, random_state=self.random_state)
        predictions = [cross_val_predict(clone(estimator), X, y, cv=cv,
                       method='predict_proba', n_jobs=1) for estimator in self.estimators]
        design = np.stack(predictions, axis=-1).reshape(-1, len(self.estimators))
        target = np.eye(len(self.classes_))[encoded].reshape(-1)
        prior = np.full(len(self.estimators), 1 / len(self.estimators))
        weights = np.linalg.solve(design.T @ design + self.regularization * np.eye(len(prior)),
                                  design.T @ target + self.regularization * prior)
        weights = np.maximum(weights, 0.)
        self.weights_ = weights / weights.sum() if weights.sum() else prior
        self.members_ = [clone(estimator).fit(X, y) for estimator in self.estimators]
        self.n_features_in_ = X.shape[1]
        self.resource_report_ = {'fusion': 'training_only_oof', 'folds': self.folds,
                                 'weights': self.weights_.tolist()}
        return self

    def predict_proba(self, X):
        check_is_fitted(self, 'members_')
        return np.average([m.predict_proba(X) for m in self.members_], axis=0, weights=self.weights_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
