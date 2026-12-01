"""Stage 2b — Learn what the investment team actually likes.

Trained on companies the team previously labeled as interesting (1) or passed
on (0). Features are the peer percentiles from ``features.py``; the output is
a probability that the team would want to take a look.

All reported metrics are out-of-fold (5-fold stratified CV), so they reflect
performance on companies the model did not see during training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .features import feature_names


@dataclass
class TrainedModel:
    clf: AdaBoostClassifier
    features: List[str]
    cv_metrics: Dict[str, float]
    oof_proba: np.ndarray

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows.reindex(columns=self.features).fillna(0.0)
        return self.clf.predict_proba(X)[:, 1]

    def importances(self) -> pd.Series:
        return pd.Series(self.clf.feature_importances_, index=self.features).sort_values(ascending=False)


def train(labeled: pd.DataFrame, label_col: str = "label", seed: int = 42) -> TrainedModel:
    feats = feature_names(labeled)
    X = labeled[feats].fillna(0.0)
    y = labeled[label_col].astype(int)

    clf = AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]

    metrics = {
        "accuracy": accuracy_score(y, oof >= 0.5),
        "roc_auc": roc_auc_score(y, oof),
        "n_labeled": len(y),
        "positive_rate": float(y.mean()),
    }
    return TrainedModel(clf.fit(X, y), feats, metrics, oof)


def report(model: TrainedModel, labeled: pd.DataFrame, label_col: str = "label") -> str:
    y = labeled[label_col].astype(int)
    return classification_report(y, model.oof_proba >= 0.5, target_names=["pass", "look"])


def plot_roc(model: TrainedModel, labeled: pd.DataFrame, label_col: str = "label", ax=None):
    y = labeled[label_col].astype(int)
    fpr, tpr, _ = roc_curve(y, model.oof_proba)
    ax = ax or plt.subplots(figsize=(5, 5))[1]
    ax.plot(fpr, tpr, lw=2, label=f"AdaBoost (AUC = {model.cv_metrics['roc_auc']:.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="5-fold CV ROC curve")
    ax.legend(loc="lower right")
    return ax


def plot_importances(model: TrainedModel, top: int = 12, ax=None):
    imp = model.importances().head(top)[::-1]
    ax = ax or plt.subplots(figsize=(7, 0.4 * len(imp) + 1))[1]
    ax.barh([n.removesuffix("_pct").replace("_", " ") for n in imp.index], imp.values)
    ax.set(xlabel="Relative importance", title="What the model weighs most")
    return ax
