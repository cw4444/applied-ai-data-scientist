"""Model training and evaluation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.calibration import calibration_curve

from .features import modelling_frame


def train_and_evaluate(features: pd.DataFrame, seed: int = 42) -> dict[str, object]:
    """Train a simple classifier and return stakeholder-friendly evaluation outputs."""
    x, y = modelling_frame(features)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=seed, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=160,
        max_depth=7,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_auc = cross_val_score(model, x, y, cv=cv, scoring="roc_auc")
    fraction_positive, mean_predicted = calibration_curve(
        y_test, probabilities, n_bins=8, strategy="quantile"
    )

    metrics = {
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "cv_roc_auc_mean": float(cv_auc.mean()),
        "cv_roc_auc_std": float(cv_auc.std()),
        "positive_rate": float(y.mean()),
        "test_positive_rate": float(y_test.mean()),
    }

    importance = pd.DataFrame(
        {"feature": x.columns, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)

    scored = features.loc[y_test.index].copy()
    scored["predicted_risk_probability"] = probabilities
    scored["predicted_risk_label"] = predictions
    scored["actual_risk_label"] = y_test.values

    return {
        "model": model,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "calibration": pd.DataFrame(
            {"mean_predicted_probability": mean_predicted, "fraction_positive": fraction_positive}
        ),
        "feature_importance": importance,
        "scored_test_set": scored,
        "feature_columns": list(x.columns),
    }


def cohort_performance(scored: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """Summarise model performance for a cohort column such as age_band."""
    rows = []
    for group, data in scored.groupby(group_column):
        y_true = data["actual_risk_label"]
        y_pred = data["predicted_risk_label"]
        rows.append(
            {
                group_column: group,
                "n": int(len(data)),
                "positive_rate": float(y_true.mean()),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )
    return pd.DataFrame(rows).sort_values(group_column)


def deprivation_band(value: int) -> str:
    if value <= 3:
        return "1-3 higher deprivation"
    if value <= 7:
        return "4-7 mid deprivation"
    return "8-10 lower deprivation"