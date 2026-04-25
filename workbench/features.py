"""Feature engineering for synthetic medication adherence risk."""

from __future__ import annotations

import numpy as np
import pandas as pd

RISK_THRESHOLD = 0.58


def build_patient_features(events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ordering events into patient-level temporal features."""
    df = events.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["expected_refill_date"] = pd.to_datetime(df["expected_refill_date"])
    df = df.sort_values(["patient_id", "expected_refill_date"])
    df["order_gap_days"] = df.groupby("patient_id")["order_date"].diff().dt.days
    df["missed_refill"] = df["late_refill_days"] >= 7

    rows = []
    for patient_id, group in df.groupby("patient_id", sort=False):
        late = group["late_refill_days"].astype(float)
        gaps = group["order_gap_days"].dropna().astype(float)
        recent = late.tail(3).mean()
        previous = late.iloc[:-3].mean() if len(late) > 3 else late.mean()
        adherence_ratio = float(np.clip(1 - late.clip(lower=0).sum() / group["days_supply"].sum(), 0, 1))
        regularity = float(1 / (1 + gaps.std(ddof=0))) if len(gaps) else 1.0
        deterioration = int(recent - previous >= 3)
        missed_count = int(group["missed_refill"].sum())
        cycle_sync_flag = int(group["cycle_sync_candidate"].mean() >= 0.35)

        risk_score = (
            0.28 * min(late.mean() / 12, 1)
            + 0.22 * min(missed_count / 4, 1)
            + 0.18 * (1 - adherence_ratio)
            + 0.14 * (1 - regularity)
            + 0.10 * deterioration
            + 0.08 * int(group["deprivation_decile"].iloc[0] <= 3)
        )

        rows.append(
            {
                "patient_id": patient_id,
                "age_band": group["age_band"].iloc[0],
                "deprivation_decile": int(group["deprivation_decile"].iloc[0]),
                "region": group["region"].iloc[0],
                "complexity_cohort": group["complexity_cohort"].iloc[0],
                "medication_count": int(group["medication_count"].iloc[0]),
                "order_count": int(len(group)),
                "avg_refill_lateness": float(late.mean()),
                "max_refill_lateness": float(late.max()),
                "missed_refill_count": missed_count,
                "average_gap_days": float(gaps.mean()) if len(gaps) else 0.0,
                "adherence_ratio_proxy": adherence_ratio,
                "refill_regularity": regularity,
                "cycle_synchronisation_flag": cycle_sync_flag,
                "recent_deterioration_signal": deterioration,
                "synthetic_risk_score": float(risk_score),
                "adherence_risk_label": int(risk_score >= RISK_THRESHOLD),
            }
        )

    return pd.DataFrame(rows)


def modelling_frame(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return one-hot encoded features and target for scikit-learn."""
    target = features["adherence_risk_label"]
    columns = [
        "age_band",
        "deprivation_decile",
        "region",
        "complexity_cohort",
        "medication_count",
        "order_count",
        "avg_refill_lateness",
        "max_refill_lateness",
        "missed_refill_count",
        "average_gap_days",
        "adherence_ratio_proxy",
        "refill_regularity",
        "cycle_synchronisation_flag",
        "recent_deterioration_signal",
    ]
    encoded = pd.get_dummies(features[columns], drop_first=False)
    return encoded, target