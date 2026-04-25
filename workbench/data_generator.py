"""Synthetic prescription ordering event generator.

The generated data is intentionally artificial. It is useful for demonstrating
workflow mechanics, not for estimating real medication adherence behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GenerationConfig:
    n_patients: int = 900
    min_orders: int = 5
    max_orders: int = 10
    seed: int = 42
    start_date: str = "2024-01-01"


MEDICATION_CATEGORIES = [
    "cardiovascular",
    "diabetes",
    "respiratory",
    "mental_health",
    "pain_management",
]

AGE_BANDS = ["18-39", "40-64", "65-79", "80+"]
REGIONS = ["urban", "suburban", "rural"]
COMPLEXITY = ["single_medicine", "polypharmacy"]


def _lateness_lambda(age_band: str, deprivation_decile: int, region: str, complexity: str) -> float:
    """Create a biased-but-synthetic lateness tendency for demo modelling."""
    value = 1.8
    if age_band in {"65-79", "80+"}:
        value += 0.7
    if deprivation_decile <= 3:
        value += 1.1
    if region == "rural":
        value += 0.8
    if complexity == "polypharmacy":
        value += 0.9
    return value


def generate_prescription_events(config: GenerationConfig | None = None) -> pd.DataFrame:
    """Generate synthetic prescription ordering events with patient cohorts."""
    config = config or GenerationConfig()
    rng = np.random.default_rng(config.seed)
    start = datetime.fromisoformat(config.start_date)
    records: list[dict[str, object]] = []

    for patient_number in range(1, config.n_patients + 1):
        patient_id = f"P{patient_number:05d}"
        age_band = rng.choice(AGE_BANDS, p=[0.18, 0.38, 0.28, 0.16])
        deprivation_decile = int(rng.integers(1, 11))
        region = rng.choice(REGIONS, p=[0.55, 0.3, 0.15])
        complexity = rng.choice(COMPLEXITY, p=[0.62, 0.38])
        medication_count = int(rng.integers(1, 4) if complexity == "single_medicine" else rng.integers(4, 9))
        n_orders = int(rng.integers(config.min_orders, config.max_orders + 1))
        days_supply = int(rng.choice([28, 30, 56, 84], p=[0.5, 0.2, 0.2, 0.1]))
        medication_category = rng.choice(MEDICATION_CATEGORIES)
        expected_date = start + timedelta(days=int(rng.integers(0, 40)))
        lateness_base = _lateness_lambda(age_band, deprivation_decile, region, complexity)

        for order_index in range(n_orders):
            recent_pressure = max(0, order_index - n_orders + 3) * rng.uniform(0.5, 1.6)
            late_refill_days = int(min(35, rng.poisson(lateness_base + recent_pressure)))
            if rng.random() < 0.13:
                late_refill_days += int(rng.integers(7, 22))

            order_date = expected_date + timedelta(days=late_refill_days)
            sync_flag = complexity == "polypharmacy" and medication_count >= 4 and late_refill_days <= 3
            records.append(
                {
                    "patient_id": patient_id,
                    "medication_id": f"M{rng.integers(100, 999)}",
                    "order_date": order_date.date().isoformat(),
                    "expected_refill_date": expected_date.date().isoformat(),
                    "days_supply": days_supply,
                    "late_refill_days": late_refill_days,
                    "medication_category": medication_category,
                    "age_band": age_band,
                    "deprivation_decile": deprivation_decile,
                    "region": region,
                    "medication_count": medication_count,
                    "complexity_cohort": complexity,
                    "cycle_sync_candidate": bool(sync_flag),
                }
            )
            expected_date = expected_date + timedelta(days=days_supply)

    return pd.DataFrame.from_records(records)