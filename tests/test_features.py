import pandas as pd

from workbench.features import build_patient_features


def test_feature_engineering_creates_patient_level_rows():
    events = pd.DataFrame(
        [
            {
                "patient_id": "P1",
                "medication_id": "M1",
                "order_date": "2024-01-01",
                "expected_refill_date": "2024-01-01",
                "days_supply": 28,
                "late_refill_days": 0,
                "medication_category": "cardiovascular",
                "age_band": "40-64",
                "deprivation_decile": 5,
                "region": "urban",
                "medication_count": 2,
                "complexity_cohort": "single_medicine",
                "cycle_sync_candidate": False,
            },
            {
                "patient_id": "P1",
                "medication_id": "M1",
                "order_date": "2024-02-05",
                "expected_refill_date": "2024-01-29",
                "days_supply": 28,
                "late_refill_days": 7,
                "medication_category": "cardiovascular",
                "age_band": "40-64",
                "deprivation_decile": 5,
                "region": "urban",
                "medication_count": 2,
                "complexity_cohort": "single_medicine",
                "cycle_sync_candidate": False,
            },
            {
                "patient_id": "P2",
                "medication_id": "M2",
                "order_date": "2024-01-03",
                "expected_refill_date": "2024-01-01",
                "days_supply": 28,
                "late_refill_days": 2,
                "medication_category": "diabetes",
                "age_band": "65-79",
                "deprivation_decile": 2,
                "region": "rural",
                "medication_count": 5,
                "complexity_cohort": "polypharmacy",
                "cycle_sync_candidate": True,
            },
        ]
    )

    features = build_patient_features(events)

    assert list(features["patient_id"]) == ["P1", "P2"]
    assert features.loc[features["patient_id"] == "P1", "missed_refill_count"].item() == 1
    assert features.loc[features["patient_id"] == "P2", "cycle_synchronisation_flag"].item() == 1
    assert features["adherence_ratio_proxy"].between(0, 1).all()
    assert features["adherence_risk_label"].isin([0, 1]).all()


def test_recent_deterioration_signal_detects_late_tail():
    rows = []
    late_days = [0, 1, 1, 8, 11, 13]
    for index, late in enumerate(late_days):
        rows.append(
            {
                "patient_id": "P9",
                "medication_id": "M9",
                "order_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index * 28 + late),
                "expected_refill_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index * 28),
                "days_supply": 28,
                "late_refill_days": late,
                "medication_category": "respiratory",
                "age_band": "80+",
                "deprivation_decile": 1,
                "region": "rural",
                "medication_count": 6,
                "complexity_cohort": "polypharmacy",
                "cycle_sync_candidate": False,
            }
        )

    features = build_patient_features(pd.DataFrame(rows))

    assert features.loc[0, "recent_deterioration_signal"] == 1
    assert features.loc[0, "missed_refill_count"] == 3