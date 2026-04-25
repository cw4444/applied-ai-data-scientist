"""Run the full synthetic medication adherence risk workbench."""

from __future__ import annotations

from pathlib import Path

from .data_generator import GenerationConfig, generate_prescription_events
from .features import build_patient_features
from .model import cohort_performance, deprivation_band, train_and_evaluate
from .report import save_plots, write_html_report, write_model_card


def run(output_dir: Path = Path("reports"), seed: int = 42) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)

    events = generate_prescription_events(GenerationConfig(seed=seed))
    features = build_patient_features(events)
    evaluation = train_and_evaluate(features, seed=seed)

    scored = evaluation["scored_test_set"].copy()
    scored["deprivation_band"] = scored["deprivation_decile"].apply(deprivation_band)
    age_perf = cohort_performance(scored, "age_band")
    deprivation_perf = cohort_performance(scored, "deprivation_band")

    events.to_csv(output_dir / "synthetic_prescription_events.csv", index=False)
    features.to_csv(output_dir / "patient_features.csv", index=False)
    evaluation["calibration"].to_csv(output_dir / "calibration_curve.csv", index=False)
    evaluation["feature_importance"].to_csv(output_dir / "feature_importance.csv", index=False)
    age_perf.to_csv(output_dir / "fairness_by_age_band.csv", index=False)
    deprivation_perf.to_csv(output_dir / "fairness_by_deprivation_band.csv", index=False)

    plot_paths = save_plots(output_dir, evaluation)
    write_model_card(output_dir / "MODEL_CARD.md", evaluation["metrics"])
    write_html_report(
        output_dir / "index.html",
        events,
        features,
        evaluation,
        age_perf,
        deprivation_perf,
        plot_paths,
    )

    return {
        "events": events,
        "features": features,
        "evaluation": evaluation,
        "age_performance": age_perf,
        "deprivation_performance": deprivation_perf,
        "output_dir": output_dir,
    }


if __name__ == "__main__":
    result = run()
    metrics = result["evaluation"]["metrics"]
    print("Synthetic medication adherence risk workbench complete.")
    print(f"Report: {result['output_dir'] / 'index.html'}")
    print(
        "Metrics: "
        f"precision={metrics['precision']:.3f}, "
        f"recall={metrics['recall']:.3f}, "
        f"f1={metrics['f1']:.3f}, "
        f"roc_auc={metrics['roc_auc']:.3f}"
    )