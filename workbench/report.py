"""Static HTML report generation for the workbench."""

from __future__ import annotations

from pathlib import Path
from string import Template

import matplotlib.pyplot as plt
import pandas as pd


def write_model_card(path: Path, metrics: dict[str, float]) -> None:
    """Write a concise model card for non-technical stakeholders."""
    path.write_text(
        f"""# Model Card: Synthetic Medication Adherence Risk

## Purpose
Demonstrate an applied AI workflow for medication behaviour: generate synthetic prescription ordering events, engineer temporal features, train a classifier, evaluate performance, inspect cohort fairness, and define production monitoring ideas.

## Synthetic Data Limitation
All records are generated for demonstration. They are not real patient records, are not derived from real patient records, and must not be used to estimate true clinical or operational impact.

## Intended Use
Use this project as a portfolio or discovery demo for discussing adherence-risk modelling, medication synchronisation opportunities, evaluation discipline, and model governance.

## Non-Intended Use
Do not use this model for patient care, clinical decision-making, patient messaging, pharmacy operations, commissioning, or commercial forecasting.

## Safety Constraints
- Keep safety rules and clinical eligibility checks outside the model score.
- Require human review before patient-facing intervention.
- Do not use protected characteristics as direct intervention criteria.
- Use interpretable model outputs to support, not replace, professional judgement.

## Evaluation Approach
The demo uses a stratified train/test split, five-fold cross-validation, precision, recall, F1, ROC AUC, confusion matrix, calibration curve data, and class imbalance reporting.

Current synthetic test metrics:
- Precision: {metrics['precision']:.3f}
- Recall: {metrics['recall']:.3f}
- F1: {metrics['f1']:.3f}
- ROC AUC: {metrics['roc_auc']:.3f}
- Cross-validated ROC AUC: {metrics['cv_roc_auc_mean']:.3f} +/- {metrics['cv_roc_auc_std']:.3f}
- Positive class rate: {metrics['positive_rate']:.3f}

## Fairness Considerations
Cohort analysis is shown for age band and deprivation band. A production system would need deeper review with clinical, legal, privacy, and equality stakeholders.

## Monitoring Ideas
Track input drift, score drift, calibration drift, precision/recall on delayed labels, intervention volumes, fairness gaps, alert fatigue, and override rates.

## Retraining Triggers
Consider retraining when drift exceeds an agreed threshold for two consecutive monitoring periods, calibration error deteriorates, label definitions change, intervention policy changes, or cohort performance gaps widen.
""",
        encoding="utf-8",
    )


def save_plots(output_dir: Path, metrics: dict[str, object]) -> dict[str, str]:
    """Save lightweight matplotlib charts and return relative paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    calibration = metrics["calibration"]
    plt.figure(figsize=(5, 4))
    plt.plot([0, 1], [0, 1], linestyle="--", color="#66736b", label="Perfect calibration")
    plt.plot(
        calibration["mean_predicted_probability"],
        calibration["fraction_positive"],
        marker="o",
        color="#174c3c",
        label="Demo model",
    )
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive rate")
    plt.title("Calibration curve")
    plt.legend()
    plt.tight_layout()
    calibration_path = output_dir / "calibration_curve.png"
    plt.savefig(calibration_path, dpi=140)
    plt.close()
    paths["calibration"] = calibration_path.name

    importance = metrics["feature_importance"].head(10).iloc[::-1]
    plt.figure(figsize=(7, 4.6))
    plt.barh(importance["feature"], importance["importance"], color="#174c3c")
    plt.xlabel("Random forest importance")
    plt.title("Top feature drivers")
    plt.tight_layout()
    importance_path = output_dir / "feature_importance.png"
    plt.savefig(importance_path, dpi=140)
    plt.close()
    paths["importance"] = importance_path.name

    scored = metrics["scored_test_set"]
    plt.figure(figsize=(6, 4))
    plt.hist(scored["predicted_risk_probability"], bins=18, color="#d79338", edgecolor="white")
    plt.xlabel("Predicted risk probability")
    plt.ylabel("Patients")
    plt.title("Risk distribution")
    plt.tight_layout()
    risk_path = output_dir / "risk_distribution.png"
    plt.savefig(risk_path, dpi=140)
    plt.close()
    paths["risk"] = risk_path.name

    return paths


def _table_html(frame: pd.DataFrame, float_format: str = "{:.3f}") -> str:
    return frame.to_html(index=False, border=0, classes="data-table", float_format=float_format.format)


def write_html_report(
    path: Path,
    events: pd.DataFrame,
    features: pd.DataFrame,
    evaluation: dict[str, object],
    age_perf: pd.DataFrame,
    deprivation_perf: pd.DataFrame,
    plot_paths: dict[str, str],
) -> None:
    """Write a self-contained-ish static HTML report that references local plots."""
    metrics = evaluation["metrics"]
    cm = evaluation["confusion_matrix"]
    summary = pd.DataFrame(
        [
            ["Prescription order events", f"{len(events):,}"],
            ["Synthetic patients", f"{features['patient_id'].nunique():,}"],
            ["Positive risk label rate", f"{metrics['positive_rate']:.1%}"],
            ["Mean refill lateness", f"{features['avg_refill_lateness'].mean():.1f} days"],
        ],
        columns=["Measure", "Value"],
    )
    metrics_table = pd.DataFrame(
        [
            ["Precision", metrics["precision"]],
            ["Recall", metrics["recall"]],
            ["F1", metrics["f1"]],
            ["ROC AUC", metrics["roc_auc"]],
            ["CV ROC AUC mean", metrics["cv_roc_auc_mean"]],
            ["CV ROC AUC std", metrics["cv_roc_auc_std"]],
        ],
        columns=["Metric", "Value"],
    )

    template = Template(
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Medication Adherence Risk Workbench</title>
  <style>
    body { margin: 0; font-family: Georgia, 'Times New Roman', serif; background: #f4efe4; color: #10251f; }
    main { max-width: 1180px; margin: 0 auto; padding: 42px 22px 64px; }
    h1 { font-size: clamp(42px, 7vw, 84px); line-height: .9; margin: 0 0 18px; }
    h2 { font-size: 30px; margin: 0 0 14px; }
    p, li { font-family: Arial, sans-serif; color: #5d6b64; line-height: 1.65; }
    .hero, section { background: rgba(255, 250, 240, .84); border: 1px solid rgba(23, 76, 60, .16); border-radius: 28px; padding: 26px; margin: 18px 0; box-shadow: 0 18px 55px rgba(23, 39, 59, .09); }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }
    .grid.two { grid-template-columns: repeat(2, 1fr); }
    .stat { background: #173026; color: #fffaf0; border-radius: 22px; padding: 20px; font-family: Arial, sans-serif; }
    .stat b { display: block; font-size: 32px; margin-top: 10px; }
    .data-table { width: 100%; border-collapse: collapse; font-family: Arial, sans-serif; font-size: 14px; }
    .data-table th, .data-table td { border-bottom: 1px solid rgba(23,76,60,.16); padding: 10px; text-align: left; }
    img { max-width: 100%; border-radius: 18px; background: white; }
    code { background: #eadfce; padding: 2px 6px; border-radius: 8px; }
    @media (max-width: 800px) { .grid, .grid.two { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<main>
  <div class="hero">
    <p><strong>MIT-licensed synthetic demo</strong></p>
    <h1>Medication Adherence Risk Workbench</h1>
    <p>A lightweight Python workflow for synthetic prescription ordering data, temporal feature engineering, risk modelling, fairness checks, interpretability, monitoring ideas, and a stakeholder model card.</p>
  </div>

  <div class="grid">
    <div class="stat">Precision<b>$precision</b></div>
    <div class="stat">Recall<b>$recall</b></div>
    <div class="stat">ROC AUC<b>$auc</b></div>
  </div>

  <section><h2>Dataset Summary</h2>$summary_table</section>
  <section><h2>Evaluation Metrics</h2>$metrics_table<p>Confusion matrix [[TN, FP], [FN, TP]]: <code>$confusion_matrix</code>. The positive class is intentionally imbalanced to mimic a risk-screening workflow.</p></section>

  <div class="grid two">
    <section><h2>Risk Distribution</h2><img src="$risk_plot" alt="Risk distribution chart" /></section>
    <section><h2>Calibration</h2><img src="$calibration_plot" alt="Calibration curve" /></section>
  </div>

  <section><h2>Feature Importance</h2><img src="$importance_plot" alt="Feature importance chart" /></section>
  <div class="grid two">
    <section><h2>Age Band Cohort Performance</h2>$age_table</section>
    <section><h2>Deprivation Cohort Performance</h2>$deprivation_table</section>
  </div>

  <section>
    <h2>Model Card Summary</h2>
    <p>This model is for demonstration only. It uses synthetic data, is not clinically validated, and must not be used for patient care. Suitable next steps in a real project would include clinical safety review, privacy review, fairness assessment, calibration monitoring, drift detection, and retraining criteria.</p>
  </section>
</main>
</body>
</html>"""
    )

    path.write_text(
        template.substitute(
            precision=f"{metrics['precision']:.3f}",
            recall=f"{metrics['recall']:.3f}",
            auc=f"{metrics['roc_auc']:.3f}",
            summary_table=_table_html(summary),
            metrics_table=_table_html(metrics_table),
            confusion_matrix=cm,
            risk_plot=plot_paths["risk"],
            calibration_plot=plot_paths["calibration"],
            importance_plot=plot_paths["importance"],
            age_table=_table_html(age_perf),
            deprivation_table=_table_html(deprivation_perf),
        ),
        encoding="utf-8",
    )