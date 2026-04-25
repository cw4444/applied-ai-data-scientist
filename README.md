# Medication Behaviour AI Lab

A proof-of-concept MVP built from the Applied AI Data Scientist job spec. It demonstrates how prescription ordering data could flow through a medication-adherence modelling workflow: synthetic cohort generation, temporal feature reasoning, model evaluation, fairness checks, explainability, safety constraints, monitoring, and a stakeholder-facing model card.

This repository now has two connected demo surfaces:

- A polished React/Vite product dashboard for stakeholder demos.
- A lightweight Python workbench called `medication-adherence-risk-workbench` that generates synthetic data and runs the modelling workflow end to end.

Everything is synthetic. No real patient data is used or implied.

## React Dashboard

```bash
npm install
npm run dev
```

Open the local URL Vite prints, typically `http://127.0.0.1:5173`.

Build it with:

```bash
npm run build
```

## Python Workbench

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Run the synthetic ML workflow:

```bash
python -m workbench.run_workbench
```

The workbench writes outputs to `reports/`:

- `synthetic_prescription_events.csv`
- `patient_features.csv`
- `feature_importance.csv`
- `calibration_curve.csv`
- `fairness_by_age_band.csv`
- `fairness_by_deprivation_band.csv`
- `MODEL_CARD.md`
- `index.html`
- `calibration_curve.png`
- `feature_importance.png`
- `risk_distribution.png`

Open `reports/index.html` for the static report.

## What The Workbench Shows

- Synthetic prescription ordering events with patient, medication, refill, medication category, age band, deprivation decile, and cohort fields.
- Temporal feature engineering for refill lateness, missed refills, average gap, adherence ratio proxy, refill regularity, synchronisation flag, and deterioration signal.
- A scikit-learn random forest classifier for synthetic adherence risk.
- Train/test evaluation, cross-validation, precision, recall, F1, ROC AUC, confusion matrix, calibration curve data, and class imbalance notes.
- Cohort performance checks by age band and deprivation band.
- Basic interpretability using random forest feature importance.
- A model card covering purpose, limitations, intended use, safety constraints, fairness, monitoring, and retraining triggers.

## Tests

```bash
pytest
```

## Notes

This is intentionally synthetic and local-only. It is suitable for demonstrating the shape of an applied AI data science workflow, not for clinical decision-making, patient intervention, or real-world performance claims.