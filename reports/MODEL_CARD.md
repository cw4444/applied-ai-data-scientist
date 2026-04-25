# Model Card: Synthetic Medication Adherence Risk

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
- Precision: 0.743
- Recall: 0.788
- F1: 0.765
- ROC AUC: 0.978
- Cross-validated ROC AUC: 0.985 +/- 0.002
- Positive class rate: 0.146

## Fairness Considerations
Cohort analysis is shown for age band and deprivation band. A production system would need deeper review with clinical, legal, privacy, and equality stakeholders.

## Monitoring Ideas
Track input drift, score drift, calibration drift, precision/recall on delayed labels, intervention volumes, fairness gaps, alert fatigue, and override rates.

## Retraining Triggers
Consider retraining when drift exceeds an agreed threshold for two consecutive monitoring periods, calibration error deteriorates, label definitions change, intervention policy changes, or cohort performance gaps widen.
