# ClaimGuard AI - Final Research Report

## Cover
Insurance Claim Fraud Detection  
ClaimGuard AI — Explainable, Calibrated, and Uncertainty-Aware Claim Risk Screening

## Abstract
ClaimGuard AI is a research-grade system for estimating fraud risk in historical vehicle insurance claims. The verified primary dataset contains 15,420 records, 923 fraud observations and 14,497 legitimate observations. This is a human-review support prototype, not a determination of fraud.

## Method
Production features exclude `PolicyNumber`, `RepNumber`, and protected demographic fields. A 60/20/20 stratified split separates training, validation, and final test data. Validation-A calibrates probabilities. Validation-B selects the F2 threshold and calibrates conformal and OOD components. The test set is untouched until final evaluation.

## Final held-out results
Accuracy: 0.8593; Balanced accuracy: 0.6401; Precision: 0.1827; Recall: 0.3913; F1: 0.2491; MCC: 0.1989; ROC-AUC: 0.7659; PR-AUC: 0.1920; Brier score: 0.0529.

## Confusion matrix
True negatives: 1289; False positives: 161; False negatives: 56; True positives: 36.

## Uncertainty
Conformal coverage: 0.8852; mean prediction-set size: 0.9313; OOD-alert fraction: 0.0422.

## Limitations
The dataset represents 1990s claims and cannot validate modern fraud patterns. Protected variables are audited only post-hoc. Conformal coverage and OOD scores depend on the historical validation distribution. The model cannot establish legal or factual guilt.

## Deployment
The Streamlit application supports single-claim input, batch CSV inference, research results, robustness experiments, and a filterable claim explorer.

## Reproducibility
Seed 42 is used throughout. Results, metrics and plots are saved beneath `reports/results/` and `reports/figures/`. All interfaces load the same saved `ClaimGuardPipeline`.
