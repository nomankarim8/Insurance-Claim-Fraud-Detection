# Report Generation Notes

The report was generated from the actual ClaimGuard AI source code and result artifacts.

- Dataset summary: reports/results/dataset_summary.json
- Final test: reports/results/final_test_results.json
- Model comparison: reports/results/model_comparison.csv
- Calibration: reports/results/calibration_metrics.csv
- Permutation importance: reports/results/feature_importance.csv
- Fairness: reports/results/fairness_audit.csv
- Robustness: reports/results/robustness_results.csv

The actual implementation split is 80% training, 10% temporary validation/test partition, then 50/50 into 5% Validation-A, 5% Validation-B and 10% held-out test.

No SHAP implementation or plots are claimed. Permutation importance is the implemented explainability method.

PDF generation in this environment used ReportLab because LibreOffice and Microsoft Word converters were unavailable. The editable DOCX remains the primary deliverable.
