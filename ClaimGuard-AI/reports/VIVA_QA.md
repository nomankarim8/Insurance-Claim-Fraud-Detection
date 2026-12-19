# ClaimGuard AI - Viva Questions and Answers

1. **What does ClaimGuard AI do?** It estimates the probability that a vehicle insurance claim deserves fraud-risk investigation.
2. **Does it prove fraud?** No. It is only decision support and can never establish legal guilt.
3. **What is the target variable?** `FraudFound_P`, with 0 for legitimate and 1 for fraud.
4. **How many records are in the dataset?** 15,420 verified records.
5. **What is the fraud prevalence?** 923 of 15,420, approximately 5.99%.
6. **Why is accuracy alone insufficient?** It is dominated by the majority legitimate class.
7. **What metrics are emphasized?** Precision, recall, F1, PR-AUC, ROC-AUC, balanced accuracy and MCC.
8. **What is precision?** Of claims predicted as fraud, the fraction that are fraud.
9. **What is recall?** Of real fraud cases, the fraction found by the model.
10. **What is F1?** The harmonic mean of precision and recall.
11. **What is PR-AUC?** Area under the precision-recall curve.
12. **What is ROC-AUC?** Ranking ability across every binary threshold.
13. **What is MCC?** A balanced correlation-style metric for binary predictions.
14. **What is the chosen threshold based on?** F2 optimization on validation-B only.
15. **Why F2?** It gives extra weight to recall when missed fraud is costly.
16. **What is class imbalance?** One class has far fewer observations than the other.
17. **How is imbalance addressed?** Class-weighted models, threshold optimization and stratified splits.
18. **Was SMOTE used?** No; training-only resampling was not needed for this implementation.
19. **Why avoid SMOTE without a pipeline?** Synthetic resampling can leak if applied before splitting.
20. **What are the two scenarios?** Early claim screening and retrospective investigation.
21. **Why is retrospective data excluded by default?** Police reports and witness/supplement information may arrive later.
22. **Which identifier is excluded?** `PolicyNumber`.
23. **Why exclude `RepNumber`?** It may encode investigator-specific shortcuts or bias.
24. **Are demographics used in prediction?** No. Sex and age-related fields are not production features.
25. **How is fairness studied?** Protected fields are retained only for post-hoc test-group audit.
26. **What fairness metrics are reported?** Precision, recall, F1 and selection rate by group.
27. **Does similarity on one fairness metric prove fairness?** No. Fairness requires context and many group and impact measures.
28. **What is calibration?** Mapping model scores to probabilities that reflect observed frequencies.
29. **Which calibration method is used?** Platt/logistic calibration.
30. **What is validation-A?** The validation partition used to fit probability calibration.
31. **What is validation-B?** The validation partition used for threshold, conformal and OOD fitting.
32. **What is Brier score?** Mean squared error between predicted probability and binary outcome.
33. **What is ECE?** The weighted difference between confidence-bin accuracy and mean probability.
34. **What is conformal prediction?** A framework that produces a set of plausible classes with coverage assumptions.
35. **What does a both-class set mean?** Evidence is insufficient for a high-confidence single-class decision.
36. **What does an empty set mean?** No class meets the conformal threshold, so the system abstains.
37. **What is OOD detection?** Identifying claims unlike the historical training distribution.
38. **Which OOD method is used?** Isolation Forest.
39. **How is the OOD threshold chosen?** A fifth-percentile-style threshold is derived from training scores.
40. **What risk decisions are possible?** Low Risk, High Risk, Needs Manual Review and Unknown.
41. **Does Low Risk mean innocent?** No. It means below the current model threshold, subject to limitations.
42. **What is the main pipeline?** `ClaimGuardPipeline`.
43. **How are interfaces kept consistent?** The dashboard and demonstration use the same saved pipeline artifact.
44. **How are missing values handled?** Median for numeric and most-frequent for categorical features.
45. **How are categories encoded?** One-hot encoding with unknown-category support.
46. **Why scale numerical features?** It improves numerical stability for models sensitive to feature scale.
47. **What is Logistic Regression used for?** A balanced, interpretable baseline.
48. **Why compare Random Forest and Extra Trees?** They capture nonlinear interactions and provide strong tabular baselines.
49. **Why use HistGradientBoosting?** It efficiently models nonlinear patterns in the tabular data.
50. **What is permutation importance?** The decrease in predictive score after randomly shuffling one feature.
51. **Why use permutation importance instead of SHAP here?** SHAP was unavailable for the active Python build; the fallback is model-agnostic and documented.
52. **What robustness tests are used?** Added numerical noise, probability changes and prediction-flip rates.
53. **Are perturbed labels real?** No. Synthetic perturbation outputs are not claimed to be genuine fraud outcomes.
54. **What temporal limitation exists?** The data is from the 1990s and may not represent current patterns.
55. **What deployment controls are required?** External validation, bias review, governance, audit logs and human override.
56. **What does batch output include?** Fraud probability, decision, conformal set and OOD flag.
57. **Can batch inference use target labels?** No. The prediction template does not require `FraudFound_P`.
58. **What is a false positive?** A legitimate claim flagged for additional review.
59. **What is a false negative?** A fraudulent claim missed by the system.
60. **Which split must never tune on test data?** The final held-out test split.
