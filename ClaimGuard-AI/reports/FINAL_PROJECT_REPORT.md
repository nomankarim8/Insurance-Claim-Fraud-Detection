# INSURANCE CLAIM FRAUD DETECTION — CLAIMGUARD AI

## Final University Project Report

Verified dataset: 15,420 rows, 33 columns, 923 fraud cases.

### Cover Information
- University Name: [Insert University Name]
- Department: Computer Science and Engineering
- Submitted To: [Insert Supervisor/Teacher Name]
- Submitted By: [Insert Student Name]
- Student ID: [Insert Student ID]
- Submission Date: [Insert Date]

## Abstract
ClaimGuard AI contains 21 active early-screening features, uses HistGradientBoosting, Platt calibration, F2 threshold selection, split-conformal prediction and Isolation-Forest OOD detection. Actual held-out accuracy is 0.8593, precision 0.1827, recall 0.3913, F1 0.2491, ROC-AUC 0.7659, PR-AUC 0.1920, and Brier 0.0529.

## 1. Introduction
ClaimGuard AI is a human-review support system. It does not prove fraud.

## 2. Dataset
Actual file: `fraud_oracle.csv`; 15,420 rows; 33 columns; 923 fraud; 14,497 legitimate; 5.9857% fraud prevalence; zero missing values; zero duplicate rows.

## 3. Actual split
Training 12,336 (80%), Validation-A 771 (5%), Validation-B 771 (5%), Test 1,542 (10%).

## 4. Methodology
Numeric median imputation plus StandardScaler; categorical most-frequent imputation plus one-hot encoding; unknown categories ignored.

## 5. Implemented models
| model                |   cv_precision_mean |   cv_precision_std |   cv_recall_mean |   cv_recall_std |   cv_f1_mean |   cv_f1_std |   cv_roc_auc_mean |   cv_roc_auc_std |   cv_pr_auc_mean |   cv_pr_auc_std |   cv_balanced_accuracy_mean |   cv_balanced_accuracy_std |
|:---------------------|--------------------:|-------------------:|-----------------:|----------------:|-------------:|------------:|------------------:|-----------------:|-----------------:|----------------:|----------------------------:|---------------------------:|
| HistGradientBoosting |           0.266032  |         0.205536   |       0.00950542 |      0.00694469 |    0.0182863 |  0.0134058  |          0.736298 |        0.0169734 |         0.141127 |       0.0157231 |                    0.503804 |                 0.00370159 |
| Random Forest        |           0.260437  |         0.159299   |       0.0271098  |      0.0165697  |    0.0489993 |  0.0300856  |          0.726481 |        0.014083  |         0.138122 |       0.0150901 |                    0.511098 |                 0.00872738 |
| Extra Trees          |           0.386667  |         0.380409   |       0.00813569 |      0.00792231 |    0.0157741 |  0.0152897  |          0.717926 |        0.0139305 |         0.129446 |       0.0117734 |                    0.503464 |                 0.00408031 |
| Logistic Regression  |           0.0943004 |         0.00408635 |       0.722173   |      0.0279598  |    0.166817  |  0.00713474 |          0.693029 |        0.0105761 |         0.111264 |       0.0103227 |                    0.640359 |                 0.0156062  |

## 6. Calibration
| method   |   brier_uncalibrated |   ece_uncalibrated |   brier_calibrated |   ece_calibrated |
|:---------|---------------------:|-------------------:|-------------------:|-----------------:|
| platt    |            0.0551444 |         0.00520796 |          0.0549881 |       0.00410618 |

## 7. Final test
{
  "threshold": 0.10499547645514165,
  "accuracy": 0.8592736705577172,
  "balanced_accuracy": 0.6401349325337331,
  "precision": 0.18274111675126903,
  "recall": 0.391304347826087,
  "specificity": 0.8889655172413793,
  "f1": 0.2491349480968858,
  "mcc": 0.19886578275666633,
  "roc_auc": 0.7658770614692654,
  "pr_auc": 0.1919663484239671,
  "brier": 0.05285462266749661,
  "tn": 1289,
  "fp": 161,
  "fn": 56,
  "tp": 36,
  "conformal_coverage": 0.8852140077821011,
  "conformal_mean_set_size": 0.9312581063553826,
  "ood_alert_fraction": 0.04215304798962387,
  "risk_distribution": {
    "Low Risk": 1381,
    "Unknown": 161
  }
}

## 8. Permutation importance
| feature              |   importance |        std |
|:---------------------|-------------:|-----------:|
| BasePolicy           |  0.0693201   | 0.0208086  |
| Deductible           |  0.0369626   | 0.00875482 |
| AgeOfVehicle         |  0.0228549   | 0.00670199 |
| Make                 |  0.0212945   | 0.00205924 |
| DayOfWeekClaimed     |  0.0113943   | 0.00725678 |
| WeekOfMonthClaimed   |  0.0058377   | 0.0111535  |
| DriverRating         |  0.0057827   | 0.00660353 |
| Year                 |  0.00319669  | 0.0175563  |
| AccidentArea         |  0.000455755 | 0.0051709  |
| Days_Policy_Claim    |  0           | 0          |
| Days_Policy_Accident | -0.000160469 | 0.0014705  |
| AgentType            | -0.00113798  | 0.00213381 |
| NumberOfCars         | -0.00194571  | 0.00251249 |
| Month                | -0.00334139  | 0.0083741  |
| VehicleCategory      | -0.00335742  | 0.00187747 |

## 9. Robustness
|   noise_fraction |   prediction_flip_rate |   mean_fraud_probability |   ood_alert_fraction |
|-----------------:|-----------------------:|-------------------------:|---------------------:|
|             0    |                      0 |                0.0565733 |            0.0350195 |
|             0.01 |                      0 |                0.0565733 |            0.0350195 |
|             0.05 |                      0 |                0.0565733 |            0.0350195 |
|             0.1  |                      0 |                0.0565733 |            0.0363165 |
|             0.2  |                      0 |                0.0566028 |            0.0376135 |

## 10. Fairness
| protected_attribute   | group    |   support |   precision |   recall |       f1 |   selection_rate |
|:----------------------|:---------|----------:|------------:|---------:|---------:|-----------------:|
| Sex                   | Female   |       251 |   0.111111  | 0.428571 | 0.176471 |        0.10757   |
| Sex                   | Male     |      1291 |   0.194118  | 0.388235 | 0.258824 |        0.131681  |
| AgeOfPolicyHolder     | 16 to 17 |        34 |   0.222222  | 1        | 0.363636 |        0.264706  |
| AgeOfPolicyHolder     | 21 to 25 |        17 |   0.75      | 1        | 0.857143 |        0.235294  |
| AgeOfPolicyHolder     | 26 to 30 |        54 |   0.181818  | 0.666667 | 0.285714 |        0.203704  |
| AgeOfPolicyHolder     | 31 to 35 |       574 |   0.181818  | 0.390244 | 0.248062 |        0.15331   |
| AgeOfPolicyHolder     | 36 to 40 |       386 |   0.177778  | 0.380952 | 0.242424 |        0.11658   |
| AgeOfPolicyHolder     | 41 to 50 |       286 |   0.0909091 | 0.133333 | 0.108108 |        0.0769231 |
| AgeOfPolicyHolder     | 51 to 65 |       141 |   0.166667  | 0.333333 | 0.222222 |        0.0851064 |
| AgeOfPolicyHolder     | over 65  |        48 |   0         | 0        | 0        |        0.104167  |

## 11. Application pages
Home, Predict, Batch CSV, Results, Robustness Lab and Claim Explorer.

## 12. Limitations
Historical 1990s data, small fraud class, no modern operational validation, post-hoc protected-attribute analysis only.