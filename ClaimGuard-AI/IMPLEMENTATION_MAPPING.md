# RiceTrust-AI to ClaimGuard AI Implementation Mapping

| RiceTrust-AI component | ClaimGuard adaptation | Status |
|---|---|---|
| `.streamlit/config.toml` dark theme | Deep navy/blue-cyan dark theme preserving the instrument-style visual system | Implemented |
| `app/app.py` multi-page navigation | Six ClaimGuard pages with sidebar navigation | Implemented |
| `app/ui.py` shared CSS/HTML system | Shared cards, hero, workflow, verdict, notice and responsive CSS | Implemented |
| `app/assets/logo.svg` | Insurance shield/claim identity using blue-cyan brand colors | Implemented |
| `app/views/home.py` | Dataset summary, workflow, class distribution and reliability limits | Implemented |
| Predict page | Single-claim form, calibrated probability, conformal set and OOD status | Implemented |
| Batch CSV page | Target-free template, schema validation, downloadable predictions | Implemented |
| Results page | Artifact-driven model, calibration, conformal, OOD and fairness tabs | Implemented |
| Robustness page | Synthetic numerical perturbations on demonstration data | Implemented |
| Claim/Photo Explorer | Filterable Claim Explorer replacing the rice photo domain | Implemented |
| `src/config.py` | 42 seed, split settings, feature groups, identifiers and target | Implemented |
| `src/data.py` | Verified CSV loading and machine-readable dataset audit | Implemented |
| `src/preprocessing.py` | Numeric imputation/scaling and categorical one-hot encoding | Implemented |
| `src/models.py` / pipeline philosophy | Modular candidate models and `ClaimGuardPipeline` reuse | Implemented |
| `src/calibration.py` | Platt calibration and calibration metrics | Implemented |
| `src/conformal.py` | Split conformal prediction set and coverage | Implemented |
| `src/ood.py` | Isolation-Forest OOD detection | Implemented |
| `src/evaluation.py` | Precision, recall, F1, PR-AUC, ROC-AUC, Brier and MCC | Implemented |
| Notebooks 00-13 | Fourteen sequential executable ClaimGuard research notebooks | Implemented |
| `reports/results/` | Machine-readable result files consumed by app/report | Implemented |
| `reports/FINAL_REPORT.*` | Evidence-driven Markdown/PDF report | Implemented |
| `presentation/build_slides.py` | Dark blue-cyan proposal/final presentation decks | Implemented |
| Pytest system | Data, preprocessing, pipeline, prediction and app smoke tests | Implemented |

## Preserved design behavior

The page structure, dark instrument theme, large metric cards, inline logo, hero panel, workflow step rail, tabbed results, Plotly figures and restrained motion are preserved. The domain-specific rice copy, art and photo workflow are replaced by claim-screening and claim-explorer components.

## Dataset strategy

Scenario A — Early Screening:
- Default application features
- Excludes post-investigation fields
- Excludes identifiers and protected attributes

Scenario B — Retrospective Investigation:
- Additional fields may be documented experimentally
- Results are not presented as early-stage screening performance

Identifier/sensitive audit:
- `PolicyNumber`: excluded
- `RepNumber`: excluded
- `PoliceReportFiled`, `WitnessPresent`, `NumberOfSuppliments`, `AddressChange_Claim`, `Fault`: retrospective-only review
- `Sex`, `MaritalStatus`, `Age`, `AgeOfPolicyHolder`: excluded from the production model and retained only for post-hoc auditing
