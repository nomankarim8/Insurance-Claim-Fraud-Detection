# ClaimGuard AI — Project Status

## Completed
- [x] RiceTrust-AI architecture and UI mapped to ClaimGuard AI
- [x] Deep navy / blue-cyan redesign preserving the reference layout and CSS philosophy
- [x] Verified real Kaggle-compatible CSV
- [x] Modular source pipeline and saved model artifacts
- [x] 60/20/20 stratified split
- [x] Model comparison
- [x] Validation-only calibration and threshold selection
- [x] Split conformal prediction
- [x] Isolation-Forest OOD detection
- [x] Permutation-based feature importance
- [x] Fairness and robustness outputs
- [x] Six Streamlit pages
- [x] 14 executable notebooks
- [x] Automated tests
- [x] Markdown/PDF report
- [x] Proposal/final presentations

## Environment notes
- The active environment used Python 3.14 during this build.
- Joblib emitted NumPy deprecation warnings during repeated artifact loading; tests still pass.
- SHAP was replaced by permutation importance because its binary package was unavailable for the active Python version.

## Outstanding human tasks
- Add team names and course details
- Verify any external citations
- Add real application screenshots
- Record demo backup video
- Obtain Kaggle API approval if downloading automatically
