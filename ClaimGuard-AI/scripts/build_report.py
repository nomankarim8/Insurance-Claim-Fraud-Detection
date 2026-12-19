import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
summary = json.loads((RESULTS / "dataset_summary.json").read_text())
final = json.loads((RESULTS / "final_test_results.json").read_text())

report = f"""# ClaimGuard AI - Final Research Report

## Cover
Insurance Claim Fraud Detection  
ClaimGuard AI — Explainable, Calibrated, and Uncertainty-Aware Claim Risk Screening

## Abstract
ClaimGuard AI is a research-grade system for estimating fraud risk in historical vehicle insurance claims. The verified primary dataset contains {summary['rows']:,} records, {summary['fraud']:,} fraud observations and {summary['legitimate']:,} legitimate observations. This is a human-review support prototype, not a determination of fraud.

## Method
Production features exclude `PolicyNumber`, `RepNumber`, and protected demographic fields. A 60/20/20 stratified split separates training, validation, and final test data. Validation-A calibrates probabilities. Validation-B selects the F2 threshold and calibrates conformal and OOD components. The test set is untouched until final evaluation.

## Final held-out results
Accuracy: {final['accuracy']:.4f}; Balanced accuracy: {final['balanced_accuracy']:.4f}; Precision: {final['precision']:.4f}; Recall: {final['recall']:.4f}; F1: {final['f1']:.4f}; MCC: {final['mcc']:.4f}; ROC-AUC: {final['roc_auc']:.4f}; PR-AUC: {final['pr_auc']:.4f}; Brier score: {final['brier']:.4f}.

## Confusion matrix
True negatives: {final['tn']}; False positives: {final['fp']}; False negatives: {final['fn']}; True positives: {final['tp']}.

## Uncertainty
Conformal coverage: {final['conformal_coverage']:.4f}; mean prediction-set size: {final['conformal_mean_set_size']:.4f}; OOD-alert fraction: {final['ood_alert_fraction']:.4f}.

## Limitations
The dataset represents 1990s claims and cannot validate modern fraud patterns. Protected variables are audited only post-hoc. Conformal coverage and OOD scores depend on the historical validation distribution. The model cannot establish legal or factual guilt.

## Deployment
The Streamlit application supports single-claim input, batch CSV inference, research results, robustness experiments, and a filterable claim explorer.

## Reproducibility
Seed 42 is used throughout. Results, metrics and plots are saved beneath `reports/results/` and `reports/figures/`. All interfaces load the same saved `ClaimGuardPipeline`.
"""
(ROOT / "reports" / "FINAL_REPORT.md").write_text(report, encoding="utf-8")

styles = getSampleStyleSheet()
doc = SimpleDocTemplate(str(ROOT / "reports" / "FINAL_REPORT.pdf"), pagesize=A4,
                        rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
story = [
    Paragraph("ClaimGuard AI", styles["Title"]),
    Spacer(1, 12),
    Paragraph("Insurance Claim Fraud Detection — Final Research Report", styles["Heading1"]),
    Spacer(1, 18),
]
for block in report.split("\n\n"):
    if block.startswith("#"):
        text = block.lstrip("#").strip()
        story.append(Paragraph(text, styles["Heading2"]))
    elif block.strip():
        story.append(Paragraph(block.replace("\n", "<br/>"), styles["BodyText"]))
        story.append(Spacer(1, 8))

cm = (ROOT / "reports" / "figures" / "final_confusion_matrix.png")
if cm.exists():
    story.append(PageBreak())
    story.append(Paragraph("Final Test Evidence", styles["Heading1"]))
    story.append(Image(str(cm), width=420, height=330))

doc.build(story)
print("generated reports/FINAL_REPORT.md and reports/FINAL_REPORT.pdf")
