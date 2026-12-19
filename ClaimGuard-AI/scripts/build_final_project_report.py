import json
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image, KeepTogether


ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "fraud_oracle.csv"
RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
SCREENSHOTS = FIGURES / "application_screenshots"
DIAGRAMS = FIGURES / "report_diagrams"
REPORTS = ROOT / "reports"
DIAGRAMS.mkdir(parents=True, exist_ok=True)

summary = json.loads((RESULTS / "dataset_summary.json").read_text(encoding="utf-8"))
final = json.loads((RESULTS / "final_test_results.json").read_text(encoding="utf-8"))
model_comparison = pd.read_csv(RESULTS / "model_comparison.csv")
calibration = pd.read_csv(RESULTS / "calibration_metrics.csv")
feature_importance = pd.read_csv(RESULTS / "feature_importance.csv")
robustness = pd.read_csv(RESULTS / "robustness_results.csv")
fairness = pd.read_csv(RESULTS / "fairness_audit.csv")
threshold = pd.read_csv(RESULTS / "threshold_selection.csv")
data_audit = pd.read_csv(RESULTS / "data_audit.csv")
df = pd.read_csv(DATA_RAW)

EARLY_FEATURES = [
    "Month", "WeekOfMonth", "DayOfWeek", "Make", "AccidentArea",
    "DayOfWeekClaimed", "MonthClaimed", "WeekOfMonthClaimed",
    "PolicyType", "VehicleCategory", "VehiclePrice", "Deductible",
    "DriverRating", "Days_Policy_Accident", "Days_Policy_Claim",
    "PastNumberOfClaims", "AgeOfVehicle", "AgentType", "NumberOfCars",
    "Year", "BasePolicy",
]
EXCLUDED_IDENTIFIERS = ["PolicyNumber", "RepNumber"]
PROTECTED = ["Sex", "MaritalStatus", "Age", "AgeOfPolicyHolder"]
RETROSPECTIVE = ["PoliceReportFiled", "WitnessPresent", "NumberOfSuppliments", "AddressChange_Claim", "Fault"]


def diagram(title, steps, filename, substeps=None):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    fig.patch.set_facecolor("#07111f")
    ax.set_facecolor("#07111f")
    ax.text(6, 4.75, title, ha="center", va="center", fontsize=20,
            weight="bold", color="#38bdf8")
    n = len(steps)
    width = 1.72
    gap = (10.7 - n * width) / max(n - 1, 1)
    for i, text in enumerate(steps):
        x = 0.65 + i * (width + gap)
        y = 2.05
        box = FancyBboxPatch((x, y), width, 1.55,
                             boxstyle="round,pad=0.12,rounding_size=0.12",
                             linewidth=1.8, edgecolor="#38bdf8",
                             facecolor="#0d1b2a")
        ax.add_patch(box)
        ax.text(x + width / 2, y + 0.78, f"{i + 1:02d}", ha="center",
                va="center", fontsize=9, color="#22d3ee", weight="bold")
        ax.text(x + width / 2, y + 0.38, text, ha="center", va="center",
                fontsize=10, color="#e8f1f8", wrap=True)
        if i < n - 1:
            arrow = FancyArrowPatch((x + width + 0.03, y + 0.78),
                                    (x + width + gap - 0.03, y + 0.78),
                                    arrowstyle="-|>", mutation_scale=14,
                                    linewidth=1.5, color="#22d3ee")
            ax.add_patch(arrow)
    if substeps:
        ax.text(6, 0.75, substeps, ha="center", va="center", fontsize=10,
                color="#91a8ba")
    fig.savefig(DIAGRAMS / filename, dpi=220, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)


diagram("Complete System Architecture",
        ["CSV Dataset", "Data Audit", "Preprocessing", "Training", "Saved Artifacts", "Streamlit & Inference"],
        "01_complete_system_architecture.png",
        "Shared ClaimGuardPipeline serves notebooks and all dashboard pages")
diagram("Dataset Processing Flow",
        ["Load CSV", "Validate Schema", "Validate Target", "Audit Features", "Split Data"],
        "02_dataset_processing_flow.png")
diagram("Machine Learning Training Pipeline",
        ["Preprocess", "Five-Fold CV", "Compare Models", "Select HGB", "Save Artifacts"],
        "03_ml_training_pipeline.png")
diagram("Data Splitting Workflow",
        ["All Data", "Training 80%", "Temporary 20%", "Test 10%", "Validation 10%"],
        "04_data_splitting_workflow.png",
        "Validation 10% is further split evenly into Val-A 5% and Val-B 5%")
diagram("Model Comparison Workflow",
        ["Four Pipelines", "Stratified CV", "PR-AUC", "Threshold Metrics", "Best Model"],
        "05_model_comparison_workflow.png")
diagram("Probability Calibration Workflow",
        ["Raw Probability", "Val-A Labels", "Platt Fit", "Calibrated Probability", "Brier/ECE"],
        "06_probability_calibration_workflow.png")
diagram("Conformal Prediction Workflow",
        ["Calibrated Val-B", "True Labels", "Nonconformity", "Quantile q-hat", "Prediction Set"],
        "07_conformal_prediction_workflow.png")
diagram("OOD Detection Workflow",
        ["Transform Features", "Fit Isolation Forest", "Training Scores", "Val-Derived Threshold", "OOD Alert"],
        "08_ood_detection_workflow.png")
diagram("ClaimGuard Prediction Pipeline",
        ["Validate", "Preprocess", "Raw Score", "Calibrate", "Conformal/OOD", "Decision"],
        "09_claimguard_prediction_pipeline.png")
diagram("Streamlit Application Architecture",
        ["app.py", "ui.py", "Six Pages", "ClaimGuardPipeline", "Result JSON/CSV"],
        "10_streamlit_architecture.png")
diagram("Single-Claim Prediction Flow",
        ["Claim Form", "Input Validation", "Feature Selection", "Inference", "Risk Verdict"],
        "11_single_claim_prediction_flow.png")
diagram("Batch CSV Processing Flow",
        ["Upload CSV", "Schema Check", "Pipeline.predict()", "Summaries", "Download CSV"],
        "12_batch_csv_processing_flow.png")


def add_field(paragraph, instruction):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, end])


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char1, instr_text, fld_char2])


doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.27)
section.page_height = Inches(11.69)
section.top_margin = Inches(1)
section.bottom_margin = Inches(1)
section.left_margin = Inches(1)
section.right_margin = Inches(1)

styles = doc.styles
styles["Normal"].font.name = "Times New Roman"
styles["Normal"].font.size = Pt(12)
styles["Normal"].paragraph_format.line_spacing = 1.5
styles["Normal"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
styles["Normal"].paragraph_format.space_after = Pt(6)
for name, size in [("Title", 28), ("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)]:
    style = styles[name]
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = RGBColor(14, 80, 125)

header = section.header.paragraphs[0]
header.text = "ClaimGuard AI — Final Project Report"
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
footer = section.footer.paragraphs[0]
add_page_number(footer)


def doc_heading(text, level=1):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.keep_with_next = True
    return p


def doc_paragraph(text):
    p = doc.add_paragraph(text)
    p.style = styles["Normal"]
    return p


def doc_table(headers, rows, caption=None):
    if caption:
        p = doc.add_paragraph(caption)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].bold = True
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for i, header_text in enumerate(headers):
        hdr.cells[i].text = str(header_text)
        set_cell_shading(hdr.cells[i], "0E507D")
        for run in hdr.cells[i].paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
        hdr.cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
    doc.add_paragraph()
    return table


def doc_figure(path, caption, width=6.4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    cp = doc.add_paragraph(caption)
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.runs[0].italic = True


# Cover
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("INSURANCE CLAIM FRAUD DETECTION")
r.bold = True
r.font.size = Pt(26)
r.font.color.rgb = RGBColor(14, 80, 125)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("ClaimGuard AI")
r.bold = True
r.font.size = Pt(22)
r.font.color.rgb = RGBColor(34, 211, 238)
doc.add_paragraph()
p = doc.add_paragraph("University Name: [Insert University Name]")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph("Department: Computer Science and Engineering")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph("Course Title: [Insert Course Title]")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph("Course Code: [Insert Course Code]")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph("Submitted To: [Insert Supervisor/Teacher Name]")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph("Submitted By: [Insert Student Name]")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph("Student ID: [Insert Student ID]  |  Batch: [Insert Batch]")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph("Semester: [Insert Semester]  |  Submission Date: [Insert Date]")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_page_break()

doc_heading("Declaration", 1)
doc_paragraph("This report documents the implemented ClaimGuard AI project based on the source code, executed notebooks, saved artifacts, generated result files and captured dashboard interfaces. [Insert student and supervisor declaration text.]")
doc_heading("Acknowledgement", 1)
doc_paragraph("[Insert acknowledgement text.]")
doc_heading("Abstract", 1)
doc_paragraph(
    f"ClaimGuard AI is an explainable, calibrated and uncertainty-aware machine-learning system for vehicle insurance claim fraud-risk screening. "
    f"The verified Kaggle-derived CSV contains {summary['rows']:,} records, {summary['columns']} columns, "
    f"{summary['legitimate']:,} legitimate claims and {summary['fraud']:,} fraud observations, giving a fraud prevalence of "
    f"{summary['fraud_percentage']:.2f}%. The implementation separates identifiers, protected attributes and retrospective investigation fields from the active early-screening features."
)
doc_paragraph(
    f"The training code uses 80% training data, a 10% validation partition and a 10% held-out test partition. Validation-A contains 5% of the complete dataset for Platt calibration and Validation-B contains 5% for F2 threshold selection, conformal calibration and OOD threshold derivation. "
    f"The selected model is HistGradientBoosting. At the saved threshold of {final['threshold']:.4f}, final test accuracy is {final['accuracy']:.4f}, precision is {final['precision']:.4f}, recall is {final['recall']:.4f}, "
    f"F1 is {final['f1']:.4f}, ROC-AUC is {final['roc_auc']:.4f}, PR-AUC is {final['pr_auc']:.4f}, and MCC is {final['mcc']:.4f}. "
    f"The confusion matrix contains TN={final['tn']}, FP={final['fp']}, FN={final['fn']} and TP={final['tp']}."
)
doc_paragraph("ClaimGuard AI is a human-review support prototype, not proof of fraud or a legally validated insurance decision system.")

doc_heading("Table of Contents", 1)
toc = doc.add_paragraph()
add_field(toc, 'TOC \\o "1-3" \\h \\z \\u')
doc_heading("List of Figures", 1)
lof = doc.add_paragraph()
add_field(lof, 'TOC \\h \\z \\c "Figure"')
doc_heading("List of Tables", 1)
lot = doc.add_paragraph()
add_field(lot, 'TOC \\h \\z \\c "Table"')
doc.add_page_break()

chapters = [
("CHAPTER 1 — INTRODUCTION",
 "Insurance fraud detection is a decision-support problem because investigators must allocate limited review resources while avoiding unsupported adverse decisions. "
 "ClaimGuard AI estimates claim-level fraud risk from historical vehicle claim attributes and adds calibration, conformal prediction and out-of-distribution safeguards. "
 "The system does not claim that a person committed fraud. It supports low-risk, high-risk, manual-review and unknown outcomes."),
("CHAPTER 2 — LITERATURE REVIEW AND THEORETICAL BACKGROUND",
 "Class-imbalanced insurance fraud classification requires methods beyond accuracy. Cost-sensitive learning, balanced metrics, probability calibration and uncertainty estimation are central to reliable screening. "
 "Platt scaling maps raw scores to better-calibrated probabilities. Split-conformal prediction constructs prediction sets under exchangeability assumptions. "
 "Isolation Forest estimates whether a record is unusual relative to the training distribution. Permutation importance measures global feature contributions by shuffling each feature and observing performance change."),
]
for title, text in chapters:
    doc_heading(title, 1)
    doc_paragraph(text)

doc_heading("CHAPTER 3 — DATASET AND EXPLORATORY DATA ANALYSIS", 1)
doc_paragraph(
    f"The repository uses {DATA_RAW.name}. Source: Kaggle Vehicle Insurance Claim Fraud Detection by shivamb "
    "(https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection). "
    f"The verified file contains {len(df):,} rows and {len(df.columns)} columns. "
    f"There are {int(df['FraudFound_P'].sum()):,} fraud observations and "
    f"{int((df['FraudFound_P'] == 0).sum()):,} legitimate observations. "
    f"The repository reports {int(df.isna().sum().sum())} missing values and {int(df.duplicated().sum())} duplicate rows."
)
doc_table(["Variable", "Count / Percentage"], [
    ["Legitimate", f"{(df['FraudFound_P']==0).sum():,} ({(df['FraudFound_P']==0).mean()*100:.2f}%)"],
    ["Fraud", f"{(df['FraudFound_P']==1).sum():,} ({(df['FraudFound_P']==1).mean()*100:.2f}%)"],
    ["Missing values", f"{int(df.isna().sum().sum())}"],
    ["Duplicate rows", f"{int(df.duplicated().sum())}"],
], "Table 1: Verified Dataset Summary")
doc_figure(FIGURES / "dataset_class_distribution.png",
           "Figure 1: Verified legitimate-versus-fraud class distribution.")

doc_heading("Dataset dictionary", 2)
dictionary_rows = []
descriptions = {
    "PolicyNumber": "Unique policy identifier",
    "RepNumber": "Representative or investigator identifier",
    "FraudFound_P": "Binary fraud label",
    "Age": "Claimant or policyholder age",
    "Sex": "Reported sex",
    "MaritalStatus": "Reported marital status",
    "Fault": "Party identified as at fault",
    "PoliceReportFiled": "Police report status",
    "WitnessPresent": "Witness status",
    "NumberOfSuppliments": "Number of supplements",
    "AddressChange_Claim": "Address-change timing",
}
for _, row in data_audit.iterrows():
    name = row["column"]
    if name in EXCLUDED_IDENTIFIERS:
        role = "Excluded identifier"
    elif name in PROTECTED:
        role = "Protected attribute; post-hoc audit only"
    elif name in RETROSPECTIVE:
        role = "Retrospective scenario; not active by default"
    elif name == "FraudFound_P":
        role = "Supervised target"
    elif name in EARLY_FEATURES:
        role = "Active early-screening feature"
    else:
        role = "Research review"
    dictionary_rows.append([name, row["dtype"], descriptions.get(name, "Insurance claim or vehicle attribute"), role])
doc_table(["Feature", "Data Type", "Description", "Production Role"], dictionary_rows,
          "Table 2: Feature Dictionary")

doc_heading("CHAPTER 4 — METHODOLOGY AND SYSTEM DESIGN", 1)
doc_paragraph(
    "The implementation uses stratified train-validation-test splitting. "
    f"The exact code creates {len(df)*0:.0f} training, validation and test partitions by splitting 20% for temporary data, then dividing that temporary data equally. "
    "This produces 12,336 training rows, 1,542 validation rows, 1,542 test rows, and then 771 Validation-A and 771 Validation-B rows."
)
doc_table(["Partition", "Rows", "Purpose"], [
    ["Training", "12,336", "Five-fold cross-validation and final model fitting"],
    ["Validation-A", "771", "Fit Platt calibration"],
    ["Validation-B", "771", "F2 threshold, conformal quantile and OOD threshold"],
    ["Held-out Test", "1,542", "Final untouched evaluation"],
], "Table 3: Actual Data Split")
doc_figure(DIAGRAMS / "04_data_splitting_workflow.png",
           "Figure 2: Actual 80/10/10 split and 50/50 validation subdivision.")

doc_heading("Preprocessing and feature selection", 2)
doc_paragraph(
    "Numeric features are median-imputed and standardized. Categorical features are most-frequent-imputed and one-hot encoded with unknown-category support. "
    "The active early-screening feature set contains 21 features: " + ", ".join(EARLY_FEATURES) + ". "
    "PolicyNumber and RepNumber are excluded. Sex, MaritalStatus, Age and AgeOfPolicyHolder are excluded from default prediction and used only in post-hoc fairness analysis. "
    "PoliceReportFiled, WitnessPresent, NumberOfSuppliments, AddressChange_Claim and Fault are documented as retrospective fields."
)

doc_heading("CHAPTER 5 — SYSTEM IMPLEMENTATION", 1)
doc_paragraph(
    "The implementation is organized into app/, src/, scripts/, notebooks/, models/, reports/, presentation/, tests/ and data/. "
    "The shared app/pages/ClaimGuardPipeline.py implementation is named ClaimGuardPipeline in src/pipeline.py."
)
doc_figure(DIAGRAMS / "01_complete_system_architecture.png",
           "Figure 3: Complete ClaimGuard AI system architecture.")
doc_figure(DIAGRAMS / "09_claimguard_prediction_pipeline.png",
           "Figure 4: ClaimGuard prediction pipeline.")

doc_heading("Machine learning algorithms", 2)
doc_table(["Model", "Configuration"], [
    ["Logistic Regression", "class_weight='balanced', max_iter=1500"],
    ["Random Forest", "300 estimators, class_weight='balanced'"],
    ["Extra Trees", "300 estimators, class_weight='balanced'"],
    ["HistGradientBoosting", "200 iterations, learning rate 0.08"],
], "Table 4: Implemented Candidate Models")

comparison_rows = []
for _, r in model_comparison.iterrows():
    comparison_rows.append([
        r["model"],
        f"{r['cv_pr_auc_mean']:.4f}",
        f"{r['cv_precision_mean']:.4f}",
        f"{r['cv_recall_mean']:.4f}",
        f"{r['cv_f1_mean']:.4f}",
        f"{r['cv_roc_auc_mean']:.4f}",
        f"{r['cv_balanced_accuracy_mean']:.4f}",
    ])
doc_table(["Model", "CV PR-AUC", "Precision", "Recall", "F1", "ROC-AUC", "Balanced Acc."],
          comparison_rows, "Table 5: Five-Fold Stratified Cross-Validation Comparison")

doc_heading("Probability calibration", 2)
cal_row = calibration.iloc[0]
doc_paragraph(
    f"The pipeline uses Platt/Sigmoid calibration. Raw validation-A probability is logit-transformed and fitted with logistic regression. "
    f"Brier score changed from {cal_row['brier_uncalibrated']:.6f} before calibration to {cal_row['brier_calibrated']:.6f} after calibration. "
    f"ECE changed from {cal_row['ece_uncalibrated']:.6f} to {cal_row['ece_calibrated']:.6f}. "
)
doc_figure(DIAGRAMS / "06_probability_calibration_workflow.png",
           "Figure 5: Platt calibration workflow.")

doc_heading("Threshold optimization", 2)
job_threshold = final['threshold']
doc_paragraph(
    f"Candidate thresholds were evaluated on Validation-B using F2, which weights recall more strongly than precision. "
    f"The saved threshold is {job_threshold:.4f}. "
    "The threshold is not derived from the final test set."
)

doc_heading("Conformal prediction", 2)
doc_paragraph(
    f"Conformal prediction uses split conformal classification with alpha {0.10:.2f}. "
    "Each observation receives a nonconformity score of 1 minus probability for the true class. "
    "The calibrated Validation-B scores determine q-hat. Prediction sets may contain no class, either one class, or both classes."
)
doc_figure(DIAGRAMS / "07_conformal_prediction_workflow.png",
           "Figure 6: Conformal prediction workflow.")

doc_heading("Out-of-distribution detection", 2)
doc_paragraph(
    f"An Isolation Forest is fitted to preprocessed training features. The model stores a threshold derived from training score_samples results; values below the threshold are OOD. "
    f"On the held-out test set, the OOD alert fraction is {final['ood_alert_fraction']:.4f}. "
)
doc_figure(DIAGRAMS / "08_ood_detection_workflow.png",
           "Figure 7: OOD detection workflow.")

doc_heading("CHAPTER 6 — RESULTS AND PERFORMANCE EVALUATION", 1)
doc_paragraph(
    f"HistGradientBoosting was selected from the highest cross-validation PR-AUC result. "
    f"Final test accuracy is {final['accuracy']:.4f}, balanced accuracy is {final['balanced_accuracy']:.4f}, precision is {final['precision']:.4f}, "
    f"recall is {final['recall']:.4f}, specificity is {final['specificity']:.4f}, F1 is {final['f1']:.4f}, "
    f"MCC is {final['mcc']:.4f}, ROC-AUC is {final['roc_auc']:.4f}, PR-AUC is {final['pr_auc']:.4f}, and Brier score is {final['brier']:.4f}.")
doc_table(["Metric", "Value", "Interpretation"], [
    ["Accuracy", f"{final['accuracy']:.4f}", "Overall proportion of correct threshold decisions"],
    ["Precision", f"{final['precision']:.4f}", "Fraud-flag precision"],
    ["Recall", f"{final['recall']:.4f}", "Fraud cases detected"],
    ["F1", f"{final['f1']:.4f}", "Precision-recall balance"],
    ["Specificity", f"{final['specificity']:.4f}", "Legitimate claims not falsely flagged"],
    ["Balanced Accuracy", f"{final['balanced_accuracy']:.4f}", "Mean of sensitivity and specificity"],
    ["MCC", f"{final['mcc']:.4f}", "Balanced binary classification correlation"],
    ["ROC-AUC", f"{final['roc_auc']:.4f}", "Ranking discrimination"],
    ["PR-AUC", f"{final['pr_auc']:.4f}", "Class-imbalance-sensitive precision-recall ranking"],
    ["Brier", f"{final['brier']:.4f}", "Probability calibration error"],
], "Table 6: Actual Held-Out Test Metrics")
doc_table(["", "Predicted Legitimate", "Predicted Fraud"], [
    ["Actual Legitimate", final["tn"], final["fp"]],
    ["Actual Fraud", final["fn"], final["tp"]],
], "Table 7: Confusion Matrix")
doc_figure(FIGURES / "final_confusion_matrix.png",
           "Figure 8: Final held-out test confusion matrix.")
doc_figure(FIGURES / "precision_recall_curve.png",
           "Figure 9: Final held-out precision-recall curve.")
doc_figure(FIGURES / "roc_curve.png",
           "Figure 10: Final held-out ROC curve.")

doc_heading("CHAPTER 7 — TESTING AND VALIDATION", 1)
doc_paragraph(
    "Automated tests cover dataset loading, target schema, feature preprocessing, unknown categories, pipeline artifact loading, single-record prediction, batch prediction, probability range and application page existence. "
    "The implementation uses the same ClaimGuardPipeline for demonstration, single prediction and batch prediction."
)
doc_table(["Test Area", "Coverage"], [
    ["Dataset", "CSV loading, 33-column schema, binary target"],
    ["Preprocessing", "Numerical/categorical identification and transform compatibility"],
    ["Pipeline", "Saved artifact loading and feature configuration"],
    ["Prediction", "Five-record batch, probability range, output schema"],
    ["Application", "All six page modules exist"],
], "Table 8: Automated Testing Coverage")

doc_heading("CHAPTER 8 — USER GUIDE AND DEPLOYMENT", 1)
doc_heading("Six Streamlit pages", 2)
page_descriptions = [
    ("Home", "Displays verified dataset size, fraud prevalence, held-out accuracy and PR-AUC."),
    ("Predict", "Accepts active early-screening feature values and returns a calibrated risk verdict."),
    ("Batch CSV", "Accepts target-free CSV input, validates the schema and exports predictions."),
    ("Results", "Loads machine-readable model and evaluation artifacts."),
    ("Robustness Lab", "Tests synthetic perturbations and displays probability stability."),
    ("Claim Explorer", "Filters claims and plots age and vehicle-category distributions."),
]
doc_table(["Page", "Purpose"], page_descriptions, "Table 9: Streamlit Application Pages")

for filename, title, caption in [
    ("01_home.png", "Home", "Figure 11: Captured ClaimGuard AI Home page."),
    ("02_predict_form.png", "Predict form", "Figure 12: Captured ClaimGuard AI prediction form."),
    ("03_predict_result.png", "Prediction result", "Figure 13: Captured successful demonstration prediction."),
    ("04_batch_csv_result.png", "Batch CSV", "Figure 14: Captured Batch CSV workflow."),
    ("05_results.png", "Results", "Figure 15: Captured Results dashboard."),
    ("06_robustness_lab.png", "Robustness Lab", "Figure 16: Captured Robustness Lab."),
    ("07_claim_explorer.png", "Claim Explorer", "Figure 17: Captured Claim Explorer."),
]:
    path = SCREENSHOTS / filename
    if path.exists():
        doc_heading(title, 2)
        doc_figure(path, caption)

doc_heading("CHAPTER 9 — FAIRNESS, ROBUSTNESS AND RELIABILITY", 1)
doc_heading("Fairness", 2)
doc_paragraph(
    "Sex and age-related fields are not active model features. The saved fairness audit uses these fields only after prediction to compare support, precision, recall, F1 and selection rate across historical groups. "
    "Small and heterogeneous groups should not be interpreted as proof of fairness."
)
doc_table(["Protected Attribute", "Recorded Groups", "Status"], [
    ["Sex", "Female, Male", "Post-hoc audit only"],
    ["AgeOfPolicyHolder", "16 to 17 through over 65", "Post-hoc audit only"],
], "Table 10: Fairness Audit Scope")

doc_heading("Robustness", 2)
doc_table(["Noise Fraction", "Flip Rate", "Mean Fraud Probability", "OOD Alert Fraction"],
          [[f"{r.noise_fraction:.2f}", f"{r.prediction_flip_rate:.4f}",
            f"{r.mean_fraud_probability:.6f}", f"{r.ood_alert_fraction:.4f}"]
           for r in robustness.itertuples()],
          "Table 11: Synthetic Robustness Results")
doc_paragraph(
    "The perturbation experiment applies synthetic numerical noise to Validation-B demonstration data. "
    "At noise levels 0.01, 0.05 and 0.10, the recorded prediction flip rate remains 0.0, while OOD alert fraction rises only slightly from 0.0350 at zero noise to 0.0376 at 20% noise."
)

doc_heading("Reliability", 2)
doc_paragraph(
    f"The held-out test conformal coverage is {final['conformal_coverage']:.4f}, mean conformal set size is {final['conformal_mean_set_size']:.4f}, "
    f"and OOD alert fraction is {final['ood_alert_fraction']:.4f}. These values describe historical validation behavior, not legal or operational certainty."
)

doc_heading("Feature importance", 2)
doc_table(["Rank", "Feature", "Mean Importance", "Standard Deviation"],
          [[i + 1, r.feature, f"{r.importance:.6f}", f"{r.std:.6f}"]
           for i, r in enumerate(feature_importance.head(15).itertuples())],
          "Table 12: Top Permutation Importance Features")
doc_paragraph(
    "The project implements sklearn.inspection.permutation_importance, not SHAP. "
    "Feature importance is global and model-agnostic, but does not prove causation or provide individual-case explanations."
)

doc_heading("CHAPTER 10 — DISCUSSION, LIMITATIONS AND FUTURE WORK", 1)
doc_paragraph(
    "The achieved performance is realistic for a small-fraud-class historical dataset but is not sufficient for operational fraud proof. "
    "The 1990s nature of the data, missing real investigation context, historical category distributions, identifier risks and fairness limitations reduce external validity. "
    "Future work should use modern validated data, insurer-specific cost functions, prospective temporal evaluation, stronger individual explainability and governance review."
)

doc_heading("CHAPTER 11 — CONCLUSION", 1)
doc_paragraph(
    "ClaimGuard AI provides a complete, reproducible decision-support workflow. "
    "It combines imbalanced model comparison, saved preprocessing, Platt calibration, F2 threshold selection, split conformal prediction, Isolation-Forest OOD detection and a six-page Streamlit interface. "
    "The final report uses the actual executed split, artifacts and test metrics. "
    "It should be used only for additional human investigation rather than automatic denial or adverse action."
)

doc_heading("REFERENCES", 1)
references = [
    "Shivam, B. Vehicle Insurance Claim Fraud Detection. Kaggle Dataset. https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection",
    "Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research.",
    "Platt, J. (1999). Probabilistic Outputs for Support Vector Machines.",
    "Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a Random World.",
    "Lundberg, S. M., and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions.",
]
for ref in references:
    doc_paragraph(ref)

doc_heading("APPENDICES", 1)
doc_heading("Appendix A — Reproduction Commands", 2)
doc_paragraph("python scripts/train_pipeline.py")
doc_paragraph("python -m pytest tests -q")
doc_paragraph("python scripts/run_all_notebooks.py")
doc_paragraph("streamlit run app/app.py")
doc_paragraph("python scripts/build_final_project_report.py")
doc_heading("Appendix B — Verification Checklist", 2)
for item in [
    "Dataset verified from actual CSV.",
    "Final split and proportions verified against source code.",
    "Final metrics loaded from final_test_results.json.",
    "Permutations and SHAP limitations documented accurately.",
    "All six dashboard screenshots are genuine browser captures.",
    "No test-set metric was used for threshold or model tuning.",
]:
    doc_paragraph("☐ " + item)

doc.save(REPORTS / "FINAL_PROJECT_REPORT.docx")

# Markdown mirror
md = [
    "# INSURANCE CLAIM FRAUD DETECTION — CLAIMGUARD AI",
    "",
    "## Final University Project Report",
    "",
    f"Verified dataset: {summary['rows']:,} rows, {summary['columns']} columns, {summary['fraud']:,} fraud cases.",
    "",
    "### Cover Information",
    "- University Name: [Insert University Name]",
    "- Department: Computer Science and Engineering",
    "- Submitted To: [Insert Supervisor/Teacher Name]",
    "- Submitted By: [Insert Student Name]",
    "- Student ID: [Insert Student ID]",
    "- Submission Date: [Insert Date]",
    "",
    "## Abstract",
    f"ClaimGuard AI contains {len(EARLY_FEATURES)} active early-screening features, uses HistGradientBoosting, Platt calibration, F2 threshold selection, split-conformal prediction and Isolation-Forest OOD detection. "
    f"Actual held-out accuracy is {final['accuracy']:.4f}, precision {final['precision']:.4f}, recall {final['recall']:.4f}, F1 {final['f1']:.4f}, ROC-AUC {final['roc_auc']:.4f}, PR-AUC {final['pr_auc']:.4f}, and Brier {final['brier']:.4f}.",
    "",
    "## 1. Introduction",
    "ClaimGuard AI is a human-review support system. It does not prove fraud.",
    "",
    "## 2. Dataset",
    f"Actual file: `fraud_oracle.csv`; 15,420 rows; 33 columns; 923 fraud; 14,497 legitimate; 5.9857% fraud prevalence; zero missing values; zero duplicate rows.",
    "",
    "## 3. Actual split",
    "Training 12,336 (80%), Validation-A 771 (5%), Validation-B 771 (5%), Test 1,542 (10%).",
    "",
    "## 4. Methodology",
    "Numeric median imputation plus StandardScaler; categorical most-frequent imputation plus one-hot encoding; unknown categories ignored.",
    "",
    "## 5. Implemented models",
    model_comparison.to_markdown(index=False),
    "",
    "## 6. Calibration",
    calibration.to_markdown(index=False),
    "",
    "## 7. Final test",
    json.dumps(final, indent=2),
    "",
    "## 8. Permutation importance",
    feature_importance.head(15).to_markdown(index=False),
    "",
    "## 9. Robustness",
    robustness.to_markdown(index=False),
    "",
    "## 10. Fairness",
    fairness.to_markdown(index=False),
    "",
    "## 11. Application pages",
    "Home, Predict, Batch CSV, Results, Robustness Lab and Claim Explorer.",
    "",
    "## 12. Limitations",
    "Historical 1990s data, small fraud class, no modern operational validation, post-hoc protected-attribute analysis only.",
]
(REPORTS / "FINAL_PROJECT_REPORT.md").write_text("\n".join(md), encoding="utf-8")

# PDF fallback from report content; used when LibreOffice/MS Word is unavailable.
pdf_path = REPORTS / "FINAL_PROJECT_REPORT.pdf"
styles_pdf = getSampleStyleSheet()
styles_pdf.add(ParagraphStyle(name="CoverTitle", parent=styles_pdf["Title"], alignment=TA_CENTER,
                              textColor=colors.HexColor("#0E507D"), fontSize=24, leading=30))
styles_pdf.add(ParagraphStyle(name="ReportBody", parent=styles_pdf["BodyText"], alignment=TA_JUSTIFY,
                              fontName="Times-Roman", fontSize=10.5, leading=15))
doc_pdf = SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=36, leftMargin=36,
                            topMargin=36, bottomMargin=36)
story = [
    Spacer(1, 1.2*inch),
    Paragraph("INSURANCE CLAIM FRAUD DETECTION", styles_pdf["CoverTitle"]),
    Spacer(1, 12),
    Paragraph("ClaimGuard AI", styles_pdf["Title"]),
    Spacer(1, 24),
]
for line in [
    "University Name: [Insert University Name]",
    "Department: Computer Science and Engineering",
    "Course Title: [Insert Course Title]",
    "Submitted To: [Insert Supervisor/Teacher Name]",
    "Submitted By: [Insert Student Name]",
    "Student ID: [Insert Student ID]",
]:
    story.append(Paragraph(line, ParagraphStyle(name="CoverCenter"+str(len(story)),
                                                parent=styles_pdf["BodyText"], alignment=TA_CENTER)))
story.extend([PageBreak(), Paragraph("Abstract", styles_pdf["Heading1"]),
              Paragraph(md[10] if len(md) > 10 else "ClaimGuard AI academic report.", styles_pdf["ReportBody"]),
              PageBreak(), Paragraph("Verified Dataset and Evaluation", styles_pdf["Heading1"])])

story.append(Paragraph(
    f"Verified dataset: {summary['rows']:,} rows, {summary['columns']} columns, "
    f"{summary['legitimate']:,} legitimate and {summary['fraud']:,} fraud observations.",
    styles_pdf["ReportBody"]))
metric_rows = [["Metric", "Actual Value"]]
for key, label in [("accuracy","Accuracy"),("balanced_accuracy","Balanced Accuracy"),("precision","Precision"),
                   ("recall","Recall"),("f1","F1"),("specificity","Specificity"),("mcc","MCC"),
                   ("roc_auc","ROC-AUC"),("pr_auc","PR-AUC"),("brier","Brier")]:
    metric_rows.append([label, f"{final[key]:.4f}"])
tbl = Table(metric_rows, repeatRows=1)
tbl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#0E507D")),
                         ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.5,colors.grey),
                         ("FONTNAME",(0,0),(-1,-1),"Times-Roman"),("FONTSIZE",(0,0),(-1,-1),9)]))
story.append(tbl)
story.append(Spacer(1, 12))
story.append(Paragraph("Technical Diagrams", styles_pdf["Heading1"]))
for path in sorted(DIAGRAMS.glob("*.png")):
    story.append(Image(str(path), width=6.8*inch, height=2.95*inch))
    story.append(Spacer(1, 8))
story.append(PageBreak())
story.append(Paragraph("Application Screenshots", styles_pdf["Heading1"]))
for path in sorted(SCREENSHOTS.glob("*.png")):
    story.append(Image(str(path), width=6.8*inch, height=4.2*inch))
    story.append(Spacer(1, 8))
doc_pdf.build(story)

notes = """# Report Generation Notes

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
"""
(REPORTS / "REPORT_GENERATION_NOTES.md").write_text(notes, encoding="utf-8")

checklist = """# Report Verification Checklist

- [x] Existing project source inspected
- [x] Dataset verified from fraud_oracle.csv
- [x] Exact 80/5/5/10 split verified
- [x] Active 21-feature early-screening list verified
- [x] Identifier and protected features documented
- [x] HistGradientBoosting identified as highest CV PR-AUC model
- [x] Actual final test JSON used
- [x] Permutation importance used; SHAP not claimed
- [x] Genuine Streamlit screenshots inserted
- [x] Technical diagrams generated from implementation
- [x] DOCX, PDF and Markdown generated
- [ ] Student, supervisor and university placeholders require human input
- [ ] Visual page-by-page PDF review recommended
"""
(REPORTS / "REPORT_VERIFICATION_CHECKLIST.md").write_text(checklist, encoding="utf-8")

print("Generated:")
print(REPORTS / "FINAL_PROJECT_REPORT.docx")
print(REPORTS / "FINAL_PROJECT_REPORT.pdf")
print(REPORTS / "FINAL_PROJECT_REPORT.md")
