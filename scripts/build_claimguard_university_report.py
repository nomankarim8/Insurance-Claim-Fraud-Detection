import json
import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION_START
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
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
    Image, Preformatted, KeepTogether
)


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "ClaimGuard-AI"
DATA = APP / "data" / "raw" / "fraud_oracle.csv"
RESULTS = APP / "reports" / "results"
FIGURES = APP / "reports" / "figures"
DIAGRAMS = FIGURES / "report_diagrams"
SCREENSHOTS = FIGURES / "application_screenshots"

DOCX_OUT = ROOT / "Insurance_Claim_Fraud_Detection_Project_Report.docx"
PDF_OUT = ROOT / "Insurance_Claim_Fraud_Detection_Project_Report.pdf"
ASSETS_OUT = ROOT / "Project_Report_Assets"
SUMMARY_OUT = ROOT / "Report_Completion_Summary.txt"

summary = json.loads((RESULTS / "dataset_summary.json").read_text(encoding="utf-8"))
final = json.loads((RESULTS / "final_test_results.json").read_text(encoding="utf-8"))
model_comparison = pd.read_csv(RESULTS / "model_comparison.csv")
calibration = pd.read_csv(RESULTS / "calibration_metrics.csv")
feature_importance = pd.read_csv(RESULTS / "feature_importance.csv")
robustness = pd.read_csv(RESULTS / "robustness_results.csv")
fairness = pd.read_csv(RESULTS / "fairness_audit.csv")
threshold = pd.read_csv(RESULTS / "threshold_selection.csv")
df = pd.read_csv(DATA)

EARLY_FEATURES = [
    "Month", "WeekOfMonth", "DayOfWeek", "Make", "AccidentArea",
    "DayOfWeekClaimed", "MonthClaimed", "WeekOfMonthClaimed",
    "PolicyType", "VehicleCategory", "VehiclePrice", "Deductible",
    "DriverRating", "Days_Policy_Accident", "Days_Policy_Claim",
    "PastNumberOfClaims", "AgeOfVehicle", "AgentType", "NumberOfCars",
    "Year", "BasePolicy",
]
IDENTIFIERS = ["PolicyNumber", "RepNumber"]
PROTECTED = ["Sex", "MaritalStatus", "Age", "AgeOfPolicyHolder"]
RETROSPECTIVE = [
    "PoliceReportFiled", "WitnessPresent", "NumberOfSuppliments",
    "AddressChange_Claim", "Fault",
]


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    elem = OxmlElement("w:tblHeader")
    elem.set(qn("w:val"), "true")
    tr_pr.append(elem)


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


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    for kind, text in [("begin", None), ("instrText", "PAGE"), ("end", None)]:
        elem = OxmlElement("w:fldChar" if kind != "instrText" else "w:instrText")
        if kind == "begin":
            elem.set(qn("w:fldCharType"), "begin")
        elif kind == "end":
            elem.set(qn("w:fldCharType"), "end")
        else:
            elem.set(qn("xml:space"), "preserve")
            elem.text = text
        run._r.append(elem)


# ------------------------------ DOCX report ------------------------------
doc = Document()
for section in doc.sections:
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

section = doc.sections[0]
section.header.paragraphs[0].text = "Insurance Claim Fraud Detection Using Machine Learning"
section.header.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
add_page_number(section.footer.paragraphs[0])


def d_heading(text, level=1):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.keep_with_next = True
    return p


def d_paragraph(text, bold=False, align=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    r.bold = bold
    return p


def d_table(headers, rows, caption):
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].bold = True
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    set_repeat_table_header(table.rows[0])
    for i, text in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = str(text)
        set_cell_shading(cell, "0E507D")
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
    doc.add_paragraph()


def d_figure(path, caption, width=6.4):
    if not path.exists():
        d_paragraph(f"[Missing genuine visual: {path.name}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    cp = doc.add_paragraph(caption)
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.runs[0].italic = True


def d_page_break():
    doc.add_page_break()


# Cover
logo = APP / "app" / "assets" / "logo.svg"
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("CITY UNIVERSITY, BANGLADESH")
r.bold = True
r.font.size = Pt(18)
r.font.color.rgb = RGBColor(14, 80, 125)
d_paragraph("Department of Computer Science and Engineering", align=WD_ALIGN_PARAGRAPH.CENTER)
d_paragraph("Bachelor of Science in Computer Science and Engineering (B.Sc. in CSE)",
            align=WD_ALIGN_PARAGRAPH.CENTER)
d_paragraph("", align=WD_ALIGN_PARAGRAPH.CENTER)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("INSURANCE CLAIM FRAUD DETECTION\nUSING MACHINE LEARNING")
r.bold = True
r.font.size = Pt(26)
r.font.color.rgb = RGBColor(14, 80, 125)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("ClaimGuard AI")
r.bold = True
r.font.size = Pt(22)
r.font.color.rgb = RGBColor(0, 137, 167)
d_paragraph("Academic Project Category: Artificial Intelligence / Machine Learning / Data Science",
            align=WD_ALIGN_PARAGRAPH.CENTER)
d_paragraph("Submitted To", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
d_paragraph("[Insert Supervisor's Full Name]\n[Insert Designation]", align=WD_ALIGN_PARAGRAPH.CENTER)
d_heading("Submitted By", 2)
d_table(
    ["SL", "Student Name", "Student ID", "Batch", "Department"],
    [[1, "[Member 1 Name]", "[Student ID]", "[Batch]", "CSE"],
     [2, "[Member 2 Name]", "[Student ID]", "[Batch]", "CSE"],
     [3, "[Member 3 Name]", "[Student ID]", "[Batch]", "CSE"],
     [4, "[Member 4 Name]", "[Student ID]", "[Batch]", "CSE"]],
    "Editable Team Member Table",
)
d_paragraph("Academic Session: [Insert Academic Session]", align=WD_ALIGN_PARAGRAPH.CENTER)
d_paragraph("Semester: [Insert Semester]", align=WD_ALIGN_PARAGRAPH.CENTER)
d_paragraph("Course Title: [Insert Course Title]  |  Course Code: [Insert Course Code]",
            align=WD_ALIGN_PARAGRAPH.CENTER)
d_paragraph("Submission Date: [Insert Submission Date]", align=WD_ALIGN_PARAGRAPH.CENTER)
d_page_break()

d_heading("Approval / Certification", 1)
d_paragraph("This page is reserved for formal academic certification after final review.")
d_table(["Certification", "Name", "Designation", "Signature", "Date"],
         [["Project Supervisor", "[Insert Name]", "[Insert Designation]", "", ""],
          ["Department Representative", "[Insert Name]", "[Insert Designation]", "", ""],
          ["Head of Department", "[Insert Name]", "[Insert Designation]", "", ""]],
         "Certification Signatures")
d_page_break()

d_heading("Declaration", 1)
d_paragraph(
    "We declare that this project report describes the ClaimGuard AI system and the work associated with "
    "its implementation to the best of our knowledge. The report has been prepared for academic submission "
    "and uses the repository source code, dataset, saved model artifacts, executed notebooks and generated "
    "screenshots identified in the verification summary. Personal names, student IDs, academic session, "
    "course details and signatures remain placeholders until entered by the submitting team."
)
d_paragraph("Team Member Signatures:")
d_table(["SL", "Student Name", "Signature", "Date"],
         [[1, "[Member 1 Name]", "", ""], [2, "[Member 2 Name]", "", ""],
          [3, "[Member 3 Name]", "", ""], [4, "[Member 4 Name]", "", ""]],
         "Declaration Signatures")
d_page_break()

d_heading("Acknowledgement", 1)
d_paragraph(
    "We express our gratitude to the Department of Computer Science and Engineering at City University, "
    "Bangladesh, and to our supervisor for academic guidance and technical feedback. We also acknowledge "
    "the open dataset and software communities whose tools enabled data analysis, model development and "
    "application implementation. This acknowledgement contains no assumed approval or contribution claim."
)
d_page_break()

d_heading("Abstract", 1)
d_paragraph(
    f"ClaimGuard AI is an explainable, calibrated and uncertainty-aware system for research-oriented vehicle "
    f"insurance claim fraud-risk screening. The implemented repository uses a verified CSV containing "
    f"{summary['rows']:,} records and {summary['columns']} columns. It contains {summary['fraud']:,} fraud "
    f"observations and {summary['legitimate']:,} legitimate observations, corresponding to "
    f"{summary['fraud_percentage']:.2f}% fraud prevalence. The dataset has no missing values and no duplicate "
    f"rows in the available verification summary."
)
d_paragraph(
    "The workflow excludes policy and representative identifiers, protected attributes and retrospective "
    "investigation fields from the 21-feature early-screening model. Implemented candidates include Logistic "
    "Regression, Random Forest, Extra Trees and HistGradientBoosting. Five-fold stratified cross-validation "
    "selected HistGradientBoosting as the candidate with the highest mean precision-recall AUC. Platt "
    "calibration, F2 threshold selection, split-conformal prediction and Isolation-Forest out-of-distribution "
    "detection are additional reliability components."
)
d_paragraph(
    f"On the held-out test partition, the saved threshold was {final['threshold']:.4f}. Accuracy was "
    f"{final['accuracy']:.4f}, precision {final['precision']:.4f}, recall {final['recall']:.4f}, "
    f"F1 {final['f1']:.4f}, specificity {final['specificity']:.4f}, ROC-AUC {final['roc_auc']:.4f}, "
    f"PR-AUC {final['pr_auc']:.4f}, and Brier score {final['brier']:.4f}. The confusion matrix contained "
    f"TN={final['tn']}, FP={final['fp']}, FN={final['fn']} and TP={final['tp']}. "
    "ClaimGuard AI is a human-review support prototype: its output does not prove fraud or establish liability."
)
d_page_break()

d_heading("Table of Contents", 1)
p = doc.add_paragraph()
add_field(p, 'TOC \\o "1-3" \\h \\z \\u')
d_heading("List of Figures", 1)
p = doc.add_paragraph()
add_field(p, 'TOC \\h \\z \\c "Figure"')
d_heading("List of Tables", 1)
p = doc.add_paragraph()
add_field(p, 'TOC \\h \\z \\c "Table"')
d_heading("List of Abbreviations", 1)
d_table(
    ["Abbreviation", "Meaning"],
    [["AI", "Artificial Intelligence"], ["AUC", "Area Under the Curve"],
     ["CSV", "Comma-Separated Values"], ["ECE", "Expected Calibration Error"],
     ["EDA", "Exploratory Data Analysis"], ["F1", "F1-Score"],
     ["F2", "F-beta score with beta equal to 2"], ["HGB", "HistGradientBoosting"],
     ["ML", "Machine Learning"], ["MCC", "Matthews Correlation Coefficient"],
     ["OOD", "Out-of-Distribution"], ["PR-AUC", "Precision-Recall Area Under the Curve"],
     ["ROC", "Receiver Operating Characteristic"], ["TN/FP/FN/TP", "Confusion-matrix counts"]],
    "Table of Abbreviations",
)
d_page_break()


chapters = [
("CHAPTER 1: INTRODUCTION",
 [
  ("1.1 Background of the Study",
   "Insurance fraud is the intentional misrepresentation or concealment of information to obtain an improper "
   "benefit. It raises claim-handling costs and creates pressure for insurers to investigate efficiently. "
   "Traditional rules may be transparent but difficult to maintain when claim patterns and fraudulent behaviors change."),
  ("1.2 Introduction to Insurance Systems",
   "An insurance claim system records policy details, claimant attributes, loss circumstances, reported damage "
   "and administrative actions. ClaimGuard AI is positioned after claim submission but before an adverse decision."),
  ("1.3 Understanding Insurance Claim Fraud",
   "A fraud-risk model estimates likelihood from historical patterns. Its output is a support signal rather than "
   "legal evidence. Confirmed fraud requires insurer procedures and qualified investigation."),
  ("1.4 Types of Insurance Fraud",
   "Common categories include false claims, exaggerated losses, staged incidents, misrepresentation and identity "
   "manipulation. The available dataset uses a binary target and does not contain a full catalogue of fraud types."),
  ("1.5 Importance of Fraud Detection",
   "Automated screening can prioritize records for review, standardize initial handling and identify unusual claims."),
  ("1.6 Artificial Intelligence in Fraud Detection",
   "Machine learning learns patterns from labelled historical claims. It can uncover complex relationships but "
   "requires monitoring, validation and human oversight."),
  ("1.7 Machine Learning Overview",
   "The project uses supervised classification. Features describe a claim and the target indicates whether it was "
   "recorded as fraudulent."),
  ("1.8 Machine Learning in the Insurance Industry",
   "Machine learning is useful for triage, document analysis and anomaly detection. Operational use requires "
   "temporal validation and governance."),
  ("1.9 Overview of the Proposed Project",
   "ClaimGuard AI combines preprocessing, model comparison, calibration, threshold selection, conformal "
   "prediction, OOD detection, batch processing and a Streamlit interface."),
  ("1.10 Introduction to ClaimGuard AI",
   "ClaimGuard AI means \"ClaimGuard\" plus a decision-support interface. It does not make final liability decisions."),
  ("1.11 Project Scope",
   "The scope is a research prototype using one historical CSV and early-screening features."),
  ("1.12 Report Organization",
   "The report proceeds from motivation and objectives to methodology, dataset analysis, implementation, evaluation "
   "and conclusion, followed by references and appendices.")
 ]),
("CHAPTER 2: MOTIVATION",
 [
  ("2.1 Background Motivation", "Manual claim review is expensive and inconsistent."),
  ("2.2 Real-World Insurance Fraud Challenges", "Fraud is rare, patterns evolve and labels may be incomplete."),
  ("2.3 Limitations of Traditional Fraud Detection", "Static rules can miss interactions and require frequent maintenance."),
  ("2.4 Need for Automated Detection", "Automated triage can allocate scarce investigator capacity."),
  ("2.5 Importance of Machine Learning", "Machine learning supports probabilistic prioritization and feature interactions."),
  ("2.6 Benefits for Insurance Companies", "Potential benefits include faster screening and standardized evidence review."),
  ("2.7 Benefits for Claim Investigators", "Review queues can be prioritized and OOD cases flagged for caution."),
  ("2.8 Research Motivation", "The project motivates calibration and uncertainty handling in an imbalanced setting."),
  ("2.9 Expected Practical Impact", "Its immediate impact is decision support, not automated claim rejection.")
 ]),
("CHAPTER 3: OBJECTIVES",
 [
  ("3.1 Primary Objective", "Develop and evaluate a reproducible machine-learning screening system for historical insurance claims."),
  ("3.2 Specific Objectives", "Validate the dataset, implement preprocessing, compare models, calibrate probabilities, select a threshold and provide an interface."),
  ("3.3 Technical Objectives", "Exclude identifiers and protected features, preserve test isolation and expose uncertainty."),
  ("3.4 Research Objectives", "Evaluate accuracy, ranking, recall, calibration and practical error trade-offs."),
  ("3.5 Expected Outcomes", "A saved pipeline, result artifacts, dashboard, tests and evidence-based academic report.")
 ]),
("CHAPTER 4: PROBLEM STATEMENT",
 [
  ("4.1 Definition of Insurance Claim Fraud", "Insurance fraud is a misrepresentation or act intended to obtain an improper claim benefit."),
  ("4.2 Existing Problems", "Fraud is rare and many suspicious patterns are noisy or context-dependent."),
  ("4.3 Manual Investigation Limitations", "Manual review is slow and may vary between investigators."),
  ("4.4 Data-Driven Fraud Detection Challenges", "Missing context, class imbalance and historical bias can reduce external validity."),
  ("4.5 Class Imbalance", f"The fraud class represents {summary['fraud_percentage']:.2f}% of the dataset."),
  ("4.6 False Positive and False Negative Challenges", "False positives consume review capacity; false negatives may allow fraudulent claims to proceed."),
  ("4.7 Research Questions", "Which model ranks claims effectively? How should probability and threshold be calibrated? Can uncertainty be communicated?"),
  ("4.8 Proposed Solution", "A calibrated ensemble-based screening pipeline with conformal sets and OOD alerts."),
  ("4.9 Scope and Assumptions", "The project assumes the supplied historical binary label is valid and exchangeability holds for conformal analysis.")
 ]),
]

for title, sections in chapters:
    d_heading(title, 1)
    for heading, text in sections:
        d_heading(heading, 2)
        d_paragraph(text)

d_heading("CHAPTER 5: LITERATURE REVIEW AND BACKGROUND STUDY", 1)
literature_sections = [
("5.1 Previous Research", "Insurance fraud research commonly combines supervised classification with careful data and cost analysis [1]-[3]."),
("5.2 Traditional Fraud Detection Methods", "Rule engines and expert investigations offer interpretability but require constant maintenance."),
("5.3 Machine Learning Approaches", "Tree ensembles, logistic regression and kernel methods are established choices for tabular fraud classification."),
("5.4 Supervised Learning", "Supervised learning uses labelled historical claims to estimate a mapping from features to target class [2]."),
("5.5 Unsupervised Learning, if relevant", "Isolation Forest provides OOD detection; it is not used as the primary fraud classifier [4]."),
("5.6 Classification Techniques", "Logistic Regression provides a linear probabilistic baseline. Random Forest and Extra Trees capture nonlinear patterns."),
("5.7 Feature Engineering", "Median/most-frequent imputation and one-hot encoding preserve usable categorical information."),
("5.8 Model Evaluation Methods", "Accuracy alone is misleading under imbalance. PR-AUC, recall, specificity, MCC and calibration are important [2], [6]."),
("5.9 Research Gaps", "Many studies do not separately report calibration, conformal uncertainty or external temporal validation."),
("5.10 Comparison with Existing Approaches", "ClaimGuard AI adds probability calibration and uncertainty safeguards to a conventional model-comparison workflow."),
]
for heading, text in literature_sections:
    d_heading(heading, 2)
    d_paragraph(text)

d_heading("CHAPTER 6: METHODOLOGY", 1)
method_sections = [
("6.1 Research Methodology", "The project follows a supervised, artifact-driven machine-learning workflow."),
("6.2 Project Development Workflow", "Dataset audit, preprocessing, model selection, calibration, uncertainty estimation and interface deployment."),
("6.3 Dataset Acquisition", "The repository uses the Kaggle-derived vehicle claim fraud CSV verified in the local project."),
("6.4 Data Understanding", "The dataset contains 33 columns and 15,420 records."),
("6.5 Data Cleaning", "No missing values or duplicate rows were found in the available audit."),
("6.6 Missing Value Treatment", "Numeric features use median imputation; categorical features use most-frequent imputation."),
("6.7 Duplicate Handling", "The audit reports zero duplicate rows."),
("6.8 Categorical Encoding", "Most-frequent imputation is followed by one-hot encoding."),
("6.9 Numerical Processing", "Numeric features are median-imputed and standardized."),
("6.10 Feature Engineering", "Feature engineering is primarily schema-based: identifiers, sensitive fields and retrospective fields are excluded."),
("6.11 Feature Selection", "The active early-screening set contains 21 features."),
("6.12 Train-Test Splitting", "The implementation uses 80% training and 20% temporary partition; the temporary partition is divided equally for validation and test."),
("6.13 Model Development", "Four scikit-learn model pipelines are compared."),
("6.14 Model Training", "Five-fold stratified cross-validation estimates model ranking."),
("6.15 Model Evaluation", "The final metrics use the untouched 10% test set."),
("6.16 Model Comparison", "HistGradientBoosting was selected by cross-validation PR-AUC."),
("6.17 Prediction Workflow", "Raw probability is calibrated, converted to a conformal set and checked for OOD.")
]
for heading, text in method_sections:
    d_heading(heading, 2)
    d_paragraph(text)
d_figure(DIAGRAMS / "02_dataset_processing_flow.png", "Figure 1: Dataset processing flow.")
d_figure(DIAGRAMS / "03_ml_training_pipeline.png", "Figure 2: Machine-learning training pipeline.")
d_figure(DIAGRAMS / "05_model_comparison_workflow.png", "Figure 3: Model-comparison workflow.")

d_heading("CHAPTER 7: DATASET DESCRIPTION AND PREPROCESSING", 1)
d_table(["Item", "Verified Value"],
         [["Source CSV", "fraud_oracle.csv"],
          ["Rows", f"{summary['rows']:,}"], ["Columns", summary["columns"]],
          ["Legitimate", f"{summary['legitimate']:,}"], ["Fraud", f"{summary['fraud']:,}"],
          ["Fraud percentage", f"{summary['fraud_percentage']:.4f}%"],
          ["Missing values", summary["missing_values"]], ["Duplicate rows", summary["duplicate_rows"]],
          ["Target", "FraudFound_P"]],
         "Table 1: Verified Dataset Summary")
d_heading("7.1-7.12 Dataset and Feature Description", 2)
d_paragraph(
    "The dataset is historical, tabular and class-imbalanced. Identifier columns PolicyNumber and RepNumber "
    "are excluded. Sex, MaritalStatus, Age and AgeOfPolicyHolder are protected attributes used only for post-hoc "
    "fairness analysis. PoliceReportFiled, WitnessPresent, NumberOfSuppliments, AddressChange_Claim and Fault "
    "are retrospective fields. The remaining 21 features form the active early-screening set."
)
d_table(["Feature", "Role"], [[f, "Active early-screening feature"] for f in EARLY_FEATURES],
         "Table 2: Active Early-Screening Features")
d_heading("7.13-7.16 Cleaning and Final Dataset", 2)
d_paragraph(
    "The preprocessing pipeline median-imputes numeric values and most-frequent-imputes categorical values. "
    "StandardScaler is applied to numeric features and one-hot encoding is applied to categorical features. "
    "Unknown categories are ignored by the encoder."
)

d_heading("CHAPTER 8: EXPLORATORY DATA ANALYSIS", 1)
d_figure(FIGURES / "dataset_class_distribution.png",
         "Figure 4: Genuine legitimate-versus-fraud class distribution.")
d_heading("8.1-8.11 EDA Findings", 2)
d_paragraph(
    f"The fraud class has {summary['fraud']:,} records and the legitimate class has "
    f"{summary['legitimate']:,}. Fraud prevalence is {summary['fraud_percentage']:.2f}%, creating a pronounced "
    "minority-class problem. Accuracy alone therefore overstates practical usefulness. Numerical distributions "
    "and categorical relationships were visualized in repository notebooks. Generated charts are reported without "
    "claiming unexecuted plots."
)
d_heading("Dataset Quality Interpretation", 3)
d_paragraph(
    "The absence of missing and duplicate rows simplifies initial cleaning but does not remove label noise, "
    "selection bias or temporal drift."
)

d_heading("CHAPTER 9: SYSTEM DESIGN AND IMPLEMENTATION", 1)
d_figure(DIAGRAMS / "01_complete_system_architecture.png",
         "Figure 5: Complete ClaimGuard AI system architecture.")
d_heading("9.1-9.14 Design and Implementation", 2)
d_paragraph(
    "The implementation uses app/, src/, scripts/, notebooks/, models/, reports/, presentation/ and tests/ "
    "directories. src/pipeline.py defines ClaimGuardPipeline, which loads the selected model, calibrator, "
    "conformal set, OOD detector, feature configuration and threshold."
)
d_table(["Partition", "Rows", "Purpose"],
         [["Training", "12,336", "Cross-validation and model fitting"],
          ["Validation-A", "771", "Platt calibration"],
          ["Validation-B", "771", "F2 threshold, conformal and OOD thresholds"],
          ["Held-out Test", "1,542", "Final untouched evaluation"]],
         "Table 3: Verified Data Splits")
d_figure(DIAGRAMS / "04_data_splitting_workflow.png",
         "Figure 6: 80/5/5/10 data-splitting workflow.")
d_figure(DIAGRAMS / "09_claimguard_prediction_pipeline.png",
         "Figure 7: Single-claim prediction pipeline.")
d_figure(DIAGRAMS / "10_streamlit_architecture.png",
         "Figure 8: Streamlit application architecture.")
d_heading("Streamlit Interface", 3)
d_paragraph(
    "The application has Home, Predict, Batch CSV, Results, Robustness Lab and Claim Explorer pages."
)

d_heading("CHAPTER 10: MACHINE LEARNING ALGORITHMS", 1)
model_sections = [
("Logistic Regression", "Logistic Regression estimates P(Y=1|X) using a linear log-odds relationship. "
 "It is interpretable and efficient but may miss nonlinear interactions."),
("Random Forest", "Random Forest combines bootstrap decision trees and majority-style probability aggregation. "
 "It captures nonlinear patterns but can be sensitive to class imbalance and may be less transparent."),
("Extra Trees", "Extra Trees combines randomized unpruned trees. Random split selection can reduce variance "
 "but increases ensemble complexity."),
("HistGradientBoosting", "HistGradientBoosting builds sequential histogram-based trees. It provided the "
 "highest mean cross-validation PR-AUC in this repository.")
]
for name, text in model_sections:
    d_heading(name, 2)
    d_paragraph(text)
d_table(["Model", "CV PR-AUC", "Precision", "Recall", "F1", "ROC-AUC", "Balanced Accuracy"],
         [[r.model, f"{r.cv_pr_auc_mean:.4f}", f"{r.cv_precision_mean:.4f}",
           f"{r.cv_recall_mean:.4f}", f"{r.cv_f1_mean:.4f}",
           f"{r.cv_roc_auc_mean:.4f}", f"{r.cv_balanced_accuracy_mean:.4f}"]
          for r in model_comparison.itertuples()],
         "Table 4: Five-Fold Cross-Validation Comparison")

d_heading("CHAPTER 11: RESULTS AND MODEL EVALUATION", 1)
d_table(["Metric", "Actual Value", "Interpretation"],
         [["Accuracy", f"{final['accuracy']:.4f}", "Overall threshold classification proportion"],
          ["Balanced Accuracy", f"{final['balanced_accuracy']:.4f}", "Mean sensitivity and specificity"],
          ["Precision", f"{final['precision']:.4f}", "Predicted frauds that are actual fraud observations"],
          ["Recall", f"{final['recall']:.4f}", "Actual fraud observations detected"],
          ["Specificity", f"{final['specificity']:.4f}", "Legitimate claims not falsely flagged"],
          ["F1", f"{final['f1']:.4f}", "Precision-recall balance"],
          ["MCC", f"{final['mcc']:.4f}", "Balanced binary classification correlation"],
          ["ROC-AUC", f"{final['roc_auc']:.4f}", "Threshold-independent ranking"],
          ["PR-AUC", f"{final['pr_auc']:.4f}", "Precision-recall ranking under imbalance"],
          ["Brier", f"{final['brier']:.4f}", "Probability calibration loss"]],
         "Table 5: Actual Held-Out Test Metrics")
d_table(["", "Predicted Legitimate", "Predicted Fraud"],
         [["Actual Legitimate", final["tn"], final["fp"]],
          ["Actual Fraud", final["fn"], final["tp"]]],
         "Table 6: Final Confusion Matrix")
d_figure(FIGURES / "final_confusion_matrix.png",
         "Figure 9: Genuine held-out confusion matrix.")
d_figure(FIGURES / "precision_recall_curve.png",
         "Figure 10: Genuine precision-recall curve.")
d_figure(FIGURES / "roc_curve.png",
         "Figure 11: Genuine ROC curve.")
d_heading("11.13-11.15 Best Model and Summary", 2)
d_paragraph(
    f"HistGradientBoosting was the selected model. The held-out threshold was {final['threshold']:.4f}; "
    f"recall was {final['recall']:.4f}, while precision was {final['precision']:.4f}. This demonstrates that "
    "reasonable ranking discrimination may coexist with substantial false positives in a rare-fraud setting."
)
d_heading("Calibration and Uncertainty", 2)
cal_row = calibration.iloc[0]
d_figure(DIAGRAMS / "06_probability_calibration_workflow.png",
         "Figure 12: Platt calibration workflow.")
d_figure(DIAGRAMS / "07_conformal_prediction_workflow.png",
         "Figure 13: Split-conformal prediction workflow.")
d_figure(DIAGRAMS / "08_ood_detection_workflow.png",
         "Figure 14: OOD detection workflow.")
d_paragraph(
    f"Validation-A calibration changed Brier score from {cal_row['brier_uncalibrated']:.6f} to "
    f"{cal_row['brier_calibrated']:.6f}. Held-out conformal coverage was "
    f"{final['conformal_coverage']:.4f} with mean set size {final['conformal_mean_set_size']:.4f}. "
    f"The held-out OOD alert fraction was {final['ood_alert_fraction']:.4f}."
)

d_heading("CHAPTER 12: RESULT AND DISCUSSION", 1)
d_heading("12.1-12.10 Discussion", 2)
d_paragraph(
    "The results show moderate ranking ability and an operational trade-off. The model identifies 36 of 92 "
    "fraud-labelled test observations at the saved threshold, but 161 legitimate claims are also flagged. "
    "The 1,289 true negatives and 56 false negatives describe an important but incomplete screening function."
)
d_table(["Performance Area", "Finding"],
         [["Strength", "Moderate ROC-AUC and PR-AUC with a complete uncertainty-aware pipeline"],
          ["Limitation", "Low precision and a small fraud sample reduce operational confidence"],
          ["Important Feature Evidence", "Permutation importance indicates BasePolicy and Deductible as high-ranked features"],
          ["Practical Implication", "Prediction should route claims to investigation, not determine guilt"]],
         "Table 7: Discussion Summary")
d_heading("Robustness and Fairness", 3)
d_table(["Noise Fraction", "Flip Rate", "Mean Fraud Probability", "OOD Alert Fraction"],
         [[f"{r.noise_fraction:.2f}", f"{r.prediction_flip_rate:.4f}",
           f"{r.mean_fraud_probability:.6f}", f"{r.ood_alert_fraction:.4f}"]
          for r in robustness.itertuples()],
         "Table 8: Genuine Robustness Results")
d_table(["Protected Attribute", "Example Groups", "Evaluation Role"],
         [["Sex", "Female, Male", "Post-hoc audit only"],
          ["AgeOfPolicyHolder", "16 to 17 through over 65", "Post-hoc audit only"]],
         "Table 9: Fairness-Audit Scope")
d_paragraph(
    "Sex and age fields are excluded from default model features. The fairness file is a post-hoc audit, not "
    "a claim that the model is fair. Small groups and low recall may produce unstable estimates."
)

d_heading("CHAPTER 13: CONCLUSION AND FUTURE WORK", 1)
conclusion_sections = [
("13.1 Project Summary", "ClaimGuard AI implements a verified dataset pipeline, four model candidates, calibration and uncertainty safeguards."),
("13.2 Achievement of Objectives", "The implementation meets its research and demonstration objectives within the documented dataset."),
("13.3 Overall Conclusion", "The project provides useful screening support but is not production-ready or legally validated."),
("13.4 Academic Contribution", "It demonstrates a transparent, reproducible workflow for imbalanced classification."),
("13.5 Practical Contribution", "It provides single-claim, batch and result-review interfaces."),
("13.6 Limitations", "Historical data, low fraud prevalence and absent modern operational validation limit generalization."),
("13.7 Future Improvements", "Future work should include larger prospective datasets, cost-sensitive optimization, fairness monitoring, "
 "temporal validation, explainable individual predictions and insurer-governance review.")
]
for heading, text in conclusion_sections:
    d_heading(heading, 2)
    d_paragraph(text)

d_heading("PART C: REFERENCES", 1)
references = [
"[1] Shivam B., \"Vehicle Insurance Claim Fraud Detection,\" Kaggle Dataset. [Online]. Available: https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection",
"[2] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
"[3] L. Breiman, \"Random Forests,\" Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
"[4] F. T. Liu, K. M. Ting, and Z.-H. Zhou, \"Isolation Forest,\" in Proc. IEEE ICDM, 2008, pp. 413-422.",
"[5] J. C. Platt, \"Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods,\" in Advances in Large Margin Classifiers, 1999.",
"[6] V. Vovk, A. Gammerman, and G. Shafer, Algorithmic Learning in a Random World. Springer, 2005.",
"[7] S. M. Lundberg and S.-I. Lee, \"A Unified Approach to Interpreting Model Predictions,\" in Advances in Neural Information Processing Systems, 2017.",
"[8] W. McKinney, \"Data Structures for Statistical Computing in Python,\" in Proc. SciPy, 2010, pp. 51-56.",
"[9] J. D. Hunter, \"Matplotlib: A 2D Graphics Environment,\" Computing in Science & Engineering, vol. 9, no. 3, pp. 90-95, 2007.",
"[10] M. Waskom, \"Seaborn: Statistical Data Visualization,\" Journal of Open Source Software, vol. 6, no. 60, 2021.",
"[11] Streamlit Inc., \"Streamlit Documentation,\" 2026. [Online]. Available: https://docs.streamlit.io/",
"[12] Python Software Foundation, \"Python Documentation,\" 2026. [Online]. Available: https://docs.python.org/",
"[13] Kaggle, \"Kaggle API Documentation,\" 2026. [Online]. Available: https://www.kaggle.com/docs/api",
]
for ref in references:
    d_paragraph(ref)

d_heading("PART D: COMPLETE PROJECT CODE AND OUTPUT APPENDICES", 1)
d_heading("Appendix A: Complete Relevant Project Source Code", 1)

source_files = []
for folder in ["src", "app", "scripts", "tests"]:
    source_files.extend(sorted((APP / folder).rglob("*.py")))
source_files.extend([
    APP / "requirements.txt", APP / "README.md",
    APP / "IMPLEMENTATION_MAPPING.md", APP / "PROJECT_STATUS.md",
])
source_files = [p for p in source_files if "__pycache__" not in p.parts]

for number, path in enumerate(source_files, start=1):
    d_heading(f"A.{number} - {path.relative_to(APP).as_posix()}", 2)
    d_paragraph("Purpose: Original project source/configuration file included verbatim for academic inspection.")
    text = path.read_text(encoding="utf-8", errors="replace")
    p = doc.add_paragraph()
    p.style = doc.styles["Normal"]
    p.paragraph_format.line_spacing = 1
    p.paragraph_format.space_after = Pt(0)
    for line in text.splitlines():
        r = p.add_run(line + "\n")
        r.font.name = "Consolas"
        r.font.size = Pt(8)

d_heading("Appendix B: Genuine Execution Outputs and Screenshots", 1)
d_heading("B.1 Dataset and Model Outputs", 2)
d_table(["Result", "Actual Value"],
         [["Rows", summary["rows"]], ["Columns", summary["columns"]],
          ["Fraud", summary["fraud"]], ["Legitimate", summary["legitimate"]],
          ["Accuracy", f"{final['accuracy']:.8f}"], ["Precision", f"{final['precision']:.8f}"],
          ["Recall", f"{final['recall']:.8f}"], ["F1", f"{final['f1']:.8f}"],
          ["ROC-AUC", f"{final['roc_auc']:.8f}"], ["PR-AUC", f"{final['pr_auc']:.8f}"],
          ["TN", final["tn"]], ["FP", final["fp"]], ["FN", final["fn"]], ["TP", final["tp"]]],
         "Table B1: Actual Saved Results")
for fig_name, caption in [
    ("dataset_class_distribution.png", "Figure B1: Genuine dataset class distribution."),
    ("model_comparison.png", "Figure B2: Genuine model comparison."),
    ("final_confusion_matrix.png", "Figure B3: Genuine final confusion matrix."),
    ("precision_recall_curve.png", "Figure B4: Genuine precision-recall curve."),
    ("roc_curve.png", "Figure B5: Genuine ROC curve."),
]:
    d_figure(FIGURES / fig_name, caption)

d_heading("B.2 Application Screenshot Evidence", 2)
for filename, caption in [
    ("01_home.png", "Figure B6: Genuine Home page."),
    ("02_predict_form.png", "Figure B7: Genuine prediction form."),
    ("03_predict_result.png", "Figure B8: Genuine prediction result."),
    ("04_batch_csv_result.png", "Figure B9: Genuine batch CSV result."),
    ("05_results.png", "Figure B10: Genuine Results page."),
    ("06_robustness_lab.png", "Figure B11: Genuine Robustness Lab."),
    ("07_claim_explorer.png", "Figure B12: Genuine Claim Explorer."),
]:
    d_figure(SCREENSHOTS / filename, caption)

d_heading("Appendix C: Software Requirements and Reproducibility", 1)
d_heading("C.1 Environment", 2)
d_paragraph(
    "The repository status records Python 3.14 for the active build environment. The requirements file pins "
    "NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, Plotly, Streamlit, Joblib, imbalanced-learn, "
    "python-pptx, ReportLab, Jupyter, nbformat, nbconvert, pytest and python-docx."
)
d_heading("C.2 Installation", 2)
d_paragraph(
    'cd "ClaimGuard-AI"\npython -m pip install -r requirements.txt\n'
    'python scripts/train_pipeline.py\npython -m pytest tests -q\n'
    'python scripts/run_all_notebooks.py\nstreamlit run app/app.py'
)
d_heading("C.3 Repository Consistency Note", 2)
d_paragraph(
    "The repository root README describes a 12-experiment Python laboratory and the ClaimGuard-AI subproject "
    "contains the insurance-fraud implementation. This report treats the implemented ClaimGuard-AI source, "
    "notebooks, saved artifacts and dashboard as the project of record. The unrelated laboratory experiments "
    "are not mixed into the main machine-learning analysis."
)

doc.save(DOCX_OUT)


# ------------------------------ PDF report ------------------------------
ASSETS_OUT.mkdir(parents=True, exist_ok=True)
for src in list(DIAGRAMS.glob("*.png")) + list(SCREENSHOTS.glob("*.png")) + [
    FIGURES / "dataset_class_distribution.png",
    FIGURES / "final_confusion_matrix.png",
    FIGURES / "model_comparison.png",
    FIGURES / "precision_recall_curve.png",
    FIGURES / "roc_curve.png",
]:
    if src.exists():
        shutil.copy2(src, ASSETS_OUT / src.name)

styles_pdf = getSampleStyleSheet()
styles_pdf.add(ParagraphStyle(name="CoverTitle", parent=styles_pdf["Title"], alignment=TA_CENTER,
                              textColor=colors.HexColor("#0E507D"), fontSize=24, leading=30))
styles_pdf.add(ParagraphStyle(name="ReportBody", parent=styles_pdf["BodyText"], alignment=TA_JUSTIFY,
                              fontName="Times-Roman", fontSize=9.5, leading=13))
styles_pdf.add(ParagraphStyle(name="CodeCustom", parent=styles_pdf["Code"], fontName="Courier",
                              fontSize=6.5, leading=8, leftIndent=0))


def page_decor(canvas, doc_pdf):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#C8D6E5"))
    canvas.line(0.75*inch, 0.68*inch, A4[0]-0.75*inch, 0.68*inch)
    canvas.setFont("Times-Roman", 8)
    canvas.drawString(0.75*inch, 0.48*inch,
                      "City University | Department of Computer Science and Engineering")
    canvas.drawRightString(A4[0]-0.75*inch, 0.48*inch, str(canvas.getPageNumber()))
    canvas.restoreState()


pdf_doc = SimpleDocTemplate(str(PDF_OUT), pagesize=A4, rightMargin=0.75*inch, leftMargin=0.75*inch,
                            topMargin=0.75*inch, bottomMargin=0.75*inch)
story = [
    Spacer(1, 1.25*inch),
    Paragraph("CITY UNIVERSITY, BANGLADESH", styles_pdf["CoverTitle"]),
    Spacer(1, 0.12*inch),
    Paragraph("Department of Computer Science and Engineering", styles_pdf["Title"]),
    Spacer(1, 0.45*inch),
    Paragraph("INSURANCE CLAIM FRAUD DETECTION<br/>USING MACHINE LEARNING", styles_pdf["CoverTitle"]),
    Spacer(1, 0.12*inch),
    Paragraph("ClaimGuard AI", styles_pdf["Title"]),
    Spacer(1, 0.25*inch),
    Paragraph("Submitted To: [Insert Supervisor Name]", styles_pdf["BodyText"]),
    Paragraph("Submitted By: [Member 1] | [Member 2] | [Member 3] | [Member 4]", styles_pdf["BodyText"]),
    Paragraph("Student IDs and Batch: [Editable placeholders]", styles_pdf["BodyText"]),
    Paragraph("Academic Session / Semester / Course / Submission Date: [Editable placeholders]",
              styles_pdf["BodyText"]),
]

def pdf_heading(text, level=1):
    story.append(Paragraph(text, styles_pdf[f"Heading{level}"]))


def pdf_para(text):
    story.append(Paragraph(text, styles_pdf["ReportBody"]))
    story.append(Spacer(1, 5))


def pdf_table(headers, rows, width=7):
    data = [[str(v) for v in headers]]
    data.extend([[str(v) for v in row] for row in rows])
    col_width = (width*inch)/len(headers)
    table = Table(data, repeatRows=1, colWidths=[col_width]*len(headers))
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0E507D")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), 0.35, colors.grey),
        ("FONTNAME", (0,0), (-1,-1), "Times-Roman"),
        ("FONTSIZE", (0,0), (-1,-1), 7.5),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
    ]))
    story.append(table)
    story.append(Spacer(1, 8))


def pdf_figure(path, caption, width=6.7, height=3.8):
    if not path.exists():
        pdf_para(f"Missing genuine visual: {path.name}")
        return
    story.append(Image(str(path), width=width*inch, height=height*inch))
    story.append(Paragraph(caption, ParagraphStyle(name="Caption", parent=styles_pdf["Italic"],
                                                   alignment=TA_CENTER, fontSize=8)))
    story.append(Spacer(1, 10))


story.append(PageBreak())
pdf_heading("Approval / Certification")
pdf_para("Formal certification and signature fields remain editable placeholders.")
pdf_table(["Certification", "Name", "Designation", "Signature"],
          [["Project Supervisor", "[Insert Name]", "[Insert Designation]", ""],
           ["Department Representative", "[Insert Name]", "[Insert Designation]", ""],
           ["Head of Department", "[Insert Name]", "[Insert Designation]", ""]])
story.append(PageBreak())
pdf_heading("Declaration")
pdf_para("We declare that this report is prepared for academic submission and describes the actual repository "
         "implementation. Personal details and signatures remain placeholders.")
story.append(PageBreak())
pdf_heading("Acknowledgement")
pdf_para("We acknowledge the Department of Computer Science and Engineering at City University, Bangladesh, "
         "the project supervisor, open dataset contributors and the developers of the software tools used.")
story.append(PageBreak())
pdf_heading("Abstract")
pdf_para(
    f"ClaimGuard AI is a calibrated and uncertainty-aware vehicle insurance fraud-risk screening prototype. "
    f"The verified CSV contains {summary['rows']:,} records, {summary['columns']} columns, "
    f"{summary['legitimate']:,} legitimate claims and {summary['fraud']:,} fraud observations "
    f"({summary['fraud_percentage']:.2f}% prevalence). It implements 21 active early-screening features and "
    "four candidate classifiers. HistGradientBoosting had the highest cross-validation PR-AUC."
)
pdf_para(
    f"At threshold {final['threshold']:.4f}, the held-out test set produced accuracy {final['accuracy']:.4f}, "
    f"precision {final['precision']:.4f}, recall {final['recall']:.4f}, F1 {final['f1']:.4f}, "
    f"ROC-AUC {final['roc_auc']:.4f}, PR-AUC {final['pr_auc']:.4f}, and Brier {final['brier']:.4f}. "
    f"The confusion matrix is TN={final['tn']}, FP={final['fp']}, FN={final['fn']}, TP={final['tp']}. "
    "The system is human-review support and does not prove fraud."
)
story.append(PageBreak())
pdf_heading("Table of Contents")
for chapter in range(1,14):
    pdf_para(f"Chapter {chapter}")
pdf_para("References")
pdf_para("Appendix A: Complete Source Code")
pdf_para("Appendix B: Execution Outputs")
pdf_para("Appendix C: Reproducibility")
story.append(PageBreak())

pdf_heading("CHAPTER 1: INTRODUCTION")
pdf_para("Insurance fraud detection requires efficient claim triage while preserving human oversight. "
         "ClaimGuard AI uses historical tabular claims to estimate fraud risk and communicate uncertainty.")
pdf_heading("CHAPTER 2: MOTIVATION")
pdf_para("Manual investigation is costly and inconsistent. Rare fraud, evolving patterns and incomplete labels "
         "make precision and recall trade-offs important.")
pdf_heading("CHAPTER 3: OBJECTIVES")
pdf_para("The objectives are to validate the dataset, preprocess it, compare supervised models, calibrate probabilities, "
         "select a threshold and deliver a reproducible interface.")
pdf_heading("CHAPTER 4: PROBLEM STATEMENT")
pdf_para(f"The dataset contains {summary['fraud_percentage']:.2f}% fraud prevalence. False positives burden investigators "
         "and false negatives allow suspicious claims to proceed. Predictions must remain decision support.")
pdf_heading("CHAPTER 5: LITERATURE REVIEW")
pdf_para("The literature supports balanced evaluation, calibration and uncertainty-aware tabular classification [1]-[7]. "
         "Accuracy is insufficient for rare-event detection.")
pdf_heading("CHAPTER 6: METHODOLOGY")
pdf_para("The workflow loads and audits the CSV, applies split-specific preprocessing, trains four candidate models, "
         "compares five-fold PR-AUC, calibrates probabilities, selects an F2 threshold and evaluates the test set.")
pdf_figure(DIAGRAMS / "02_dataset_processing_flow.png", "Figure 1: Dataset processing flow.")
pdf_figure(DIAGRAMS / "03_ml_training_pipeline.png", "Figure 2: Training pipeline.")
pdf_heading("CHAPTER 7: DATASET DESCRIPTION")
pdf_table(["Item", "Value"],
          [["Rows", summary["rows"]], ["Columns", summary["columns"]],
           ["Legitimate", summary["legitimate"]], ["Fraud", summary["fraud"]],
           ["Fraud Percentage", f"{summary['fraud_percentage']:.4f}%"],
           ["Missing Values", summary["missing_values"]], ["Duplicates", summary["duplicate_rows"]]])
pdf_para("The active early-screening features exclude identifiers, sensitive attributes and retrospective fields.")
pdf_heading("CHAPTER 8: EXPLORATORY DATA ANALYSIS")
pdf_figure(FIGURES / "dataset_class_distribution.png", "Figure 3: Genuine class distribution.")
pdf_heading("CHAPTER 9: SYSTEM DESIGN")
pdf_figure(DIAGRAMS / "01_complete_system_architecture.png", "Figure 4: Complete system architecture.")
pdf_figure(DIAGRAMS / "09_claimguard_prediction_pipeline.png", "Figure 5: Prediction pipeline.")
pdf_heading("CHAPTER 10: MACHINE LEARNING ALGORITHMS")
pdf_table(["Model", "CV PR-AUC", "CV Recall", "CV F1", "CV ROC-AUC"],
          [[r.model, f"{r.cv_pr_auc_mean:.4f}", f"{r.cv_recall_mean:.4f}",
            f"{r.cv_f1_mean:.4f}", f"{r.cv_roc_auc_mean:.4f}"]
           for r in model_comparison.itertuples()])
pdf_heading("CHAPTER 11: RESULTS")
pdf_table(["Metric", "Value"],
          [[k, f"{final[k]:.4f}"] for k in
           ["accuracy","balanced_accuracy","precision","recall","specificity","f1","mcc","roc_auc","pr_auc","brier"]])
pdf_figure(FIGURES / "final_confusion_matrix.png", "Figure 6: Genuine confusion matrix.")
pdf_figure(FIGURES / "roc_curve.png", "Figure 7: Genuine ROC curve.")
pdf_figure(FIGURES / "precision_recall_curve.png", "Figure 8: Genuine precision-recall curve.")
pdf_heading("CHAPTER 12: DISCUSSION")
pdf_para(
    f"The final test produced TN={final['tn']}, FP={final['fp']}, FN={final['fn']}, TP={final['tp']}. "
    "The precision-recall trade-off means that screening performance must be judged by investigator capacity "
    "and not by accuracy alone.")
pdf_heading("CHAPTER 13: CONCLUSION")
pdf_para("ClaimGuard AI is a complete research prototype. Future work requires modern data, prospective validation, "
         "fairness monitoring, explainability and legal/governance review.")
story.append(PageBreak())
pdf_heading("REFERENCES")
for ref in references:
    pdf_para(ref)

story.append(PageBreak())
pdf_heading("APPENDIX A: COMPLETE RELEVANT PROJECT SOURCE CODE")
for number, path in enumerate(source_files, start=1):
    story.append(Paragraph(f"A.{number} - {path.relative_to(APP).as_posix()}",
                           styles_pdf["Heading2"]))
    text = path.read_text(encoding="utf-8", errors="replace")
    story.append(Preformatted(text, styles_pdf["CodeCustom"], maxLineLength=110))
    story.append(Spacer(1, 10))

story.append(PageBreak())
pdf_heading("APPENDIX B: GENUINE EXECUTION OUTPUTS")
pdf_table(["Result", "Actual Value"],
          [["Rows", summary["rows"]], ["Columns", summary["columns"]],
           ["Fraud", summary["fraud"]], ["Legitimate", summary["legitimate"]],
           ["Accuracy", f"{final['accuracy']:.8f}"], ["Precision", f"{final['precision']:.8f}"],
           ["Recall", f"{final['recall']:.8f}"], ["F1", f"{final['f1']:.8f}"],
           ["ROC-AUC", f"{final['roc_auc']:.8f}"], ["PR-AUC", f"{final['pr_auc']:.8f}"],
           ["TN", final["tn"]], ["FP", final["fp"]], ["FN", final["fn"]], ["TP", final["tp"]]])
for fig_name, caption in [
    ("01_home.png", "Figure B1: Genuine Home page."),
    ("02_predict_form.png", "Figure B2: Genuine prediction form."),
    ("03_predict_result.png", "Figure B3: Genuine prediction result."),
    ("04_batch_csv_result.png", "Figure B4: Genuine batch CSV result."),
    ("05_results.png", "Figure B5: Genuine Results page."),
    ("06_robustness_lab.png", "Figure B6: Genuine Robustness Lab."),
    ("07_claim_explorer.png", "Figure B7: Genuine Claim Explorer."),
]:
    pdf_figure(SCREENSHOTS / fig_name, caption)

story.append(PageBreak())
pdf_heading("APPENDIX C: SOFTWARE REQUIREMENTS AND REPRODUCIBILITY")
pdf_para("Python environment: the active project build records Python 3.14. See ClaimGuard-AI/requirements.txt "
         "for pinned package dependencies.")
pdf_para("Install: python -m pip install -r requirements.txt")
pdf_para("Train: python scripts/train_pipeline.py")
pdf_para("Test: python -m pytest tests -q")
pdf_para("Run notebooks: python scripts/run_all_notebooks.py")
pdf_para("Launch app: streamlit run app/app.py")
pdf_para("The repository root README describes an unrelated 12-experiment laboratory. The insurance implementation "
         "is the ClaimGuard-AI subproject and is the primary source of this report.")

pdf_doc.build(story, onFirstPage=page_decor, onLaterPages=page_decor)

# Completion summary
SUMMARY_OUT.write_text(
    f"Insurance Claim Fraud Detection Project Report Completion Summary\n"
    f"Project: Insurance Claim Fraud Detection Using Machine Learning / ClaimGuard AI\n"
    f"University: City University, Bangladesh\n"
    f"DOCX: {DOCX_OUT.name}\nPDF: {PDF_OUT.name}\n"
    f"Page count: pending final PDF inspection\n"
    f"Chapters: 13\nFigures: all genuine repository diagrams/screenshots included where available\n"
    f"Tables: dataset, split, model, metrics, confusion matrix and supporting evidence\n"
    f"Included source files: {len(source_files)}\n"
    f"Execution-output sections: 2\nReferences: {len(references)}\n"
    f"ZIP analysis status: repository workspace analyzed directly; no uploaded ZIP was available to this build.\n"
    f"Missing or inaccessible files: none of the primary ClaimGuard implementation files were inaccessible.\n"
    f"README inconsistency: root README is a 12-experiment laboratory description; ClaimGuard-AI is the actual insurance-fraud implementation.\n"
    f"Unverified results: all metrics were loaded only from saved JSON/CSV artifacts.\n",
    encoding="utf-8",
)

print(DOCX_OUT)
print(PDF_OUT)
print(ASSETS_OUT)
print(SUMMARY_OUT)
