import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parents[1]
final = json.loads((ROOT / "reports" / "results" / "final_test_results.json").read_text())

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

def title_slide(title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid();     bg.fore_color.rgb = RGBColor(7,17,31)
    box = slide.shapes.add_textbox(Inches(.8), Inches(2), Inches(11.7), Inches(2.5))
    tf = box.text_frame
    p = tf.paragraphs[0]; p.text = title; p.font.size = Pt(36); p.font.bold = True; p.font.color.rgb = RGBColor(56,189,248)
    p = tf.add_paragraph(); p.text = subtitle; p.font.size = Pt(20); p.font.color.rgb = RGBColor(230,239,233)

title_slide("ClaimGuard AI", "Insurance Claim Fraud Detection | Research Project")
title_slide("Problem and Objective", "Estimate fraud risk, support investigation, and abstain when evidence or distribution is uncertain")
title_slide("Dataset", "Vehicle Insurance Claim Fraud Detection\n15,420 records | 923 fraud | 14,497 legitimate")
title_slide("Leakage Control", "60/20/20 split | PolicyNumber and RepNumber excluded | Demographics excluded from production features")
title_slide("Machine Learning", "Logistic Regression | Random Forest | Extra Trees | HistGradientBoosting")
title_slide("Reliability", f"PR-AUC {final['pr_auc']:.4f} | ROC-AUC {final['roc_auc']:.4f} | Recall {final['recall']:.4f} | F1 {final['f1']:.4f}")
title_slide("Uncertainty", f"Conformal coverage {final['conformal_coverage']:.4f} | OOD alert fraction {final['ood_alert_fraction']:.1%}")
title_slide("Application", "Home | Predict | Batch CSV | Results | Robustness Lab | Claim Explorer")
title_slide("Limitations", "Historical 1990s dataset | External validation required | No automatic insurance decision")
title_slide("Conclusion", "A reproducible, explainable screening prototype that keeps humans in the decision loop")

proposal = Presentation()
for title, subtitle in [
    ("ClaimGuard AI Proposal","Insurance Claim Fraud Detection"),
    ("Problem","Class imbalance and investigation-stage leakage"),
    ("Method","Two scenarios, modular pipeline, calibration and uncertainty"),
    ("Evaluation","Precision, recall, PR-AUC, calibration, fairness, robustness"),
]:
    prs_slide = proposal.slides.add_slide(proposal.slide_layouts[6])
    tf = prs_slide.shapes.add_textbox(Inches(.8), Inches(2), Inches(11.7), Inches(2)).text_frame
    p = tf.paragraphs[0]; p.text = title; p.font.size = Pt(32); p.font.bold = True
    p = tf.add_paragraph(); p.text = subtitle; p.font.size = Pt(18)

final_path = ROOT / "presentation" / "Insurance_Claim_Fraud_Detection_Final.pptx"
proposal_path = ROOT / "presentation" / "Insurance_Claim_Fraud_Detection_Proposal.pptx"
prs.save(final_path)
proposal.save(proposal_path)
print("generated proposal and final presentations")
