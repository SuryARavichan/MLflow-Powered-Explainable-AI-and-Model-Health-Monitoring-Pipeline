import json
import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import ImageReader

EVAL_DIR = "artifacts/eval"
EXPLAIN_DIR = "artifacts/explain"
MONITOR_DIR = "artifacts/monitor"
OUT_REPORT = "artifacts/report/model_report.pdf"

def generate_pdf_report():
    os.makedirs(os.path.dirname(OUT_REPORT), exist_ok=True)
    c = canvas.Canvas(OUT_REPORT, pagesize=letter)
    width, height = letter
    y = height - 40
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Model Report")
    y -= 30
    c.setFont("Helvetica", 10)

    # Evaluation metrics
    try:
        with open(os.path.join(EVAL_DIR, "eval_metrics.json")) as f:
            evalm = json.load(f)
    except Exception:
        evalm = None

    if evalm:
        c.drawString(40, y, "Evaluation Metrics:")
        y -= 16
        for k, v in evalm.items():
            if k == "confusion_matrix":
                c.drawString(50, y, f"{k}: {v}")
                y -= 16
            else:
                c.drawString(50, y, f"{k}: {v}")
                y -= 12
        y -= 8

    try:
        with open(os.path.join(MONITOR_DIR, "monitor_report.json")) as f:
            monitor = json.load(f)
    except Exception:
        monitor = None
    
    if monitor:
        c.drawString(40, y, "Monitor Alerts:")
        y -= 16
        alerts = monitor.get("alerts", [])
        if not alerts:
            c.drawString(50, y, "No alerts detected")
            y -= 12
        else:
            for a in alerts[:10]:
                c.drawString(50, y, str(a))
                y -= 12
        y -= 8

    
    try:
        img_path = os.path.join(EXPLAIN_DIR, "shap_summary_bar.png")
        if os.path.exists(img_path):
            img = ImageReader(img_path)
            c.drawImage(img, 40, y-200, width=500, preserveAspectRatio=True, mask='auto')
            y -= 210
    except Exception as e:
        c.drawString(40, y, f"Could not add shap image: {e}")
        y -= 12

    c.save()
    print("Report saved to", OUT_REPORT)

if __name__ == "__main__":
    generate_pdf_report()

    
    
        