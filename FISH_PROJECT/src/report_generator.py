"""PDF report for one prediction (ReportLab)."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image as RLImage
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DISCLAIMER = (
    "This report is an image-based PRELIMINARY screening result produced by a machine-learning "
    "model. It is not a confirmed veterinary diagnosis. Visual symptoms of different fish "
    "diseases can overlap, and the model can be wrong. Results must be verified by a qualified "
    "fish-health professional or laboratory. No treatment advice is given.")


def _pil_to_flowable(img: Image.Image, max_w_cm: float, max_h_cm: float) -> RLImage:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    buf.seek(0)
    w, h = ImageReader(buf).getSize()
    scale = min(max_w_cm * cm / w, max_h_cm * cm / h)
    buf.seek(0)
    return RLImage(buf, width=w * scale, height=h * scale)


def generate_pdf_report(result: dict, image: Image.Image, filename: str = "uploaded image",
                        heatmap: Image.Image | None = None) -> bytes:
    """Build the PDF in memory and return its bytes."""
    styles = getSampleStyleSheet()
    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, title="Fish Health Screening Report",
                            leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm)
    story = [Paragraph("Fish Health Screening Report", styles["Title"]), Spacer(1, 6)]

    meta = [["Date", datetime.now().strftime("%Y-%m-%d %H:%M")],
            ["File", escape(filename)],
            ["Model version", escape(result["model_version"])],
            ["Predicted class", escape(result["class_name"])],
            ["Model score", f"{result['confidence']:.1%} (SVM probability estimate)"]]
    table = Table([[Paragraph(f"<b>{k}</b>", styles["Normal"]), Paragraph(v, styles["Normal"])]
                   for k, v in meta], colWidths=[4 * cm, 12.5 * cm])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                               ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [table, Spacer(1, 10), Paragraph("Uploaded image", styles["Heading3"]),
              _pil_to_flowable(image, 9, 7)]

    story += [Spacer(1, 8), Paragraph("Class scores", styles["Heading3"])]
    rows = [["Class", "Probability estimate"]] + [
        [Paragraph(escape(k), styles["Normal"]), f"{v:.1%}"]
        for k, v in sorted(result["probabilities"].items(), key=lambda kv: -kv[1])]
    prob_table = Table(rows, colWidths=[11 * cm, 5.5 * cm])
    prob_table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                                    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
    story.append(prob_table)
    story.append(Paragraph("Probabilities are approximate (Platt scaling) and are not "
                           "diagnostic certainty.", styles["Italic"]))

    if result["warnings"]:
        story += [Spacer(1, 8), Paragraph("Warnings", styles["Heading3"])]
        story += [Paragraph("• " + escape(w), styles["Normal"]) for w in result["warnings"]]

    if heatmap is not None:
        story.append(KeepTogether([
            Spacer(1, 8), Paragraph("Explanation heat-map (optional)", styles["Heading3"]),
            _pil_to_flowable(heatmap, 7, 7),
            Paragraph("The heat-map shows where image features resemble the predicted "
                      "class. It is not proof of disease and may highlight background "
                      "or lighting.", styles["Italic"])]))

    story += [Spacer(1, 12), Paragraph("Disclaimer", styles["Heading3"]),
              Paragraph(escape(DISCLAIMER), styles["Normal"])]
    doc.build(story)
    return out.getvalue()
