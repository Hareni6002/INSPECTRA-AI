from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from xml.sax.saxutils import escape

try:
    from .detection_validation import validate_candidates
except ImportError:  # pragma: no cover
    from services.detection_validation import validate_candidates


def generate_report(path, inspection, image_path):
    doc = SimpleDocTemplate(path, pagesize=A4, rightMargin=45, leftMargin=45, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    story = [Paragraph("INSPECTRA AI", styles["Title"]), Paragraph("AI-Based Building Defect Inspection Report", styles["Heading2"]), Spacer(1, 12)]
    detections = inspection.get("detections", [])
    try:
        from PIL import Image as PILImage
        with PILImage.open(image_path) as source_image:
            image_width, image_height = source_image.size
        accepted_detections, rejected_detections = validate_candidates(detections, image_width, image_height)
    except Exception:
        accepted_detections, rejected_detections = detections, []
    # An old annotated asset can contain a candidate that is rejected by the
    # current evidence gate. Never reuse that overlay in a new PDF.
    display_image = inspection.get("annotated_image_path") if accepted_detections else image_path
    if Path(display_image).is_file():
        image = Image(display_image)
        image._restrictSize(6.5 * inch, 3.6 * inch)
        story.extend([image, Spacer(1, 12)])
    rows = [["Inspection ID", inspection["inspection_id"]], ["Date and time", inspection["inspection_timestamp"]], ["Predicted defect", inspection["predicted_defect"]], ["Confidence", f'{inspection["confidence"]:.2f}%'], ["Preliminary severity", inspection["preliminary_severity"]], ["Severity basis", "Pixel-area screening only; not calibrated or engineering-grade"]]
    detections = accepted_detections
    if detections:
        summary = ", ".join(f'{name}: {count}' for name, count in sorted({item["class_name"]: sum(d["class_name"] == item["class_name"] for d in detections) for item in detections}.items()))
        rows.append(["Detected defects", summary])
        details = "; ".join(f'{item.get("class_name", "unknown")} [{item.get("native_class_name", item.get("class_name", "unknown"))}] from {item.get("model_source", "detector")} at {float(item.get("confidence", 0)):.2f}%' for item in detections)
        rows.append(["Prediction details", details])
        measurements = "; ".join(
            f'{item.get("class_name", "unknown")}: box {item.get("measurement", {}).get("box_width_pixels", "n/a")} x {item.get("measurement", {}).get("box_height_pixels", "n/a")} px, '
            f'box area {item.get("measurement", {}).get("box_area_pixels", "n/a")} px^2, '
            f'mask area {item.get("measurement", {}).get("mask_area_pixels", "n/a")} px^2, '
            f'affected {item.get("measurement", {}).get("affected_area_percent", "n/a")}% image, '
            f'preliminary {item.get("preliminary_severity", "n/a")}'
            for item in detections
        )
        rows.append(["Pixel measurements", measurements])
        recommendations = "; ".join(sorted({item.get("recommendation") for item in detections if item.get("recommendation")}))
        if recommendations:
            rows.append(["Recommendations", recommendations])
    else:
        rows.append(["Detected defects", "No validated object-detector boxes available"])
        if rejected_detections:
            rows.append(["Manual review", f"{len(rejected_detections)} unvalidated detector candidate(s) omitted from this report"])
    label_style = ParagraphStyle("ReportLabel", parent=styles["BodyText"], fontSize=7.6, leading=9.2)
    value_style = ParagraphStyle("ReportValue", parent=styles["BodyText"], fontSize=7.6, leading=9.2)
    wrapped_rows = [[Paragraph(escape(str(label)), label_style), Paragraph(escape(str(value)), value_style)] for label, value in rows]
    table = Table(wrapped_rows, colWidths=[1.7 * inch, 4.6 * inch], repeatRows=0)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8F0F7")), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("PADDING", (0, 0), (-1, -1), 6)]))
    story.extend([table, Spacer(1, 18), Paragraph("Limitations and engineering disclaimer", styles["Heading3"]), Paragraph("All severity labels and measurements are preliminary image-space screening outputs. Pixel measurements are not millimetres and cannot establish crack width, depth, damage extent, structural safety, remaining building life, or compliance. No calibration or verified ground-truth annotations are available. A qualified civil or structural engineer must inspect the site before decisions or remedial work.", styles["BodyText"])])
    doc.build(story)
