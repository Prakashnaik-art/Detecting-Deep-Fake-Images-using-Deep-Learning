from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.utils import ImageReader

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
)


# ============================================================
# REPORT COLORS
# ============================================================

NAVY = colors.HexColor("#102536")
TEAL = colors.HexColor("#087F8C")
GREEN = colors.HexColor("#166534")
RED = colors.HexColor("#991B1B")
GRAY = colors.HexColor("#64748B")
LIGHT = colors.HexColor("#F1F5F9")


# ============================================================
# RESIZE IMAGE FOR PDF
# ============================================================

def prepare_image(image_path, max_width=225, max_height=180):

    if not image_path or not Path(image_path).is_file():
        return Paragraph(
            "Image not available",
            getSampleStyleSheet()["Normal"]
        )

    reader = ImageReader(str(image_path))
    width, height = reader.getSize()

    scale = min(
        max_width / width,
        max_height / height
    )

    return Image(
        str(image_path),
        width=width * scale,
        height=height * scale
    )


# ============================================================
# GENERATE PDF REPORT
# ============================================================

def generate_report(
    image_path,
    prediction,
    heatmap_path=None
):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=35,
        bottomMargin=35,
        title="DeepGuard Image Analysis Report",
        author="DeepGuard"
    )

    styles = getSampleStyleSheet()
    elements = []

    report_id = "DG-" + uuid4().hex[:8].upper()

    report_date = datetime.now(
        timezone.utc
    ).strftime("%d %B %Y, %H:%M UTC")

    # --------------------------------------------------------
    # REPORT HEADER
    # --------------------------------------------------------

    styles["Title"].textColor = NAVY
    styles["Heading2"].textColor = TEAL

    elements.append(
        Paragraph("DeepGuard", styles["Title"])
    )

    elements.append(
        Paragraph(
            "Deepfake Image Detection - Analysis Report",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            f"Report ID: {report_id}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Generated: {report_date}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    # --------------------------------------------------------
    # ORIGINAL IMAGE AND HEATMAP
    # --------------------------------------------------------

    elements.append(
        Paragraph(
            "Image Analysis",
            styles["Heading2"]
        )
    )

    image_table = Table(
        [
            [
                "Original Image",
                "Grad-CAM Heatmap"
            ],
            [
                prepare_image(image_path),
                prepare_image(heatmap_path)
            ]
        ],
        colWidths=[250, 250]
    )

    image_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 1), (-1, -1), LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.5, GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))

    elements.append(image_table)

    elements.append(Spacer(1, 8))

    elements.append(
        Paragraph(
            "When available, the Grad-CAM heatmap shows "
            "regions influencing the local EfficientNet-B0 "
            "model. It does not identify confirmed "
            "manipulated regions.",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    # --------------------------------------------------------
    # PREDICTION RESULT
    # --------------------------------------------------------

    status = str(prediction).strip().upper()

    if status in ("REAL", "AUTHENTIC"):
        status = "AUTHENTIC"
        result_color = GREEN

    elif status in ("FAKE", "MANIPULATED", "ARTIFICIAL"):
        status = "MANIPULATED"
        result_color = RED

    else:
        result_color = GRAY

    elements.append(
        Paragraph(
            "Image Classification Result",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            f'<font color="{result_color.hexval()}">'
            f'<b>{escape(status)}</b></font>',
            styles["Title"]
        )
    )

    elements.append(
        Paragraph(
            f"DeepGuard analysis result: {escape(status)}.",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    # --------------------------------------------------------
    # TRAINED MODEL PERFORMANCE
    # --------------------------------------------------------

    elements.append(
        Paragraph(
            "EfficientNet-B0 Model Performance",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            "The following metrics describe the trained "
            "local model's test-set evaluation.",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 8))

    metrics = [
        ["Metric", "Performance"],
        ["Accuracy", "91.29%"],
        ["Precision", "92.27%"],
        ["Recall", "92.72%"],
        ["F1 Score", "92.49%"]
    ]

    metrics_table = Table(
        metrics,
        colWidths=[250, 250]
    )

    metrics_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))

    elements.append(metrics_table)

    elements.append(Spacer(1, 15))

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    elements.append(
        Paragraph(
            "Confusion Matrix",
            styles["Heading2"]
        )
    )

    matrix = [
        ["Actual / Predicted", "AUTHENTIC", "MANIPULATED"],
        ["AUTHENTIC", "134", "16"],
        ["MANIPULATED", "15", "191"]
    ]

    matrix_table = Table(
        matrix,
        colWidths=[180, 160, 160]
    )

    matrix_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BACKGROUND", (1, 1), (1, 1),
         colors.HexColor("#DCFCE7")),
        ("BACKGROUND", (2, 2), (2, 2),
         colors.HexColor("#DCFCE7")),
        ("BACKGROUND", (2, 1), (2, 1),
         colors.HexColor("#FEE2E2")),
        ("BACKGROUND", (1, 2), (1, 2),
         colors.HexColor("#FEE2E2")),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))

    elements.append(matrix_table)

    elements.append(Spacer(1, 10))

    elements.append(
        Paragraph(
            "Test dataset: 356 images | Best checkpoint: Epoch 5",
            styles["Normal"]
        )
    )

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Generated by DeepGuard - "
            "Deep Learning Based Image Authentication",
            styles["Italic"]
        )
    )

    # --------------------------------------------------------
    # BUILD PDF
    # --------------------------------------------------------

    document.build(elements)

    buffer.seek(0)

    return buffer