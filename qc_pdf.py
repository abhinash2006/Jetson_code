"""Jetson-side A4 Water Quality QC PDF generator matching the Vyoka Labs format."""

from __future__ import annotations

import base64
import io
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image as PILImage, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "vyoka_logo.png"
REPORTS_DIR = Path(os.getenv("QC_REPORTS_DIR", str(BASE_DIR / "generated_reports")))

BLUE_900 = colors.HexColor("#0D47A1")
GREY_50 = colors.HexColor("#FAFAFA")
GREY_400 = colors.HexColor("#BDBDBD")
GREY_600 = colors.HexColor("#757575")
GREY_700 = colors.HexColor("#616161")


def generate_sample_id(name: str, phone: str, dob: str) -> str:
    """Generate Sample ID matching the existing mobile format: SMP-NAM-1234-DDMMYYYY."""
    clean_name = re.sub(r"\s+", "", name).upper()
    name_part = clean_name[:3] if len(clean_name) >= 3 else clean_name.ljust(3, "X")
    digits = re.sub(r"\D", "", phone)
    phone_part = digits[-4:] if len(digits) >= 4 else digits.ljust(4, "0")
    dob_part = dob.replace("/", "").replace("-", "")
    return f"SMP-{name_part}-{phone_part}-{dob_part}"


def get_remark(parameter: str, raw_value: Any) -> str:
    """Evaluate WHO/UNICEF High/Mid/Low remarks for moving-average sensor values."""
    if raw_value is None:
        return "-"
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return "-"

    if parameter == "TDS":
        if value > 1000:
            return "High"
        if value >= 600:
            return "Mid"
        return "Low"
    if parameter == "EC":
        if value > 2500:
            return "High"
        if value >= 500:
            return "Mid"
        return "Low"
    if parameter == "Salinity":
        # Measurements are in mg/L (1 ppt ~= 1000 mg/L)
        if value > 1000:
            return "High"
        if value >= 500:
            return "Mid"
        return "Low"
    if parameter == "Temperature":
        if value > 35:
            return "High"
        if value >= 30:
            return "Mid"
        return "Low"
    if parameter == "Microplastics":
        if value > 25:
            return "High"
        if value >= 10:
            return "Mid"
        return "Low"
    if parameter == "Turbidity":
        if value > 10:
            return "High"
        if value >= 5:
            return "Mid"
        return "Low"
    return "-"


def _decode_base64_image(raw_b64: Optional[str]) -> Optional[ImageReader]:
    if not raw_b64:
        return None
    try:
        cleaned = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
        raw_bytes = base64.b64decode(cleaned, validate=True)
        img = PILImage.open(io.BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return ImageReader(buf)
    except Exception:
        return None


def _format_val(value: Any, decimals: int = 2) -> str:
    if value is None:
        return "Not Tested"
    if isinstance(value, int):
        return str(value)
    try:
        num = float(value)
        if num.is_integer():
            return str(int(num))
        return f"{num:.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _build_table_rows(session_results: dict[str, dict[str, Any]]) -> list[list[str]]:
    """Build 5-column WHO/UNICEF test result rows from completed moving-average tests."""
    ectds = session_results.get("ectds") or {}
    fluor = session_results.get("fluorescence") or {}
    turb = session_results.get("turbidity") or {}

    candidates = [
        ("TDS (mg/L)", ectds.get("tds"), "0 - 600", "TDS"),
        ("EC (uS/cm)", ectds.get("ec"), "< 500", "EC"),
        ("Salinity (mg/L)", ectds.get("salinity"), "< 500", "Salinity"),
        ("Temperature (C)", ectds.get("temperature"), "20 - 30", "Temperature"),
        ("Microplastics (particles/L)", fluor.get("microplastics"), "0 - 10", "Microplastics"),
        ("Turbidity (NTU)", turb.get("turbidity"), "< 5", "Turbidity"),
    ]

    rows: list[list[str]] = [
        ["Sl.", "Parameter", "Observed (Moving Avg)", "Range (WHO/UNICEF)", "Remarks"]
    ]
    sl = 1
    for label, value, ref_range, remark_key in candidates:
        if value is None:
            continue
        rows.append(
            [
                str(sl),
                label,
                _format_val(value),
                ref_range,
                get_remark(remark_key, value),
            ]
        )
        sl += 1

    if sl == 1:
        rows.append(["1", "No completed tests", "-", "-", "-"])
    return rows


def generate_qc_pdf(
    *,
    name: str,
    phone: str,
    dob: str,
    gps_location: str,
    session_results: dict[str, dict[str, Any]],
    photo_base64: Optional[str] = None,
    signature_base64: Optional[str] = None,
) -> tuple[bytes, str, str]:
    """Render the Vyoka Labs A4 QC PDF on Jetson, save to disk, and return (bytes, path, sample_id)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sample_id = generate_sample_id(name, phone, dob)
    timestamp_slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = REPORTS_DIR / f"{sample_id}_{timestamp_slug}.pdf"

    page_w, page_h = A4
    margin = 32.0
    content_w = page_w - 2 * margin

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    c.setTitle(f"Water Quality Test Report - {sample_id}")

    # 1. Header with Vyoka Labs branding & logo
    y_top = page_h - margin
    c.setFillColor(BLUE_900)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(margin, y_top - 18, "Vyoka Labs Private Limited")
    c.setFillColor(GREY_700)
    c.setFont("Helvetica", 11)
    c.drawString(margin, y_top - 34, "Water Quality Testing Laboratory")

    if LOGO_PATH.exists():
        c.drawImage(
            str(LOGO_PATH),
            page_w - margin - 115,
            y_top - 42,
            width=115,
            height=42,
            preserveAspectRatio=True,
            mask="auto",
        )

    divider_y = y_top - 52
    c.setStrokeColor(BLUE_900)
    c.setLineWidth(2)
    c.line(margin, divider_y, page_w - margin, divider_y)

    # 2. Report Title
    title_y = divider_y - 24
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 15)
    title_text = "WATER QUALITY TEST REPORT"
    c.drawCentredString(page_w / 2, title_y, title_text)
    title_w = c.stringWidth(title_text, "Helvetica-Bold", 15)
    c.setStrokeColor(colors.black)
    c.setLineWidth(1)
    c.line((page_w - title_w) / 2, title_y - 3, (page_w + title_w) / 2, title_y - 3)

    # 3. User Information Box
    box_h = 126
    box_top = title_y - 20
    box_bottom = box_top - box_h
    c.setFillColor(GREY_50)
    c.setStrokeColor(GREY_400)
    c.setLineWidth(1)
    c.rect(margin, box_bottom, content_w, box_h, stroke=1, fill=1)

    photo_x = margin + 14
    photo_y = box_bottom + 13
    photo_w = 80
    photo_h = 100
    c.setFillColor(colors.white)
    c.setStrokeColor(GREY_600)
    c.rect(photo_x, photo_y, photo_w, photo_h, stroke=1, fill=1)
    photo_reader = _decode_base64_image(photo_base64)
    if photo_reader is not None:
        c.drawImage(
            photo_reader,
            photo_x + 1,
            photo_y + 1,
            width=photo_w - 2,
            height=photo_h - 2,
            preserveAspectRatio=True,
            anchor="c",
            mask="auto",
        )
    else:
        c.setFillColor(GREY_700)
        c.setFont("Helvetica", 9)
        c.drawCentredString(photo_x + photo_w / 2, photo_y + photo_h / 2, "No Photo")

    info_x = photo_x + photo_w + 18
    c.setFillColor(BLUE_900)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(info_x, box_top - 22, "User Information")

    details = [
        ("Sample ID:", sample_id, True),
        ("Name:", name, False),
        ("Mobile No:", f"+91 {phone}", False),
        ("DOB:", dob, False),
        ("GPS Location:", gps_location, False),
    ]
    row_y = box_top - 42
    for label, val, highlight in details:
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 10.5)
        c.drawString(info_x, row_y, label)
        c.setFillColor(BLUE_900 if highlight else colors.black)
        c.setFont("Helvetica-Bold" if highlight else "Helvetica", 10.5)
        c.drawString(info_x + 88, row_y, str(val)[:58])
        row_y -= 17

    # 4. Test Results Table
    section_y = box_bottom - 26
    c.setFillColor(BLUE_900)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(margin, section_y, "Test Results & WHO/UNICEF Standards (20s Moving Average)")

    table_rows = _build_table_rows(session_results)
    col_widths = [32, 165, 115, 125, content_w - (32 + 165 + 115 + 125)]
    table = Table(table_rows, colWidths=col_widths, rowHeights=26)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BLUE_900),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 10),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 10),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("ALIGN", (1, 1), (1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.75, GREY_400),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    _, table_h = table.wrapOn(c, content_w, page_h)
    table.drawOn(c, margin, section_y - 12 - table_h)

    # 5. Signature Area & QC Footer
    sig_reader = _decode_base64_image(signature_base64)
    sig_line_y = margin + 42
    sig_center_x = page_w - margin - 75
    if sig_reader is not None:
        c.drawImage(
            sig_reader,
            sig_center_x - 60,
            sig_line_y + 4,
            width=120,
            height=55,
            preserveAspectRatio=True,
            mask="auto",
        )
    c.setStrokeColor(colors.black)
    c.setLineWidth(1)
    c.line(sig_center_x - 75, sig_line_y, sig_center_x + 75, sig_line_y)
    c.setFillColor(colors.black)
    c.setFont("Helvetica", 11)
    c.drawCentredString(sig_center_x, sig_line_y - 14, "Authorized Signature")
    c.setFillColor(GREY_700)
    c.setFont("Helvetica", 9.5)
    c.drawCentredString(sig_center_x, sig_line_y - 27, "Vyoka Labs Pvt. Ltd.")

    c.setFillColor(GREY_700)
    c.setFont("Helvetica", 8.5)
    c.drawString(
        margin,
        margin + 15,
        f"Generated on Jetson Edge QC | UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
    )

    c.showPage()
    c.save()

    pdf_bytes = buffer.getvalue()
    out_path.write_bytes(pdf_bytes)
    return pdf_bytes, str(out_path), sample_id
