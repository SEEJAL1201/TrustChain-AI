import re

try:
    import pymupdf
except ImportError:
    pymupdf = None


def pdf_text(file_bytes):
    if pymupdf is None:
        return ""
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text


def find_income(text):
    m = re.search(
        r"(?:annual\s+|family\s+)*income\s*(?:per\s+annum)?\s*(?:of|is)?\s*[:\-]?\s*(?:₹|rs\.?|inr)?\s*([0-9][0-9,]*)",
        text,
        re.IGNORECASE,
    )
    return int(m.group(1).replace(",", "")) if m else None


def find_marks(text):
    m = re.search(r"(?:percentage|marks)\s*[:\-]?\s*([0-9]{2,3}(?:\.[0-9]+)?)", text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def find_name(text):
    m = re.search(r"name\s*[:\-]\s*([A-Za-z .]+)", text, re.IGNORECASE)
    return m.group(1).strip() if m else None
