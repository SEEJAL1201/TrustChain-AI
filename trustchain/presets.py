from datetime import date, timedelta

BASE_DATE = date(2026, 12, 1)


def _base(case_id, name="Aarav Kapoor", income=420000, marks=84.0, cert_days=90, bank=True):
    docs = {
        "income_certificate": {"name": name, "income": income, "issue_date": (BASE_DATE - timedelta(days=cert_days)).isoformat()},
        "marksheet": {"name": name, "marks": marks},
        "id_proof": {"name": name},
    }
    if bank:
        docs["bank_statement"] = {"name": name, "monthly_income": round(income / 12)}
    return {
        "case_id": case_id,
        "evaluation_date": BASE_DATE.isoformat(),
        "applicant": {"name": name, "declared_income": income, "declared_marks": marks},
        "documents": docs,
    }


def presets(suffix="001"):
    clean = _base(f"CLEAN-{suffix}")
    income = _base(f"INCOME-{suffix}")
    income["applicant"]["declared_income"] = 230000
    marks = _base(f"MARKS-{suffix}")
    marks["applicant"]["declared_marks"] = 96.0
    ident = _base(f"IDENT-{suffix}", name="Meera Joshi")
    ident["documents"]["id_proof"]["name"] = "Sunita Rao"
    missing = _base(f"MISSING-{suffix}", bank=False)
    del missing["documents"]["marksheet"]
    forged = _base(f"FORGED-{suffix}", income=460000)
    forged["documents"]["income_certificate"]["income"] = 220000
    forged["applicant"]["declared_income"] = 220000
    ineligible = _base(f"INELIGIBLE-{suffix}", income=950000)
    pdfish = _base(f"OCR-{suffix}")
    pdfish["documents"]["income_certificate"]["extraction_method"] = "pdf_regex"
    pdfish["documents"]["income_certificate"]["extraction_confidence"] = 0.7
    pdfish["documents"]["income_certificate"]["income"] = 340000
    return {
        "Clean application": clean,
        "Income misdeclared": income,
        "Inflated marks": marks,
        "Identity mismatch": ident,
        "Missing marksheet": missing,
        "Forged certificate (bank reveals it)": forged,
        "Ineligible by policy (income cap)": ineligible,
        "Low-confidence OCR extraction": pdfish,
    }
