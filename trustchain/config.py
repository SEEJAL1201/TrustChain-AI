from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "trustchain.db"
SCHEMA_PATH = ROOT / "schemas" / "decision_trace.schema.json"

POLICY = {
    "version": "scholarship-policy-v1",
    "income_cap": 800000,
    "min_marks": 60.0,
    "mandatory_documents": ["income_certificate", "marksheet", "id_proof"],
    "max_certificate_age_days": 365,
    "income_tolerance": 0.10,
    "income_major_gap": 0.25,
    "name_major_similarity": 0.50,
    "bank_income_tolerance": 0.20,
    "marks_tolerance": 1.0,
    "name_similarity_min": 0.85,
    "auto_approve_min_confidence": 0.80,
    "auto_approve_min_clean_lower_bound": 0.65,
    "review_risk_threshold": 0.30,
    "reject_risk_threshold": 0.65,
    "outcome_threshold": 0.50,
}

SOURCE_PRIORS = {
    "income_certificate": (8, 2),
    "marksheet": (9, 1),
    "id_proof": (9, 1),
    "bank_statement": (6, 4),
    "self_declaration": (4, 4),
}

RULE_PRIORS = {
    "income_mismatch_minor": (2, 2),
    "income_mismatch_major": (2, 2),
    "bank_income_mismatch": (2, 2),
    "marks_mismatch": (2, 2),
    "name_mismatch_partial": (2, 2),
    "name_mismatch_major": (2, 2),
    "stale_certificate": (2, 2),
    "missing_documents": (2, 2),
}

LEAK_PRIOR = (1, 19)
WEAK_EVIDENCE_WEIGHT = 0.20
MC_SAMPLES = 400
