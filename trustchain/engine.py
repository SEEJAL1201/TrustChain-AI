import hashlib
import uuid
from datetime import date, datetime, timezone
from difflib import SequenceMatcher

import numpy as np

from .belief import BeliefState
from .config import MC_SAMPLES, POLICY, WEAK_EVIDENCE_WEIGHT

SCHEMA_VERSION = "1.0"


def parse_date(value):
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def name_similarity(a, b):
    return SequenceMatcher(None, a.strip().lower(), b.strip().lower()).ratio()


def build_evidence(case):
    evidence = []

    def add(claim, value, source_type, document, doc=None):
        doc = doc or {}
        evidence.append(
            {
                "id": f"ev{len(evidence) + 1}",
                "claim": claim,
                "value": value,
                "source": {
                    "type": source_type,
                    "document": document,
                    "extraction_method": doc.get("extraction_method", "manual_entry"),
                    "extraction_confidence": float(doc.get("extraction_confidence", 1.0)),
                },
            }
        )

    a = case["applicant"]
    add("income", a["declared_income"], "self_declaration", "application_form")
    add("marks", a["declared_marks"], "self_declaration", "application_form")
    add("name", a["name"], "self_declaration", "application_form")

    docs = case.get("documents", {})
    c = docs.get("income_certificate")
    if c:
        add("income", c["income"], "income_certificate", "income_certificate", c)
        add("name", c["name"], "income_certificate", "income_certificate", c)
        add("certificate_issue_date", str(c["issue_date"]), "income_certificate", "income_certificate", c)
    m = docs.get("marksheet")
    if m:
        add("marks", m["marks"], "marksheet", "marksheet", m)
        add("name", m["name"], "marksheet", "marksheet", m)
    i = docs.get("id_proof")
    if i:
        add("name", i["name"], "id_proof", "id_proof", i)
    b = docs.get("bank_statement")
    if b:
        add("income", round(b["monthly_income"] * 12), "bank_statement", "bank_statement", b)
        add("name", b["name"], "bank_statement", "bank_statement", b)
    return evidence


def _by_claim(evidence, claim):
    return [e for e in evidence if e["claim"] == claim]


def _ext(e):
    return e["source"]["extraction_confidence"]


def detect_findings(evidence, policy, eval_date, rel):
    findings = []

    def add(rule, kind, ev, description, severity, detail):
        findings.append(
            {
                "id": f"f{len(findings) + 1}",
                "rule": rule,
                "kind": kind,
                "evidence_ids": [e["id"] for e in ev],
                "sources": sorted({e["source"]["type"] for e in ev}),
                "description": description,
                "severity": round(float(severity), 4),
                "extraction_factor": round(float(np.prod([_ext(e) for e in ev])) if ev else 1.0, 4),
                "detail": detail,
            }
        )

    def localise(ea, eb):
        ra, rb = rel[ea["source"]["type"]], rel[eb["source"]["type"]]
        pa = (1 - ra) * rb
        pb = ra * (1 - rb)
        z = pa + pb
        return {
            "likely_faulty_source": ea["source"]["type"] if pa >= pb else eb["source"]["type"],
            "p_first_faulty": round(pa / z, 4),
            "first": ea["source"]["type"],
            "second": eb["source"]["type"],
        }

    inc = _by_claim(evidence, "income")
    decl = next(e for e in inc if e["source"]["type"] == "self_declaration")
    cert = next((e for e in inc if e["source"]["type"] == "income_certificate"), None)
    bank = next((e for e in inc if e["source"]["type"] == "bank_statement"), None)

    if cert:
        gap = abs(decl["value"] - cert["value"]) / max(cert["value"], 1)
        if gap > policy["income_tolerance"]:
            sev = min(1.0, max(0.4, 0.4 + 1.5 * (gap - policy["income_tolerance"])))
            add(
                "income_mismatch_major" if gap >= policy["income_major_gap"] else "income_mismatch_minor",
                "conflict",
                [decl, cert],
                f"Declared income {decl['value']:,} differs from certificate income {cert['value']:,} by {gap:.0%}",
                sev,
                {"gap": round(gap, 4), **localise(decl, cert)},
            )
    if cert and bank:
        gap = abs(bank["value"] - cert["value"]) / max(cert["value"], 1)
        if gap > policy["bank_income_tolerance"]:
            sev = min(1.0, max(0.4, 0.4 + 1.5 * (gap - policy["bank_income_tolerance"])))
            add(
                "bank_income_mismatch",
                "conflict",
                [cert, bank],
                f"Certificate income {cert['value']:,} differs from bank-derived income {bank['value']:,} by {gap:.0%}",
                sev,
                {"gap": round(gap, 4), **localise(cert, bank)},
            )

    marks = _by_claim(evidence, "marks")
    mdecl = next(e for e in marks if e["source"]["type"] == "self_declaration")
    msheet = next((e for e in marks if e["source"]["type"] == "marksheet"), None)
    if msheet:
        diff = abs(mdecl["value"] - msheet["value"])
        if diff > policy["marks_tolerance"]:
            sev = min(1.0, max(0.4, 0.4 + diff / 20))
            add(
                "marks_mismatch",
                "conflict",
                [mdecl, msheet],
                f"Declared marks {mdecl['value']} differ from marksheet {msheet['value']} by {diff:.1f} points",
                sev,
                {"gap": round(diff, 4), **localise(mdecl, msheet)},
            )

    names = _by_claim(evidence, "name")
    base = next(e for e in names if e["source"]["type"] == "self_declaration")
    for other in names:
        if other is base:
            continue
        sim = name_similarity(base["value"], other["value"])
        if sim < policy["name_similarity_min"]:
            sev = min(1.0, max(0.4, 1.0 - sim))
            add(
                "name_mismatch_major" if sim < policy["name_major_similarity"] else "name_mismatch_partial",
                "conflict",
                [base, other],
                f"Name '{base['value']}' vs '{other['value']}' on {other['source']['document']} (similarity {sim:.2f})",
                sev,
                {"similarity": round(sim, 4), **localise(base, other)},
            )

    issue = next((e for e in evidence if e["claim"] == "certificate_issue_date"), None)
    if issue:
        age = (eval_date - parse_date(issue["value"])).days
        if age > policy["max_certificate_age_days"]:
            sev = min(1.0, max(0.4, age / 730))
            add(
                "stale_certificate",
                "stale",
                [issue],
                f"Income certificate is {age} days old (limit {policy['max_certificate_age_days']})",
                sev,
                {"age_days": age},
            )

    present = {e["source"]["document"] for e in evidence}
    missing = [d for d in policy["mandatory_documents"] if d not in present]
    if missing:
        add(
            "missing_documents",
            "missing",
            [],
            f"Missing mandatory documents: {', '.join(missing)}",
            min(1.0, 0.4 + 0.3 * len(missing)),
            {"missing": missing},
        )

    for claim in ("income", "marks"):
        items = _by_claim(evidence, claim)
        if not [e for e in items if e["source"]["type"] != "self_declaration"]:
            add(
                f"uncorroborated_{claim}",
                "weak",
                items,
                f"The {claim} claim has no independent supporting document",
                1.0,
                {"claim": claim},
            )
    return findings


def finding_strength(f, params):
    if f["kind"] == "weak":
        rels = [params["sources"][s] for s in f["sources"]]
        return WEAK_EVIDENCE_WEIGHT * (1 - np.max(rels, axis=0)) * f["severity"]
    return params["rules"][f["rule"]] * f["severity"] * f["extraction_factor"]


def risk_from_findings(findings, params, exclude=None, override=None):
    keep = 1 - params["leak"]
    terms = []
    for f in findings:
        if exclude and f["id"] in exclude:
            continue
        s = finding_strength(f, params) if not (override and f["id"] in override) else override[f["id"]]
        terms.append((f["id"], s))
        keep = keep * (1 - s)
    return 1 - keep


def _scalar(x):
    return float(np.mean(x))


def effective_value(evidence, claim, rel):
    items = _by_claim(evidence, claim)
    best = max(items, key=lambda e: rel[e["source"]["type"]] * _ext(e))
    return best


def evaluate_policy(evidence, findings, policy, rel):
    constraints = []
    inc = effective_value(evidence, "income", rel)
    constraints.append(
        {
            "id": "income_cap",
            "description": f"Family income must not exceed {policy['income_cap']:,}",
            "status": "PASS" if inc["value"] <= policy["income_cap"] else "FAIL",
            "hard": True,
            "evidence_ids": [inc["id"]],
            "observed": inc["value"],
            "basis_source": inc["source"]["type"],
        }
    )
    mk = effective_value(evidence, "marks", rel)
    constraints.append(
        {
            "id": "min_marks",
            "description": f"Marks must be at least {policy['min_marks']}",
            "status": "PASS" if mk["value"] >= policy["min_marks"] else "FAIL",
            "hard": True,
            "evidence_ids": [mk["id"]],
            "observed": mk["value"],
            "basis_source": mk["source"]["type"],
        }
    )
    missing = next((f for f in findings if f["rule"] == "missing_documents"), None)
    constraints.append(
        {
            "id": "mandatory_documents",
            "description": "All mandatory documents must be present before auto-approval",
            "status": "FAIL" if missing else "PASS",
            "hard": False,
            "evidence_ids": [],
            "observed": missing["detail"]["missing"] if missing else [],
            "basis_source": None,
        }
    )
    stale = next((f for f in findings if f["rule"] == "stale_certificate"), None)
    constraints.append(
        {
            "id": "certificate_validity",
            "description": f"Income certificate must be at most {policy['max_certificate_age_days']} days old",
            "status": "FAIL" if stale else "PASS",
            "hard": False,
            "evidence_ids": stale["evidence_ids"] if stale else [],
            "observed": stale["detail"]["age_days"] if stale else None,
            "basis_source": "income_certificate" if stale else None,
        }
    )
    return constraints


def missing_information(evidence, findings):
    items = []
    for f in findings:
        if f["rule"] == "missing_documents":
            items += [f"document:{d}" for d in f["detail"]["missing"]]
        if f["kind"] == "weak":
            items.append(f"independent_evidence:{f['detail']['claim']}")
    if not any(e["source"]["type"] == "bank_statement" for e in evidence):
        items.append("optional_document:bank_statement")
    return items


def decide(case, state, eval_date=None, policy=None, trace_id=None, now=None):
    policy = policy or POLICY
    eval_date = parse_date(eval_date) if eval_date else (
        parse_date(case["evaluation_date"]) if case.get("evaluation_date") else date.today()
    )
    mean = state.means()
    rel = mean["sources"]
    evidence = build_evidence(case)
    findings = detect_findings(evidence, policy, eval_date, rel)
    constraints = evaluate_policy(evidence, findings, policy, rel)

    risk_mean = _scalar(risk_from_findings(findings, {"rules": mean["rules"], "sources": rel, "leak": mean["leak"]}))
    seed = int(hashlib.sha256(str(case["case_id"]).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    draws = risk_from_findings(findings, state.sample(rng, MC_SAMPLES))
    lo, hi = float(np.percentile(draws, 5)), float(np.percentile(draws, 95))
    clean_lower = 1 - hi

    terms = []
    for f in findings:
        s = _scalar(finding_strength(f, {"rules": mean["rules"], "sources": rel, "leak": mean["leak"]}))
        terms.append(
            {
                "finding_id": f["id"],
                "rule": f["rule"],
                "strength": round(s, 4),
                "risk_without": round(
                    _scalar(
                        risk_from_findings(
                            findings,
                            {"rules": mean["rules"], "sources": rel, "leak": mean["leak"]},
                            exclude={f["id"]},
                        )
                    ),
                    4,
                ),
            }
        )

    hard_fail = [c for c in constraints if c["hard"] and c["status"] == "FAIL"]
    soft_fail = [c for c in constraints if not c["hard"] and c["status"] == "FAIL"]
    confidence = max(risk_mean, 1 - risk_mean)
    predicted = "PROBLEM" if risk_mean >= policy["outcome_threshold"] else "CLEAN"
    notes = []

    if hard_fail:
        label, basis = "REJECT", "POLICY_HARD_CONSTRAINT"
        notes.append("Hard policy constraint failed: " + ", ".join(c["id"] for c in hard_fail))
    elif risk_mean >= policy["reject_risk_threshold"]:
        label, basis = "REJECT", "RISK_THRESHOLD"
        notes.append(f"Risk {risk_mean:.2f} >= reject threshold {policy['reject_risk_threshold']}")
    elif risk_mean >= policy["review_risk_threshold"]:
        label, basis = "MANUAL_REVIEW", "RISK_THRESHOLD"
        notes.append(f"Risk {risk_mean:.2f} >= review threshold {policy['review_risk_threshold']}")
    elif soft_fail:
        label, basis = "MANUAL_REVIEW", "POLICY_SOFT_CONSTRAINT"
        notes.append("Soft policy constraint failed: " + ", ".join(c["id"] for c in soft_fail))
    elif confidence < policy["auto_approve_min_confidence"] or clean_lower < policy["auto_approve_min_clean_lower_bound"]:
        label, basis = "MANUAL_REVIEW", "LOW_CONFIDENCE"
        notes.append("Confidence or lower credible bound below auto-approve policy")
    else:
        label, basis = "APPROVE", "ALL_CHECKS_PASSED"
        notes.append("No hard or soft policy failures and confidence within auto-approve policy")

    reasoning = [
        {"step": 1, "type": "EVIDENCE_COLLECTION", "summary": f"Collected {len(evidence)} evidence items from {len({e['source']['document'] for e in evidence})} sources", "inputs": [e["id"] for e in evidence]},
    ]
    for f in findings:
        reasoning.append(
            {
                "step": len(reasoning) + 1,
                "type": "CHECK",
                "rule": f["rule"],
                "summary": f["description"],
                "inputs": f["evidence_ids"],
                "result": f["kind"].upper(),
            }
        )
    reasoning.append(
        {
            "step": len(reasoning) + 1,
            "type": "RISK_AGGREGATION",
            "summary": f"Noisy-OR over {len(findings)} findings with learned rule precision gives risk {risk_mean:.3f} (90% interval {lo:.3f}-{hi:.3f})",
            "inputs": [t["finding_id"] for t in terms],
            "result": f"{risk_mean:.4f}",
        }
    )
    reasoning.append(
        {
            "step": len(reasoning) + 1,
            "type": "POLICY_EVALUATION",
            "summary": "; ".join(f"{c['id']}={c['status']}" for c in constraints),
            "inputs": [c["id"] for c in constraints],
            "result": "HARD_FAIL" if hard_fail else ("SOFT_FAIL" if soft_fail else "PASS"),
        }
    )
    reasoning.append(
        {
            "step": len(reasoning) + 1,
            "type": "DECISION",
            "summary": f"{label} ({basis}): " + notes[0],
            "inputs": [],
            "result": label,
        }
    )

    conflicts = [
        {
            "id": f["id"],
            "rule": f["rule"],
            "evidence_ids": f["evidence_ids"],
            "description": f["description"],
            "severity": f["severity"],
            "effective_strength": next(t["strength"] for t in terms if t["finding_id"] == f["id"]),
            "localisation": {k: v for k, v in f["detail"].items() if k in ("likely_faulty_source", "p_first_faulty", "first", "second")},
        }
        for f in findings
        if f["kind"] == "conflict"
    ]
    other_findings = [
        {"id": f["id"], "rule": f["rule"], "kind": f["kind"], "description": f["description"], "severity": f["severity"]}
        for f in findings
        if f["kind"] != "conflict"
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "trace_id": trace_id or uuid.uuid4().hex[:12],
        "case_id": str(case["case_id"]),
        "created_at": (now or datetime.now(timezone.utc)).isoformat(),
        "evaluation_date": eval_date.isoformat(),
        "model_state_version": state.version,
        "evidence": evidence,
        "reasoning_path": reasoning,
        "uncertainty": {
            "risk_mean": round(risk_mean, 4),
            "risk_interval_90": [round(lo, 4), round(hi, 4)],
            "epistemic_width": round(hi - lo, 4),
            "confidence": round(confidence, 4),
            "missing_information": missing_information(evidence, findings),
        },
        "conflicts": conflicts,
        "other_findings": other_findings,
        "risk_terms": terms,
        "policy": {"version": policy["version"], "constraints": constraints},
        "decision": {
            "label": label,
            "basis": basis,
            "predicted_outcome": predicted,
            "confidence": round(confidence, 4),
            "notes": notes,
        },
        "outcome": None,
        "attribution": None,
    }
