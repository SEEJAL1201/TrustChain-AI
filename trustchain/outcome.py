import numpy as np

from .config import POLICY
from .engine import detect_findings, finding_strength, parse_date, risk_from_findings


def _params(state):
    m = state.means()
    return {"rules": m["rules"], "sources": m["sources"], "leak": m["leak"]}


def classify(predicted, actual):
    if predicted == "PROBLEM" and actual == "PROBLEM":
        return "TRUE_POSITIVE"
    if predicted == "CLEAN" and actual == "CLEAN":
        return "TRUE_NEGATIVE"
    if predicted == "PROBLEM":
        return "FALSE_POSITIVE"
    return "FALSE_NEGATIVE"


def _snapshot(state, kind, name):
    ab = state.component(kind, name)
    return {"a": round(ab[0], 4), "b": round(ab[1], 4), "mean": round(ab[0] / (ab[0] + ab[1]), 4)}


def attribute_error(trace, actual, state, policy=None):
    policy = policy or POLICY
    params = _params(state)
    findings = detect_findings(trace["evidence"], policy, parse_date(trace["evaluation_date"]), params["sources"])
    risk = trace["uncertainty"]["risk_mean"]
    predicted = trace["decision"]["predicted_outcome"]
    result = classify(predicted, actual)
    causes = []
    thr = policy["outcome_threshold"]
    ext_poor = lambda f: f["extraction_factor"] < 1.0

    if result == "FALSE_POSITIVE":
        for f in findings:
            if f["kind"] == "weak":
                continue
            without = float(np.mean(risk_from_findings(findings, params, exclude={f["id"]})))
            blame = max(0.0, risk - without)
            if blame <= 0:
                continue
            decisive = without < thr <= risk
            if ext_poor(f):
                cat, why = "EXTRACTION_ERROR_SUSPECTED", "Evidence came from an imperfect extraction and the conflict was not real"
            elif f["severity"] < 0.6:
                cat, why = "THRESHOLD_TOO_STRICT", "The discrepancy was marginal and benign"
            else:
                cat, why = "RULE_OVER_TRIGGERED", "The rule fired on a discrepancy that was later cleared"
            causes.append(
                {
                    "category": cat,
                    "component": f["rule"],
                    "score": round(blame, 4),
                    "decisive": bool(decisive),
                    "explanation": f"{why}. Removing this finding lowers risk from {risk:.2f} to {without:.2f}",
                }
            )
    elif result == "FALSE_NEGATIVE":
        fired = [f for f in findings if f["kind"] != "weak"]
        if not fired:
            causes.append(
                {
                    "category": "COVERAGE_GAP",
                    "component": "rule_set",
                    "score": 1.0,
                    "decisive": True,
                    "explanation": "No rule detected anything, so the problem was invisible to current checks",
                }
            )
        for f in fired:
            boosted = float(np.mean(risk_from_findings(findings, params, override={f["id"]: f["severity"]})))
            gain = max(0.0, boosted - risk)
            decisive = risk < thr <= boosted
            causes.append(
                {
                    "category": "RULE_UNDERWEIGHTED",
                    "component": f["rule"],
                    "score": round(gain, 4),
                    "decisive": bool(decisive),
                    "explanation": f"Rule fired but its learned precision was only {params['rules'][f['rule']]:.2f}; at full precision risk would be {boosted:.2f}",
                }
            )
        if trace["uncertainty"]["missing_information"]:
            causes.append(
                {
                    "category": "MISSING_EVIDENCE",
                    "component": "evidence_set",
                    "score": 0.5,
                    "decisive": False,
                    "explanation": "Missing: " + ", ".join(trace["uncertainty"]["missing_information"]),
                }
            )
    causes.sort(key=lambda c: (c["decisive"], c["score"]), reverse=True)
    return {
        "result": result,
        "predicted_outcome": predicted,
        "actual_outcome": actual,
        "risk_at_decision": risk,
        "causes": causes,
        "primary_cause": causes[0] if causes else None,
    }


def apply_outcome(state, trace, actual, faulty_sources=None, policy=None):
    policy = policy or POLICY
    faulty_sources = list(faulty_sources or [])
    params = _params(state)
    attribution = attribute_error(trace, actual, state, policy)
    findings = detect_findings(trace["evidence"], policy, parse_date(trace["evaluation_date"]), params["sources"])
    active = [f for f in findings if f["kind"] != "weak"]
    updates = []

    def bump(kind, name, da, db, reason):
        before = _snapshot(state, kind, name)
        ab = state.component(kind, name)
        ab[0] += da
        ab[1] += db
        updates.append({"kind": kind, "name": name, "before": before, "after": _snapshot(state, kind, name), "reason": reason})

    if active:
        strengths = [float(np.mean(finding_strength(f, params))) for f in active]
        total = sum(strengths) or 1.0
        for f, s in zip(active, strengths):
            w = s / total
            if actual == "PROBLEM":
                bump("rule", f["rule"], w, 0.0, "finding co-occurred with confirmed problem")
            else:
                bump("rule", f["rule"], 0.0, w, "finding fired but application was cleared")
    else:
        if actual == "PROBLEM":
            bump("leak", None, 1.0, 0.0, "problem occurred with no rule firing")
        else:
            bump("leak", None, 0.0, 1.0, "no rule fired and application was clean")

    involved = sorted({s for f in active for s in f["sources"]})
    if faulty_sources:
        for s in involved:
            if s in faulty_sources:
                bump("source", s, 0.0, 1.0, "reviewer marked this source as faulty")
            else:
                bump("source", s, 1.0, 0.0, "involved in a conflict but confirmed correct")
        for s in faulty_sources:
            if s not in involved and s in state.sources:
                bump("source", s, 0.0, 1.0, "reviewer marked this source as faulty")
    elif actual == "CLEAN":
        for s in involved:
            bump("source", s, 0.0, 0.5, "conflict involving this source was benign noise")
        if not active:
            present = {e["source"]["type"] for e in trace["evidence"]}
            for s in sorted(present):
                bump("source", s, 0.25, 0.0, "consistent with all other evidence")

    state.version += 1
    state.n_outcomes += 1
    return attribution, updates
