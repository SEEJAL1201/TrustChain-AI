from datetime import date, timedelta

import numpy as np
import pandas as pd

from .belief import BeliefState
from .engine import decide
from .outcome import apply_outcome, classify

NAMES = ["Rohan Sharma", "Priya Verma", "Aman Thakur", "Neha Chauhan", "Karan Mehta", "Isha Gupta", "Vikram Singh", "Anjali Rana"]
EVAL_DATE = date(2026, 12, 1)


def abbreviate(name):
    first, last = name.split()[0], name.split()[-1]
    return f"{first[0]}. {last}"


def generate_case(rng, idx):
    name = NAMES[rng.integers(len(NAMES))]
    income = int(rng.integers(150, 700) * 1000)
    marks = round(float(rng.uniform(62, 98)), 1)
    cert_age = int(rng.integers(20, 300))
    case = {
        "case_id": f"SIM-{idx:05d}",
        "evaluation_date": EVAL_DATE.isoformat(),
        "applicant": {"name": name, "declared_income": income, "declared_marks": marks},
        "documents": {
            "income_certificate": {"name": name, "income": income, "issue_date": (EVAL_DATE - timedelta(days=cert_age)).isoformat()},
            "marksheet": {"name": name, "marks": marks},
            "id_proof": {"name": name},
        },
    }
    docs = case["documents"]
    if rng.random() < 0.55:
        docs["bank_statement"] = {"name": name, "monthly_income": income / 12 * float(rng.uniform(0.92, 1.08))}

    noisy = []
    if rng.random() < 0.22:
        docs["income_certificate"]["income"] = int(income * float(rng.uniform(1.12, 1.25)))
        noisy.append("income_certificate")
    if rng.random() < 0.25:
        docs["id_proof"]["name"] = abbreviate(name)
        noisy.append("id_proof")
    if rng.random() < 0.12:
        docs["income_certificate"]["issue_date"] = (EVAL_DATE - timedelta(days=int(rng.integers(370, 600)))).isoformat()
    if rng.random() < 0.08:
        del docs["marksheet"]
        noisy.append("marksheet")

    actual, faulty, kind = "CLEAN", [], "clean"
    if rng.random() < 0.30:
        actual = "PROBLEM"
        r = rng.random()
        if r < 0.28:
            kind, faulty = "misdeclared_income", ["self_declaration"]
            case["applicant"]["declared_income"] = int(docs["income_certificate"]["income"] * float(rng.uniform(0.45, 0.75)))
        elif r < 0.50:
            kind, faulty = "forged_certificate", ["income_certificate"]
            true_income = income
            docs["income_certificate"]["income"] = int(true_income * float(rng.uniform(0.4, 0.65)))
            case["applicant"]["declared_income"] = docs["income_certificate"]["income"]
            if "bank_statement" in docs:
                docs["bank_statement"]["monthly_income"] = true_income / 12
        elif r < 0.75:
            kind, faulty = "inflated_marks", ["self_declaration"]
            case["applicant"]["declared_marks"] = round(min(99.5, marks + float(rng.uniform(8, 20))), 1)
        elif r < 0.90:
            kind, faulty = "identity_mismatch", ["id_proof"]
            other = NAMES[(NAMES.index(name) + 3) % len(NAMES)]
            docs["id_proof"]["name"] = other
        else:
            kind, faulty = "undetectable", []
    truth = {"actual": actual, "faulty_sources": faulty, "kind": kind, "noisy_sources": noisy}
    return case, truth


def run_stream(n=300, seed=7, learn=True, state=None):
    rng = np.random.default_rng(seed)
    state = state or BeliefState()
    rows = []
    for i in range(n):
        case, truth = generate_case(rng, i)
        trace = decide(case, state, EVAL_DATE, trace_id=f"sim{i}")
        risk = trace["uncertainty"]["risk_mean"]
        pred = trace["decision"]["predicted_outcome"]
        result = classify(pred, truth["actual"])
        rows.append(
            {
                "i": i,
                "risk": risk,
                "predicted": pred,
                "actual": truth["actual"],
                "kind": truth["kind"],
                "decision": trace["decision"]["label"],
                "confidence": trace["decision"]["confidence"],
                "interval_width": trace["uncertainty"]["epistemic_width"],
                "result": result,
                "correct": int(pred == truth["actual"]),
                "brier": (risk - (1.0 if truth["actual"] == "PROBLEM" else 0.0)) ** 2,
            }
        )
        if learn:
            trace["outcome"] = {"actual_outcome": truth["actual"]}
            faulty = truth["faulty_sources"] if truth["actual"] == "PROBLEM" else truth["noisy_sources"]
            apply_outcome(state, trace, truth["actual"], faulty if rng.random() < 0.7 else [])
    return pd.DataFrame(rows), state


def compare(n=300, seed=7):
    adaptive, state = run_stream(n, seed, learn=True)
    static, _ = run_stream(n, seed, learn=False)
    adaptive["mode"] = "adaptive"
    static["mode"] = "static"
    return pd.concat([adaptive, static], ignore_index=True), state


def summarize(df, tail=100):
    out = {}
    for mode, g in df.groupby("mode"):
        last = g.tail(tail)
        out[mode] = {
            "accuracy_last": float(last["correct"].mean()),
            "brier_last": float(last["brier"].mean()),
            "accuracy_all": float(g["correct"].mean()),
            "brier_all": float(g["brier"].mean()),
        }
    return out
