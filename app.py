import json
import time
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import seed_demo
from trustchain import TrustChain
from trustchain.config import DB_PATH, POLICY, RULE_PRIORS, SOURCE_PRIORS
from trustchain.extractors import find_income, pdf_text
from trustchain.graph import figure
from trustchain.metrics import expected_calibration_error, history_frame, reliability_table, rolling
from trustchain.presets import presets
from trustchain.simulate import compare, summarize

st.set_page_config(page_title="TrustChain AI", page_icon="🔗", layout="wide")

tc = TrustChain(DB_PATH)

st.sidebar.title("TrustChain AI")
st.sidebar.caption("Self-auditing AI decision engine")
page = st.sidebar.radio("Module", ["Overview", "New Decision", "Outcome Feedback", "Learning Lab", "Audit Ledger"])
st.sidebar.divider()
if st.sidebar.button("Load demo data (80 cases)"):
    with st.spinner("Generating 80 cases with outcomes..."):
        seed_demo.main(80)
    st.session_state["flash"] = "Demo data loaded: 80 decisions, 74 with recorded outcomes, 6 pending. Open Overview or Learning Lab to see it."
    st.session_state.pop("fb", None)
    st.session_state.pop("last_trace", None)
    st.rerun()
if st.sidebar.button("Reset all data"):
    tc.reset()
    st.session_state["flash"] = "All data cleared. The model is back to its priors."
    st.session_state.pop("fb", None)
    st.session_state.pop("last_trace", None)
    st.rerun()
if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

DECISION_COLOR = {"APPROVE": "green", "MANUAL_REVIEW": "orange", "REJECT": "red"}


def show_decision(trace):
    d, u = trace["decision"], trace["uncertainty"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Decision", d["label"])
    c2.metric("Confidence", f"{d['confidence']:.0%}")
    c3.metric("Risk (90% interval)", f"{u['risk_mean']:.2f}", f"{u['risk_interval_90'][0]:.2f} to {u['risk_interval_90'][1]:.2f}", delta_color="off")
    c4.metric("Model state version", trace["model_state_version"])
    st.info(f"Basis: {d['basis']}. " + " ".join(d["notes"]))

    t1, t2, t3, t4, t5 = st.tabs(["Reasoning path", "Evidence and provenance", "Conflicts and policy", "Evidence graph", "Machine-readable trace"])
    with t1:
        for s in trace["reasoning_path"]:
            st.markdown(f"**{s['step']}. {s['type'].replace('_', ' ').title()}** — {s['summary']}")
        if trace["risk_terms"]:
            st.caption("Counterfactual contribution of each finding to risk")
            st.dataframe(pd.DataFrame(trace["risk_terms"]), hide_index=True, width="stretch")
        if u["missing_information"]:
            st.warning("Missing information: " + ", ".join(u["missing_information"]))
    with t2:
        rows = [
            {
                "id": e["id"],
                "claim": e["claim"],
                "value": str(e["value"]),
                "source": e["source"]["type"],
                "document": e["source"]["document"],
                "extraction": e["source"]["extraction_method"],
                "extraction_conf": e["source"]["extraction_confidence"],
            }
            for e in trace["evidence"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        rel = tc.state.means()["sources"]
        st.caption("Current learned source reliability")
        st.dataframe(pd.DataFrame({"source": list(rel), "reliability": [round(v, 3) for v in rel.values()]}), hide_index=True)
    with t3:
        if trace["conflicts"]:
            for c in trace["conflicts"]:
                loc = c.get("localisation", {})
                st.error(f"**{c['rule']}** — {c['description']}  \nEffective strength {c['effective_strength']:.2f}. Most likely faulty source: {loc.get('likely_faulty_source', 'n/a')}")
        else:
            st.success("No conflicting evidence detected")
        for f in trace["other_findings"]:
            st.warning(f"**{f['rule']}** — {f['description']}")
        st.dataframe(
            pd.DataFrame(
                [{"constraint": p["id"], "hard": p["hard"], "status": p["status"], "description": p["description"]} for p in trace["policy"]["constraints"]]
            ),
            hide_index=True,
            width="stretch",
        )
    with t4:
        st.plotly_chart(figure(trace), width="stretch")
    with t5:
        st.download_button("Download trace JSON", json.dumps(trace, indent=2), f"trace_{trace['trace_id']}.json", "application/json")
        st.json(trace, expanded=False)


if page == "Overview":
    st.title("TrustChain AI — Self-Auditing AI Decision Engine")
    st.caption("Evidence → reasoning → uncertainty → conflicts → policy → decision → outcome → learning")
    resolved = tc.resolved()
    df = history_frame(resolved)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Decisions logged", len(tc.ledger.events("DECISION")))
    c2.metric("Outcomes recorded", len(resolved))
    c3.metric("Pending outcomes", len(tc.pending()))
    c4.metric("Accuracy", f"{df['correct'].mean():.0%}" if len(df) else "n/a")
    ver = tc.ledger.verify()
    c5.metric("Ledger integrity", "VALID" if ver["valid"] else "BROKEN")
    st.markdown(
        """
**What makes each decision auditable**

1. **Evidence with provenance** — every fact carries its source document, source type, extraction method and extraction confidence.
2. **Conflict detection with fault localisation** — cross-document checks name the most likely faulty source with a probability.
3. **Calibrated uncertainty** — a Bayesian noisy-OR risk model with Beta-distributed rule precision; the 90% interval comes from Monte Carlo over the learned beliefs, so it narrows as outcomes arrive.
4. **Explicit policy layer** — hard and soft constraints, separate from the statistical risk, both recorded in the trace.
5. **Machine-readable trace** — every decision is validated against a JSON Schema and stored in a SHA-256 hash-chained ledger.
6. **Outcome feedback and error attribution** — when prediction and reality disagree, counterfactual analysis blames a specific rule, source or coverage gap, then updates future confidence.
"""
    )
    st.subheader("Try it")
    st.write("Open **Learning Lab** and run the experiment to see adaptive vs static confidence on the same case stream, or **New Decision** to run a single case end to end.")
    if len(df):
        fig = go.Figure(go.Scatter(x=df["i"], y=rolling(df, "correct"), mode="lines", name="rolling accuracy"))
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), title="Rolling accuracy on recorded outcomes", yaxis=dict(range=[0, 1]))
        st.plotly_chart(fig, width="stretch")

elif page == "New Decision":
    st.title("New Decision")
    mode = st.radio("Input", ["Preset scenario", "Custom case"], horizontal=True)
    case = None
    if mode == "Preset scenario":
        ps = presets()
        choice = st.selectbox("Scenario", list(ps))
        case = json.loads(json.dumps(ps[choice]))
        with st.expander("Case data"):
            st.json(case)
        run = st.button("Evaluate and log decision", type="primary")
    else:
        with st.form("custom"):
            c1, c2, c3 = st.columns(3)
            name = c1.text_input("Applicant name", "Aarav Kapoor")
            d_inc = c2.number_input("Declared annual income", 0, 5_000_000, 400000, 10000)
            d_marks = c3.number_input("Declared marks (%)", 0.0, 100.0, 80.0, 0.5)
            st.markdown("**Documents**")
            a, b = st.columns(2)
            has_cert = a.checkbox("Income certificate", True)
            cert_inc = a.number_input("Certificate income", 0, 5_000_000, 400000, 10000)
            cert_date = a.date_input("Certificate issue date", date(2026, 8, 1))
            cert_name = a.text_input("Name on certificate", "Aarav Kapoor")
            pdf = a.file_uploader("Or upload certificate PDF (extracts income)", type=["pdf"])
            has_marks = b.checkbox("Marksheet", True)
            sheet_marks = b.number_input("Marksheet marks (%)", 0.0, 100.0, 80.0, 0.5)
            sheet_name = b.text_input("Name on marksheet", "Aarav Kapoor")
            has_id = b.checkbox("ID proof", True)
            id_name = b.text_input("Name on ID", "Aarav Kapoor")
            has_bank = st.checkbox("Bank statement", False)
            bank_monthly = st.number_input("Bank-derived monthly income", 0, 500000, 33000, 1000)
            run = st.form_submit_button("Evaluate and log decision", type="primary")
        docs = {}
        method, conf = "manual_entry", 1.0
        if pdf is not None:
            extracted = find_income(pdf_text(pdf.read()))
            if extracted:
                cert_inc, method, conf = extracted, "pdf_regex", 0.7
                st.caption(f"Income extracted from PDF: {extracted:,}")
        if has_cert:
            docs["income_certificate"] = {"name": cert_name, "income": int(cert_inc), "issue_date": cert_date.isoformat(), "extraction_method": method, "extraction_confidence": conf}
        if has_marks:
            docs["marksheet"] = {"name": sheet_name, "marks": float(sheet_marks)}
        if has_id:
            docs["id_proof"] = {"name": id_name}
        if has_bank:
            docs["bank_statement"] = {"name": cert_name, "monthly_income": float(bank_monthly)}
        case = {"case_id": "CUSTOM", "evaluation_date": date.today().isoformat(), "applicant": {"name": name, "declared_income": int(d_inc), "declared_marks": float(d_marks)}, "documents": docs}

    if run and case:
        case["case_id"] = f"{case['case_id']}-{int(time.time()) % 100000}"
        st.session_state["last_trace"] = tc.decide(case)
    if "last_trace" in st.session_state:
        show_decision(st.session_state["last_trace"])
        st.caption("This decision is now in the ledger. Record its real-world outcome in **Outcome Feedback**.")

elif page == "Outcome Feedback":
    st.title("Outcome Feedback and Error Attribution")
    pending = tc.pending()
    if not pending:
        st.info("No pending decisions. Create one in New Decision, or load demo data from the sidebar.")
    else:
        labels = {f"{t['case_id']} — {t['decision']['label']} ({t['decision']['confidence']:.0%})": t["trace_id"] for t in pending}
        pick = st.selectbox("Pending decision", list(labels))
        tid = labels[pick]
        trace = tc.full_trace(tid)
        c1, c2, c3 = st.columns(3)
        c1.metric("Decision", trace["decision"]["label"])
        c2.metric("Predicted outcome", trace["decision"]["predicted_outcome"])
        c3.metric("Risk at decision", f"{trace['uncertainty']['risk_mean']:.2f}")
        for c in trace["conflicts"]:
            st.caption(f"Conflict: {c['description']}")
        actual = st.radio("What actually happened after verification?", ["CLEAN", "PROBLEM"], horizontal=True, help="CLEAN: application was genuine. PROBLEM: a real discrepancy or fraud was confirmed.")
        faulty = st.multiselect("Which sources were actually wrong or noisy? (optional)", list(SOURCE_PRIORS))
        if st.button("Record outcome and update model", type="primary"):
            res = tc.record_outcome(tid, actual, faulty)
            old, new = tc.reevaluate(tid)
            st.session_state["fb"] = {"res": res, "old": old["uncertainty"], "new": new["uncertainty"], "case": trace["case_id"]}
            st.rerun()
    if "fb" in st.session_state:
        fb = st.session_state["fb"]
        att = fb["res"]["attribution"]
        st.subheader(f"Result for {fb['case']}: {att['result'].replace('_', ' ')}")
        (st.success if att["result"].startswith("TRUE") else st.error)(f"Predicted {att['predicted_outcome']}, actual {att['actual_outcome']}")
        if att["causes"]:
            st.markdown("**Error attribution**")
            st.dataframe(pd.DataFrame(att["causes"]), hide_index=True, width="stretch")
        else:
            st.caption("No error to attribute")
        st.markdown("**Belief updates**")
        rows = [{"kind": u["kind"], "component": u["name"] or "leak", "mean before": u["before"]["mean"], "mean after": u["after"]["mean"], "reason": u["reason"]} for u in fb["res"]["updates"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.metric("Risk if re-evaluated now", f"{fb['new']['risk_mean']:.3f}", f"{fb['new']['risk_mean'] - fb['old']['risk_mean']:+.3f}", delta_color="off")
        c2.metric("90% interval width", f"{fb['new']['epistemic_width']:.3f}", f"{fb['new']['epistemic_width'] - fb['old']['epistemic_width']:+.3f}", delta_color="inverse")
    st.divider()
    resolved = tc.resolved()
    if resolved:
        st.subheader("Resolved decisions")
        df = history_frame(resolved)
        st.dataframe(df[["case_id", "decision", "risk", "predicted", "actual", "result", "state_version"]].iloc[::-1], hide_index=True, width="stretch")

elif page == "Learning Lab":
    st.title("Learning Lab")
    means = tc.state.means()
    c1, c2 = st.columns(2)
    names = list(means["rules"])
    fig = go.Figure()
    fig.add_bar(x=names, y=[RULE_PRIORS[n][0] / sum(RULE_PRIORS[n]) for n in names], name="prior", marker_color="#9ca3af")
    fig.add_bar(x=names, y=[means["rules"][n] for n in names], name="learned", marker_color="#3b82f6")
    fig.update_layout(barmode="group", height=340, title="Rule precision: P(problem | rule fires)", margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(range=[0, 1]))
    c1.plotly_chart(fig, width="stretch")
    snames = list(means["sources"])
    fig = go.Figure()
    fig.add_bar(x=snames, y=[SOURCE_PRIORS[n][0] / sum(SOURCE_PRIORS[n]) for n in snames], name="prior", marker_color="#9ca3af")
    fig.add_bar(x=snames, y=[means["sources"][n] for n in snames], name="learned", marker_color="#22c55e")
    fig.update_layout(barmode="group", height=340, title="Source reliability", margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(range=[0, 1]))
    c2.plotly_chart(fig, width="stretch")
    st.caption(f"Model state version {tc.state.version} after {tc.state.n_outcomes} recorded outcomes. Undetected-problem rate (leak): {means['leak']:.3f}")

    df = history_frame(tc.resolved())
    if len(df):
        st.subheader("Calibration on your recorded outcomes")
        rt = reliability_table(df)
        a, b = st.columns([1, 1])
        a.metric("Expected calibration error", f"{expected_calibration_error(df):.3f}")
        a.dataframe(rt, hide_index=True, width="stretch")
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#9ca3af"), name="perfect")
        fig.add_scatter(x=rt["mean_predicted"], y=rt["observed_rate"], mode="lines+markers", name="model")
        fig.update_layout(height=300, xaxis_title="Predicted risk", yaxis_title="Observed problem rate", margin=dict(l=10, r=10, t=10, b=10))
        b.plotly_chart(fig, width="stretch")

    st.subheader("Experiment: adaptive vs static on the same case stream")
    c1, c2, c3 = st.columns(3)
    n = c1.slider("Cases", 100, 800, 400, 50)
    seed = c2.number_input("Seed", 0, 9999, 7)
    if c3.button("Run experiment", type="primary"):
        res, state = compare(int(n), int(seed))
        st.session_state["exp"] = (res, state.means())
    if "exp" in st.session_state:
        res, learned = st.session_state["exp"]
        summ = summarize(res)
        a, s = summ["adaptive"], summ["static"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy (last 100), adaptive", f"{a['accuracy_last']:.0%}", f"{a['accuracy_last'] - s['accuracy_last']:+.0%} vs static")
        m2.metric("Accuracy (last 100), static", f"{s['accuracy_last']:.0%}")
        m3.metric("Brier (last 100), adaptive", f"{a['brier_last']:.3f}", f"{a['brier_last'] - s['brier_last']:+.3f} vs static", delta_color="inverse")
        m4.metric("Brier (last 100), static", f"{s['brier_last']:.3f}")
        for col, title in (("correct", "Rolling accuracy"), ("brier", "Rolling Brier score (lower is better)")):
            fig = go.Figure()
            for mode in ("adaptive", "static"):
                g = res[res["mode"] == mode].reset_index(drop=True)
                fig.add_scatter(x=g["i"], y=rolling(g, col, 40), mode="lines", name=mode)
            fig.update_layout(height=300, title=title, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch")
        g = res[res["mode"] == "adaptive"]
        fig = go.Figure()
        fig.add_scatter(x=g["i"], y=rolling(g.reset_index(drop=True), "interval_width", 40), mode="lines", name="interval width")
        fig.update_layout(height=260, title="Epistemic uncertainty (90% interval width) shrinks as outcomes arrive", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Simulated applicants include benign noise (OCR-like name variants, outdated certificates, missing documents) and real fraud types, including one no rule can see. The static model keeps its priors; the adaptive model learns rule precision, source reliability and its undetected-problem rate from outcomes.")

elif page == "Audit Ledger":
    st.title("Audit Ledger")
    events = tc.ledger.events()
    ver = tc.ledger.verify()
    (st.success if ver["valid"] else st.error)(
        f"Chain valid: {ver['checked']} events verified" if ver["valid"] else f"Chain broken at event {ver['broken_at']}: {ver['reason']}"
    )
    if events:
        st.dataframe(
            pd.DataFrame(
                [{"id": e["id"], "time": e["ts"][:19], "type": e["event_type"], "case": e["case_id"], "trace": e["trace_id"], "prev": e["prev_hash"][:10], "hash": e["hash"][:10]} for e in events]
            ).iloc[::-1],
            hide_index=True,
            width="stretch",
        )
        if st.button("Run tamper test on a copy of the ledger"):
            r = tc.ledger.tamper_test()
            if r["possible"]:
                v = r["verification"]
                st.warning(f"Edited event {r['tampered_event_id']} in a temporary copy. Verification result: valid={v['valid']}, broken at event {v['broken_at']} ({v['reason']}). Your real ledger is untouched.")
        traces = [tc.full_trace(e["trace_id"]) for e in tc.ledger.events("DECISION")]
        st.download_button("Download all traces (JSON)", json.dumps(traces, indent=2), "trustchain_traces.json", "application/json")
    else:
        st.info("The ledger is empty. Load demo data from the sidebar.")
    st.caption("The hash chain makes edits detectable. It does not stop someone with database access from rewriting the whole chain; anchor the latest hash externally for stronger guarantees.")
