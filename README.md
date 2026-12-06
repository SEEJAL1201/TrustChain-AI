# TrustChain AI: Self-Auditing AI Decision Engine

An AI decision system that explains, audits and improves its own decisions. Domain: scholarship application verification.

Every decision produces a complete audit trail:

Evidence → reasoning path → uncertainty → conflicting evidence → policy constraints → decision → post-decision outcome → learning

## Run (Windows, VS Code terminal)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python seed_demo.py
streamlit run app.py
```

macOS / Linux: replace the activate line with `source venv/bin/activate`.

Run the tests: `python -m pytest -q`

`seed_demo.py` is optional (a seeded database is already included). It rebuilds 80 simulated decisions with outcomes so the dashboard is populated. You can also use **Load demo data** in the app sidebar.

## Requirement coverage

| Requirement | Where |
|---|---|
| Identify evidence used | `engine.build_evidence`: every fact is an evidence item with an id |
| Track source provenance | document, source type, extraction method and extraction confidence on each item |
| Detect conflicting evidence | six cross-document rules, each naming the most likely faulty source with a probability |
| Estimate confidence | Bayesian noisy-OR risk; Beta posteriors per rule, source and undetected-problem rate; 90% interval by Monte Carlo |
| Identify missing information | missing documents, uncorroborated claims, absent optional documents |
| Machine-readable decision trace | `schemas/decision_trace.schema.json`, validated on every decision |
| Compare predicted vs actual outcome | `outcome.classify`: TP, TN, FP, FN |
| Update future decision confidence | Beta updates of rule precision, source reliability and leak after each outcome |
| Error attribution | `outcome.attribute_error`: counterfactual blame (rule over-triggered, threshold too strict, extraction error, rule underweighted, coverage gap, missing evidence) |
| Evidence graph | `graph.py`, interactive Plotly graph from documents to decision to outcome |
| Audit trail | SHA-256 hash-chained SQLite ledger with tamper test |

## How the engine decides

1. Build evidence items from the application and documents.
2. Run checks to produce findings (conflict, stale, missing, weak).
3. Risk = noisy-OR over findings, each weighted by learned rule precision × severity × extraction confidence, plus a learned leak for problems no rule sees.
4. Evaluate policy separately: hard constraints (income cap, minimum marks) can reject; soft constraints (missing or stale documents) force manual review; low confidence blocks auto-approval.
5. Log the validated trace to the ledger.
6. When the real outcome arrives, attribute any error, update beliefs, and the next decision uses the updated confidence.

## Demo script (3 minutes)

1. **Overview**: state the problem, then show the six pillars.
2. **New Decision** → "Income misdeclared": walk through reasoning path, conflict with faulty-source probability, policy table, evidence graph, JSON trace.
3. **Outcome Feedback**: record the real outcome, show error attribution and the belief updates, and show risk and interval changing on re-evaluation.
4. **Learning Lab** → Run experiment: adaptive vs static accuracy and Brier score, and the shrinking uncertainty interval.
5. **Audit Ledger**: verify the chain, then run the tamper test.

## Honest limitations (say these before the judges ask)

- Evaluation uses a simulator with known ground truth; no real applicant data was used.
- Rule thresholds are hand-set; only their precision, source reliability and leak are learned.
- Hash chaining makes edits detectable, but someone with full database access could rewrite the whole chain. Anchoring the head hash externally would fix that.
- PDF extraction is regex-based and works on text PDFs only (no OCR).
