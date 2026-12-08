# TrustChain AI: Self-Auditing AI Decision Engine

An AI decision system that explains, audits and improves its own decisions. Domain: scholarship application verification.

**Track:** AI | **Project ID:** SNH - 7BNP469H | **Author:** Seejal

**Links:** [Demo video](https://youtu.be/Ce384SBLm7U) | [Presentation](https://docs.google.com/presentation/d/1qvlmdHOIQwHLK3t1sENMtKFAIU9RAxM2/edit?usp=drive_link&ouid=108320369070353392302&rtpof=true&sd=true)

Every decision produces a complete audit trail:

Evidence → reasoning path → uncertainty → conflicting evidence → policy constraints → decision → post-decision outcome → learning

## Why this matters

AI systems can output "APPROVE", but they rarely show which evidence they used, where it came from, what conflicts with it, or how sure they are. They also never compare their predictions with what actually happened, so their confidence never improves. TrustChain AI addresses all three.

## Results

Simulated applicants with known ground truth, 400 cases per run, measured on the last 150 cases. Ranges are across three random seeds.

| Version | Accuracy | Brier score (lower is better) |
|---|---|---|
| Adaptive (learns from outcomes) | about 89 to 94% | about 0.07 to 0.10 |
| Static (frozen starting beliefs) | about 79 to 83% | about 0.15 |

The simulation includes benign noise (name variants, outdated certificates, missing documents) and one fraud type that no rule can detect. It shows that the learning mechanism works, not that the system is ready for real deployment. See Limitations.

## Run (Windows, VS Code terminal)

Requires Python 3.10 or newer.

```
git clone https://github.com/SEEJAL1201/TrustChain-AI.git
cd TrustChain-AI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

macOS / Linux: replace the activate line with `source venv/bin/activate`.

Run the tests: `python -m pytest -q`

A seeded database is included, so the dashboard is populated on first launch. To rebuild the demo data (80 simulated decisions, 74 with recorded outcomes), run `python seed_demo.py` or click **Load demo data** in the app sidebar.

## Requirement coverage

| Requirement | Where |
|---|---|
| Identify evidence used | `engine.build_evidence`: every fact is an evidence item with an id |
| Track source provenance | document, source type, extraction method and extraction confidence on each item |
| Detect conflicting evidence | six cross-document rules, each naming the most likely faulty source with a probability |
| Estimate confidence | Bayesian noisy-OR risk; Beta posteriors per rule, source and undetected-problem rate; 90% interval by Monte Carlo |
| Identify missing information | missing documents, uncorroborated claims, absent optional documents |
| Machine-readable decision trace | `schemas/decision_trace.schema.json`, validated on every decision |
| Compare predicted vs actual outcome | `outcome.classify`: true/false positive and negative |
| Update future decision confidence | Beta updates of rule precision, source reliability and undetected-problem rate after each outcome |
| Error attribution | `outcome.attribute_error`: counterfactual blame (rule over-triggered, threshold too strict, extraction error, rule underweighted, coverage gap, missing evidence) |
| Evidence graph | `graph.py`: interactive Plotly graph from documents to decision to outcome |
| Audit trail | SHA-256 hash-chained SQLite ledger with a tamper test |

## How the engine decides

1. Build evidence items from the application and its documents.
2. Run checks to produce findings (conflict, stale, missing, weak).
3. Risk is a noisy-OR over findings, each weighted by learned rule precision, severity and extraction confidence, plus a learned rate for problems no rule sees.
4. Evaluate policy separately. Hard constraints (income cap, minimum marks) can reject. Soft constraints (missing or stale documents) force manual review. Low confidence blocks auto-approval.
5. Log the schema-validated trace to the ledger.
6. When the real outcome arrives, attribute any error, update beliefs, and the next decision uses the updated confidence.

## Project structure

```
app.py                       Streamlit app (five pages)
seed_demo.py                 Rebuilds the demo database
requirements.txt
data/trustchain.db           Seeded demo database
schemas/
  decision_trace.schema.json Decision trace schema
trustchain/
  engine.py                  Evidence, checks, risk, policy, decision
  belief.py                  Beta-distributed beliefs and sampling
  outcome.py                 Outcome comparison, error attribution, learning
  ledger.py                  Hash-chained audit ledger
  service.py                 Orchestration and persistence
  simulate.py                Simulator and adaptive vs static experiment
  metrics.py                 Calibration and rolling metrics
  graph.py                   Evidence graph
  extractors.py              PDF text extraction
  presets.py                 Demo scenarios
  config.py                  Policy and prior settings
tests/test_trustchain.py     Test suite
```

## Demo walkthrough

The app has five pages:

1. **Overview**: counts, ledger status and the rolling accuracy chart.
2. **New Decision**: run a preset or custom case and inspect the reasoning path, evidence and provenance, conflicts, policy checks, evidence graph and JSON trace.
3. **Outcome Feedback**: record what actually happened for a pending decision, then see the error attribution, the belief updates and the re-evaluated risk.
4. **Learning Lab**: learned rule precision and source reliability, calibration on recorded outcomes, and the adaptive vs static experiment.
5. **Audit Ledger**: verify the hash chain and run a tamper test on a copy of the ledger.

## Limitations

- Evaluation uses a simulator with known ground truth. No real applicant data was used.
- Rule thresholds are hand-set. Only rule precision, source reliability and the undetected-problem rate are learned.
- Hash chaining makes edits detectable, but someone with full database access could rewrite the whole chain. Anchoring the latest hash externally would fix that.
- PDF extraction is regex-based and works on text PDFs only (no OCR).
- The system uses no language model in the decision path by design, so the audit trail stays deterministic and replayable.

## Tech stack

Python, NumPy, pandas, SQLite, JSON Schema, NetworkX, Plotly, Streamlit, PyMuPDF, pytest.
