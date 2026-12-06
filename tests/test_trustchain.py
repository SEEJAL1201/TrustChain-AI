import sqlite3

import pytest

from trustchain import TrustChain
from trustchain.belief import BeliefState
from trustchain.engine import decide
from trustchain.presets import presets
from trustchain.service import validate_trace
from trustchain.simulate import compare, summarize


@pytest.fixture
def tc(tmp_path):
    return TrustChain(tmp_path / "t.db")


def test_clean_case_is_approved(tc):
    t = tc.decide(presets()["Clean application"])
    assert t["decision"]["label"] == "APPROVE"
    assert t["conflicts"] == []


def test_conflict_is_detected_and_localised(tc):
    t = tc.decide(presets()["Inflated marks"])
    rules = [c["rule"] for c in t["conflicts"]]
    assert "marks_mismatch" in rules
    assert t["decision"]["label"] != "APPROVE"


def test_policy_hard_constraint_rejects(tc):
    t = tc.decide(presets()["Ineligible by policy (income cap)"])
    assert t["decision"]["label"] == "REJECT"
    assert t["decision"]["basis"] == "POLICY_HARD_CONSTRAINT"


def test_missing_documents_force_review(tc):
    t = tc.decide(presets()["Missing marksheet"])
    assert t["decision"]["label"] == "MANUAL_REVIEW"
    assert any("marksheet" in m for m in t["uncertainty"]["missing_information"])


def test_trace_matches_schema(tc):
    for case in presets().values():
        validate_trace(tc.decide(case))


def test_outcome_updates_beliefs_and_attributes_error(tc):
    t = tc.decide(presets()["Inflated marks"])
    before = tc.state.rule_mean("marks_mismatch")
    res = tc.record_outcome(t["trace_id"], "PROBLEM", ["self_declaration"])
    assert tc.state.rule_mean("marks_mismatch") > before
    assert res["attribution"]["result"] in {"TRUE_POSITIVE", "FALSE_NEGATIVE"}
    assert tc.state.version == 1


def test_outcome_cannot_be_recorded_twice(tc):
    t = tc.decide(presets()["Clean application"])
    tc.record_outcome(t["trace_id"], "CLEAN")
    with pytest.raises(ValueError):
        tc.record_outcome(t["trace_id"], "CLEAN")


def test_ledger_detects_tampering(tc):
    for case in list(presets().values())[:3]:
        tc.decide(case)
    assert tc.ledger.verify()["valid"]
    conn = sqlite3.connect(tc.ledger.path)
    conn.execute("UPDATE events SET payload = replace(payload, 'APPROVE', 'REJECT') WHERE id = 1")
    conn.commit()
    conn.close()
    assert not tc.ledger.verify()["valid"]


def test_state_persists_across_restarts(tmp_path):
    a = TrustChain(tmp_path / "p.db")
    t = a.decide(presets()["Inflated marks"])
    a.record_outcome(t["trace_id"], "PROBLEM")
    b = TrustChain(tmp_path / "p.db")
    assert b.state.version == 1


def test_learning_beats_static_baseline():
    df, _ = compare(400, 7)
    s = summarize(df, 150)
    assert s["adaptive"]["brier_last"] < s["static"]["brier_last"]
    assert s["adaptive"]["accuracy_last"] > s["static"]["accuracy_last"]


def test_decisions_are_deterministic():
    case = presets()["Identity mismatch"]
    a = decide(case, BeliefState(), trace_id="x", now=None)
    b = decide(case, BeliefState(), trace_id="x", now=None)
    assert a["uncertainty"] == b["uncertainty"]


def test_reset_clears_without_deleting_file(tc):
    tc.decide(presets()["Clean application"])
    tc.reset()
    assert tc.ledger.path.exists()
    assert tc.ledger.events() == []
    assert tc.state.version == 0
