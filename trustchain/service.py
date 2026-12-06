import copy
import json
from datetime import datetime, timezone

import jsonschema

from .belief import BeliefState
from .config import DB_PATH, POLICY, SCHEMA_PATH
from .engine import decide
from .ledger import Ledger
from .outcome import apply_outcome

with open(SCHEMA_PATH, encoding="utf-8") as fh:
    TRACE_SCHEMA = json.load(fh)


def validate_trace(trace):
    jsonschema.validate(trace, TRACE_SCHEMA)
    return True


class TrustChain:
    def __init__(self, db_path=DB_PATH):
        self.ledger = Ledger(db_path)
        saved = self.ledger.load_state()
        self.state = BeliefState.from_dict(saved) if saved else BeliefState()
        if not saved:
            self.ledger.save_state(self.state.to_dict())

    def preview(self, case, eval_date=None):
        return decide(case, self.state, eval_date)

    def decide(self, case, eval_date=None):
        trace = decide(case, self.state, eval_date)
        validate_trace(trace)
        self.ledger.append("DECISION", trace["case_id"], trace["trace_id"], {"trace": trace, "case": case})
        return trace

    def _decision_events(self):
        return {e["trace_id"]: e for e in self.ledger.events("DECISION")}

    def _outcome_events(self):
        return {e["trace_id"]: e for e in self.ledger.events("OUTCOME")}

    def full_trace(self, trace_id):
        decision = self._decision_events().get(trace_id)
        if not decision:
            return None
        trace = copy.deepcopy(decision["payload"]["trace"])
        outcome = self._outcome_events().get(trace_id)
        if outcome:
            p = outcome["payload"]
            trace["outcome"] = p["outcome"]
            trace["attribution"] = p["attribution"]
        return trace

    def case_of(self, trace_id):
        ev = self._decision_events().get(trace_id)
        return ev["payload"]["case"] if ev else None

    def pending(self):
        done = self._outcome_events()
        return [e["payload"]["trace"] for tid, e in self._decision_events().items() if tid not in done]

    def resolved(self):
        outs = self._outcome_events()
        decs = self._decision_events()
        return [self.full_trace(t) for t in outs if t in decs]

    def record_outcome(self, trace_id, actual, faulty_sources=None, note=""):
        if trace_id in self._outcome_events():
            raise ValueError("Outcome already recorded for this decision")
        trace = self.full_trace(trace_id)
        if trace is None:
            raise KeyError(trace_id)
        before = self.state.to_dict()
        attribution, updates = apply_outcome(self.state, trace, actual, faulty_sources)
        outcome = {
            "actual_outcome": actual,
            "faulty_sources": list(faulty_sources or []),
            "note": note,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        trace["outcome"] = outcome
        trace["attribution"] = attribution
        validate_trace(trace)
        self.ledger.append(
            "OUTCOME",
            trace["case_id"],
            trace_id,
            {
                "outcome": outcome,
                "attribution": attribution,
                "updates": updates,
                "state_version_before": before["version"],
                "state_version_after": self.state.version,
            },
        )
        self.ledger.save_state(self.state.to_dict())
        return {"outcome": outcome, "attribution": attribution, "updates": updates}

    def reevaluate(self, trace_id):
        case = self.case_of(trace_id)
        old = self.full_trace(trace_id)
        new = decide(case, self.state, old["evaluation_date"], trace_id=trace_id)
        return old, new

    def reset(self):
        self.ledger.clear()
        self.state = BeliefState()
        self.ledger.save_state(self.state.to_dict())
