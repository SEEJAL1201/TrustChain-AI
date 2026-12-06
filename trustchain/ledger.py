import hashlib
import json
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _hash(ts, event_type, case_id, trace_id, payload, prev):
    return hashlib.sha256(
        _canon(
            {"ts": ts, "event_type": event_type, "case_id": case_id, "trace_id": trace_id, "payload": payload, "prev": prev}
        ).encode()
    ).hexdigest()


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, "
                "event_type TEXT NOT NULL, case_id TEXT, trace_id TEXT, payload TEXT NOT NULL, "
                "prev_hash TEXT NOT NULL, hash TEXT NOT NULL)"
            )
            c.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK (id = 1), json TEXT NOT NULL)")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def clear(self):
        with self._conn() as c:
            c.execute("DELETE FROM events")
            c.execute("DELETE FROM state")
            c.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")

    def last_hash(self, conn):
        row = conn.execute("SELECT hash FROM events ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else GENESIS

    def append(self, event_type, case_id, trace_id, payload, ts=None):
        ts = ts or datetime.now(timezone.utc).isoformat()
        payload_text = _canon(payload)
        with self._conn() as c:
            prev = self.last_hash(c)
            h = _hash(ts, event_type, case_id, trace_id, json.loads(payload_text), prev)
            c.execute(
                "INSERT INTO events (ts, event_type, case_id, trace_id, payload, prev_hash, hash) VALUES (?,?,?,?,?,?,?)",
                (ts, event_type, case_id, trace_id, payload_text, prev, h),
            )
        return h

    def events(self, event_type=None):
        q = "SELECT id, ts, event_type, case_id, trace_id, payload, prev_hash, hash FROM events"
        args = ()
        if event_type:
            q += " WHERE event_type = ?"
            args = (event_type,)
        q += " ORDER BY id"
        with self._conn() as c:
            rows = c.execute(q, args).fetchall()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "event_type": r[2],
                "case_id": r[3],
                "trace_id": r[4],
                "payload": json.loads(r[5]),
                "prev_hash": r[6],
                "hash": r[7],
            }
            for r in rows
        ]

    def verify(self):
        prev = GENESIS
        count = 0
        for e in self.events():
            count += 1
            if e["prev_hash"] != prev:
                return {"valid": False, "checked": count, "broken_at": e["id"], "reason": "previous hash does not match the chain"}
            expected = _hash(e["ts"], e["event_type"], e["case_id"], e["trace_id"], e["payload"], e["prev_hash"])
            if expected != e["hash"]:
                return {"valid": False, "checked": count, "broken_at": e["id"], "reason": "record content does not match its hash"}
            prev = e["hash"]
        return {"valid": True, "checked": count, "broken_at": None, "reason": None}

    def load_state(self):
        with self._conn() as c:
            row = c.execute("SELECT json FROM state WHERE id = 1").fetchone()
        return json.loads(row[0]) if row else None

    def save_state(self, state_dict):
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO state (id, json) VALUES (1, ?)", (_canon(state_dict),))

    def tamper_test(self):
        evs = self.events()
        if len(evs) < 2:
            return {"possible": False}
        target = evs[len(evs) // 2]
        tmp = Path(tempfile.mkdtemp()) / "copy.db"
        shutil.copy(self.path, tmp)
        conn = sqlite3.connect(tmp)
        payload = target["payload"]
        payload["__tampered__"] = True
        conn.execute("UPDATE events SET payload = ? WHERE id = ?", (_canon(payload), target["id"]))
        conn.commit()
        conn.close()
        result = Ledger(tmp).verify()
        shutil.rmtree(tmp.parent, ignore_errors=True)
        return {"possible": True, "tampered_event_id": target["id"], "verification": result}
