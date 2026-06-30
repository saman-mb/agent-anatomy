"""
state.py — The Memory Layer (the "order tickets spiked on the rail").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Durable memory for the agent. Every time the loop does something — the model
decides, a tool runs, an answer is produced — we write it down to SQLite. If the
process dies, the record survives, so a fresh process can read the last entry
and carry on exactly where it stopped.

Two tables: sessions (one row per conversation) and turns (one row per user
input, holding the model's decision, the tool calls, the tool results, and the
final output). We CHECKPOINT — re-save the turn — after every step.

Restaurant analogy: the order tickets spiked on the rail. The chef doesn't keep
the order in their head; they write it down. If the chef faints mid-service, the
next chef reads the rail and finishes the dish. The rail is the source of truth,
not anyone's memory.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure Cosmos DB. SQLite here is a single-file, single-writer store. Cosmos is a
globally-distributed, multi-writer store with TUNABLE consistency (strong →
bounded-staleness → session → eventual). For agent state you typically pick
"session consistency": a given agent always reads its own latest writes, but
you don't pay the global-coordination tax of strong consistency.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
Cloud Firestore or Cloud Spanner / AlloyDB for durable session and turn state,
with Vertex AI Agent Engine providing managed sessions that abstract the
persistence layer entirely. DeepMind uses a globally-distributed store so any
stateless agent worker can resume any session regardless of which pod originally
started it.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- SQLite's single-writer lock is fine for one process; it falls over with 1000s
  of concurrent agents. You move to Cosmos/Postgres with per-session partition
  keys so writes spread across the cluster.
- "Any pod resumes any session" only works because state lives OUTSIDE the pod.
  The store becomes the contract that makes orchestrator pods stateless.
- You add an event-sourced/append-only option so you can replay an agent's exact
  history for debugging or audit, not just read its latest state.

================================================================================
## INTERVIEW ANGLE
================================================================================
The key idea: checkpoint-at-every-step turns a crash from "lost work" into "lost
one step". State lives outside the pod, which is the single property that makes
orchestrators stateless and horizontally scalable. Name the consistency choice:
session consistency (read-your-writes per agent) is the sweet spot — strong is
too slow globally, eventual risks an agent not seeing its own last action.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timezone


def _now():
    return datetime.now(timezone.utc).isoformat()


class State:
    def __init__(self, path="agent.db"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT, updated_at TEXT, status TEXT);
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT, turn_number INTEGER,
                input TEXT, llm_decision TEXT, tool_calls TEXT,
                tool_results TEXT, output TEXT, created_at TEXT,
                UNIQUE(session_id, turn_number));
        """)
        self.db.commit()

    def new_session(self):
        sid = uuid.uuid4().hex[:12]
        self.db.execute("INSERT INTO sessions VALUES (?,?,?,?)",
                        (sid, _now(), _now(), "active"))
        self.db.commit()
        return sid

    def save_turn(self, session_id, turn_number, input=None, llm_decision=None,
                  tool_calls=None, tool_results=None, output=None, status="active"):
        """Upsert one turn. Called after EVERY step — the checkpoint. Idempotent
        on (session_id, turn_number), so re-saving a growing turn is safe."""
        self.db.execute("""
            INSERT INTO turns (session_id, turn_number, input, llm_decision,
                               tool_calls, tool_results, output, created_at)
            VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(session_id, turn_number) DO UPDATE SET
                input=excluded.input, llm_decision=excluded.llm_decision,
                tool_calls=excluded.tool_calls, tool_results=excluded.tool_results,
                output=excluded.output
        """, (session_id, turn_number, input, json.dumps(llm_decision),
              json.dumps(tool_calls), json.dumps(tool_results), output, _now()))
        self.db.execute("UPDATE sessions SET updated_at=?, status=? WHERE session_id=?",
                        (_now(), status, session_id))
        self.db.commit()

    @staticmethod
    def _decode(row):
        d = dict(row)
        for k in ("llm_decision", "tool_calls", "tool_results"):
            d[k] = json.loads(d[k]) if d.get(k) else None
        return d

    def get_latest_turn(self, session_id):
        row = self.db.execute("SELECT * FROM turns WHERE session_id=? "
                              "ORDER BY turn_number DESC LIMIT 1", (session_id,)).fetchone()
        return self._decode(row) if row else None

    def get_session(self, session_id):
        s = self.db.execute("SELECT * FROM sessions WHERE session_id=?",
                            (session_id,)).fetchone()
        turns = self.db.execute("SELECT * FROM turns WHERE session_id=? "
                               "ORDER BY turn_number", (session_id,)).fetchall()
        return {"session": dict(s) if s else None,
                "turns": [self._decode(t) for t in turns]}

    def list_sessions(self):
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC").fetchall()]
