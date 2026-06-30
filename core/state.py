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
3. AT SCALE (1000s of agent instances)
================================================================================
SQLite is a single-file, single-writer store. At 1000s of agent pods all trying
to checkpoint simultaneously, it falls over. In prod:

  - Use a distributed DB (Postgres, CockroachDB, DynamoDB) with connection
    pooling. Each agent pod talks to the DB over the network, not a local file.
  - Consistency matters: "session consistency" lets an agent always read its
    own latest writes without the global-coordination tax of strong consistency.
  - Partitions/sharding: agent state is partitioned by session_id or tenant_id
    so writes spread across the cluster, not onto one row.
  - Connection limits: 10,000 agent pods each opening 10 DB connections = 100k
    connections. You need a connection pooler (PgBouncer) or a DB proxy.
  - WAL mode: even on Postgres, concurrent inserts need careful index management
    to avoid lock contention on the turns table.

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
