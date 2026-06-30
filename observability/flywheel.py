"""
flywheel.py — Trajectory export for the training data flywheel.

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Every time the agent completes a turn it leaves a record in the state DB: what
the user asked, what the agent decided at each step, which tools it called, what
those tools returned, and what the final answer was. That's a *trajectory* — a
complete log of one "episode" of the agent doing its job.

This module reads those trajectories from the DB and writes them to a JSONL file
(one JSON object per line). Each record can optionally get a *reward* score — a
number that says "how good was this trajectory?" That (trajectory, reward) pair
is the raw material for training the NEXT version of the model that powers the
agent.

That's the flywheel: deploy agent → agent generates trajectories → trajectories +
rewards become training data → train a better model → redeploy → better
trajectories → … The platform's job is to keep this loop spinning reliably.

Restaurant analogy: the recipe book that writes itself. After every dinner
service, the expediter files the complete order ticket (what the customer asked,
every station's moves, the final plate), plus the Michelin inspector's score. The
chef studies the high-scoring tickets to get better. Over seasons the restaurant
improves — not because someone rewrote the recipe book by hand, but because the
best real-world service events accumulated into it automatically.

================================================================================
3. AT SCALE (1000s of agent instances)
================================================================================
At scale, trajectory export becomes a streaming data pipeline:

  - Each agent instance writes trajectories to a local buffer (file or
    in-memory queue). A background flusher batches and ships to shared
    storage (S3-compatible object store, distributed FS, or a data lake).
  - Schema registry (Confluent, Glue, or a simple DB table) versions the
    JSONL schema. Instances check compatibility before writing.
  - Reward scoring is decoupled: trajectories land in a staging area,
    then an offline batch job (Spark, Beam, or a managed training service)
    scores them with a reward model and writes (trajectory, reward) pairs.
  - Model registration: after training, the new checkpoint is pushed to a
    model registry (MLflow, Weights & Biases, or a simple artifact store).
    Agent instances pull the latest model version on next startup or via
    a hot-reload signal from a control plane.
  - Backpressure: if the export queue fills (storage unreachable), agents
    local-buffer and retry with exponential backoff — they never block
    the agent loop.
  - The JSONL schema is the interchange format — it stays vendor-neutral
    so any training framework can consume it.

"""

import json
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# Schema version
# ---------------------------------------------------------------------------
# Bump this when you add or rename fields. Downstream consumers should check
# this so they know which fields to expect. In prod this is a field in a
# schema registry (Confluent Schema Registry, AWS Glue Data Catalog, etc.).
SCHEMA_VERSION = "1.0"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def export_trajectories(state, out_path: str, reward_fn=None) -> dict:
    """Read all sessions+turns from state and write training-ready JSONL.

    Each output line is a JSON object representing one agent turn (one user
    input → one final output, with all intermediate steps). This is the
    standard "trajectory" format used by RLHF/RLAIF/SFT pipelines.

    Args:
        state:
            A state.State instance. Must implement:
              .list_sessions() -> list[{"session_id": str, ...}]
              .get_session(sid) -> {"session": {...}, "turns": [...]}
            This is the ONLY place we read from the DB — no SQL in this module.
        out_path:
            Filesystem path for the output JSONL file. Each line is one
            trajectory record (json.dumps'd). In prod this would be a GCS/S3
            URI or a BigQuery streaming insert, not a local file.
        reward_fn:
            Optional callable: reward_fn(record: dict) -> float.
            Called AFTER the record is constructed. The record dict has all
            fields except "reward" (which is filled in by this call).
            If None, reward is stored as null.

            Examples:
              - lambda r: 1.0 if r["output"] else 0.0   # binary success
              - lambda r: 1.0 / len(r["steps"])          # efficiency reward
              - my_reward_model.score(r)                  # learned reward model

            PROD: reward_fn is usually an async batch call to a reward model
            service — not a synchronous lambda. The export pipeline accumulates
            trajectories first, then scores them in a separate offline job.

    Returns:
        dict with keys:
            count (int):  number of trajectory records written.
            path  (str):  absolute path to the output file.
    """
    out_path = str(Path(out_path).resolve())
    count = 0

    with open(out_path, "w", encoding="utf-8") as fh:
        # Read every session from the state DB.
        for session_meta in state.list_sessions():
            sid = session_meta["session_id"]
            session_data = state.get_session(sid)
            turns = session_data.get("turns", [])

            for turn in turns:
                # Skip incomplete turns (no output yet — agent may still be running).
                # PROD: you may want to include partial trajectories for
                # "abandonment" analysis, but keep them in a separate dataset
                # so they don't contaminate the SFT corpus.
                if not turn.get("output"):
                    continue

                # ---- Build the training record --------------------------------
                # Shape mirrors the standard SFT/RLHF trajectory format used by
                # Argilla, LangSmith, and OpenAI fine-tuning uploads.
                # Fields:
                #   schema_version — so downstream knows which fields to expect
                #   trace_id       — links this record to its OTel spans if you
                #                    correlate the training dataset with the trace
                #                    backend (e.g. find all spans for low-reward
                #                    trajectories to debug what went wrong)
                #   session_id     — groups turns from the same conversation
                #   turn_number    — position in the conversation
                #   input          — the user's raw text (the "prompt")
                #   steps          — list of intermediate agent decisions:
                #                    each step is {decision, tool_calls, tool_results}
                #                    This is the "chain of thought + actions" that
                #                    SFT trains the model to reproduce for good
                #                    trajectories (or that RLHF/DPO uses as the
                #                    "chosen" or "rejected" side of a preference pair)
                #   output         — the agent's final answer (the "completion")
                #   reward         — scalar score (null if no reward_fn provided)
                #                    RLHF/RLAIF training uses this to rank trajectories
                # -----------------------------------------------------------------
                tool_calls = turn.get("tool_calls") or []
                tool_results = turn.get("tool_results") or []

                # Zip tool_calls and tool_results into a single "steps" list.
                # Each step is one "tool call + result" pair. The final LLM
                # decision (final_answer) is captured in output, not in steps.
                #
                # PROD: if you want the model to learn multi-step reasoning chains,
                # include EVERY llm_decision (including intermediate ones) in steps,
                # not just the tool calls. Here we keep it simple: one step per tool
                # invocation, matching the "ReAct trace" format used in most RL papers.
                steps = []
                for tc, tr in zip(tool_calls, tool_results):
                    steps.append({
                        "decision": {
                            "action": "tool_call",
                            "tool": tc.get("tool"),
                            "args": tc.get("args", {}),
                        },
                        "tool_calls": [tc],      # list for extensibility
                        "tool_results": [tr],    # list for extensibility
                    })

                # Also capture the final LLM decision as a step so the full
                # reasoning chain is available (useful for SFT on chain-of-thought).
                final_decision = turn.get("llm_decision") or {}
                if final_decision.get("action") == "final_answer":
                    steps.append({
                        "decision": final_decision,
                        "tool_calls": [],
                        "tool_results": [],
                    })

                record = {
                    "schema_version": SCHEMA_VERSION,
                    # trace_id is a new uuid per exported record here because we
                    # don't have the SpanTracer trace_id at export time (the tracer
                    # is ephemeral, not persisted to the DB). In prod you'd persist
                    # the trace_id to the turns table (a one-line schema migration)
                    # so training data can be correlated with trace data.
                    # For now we generate a stable deterministic id from session+turn
                    # so the same record always gets the same trace_id (reproducible).
                    "trace_id": _stable_id(sid, turn.get("turn_number", 0)),
                    "session_id": sid,
                    "turn_number": turn.get("turn_number", 0),
                    "input": turn.get("input", ""),
                    "steps": steps,
                    "output": turn.get("output", ""),
                    "reward": None,  # filled in below if reward_fn is provided
                }

                # ---- Reward attachment ----------------------------------------
                # If a reward function is provided, call it on the completed record
                # and attach the scalar score. This is the "labelling" step.
                # In prod this is an async batch job that calls a reward model
                # service; it's NOT done synchronously during export. Export first,
                # label later (two separate pipeline stages so export latency is
                # not gated on reward model throughput).
                if reward_fn is not None:
                    try:
                        record["reward"] = float(reward_fn(record))
                    except Exception as e:
                        # A broken reward_fn degrades gracefully — we emit a null
                        # reward rather than dropping the trajectory entirely.
                        # PROD: emit a metric/alert; missing rewards mean the RL
                        # pipeline can't use this record, which is a silent data hole.
                        record["reward"] = None
                        record["reward_error"] = f"{type(e).__name__}: {e}"

                fh.write(json.dumps(record) + "\n")
                count += 1

    return {"count": count, "path": out_path}


def summarise_dataset(path: str) -> dict:
    """Read a JSONL file written by export_trajectories and return summary stats.

    Args:
        path: Path to the JSONL file.

    Returns:
        dict with keys:
            count       (int):   total number of records in the file.
            with_reward (int):   records that have a non-null reward.
            avg_reward  (float | None): mean reward over records that have one,
                                        or None if no records have a reward.

    PROD: at scale this is a BigQuery query (SELECT COUNT(*), AVG(reward) FROM
    trajectories WHERE date = '...') — reading a JSONL sequentially for stats
    is only sensible for datasets that fit in memory/disk on one machine.
    """
    count = 0
    rewards = []

    path = str(Path(path).resolve())
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # skip malformed lines; PROD: alert on parse errors

            count += 1
            r = record.get("reward")
            if r is not None:
                try:
                    rewards.append(float(r))
                except (TypeError, ValueError):
                    pass

    avg = (sum(rewards) / len(rewards)) if rewards else None
    return {
        "count": count,
        "with_reward": len(rewards),
        "avg_reward": round(avg, 4) if avg is not None else None,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _stable_id(session_id: str, turn_number: int) -> str:
    """Generate a deterministic pseudo-trace-id from session + turn.

    In prod the trace_id would be persisted to the turns table and read back
    here directly. Until that schema migration happens, this gives a stable,
    reproducible identifier so the same trajectory always maps to the same id
    in the training corpus — important for deduplication and lineage tracking.
    """
    # uuid5 is deterministic: same namespace + name → same UUID every time.
    # We use NAMESPACE_OID (an arbitrary but standard OID namespace) since
    # there's no registered namespace for "agent turn IDs".
    name = f"{session_id}:{turn_number}"
    return uuid.uuid5(uuid.NAMESPACE_OID, name).hex
