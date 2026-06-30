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
2. THE AZURE EQUIVALENT
================================================================================
Azure Machine Learning Datasets + Azure AI Studio fine-tuning. On Azure you'd:
  1. Export trajectories to Azure Blob Storage in JSONL (the same format as here).
  2. Register the blob path as an AML Dataset (lineage, versioning, schema
     validation come for free).
  3. Kick off an AML fine-tuning job that reads the dataset and runs SFT
     (supervised fine-tuning) or DPO (direct preference optimisation).
  4. Register the resulting model checkpoint and swap it into the agent's LLM
     endpoint.
The JSONL schema we write here intentionally matches the format Azure OpenAI and
Vertex AI expect for fine-tuning uploads — it's the lowest-common-denominator
interchange format.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP, trajectories land in BigQuery — structured, queryable at petabyte scale,
and sliceable by task type, model version, success rate, or date range via
standard SQL. Vertex AI Experiments tracks training run metadata and metrics so
every tuning job is linked back to the exact dataset snapshot that produced it;
Vertex AI datasets and tuning pipelines consume the same JSONL schema written
here for SFT and RLHF/RLAIF runs. At DeepMind, the platform captures
trajectories and reward signals continuously; the research org trains on them —
the JSONL schema is the versioned handoff contract between the two teams, and
breaking it is treated like breaking a public API.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
  a) VOLUME: millions of trajectories/day don't fit in JSONL on a local disk.
     At scale you write to BigQuery (structured, queryable) or a data lake
     (GCS / S3 Parquet). The research org queries BigQuery to slice the dataset
     by task type, success rate, model version, or date range.

  b) REWARD: the toy reward_fn here is a Python lambda. At scale it's a separate
     *reward model* — itself a trained neural network — that scores each
     trajectory on multiple axes (correctness, safety, efficiency, verbosity).
     Running this at scale is a significant offline ML pipeline job, not a
     function call. Reward models are trained on human preference labels
     (human-in-the-loop) and then generalised to label the rest automatically.

  c) OWNERSHIP:
     - PLATFORM TEAM owns the trajectory capture (this file's job), the
       schema, the export pipeline, and the storage backend. They guarantee the
       data is complete, deduplicated, and versioned.
     - RESEARCH TEAM owns the reward model, the training recipe (SFT / RLHF /
       RLAIF / DPO), and the evaluation harness. They consume the data the
       platform produces.
     The clean handoff is the JSONL schema — both teams agree on it and neither
     changes it unilaterally. That contract is the boundary between infra and ML.

  d) TOOLS in the ecosystem:
     - Argilla (open-source) — human annotation + dataset management.
     - LangSmith (LangChain) — trajectory logging + dataset management built for
       LLM agents specifically.
     - Vertex AI Experiments — track and compare training runs on GCP.
     - BigQuery — queryable store for billions of trajectory records with SQL.
     - Weights & Biases (W&B) — experiment tracking + artifact versioning.
     - Hugging Face Datasets — standard JSONL/Parquet dataset registry for OSS.

================================================================================
## INTERVIEW ANGLE
================================================================================
Say this plainly: "The platform's job is to produce the training substrate. We
capture every agent trajectory automatically — no human copy-paste. We attach a
reward signal (automated or human) and write it to a versioned dataset store.
The research org trains on that dataset. The flywheel only spins if the platform
keeps the data pipeline reliable, complete, and schema-stable. If we miss
trajectories or corrupt the reward signal, the next model trains on bad data and
the whole flywheel produces worse output — silently. That's why the platform team
owns the export pipeline end-to-end and treats the schema as a versioned API."

Two sub-points worth having ready:
1. "Reward is the hard part." A 1/0 success signal is easy. Nuanced rewards
   (efficiency, safety, user satisfaction) require human labels or a trained
   reward model — that's a whole ML project on its own, often longer than the
   agent project itself.
2. "Schema stability matters." Downstream training pipelines break if you rename
   a field. Treat the JSONL schema like a REST API: version it and deprecate
   old fields with a migration window.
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
