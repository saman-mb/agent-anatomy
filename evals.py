"""
evals.py — The Quality Assurance Layer (the "health inspector's checklist").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
How do you know the agent is actually working? You build an eval suite — a set
of test cases with known right answers — and run the agent against them, scoring
each output automatically. There are three levels of scoring:

  CHEAP: exact string match or substring check. Zero cost. Zero flexibility.
         Good for tool output ("4183") not prose ("The answer is four thousand...").

  MEDIUM: trajectory check. Did the agent CALL the right tools in the right
          order? Because a correct final answer from the wrong reasoning path is
          a fluke. You want to score the WORK, not just the result. This is the
          key eval insight that most production teams discover too late.

  EXPENSIVE: LLM-as-judge. A second model reads the question, the answer, and a
             rubric, and returns a structured 0-1 score. Slow, costs tokens, but
             the only way to evaluate subjective or open-ended answers. In prod
             this is Inspect AI, Ragas, or Vertex Gen AI Eval.

The regression_gate() function turns this into a CI check: it loads a saved
baseline, compares every case, and flags any new failure. That is what stops an
"improvement" from breaking six other cases silently.

Restaurant analogy: the health inspector visits once a week. The checklist has
three tiers — did the plate LOOK right (exact match), did the kitchen FOLLOW
the correct procedure (trajectory), and does the dish TASTE acceptable (LLM
judge). Failing any tier blocks that dish going out.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Evaluation (preview, in Azure AI Studio). It wraps the same pattern:
you upload a dataset of (input, expected_output) pairs, select a judge model,
and get back aggregate metrics (groundedness, relevance, coherence, fluency).
The regression gate maps to an Azure DevOps pipeline gate with a quality threshold
— the pipeline fails if the eval score drops below the baseline, blocking a merge.

For trajectory eval specifically: Azure does not have first-class trajectory
scoring yet (2025). You build it yourself against the run log, exactly as here.
Open-source alternatives: Inspect AI (UK AISI), Ragas (retrieval-focused), HELM
(Stanford holistic).

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
Vertex AI Gen AI Evaluation Service is the managed equivalent: you supply a
dataset of (prompt, response) pairs, select built-in or custom metrics, and the
service runs LLM-as-judge scoring and returns aggregate results via a managed
pipeline. For groundedness and RAG faithfulness, the Check Grounding API provides
a dedicated endpoint that detects hallucinations against retrieved context. At
DeepMind, trajectory and outcome eval suites gate every model and prompt change
before promotion, with results tracked in Vertex AI Experiments for longitudinal
comparison.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- run_eval_suite() becomes a distributed Dataflow/Beam job: cases fan out to
  worker pods, each running one case in parallel. Thousands of cases take seconds
  not hours.
- Judge calls hit the same model-gateway fleet as production agents — they get
  their own priority queue so eval jobs don't starve prod traffic.
- Baselines are stored in a versioned artifact store (GCS / Blob), not a local
  JSON file, so every CI run can fetch the prior baseline and push a new one
  atomically. A promotion gate (e.g. 95% pass rate AND no regression vs baseline)
  is enforced by the release pipeline, not a developer.
- Trajectory eval at scale requires structured trace logs (OpenTelemetry spans
  per tool call), not ad-hoc session snapshot inspection. The eval job reads
  from a trace store, not the state DB.
- LLM-judge cost is managed by routing to a cheaper judge model for routine
  regression runs and a more expensive one for release gates.

================================================================================
## INTERVIEW ANGLE
================================================================================
Three one-liners, say them in order:

1. TRAJECTORY vs OUTCOME eval: "Scoring only the final answer rewards getting
   the right answer for the wrong reason — a lucky hallucination. Trajectory eval
   scores the reasoning path (tool calls, order, args) so a correct-but-fluke
   agent is caught before it ships."

2. LLM-AS-JUDGE: "For open-ended outputs there is no gold label — you replace
   the oracle with a second model. The risk is judge bias: the judge and the
   agent share failure modes if they're the same model family. Prod solution:
   use a different model family as judge, or average across three judges."

3. REGRESSION GATE: "An eval suite without a gate is a dashboard. A gate turns
   it into a contract: every merge must maintain or improve the pass rate.
   The baseline is the implicit SLA of the agent."
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Low-cost deterministic scorers
# ---------------------------------------------------------------------------

def exact_match(answer: str, expected: str) -> bool:
    """Return True if answer == expected after stripping whitespace.

    The cheapest possible scorer. Use for tool outputs with a single known
    canonical form (e.g. "4183", "True", "https://..."). Never use for prose.

    Restaurant analogy: "does the plate have exactly three scallops?" —
    a binary, no-judgement-needed check.

    PROD note: normalise both strings (lowercase, strip punctuation) before
    matching; raw equality misses "4,183" vs "4183" and "Yes" vs "yes".
    """
    return answer.strip() == expected.strip()


def contains(answer: str, expected: str) -> bool:
    """Return True if expected is a substring of answer (case-insensitive).

    Looser than exact_match — useful when the agent wraps the answer in prose
    ("The result is 4183.") and you only care that the key value is present.

    Restaurant analogy: "does the plate contain at least one piece of truffle?"
    — you're not counting, just checking presence.

    PROD note: for numbers, also check digit-equivalence after parsing; "4,183"
    contains "4183" is False as a substring but True numerically.
    """
    return expected.lower() in answer.lower()


# ---------------------------------------------------------------------------
# Trajectory checker — score the REASONING PATH, not just the final answer
# ---------------------------------------------------------------------------

def trajectory_check(session_snapshot: dict, expected_tools: list) -> dict:
    """Verify the agent called each expected tool at least once.

    This is the step-level eval: we care not only WHAT the agent answered, but
    HOW it got there. An agent that returns the right answer by hallucinating
    (i.e. never calling the calculator) is a liability — it will fail on the
    next case where the shortcut doesn't work.

    Args:
        session_snapshot: the dict returned by state.State.get_session(sid).
                          Shape: {"session": {...}, "turns": [{turn_number,
                          input, llm_decision, tool_calls, tool_results,
                          output}, ...]}
        expected_tools:   list of tool names that must appear in at least one
                          tool_call across all turns. Order is NOT checked here
                          (add an ordered variant for stricter pipelines).

    Returns:
        {"pass": bool, "missing": [...], "called": [...]}
        "called" is the deduplicated list of tools actually used.
        "missing" is the subset of expected_tools that were never called.

    PROD note: at scale, trajectory data lives in OpenTelemetry spans, not the
    state DB. The eval job reads a trace store (Jaeger / Cloud Trace) and joins
    on session_id. The schema here (tool_calls as a list of {"tool": name})
    mirrors the state.py persisted format exactly.

    Key interview insight: trajectory eval catches "right answer, wrong method"
    — the failure mode that outcome-only evals miss entirely.
    """
    called_tools = set()
    for turn in session_snapshot.get("turns", []):
        # tool_calls is a list of {"tool": name, "args": {...}} dicts.
        # It may be None if the turn had no tool calls (e.g. direct final answer).
        for tc in (turn.get("tool_calls") or []):
            if isinstance(tc, dict) and "tool" in tc:
                called_tools.add(tc["tool"])

    expected_set = set(expected_tools)
    missing = sorted(expected_set - called_tools)
    return {
        "pass": len(missing) == 0,
        "missing": missing,
        "called": sorted(called_tools),
    }


# ---------------------------------------------------------------------------
# LLM-as-judge — the only option for open-ended / subjective answers
# ---------------------------------------------------------------------------

def llm_judge(judge_llm, question: str, answer: str, rubric: str) -> dict:
    """Ask a second model to score the answer against a rubric.

    Returns {"score": float 0..1, "pass": bool, "reason": str}.

    The judge is instructed to return ONLY a JSON verdict — no prose. We strip
    markdown code fences robustly (models ignore "no fences" instructions ~30%
    of the time even with temperature=0). If JSON parse fails entirely, we fall
    back to a heuristic: scan the raw text for digit-like confidence signals.

    PROD alternatives — use these instead of rolling your own judge at scale:
      - Inspect AI (UK AISI): https://github.com/UKGovernmentAISI/inspect_ai
        First-class trajectory scoring, model-graded tasks, built-in metrics.
      - Ragas: https://ragas.io — RAG-specific: faithfulness, answer relevancy,
        context precision/recall.
      - Vertex Gen AI Eval (Google): managed judge pipeline on Gemini, output
        includes calibrated confidence.
      - OpenAI Evals: open-source harness + growing library of eval tasks.

    Restaurant analogy: we hire a second head chef (judge_llm) to blind-taste
    the dish and score it against a written rubric ("must have balanced salt and
    acid, texture contrast, and correct garnish"). The first chef never sees the
    rubric — only the judge does. That separation prevents self-serving scoring.

    Args:
        judge_llm: any object with .decide(system_prompt, messages) -> dict.
                   Typically LLM(temperature=0.0) for deterministic scoring.
        question:  the original user question / task.
        answer:    the agent's output to be judged.
        rubric:    free-text scoring criteria (e.g. "Must contain the numeric
                   answer 4183 and explain the computation steps.").

    Returns:
        {"score": 0.0..1.0, "pass": bool (score >= 0.5), "reason": str}
    """
    # ---- Build the judging system prompt ------------------------------------
    # We give the judge a strict format instruction. The three-field JSON keeps
    # it small and parseable. "ONLY" + example minimise the chance of prose wrap.
    judge_system = (
        "You are an impartial AI evaluator. Given a question, an answer, and a "
        "rubric, score the answer on a scale of 0.0 to 1.0. "
        "Respond with ONLY a JSON object, no prose, no code fences:\n"
        '{"score": <float 0.0-1.0>, "pass": <true if score >= 0.5>, '
        '"reason": "<one sentence>"}'
    )
    # ---- Build the user message content ------------------------------------
    user_content = (
        f"QUESTION: {question}\n\n"
        f"ANSWER: {answer}\n\n"
        f"RUBRIC: {rubric}"
    )
    decision = judge_llm.decide(judge_system,
                                [{"role": "user", "content": user_content}])

    # The judge's verdict arrives in the "answer" field of the final_answer
    # decision (because the judge_system prompt asks for a final answer, not
    # a tool call).
    raw = decision.get("answer", "") or ""

    # ---- Robust JSON extraction --------------------------------------------
    # Step 1: strip any markdown fences the model may have added.
    stripped = raw.strip()
    if stripped.startswith("```"):
        # Remove opening fence (```json or ```)
        stripped = re.sub(r"^```[a-z]*\n?", "", stripped)
        # Remove closing fence
        stripped = re.sub(r"```\s*$", "", stripped).strip()

    # Step 2: try direct JSON parse.
    try:
        verdict = json.loads(stripped)
        score = float(verdict.get("score", 0.0))
        # Clamp to [0, 1] — judges occasionally return 1.2 or -0.1.
        score = max(0.0, min(1.0, score))
        return {
            "score": score,
            "pass": bool(verdict.get("pass", score >= 0.5)),
            "reason": str(verdict.get("reason", "(no reason given)")),
        }
    except (ValueError, TypeError):
        pass  # fall through to heuristic

    # Step 3: HEURISTIC FALLBACK — if parse failed entirely, look for a
    # decimal in the raw text and treat it as the score. This handles the rare
    # case where the model wraps the JSON in a sentence like "I give it 0.8."
    # Better than crashing; worse than a real parse.
    numbers = re.findall(r"\b(0\.\d+|1\.0|1)\b", raw)
    if numbers:
        score = max(0.0, min(1.0, float(numbers[0])))
        return {
            "score": score,
            "pass": score >= 0.5,
            "reason": f"(heuristic fallback — raw: {raw[:80]})",
        }

    # Step 4: total fallback — we have nothing to go on. Default to fail.
    return {
        "score": 0.0,
        "pass": False,
        "reason": f"(judge returned unparseable output: {raw[:80]})",
    }


# ---------------------------------------------------------------------------
# EvalCase — one test case
# ---------------------------------------------------------------------------

@dataclass
class EvalCase:
    """One test case in the eval suite.

    Fields:
        id:             unique slug for reporting and baseline keying.
        input:          the user message handed to Agent.run().
        expected:       expected substring or exact match in the output.
                        Optional: omit if using only llm_judge or trajectory.
        rubric:         rubric string for llm_judge. Optional.
        expected_tools: list of tool names the trajectory_check requires.
                        Optional. An empty list skips trajectory scoring.
        match_mode:     "contains" (default) or "exact" for cheap scoring.
    """
    id: str
    input: str
    expected: str = ""
    rubric: str = ""
    expected_tools: list = field(default_factory=list)
    match_mode: str = "contains"   # "contains" | "exact"


# ---------------------------------------------------------------------------
# Eval suite runner
# ---------------------------------------------------------------------------

def run_eval_suite(agent_factory, cases: list, judge_llm=None,
                   state=None) -> dict:
    """Run every EvalCase through a fresh agent and produce a pass-rate report.

    For each case:
      1. A fresh state session + agent (from agent_factory()) is created.
      2. agent.run(sid, case.input) produces an output string.
      3. Cheap scoring (exact/contains) runs if case.expected is set.
      4. Trajectory check runs if case.expected_tools is non-empty.
      5. LLM judge runs if judge_llm is provided AND case.rubric is set.
      6. A case passes if ALL applied checks pass.

    Args:
        agent_factory: callable() -> Agent. Called once per case. This ensures
                       each case gets a fresh loop (no cross-contamination). The
                       factory pattern also lets you inject different LLMs per
                       case (e.g. ScriptedLLM for offline, real LLM for prod).
        cases:         list of EvalCase dataclasses.
        judge_llm:     optional LLM-compatible object for llm_judge scoring.
                       If None, judge scoring is skipped for all cases.
        state:         optional shared State object. If None, each case creates
                       its own in-memory ephemeral State (for isolation).

    Returns:
        {
          "pass_rate": float,       # fraction of cases that passed
          "passed": int,
          "total": int,
          "results": [              # one record per case
            {
              "id": str,
              "input": str,
              "output": str,
              "cheap_pass": bool | None,
              "trajectory": dict | None,
              "judge": dict | None,
              "pass": bool,
            }, ...
          ]
        }

    PROD note: fan this out across worker pods so 1000 cases run in parallel.
    Use a distributed queue (Pub/Sub, SQS) and aggregate results in a reducer.
    """
    import state as state_module  # local import to avoid circular dep confusion

    results = []

    # ---- Print a header table line ----------------------------------------
    col = "{:<20} {:<10} {:<12} {:<12} {:<12}"
    sep = "-" * 70
    print(f"\n{'=' * 70}")
    print("EVAL SUITE RESULTS")
    print(f"{'=' * 70}")
    print(col.format("CASE ID", "PASS", "CHEAP", "TRAJECTORY", "JUDGE"))
    print(sep)

    for case in cases:
        # Each case gets its own isolated session in the state store.
        # If state is None we spin up a fresh throwaway DB per case.
        if state is None:
            # Use a temp in-memory-like path scoped to this case.
            case_state = state_module.State(":memory:")
        else:
            case_state = state

        sid = case_state.new_session()

        # ---- Run the agent -------------------------------------------------
        # agent_factory returns a CONFIGURED Agent; we just set its state to
        # the case-specific state so sessions stay isolated.
        agent = agent_factory()
        agent.state = case_state   # inject case-isolated state
        output = agent.run(sid, case.input)

        # ---- Cheap scoring -------------------------------------------------
        cheap_pass = None
        if case.expected:
            if case.match_mode == "exact":
                cheap_pass = exact_match(output, case.expected)
            else:
                cheap_pass = contains(output, case.expected)

        # ---- Trajectory scoring -------------------------------------------
        traj = None
        if case.expected_tools:
            snapshot = case_state.get_session(sid)
            traj = trajectory_check(snapshot, case.expected_tools)

        # ---- LLM judge scoring --------------------------------------------
        judge_result = None
        if judge_llm is not None and case.rubric:
            judge_result = llm_judge(judge_llm, case.input, output, case.rubric)

        # ---- Aggregate pass/fail ------------------------------------------
        # A case passes only if EVERY applied check passes. No check applied
        # at all defaults to pass (the case is informational only).
        checks = []
        if cheap_pass is not None:
            checks.append(cheap_pass)
        if traj is not None:
            checks.append(traj["pass"])
        if judge_result is not None:
            checks.append(judge_result["pass"])

        overall = all(checks) if checks else True

        record = {
            "id": case.id,
            "input": case.input,
            "output": output,
            "cheap_pass": cheap_pass,
            "trajectory": traj,
            "judge": judge_result,
            "pass": overall,
        }
        results.append(record)

        # ---- Print one table row ------------------------------------------
        def _fmt(val):
            if val is None:
                return "n/a"
            if isinstance(val, dict):
                return "PASS" if val.get("pass") else "FAIL"
            return "PASS" if val else "FAIL"

        print(col.format(
            case.id[:20],
            "PASS" if overall else "FAIL",
            _fmt(cheap_pass),
            _fmt(traj),
            _fmt(judge_result),
        ))

    print(sep)
    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    pass_rate = passed / total if total > 0 else 0.0
    print(f"PASS RATE: {passed}/{total} ({pass_rate:.0%})")
    print(f"{'=' * 70}\n")

    return {
        "pass_rate": pass_rate,
        "passed": passed,
        "total": total,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Regression gate — the CI contract
# ---------------------------------------------------------------------------

def regression_gate(report: dict, baseline_path: str) -> dict:
    """Compare a new eval report against a saved baseline. Flag regressions.

    Workflow:
      - First run: no baseline file exists. We SAVE the new report as the
        baseline and return {"regressed": False, ...}. This is "establishing
        the baseline".
      - Subsequent runs: load the baseline, compare case-by-case. A regression
        is ANY case that newly fails OR whose score drops (for judge-scored
        cases). Return {"regressed": True, "details": [...]} if any found.
      - After a clean run (no regression): save the new report over the baseline
        so the baseline advances with improvements.

    Args:
        report:        the dict returned by run_eval_suite().
        baseline_path: path to a JSON file (may not exist yet).

    Returns:
        {
          "regressed": bool,
          "details": [{"id", "old_pass", "new_pass", "old_score", "new_score"}],
          "baseline_established": bool,  # True on the first run
        }

    Restaurant analogy: the health inspector compares this week's checklist
    against last week's. If a previously-passing station now fails, the kitchen
    gets a violation notice (regressed=True). A clean run raises the baseline
    score on record.

    PROD: the baseline is stored in an artifact registry (GCS bucket / Azure
    Blob), versioned with the git SHA that produced it. The CI pipeline fetches
    the baseline for the target branch (main/master), compares, and gates the
    merge. "Accepting a regression" requires an explicit override with a
    justification comment — not just re-running until it passes.
    """
    details = []

    # ---- Index new results by case id ------------------------------------
    new_by_id = {r["id"]: r for r in report.get("results", [])}

    # ---- First run: no baseline exists ----------------------------------
    if not os.path.exists(baseline_path):
        # Save the current report as the baseline.
        _save_baseline(report, baseline_path)
        print(f"  [REGRESSION GATE] No baseline found at {baseline_path!r}.")
        print(f"  [REGRESSION GATE] Saved current report as the NEW baseline.")
        print(f"  [REGRESSION GATE] Result: NO REGRESSION (baseline established).\n")
        return {
            "regressed": False,
            "details": [],
            "baseline_established": True,
        }

    # ---- Load existing baseline -----------------------------------------
    with open(baseline_path) as f:
        baseline = json.load(f)

    old_by_id = {r["id"]: r for r in baseline.get("results", [])}

    # ---- Compare case by case -------------------------------------------
    for case_id, new in new_by_id.items():
        old = old_by_id.get(case_id)
        if old is None:
            # New case not in baseline — not a regression, just a new case.
            continue

        old_pass = old.get("pass", True)
        new_pass = new.get("pass", True)

        # Extract scores for judge-scored cases (may be None).
        old_score = (old.get("judge") or {}).get("score")
        new_score = (new.get("judge") or {}).get("score")

        # A regression is: was passing, now failing.
        # Also flag a significant score drop (>0.1) even if still "passing"
        # — a pass at 0.51 after a baseline of 0.95 is a canary, not a clean bill.
        score_drop = (
            old_score is not None
            and new_score is not None
            and (old_score - new_score) > 0.1
        )
        if (old_pass and not new_pass) or score_drop:
            details.append({
                "id": case_id,
                "old_pass": old_pass,
                "new_pass": new_pass,
                "old_score": old_score,
                "new_score": new_score,
            })

    regressed = len(details) > 0

    # ---- Report ---------------------------------------------------------
    print(f"\n  [REGRESSION GATE] Baseline: {baseline_path!r}")
    if regressed:
        print(f"  [REGRESSION GATE] REGRESSION DETECTED — {len(details)} case(s) degraded:")
        for d in details:
            score_info = ""
            if d["old_score"] is not None:
                score_info = f" | score {d['old_score']:.2f} -> {d['new_score']:.2f}"
            print(f"    - {d['id']}: pass {d['old_pass']} -> {d['new_pass']}{score_info}")
    else:
        print(f"  [REGRESSION GATE] CLEAN — no regressions. Updating baseline.")
        # Advance the baseline to the new report only when clean.
        _save_baseline(report, baseline_path)

    return {
        "regressed": regressed,
        "details": details,
        "baseline_established": False,
    }


def _save_baseline(report: dict, path: str):
    """Persist a report as a baseline JSON file.

    We write only the fields needed for comparison (pass, judge score) rather
    than the full output strings, so the baseline file stays small and
    diff-friendly in version control.

    PROD: in a real CI pipeline this is an artifact upload to GCS/Blob,
    tagged with the git SHA and the model version string so you can trace
    WHICH model produced which baseline.
    """
    # Slim down each result to just what the gate compares on.
    slim_results = []
    for r in report.get("results", []):
        slim_results.append({
            "id": r["id"],
            "pass": r["pass"],
            "judge": r.get("judge"),  # may be None for non-judge cases
        })

    baseline = {
        "pass_rate": report.get("pass_rate", 0.0),
        "passed": report.get("passed", 0),
        "total": report.get("total", 0),
        "results": slim_results,
    }
    with open(path, "w") as f:
        json.dump(baseline, f, indent=2)
