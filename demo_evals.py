"""
demo_evals.py — Runnable walkthrough of Bundle E: Evals & Verification.

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
A self-contained demo that shows all three eval concepts in sequence:
  1. BEST-OF-N + SELF-CONSISTENCY — generate multiple answers, score them,
     pick the best, and/or take a majority vote.
  2. EVAL SUITE — run a structured set of test cases through the agent and
     print a pass-rate table including trajectory checks.
  3. REGRESSION GATE — run the suite twice; the first run sets the baseline,
     the second compares. Then simulate a regression and watch the gate fire.

It runs entirely OFFLINE using ScriptedLLM agents. If the local model
(llama-swap @ localhost:8080) is reachable, it uses the real LLM for
best-of-N diversity and LLM judge scoring. If not, it falls back to
deterministic scripted stubs that always produce a clean demo output.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
This script is the local analogue of an Azure ML Pipeline evaluation step:
  - Each section is a "pipeline step" (a component in Azure ML terms).
  - The baseline JSON is an artifact registered in the Azure ML artifact store.
  - The regression gate result is the pipeline's pass/fail condition that
    determines whether the model is promoted to staging.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP this is a Vertex AI Pipelines evaluation step: each section is a pipeline
component, the baseline JSON is an artifact in the Vertex ML Metadata store, and
the regression gate is the promotion condition — scored by Vertex AI Gen AI
Evaluation Service. DeepMind blocks promotion on trajectory + outcome regressions.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- This script becomes a Dataflow/Beam job reading cases from a BigQuery table.
- The baseline is a versioned artifact in GCS, fetched by the pipeline.
- Best-of-N N calls fan out across GPU worker pods (asyncio.gather at scale).
- LLM judge calls hit a dedicated eval serving cluster, isolated from prod
  traffic so eval jobs don't add latency to user-facing agents.

================================================================================
## INTERVIEW ANGLE
================================================================================
"This demo shows the three eval patterns every ML team needs before shipping
an agent: cheap deterministic checks for known outputs, trajectory checks to
verify the agent REASONED correctly (not just guessed right), and an LLM judge
for open-ended quality. The regression gate turns these into a CI contract."
"""

import json
import os
import sys

# ---------------------------------------------------------------------------
# Add python-toy to sys.path so imports resolve regardless of cwd.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from agent import Agent
from evals import (
    EvalCase,
    contains,
    exact_match,
    llm_judge,
    regression_gate,
    run_eval_suite,
    trajectory_check,
)
from llm import LLM
from main import ScriptedLLM, build_registry, _tracer
from state import State
from verifier import best_of_n, make_llm_scorer, self_consistency

# ---------------------------------------------------------------------------
# Throwaway DB path — gitignored so runs don't pollute the repo.
# A fresh path per run avoids session-id collisions across sections.
# ---------------------------------------------------------------------------
_DB = os.path.join(_HERE, "agent_evals_demo.db")

# Baseline JSON stored alongside the DB.
_BASELINE = os.path.join(_HERE, "agent_evals_demo_baseline.json")


# ---------------------------------------------------------------------------
# MODEL REACHABILITY CHECK — try once at startup, fall back gracefully.
# ---------------------------------------------------------------------------

def _model_is_up() -> bool:
    """Return True if the local llama-swap endpoint responds within 2 seconds.

    We try a tiny request. If it times out, refuses the connection, or returns
    an error, we fall back to ScriptedLLM for the entire demo. This ensures
    `python3 demo_evals.py` ALWAYS completes, even in a CI environment with no
    GPU attached.
    """
    try:
        import requests
        r = requests.post(
            "http://localhost:8080/v1/chat/completions",
            json={
                "model": "qwen3.6-35b-a3b-ud",
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            },
            timeout=2,
        )
        return r.status_code == 200
    except Exception:
        return False


# ============================================================================
# SECTION 1: BEST-OF-N + SELF-CONSISTENCY
# ============================================================================

def _section_best_of_n(model_up: bool):
    """Demonstrate best-of-N sampling and self-consistency majority vote.

    Question: a tricky word-arithmetic problem that a distracted model might
    get wrong. We generate N candidates, score them, and pick the winner.

    If the real model is up: use LLM(temperature=0.7) as the generator and
    an LLM judge scorer. The diversity from temperature=0.7 gives meaningfully
    different candidates.

    If offline: use a scripted generator that yields a mix of correct and
    wrong answers to show the scorer selecting the right one.
    """
    print("\n" + "=" * 70)
    print("SECTION 1 — BEST-OF-N + SELF-CONSISTENCY")
    print("=" * 70)

    question = (
        "A baker has 3 trays of 12 muffins each. She sells 7 muffins and then "
        "bakes 2 more trays of 8 muffins each. How many muffins does she have?"
    )
    # Correct answer: 3*12 - 7 + 2*8 = 36 - 7 + 16 = 45
    CORRECT = "45"

    print(f"\nQuestion: {question}")
    print(f"Correct answer: {CORRECT}\n")

    N = 4  # number of candidates

    if model_up:
        # ---- Real model path -----------------------------------------------
        print("(Using real LLM — temperature=0.7 for candidate diversity)\n")
        gen_llm = LLM(temperature=0.7)
        judge_llm = LLM(temperature=0.0)

        system = "You are a math assistant. Respond with ONLY a JSON final answer."
        msgs = [{"role": "user", "content": question}]

        def generate_fn():
            d = gen_llm.decide(system, msgs)
            return d.get("answer", "")

        scorer = make_llm_scorer(judge_llm, question)

    else:
        # ---- Offline scripted path -----------------------------------------
        # A scripted generator that cycles through plausible wrong/right answers.
        # This demonstrates the mechanism even without a model.
        print("(Model offline — using scripted generator with mix of correct/wrong answers)\n")
        _candidates_pool = [
            "The baker has 43 muffins.",       # wrong (forgot to subtract 7)
            "She ends up with 45 muffins.",    # CORRECT
            "The answer is 52 muffins.",        # wrong (added instead of subtracted)
            "45",                               # CORRECT (short form)
        ]
        _call_count = [0]

        def generate_fn():
            ans = _candidates_pool[_call_count[0] % len(_candidates_pool)]
            _call_count[0] += 1
            return ans

        def scorer(answer: str) -> float:
            """Deterministic scorer: does the answer contain '45'?"""
            return 1.0 if CORRECT in str(answer) else 0.0

    # ---- Run best-of-N ----------------------------------------------------
    print(f"Generating {N} candidates and scoring each:\n")
    result = best_of_n(generate_fn, N, scorer)

    print(f"\n  Best-of-{N} winner (index {result['best_index']}):")
    print(f"    {result['best']!r}")
    print(f"    score = {result['scores'][result['best_index']]:.3f}")

    # ---- Run self-consistency on the same candidates ----------------------
    print(f"\n  Self-consistency majority vote over the same {N} candidates:")
    sc = self_consistency(result["candidates"])
    print(f"    votes  = {sc['votes']}")
    print(f"    winner = {sc['answer']!r}  ({sc['winner_count']}/{sc['total']} votes)")

    print("\n  Note: self-consistency is scorer-free (just a headcount).")
    print("  Best-of-N needs a scorer but works for any output type.")
    print("  They are complementary: SC prunes cheaply; B-o-N verifies quality.")


# ============================================================================
# SECTION 2: EVAL SUITE
# ============================================================================

def _section_eval_suite(model_up: bool):
    """Run a structured eval suite over 4 test cases.

    Cases cover:
      1. calculator tool call — cheap numeric check + trajectory check
      2. fetch_url tool call  — cheap substring check + trajectory check
      3. multi-tool           — trajectory check with 2 expected tools
      4. open-ended prose     — LLM judge only (if model is up)

    All cases use ScriptedLLM agents for determinism so the suite ALWAYS
    passes offline. If the model is up, case 4 gets a real judge score.
    """
    print("\n" + "=" * 70)
    print("SECTION 2 — EVAL SUITE (pass-rate table + trajectory checks)")
    print("=" * 70)

    registry = build_registry()

    # ---- Define scripted decisions for each case ---------------------------

    # Case 1: calculator call
    calc_decisions = [
        {"action": "tool_call", "tool": "calculator", "args": {"expression": "47*89"}},
        {"action": "final_answer", "answer": "47 multiplied by 89 equals 4183."},
    ]

    # Case 2: fetch_url call
    fetch_decisions = [
        {"action": "tool_call", "tool": "fetch_url", "args": {"url": "https://example.com/data"}},
        {"action": "final_answer", "answer": "Fetched https://example.com/data successfully."},
    ]

    # Case 3: multi-tool — calculator then fetch_url
    multi_decisions = [
        {"action": "tool_call", "tool": "calculator", "args": {"expression": "100/4"}},
        {"action": "tool_call", "tool": "fetch_url", "args": {"url": "https://api.example.com"}},
        {"action": "final_answer", "answer": "100 divided by 4 is 25.0. Fetched the API endpoint."},
    ]

    # Case 4: direct prose answer (no tools)
    prose_decisions = [
        {"action": "final_answer",
         "answer": "An agent is a loop that repeatedly thinks (LLM call), acts "
                   "(tool call), and observes (result) until it has a final answer. "
                   "The loop is the reliable part; the model is the smart part."},
    ]

    # ---- Define the 4 EvalCases -------------------------------------------
    cases = [
        EvalCase(
            id="calc_47x89",
            input="What is 47 multiplied by 89? Use the calculator tool.",
            expected="4183",
            match_mode="contains",
            expected_tools=["calculator"],
            rubric="",    # no judge for this case — deterministic check is sufficient
        ),
        EvalCase(
            id="fetch_url",
            input="Fetch the URL https://example.com/data and confirm success.",
            expected="example.com/data",
            match_mode="contains",
            expected_tools=["fetch_url"],
            rubric="",
        ),
        EvalCase(
            id="multi_tool",
            input="Compute 100/4, then fetch https://api.example.com, and summarise.",
            expected="25",
            match_mode="contains",
            expected_tools=["calculator", "fetch_url"],
            rubric="",
        ),
        EvalCase(
            id="prose_agent_def",
            input="In one sentence, explain what an agent loop is.",
            expected="",         # no cheap check — prose can vary
            expected_tools=[],   # no trajectory requirement (direct answer)
            rubric=(
                "The answer must correctly describe an agent as a loop involving "
                "thinking (LLM), acting (tools), and observing (results). "
                "Score 1.0 if all three components are mentioned, 0.5 if two, "
                "0.0 if only one or none."
            ),
        ),
    ]

    # Per-case scripted decisions — each case gets its own ScriptedLLM so
    # there is NO shared state between cases. This is the "fresh context per
    # agent" principle: tests must not bleed into each other.
    decisions_by_case = {
        "calc_47x89":    calc_decisions,
        "fetch_url":     fetch_decisions,
        "multi_tool":    multi_decisions,
        "prose_agent_def": prose_decisions,
    }

    # We need to match the factory to the current case. We use a simple
    # closure counter to cycle through cases in order.
    _case_iter = iter(cases)

    def agent_factory():
        """Return a fresh Agent with the scripted decisions for the next case."""
        case = next(_case_iter)
        llm = ScriptedLLM(decisions_by_case[case.id])
        # state is injected by run_eval_suite after this call — we pass a
        # placeholder here; it gets replaced before agent.run() is called.
        placeholder_state = State(":memory:")
        return Agent(llm, registry, placeholder_state)

    # Reset the iterator for actual use — we consumed one item above for
    # inspection; recreate it properly.
    _case_iter_real = iter(cases)

    def agent_factory_real():
        case = next(_case_iter_real)
        llm = ScriptedLLM(decisions_by_case[case.id])
        placeholder_state = State(":memory:")
        return Agent(llm, registry, placeholder_state)

    # ---- Judge for prose case (if model is up) -----------------------------
    judge_llm = LLM(temperature=0.0) if model_up else None

    if not model_up:
        print("  (Model offline — LLM judge skipped for prose case; judge column = n/a)\n")

    # ---- Run the suite -----------------------------------------------------
    report = run_eval_suite(
        agent_factory=agent_factory_real,
        cases=cases,
        judge_llm=judge_llm,
    )

    return report


# ============================================================================
# SECTION 3: REGRESSION GATE
# ============================================================================

def _section_regression_gate(report_first: dict):
    """Demonstrate the regression gate: baseline → clean second run → simulated regression.

    Uses the report from Section 2 as the first run (baseline establishment).
    Then:
      - Run 2: same cases → clean (gate says no regression, baseline advances).
      - Run 3: modify one case's expected value to force a failure → gate fires.
    """
    print("\n" + "=" * 70)
    print("SECTION 3 — REGRESSION GATE")
    print("=" * 70)

    # ---- Clean up any leftover baseline from a prior demo run ---------------
    if os.path.exists(_BASELINE):
        os.remove(_BASELINE)
        print(f"  (Removed stale baseline from prior run: {_BASELINE!r})\n")

    # ---- Run 1: Section 2's report establishes the baseline -----------------
    print("--- RUN 1: establish baseline ---")
    gate1 = regression_gate(report_first, _BASELINE)
    print(f"  regressed={gate1['regressed']}  "
          f"baseline_established={gate1['baseline_established']}")

    # ---- Run 2: same report → clean, no regression -------------------------
    print("\n--- RUN 2: same report, expect CLEAN ---")
    gate2 = regression_gate(report_first, _BASELINE)
    print(f"  regressed={gate2['regressed']}  details={gate2['details']}")

    # ---- Run 3: simulate a regression by flipping one case to fail ----------
    # We construct a modified report where calc_47x89 now fails.
    # This simulates what happens when a code change breaks a previously-
    # passing case — the gate must catch it before the merge lands.
    print("\n--- RUN 3: simulate regression (flip calc_47x89 to FAIL) ---")

    import copy
    regressed_report = copy.deepcopy(report_first)
    for r in regressed_report["results"]:
        if r["id"] == "calc_47x89":
            r["pass"] = False  # was True, now False — a regression
            # Also simulate a score drop if there was a judge result
            if r.get("judge"):
                r["judge"]["score"] = 0.1
                r["judge"]["pass"] = False
            break

    # Recalculate aggregate stats for the simulated report.
    passed = sum(1 for r in regressed_report["results"] if r["pass"])
    regressed_report["passed"] = passed
    regressed_report["pass_rate"] = passed / regressed_report["total"]

    gate3 = regression_gate(regressed_report, _BASELINE)
    print(f"\n  regressed={gate3['regressed']}  "
          f"details={json.dumps(gate3['details'], indent=4)}")

    if gate3["regressed"]:
        print("\n  [GATE FIRED] Regression detected — merge would be BLOCKED.")
    else:
        print("\n  [GATE CLEAN] No regression.")

    # ---- Clean up baseline file so repeated demo runs start fresh ----------
    # We leave it present so you can inspect it. Comment this out to keep it.
    # os.remove(_BASELINE)


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    print("\n" + "#" * 70)
    print("#  BUNDLE E — EVALS & VERIFICATION DEMO")
    print("#  (runs fully offline; real LLM used if localhost:8080 is up)")
    print("#" * 70)

    # Single reachability check — result flows into all three sections.
    model_up = _model_is_up()
    if model_up:
        print("\n  Local model is UP — using real LLM for generation + judging.")
    else:
        print("\n  Local model is DOWN — using scripted fallback throughout.")

    # ---- Section 1: best-of-N + self-consistency ---------------------------
    _section_best_of_n(model_up)

    # ---- Section 2: eval suite (returns report for section 3) -------------
    report = _section_eval_suite(model_up)

    # ---- Section 3: regression gate ----------------------------------------
    _section_regression_gate(report)

    print("\n" + "#" * 70)
    print("#  DEMO COMPLETE")
    print("#" * 70 + "\n")


if __name__ == "__main__":
    main()
