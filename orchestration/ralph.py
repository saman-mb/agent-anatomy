"""
ralph.py — The Autonomous Loop ("Ralph" / brute-force progress).

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Ralph is the simplest possible autonomous agent strategy: run the agent, check
if we're done, if not run it again. That's the whole thing.

The name "Ralph" (or sometimes "Ralph Wiggum" after the Simpsons character who
just keeps doing the same thing obliviously) describes this brute-force outer
loop. It's not fancy. It doesn't track its own plan or learn from mistakes. It
just re-runs the agent in a while-loop and lets STATE be the memory.

Here's what makes Ralph surprisingly effective:
  - Each iteration the agent can READ the state from the previous iteration
    (via state.get_latest_turn) and build on it.
  - If the task is "write a report: first gather facts, then outline, then draft,
    then refine", Ralph runs the agent 4+ times; each time the agent picks up
    where the last one left off (because it reads its prior output from state).
  - You don't need to decompose the task upfront — the agent does that naturally
    by making incremental progress each iteration.
  - The done_check is YOUR safety valve. You define what "done" means; Ralph
    stops as soon as it's True.

Restaurant analogy: Ralph is the restaurant's closing checklist runner. After
service, he walks through the kitchen every 10 minutes: still not clean? Run
through the checklist again. Done? Lock up and go home. He's not creative — he
just keeps running the loop until someone tells him it's done.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure Logic Apps or Durable Functions "while-not-done" orchestration. In Durable
Functions, the equivalent is the "Eternal Orchestration" pattern: the orchestrator
function checks a condition, runs an activity if not done, and reschedules itself.
Azure adds: durable execution (the orchestrator survives host restarts), built-in
history/replay, and external event triggers (e.g. a human approval unblocks the
loop). Ralph is the simplest possible teaching version of this.

"""

import uuid


def ralph_run(agent, task: str, done_check, max_iters: int = 10,
              session_id: str = None, tracer=None) -> dict:
    """Run an agent in a loop until done_check returns True or max_iters is hit.

    Each iteration:
      1. Run agent.run(session_id, task) -> output string.
      2. Re-read the latest persisted turn from state (so done_check can inspect
         the DURABLE state, not just the in-memory output string).
      3. Call done_check(output, latest_turn) -> bool.
      4. If True: stop and return {"done": True, "iterations": i, "final": output}.
      5. If False and i < max_iters: loop.
      6. If max_iters reached: return {"done": False, "iterations": max_iters, "final": output}.

    Why re-read state in step 2? Because done_check should check the DURABLE
    record, not just the current string. This matters when the agent writes
    structured data to state (e.g. a JSON blob with a "progress" field) that
    the done_check knows how to parse. The done_check is your semantic definition
    of completeness; give it the richest possible view.

    Context isolation vs continuity: the agent runs on the SAME session_id each
    iteration. This means each new turn is added to the same session, so the
    agent's get_latest_turn() call at the top of Agent.run() will see the
    previous iteration's output. The agent builds on its own prior work.
    This is the "durable memory across iterations" property that makes Ralph
    effective. If you DON'T want continuity, pass a fresh session_id each time.

    Args:
        agent:       An Agent instance (already configured with llm, tools, state).
        task:        The task description. Passed to agent.run() on every iteration.
                     The agent re-reads its prior state each time, so it won't
                     blindly repeat itself if it can see what it already did.
        done_check:  Callable(output: str, latest_turn: dict | None) -> bool.
                     Return True when the task is complete. Keep it cheap — it
                     runs on every iteration.
        max_iters:   Hard cap on iterations. The only safety net if done_check
                     is broken. PROD: also track total token spend and cap that.
        session_id:  Optional session ID to use. If None, a new session is
                     created. Pass an existing session_id to resume from prior
                     state (useful for re-entering a stalled ralph_run).
        tracer:      Optional callable(event: str, payload: dict) for observability.
                     Receives "iteration_start", "iteration_done", and "ralph_done".

    Returns:
        dict with keys:
            "done":       bool — True if done_check returned True before max_iters.
            "iterations": int  — Number of iterations actually executed.
            "final":      str  — The last output string from agent.run().
            "session_id": str  — The session_id used (useful for audit/resume).
    """
    if tracer is None:
        tracer = lambda event, payload: None   # no-op default

    # Use a provided session or create a fresh one.
    # A fresh session means the agent starts with no prior turns — a clean slate.
    # A provided session means the agent picks up where a previous ralph_run left off.
    if session_id is None:
        session_id = agent.state.new_session()
        print(f"  [RALPH] New session: {session_id}")
    else:
        print(f"  [RALPH] Resuming session: {session_id}")

    last_output = ""
    for i in range(1, max_iters + 1):
        print(f"\n  [RALPH] Iteration {i}/{max_iters} | session={session_id}")
        tracer("iteration_start", {"iteration": i, "session_id": session_id})

        # Run the agent. The agent internally calls state.get_latest_turn() to
        # see its own prior output — this is how it builds on previous work.
        last_output = agent.run(session_id, task)
        print(f"  [RALPH] Iteration {i} output: {repr(last_output[:80])}...")

        # Re-read the persisted turn — give done_check the full durable record.
        latest_turn = agent.state.get_latest_turn(session_id)
        tracer("iteration_done", {
            "iteration": i,
            "output": last_output,
            "latest_turn": latest_turn,
        })

        # Check the done condition.
        if done_check(last_output, latest_turn):
            print(f"  [RALPH] Done after {i} iteration(s). done_check returned True.")
            tracer("ralph_done", {"done": True, "iterations": i, "final": last_output})
            return {
                "done": True,
                "iterations": i,
                "final": last_output,
                "session_id": session_id,
            }

        print(f"  [RALPH] Not done yet. Continuing...")

    # Max iterations hit without done_check returning True.
    # This is the cost safety net. Log a warning so it's visible in prod.
    print(f"  [RALPH] WARNING: max_iters={max_iters} reached without done. "
          f"done_check never returned True.")
    tracer("ralph_done", {"done": False, "iterations": max_iters, "final": last_output})
    return {
        "done": False,
        "iterations": max_iters,
        "final": last_output,
        "session_id": session_id,
    }
