"""
parallel_tools.py — Fan-Out Tool Execution (the "all stations fire at once").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
The agent loop calls one tool at a time: ask the model, run a tool, observe,
repeat. But sometimes the model knows it needs THREE independent things at once
— look up the weather, fetch the calendar, read the inbox — and there is no
reason to do them one after another. This module fires them all concurrently and
collects every result before handing back to the loop.

  parallel_invoke(registry, tool_calls)  — fan-out: launch all tool calls in a
                                            thread pool, fan-in: gather results
                                            in the ORIGINAL order.
  make_parallel_tool_result_message(...)  — fold the list of results into one
                                            TOOL_RESULT message for the model.

Like the rest of the runtime, nothing here raises. A tool that fails surfaces as
{"ok": False, "error": "..."} sitting in its slot in the result list — the loop
observes a failure exactly the way it observes a single failed tool call.

Restaurant analogy: instead of the chef cooking the starter, then the main, then
the dessert in sequence, the chef calls "fire table six!" and the grill, the
sauté station, and the pastry section all start at once. The plates come back at
different times, but the chef waits at the pass until all three are ready, then
sends them out together. The table waits for the SLOWEST dish, not the sum of
all three.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure Durable Functions "fan-out/fan-in" pattern — an orchestrator function
spawns N activity functions in parallel and awaits them all (Task.WhenAll). Azure
AI Agent Service parallel tool calling does the same at the model layer: a single
model turn can emit multiple tool_calls, and the runtime dispatches them
concurrently rather than serially. The thread pool here is the toy stand-in for
that concurrent dispatch.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP, this is asyncio.gather over Vertex AI function calls, or Cloud Workflows
parallel steps fanning out to multiple Cloud Run / Cloud Functions backends.
Vertex AI Gemini supports parallel function calling natively — one model response
can request several tools, and the agent runtime dispatches them concurrently.
At DeepMind, each tool is a separate microservice on its own pod with its own
SLO, so fan-out is genuinely parallel network I/O, not threads sharing a CPU.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- The ThreadPoolExecutor disappears. These are network calls, so you use
  asyncio.gather (or anyio task groups) — non-blocking I/O, not OS threads. A
  thread per in-flight tool call does not scale to 1000s of concurrent agents.
- Each tool call gets its own per-tool TIMEOUT and the gather has an overall
  DEADLINE. One hung tool must not pin the fan-in forever; a late result is
  cancelled and surfaces as a timeout error in its slot.
- Partial failure is the norm, not the exception: with N independent tools, the
  question is "how many must succeed?" — all-or-nothing, best-effort, or quorum.
  That policy lives here (or in the gateway), never in the model.
- Each fanned-out call carries the same trace_id (with a distinct span_id) so the
  whole fan-out shows up as one parent span with N children in the trace.
- The pool/concurrency cap becomes a per-tenant quota enforced by the gateway, so
  one agent's 50-way fan-out can't starve the tool fleet for everyone else.

================================================================================
## INTERVIEW ANGLE
================================================================================
This is the "parallelization" workflow — one of Anthropic's five agent patterns
(prompt chaining, routing, parallelization, orchestrator-workers, evaluator-
optimizer). The headline number: with fan-out, latency is the SLOWEST tool, not
the SUM of all tools. Three 200ms calls run sequentially cost 600ms; fanned out
they cost ~200ms. The catch is that the tools must be INDEPENDENT — if tool B
needs tool A's output, you cannot parallelise them, and a model that fans out
dependent calls will get garbage.

Then make the scale point: in a toy you reach for threads; in production these
are async network calls (asyncio.gather) because at 1000s of agents you cannot
afford an OS thread per in-flight call. And the hard part is not the fan-out — it
is the FAN-IN policy: timeouts, partial failure, and "how many must succeed".
"""

import concurrent.futures
import json


def parallel_invoke(registry, tool_calls, authorized=True):
    """Fire multiple tool calls concurrently and collect all results in order.

    Args:
        registry:    A ToolRegistry (must implement call(name, args, authorized)).
        tool_calls:  list of {"tool": <name>, "args": {...}}. Order is preserved
                     in the returned list regardless of completion order.
        authorized:  Passed through to each registry.call(). PROD: the gateway
                     decides authorization per call, not a single shared flag.

    Returns:
        list of {"tool": <name>, "args": {...}, "result": {...}} in the SAME
        order as tool_calls. Each result is whatever registry.call() returns —
        {"ok": True, "result": ...} or {"ok": False, "error": "..."}.

    Never raises. A tool that blows up inside its handler is already turned into
    a structured error by registry.call(); a tool call malformed at THIS layer
    (e.g. missing "tool" key) also degrades to an {"ok": False, ...} slot rather
    than aborting the whole fan-out.

    PROD: in production these are async network calls — you'd use asyncio.gather
    with per-call timeouts and an overall deadline, not a thread pool. The thread
    pool is the toy approximation that gives genuine concurrency for tool handlers
    that release the GIL (network/IO-bound), which is exactly what real tools are.
    """
    calls = list(tool_calls or [])
    if not calls:
        return []

    # Pre-size the results list so we can drop each result into its ORIGINAL
    # index — the thread pool completes calls out of order, but the loop needs
    # results aligned to the calls it requested.
    results = [None] * len(calls)

    def _run_one(index, call):
        """Invoke one tool call; return (index, result_record). Never raises."""
        name = (call or {}).get("tool")
        args = (call or {}).get("args", {}) or {}
        if not name:
            # Malformed call at the fan-out layer — surface as a structured error
            # in its slot, exactly like a tool failure, so the loop can observe it.
            record = {"tool": name, "args": args,
                      "result": {"ok": False, "error": "missing 'tool' in parallel call"}}
            return index, record
        # registry.call() already never raises — it returns a structured dict.
        result = registry.call(name, args, authorized=authorized)
        return index, {"tool": name, "args": args, "result": result}

    # Pool size is capped at 8: enough to overlap a realistic fan-out, small
    # enough not to spawn a thread per call for a 50-way fan-out. PROD: this cap
    # is a per-tenant concurrency quota enforced by the gateway, not a constant.
    max_workers = min(len(calls), 8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, i, c) for i, c in enumerate(calls)]
        # as_completed lets us drain in completion order; we place each result by
        # its original index so the returned list is in REQUEST order (fan-in).
        for future in concurrent.futures.as_completed(futures):
            # future.result() can only raise if _run_one itself raised, which it
            # is written never to do — but we belt-and-brace it so a surprise
            # exception still degrades to a structured error rather than crashing.
            try:
                index, record = future.result()
                results[index] = record
            except Exception as e:  # defensive: _run_one is meant never to raise
                # We cannot recover the index here, so fill the first empty slot.
                for i, slot in enumerate(results):
                    if slot is None:
                        results[i] = {"tool": None, "args": {},
                                      "result": {"ok": False,
                                                 "error": f"{type(e).__name__}: {e}"}}
                        break

    return results


def make_parallel_tool_result_message(results):
    """Fold a list of parallel results into ONE TOOL_RESULT message for the model.

    The agent loop feeds tool results back to the model as observation messages.
    For a fan-out we want a SINGLE compact message listing every tool and its
    result, so the model sees the whole batch in one observation rather than N
    separate turns.

    Args:
        results: list of {"tool": <name>, "args": {...}, "result": {...}} as
                 returned by parallel_invoke().

    Returns:
        A single string, e.g.:
            PARALLEL_TOOL_RESULTS:
              add: {ok: true, result: 3}
              echo: {ok: true, result: hello}

    PROD: the format is illustrative. In production you'd hand the model a
    structured array of tool_result blocks (one per call, each tagged with the
    tool_call_id it answers) so the model can match results to the calls it made.
    The flat string here keeps the toy readable.
    """
    lines = ["PARALLEL_TOOL_RESULTS:"]
    for record in (results or []):
        name = record.get("tool")
        result = record.get("result", {})
        # Compact the result dict into a "{ok: true, result: 3}"-style summary
        # rather than full JSON, so a wide fan-out stays scannable in the prompt.
        ok = result.get("ok")
        if ok:
            payload = result.get("result")
            lines.append(f"  {name}: {{ok: true, result: {_compact(payload)}}}")
        else:
            err = result.get("error", "unknown error")
            lines.append(f"  {name}: {{ok: false, error: {err}}}")
    return "\n".join(lines)


def _compact(value):
    """Render a result payload compactly for the observation message.

    Strings pass through unquoted; everything else is JSON-serialised so dicts and
    lists stay unambiguous. Keeps the parallel result block human-readable without
    losing structure for non-string payloads.
    """
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)
