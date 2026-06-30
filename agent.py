"""
agent.py — The Orchestration Loop (the "kitchen workflow"). THE CORE.

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
The engine. It takes a user message and runs the perceive -> think -> act ->
observe loop:
  - PERCEIVE: read the message (and any tool results so far)
  - THINK:    ask the model for a decision (llm.decide)
  - ACT:      if the decision is a tool call, run it (tools.call)
  - OBSERVE:  feed the tool result back in, then loop
It stops when the model returns a final_answer (or hits a step limit). After
EVERY step it checkpoints to state.save_turn, so a crash loses at most one step.

NEW (Bundle A): two optional seams are now threaded through the loop:
  hooks           — a HookRegistry (from hooks.py) that can BLOCK or MODIFY
                    things at five fixed points (before_llm, before_tool,
                    after_tool, before_final, after_turn). If hooks=None the
                    loop behaves exactly as before — no change to existing callers.
  context_providers — list of callables fn(user_input, messages) -> str|None
                    whose text is appended to the system prompt. Used for
                    RAG/skills injection without coupling the loop to any
                    specific retrieval system. If None, _system() behaves
                    exactly as before.

NEW (Bundle D): two optional planning/reflection seams:
  enable_planning   — BEFORE the main loop, call the model once to produce a
                      short numbered plan for the task (plan-and-execute pattern).
                      The plan is injected as an assistant note so the ReAct loop
                      steps follow it. Defaults to False; existing callers are
                      completely unaffected.
  enable_reflection — AFTER producing a final_answer, call the model once more
                      to critique its own answer against the original task. If
                      the critique says "inadequate", the loop runs one extra
                      time (capped). Defaults to False.

Restaurant analogy: the kitchen workflow. Chef tastes (perceive), decides the
next move (think), grabs a knife or pan (act), tastes again (observe), repeats
until the plate is ready. It's the same small loop over and over — the
intelligence is in the chef (model), the discipline is in the loop.

The health inspector (hooks) can halt any station at any time. The specials
board (context_providers) tells the chef about today's seasonal ingredients
before they start cooking.

Planning is the sous-chef who writes a prep list before service: "1) mise en
place 2) build the sauce 3) plate". The chef still improvises step-by-step, but
the prep list keeps them on track. Reflection is the head chef tasting the plate
before it leaves the pass and sending it back if it's wrong.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Agent Service (the managed loop, threads, tool routing, and state) vs.
building it yourself like this. Managed = less control but batteries included
(threads, runs, tool invocation, retries). Hand-rolled = you own the loop, which
is what you want when the loop logic IS your product — which it is at DeepMind.

The hook seams correspond to Azure APIM policies (inbound/outbound) and Azure AI
Content Safety checks — both of which are injected around the model call, not
baked into the model itself.

Azure's Semantic Kernel "Planner" is the managed equivalent of enable_planning:
it generates a plan as a first-class object before the agent executes.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
Vertex AI Agent Engine (managed agent runtime, formerly Reasoning Engine) plus
ADK for the orchestration loop — the fully managed alternative to hand-rolling
this while-loop, with built-in state, tool routing, and retries. DeepMind does
not hand the loop to a managed service: the loop logic IS the product, so it is
owned, versioned, and operated internally rather than delegated to a platform.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- This loop runs in a stateless pod. It holds NO state between steps in memory;
  everything goes through state.py, so any pod can resume any session.
- The model/tool/sandbox calls become network hops with timeouts, retries, and
  circuit breakers; a hung tool must not pin the loop forever (hence max_steps
  and, in prod, per-step deadlines).
- 1000s of these loops run in parallel; coordination (rate limits, budgets,
  fairness) lives in the gateways the loop calls, not in the loop itself.
- Hooks become async calls to a policy sidecar; context_providers become calls
  to a shared retrieval service (vector DB, BM25 index). Both use the same
  trace_id so a single agent turn is traceable end-to-end across all seams.
- Planning/reflection add extra model calls per turn: at scale, count them as
  part of your per-turn token budget and gate them on task complexity (e.g. only
  plan for tasks whose estimated step count > threshold).

================================================================================
## INTERVIEW ANGLE
================================================================================
Say it plainly: an agent is a while-loop around a model that can call tools and
observe results. The platform's job is to make that loop reliable — checkpoint
every step, bound it with a step limit and deadlines, and keep it stateless so
it's resumable and horizontally scalable. The model is the smart part; the loop
is the dependable part. Most production failures are loop/seam failures, not
model failures.

The two new seams (hooks, context_providers) are the extensibility story: you
can add safety policy (hooks) or knowledge retrieval (context_providers) without
ever touching the loop itself. That's the right layering — the loop is stable
infrastructure; everything that changes frequently plugs in at a seam.

Three paradigms for the loop, compared in one breath:
  - ReAct (default, enable_planning=False, enable_reflection=False):
      The model interleaves Thought + Action + Observation in a single loop.
      No upfront plan; the model improvises step by step. Simple, cheap, but can
      wander on multi-step tasks.
  - Plan-and-Execute (enable_planning=True):
      One planning call upfront produces a numbered plan; the ReAct loop then
      executes it. The plan gives the model a scaffolded roadmap and reduces
      meandering on tasks with 5+ steps. Extra cost: one model call before the
      loop. Risk: the plan can be wrong; the loop must still handle surprises.
  - Reflexion (enable_reflection=True, from Shinn et al. 2023):
      After a final answer, a critique call asks "was this adequate?". If not,
      the agent loops once more with the critique as additional context — a form
      of self-correction without human feedback. Extra cost: one model call after
      the loop (plus possibly one more loop iteration). Risk: cost blowup if the
      done condition is never met; must cap iterations.
"""

import json

import parallel_tools  # same-directory module; fan-out tool execution helpers


class Agent:
    def __init__(self, llm, tools, state, system_prompt="You are a helpful agent.",
                 max_steps=8, auto_authorize=True,
                 hooks=None, context_providers=None,
                 enable_planning=False, enable_reflection=False,
                 parallel_tools=False):
        """
        Args:
            llm:               LLM adapter (must implement decide(system, messages) -> dict).
            tools:             ToolRegistry (must implement call(name, args, authorized) -> dict
                               and list_tools() -> list).
            state:             State store (must implement save_turn / get_latest_turn).
            system_prompt:     Base instruction string prepended to the system section.
            max_steps:         Hard ceiling on loop iterations per turn. PROD: also add
                               per-step wall-clock deadlines.
            auto_authorize:    If True, passes authorized=True to every tool call. PROD:
                               the gateway decides authorization, not this flag.
            hooks:             Optional HookRegistry (from hooks.py). If None (default),
                               all hook seams are no-ops — existing callers are unaffected.
                               SEAM: this is where safety policy plugs in.
            context_providers: Optional list of callables with signature:
                                 fn(user_input: str, messages: list) -> str | None
                               Each is called once at the start of a turn; non-None
                               return values are appended to the system prompt (one
                               per line, separated from the base prompt). Useful for
                               RAG retrieval, session metadata, skill manifests, etc.
                               SEAM: this is where knowledge retrieval plugs in.
            enable_planning:   If True, make ONE extra LLM call before the main loop
                               to generate a short numbered plan. The plan is injected
                               into the message history as an assistant note, guiding
                               the subsequent ReAct steps. Defaults False — existing
                               callers are 100% unaffected. This implements the
                               "Plan-and-Execute" pattern (vs pure ReAct).
                               PROD: gate on task complexity (skip for trivial tasks)
                               to avoid paying the extra model call on every turn.
            enable_reflection: If True, make ONE extra LLM call AFTER a final_answer
                               to critique the answer against the original task. If the
                               critique deems the answer inadequate, the agent runs one
                               more pass (capped at 1 reflection loop). Implements a
                               simplified version of the "Reflexion" pattern
                               (Shinn et al. 2023). Defaults False — existing callers
                               are 100% unaffected.
                               PROD: always cap the reflection loop and budget the extra
                               token cost; an uncapped reflection loop is a cost bomb.
            parallel_tools:    If True, a decision with action="parallel_calls" fans
                               its tool calls out CONCURRENTLY via parallel_tools.py
                               (ThreadPoolExecutor) and observes them as a single
                               combined TOOL_RESULT. If False (default), the same
                               "parallel_calls" decision still works but executes the
                               calls SEQUENTIALLY — so the feature degrades safely and
                               existing single tool_call callers are 100% unaffected.
                               This is the "fan-out" workflow pattern: the bottleneck
                               is the slowest tool, not the sum of all tools.
                               PROD: the fan-out is asyncio.gather over independent
                               microservices, each with its own timeout and SLO; the
                               thread pool is the toy approximation.
        """
        self.llm = llm
        self.tools = tools
        self.state = state
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.auto_authorize = auto_authorize  # PROD: the gateway decides, not us

        # SEAM: hook pipeline — None means "no hooks, behave as before".
        # Type: hooks.HookRegistry | None
        self.hooks = hooks

        # SEAM: context providers — None means "no extra context, behave as before".
        # Type: list[Callable[[str, list], str | None]] | None
        self.context_providers = context_providers or []

        # Bundle D: plan-and-execute + reflexion flags.
        # Both default False so all existing callers (main.py, other bundles) are
        # unaffected. They are purely additive.
        self.enable_planning = enable_planning
        self.enable_reflection = enable_reflection

        # SEAM: fan-out tool execution. False means a "parallel_calls" decision
        # falls back to sequential execution — the toy still works, it just
        # doesn't overlap. True routes through parallel_tools.parallel_invoke.
        self.parallel_tools = parallel_tools

    def _system(self, user_input=None, messages=None):
        """Build the system prompt: base + tool catalogue + context providers.

        The tool catalogue gives the model runtime capability discovery — it knows
        what tools exist from the prompt, not from training. That is what makes
        new tools available with zero model retraining.

        SEAM — context_providers: each callable is passed (user_input, messages)
        and may return a string to append. This is the RAG/skills injection point:
        a retriever can look up relevant documents and add them here, a skills
        registry can list available sub-agents, a session store can inject user
        preferences. The loop doesn't care what they return — it just concatenates.

        PROD: context_providers run in parallel (asyncio.gather / ThreadPoolExecutor)
        with per-provider timeouts. A slow retriever must not stall the whole turn.
        """
        # Base prompt + tool catalogue (unchanged from original behaviour).
        catalogue = json.dumps(self.tools.list_tools(), indent=2)
        prompt = f"{self.system_prompt}\n\nTOOLS YOU CAN CALL:\n{catalogue}"

        # SEAM: append contributions from context providers.
        # Each callable gets the user input and current messages so it can do
        # query-dependent retrieval (not just static context injection).
        for provider in self.context_providers:
            try:
                contribution = provider(user_input, messages or [])
                if contribution:
                    prompt += f"\n\n{contribution}"
            except Exception as e:
                # A broken context provider degrades gracefully — it does not
                # abort the turn. PROD: emit a metric so the retrieval team is
                # alerted; a silent failure here is a capability gap.
                print(f"  [CONTEXT PROVIDER WARN] provider error ({type(e).__name__}: {e}); skipped.")

        return prompt

    # ------------------------------------------------------------------
    # Bundle D helpers: planning and reflection.
    # Both are PURE additions — no existing code paths call them unless
    # the corresponding flag is True.
    # ------------------------------------------------------------------

    def _plan(self, user_input, system):
        """Ask the model to produce a short numbered plan for the task.

        This is the "plan" half of Plan-and-Execute. We make a single LLM call
        with a planning-specific system prompt that asks for a numbered list of
        steps only — no tool calls, no final answer yet. The plan text is
        returned so the caller can inject it into the message history as an
        assistant note before the main ReAct loop starts.

        Restaurant analogy: the sous-chef writes a prep list before the doors
        open. The chef doesn't cook from it line-by-line, but it keeps them from
        forgetting the third component when the pass gets busy.

        PROD: the plan itself can be persisted alongside the turn so you can
        audit whether the agent followed its own plan, and tune the planning
        prompt per task category.
        """
        # A focused planning prompt — we want a numbered plan, nothing else.
        planning_system = (
            "You are a planning assistant. Given a task, output ONLY a short "
            "numbered list of steps (1-5 steps) the agent should take to complete "
            "it. Do NOT call any tools. Do NOT give a final answer. Just the plan. "
            "Format: {\"action\": \"final_answer\", \"answer\": \"1. ...\n2. ...\n3. ...\"}"
        )
        # We call decide() using the planning prompt; we only look at the answer
        # field — any tool_call the model might produce here is ignored.
        decision = self.llm.decide(planning_system, [{"role": "user", "content": user_input}])
        plan_text = decision.get("answer", "(no plan produced)")
        print(f"  [PLAN] Generated plan:\n{plan_text}")
        return plan_text

    def _reflect(self, user_input, answer, system):
        """Critique the agent's own answer against the original task.

        This is a simplified Reflexion pass (Shinn et al. 2023). We ask the model
        to assess whether the answer adequately addresses the task. The critique
        prompt returns ONLY a JSON with {"adequate": true/false, "reason": "..."}.
        If adequate=false, the caller re-runs the main loop once more (capped)
        with the critique injected as context.

        Restaurant analogy: the head chef tastes the plate before it leaves the
        pass. If something is off, it goes back to the station — but only once,
        because the table is waiting and perfection is the enemy of on-time.

        PROD: log the critique and the original answer together; over time this
        corpus trains a reward model for the agent's self-evaluation quality.
        """
        reflection_system = (
            "You are a quality-control critic. Given an original task and the "
            "agent's answer, decide if the answer is adequate. Respond with ONLY "
            "JSON: {\"adequate\": true, \"reason\": \"...\"} "
            "or {\"adequate\": false, \"reason\": \"...\"}. "
            "Be strict: if the answer is vague, incomplete, or wrong, say false."
        )
        messages = [
            {"role": "user", "content": f"TASK: {user_input}\n\nANSWER: {answer}"}
        ]
        decision = self.llm.decide(reflection_system, messages)
        # The model may return a final_answer wrapping the JSON critique, or a
        # raw JSON object. Parse either form gracefully.
        raw = decision.get("answer", "{}")
        try:
            import json as _json
            critique = _json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            critique = {"adequate": True, "reason": "(could not parse critique)"}
        print(f"  [REFLECT] Critique: adequate={critique.get('adequate')} — {critique.get('reason', '')}")
        return critique

    def run(self, session_id, user_input=None, tracer=lambda *a: None):
        """Run (or RESUME) one turn to completion. Resumable because the loop's
        entire state is reconstructed from the last checkpoint, not memory.

        Hook seams (all no-ops when self.hooks is None):
          before_llm   — fires before every model call; may modify prompt/messages
                         or short-circuit the turn with a final answer.
          before_tool  — fires before every tool execution; may deny or modify args.
          after_tool   — fires after every tool execution; may modify the result.
          before_final — fires before the final answer is persisted/returned;
                         may redact or replace the answer.
          after_turn   — fires once after the turn completes; observe-only.
        """
        latest = self.state.get_latest_turn(session_id)
        # RESUME: latest turn exists but never produced an output -> continue it.
        if latest and not latest.get("output"):
            n = latest["turn_number"]
            user_input = latest["input"]
            calls = latest.get("tool_calls") or []
            results = latest.get("tool_results") or []
            messages = self._rebuild(user_input, calls, results)
            tracer("resume", {"turn": n, "steps_done": len(calls)})
        else:
            n = (latest["turn_number"] + 1) if latest else 1
            calls, results = [], []
            messages = [{"role": "user", "content": user_input}]

        # Build the system prompt including any context-provider contributions.
        # We pass user_input + messages so providers can do query-dependent retrieval.
        system = self._system(user_input, messages)

        # ---- Bundle D: PLANNING SEAM (before the main loop) ------------------
        # When enable_planning=True, make ONE upfront model call to generate a
        # short numbered plan. Inject the plan as an assistant message so the
        # model treats it as its own prior thinking — this is the Plan-and-Execute
        # pattern. The plan is NOT persisted as a separate entity here; it lives
        # in the message list for this turn only. If you need it auditable, persist
        # it alongside the turn in _save (PROD: add a 'plan' column to turns).
        if self.enable_planning and user_input:
            plan_text = self._plan(user_input, system)
            # Inject as an assistant note so the model "remembers" it planned this.
            messages.append({
                "role": "assistant",
                "content": f"[PLAN I will follow]\n{plan_text}"
            })
            tracer("plan", {"plan": plan_text})
        # ----------------------------------------------------------------------

        for _ in range(self.max_steps):

            # ---- HOOK SEAM: before_llm ----------------------------------------
            # The hook may modify the system prompt / messages (e.g. hardening
            # reminder after an injection attempt) or abort with a final answer
            # (e.g. hard refusal). When hooks is None, this block is skipped.
            if self.hooks is not None:
                hook_verdict = self.hooks.run_before_llm(system, messages)
                if hook_verdict.get("abort"):
                    # Short-circuit: use the hook's answer as the final answer.
                    out = hook_verdict.get("answer", "[aborted by hook]")
                    print(f"  [HOOK before_llm] ABORT — returning hook answer directly.")
                    self._save(session_id, n, user_input, None, calls, results,
                               output=out, status="complete")
                    tracer("final", out)
                    # Fire after_turn for audit even on abort.
                    self._fire_after_turn(session_id, n, user_input, calls, results, out)
                    return out
                # Apply any prompt/message modifications from the hook.
                if "system" in hook_verdict:
                    system = hook_verdict["system"]
                if "messages" in hook_verdict:
                    messages = hook_verdict["messages"]
            # -------------------------------------------------------------------

            decision = self.llm.decide(system, messages)          # THINK
            self._save(session_id, n, user_input, decision, calls, results)  # CHECKPOINT
            tracer("llm_decision", decision)

            if decision.get("action") == "final_answer":
                out = decision.get("answer", "")

                # ---- HOOK SEAM: before_final ----------------------------------
                # The output guardrail. Runs before the answer is persisted or
                # returned. May redact secrets, PII, or block entirely.
                if self.hooks is not None:
                    final_verdict = self.hooks.run_before_final(out)
                    if final_verdict.get("blocked"):
                        print(f"  [HOOK before_final] BLOCKED — answer replaced.")
                    if "answer" in final_verdict:
                        out = final_verdict["answer"]
                # --------------------------------------------------------------

                # ---- Bundle D: REFLECTION SEAM (after final_answer) -----------
                # When enable_reflection=True, ask the model to critique its own
                # answer. If the critique says "not adequate", inject the critique
                # back into messages and continue the main loop for ONE more pass.
                # We use a simple boolean flag (_reflected) to ensure we never
                # do this more than once — an uncapped reflection loop is a cost
                # bomb in production.
                # This is bounded reflexion: the cost is at most 2 extra model
                # calls (critique + one more turn) per turn where the answer is
                # deemed inadequate.
                if self.enable_reflection and not getattr(self, "_reflected", False):
                    critique = self._reflect(user_input, out, system)
                    self._reflected = True  # cap: only one reflection pass
                    if not critique.get("adequate", True):
                        # Answer was inadequate — inject critique and loop once more.
                        reason = critique.get("reason", "answer was inadequate")
                        print(f"  [REFLECT] Answer inadequate — looping once more.")
                        messages.append({"role": "assistant",
                                         "content": json.dumps(decision)})
                        messages.append({"role": "user",
                                         "content": (
                                             f"REFLECTION: Your previous answer was "
                                             f"inadequate. Reason: {reason}. "
                                             f"Please try again and provide a better answer."
                                         )})
                        # Do NOT return — continue the for loop for one more step.
                        continue
                    # else: critique says adequate, fall through to persist+return.
                # If we get here: either reflection is off, or the critique was
                # adequate, or we already used our one reflection pass.
                self._reflected = False  # reset for future turns on the same agent
                # --------------------------------------------------------------

                self._save(session_id, n, user_input, decision, calls, results,
                           output=out, status="complete")          # CHECKPOINT
                tracer("final", out)

                # ---- HOOK SEAM: after_turn ------------------------------------
                # Observe-only; fires after the turn is complete and persisted.
                self._fire_after_turn(session_id, n, user_input, calls, results, out)
                # --------------------------------------------------------------

                return out

            if decision.get("action") == "tool_call":              # ACT
                name = decision.get("tool")
                args = decision.get("args", {})

                # ---- HOOK SEAM: before_tool -----------------------------------
                # The policy enforcement point for tool calls. A deny verdict
                # synthesises a failed ToolResult without running the tool — the
                # loop observes a failure the same way it would a real tool error.
                # A modify verdict swaps the args; the original args are not used.
                if self.hooks is not None:
                    tool_verdict = self.hooks.run_before_tool(name, args)
                    if tool_verdict.get("decision") == "deny":
                        reason = tool_verdict.get("reason", "denied by policy")
                        # Synthesise a denial result — the tool was NOT called.
                        result = {"ok": False, "error": f"[POLICY DENIED] {reason}"}
                        calls.append({"tool": name, "args": args})
                        results.append(result)
                        messages.append({"role": "assistant", "content": json.dumps(decision)})
                        messages.append({"role": "user",   # OBSERVE the denial
                                         "content": f"TOOL_RESULT {name}: {json.dumps(result)}"})
                        self._save(session_id, n, user_input, decision, calls, results)
                        tracer("tool_result", {"tool": name, "result": result})
                        continue  # let the model decide what to do after the denial

                    if tool_verdict.get("decision") == "modify":
                        # Swap in the sanitised args before calling the tool.
                        args = tool_verdict.get("args", args)
                # --------------------------------------------------------------

                result = self.tools.call(name, args, authorized=self.auto_authorize)

                # ---- HOOK SEAM: after_tool ------------------------------------
                # May inspect or modify the tool result (e.g. strip sensitive
                # fields from an API response before the model sees them).
                if self.hooks is not None:
                    modified = self.hooks.run_after_tool(name, args, result)
                    if modified:
                        result = modified
                # --------------------------------------------------------------

                calls.append({"tool": name, "args": args})
                results.append(result)
                messages.append({"role": "assistant", "content": json.dumps(decision)})
                messages.append({"role": "user",       # OBSERVE
                                 "content": f"TOOL_RESULT {name}: {json.dumps(result)}"})
                self._save(session_id, n, user_input, decision, calls, results)  # CHECKPOINT
                tracer("tool_result", {"tool": name, "result": result})

            elif decision.get("action") == "parallel_calls":        # ACT (fan-out)
                # ---- FAN-OUT / FAN-IN -----------------------------------------
                # The model asked for SEVERAL tools at once. We run them all,
                # collect every result, and observe them as ONE combined message.
                # ## INTERVIEW ANGLE: parallel tool calls are the "fan-out"
                # pattern — the bottleneck is the slowest tool, not the sum of all
                # tools. Three independent 200ms calls cost ~200ms fanned out vs
                # ~600ms sequentially. The catch: the tools must be INDEPENDENT.
                # ---------------------------------------------------------------
                calls_list = decision.get("calls", [])

                # The model's request itself is one assistant turn in the history,
                # regardless of how the calls are executed below.
                messages.append({"role": "assistant", "content": json.dumps(decision)})

                # Build the list of (possibly hook-modified) calls to execute, and
                # synthesise denial results for any the before_tool hook rejects.
                # We fire before_tool for EVERY call in the batch — fan-out does
                # not get to skip policy. denials[i] is non-None when call i was
                # denied (its result is pre-decided and we won't invoke the tool).
                exec_calls = []        # calls that survive the policy gate
                exec_indexes = []      # their positions in calls_list
                pre_results = [None] * len(calls_list)  # denial results, by index
                for i, call in enumerate(calls_list):
                    cname = (call or {}).get("tool")
                    cargs = (call or {}).get("args", {}) or {}
                    if self.hooks is not None:
                        verdict = self.hooks.run_before_tool(cname, cargs)
                        if verdict.get("decision") == "deny":
                            reason = verdict.get("reason", "denied by policy")
                            pre_results[i] = {"ok": False,
                                              "error": f"[POLICY DENIED] {reason}"}
                            continue
                        if verdict.get("decision") == "modify":
                            cargs = verdict.get("args", cargs)
                    exec_calls.append({"tool": cname, "args": cargs})
                    exec_indexes.append(i)

                # Run the surviving calls — concurrently if parallel_tools is on,
                # sequentially otherwise. Either path produces a list aligned to
                # exec_calls, which we then scatter back into the original order.
                if self.parallel_tools:
                    # PROD: parallel_invoke uses a thread pool here; in production
                    # this is asyncio.gather over independent tool microservices.
                    fanned = parallel_tools.parallel_invoke(
                        self.tools, exec_calls, authorized=self.auto_authorize)
                else:
                    # Fallback: same calls, run one at a time. Same observable
                    # result, just no overlap — the feature degrades safely.
                    fanned = []
                    for c in exec_calls:
                        r = self.tools.call(c["tool"], c["args"],
                                            authorized=self.auto_authorize)
                        fanned.append({"tool": c["tool"], "args": c["args"], "result": r})

                # Fire after_tool per executed call (may modify each result), then
                # place every record back into its original slot in results_list.
                results_list = [None] * len(calls_list)
                for slot, record in zip(exec_indexes, fanned):
                    cresult = record.get("result")
                    if self.hooks is not None:
                        modified = self.hooks.run_after_tool(
                            record.get("tool"), record.get("args", {}), cresult)
                        if modified:
                            cresult = modified
                    results_list[slot] = {"tool": record.get("tool"),
                                          "args": record.get("args", {}),
                                          "result": cresult}
                # Fill in the denied slots so order and length match calls_list.
                for i, denial in enumerate(pre_results):
                    if denial is not None:
                        c = calls_list[i] or {}
                        results_list[i] = {"tool": c.get("tool"),
                                           "args": c.get("args", {}) or {},
                                           "result": denial}

                # Append every (call, result) pair to the turn's running history,
                # exactly as the single tool_call path does for one pair.
                for record in results_list:
                    calls.append({"tool": record["tool"], "args": record["args"]})
                    results.append(record["result"])
                    tracer("tool_result",
                           {"tool": record["tool"], "result": record["result"]})

                # OBSERVE: one combined message when fanning out, individual
                # messages when sequential — mirrors how each mode would naturally
                # surface results to the model.
                if self.parallel_tools:
                    messages.append({"role": "user",
                                     "content": parallel_tools.make_parallel_tool_result_message(results_list)})
                else:
                    for record in results_list:
                        messages.append({"role": "user",
                                         "content": f"TOOL_RESULT {record['tool']}: {json.dumps(record['result'])}"})

                self._save(session_id, n, user_input, decision, calls, results)  # CHECKPOINT

        out = "[stopped: max steps reached]"
        self._save(session_id, n, user_input, None, calls, results,
                   output=out, status="complete")
        tracer("final", out)
        self._fire_after_turn(session_id, n, user_input, calls, results, out)
        return out

    def _fire_after_turn(self, session_id, n, user_input, calls, results, output):
        """Helper: fire the after_turn hook with a summary record.

        The record is a snapshot of the completed turn for audit/observe hooks.
        It mirrors the shape stored in state.py so hooks can cross-reference.
        PROD: write denied events to a separate tamper-evident audit stream, not
        just the state DB, so the agent can't hide its own misconduct.
        """
        if self.hooks is None:
            return
        record = {
            "session_id": session_id,
            "turn_number": n,
            "input": user_input,
            "tool_calls": calls,
            "tool_results": results,
            "output": output,
        }
        self.hooks.run_after_turn(record)

    def _rebuild(self, user_input, calls, results):
        msgs = [{"role": "user", "content": user_input}]
        for c, r in zip(calls, results):
            msgs.append({"role": "assistant", "content": json.dumps(
                {"action": "tool_call", "tool": c["tool"], "args": c["args"]})})
            msgs.append({"role": "user",
                         "content": f"TOOL_RESULT {c['tool']}: {json.dumps(r)}"})
        return msgs

    def _save(self, sid, n, inp, decision, calls, results, output=None, status="active"):
        self.state.save_turn(sid, n, input=inp, llm_decision=decision,
                             tool_calls=calls, tool_results=results,
                             output=output, status=status)
