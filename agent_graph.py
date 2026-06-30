"""
agent_graph.py — Explicit State Machine (the "flow chart on the kitchen wall").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
agent.py runs a free while-loop. It's flexible, but it's opaque: you cannot ask
it "what state are you in right now?", and if the process dies mid-loop you lose
the CONTROL-FLOW position — state.py persisted the data (the messages, the tool
results) but not "we were halfway through reflecting". This module makes the
control flow a first-class, declared object: a graph of named states and the
transitions between them.

  GraphState: the named states an agent moves through — IDLE, PLANNING,
              EXECUTING, REFLECTING, DONE, ERROR.

  GraphNode:  one state plus its handler. The handler is a pure-ish function
              fn(ctx) -> (next_state, ctx_updates). It does some work, declares
              where to go next, and returns any updates to the shared working
              memory. Crucially, a handler NEVER raises — on failure it returns
              (GraphState.ERROR, {"error": "..."}).

  AgentGraph: the machine. You declare nodes (add_node) and edges (add_edge),
              then run() walks the graph from IDLE until DONE / ERROR / step cap.
              The shared ctx dict is the working memory carried between nodes.

  AgentGraph.default(...): builds the standard four-stage agent graph wired with
              the same plan / execute / reflect logic as agent.py, so you get an
              auditable, testable, resumable version of the same behaviour.

Nothing here raises out of a node. The whole point of the (next_state, updates)
contract is that a handler converts its own failure into an ERROR transition the
machine can see and persist — control flow stays inside the graph.

Restaurant analogy: instead of the chef improvising the whole service in their
head (the while-loop), the kitchen manager posts an explicit flow chart on the
wall: "1. take order (IDLE) -> 2. write prep list (PLANNING) -> 3. cook
(EXECUTING) -> 4. quality check (REFLECTING) -> 5. plate and serve (DONE)". Each
station knows exactly its one job and exactly where to pass the ticket next. A
new chef can read the chart and pick up the ticket at whichever station it was
left on — you don't have to restart the dish from scratch.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure Durable Functions: the orchestrator function IS a state machine, and its
execution history is event-sourced and replayed so a crashed orchestration
resumes at the exact step it stopped — control-flow durability, not just data
durability. Azure AI Agent Service gives you a managed run loop but hides the
state machine; Durable Functions exposes it, which is the right comparison for
this module. Logic Apps is the low-code cousin: a visual graph of states and
transitions with built-in checkpointing.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP this is Cloud Workflows (a declared YAML graph of steps with conditional
transitions) or a LangGraph graph running on Vertex AI Agent Engine, where the
graph state is checkpointed to Firestore/Spanner so any worker resumes any run at
the exact node. The closest conceptual match anywhere is Temporal: the workflow
definition is the durable execution unit and the engine replays history to
reconstruct control-flow position after a crash. At DeepMind, long-running agent
workflows that must survive worker churn are modelled as explicit graphs for
exactly the three reasons in the interview angle below — a free while-loop in a
stateless pod can't be resumed at the control-flow level, only the data level.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- The current GraphState is PERSISTED alongside ctx after every transition, not
  just the data. That's the upgrade over agent.py: a crash resumes at the exact
  NODE, not by replaying data through a fresh loop. (This toy persists ctx via
  state.py; the prod version adds a graph_state column to the turn.)
- Each node handler becomes an idempotent, independently-deployable unit. A node
  can run on a different pod from its neighbour; the graph engine routes the ctx
  between them. Nodes are retried independently with their own backoff.
- Edge conditions and the graph topology become CONFIGURATION (YAML/proto), not
  code, so you can change the workflow shape without redeploying the engine — and
  every transition is logged with the condition that fired, for audit.
- The step cap (max_steps) becomes a wall-clock + token DEADLINE on the whole
  run, and per-node timeouts so one hung handler can't pin the run forever.
- The same trace_id flows through every node so one agent run is one trace with a
  span per state transition — you can see exactly which states it passed through.

================================================================================
## INTERVIEW ANGLE
================================================================================
Why a graph over a while-loop? Three reasons, say them in order:

1. AUDITABILITY. With a while-loop you get data checkpoints but not control-flow
   checkpoints — you can see the messages, not "we were in REFLECTING". A graph
   logs which state you're in and exactly which transition fired. Every run is a
   replayable sequence of states.

2. TESTABILITY. Each node is a pure handler fn(ctx) -> (next_state, updates). You
   unit-test a node in isolation — feed it a ctx, assert the next state and the
   updates — without spinning up the whole agent. The while-loop forces you to
   run end-to-end to test any branch.

3. DURABLE EXECUTION. Persist the current graph_state ALONGSIDE ctx and you can
   resume at the exact node after a crash, not just replay data. This is precisely
   what LangGraph, Temporal, and AWS Step Functions implement: the state machine
   IS the durable execution unit. The while-loop's resumability tops out at "redo
   the data"; the graph's reaches "resume the control flow".

Then name the cost honestly: more boilerplate. A four-node graph is a lot of
ceremony for a three-line loop. The trade-off is right when the workflow has
well-defined stages, you need auditability or compliance, or the run is long
enough that restarting from scratch is expensive. For a short ReAct loop with no
durability requirement, the while-loop wins — don't reach for the graph reflexively.
"""

import json
from enum import Enum


# ---------------------------------------------------------------------------
# The state vocabulary
# ---------------------------------------------------------------------------

class GraphState(Enum):
    """The named states an agent moves through. The string values are stable IDs
    — they're what you'd persist in a graph_state column and log on each
    transition, so do not rename the values without a migration."""
    IDLE = "idle"            # entry point: ctx not yet initialised
    PLANNING = "planning"    # one LLM call -> a short numbered plan
    EXECUTING = "executing"  # one ReAct step: think, maybe call a tool, observe
    REFLECTING = "reflecting"  # one LLM call -> critique the answer
    DONE = "done"            # terminal success: persist and return output
    ERROR = "error"          # terminal failure: persist and return error


# ---------------------------------------------------------------------------
# A single node
# ---------------------------------------------------------------------------

class GraphNode:
    """One node in the agent graph: a state plus the handler that runs in it.

    handler: callable(ctx: dict) -> (next_state: GraphState, ctx_updates: dict)
      - ctx is the shared working memory of the graph (a mutable dict passed
        through every node). A handler reads what it needs from ctx and returns
        only the KEYS it wants to change in ctx_updates — the engine merges them.
      - The returned next_state is the handler's PREFERRED next state. The engine
        may still consult declared edges (see AgentGraph._next_state) to allow
        conditional routing on top of the handler's own decision.
      - A handler must NEVER raise. On any failure it returns
        (GraphState.ERROR, {"error": "<what went wrong>"}) so the machine can see
        the failure as a normal transition and persist it.

    label: a human-readable name for logging/auditing ("plan the task").
    """

    def __init__(self, state: GraphState, handler, label: str = ""):
        self.state = state
        self.handler = handler
        self.label = label or state.value

    def run(self, ctx: dict):
        """Invoke the handler defensively so a buggy handler can't crash the run.

        Even though handlers are CONTRACTUALLY forbidden from raising, we belt-and-
        brace it here: a surprise exception is converted into an ERROR transition
        rather than propagating out of the graph. This keeps the never-raises
        guarantee of the whole runtime intact even if one handler misbehaves.
        """
        try:
            next_state, updates = self.handler(ctx)
            return next_state, (updates or {})
        except Exception as e:  # defensive: handlers are meant never to raise
            return GraphState.ERROR, {
                "error": f"node '{self.label}' raised {type(e).__name__}: {e}"
            }


# ---------------------------------------------------------------------------
# The machine
# ---------------------------------------------------------------------------

class AgentGraph:
    """An explicit state machine for an agent.

    Execution follows a declared graph of states and transitions instead of a free
    while-loop. Each node does some work and declares the next state; the engine
    walks from IDLE until DONE / ERROR / the step cap. The ctx dict is the working
    memory threaded through every node:
        {
            "session_id":  str,
            "user_input":  str,
            "plan":        str | None,
            "messages":    list,          # the running conversation
            "tool_calls":  list,          # tools called this turn
            "tool_results": list,         # their results, parallel to tool_calls
            "output":      str | None,    # the final answer once produced
            "error":       str | None,    # set when a node transitions to ERROR
            "step_count":  int,           # transitions executed this run
            "reflected":   bool,          # guards the single reflection pass
        }
    """

    def __init__(self, llm, tools, state_store):
        """
        Args:
            llm:         LLM adapter implementing decide(system, messages) -> dict.
            tools:       ToolRegistry implementing call(name, args, authorized) and
                         list_tools().
            state_store: State (from state.py) implementing save_turn /
                         get_latest_turn — the durable data layer.
        """
        self.llm = llm
        self.tools = tools
        self.state = state_store

        # state -> GraphNode. The handler registry.
        self.nodes: dict = {}
        # state -> list[(to_state, condition)]. condition is fn(ctx) -> bool, or
        # None for an unconditional edge. Edges let you route conditionally on top
        # of a handler's own preferred next_state.
        self.edges: dict = {}

    # -- graph construction -------------------------------------------------

    def add_node(self, graph_state: GraphState, handler, label: str = "") -> "AgentGraph":
        """Register a handler for a state. Returns self for fluent chaining."""
        self.nodes[graph_state] = GraphNode(graph_state, handler, label)
        return self

    def add_edge(self, from_state: GraphState, to_state: GraphState, condition=None) -> "AgentGraph":
        """Add a conditional or unconditional transition. Returns self for chaining.

        condition: fn(ctx) -> bool. The first edge (in declaration order) whose
        condition is truthy fires. None means an unconditional edge — it always
        matches, so declare it LAST among a state's outgoing edges (a fallthrough).
        """
        self.edges.setdefault(from_state, []).append((to_state, condition))
        return self

    def _next_state(self, current: GraphState, ctx: dict) -> GraphState:
        """Pick the next state from current's outgoing edges, in declaration order.

        Returns the to_state of the first edge whose condition is truthy (a None
        condition always matches). If NO edge matches and none was declared, fall
        back to ERROR — an undeclared transition is a graph bug, not a silent
        loop. Edge conditions are evaluated defensively: a condition that raises is
        treated as "did not match" so a buggy predicate can't crash the run.
        """
        for to_state, condition in self.edges.get(current, []):
            if condition is None:
                return to_state
            try:
                if condition(ctx):
                    return to_state
            except Exception:
                # A throwing condition simply doesn't match; try the next edge.
                continue
        # No edge matched — the graph is mis-wired for this ctx. Fail loudly via
        # ERROR rather than spinning or silently stopping.
        return GraphState.ERROR

    # -- execution ----------------------------------------------------------

    def run(self, session_id: str, user_input: str, max_steps: int = 20) -> str:
        """Run the graph from IDLE until DONE, ERROR, or max_steps is exceeded.

        The driver: initialise ctx, then repeatedly run the current node, merge its
        updates into ctx, and follow the handler's preferred next state (or, when
        edges are declared from that state, the first matching edge). Every
        transition increments step_count; max_steps bounds the whole run so a
        mis-wired graph (e.g. an EXECUTING <-> REFLECTING ping-pong) can't run
        forever.

        Returns ctx["output"] on DONE, ctx["error"] on ERROR, or a step-cap
        message if the run never reaches a terminal state. Never raises.

        PROD: after each transition, persist (current_state, ctx) together so a
        crash resumes at the exact node. This toy persists ctx via the DONE/ERROR
        handlers (state.py); the control-flow checkpoint is the prod addition.
        """
        ctx = {
            "session_id": session_id,
            "user_input": user_input,
            "plan": None,
            "messages": [],
            "tool_calls": [],
            "tool_results": [],
            "output": None,
            "error": None,
            "step_count": 0,
            "reflected": False,
        }

        current = GraphState.IDLE

        while ctx["step_count"] < max_steps:
            node = self.nodes.get(current)
            if node is None:
                # No handler registered for this state — a construction bug.
                ctx["error"] = f"no handler registered for state {current.value}"
                current = GraphState.ERROR
                node = self.nodes.get(current)
                if node is None:
                    # Even ERROR has no handler — return the raw error.
                    return ctx["error"]

            print(f"  [graph] state={current.value} step={ctx['step_count']} "
                  f"({node.label})")

            # Run the node; merge its updates into the shared working memory.
            handler_next, updates = node.run(ctx)
            ctx.update(updates)
            ctx["step_count"] += 1

            # Terminal states return immediately after their handler runs (the
            # handler has already persisted via state_store).
            if current == GraphState.DONE:
                return ctx.get("output") or ""
            if current == GraphState.ERROR:
                return ctx.get("error") or "[error: unspecified]"

            # Decide the next state. If edges are declared FROM this state we let
            # them route (conditional control flow lives in the edges); otherwise
            # we trust the handler's returned preference. This lets default() wire
            # the loop-back (REFLECTING -> EXECUTING) as a handler decision while
            # still supporting declarative edges for graphs that prefer them.
            if self.edges.get(current):
                current = self._next_state(current, ctx)
            else:
                current = handler_next

        # Step cap hit without reaching DONE/ERROR — bound the run.
        out = "[stopped: max graph steps reached]"
        self._persist(ctx, output=out, status="complete")
        return out

    # -- persistence helper -------------------------------------------------

    def _persist(self, ctx: dict, output=None, status="active"):
        """Checkpoint the turn's data via state.py. Never raises.

        We derive the turn number from the latest stored turn so resumed runs
        don't collide on (session_id, turn_number). A persistence failure is
        swallowed (printed, not raised) so a dead DB degrades the durability
        guarantee but does not crash the run — same discipline as the rest of the
        runtime.
        """
        try:
            sid = ctx["session_id"]
            latest = self.state.get_latest_turn(sid)
            if latest and not latest.get("output"):
                n = latest["turn_number"]  # still mid-turn: overwrite it
            else:
                n = (latest["turn_number"] + 1) if latest else 1
            self.state.save_turn(
                sid, n,
                input=ctx.get("user_input"),
                llm_decision=None,
                tool_calls=ctx.get("tool_calls"),
                tool_results=ctx.get("tool_results"),
                output=output,
                status=status,
            )
        except Exception as e:
            print(f"  [graph PERSIST WARN] {type(e).__name__}: {e}; not checkpointed.")

    # -- the standard graph -------------------------------------------------

    @classmethod
    def default(cls, llm, tools, state_store, system_prompt="You are a helpful agent.") -> "AgentGraph":
        """Build the standard four-stage agent graph.

        Topology:
            IDLE -> PLANNING -> EXECUTING -> REFLECTING -> DONE
                                    ^___________|  (loop back if inadequate)
                                                |-> ERROR (on a node failure)

        The node handlers reuse the SAME logic as agent.py (plan / ReAct step /
        reflect), so this graph is an auditable, testable, resumable rendering of
        the same behaviour the while-loop produces. Each handler is a closure over
        the graph (for llm/tools/state) and returns (next_state, ctx_updates).
        """
        graph = cls(llm, tools, state_store)

        # Build the system prompt once: base + tool catalogue. (agent.py also folds
        # in context_providers here; the graph keeps it static for clarity.)
        catalogue = json.dumps(tools.list_tools(), indent=2)
        system = f"{system_prompt}\n\nTOOLS YOU CAN CALL:\n{catalogue}"

        # ---- IDLE: initialise the working memory, then plan -------------------
        def _idle(ctx):
            """Seed messages with the user input; transition to PLANNING."""
            ctx["messages"] = [{"role": "user", "content": ctx["user_input"]}]
            return GraphState.PLANNING, {"messages": ctx["messages"]}

        # ---- PLANNING: one LLM call -> a short numbered plan ------------------
        def _planning(ctx):
            """Generate a short plan (mirrors agent._plan) and inject it as an
            assistant note so the EXECUTING steps follow it. On failure, skip the
            plan and proceed — a missing plan degrades to plain ReAct, it doesn't
            fail the turn."""
            planning_system = (
                "You are a planning assistant. Given a task, output ONLY a short "
                "numbered list of steps (1-5 steps) the agent should take to "
                "complete it. Do NOT call any tools. Do NOT give a final answer. "
                'Format: {"action": "final_answer", "answer": "1. ...\\n2. ...\\n3. ..."}'
            )
            decision = llm.decide(
                planning_system,
                [{"role": "user", "content": ctx["user_input"]}],
            )
            plan_text = decision.get("answer", "(no plan produced)")
            print(f"  [graph PLAN]\n{plan_text}")
            messages = list(ctx["messages"])
            messages.append({
                "role": "assistant",
                "content": f"[PLAN I will follow]\n{plan_text}",
            })
            return GraphState.EXECUTING, {"plan": plan_text, "messages": messages}

        # ---- EXECUTING: one ReAct step (think; maybe call a tool; observe) ----
        def _executing(ctx):
            """Run ONE iteration of the ReAct loop, mirroring agent.run's body.

            - One LLM decision.
            - If final_answer: set ctx["output"] and go to REFLECTING.
            - If tool_call: execute the tool, append the observation, loop back to
              EXECUTING for the next step.
            - On a malformed/empty decision: treat the raw text as a final answer
              (matches llm._parse's degrade-to-prose behaviour).
            """
            messages = list(ctx["messages"])
            decision = llm.decide(system, messages)

            if decision.get("action") == "final_answer":
                out = decision.get("answer", "")
                messages.append({"role": "assistant", "content": json.dumps(decision)})
                return GraphState.REFLECTING, {"output": out, "messages": messages}

            if decision.get("action") == "tool_call":
                name = decision.get("tool")
                args = decision.get("args", {})
                # ToolRegistry.call never raises — it returns a structured dict.
                result = tools.call(name, args, authorized=True)

                tool_calls = list(ctx["tool_calls"]) + [{"tool": name, "args": args}]
                tool_results = list(ctx["tool_results"]) + [result]
                messages.append({"role": "assistant", "content": json.dumps(decision)})
                messages.append({
                    "role": "user",
                    "content": f"TOOL_RESULT {name}: {json.dumps(result)}",
                })
                # Loop back: another EXECUTING step with the observation in context.
                return GraphState.EXECUTING, {
                    "tool_calls": tool_calls,
                    "tool_results": tool_results,
                    "messages": messages,
                }

            # Neither action recognised — degrade to treating the answer as final.
            out = decision.get("answer", str(decision))
            return GraphState.REFLECTING, {"output": out, "messages": messages}

        # ---- REFLECTING: one LLM call -> critique the answer ------------------
        def _reflecting(ctx):
            """Critique the answer (mirrors agent._reflect). If adequate -> DONE.
            If inadequate AND we haven't reflected yet -> clear output, inject the
            critique, and loop back to EXECUTING for one more attempt. The
            ctx['reflected'] flag caps this at a single reflection pass — an
            uncapped reflection loop is a cost bomb."""
            answer = ctx.get("output", "")

            reflection_system = (
                "You are a quality-control critic. Given an original task and the "
                "agent's answer, decide if the answer is adequate. Respond with "
                'ONLY JSON: {"adequate": true, "reason": "..."} or '
                '{"adequate": false, "reason": "..."}. '
                "Be strict: if the answer is vague, incomplete, or wrong, say false."
            )
            decision = llm.decide(
                reflection_system,
                [{"role": "user", "content": f"TASK: {ctx['user_input']}\n\nANSWER: {answer}"}],
            )
            raw = decision.get("answer", "{}")
            try:
                critique = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(critique, dict):
                    critique = {"adequate": True, "reason": "(non-dict critique)"}
            except (ValueError, TypeError):
                # Unparseable critique -> treat as adequate, don't loop forever.
                critique = {"adequate": True, "reason": "(could not parse critique)"}

            adequate = critique.get("adequate", True)
            reason = critique.get("reason", "")
            print(f"  [graph REFLECT] adequate={adequate} — {reason}")

            if adequate or ctx.get("reflected"):
                # Good enough, or we've already used our one reflection pass.
                return GraphState.DONE, {}

            # Inadequate and not yet reflected: loop back once with the critique.
            messages = list(ctx["messages"])
            messages.append({
                "role": "user",
                "content": (
                    f"REFLECTION: Your previous answer was inadequate. "
                    f"Reason: {reason}. Please try again and provide a better answer."
                ),
            })
            return GraphState.EXECUTING, {
                "reflected": True,
                "output": None,  # clear the rejected answer
                "messages": messages,
            }

        # ---- DONE: persist and return -----------------------------------------
        def _done(ctx):
            """Terminal success. Persist the turn and stop. The output is read by
            run() from ctx after this handler returns."""
            graph._persist(ctx, output=ctx.get("output"), status="complete")
            print(f"  [graph DONE] output persisted.")
            return GraphState.DONE, {}

        # ---- ERROR: persist the error and return ------------------------------
        def _error(ctx):
            """Terminal failure. Persist whatever we have, tagged failed, and stop.
            The error string is read by run() from ctx after this handler returns."""
            err = ctx.get("error") or "[error: unspecified]"
            graph._persist(ctx, output=f"[ERROR] {err}", status="failed")
            print(f"  [graph ERROR] {err}")
            return GraphState.ERROR, {}

        # Register the nodes. We do NOT declare edges here: each handler returns
        # its own preferred next_state (the loop-back and the conditional routing
        # are decisions the handlers make from ctx). add_edge is available for
        # callers who prefer declarative routing — run() honours edges when present.
        graph.add_node(GraphState.IDLE, _idle, "take order")
        graph.add_node(GraphState.PLANNING, _planning, "write prep list")
        graph.add_node(GraphState.EXECUTING, _executing, "cook")
        graph.add_node(GraphState.REFLECTING, _reflecting, "quality check")
        graph.add_node(GraphState.DONE, _done, "plate and serve")
        graph.add_node(GraphState.ERROR, _error, "abort and report")

        return graph
