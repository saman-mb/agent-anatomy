"""
trace.py — OTel-style span tracing + token/cost accounting.

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Imagine every step the agent takes gets a sticky note: what happened, when it
started, when it ended, and how long it took. SpanTracer sticks those notes in a
tree — the agent turn is the trunk; each LLM call and tool call is a branch.

After the run you can print the whole tree and instantly see which branch took the
longest, how many tokens the LLM consumed, and how much that call cost you.

It's a flight data recorder that runs WHILE the plane is flying — zero extra
lines needed in the cockpit (agent.py).

Restaurant analogy: the expediter's docket board. Every station (LLM call, tool
call) gets a timestamped docket when the order lands and a "done" stamp when it
ships. At end-of-service the head chef reads the board to see which station was
the bottleneck and what the evening cost in ingredients. The board is NOT part of
any station — it just watches.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure Monitor + Application Insights. You'd instrument with the OpenTelemetry
Python SDK (opentelemetry-sdk) and export spans to an OTLP endpoint that Azure
Monitor consumes. In that world:
  - trace_id and span_id are 128-bit/64-bit hex strings (W3C TraceContext).
  - Parent-child is expressed via the parent_id field on each span.
  - The GenAI semantic conventions (below) are the standard attribute names, so
    every LLM-aware backend (Langfuse, Arize, Azure AI Inference) understands them
    without custom parsing.
  - Cost accounting moves to the gateway: Azure OpenAI returns
    usage.prompt_tokens / completion_tokens in the response; the gateway sums
    them per-tenant and emits a meter to Azure Cost Management.

Managed equivalents for the observability backend:
  - Langfuse (open-source, self-hostable)
  - Arize Phoenix (open-source)
  - Azure Monitor / Application Insights (managed, OTLP ingestion)
  - GCP Cloud Trace (managed, OTLP ingestion)
  - Datadog APM (managed, OTLP ingestion)
  Any of these accept standard OTLP spans — you just change the OTLP endpoint
  URL, not the instrumentation code.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP, Cloud Trace ingests OTLP spans directly and correlates them across Cloud
Run, GKE, and Vertex AI endpoints using the W3C traceparent header; Cloud
Monitoring receives the token and cost metrics as custom time-series via the
OpenTelemetry GenAI conventions. Vertex AI Agent Engine provides built-in
tracing for agent sessions so per-step spans are captured without manual
instrumentation. At DeepMind, a trace_id is propagated in every service hop's
HTTP header — LLM gateway, tool service, safety classifier, state DB — with
per-step spans carrying token counts and cost so any engineer can attribute
latency and spend to the exact step that caused it.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
  - trace_id propagation becomes CRITICAL. When the agent pod calls the LLM
    gateway, the tool service, the safety classifier, and the state DB, each hop
    receives the same trace_id in an HTTP header (W3C traceparent). A SRE can
    find a single user request across 8 different services in seconds.
  - Spans are NOT stored in memory like this. They are batched and sent to a
    collector (OTel Collector) which fans them out to a trace backend (Jaeger,
    Tempo, Cloud Trace). In-memory trees would OOM a pod handling 10k turns/hr.
  - Token accounting is done at the GATEWAY, not in the agent. The model serving
    layer returns real token counts (prompt + completion) in every response
    envelope; the gateway accumulates them per-tenant and pushes them to a
    billing/quota system. The agent never estimates — it reads the authoritative
    number from the API response.
  - Sampling: at full scale you don't record every span for every turn. A head-
    based sampler (e.g. 1% of all traces) or a tail-based sampler (100% of traces
    with errors, 1% of healthy ones) keeps storage costs sane while preserving
    debuggability for the important cases.

================================================================================
## INTERVIEW ANGLE
================================================================================
Two key points:
1. "Per-step spans with a shared trace_id let you reconstruct the full causal
   chain of one agent turn across every service it touched — without them you have
   logs from 8 services with no way to join them to a single request."
2. "Cost accounting at the span level (not just per-turn totals) tells you WHICH
   step is expensive — usually it's one long planning call or a fat tool response
   that bloats the next prompt. You can't optimise what you can't attribute."

OpenTelemetry GenAI semantic conventions (draft as of 2024):
  https://opentelemetry.io/docs/specs/semconv/gen-ai/
  Key attribute names used here (prefixed gen_ai.*):
    gen_ai.system          — "openai" | "gemini" | "anthropic" | …
    gen_ai.request.model   — model name
    gen_ai.usage.input_tokens  — prompt token count
    gen_ai.usage.output_tokens — completion token count
    gen_ai.operation.name  — "chat" | "embeddings" | …
"""

import time
import uuid


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------
# PROD NOTE: this is a ROUGH approximation — ~4 characters per token is a
# rule of thumb for English text with GPT-style BPE tokenisers. In production
# you read the authoritative counts from the API response:
#   - OpenAI/Azure OpenAI: response.usage.prompt_tokens + completion_tokens
#   - Gemini: response.usage_metadata.prompt_token_count + candidates_token_count
#   - Anthropic: response.usage.input_tokens + output_tokens
# The gateway should aggregate them and emit them as a metric; the agent pod
# never needs to estimate when it can read the truth from the response envelope.
_CHARS_PER_TOKEN = 4


def _estimate_tokens(text: str) -> int:
    """Rough token count: len(text) // 4.

    Good enough for cost attribution in a demo and for catching gross
    regressions (e.g. a context window leak that triples prompt size).
    In prod, replace with the API's reported usage.
    """
    if not text:
        return 0
    return max(1, len(text) // _CHARS_PER_TOKEN)


# ---------------------------------------------------------------------------
# Span data structure
# ---------------------------------------------------------------------------

class Span:
    """One timed event in the agent's execution.

    Mirrors the OpenTelemetry Span model (simplified):
      - trace_id:   propagated from the root — the same value stitches all spans
                    from ONE agent request, even across services.
      - span_id:    unique to this operation (uuid4 hex).
      - parent_id:  the span_id of the enclosing span, or None for the root.
      - name:       semantic name, e.g. "agent.turn", "llm.decide", "tool.calculator".
                    GenAI convention: prefix LLM spans with "gen_ai." in prod.
      - attributes: arbitrary key/value metadata. In prod these are the OTel
                    gen_ai.* attribute names.
      - start_ns / end_ns: wall-clock from time.perf_counter_ns() — nanoseconds
                    give sub-millisecond resolution without floating-point drift.
    """

    def __init__(self, trace_id: str, span_id: str, parent_id: str | None,
                 name: str, attributes: dict):
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_id = parent_id
        self.name = name
        self.attributes = attributes          # arbitrary key/value pairs

        # Timing — perf_counter_ns() is monotonic; safe for duration arithmetic.
        self.start_ns: int = time.perf_counter_ns()
        self.end_ns: int | None = None

        # Token + cost accumulators (filled in by SpanTracer._close).
        self.tokens_in: int = 0   # prompt / input tokens
        self.tokens_out: int = 0  # completion / output tokens
        self.cost_usd: float = 0.0

        # Child spans (populated by SpanTracer when a span's parent closes).
        # We build the tree in-memory after all spans are closed, not during.
        self.children: list["Span"] = []

    @property
    def duration_ms(self) -> float:
        """Wall-clock duration in milliseconds. None if span is still open."""
        if self.end_ns is None:
            return 0.0
        return (self.end_ns - self.start_ns) / 1_000_000

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    def close(self):
        """Mark the span as finished."""
        self.end_ns = time.perf_counter_ns()


# ---------------------------------------------------------------------------
# SpanTracer — the main public API
# ---------------------------------------------------------------------------

class SpanTracer:
    """Collects OTel-style spans as the agent loop fires tracer events.

    Usage — pass an instance directly as the tracer= kwarg; SpanTracer is
    callable (__call__) so it satisfies the Agent.run signature:

        tracer = SpanTracer()
        agent.run(session_id, user_input, tracer=tracer)
        tracer.print_tree()
        summary = tracer.summary()

    The tracer property (a bound method) can also be passed explicitly if you
    prefer the more explicit form:

        agent.run(session_id, user_input, tracer=tracer.tracer)

    Both forms are equivalent.

    Pricing model
    -------------
    price_per_1k_in  — USD per 1,000 INPUT tokens (default: GPT-4o-mini class)
    price_per_1k_out — USD per 1,000 OUTPUT tokens

    PROD: read these from a config service keyed on model name so the accounting
    stays accurate as you swap models. The gateway often does this for you.
    """

    def __init__(self, price_per_1k_in: float = 0.00015,
                 price_per_1k_out: float = 0.00060):
        # Per-1k pricing in USD. Defaults approximate GPT-4o-mini (2024).
        # In prod: look up by model name from a pricing table so cost is always
        # accurate when you switch models.
        self._price_in = price_per_1k_in    # $/1k input tokens
        self._price_out = price_per_1k_out  # $/1k output tokens

        # trace_id: ONE uuid4 per SpanTracer instance = one "request" in OTel
        # terminology. In prod this is a 128-bit hex string propagated in the
        # W3C traceparent header so every downstream service can attach to the
        # same trace. Here it's a uuid4 hex because we have no network.
        self.trace_id: str = uuid.uuid4().hex

        # Flat list of all spans in creation order.
        # We build the parent→children tree lazily in print_tree().
        self._spans: list[Span] = []

        # Stack of open span_ids — used to determine the current parent.
        # This mimics the OTel Context propagation model where the "active span"
        # is stored in a context variable (threading.local in sync code,
        # contextvars.ContextVar in async code). Here a simple stack works because
        # agent.py's event sequence is strictly nested (turn > llm > tool).
        self._stack: list[str] = []

        # The root "agent.turn" span — opened on the first event, closed on "final".
        self._turn_span: Span | None = None

        # Running totals accumulated across all spans.
        self._total_tokens_in: int = 0
        self._total_tokens_out: int = 0
        self._total_cost: float = 0.0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open(self, name: str, attributes: dict | None = None) -> Span:
        """Open a new span as a child of the current top-of-stack span."""
        parent_id = self._stack[-1] if self._stack else None
        span = Span(
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:16],   # 64-bit span_id (OTel convention)
            parent_id=parent_id,
            name=name,
            attributes=attributes or {},
        )
        self._spans.append(span)
        self._stack.append(span.span_id)
        return span

    def _close(self, span: Span, tokens_in: int = 0, tokens_out: int = 0):
        """Close a span, compute cost, and pop the stack."""
        span.close()

        # Token accounting
        span.tokens_in = tokens_in
        span.tokens_out = tokens_out

        # Cost = (input_tokens / 1000) * price_in + (output_tokens / 1000) * price_out
        # This is the standard formula every LLM billing dashboard uses.
        span.cost_usd = (
            (tokens_in  / 1000) * self._price_in +
            (tokens_out / 1000) * self._price_out
        )

        # Roll up to the running totals.
        self._total_tokens_in  += tokens_in
        self._total_tokens_out += tokens_out
        self._total_cost       += span.cost_usd

        # Pop the stack — the span that was "active" is now closed.
        if self._stack and self._stack[-1] == span.span_id:
            self._stack.pop()

    # ------------------------------------------------------------------
    # Tracer callable — the public seam the agent loop calls
    # ------------------------------------------------------------------

    def __call__(self, event: str, payload) -> None:
        """Handle one tracer event from Agent.run.

        This IS the callable that gets passed as tracer= to Agent.run.
        Making SpanTracer itself callable (via __call__) means:
            tracer = SpanTracer()
            agent.run(sid, msg, tracer=tracer)   # ← works directly
        Both this and the .tracer property route to this method.

        Event contract (from agent.py):
            "resume"       payload = {"turn": int, "steps_done": int}
            "plan"         payload = {"plan": str}
            "llm_decision" payload = decision dict (action, tool/answer, args)
            "tool_result"  payload = {"tool": str, "result": dict}
            "final"        payload = <answer str>
        """
        if event == "resume":
            # A resumed turn — the agent is picking up from a checkpoint.
            # We still open a turn span so the resumed portion is fully traced.
            # PROD: you'd link the new trace to the original via a "follows_from"
            # relationship (OTel SpanKind.CONSUMER or a Link object) so the
            # continuation is discoverable from the original trace.
            self._turn_span = self._open("agent.turn", {
                "resumed": True,
                "steps_already_done": payload.get("steps_done", 0),
                "turn_number": payload.get("turn", 1),
            })

        elif event == "plan":
            # Planning phase (Bundle D) — a brief span to attribute the cost of
            # the planning LLM call separately from the main loop calls.
            plan_text = payload.get("plan", "")
            span = self._open("agent.plan", {"plan_length_chars": len(plan_text)})
            self._close(span,
                        tokens_in=_estimate_tokens(plan_text),
                        tokens_out=_estimate_tokens(plan_text))

        elif event == "llm_decision":
            # The model just produced a decision. We open and immediately close
            # an "llm.decide" span because we have no before-call hook in the
            # tracer interface — we only see the result. In prod you'd wrap the
            # llm.decide() call with an explicit start/end span so you measure
            # actual model latency. Here duration_ms reflects the wall-clock time
            # between the previous event and this one, which is a reasonable proxy.
            #
            # OTel GenAI semantic conventions (gen_ai.*):
            #   gen_ai.operation.name  = "chat"
            #   gen_ai.system          = "openai" | "gemini" | …
            #   gen_ai.request.model   = model name (unknown here, no API access)
            #   gen_ai.usage.input_tokens  = prompt token count
            #   gen_ai.usage.output_tokens = completion token count
            #   gen_ai.response.finish_reason = "stop" | "tool_calls" | …

            # Make sure we have a turn span even if "resume" wasn't fired
            # (happens on the very first turn — no resume event precedes it).
            if self._turn_span is None:
                self._turn_span = self._open("agent.turn", {"turn_number": 1})

            action = payload.get("action", "unknown")
            tool_name = payload.get("tool", "")
            answer_text = payload.get("answer", "")

            # Estimate: input is everything seen so far (approximated by the
            # action dict serialised), output is the decision itself.
            import json as _json
            decision_text = _json.dumps(payload)

            span = self._open("llm.decide", {
                # OTel GenAI semantic convention attributes
                "gen_ai.operation.name": "chat",
                "gen_ai.response.action": action,
                # tool name or empty string for final_answer
                "gen_ai.response.tool": tool_name,
                # finish reason maps to: "tool_calls" or "stop"
                "gen_ai.response.finish_reason": (
                    "tool_calls" if action == "tool_call" else "stop"
                ),
            })
            # Rough token split: input ~ the prompt context (estimated as
            # decision_text length since we don't have prompt text here),
            # output ~ the JSON decision the model emitted.
            self._close(span,
                        tokens_in=_estimate_tokens(decision_text),
                        tokens_out=_estimate_tokens(answer_text or tool_name))

        elif event == "tool_result":
            # A tool has been called and returned. We open a child span under
            # the current turn (which is on the stack). The tool name becomes
            # part of the span name so traces are self-describing:
            #   agent.turn
            #     llm.decide   (action=tool_call)
            #     tool.calculator
            #     llm.decide   (action=tool_call)
            #     tool.fetch_url
            #     llm.decide   (action=final_answer)
            tool_name = payload.get("tool", "unknown")
            result = payload.get("result", {})

            import json as _json
            result_text = _json.dumps(result)

            span = self._open(f"tool.{tool_name}", {
                # Standard OTel attributes for tool/function calls:
                "tool.name": tool_name,
                "tool.ok": result.get("ok", False),
                # Capture the error message if present for alerting.
                "tool.error": result.get("error", ""),
            })
            # Tools don't consume LLM tokens; their result text becomes PART OF
            # the next prompt (adding to future input tokens). We track the result
            # size as "tokens_out" of the tool span (what the tool produced) and
            # zero input tokens (tool calls are not billed per-token by the tool
            # itself — only by the LLM that reads the result next turn).
            self._close(span,
                        tokens_in=0,
                        tokens_out=_estimate_tokens(result_text))

        elif event == "final":
            # The turn is complete. Close the root turn span.
            answer_text = payload if isinstance(payload, str) else str(payload)
            if self._turn_span is not None and self._turn_span.end_ns is None:
                # Don't double-count: the final answer tokens were already
                # counted in the llm.decide span for action=final_answer.
                # We store the answer length as metadata only.
                self._turn_span.attributes["answer_length_chars"] = len(answer_text)
                self._close(self._turn_span, tokens_in=0, tokens_out=0)

    @property
    def tracer(self):
        """Alternate way to get the callable for passing to Agent.run.

        Equivalent to passing the SpanTracer instance itself (via __call__),
        but explicit: agent.run(sid, msg, tracer=span_tracer.tracer)
        """
        return self.__call__

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def _build_tree(self) -> list[Span]:
        """Attach children to parent spans. Returns the list of root spans."""
        by_id: dict[str, Span] = {s.span_id: s for s in self._spans}
        roots: list[Span] = []
        for span in self._spans:
            # Reset children in case build_tree is called multiple times.
            span.children = []
        for span in self._spans:
            if span.parent_id and span.parent_id in by_id:
                by_id[span.parent_id].children.append(span)
            else:
                roots.append(span)
        return roots

    def print_tree(self) -> None:
        """Render the span tree to stdout with indentation, durations, and cost.

        Example output:
            [agent.turn]  342.1 ms  | 0 tok  $0.0000
              [llm.decide]  45.2 ms  | 38 tok  $0.0000
              [tool.calculator]  1.1 ms  | 12 tok  $0.0000
              [llm.decide]  41.8 ms  | 42 tok  $0.0000
              [tool.fetch_url]  0.4 ms  | 8 tok  $0.0000
              [llm.decide]  40.3 ms  | 20 tok  $0.0000

        The indentation reflects the parent/child relationship.
        Duration is wall-clock (perf_counter_ns difference).
        Tokens = tokens_in + tokens_out for that span only.
        Cost = (tokens_in * price_in + tokens_out * price_out) / 1000.
        """
        print("\n" + "=" * 70)
        print(f"SPAN TREE   trace_id={self.trace_id}")
        print("=" * 70)

        def _render(span: Span, depth: int):
            indent = "  " * depth
            dur = f"{span.duration_ms:6.1f} ms"
            tok = f"{span.total_tokens:4d} tok"
            cost = f"${span.cost_usd:.6f}"
            ok_flag = ""
            if "tool.ok" in span.attributes:
                ok_flag = " [OK]" if span.attributes["tool.ok"] else " [ERR]"
            print(f"{indent}[{span.name}]{ok_flag}  {dur}  | {tok}  {cost}")

            # Show key attributes inline (not all — only the interesting ones).
            interesting = {"gen_ai.response.action", "gen_ai.response.tool",
                           "tool.error", "resumed", "plan_length_chars"}
            for k, v in span.attributes.items():
                if k in interesting and v:
                    print(f"{indent}  .{k} = {v!r}")

            for child in span.children:
                _render(child, depth + 1)

        roots = self._build_tree()
        for root in roots:
            _render(root, 0)

        print("-" * 70)
        print(f"TOTALS: {len(self._spans)} spans  |  "
              f"{self._total_tokens_in + self._total_tokens_out} tokens "
              f"(in={self._total_tokens_in} out={self._total_tokens_out})  |  "
              f"${self._total_cost:.6f}")
        print("=" * 70 + "\n")

    def summary(self) -> dict:
        """Return a machine-readable summary dict.

        Returns:
            dict with keys:
                trace_id      (str)  — the W3C-style trace identifier for this run
                spans         (int)  — total number of spans collected
                total_ms      (float)— wall-clock of the root span (or sum of roots)
                total_tokens  (int)  — total tokens estimated across all spans
                tokens_in     (int)  — input tokens only
                tokens_out    (int)  — output tokens only
                total_cost    (float)— estimated cost in USD
        """
        roots = self._build_tree()
        # Total wall-clock: sum of root span durations (usually just one root).
        total_ms = sum(r.duration_ms for r in roots)
        return {
            "trace_id": self.trace_id,
            "spans": len(self._spans),
            "total_ms": round(total_ms, 2),
            "total_tokens": self._total_tokens_in + self._total_tokens_out,
            "tokens_in": self._total_tokens_in,
            "tokens_out": self._total_tokens_out,
            "total_cost": round(self._total_cost, 8),
        }
