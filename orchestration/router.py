"""
router.py — Complexity-Aware Model Router (the "right cook for the dish").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Not every question needs your best model. "What's 2+2?" and "echo this back" are
trivial — a small, fast, cheap model answers them perfectly. "Debug this race
condition" or "prove this lemma" need the big, slow, expensive model. This router
LOOKS at each request, GUESSES how hard it is, and sends it to the right model.

  classify(messages)        — "simple" or "complex", from a cheap heuristic
                              (length + keyword scan of the last user message).
  decide(system, messages)  — same interface as LLM.decide(), so it's a DROP-IN
                              replacement. Picks the model, calls it, tags the
                              decision with which model answered for tracing.

This is DIFFERENT from the gateway's fallback. The gateway switches models when
one FAILS (reactive reliability). The router switches models on purpose, by
COMPLEXITY, before anything fails (proactive cost/latency optimisation). You
typically stack them: route first, then let the gateway add retries on top.

Restaurant analogy: the head chef glancing at each order ticket and deciding who
cooks it. A side of toast goes to the commis (fast model) — no point tying up the
sous-chef. A seven-course tasting menu goes to the sous-chef (powerful model).
The expeditor (gateway.py) still stands at the pass handling problems; the router
just makes sure the right cook got the ticket in the first place.

================================================================================
3. AT SCALE (1000s of agent instances)
================================================================================
At thousands of instances, the complexity-aware router becomes a distributed
classification and dispatch system:

  ROUTER SERVICE — The classifier runs as a standalone microservice, not
  in-process. Agents send their request to the router; the router returns
  which model endpoint to call. This centralises routing logic — update the
  policy once, all agents follow it immediately.

  TRAINED CLASSIFIER — The keyword heuristic is replaced by a small, fast ML
  model (distilled BERT, logistic regression on embeddings) deployed as its
  own service. It scores complexity in <10ms. The model is retrained on
  labelled request/response pairs from production traffic.

  LOAD BALANCING — Each model tier (fast, powerful) sits behind a load
  balancer with per-endpoint health checks. If a powerful-model pod is slow,
  traffic shifts to healthy pods. Auto-scaling triggers on queue depth or
  latency, not just CPU.

  POLICY ENGINE — Routing rules live in a policy engine (OPA, Cedar). Rules
  are per-tenant: "tenant A always uses model X", "tenant B's free tier gets
  the fast model only". Changes propagate in seconds without redeployment.

  COST ATTRIBUTION — Every routed request is tagged with tenant_id, model,
  and token count. A streaming pipeline (Kafka -> Flink/Spark) aggregates
  cost per tenant in near-real-time. Alerts fire when a tenant approaches
  their budget.

The heuristic here is the teaching version. At scale, the router is a
classifier service in front of a model fleet.

"""

import json


# Keywords that signal a complex/reasoning task regardless of how SHORT the
# prompt is — "prove the theorem" is five words but needs the powerful model.
_DEFAULT_CODE_KEYWORDS = [
    "code", "implement", "debug", "algorithm", "math", "proof", "analyse",
]


class ModelRouter:
    """Routes each request to a fast or powerful model by estimated complexity.

    Implements the same contract as LLM.decide() — decide(system, messages) -> dict
    — so it is a DROP-IN replacement anywhere an llm is expected, including the
    Agent constructor. The agent loop never knows routing happened.

    Args:
        fast_llm:        LLM adapter for SIMPLE queries (cheaper / faster / smaller).
                         Must implement decide(system, messages).
        powerful_llm:    LLM adapter for COMPLEX queries (smarter / slower / bigger).
                         Must implement decide(system, messages).
        token_threshold: Estimated token count of the last user message above which
                         the query is routed to powerful_llm. Default 80. PROD: a
                         trained classifier replaces this length heuristic.
        code_keywords:   Words that force the powerful model regardless of length
                         (code/maths/reasoning triggers). Defaults to a sensible
                         set; pass your own to tune the routing policy.

    Example:
        router = ModelRouter(fast_llm=SmallLLM(), powerful_llm=BigLLM())
        agent  = Agent(router, registry, state)   # drop-in: no other change
    """

    def __init__(self, fast_llm, powerful_llm, token_threshold=80, code_keywords=None):
        self.fast_llm = fast_llm
        self.powerful_llm = powerful_llm
        self.token_threshold = token_threshold
        # Lower-case once up front so classify() can do a cheap substring scan.
        self.code_keywords = [k.lower() for k in
                              (code_keywords if code_keywords is not None
                               else _DEFAULT_CODE_KEYWORDS)]

        # Routing counters exposed for demo/testing and cost attribution.
        self._fast_calls = 0
        self._powerful_calls = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, messages):
        """Classify the request as "simple" or "complex" from a cheap heuristic.

        We look only at the LAST user message — that's the live query; earlier
        turns are context. Two signals route a query to "complex":
          1. LENGTH: estimated token count above token_threshold. Long prompts
             tend to carry more to reason about.
          2. KEYWORDS: any code/maths/reasoning keyword present, regardless of
             length — a short "debug this" still needs the powerful model.

        Token estimate is words * 1.35 (a rough BPE rule of thumb: tokens slightly
        outnumber words). Crude but fast — and the router must be far cheaper than
        the call it's routing, or it defeats its own purpose.

        PROD: replace with a trained difficulty classifier. Length is a weak proxy;
        a 5-word prompt can be the hardest query you'll see all day.
        """
        text = self._last_user_text(messages)
        lowered = text.lower()

        # Signal 2 (keywords) first — it's the override that ignores length.
        for keyword in self.code_keywords:
            if keyword in lowered:
                return "complex"

        # Signal 1 (length): words * 1.35 ≈ tokens.
        word_count = len(text.split())
        estimated_tokens = word_count * 1.35
        if estimated_tokens > self.token_threshold:
            return "complex"

        return "simple"

    def decide(self, system, messages):
        """Drop-in LLM.decide(): classify, route to the right model, tag the result.

        Picks fast_llm for "simple", powerful_llm for "complex", calls its
        decide(), and stamps the returned decision with "_routed_to": "fast" |
        "powerful" so a tracer can see which tier served the turn. The underscore
        prefix marks it as runtime metadata, not part of the model's decision
        contract — the agent loop ignores unknown keys.
        """
        kind = self.classify(messages)
        if kind == "complex":
            self._powerful_calls += 1
            decision = self.powerful_llm.decide(system, messages)
            routed_to = "powerful"
        else:
            self._fast_calls += 1
            decision = self.fast_llm.decide(system, messages)
            routed_to = "fast"

        # Tag for tracing. Defensive: if a model adapter returned something that
        # isn't a dict, wrap it so we don't crash the loop trying to annotate it.
        if isinstance(decision, dict):
            decision["_routed_to"] = routed_to
        else:
            decision = {"action": "final_answer", "answer": str(decision),
                        "_routed_to": routed_to}
        return decision

    def stats(self):
        """Routing counters for cost attribution and demo assertions.

        Returns a dict:
            fast_calls     — queries routed to the fast/cheap model
            powerful_calls — queries routed to the powerful/expensive model
            total_calls    — sum of both
        """
        return {
            "fast_calls": self._fast_calls,
            "powerful_calls": self._powerful_calls,
            "total_calls": self._fast_calls + self._powerful_calls,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _last_user_text(self, messages):
        """Pull the content of the last user message, as a string.

        Falls back to an empty string when there's no user message (which
        classify() then treats as "simple" — a no-content turn isn't complex).
        Coerces non-string content to JSON so the heuristic still has something to
        measure for structured message payloads.
        """
        for message in reversed(messages or []):
            if message.get("role") == "user":
                content = message.get("content", "")
                if isinstance(content, str):
                    return content
                try:
                    return json.dumps(content, default=str)
                except (TypeError, ValueError):
                    return str(content)
        return ""
