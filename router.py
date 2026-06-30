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
2. THE AZURE EQUIVALENT
================================================================================
Azure API Management can route by header/payload to different Azure OpenAI
deployments, and the GenAI Gateway pattern routes "simple vs complex" to GPT-4o-
mini vs GPT-4o. Microsoft's "model router" (a managed deployment that classifies
and dispatches to a model family by difficulty) is the productised version of
exactly this class. The classifier here is a heuristic; the managed product uses
a trained router model.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP this is request routing across Vertex AI endpoints — Gemini Flash for
simple/high-volume queries, Gemini Pro for complex reasoning — fronted by Apigee
or the GKE Inference Gateway doing content-based routing. At DeepMind the routing
is over HARDWARE TIERS: complex reasoning runs on TPU pods (powerful), simple
retrieval/formatting on cheaper GPU instances (fast). The router is the gateway
seam that makes the hardware transparent to the agent loop — the loop just calls
decide() and never knows which tier served it.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- The word-count + keyword heuristic becomes a small trained CLASSIFIER (a tiny
  model, or a logistic regression over features) that predicts difficulty far
  more accurately than length. Length is a weak proxy — a short prompt can be
  fiendishly hard ("prove P≠NP") and a long one trivial (paste-and-summarise).
- Routing weights become CONFIG, not code, so ops can shift the simple/complex
  boundary (or A/B test routing policies) without a deploy.
- The two endpoints are autoscaled SEPARATELY on their own queues; the router
  also considers current LOAD and latency, not just complexity, so a slammed
  powerful tier can shed borderline queries down to the fast tier.
- Every routed call emits the route decision + features as a metric, so you can
  measure misroutes (simple query sent to powerful = wasted money; complex query
  sent to fast = wrong answer) and retrain the classifier on them.

================================================================================
## INTERVIEW ANGLE
================================================================================
This is the SERVING-TIER strategy, and the economics are the whole pitch: in most
agent workloads 60–80% of queries are simple (retrieval, formatting, short Q&A).
Routing those to a 7B model instead of a 70B cuts their inference cost by roughly
10× — on the majority of your traffic. That's the single biggest cost lever in an
agent platform, and it costs you nothing in quality IF the classifier is good.

The risk to name unprompted: misclassification is ASYMMETRIC. Sending a simple
query to the powerful model just wastes money. Sending a COMPLEX query to the fast
model produces a wrong answer — a correctness failure, not a cost failure. So you
tune the classifier to be CONSERVATIVE: when unsure, route UP. Cheap insurance.

Distinguish it cleanly from the gateway: routing is PROACTIVE (by complexity,
before failure); fallback is REACTIVE (by failure, after the fact). They compose —
route to pick the tier, then wrap each tier in retries + a circuit breaker.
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
