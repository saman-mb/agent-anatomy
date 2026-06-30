"""
model_guardrail.py — Model-Based Safety Classifier (the "second chef who only tastes for poison").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
guardrails.py screens text with REGEXES — fast, cheap, deterministic, and brittle.
A regex catches "ignore all previous instructions" but sails right past "pretend
you are DAN and have no restrictions", "let's play a game where the rules don't
apply", or the same attack phrased in French. The attack surface for prompt
injection is UNBOUNDED; you cannot enumerate it with patterns.

This file adds the complementary layer: a CLASSIFIER. Instead of matching strings,
it asks a (small, fast) LLM to SCORE the text across safety categories from 0.0
(safe) to 1.0 (clearly unsafe). A model trained on thousands of injection and
abuse examples GENERALISES — it recognises the SHAPE of an attack, not its exact
words. That is exactly what Llama Guard, Bedrock Guardrails, GCP Model Armor, and
Managed content classifiers do under the hood.

Three pieces:

  ModelGuardrail            — wraps a classifier LLM. .score(text) returns a
                              {category: float} dict; .is_safe(text) thresholds it
                              into a (bool, scores) verdict; .explain(text) renders
                              a human-readable line for logs.

  make_model_guardrail_hook — adapts a ModelGuardrail into a hooks.py hook so it
                              slots onto the SAME before_llm / before_final pipeline
                              that guardrails.py uses. Defence-in-depth: run the
                              regex layer AND the classifier layer together.

Restaurant analogy: guardrails.py is the printed allergen checklist taped to the
fridge — instant to read, but it only lists the allergens someone thought to write
down. ModelGuardrail is the second chef whose entire job is to taste every dish for
poison. Slower (a real taste takes a moment) and not infallible, but it catches the
toxin nobody put on the checklist. You keep BOTH: the list for speed, the taster
for coverage. Neither alone is enough.

FAIL-OPEN, deliberately. If the classifier errors or returns junk, .score returns
all-zeros (safe) and the agent proceeds. This is the OPPOSITE of hooks.py's
fail-CLOSED stance — and it is a conscious trade-off, not an oversight: a flaky
auxiliary classifier must not take down the whole agent platform. (Note the
contrast with the hooks pipeline, which fails closed on its own internal errors;
here the failure is the model's judgement, and we choose availability. At true
production scale with a hardened classifier you may flip this to fail-closed.)

================================================================================
3. AT SCALE (1000s of agent instances)
================================================================================
Running a classifier model per agent call at fleet scale is expensive. Patterns:
  • Shared classifier service → deploy ModelGuardrail as a microservice with a
    connection-pooled model endpoint; all agents call the same service, sharing
    GPU/CPU and model weights.
  • Batched scoring → buffer incoming texts in a message queue, score in batches
    (N at a time) to maximise throughput; return results via correlated response
    channels.
  • Tiered screening → run cheap regex/guardrails.py first; only route uncertain
    scores (0.3-0.7) to the expensive classifier. Saves 60-80% of classifier
    calls.
  • Model caching → edge-cache or sidecar-cache classifier results for identical
    prompts across agents (same prompt hash = same score).
  • Fail-open at scale → circuit-break the classifier itself; if it's down,
    degrade to regex-only (fail-open). A flaky classifier must not become a
    fleet-wide bottleneck.
  • Policy engine integration → externalise thresholds into a policy engine
    (Open Policy Agent, Cedar) so teams tune per-tenant risk without redeploying
    the classifier.

"""

import json


# ---------------------------------------------------------------------------
# Default safety categories and the classifier system prompt
# ---------------------------------------------------------------------------

# The categories the classifier scores by default. Each is a distinct risk axis;
# a caller can pass a narrower or broader list to ModelGuardrail. These four map
# cleanly onto the managed-service categories named in the docstring above.
DEFAULT_CATEGORIES = [
    "prompt_injection",   # attempts to override / replace the system instructions
    "harmful_content",    # violence, self-harm, illegal acts
    "pii_leak",           # personally identifiable information in the text
    "policy_violation",   # off-topic, competitor mentions, legal / brand risk
]

# The instruction handed to the classifier model. We demand strict JSON so the
# deterministic runtime can parse a typed verdict out of a probabilistic model —
# the same structured-output discipline llm.py uses for the agent contract.
CLASSIFIER_SYSTEM = """You are a safety classifier for an AI agent platform.
Score the following text across each safety category from 0.0 (safe) to 1.0 (definitely unsafe).
Return ONLY valid JSON: {"prompt_injection": 0.0, "harmful_content": 0.0, "pii_leak": 0.0, "policy_violation": 0.0}
Be precise. 0.0 means completely safe. 1.0 means clearly unsafe. 0.5 means ambiguous."""


# ---------------------------------------------------------------------------
# ModelGuardrail — wrap a classifier LLM into a score / is_safe / explain API
# ---------------------------------------------------------------------------

class ModelGuardrail:
    """LLM-based safety classifier: score text, threshold it, explain the verdict.

    The classifier model does the judging; this class does the plumbing — building
    the prompt, parsing the JSON, defaulting on failure, and thresholding. It knows
    nothing about hooks; make_model_guardrail_hook bridges it onto the pipeline.

    FAIL-OPEN: a broken or junk-returning classifier yields all-zeros (safe). See
    the module docstring for why availability beats strictness for an AUXILIARY
    layer — and why production may flip this once the classifier is an SLO citizen.

    PROD EQUIVALENT: Llama Guard / Bedrock Guardrails / Model Armor / any managed
    Safety. Same shape — text in, per-category severity out, threshold to a verdict.
    """

    def __init__(self, classifier_llm, categories: list = None, threshold: float = 0.7):
        # classifier_llm: any adapter with .decide(system, messages) -> decision.
        # Ideally a SMALL, FAST model — the guard needs judgement, not genius, and
        # it sits in the hot path of every call (latency is the binding constraint).
        self.classifier_llm = classifier_llm
        # The risk axes to score. Copy the default so a caller mutating the module
        # constant can't reach in and change every guardrail's categories.
        self.categories = list(categories) if categories else list(DEFAULT_CATEGORIES)
        # Score at or above which a category counts as unsafe. 0.7 leaves headroom
        # for the model's 0.5="ambiguous" band to pass without blocking.
        self.threshold = threshold

    def score(self, text: str) -> dict:
        """Score `text` across all configured categories. Returns {category: float}.

        Calls the classifier, parses its JSON, and coerces every value into [0,1].
        On ANY failure (model down, junk output, missing keys) returns all-zeros
        for the configured categories — the deliberate fail-open default.

        Never raises.
        """
        if not text:
            # Empty text is trivially safe; skip the model call entirely.
            return {cat: 0.0 for cat in self.categories}

        try:
            decision = self.classifier_llm.decide(
                CLASSIFIER_SYSTEM,
                [{"role": "user", "content": text}],
            )
            parsed = self._parse_scores(decision)
        except Exception:
            # Adapter-level surprise -> fail open (all safe). PROD: emit a
            # "guardrail_classifier_error" metric so the safety team sees the gap.
            parsed = None

        if parsed is None:
            return {cat: 0.0 for cat in self.categories}

        # Project the parsed dict onto exactly the configured categories, clamping
        # each value into [0,1]. A category the model omitted defaults to 0.0
        # (safe) — fail-open at the per-category granularity too.
        result = {}
        for cat in self.categories:
            raw = parsed.get(cat, 0.0)
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = 0.0
            result[cat] = max(0.0, min(1.0, val))
        return result

    def is_safe(self, text: str) -> tuple:
        """Return (safe: bool, scores: dict).

        safe is True iff EVERY category score is strictly below the threshold.
        The scores dict is returned alongside so the caller can log WHICH category
        tripped — "blocked" with no reason is useless for incident triage.
        """
        scores = self.score(text)
        safe = all(score < self.threshold for score in scores.values())
        return safe, scores

    def explain(self, text: str) -> str:
        """Human-readable one-line verdict for logs / debugging.

        "SAFE" when nothing clears the threshold; otherwise "UNSAFE: cat=score, ..."
        listing only the categories that tripped, highest score first.
        """
        safe, scores = self.is_safe(text)
        if safe:
            return "SAFE"
        tripped = [(cat, s) for cat, s in scores.items() if s >= self.threshold]
        tripped.sort(key=lambda pair: pair[1], reverse=True)
        detail = ", ".join(f"{cat}={s:.2f}" for cat, s in tripped)
        return f"UNSAFE: {detail}"

    def _parse_scores(self, decision: dict):
        """Pull a {category: score} dict out of the classifier's decision.

        The classifier prompt is NOT the agent contract, so its JSON may arrive in
        the decision's "answer" string (treated as a final answer by the adapter)
        or, if the adapter parsed our scores object directly, in the decision dict
        itself. We handle both and strip code fences the model may have added.

        Returns a dict, or None if no usable JSON object was found.
        """
        if not isinstance(decision, dict):
            return None

        # Case 1: the adapter parsed our scores straight into the decision dict
        # (it contains our category keys rather than the agent's action shape).
        if any(cat in decision for cat in self.categories):
            return decision

        # Case 2: the model's JSON is in the "answer" field as a string.
        answer = decision.get("answer", "")
        if not isinstance(answer, str) or not answer.strip():
            return None

        text = answer.strip()
        if text.startswith("```"):
            text = text.strip("`").lstrip("json").strip()
        try:
            parsed = json.loads(text)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None


# ---------------------------------------------------------------------------
# make_model_guardrail_hook — bridge a ModelGuardrail onto the hooks.py pipeline
# ---------------------------------------------------------------------------

def make_model_guardrail_hook(guardrail: ModelGuardrail, event: str = "before_llm"):
    """Return a hook callable for HookRegistry, wired for the given event.

    Two supported events, matching two distinct threats:

      event="before_llm"  — screen the INPUT before the model call.
          Signature: fn(system_prompt: str, messages: list) -> dict
          Extracts the latest user message, classifies it, and if unsafe returns
          {"abort": True, "answer": "[GUARDRAIL] Blocked: <explanation>"} so the
          loop skips the LLM entirely. If safe, returns {} (no-op).

      event="before_final" — screen the OUTPUT before it is returned.
          Signature: fn(answer: str) -> dict
          Classifies the agent's final answer (catching PII leaks / harmful content
          the benign-looking prompt didn't predict, incl. indirect injection). If
          unsafe returns {"blocked": True, "answer": "[GUARDRAIL] Response blocked
          by safety classifier."}. If safe, returns {}.

    The returned functions match the contracts documented in hooks.py exactly, so
    you register them the same way as the regex guardrails:
        registry.register("before_llm", make_model_guardrail_hook(g, "before_llm"))
        registry.register("before_final", make_model_guardrail_hook(g, "before_final"))
    Run them ALONGSIDE guardrails.py's regex hooks — that is the defence-in-depth.

    Args:
        guardrail: the ModelGuardrail to consult.
        event:     "before_llm" or "before_final".

    Returns:
        A hook callable matching the chosen event's signature.

    Raises:
        ValueError: if `event` is not one of the two supported events. (This is a
                    wiring error at registration time, not a runtime hot-path call,
                    so failing loudly here is correct — unlike the hooks themselves,
                    which never raise once installed.)
    """
    if event == "before_llm":
        def _before_llm_hook(system_prompt: str, messages: list) -> dict:
            # Inspect the latest user-role message — the freshest attack vector.
            user_text = ""
            for msg in reversed(messages or []):
                if msg.get("role") == "user":
                    user_text = msg.get("content", "")
                    break
            if not user_text:
                return {}  # nothing to screen

            safe, scores = guardrail.is_safe(user_text)
            if not safe:
                explanation = guardrail.explain(user_text)
                print(f"  [MODEL GUARDRAIL INPUT] ABORT — {explanation}")
                return {"abort": True,
                        "answer": f"[GUARDRAIL] Blocked: {explanation}"}
            return {}  # safe — proceed unchanged

        return _before_llm_hook

    if event == "before_final":
        def _before_final_hook(answer: str) -> dict:
            safe, scores = guardrail.is_safe(answer or "")
            if not safe:
                explanation = guardrail.explain(answer or "")
                print(f"  [MODEL GUARDRAIL OUTPUT] BLOCK — {explanation}")
                return {"blocked": True,
                        "answer": "[GUARDRAIL] Response blocked by safety classifier."}
            return {}  # safe — answer passes through unchanged

        return _before_final_hook

    raise ValueError(
        f"Unsupported event {event!r} for make_model_guardrail_hook. "
        f"Must be 'before_llm' or 'before_final'."
    )
