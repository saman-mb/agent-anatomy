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
Azure Content Safety do under the hood.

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
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Content Safety — the "Prompt Shield" API scores a prompt for jailbreak /
injection risk and returns per-category severity; the text-moderation API scores
hate / sexual / violence / self-harm on a 0-7 severity scale. You set a severity
threshold (our `threshold`) and block above it. It runs on BOTH the prompt
(before_llm) and the completion (before_final), exactly like the two hook events
this file exposes. The category list here maps onto Content Safety's categories.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
GCP Model Armor uses Gemini as the classifier to detect prompt injection,
jailbreak, and sensitive-data leakage, returning per-filter match results you
threshold on. Vertex AI safety filters score harm categories on both prompt and
response. DeepMind: a dedicated, small, fine-tuned safety classifier runs INLINE
on every call — non-optional, no agent can disable it — which is precisely the
production shape this toy gestures at (a separate cheap model, not the frontier
model, doing the scoring in the hot path).

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- The classifier is NOT a general-purpose frontier model — it is a small,
  specialised one. Llama Guard 3 (1B) runs in ~10ms on GPU; that latency budget
  is what makes a per-call classifier viable in the hot path. A 35B reasoning
  model in front of every request would double your serving cost and latency.
- It runs on its own autoscaled tier with the same timeout / circuit-breaker
  discipline as llm.py — a stuck classifier must not pin the agent loop.
- Verdicts go to a SEPARATE tamper-evident audit log (not state.py), same as the
  regex guardrails — security events need their own append-only trail.
- The fail-open default flips to fail-CLOSED once the classifier is reliable
  enough that its uptime is part of the platform SLO. The choice is a function of
  how trustworthy the classifier's availability is, not a fixed principle.
- Categories and thresholds live in a policy registry, tuned per tenant / per
  risk appetite, not hardcoded — pushing a new threshold must not redeploy agents.

================================================================================
## INTERVIEW ANGLE
================================================================================
Lead with the regex-vs-classifier trade-off: "Regex blocks the attacks you listed;
a classifier generalises to the ones you didn't. The attack surface is unbounded,
so you need a model — but you run BOTH, because the regex is a free fast-fail and
the classifier costs a roundtrip." Then make three sharp points:

  1. LATENCY is the whole game. Every guardrail call is another model hop
     (~50-200ms on a fast model, ~10ms on a 1B classifier on GPU). That is why
     production uses a SMALL specialised model, not a frontier one, in the hot
     path. State this number — it shows you've thought about cost, not just safety.

  2. FAIL-OPEN here vs FAIL-CLOSED in hooks.py is a deliberate, defensible choice:
     a flaky auxiliary classifier shouldn't black-hole the whole platform. Be
     ready to argue the other side — for a HIGH-risk deployment you fail closed and
     accept the availability hit. The right answer is "it depends on the risk
     appetite and the classifier's reliability", and you should say which knob
     flips it.

  3. INPUT and OUTPUT are different threats. before_llm catches the user trying to
     jailbreak you; before_final catches the model leaking PII or producing harmful
     content REGARDLESS of how benign the prompt looked (indirect injection via a
     fetched document, or the model simply going off the rails). You need both
     ends, and indirect injection is the harder, less-solved half.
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

    PROD EQUIVALENT: Llama Guard / Bedrock Guardrails / Model Armor / Azure Content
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
