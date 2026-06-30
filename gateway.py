"""
gateway.py — The Reliability Gateway (the "expeditor" at the pass).

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Every time the agent wants to ask the model something, the request goes through
this gateway FIRST. The gateway handles four jobs that no individual model
should be responsible for:

  RETRIES    — If the model hiccups, the gateway waits a moment and tries again
               automatically, up to a configurable limit. Each wait is slightly
               random so a fleet of agents doesn't all hammer the endpoint at the
               same moment ("thundering herd").

  FALLBACKS  — If the primary model keeps failing after all retries, the gateway
               silently promotes the next model in a fallback list (e.g. smaller
               model, different provider). It works through the list in order. If
               everything fails, it returns a graceful "unavailable" answer rather
               than crashing the agent.

  BUDGET     — You set a maximum token spend for the session. Each call estimates
               the token count (input + output combined). When the cumulative
               spend would exceed the limit, the call is short-circuited with a
               "[budget exceeded]" answer and the loop stops burning tokens.

  CACHE      — If the exact same (system prompt, messages) pair is asked twice,
               the second call is answered instantly from a local dict without
               touching the model. This is free speed for repeated or idempotent
               queries.

Restaurant analogy: the expeditor (expo) who stands at the pass between the
kitchen and the dining room. When a station is slammed (retries), the expo finds
another cook (fallback). When the kitchen is on fire (all models down), the expo
apologises to the table (graceful final_answer). The expo tracks how much food
has gone out tonight (budget) and stops taking orders when the pantry is
exhausted. The expo also remembers orders they've seen before and can re-plate
an identical dish instantly (cache). The head chef (agent.py) never sees any of
this — they just hand plates to the expo.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure API Management (APIM) GenAI Gateway — the managed product that does
exactly this for Azure OpenAI deployments:
  - Retry policies (XML policy, exponential backoff on 429/503)
  - Fallback to secondary Azure OpenAI deployments across regions
  - Token quota tracking via APIM subscriptions and usage metrics
  - Semantic caching via a Redis backend (matches by embedding similarity)

GCP has Apigee with similar policies; LiteLLM (open-source) is the Python
equivalent that handles retry/fallback across providers with the same OpenAI
interface. ResilientLLM here is a minimal, transparent, educational version of
LiteLLM's router.

Key difference: APIM/Apigee sit on the network path (sidecar or gateway
Service); ResilientLLM is in-process. At real scale you want the network-layer
gateway so it's shared across all agent pods, not duplicated in each one.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP, Apigee or the GKE Inference Gateway sits in front of Vertex AI endpoints
providing retry policies, quota enforcement, and traffic routing across model
versions — the network-layer gateway equivalent of APIM. Memorystore (Redis)
backs the semantic cache and the distributed token budget counter, shared across
all agent pods. Vertex AI context caching reduces cost for repeated long-context
prefixes without a separate cache layer. At DeepMind, an admission-controlled
inference gateway enforces per-agent token budgets and routes to fallback models,
ensuring no single runaway session exhausts shared serving capacity.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
  - The cache moves from an in-process dict to a shared Redis cluster with a TTL.
    In-process = stale entries never evict; shared = one cache serves all pods.
    You also add SEMANTIC caching (GPTCache / Redis with embeddings) so "what's
    the capital of France?" and "tell me the capital city of France" both hit.

  - The budget moves from a local counter to a distributed quota store
    (Redis INCR + TTL, or a billing microservice). Local counters per pod means
    a session can be split across pods and exceed the budget by N×pods. The
    distributed store is the single source of truth.

  - Retry/backoff becomes async (asyncio.sleep) so a sleeping retry doesn't
    block a thread. At 1000 concurrent agents, blocking threads on sleep is
    catastrophic.

  - The fallback list is fetched from a config service, not hardcoded, so
    operations can reshuffle the priority order without a code deploy.

  - Real token counting uses the tokenizer from the model's library (tiktoken
    for OpenAI-family; sentencepiece for Gemini/PaLM). The len(text)//4
    approximation here is ±20% and fine for educational purposes.

================================================================================
## INTERVIEW ANGLE
================================================================================
Name the four responsibilities (retry, fallback, budget, cache) and then make
this point: "In prod, ALL of these responsibilities live in the gateway layer,
not the agent loop. The loop knows nothing about which model it's talking to,
how many retries happened, or whether the answer came from cache. That separation
means you can change the reliability policy — add a new fallback, tighten the
budget — without touching a single line of orchestration code."

Then map it to infra: "We'd run this as an internal API gateway (APIM, Apigee,
or a LiteLLM router pod) shared across all agent pods. In-process is fine for a
toy; shared is mandatory for fairness and consistency at scale."

On semantic caching, add: "Exact-match cache is easy. Semantic cache is more
interesting — you embed the query, find the nearest cached embedding below a
distance threshold, and return that result. GPTCache does this. The risk is
returning a cached answer to a subtly different question (false positive), so the
threshold needs tuning per workload."
"""

import hashlib
import json
import time
import random


# ---------------------------------------------------------------------------
# Helper: lightweight token estimator
# ---------------------------------------------------------------------------

def _estimate_tokens(text: str) -> int:
    """Rough token count: 1 token ≈ 4 characters (English prose, BPE tokeniser).

    WHY THIS APPROXIMATION:
    Real tokenisers (tiktoken for GPT-family, sentencepiece for Gemini/PaLM) are
    deterministic and accurate, but they're not stdlib. For this demo we use the
    classic rule-of-thumb from OpenAI's early documentation: 1000 tokens ≈ 750
    words ≈ 4000 characters, i.e. len(text) / 4 tokens.

    At DeepMind scale you'd use the actual tokeniser and add the real usage from
    the API response (prompt_tokens + completion_tokens from the usage field).
    That gives you exact cost attribution per call, not an estimate.
    """
    return max(1, len(text) // 4)


def _messages_to_text(system: str, messages: list) -> str:
    """Flatten system + messages into one string for token estimation and caching."""
    parts = [system or ""]
    for m in (messages or []):
        parts.append(f"{m.get('role', '')}: {m.get('content', '')}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# ResilientLLM — the drop-in gateway that wraps any llm
# ---------------------------------------------------------------------------

class ResilientLLM:
    """A reliability wrapper around any llm object.

    Implements the same interface as LLM (and ScriptedLLM): a single
    .decide(system_prompt, messages) -> Decision method. This makes it a
    DROP-IN replacement wherever an llm is expected — the Agent constructor
    accepts it directly, no other change needed.

    Think of it as a transparent proxy: the agent hands it a question; it
    handles retries, fallbacks, budgeting, and caching behind the scenes; it
    hands the agent an answer. The agent is completely unaware any of this is
    happening.

    Args:
        primary:       The main llm to use. Must implement .decide().
        fallbacks:     Ordered list of backup llms to try if primary exhausts
                       its retries. Defaults to empty (no fallback).
        max_retries:   How many times to retry a single llm before moving on.
                       Applies to EACH llm in the chain (primary + every fallback).
        base_delay:    Seconds to wait after the first failure. Each subsequent
                       retry doubles this (exponential backoff) plus ±25% jitter.
                       Keep this small in demos to avoid slow output.
        max_tokens:    Cumulative token budget for the lifetime of this gateway
                       instance. None = unlimited. Checked BEFORE calling the model
                       (estimated input) and AFTER (estimated output is added).
        max_cost:      Cumulative cost budget in dollars. None = unlimited. Uses
                       cost_per_token to convert token counts. Both max_tokens and
                       max_cost can be set simultaneously; the first limit hit wins.
        cost_per_token: Estimated cost per token in dollars. Default is a rough
                        mid-range for a mid-size hosted model (~$0.50/1M tokens).

    Example:
        gateway = ResilientLLM(primary=LLM(), fallbacks=[SmallLLM()], max_retries=3)
        agent   = Agent(gateway, registry, state)  # drop-in: no other change
    """

    # Graceful answers returned when we exhaust ALL options.
    # The loop treats these as normal final_answer decisions — no exception path.
    _ANSWER_ALL_UNAVAILABLE = "[all models unavailable]"
    _ANSWER_BUDGET_EXCEEDED = "[budget exceeded]"

    def __init__(
        self,
        primary,
        fallbacks=None,
        max_retries: int = 3,
        base_delay: float = 0.1,
        max_tokens: int | None = None,
        max_cost: float | None = None,
        cost_per_token: float = 0.0000005,
    ):
        self._primary = primary
        # Build the full chain: primary first, then each fallback.
        # We iterate through this list in order when building retry chains.
        self._chain = [primary] + list(fallbacks or [])

        self._max_retries = max_retries
        self._base_delay = base_delay   # seconds; kept small so demos are fast

        # Budget tracking — shared across ALL calls on this instance.
        self._max_tokens = max_tokens
        self._max_cost = max_cost
        self._cost_per_token = cost_per_token
        self._tokens_spent: int = 0     # cumulative estimated tokens
        self._cost_spent: float = 0.0   # cumulative estimated cost

        # Budget-exceeded flag: once set, ALL future calls short-circuit.
        # This prevents partial tool calls from slipping through after the
        # budget was first exceeded.
        self._budget_exceeded: bool = False

        # Exact-match response cache.
        # Key:   SHA-256 of the serialised (system, messages) pair.
        # Value: the Decision dict returned by the first (uncached) call.
        # PROD:  move this to a shared Redis cluster with a TTL so all agent
        #        pods share one cache and stale entries evict automatically.
        self._cache: dict[str, dict] = {}

        # Counters exposed for demo/testing.
        self._cache_hits: int = 0
        self._total_calls: int = 0      # calls that actually reached a model
        self._attempts: list[str] = []  # log of what was tried, for the demo

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decide(self, system_prompt: str, messages: list) -> dict:
        """Main entry point — implements the same contract as LLM.decide().

        Steps (in order):
          1. Budget check:  if already exceeded, short-circuit immediately.
          2. Cache lookup:  if this exact call was seen before, return cached.
          3. Token pre-check: estimate input tokens; if they'd exceed the budget,
             short-circuit before wasting a network round-trip.
          4. Model call:    try primary + fallbacks with retries.
          5. Token post-accounting: add estimated output tokens to the spend.
          6. Cache store:   save the result for future identical calls.
        """

        # ---- 1. Budget gate (post-exceeded flag) ----
        if self._budget_exceeded:
            return {"action": "final_answer", "answer": self._ANSWER_BUDGET_EXCEEDED}

        # ---- 2. Exact-match cache lookup ----
        cache_key = self._make_cache_key(system_prompt, messages)
        if cache_key in self._cache:
            self._cache_hits += 1
            self._attempts.append("CACHE HIT")
            return self._cache[cache_key]

        # ---- 3. Pre-call token estimate ----
        # Estimate the INPUT side of the token budget. We check before the call
        # to avoid paying a network round-trip only to then discard the answer.
        # The output estimate is added AFTER we get the response.
        input_text = _messages_to_text(system_prompt, messages)
        input_tokens = _estimate_tokens(input_text)

        if self._would_exceed_budget(input_tokens):
            self._budget_exceeded = True
            return {"action": "final_answer", "answer": self._ANSWER_BUDGET_EXCEEDED}

        # ---- 4. Model call: walk the chain with retries ----
        decision = self._call_with_retry_and_fallback(system_prompt, messages)

        # ---- 5. Post-call token accounting ----
        # Estimate output tokens from the answer text (or tool name + args).
        output_text = (
            decision.get("answer", "")
            + decision.get("tool", "")
            + json.dumps(decision.get("args", {}))
        )
        output_tokens = _estimate_tokens(output_text)
        total_tokens = input_tokens + output_tokens
        self._add_spend(total_tokens)

        # Check if THIS call's spend just tripped the budget. We don't
        # short-circuit NOW (the answer is already produced and valid), but
        # we set the flag so the NEXT call is blocked.
        if self._would_exceed_budget(0):
            self._budget_exceeded = True

        # ---- 6. Cache store (only successful, non-budget, non-unavailable answers) ----
        answer_text = decision.get("answer", "")
        is_degraded = answer_text in (self._ANSWER_ALL_UNAVAILABLE, self._ANSWER_BUDGET_EXCEEDED)
        if not is_degraded:
            self._cache[cache_key] = decision

        return decision

    def spent(self) -> dict:
        """Return current spend counters. Useful for logging and assertions.

        Returns:
            dict with keys:
              tokens  — cumulative estimated token count
              cost    — cumulative estimated cost in dollars
              budget_exceeded — True once the budget ceiling is hit
              cache_hits      — number of calls served from cache (no model call)
              model_calls     — number of calls that actually reached a model
        """
        return {
            "tokens": self._tokens_spent,
            "cost": round(self._cost_spent, 8),
            "budget_exceeded": self._budget_exceeded,
            "cache_hits": self._cache_hits,
            "model_calls": self._total_calls,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _call_with_retry_and_fallback(self, system_prompt: str, messages: list) -> dict:
        """Try each llm in self._chain with up to self._max_retries each.

        The retry strategy is exponential backoff with jitter:
          wait = base_delay * (2 ** attempt) * jitter
        where jitter is a uniform random factor in [0.75, 1.25].

        Jitter prevents the "thundering herd" problem: if 1000 agents all fail
        at the same time and all retry at the exact same second, they DoS the
        endpoint they're trying to recover from. Random spread smooths this out.

        If every llm in the chain fails all its retries, return a graceful
        final_answer so the agent loop can terminate cleanly rather than crash.
        """
        for llm in self._chain:
            llm_name = type(llm).__name__

            for attempt in range(self._max_retries):
                try:
                    self._total_calls += 1
                    self._attempts.append(f"{llm_name} attempt {attempt + 1}")
                    result = llm.decide(system_prompt, messages)
                    # Success — log and return.
                    return result

                except Exception as exc:
                    # This llm raised — log and decide whether to retry or give up.
                    wait = self._backoff(attempt)
                    self._attempts.append(
                        f"  {llm_name} attempt {attempt + 1} FAILED "
                        f"({type(exc).__name__}): {exc}; "
                        f"{'retrying' if attempt + 1 < self._max_retries else 'exhausted'} "
                        f"(wait={wait:.3f}s)"
                    )
                    if attempt + 1 < self._max_retries:
                        # Wait before retrying this same llm.
                        time.sleep(wait)
                    # On last attempt for this llm, fall through to try next in chain.

        # All llms in the chain exhausted all retries.
        self._attempts.append("ALL MODELS EXHAUSTED — returning graceful answer")
        return {"action": "final_answer", "answer": self._ANSWER_ALL_UNAVAILABLE}

    def _backoff(self, attempt: int) -> float:
        """Exponential backoff with ±25% uniform jitter.

        Formula: base_delay * 2^attempt * jitter
        At attempt=0: ~base_delay; attempt=1: ~2*base_delay; etc.
        Jitter is critical at scale — without it, retry storms are common.

        PROD: cap the maximum delay (e.g. min(wait, 30.0)) so a very high
        attempt count doesn't result in a 5-minute wait. Here we keep delays
        tiny (base_delay defaults to 0.1s) so the demo completes quickly.
        """
        jitter = random.uniform(0.75, 1.25)
        return self._base_delay * (2 ** attempt) * jitter

    def _make_cache_key(self, system_prompt: str, messages: list) -> str:
        """Hash (system, messages) into a cache key.

        We use SHA-256 of the canonical JSON representation. JSON serialisation
        is deterministic here because we don't have unordered sets. In prod you'd
        canonicalise more carefully (sort keys, normalise whitespace).

        PROD: this is an EXACT-MATCH cache. A semantic cache (GPTCache, Redis +
        embeddings) additionally matches SIMILAR queries. The trade-off: semantic
        cache risks false positives (similar ≠ identical) and needs a threshold
        tuned per workload. Exact match is safe but has low hit rate for varied
        queries.

        Provider-level prompt caching (Anthropic / OpenAI) is a complementary
        strategy: the model re-uses the KV cache for a shared prompt prefix and
        charges less for cached tokens. That happens INSIDE the model API, not
        here — we still pay the network hop; the provider just computes less.
        """
        payload = json.dumps({"system": system_prompt, "messages": messages},
                             sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _would_exceed_budget(self, additional_tokens: int) -> bool:
        """Return True if spending additional_tokens would breach any limit.

        Checks both the token ceiling and the cost ceiling independently.
        PROD: this is a local check; the authoritative check is in a distributed
        quota store (Redis INCR with a session-scoped key + TTL). Local checks
        can go stale between pod instances running the same session.
        """
        projected_tokens = self._tokens_spent + additional_tokens
        projected_cost = self._cost_spent + additional_tokens * self._cost_per_token

        if self._max_tokens is not None and projected_tokens > self._max_tokens:
            return True
        if self._max_cost is not None and projected_cost > self._max_cost:
            return True
        return False

    def _add_spend(self, tokens: int) -> None:
        """Accumulate tokens and derived cost into the running totals."""
        self._tokens_spent += tokens
        self._cost_spent += tokens * self._cost_per_token
