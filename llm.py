"""
llm.py — The Reasoning Layer (the "head chef at the stove").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
This is a thin adapter around a language model. You hand it a system prompt
(the rules) and the conversation so far; it hands back a *decision* as JSON:
either "call this tool with these args" or "here is the final answer".

It deliberately knows nothing about the rest of the runtime. Swap Ollama for
Azure OpenAI or an internal Gemini endpoint and nothing else in the codebase
changes. That isolation is the whole point of an adapter.

Restaurant analogy: this is the head chef. Given the order tickets (messages)
and the house rules (system prompt), the chef decides the *next single action*
— grab a knife (tool) or plate the dish (final answer). The chef does not wash
dishes or run the till; the kitchen (agent.py) routes those.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure OpenAI Service. Same call shape; you'd set response_format to
{"type": "json_object"} (or a JSON schema for true structured outputs). Every
request passes through Azure AI Content Safety: prompts AND completions are
scored for hate/violence/self-harm/sexual content. A blocked completion returns
finish_reason="content_filter" with no text — so in production this adapter has
a THIRD branch besides tool_call/final_answer: "the platform refused".

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
Vertex AI Gemini API (generateContent) on a Vertex model endpoint; structured
output is enforced via responseMimeType "application/json" + responseSchema, and
safety is applied through Vertex safety settings or Model Armor classifiers
sitting in front of the endpoint. DeepMind uses an internal Gemini serving stack
with their own safety classifiers running inline, not as a separate HTTP hop.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- This points at an internal Gemini serving cluster, not localhost.
- One synchronous requests.post() becomes a client to a batched, autoscaled
  inference service with admission control, priority queues, and token budgets.
- Per-call latency stops being free: you add timeouts, retries with backoff,
  and circuit breakers so one slow model node can't stall 10,000 agent loops.
- Safety classification moves inline and becomes non-optional.

================================================================================
4. PRODUCTION TOPOLOGY — k8s, multi-agent, real infra (NOT this in-process call)
================================================================================
In prod this class does NOT requests.post() to localhost. Picture it:

  [agent pod] --HTTP--> [model-gateway Service] --> [fleet of GPU inference pods]
   (1000s, a               (k8s Service /            (vLLM/TGI/Triton, autoscaled
    Job or Deployment)      internal DNS, LB)         SEPARATELY from agent pods)

- SEPARATE SCALING: agent pods are cheap CPU pods and scale on agent count; the
  GPU inference tier scales on queue depth (KEDA/HPA on pending tokens). You
  never co-locate them — 10,000 idle agents must not pin 10,000 GPUs.
- ADMISSION CONTROL: the gateway runs a priority queue + per-tenant token
  budgets so a runaway agent can't starve the fleet. Backpressure (429) flows
  back here and we retry with backoff+jitter or shed to a smaller model.
- RESILIENCE: per-call timeout, retries, circuit breaker. A model node dying
  trips the breaker and we fail over — one bad pod must not stall the loop.
- CACHING: prompt-prefix/KV cache in the serving tier; an optional semantic
  cache (Redis) short-circuits identical calls before they hit a GPU at all.
- IDENTITY & SECRETS: no API key in code. Workload identity (SPIFFE/mTLS or
  Azure Workload Identity) authenticates the agent pod to the gateway; keys
  come from Key Vault / k8s Secrets, rotated out of band.
- OBSERVABILITY: a request_id/trace_id is propagated (OpenTelemetry) so one
  agent's call can be followed across gateway, GPU pod, and safety classifier.
  Metrics: time-to-first-token, tokens/s, queue wait, breaker state.

================================================================================
## INTERVIEW ANGLE
================================================================================
Lead with: "The model is a function from text to text; this adapter is the
ONLY place in the platform that knows which vendor that function comes from."
Then make the structured-output point: forcing JSON turns a probabilistic model
into a typed contract the deterministic runtime can branch on — that seam is
where most agent platforms fail in production. If pushed, name the trade-off:
constrained decoding costs a little reasoning quality to buy a reliable boundary.
"""

import json
import requests

# The contract every downstream component relies on. Keep it tiny and explicit.
SYSTEM_CONTRACT = """You are an agent runtime. Respond with ONLY a JSON object.
Either: {"action": "tool_call", "tool": "<name>", "args": {...}}
Or:     {"action": "final_answer", "answer": "<text>"}
Available tools and their schemas are listed below. Use a tool when it helps;
otherwise give the final answer. Never wrap the JSON in prose or code fences."""


class LLM:
    def __init__(self, base_url="http://localhost:8080/v1", model="qwen3.6-35b-a3b-ud",
                 temperature=0.0, max_tokens=512, timeout=120):
        # OpenAI-compatible endpoint — works for Ollama, Azure OpenAI, vLLM, etc.
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def decide(self, system_prompt, messages):
        """system_prompt + messages -> decision dict. Always returns a valid
        decision; never raises. A dead model degrades, it does not crash."""
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_CONTRACT + "\n\n" + system_prompt},
                         *messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            # JSON mode: constrain sampling so the reply is parseable JSON.
            "response_format": {"type": "json_object"},
        }
        try:
            # PROD: this single hop becomes a call to a model-gateway Service
            # that fronts an autoscaled GPU fleet, with admission control,
            # retries+backoff, a circuit breaker, and a propagated trace_id.
            r = requests.post(self.url, json=payload, timeout=self.timeout)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            return self._parse(content)
        except (requests.RequestException, KeyError, ValueError) as e:
            # GRACEFUL FALLBACK: no model running, or it returned junk.
            # We still hand the loop a well-formed decision so demos run offline.
            return {"action": "final_answer",
                    "answer": f"[LLM unavailable: {type(e).__name__}] "
                              f"Echoing last message instead of reasoning."}

    @staticmethod
    def _parse(content):
        """Models sometimes wrap JSON in ```fences``` despite instructions."""
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`").lstrip("json").strip()
        try:
            decision = json.loads(text)
        except ValueError:
            return {"action": "final_answer", "answer": text}  # treat prose as answer
        if decision.get("action") not in ("tool_call", "final_answer"):
            return {"action": "final_answer", "answer": str(decision)}
        return decision
