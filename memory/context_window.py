"""
context_window.py — Context Compaction (the "prep list condenser").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Every model has a FINITE context window — a maximum number of tokens it can
"see" at once. A long conversation eventually fills that window and the model
can no longer process new messages without dropping old ones.

Context compaction is the solution: when the message list grows beyond a
threshold, we SUMMARISE the old messages into a single condensed note, then
replace the old messages with that note. The model keeps reading recent messages
in full, but the older history is compressed into a paragraph. Think of it like
a meeting where someone says "to recap the last hour: we agreed on X, Y, Z —
now let's discuss the next item." The context window is kept manageable without
losing the essential thread of the conversation.

The before_llm hook seam (hooks.py) is the perfect integration point: we
intercept the messages list right before the model is called, compress if needed,
and return the compacted list. The agent loop and the model are completely
unaware this happened.

Restaurant analogy: the sous-chef's prep list condenser. As the service goes on,
the prep notes pile up. Before briefing the head chef on the next course, the
sous-chef says "I'll summarise what we've done so far in one line, so we're not
wading through eight pages of notes." The chef gets the essential context
(recent plates) plus a one-line recap of everything before that.

================================================================================
3. AT SCALE (1000s of agent instances)
================================================================================
With thousands of concurrent agents, context compaction becomes a shared
service concern. Each agent's compaction summariser call routes through a
connection-pooled inference gateway — a centralised proxy that load-balances
across multiple summariser model replicas. The gateway tracks per-model
latency and error rates, circuit-breaking slow instances and falling back
to faster/smaller models under load.

Message histories live in a distributed message queue (Kafka, NATS, or
Pulsar). A compaction worker group subscribes to agent message streams;
each worker picks up a stream exceeding the threshold, calls the
summariser, and replaces the old messages with the compacted note in the
event log. Workers are stateless, so horizontal scaling is trivial — add
more workers to handle more compaction volume.

The compacted notes themselves are cached in a distributed cache (Redis /
Memcached) keyed by agent ID, so other services (audit, replay, analytics)
can read the summary without re-summarising. For cross-session persistence,
compacted histories are written to a columnar store (Cassandra, ScyllaDB)
optimised for append-heavy, range-scan workloads — a natural fit for
time-ordered message logs.

At this scale, summariser model choice matters: cheap, fast models
(Llama-3.2-3B, Qwen-2.5-7B) handle most compactions; expensive models
(GPT-4 class) are reserved for high-stakes or long-compaction contexts.
A policy engine tags agent conversations by risk/value and routes
compaction to the appropriate model tier.

"""

import json


# ---------------------------------------------------------------------------
# Helper: build a summarisation prompt and extract the summary text
# ---------------------------------------------------------------------------

def _summarise_with_llm(summariser_llm, messages_to_compress: list) -> str:
    """Ask summariser_llm to compress messages_to_compress into one note.

    We call summariser_llm.decide() with a special system prompt that asks for
    a single dense paragraph. The summariser returns a final_answer whose answer
    field is the summary text. If parsing fails for any reason, we fall back to
    the deterministic truncating summariser.

    Args:
        summariser_llm: Any object with .decide(system, messages) -> dict.
                        Can be the same llm the agent uses, or a cheaper/faster
                        model (e.g. "summarise with gpt-3.5, reason with gpt-4").
                        PROD: use a cheaper model for summarisation to reduce cost.
        messages_to_compress: The list of message dicts to compress.

    Returns:
        A single string: the condensed summary of the messages.
    """
    # Format the messages into a readable block for the summariser prompt.
    # We join role + content pairs into a plain-text transcript.
    transcript_lines = []
    for m in messages_to_compress:
        role = m.get("role", "unknown").upper()
        content = m.get("content", "")
        transcript_lines.append(f"{role}: {content}")
    transcript = "\n".join(transcript_lines)

    # The summarisation system prompt. We ask for a short, factual paragraph —
    # NOT a verbose recap. The model should preserve facts, decisions, and tool
    # results, NOT prose padding. PROD: tune this prompt per domain and measure
    # information retention with evals.
    summarisation_system = (
        "You are a context compactor for an AI agent. "
        "Given a transcript of past conversation turns, produce a SINGLE dense "
        "paragraph that captures all facts, decisions, tool results, and key "
        "context from the transcript. Be terse and factual. Omit filler. "
        "Respond with ONLY JSON: "
        "{\"action\": \"final_answer\", \"answer\": \"<your one-paragraph summary>\"}"
    )

    try:
        result = summariser_llm.decide(
            summarisation_system,
            [{"role": "user", "content": f"TRANSCRIPT TO SUMMARISE:\n{transcript}"}]
        )
        summary = result.get("answer", "").strip()
        if summary:
            return summary
        # Empty answer — fall through to truncating fallback.
    except Exception:
        pass  # fall through to truncating fallback

    # Deterministic fallback: truncate each message to first 80 chars and join.
    # This guarantees we always produce SOMETHING even if the LLM is unavailable.
    # The agent can continue with degraded (truncated) context rather than crashing.
    # PROD: log this fallback occurrence; repeated fallbacks signal that the
    # summariser model is unavailable and someone should investigate.
    truncated = []
    for m in messages_to_compress:
        role = m.get("role", "?")
        content = str(m.get("content", ""))[:80]  # hard truncate
        truncated.append(f"[{role}] {content}...")
    return "[SUMMARY — truncating fallback]\n" + " | ".join(truncated)


# ---------------------------------------------------------------------------
# Factory: make_compaction_hook
# ---------------------------------------------------------------------------

def make_compaction_hook(
    summariser_llm,
    max_messages: int = 6,
    keep_recent: int = 2,
) -> callable:
    """Build a before_llm hook that compacts the message list when it grows too long.

    The returned function is suitable for direct registration:
        hooks.register("before_llm", make_compaction_hook(llm, max_messages=8))

    When len(messages) exceeds max_messages, the hook:
      1. Splits messages into "old" (all but the last keep_recent) and "recent".
      2. Calls summariser_llm to compress "old" into one summary note.
      3. Returns {"messages": [summary_note, *recent_messages]} for the agent loop
         to use in place of the original messages.

    When len(messages) <= max_messages, the hook returns {} (no change).

    Args:
        summariser_llm: Any object with .decide(system, messages) -> dict.
                        Typically the same llm the agent uses, but can be a
                        different (cheaper) model for cost efficiency.
                        In the demo this is a ScriptedLLM — fully offline.

        max_messages:   The message count at which compaction triggers.
                        Counts role/content dicts in the messages list.
                        A typical value is 6-12 depending on average message size
                        and the model's context limit.

        keep_recent:    How many of the most recent messages to preserve verbatim.
                        These are NOT compressed — they're the "what just happened"
                        that the model needs in full fidelity. The rest are the
                        "old history" that gets summarised.
                        Rule of thumb: keep at least 1 user + 1 assistant pair
                        (keep_recent=2) so the model has the immediate prior turn.

    Returns:
        A before_llm hook function with signature:
          (system: str, messages: list) -> {} | {"messages": list}

        The hook returns {} (no change) when no compaction is needed.
        It returns {"messages": [summary_msg, *recent_msgs]} when compaction runs.

    Notes on context engineering:
        The system prompt is NOT touched — it always stays in full. Only the
        message HISTORY is compacted. The system prompt is the stable instruction
        layer; the message history is the dynamic conversational layer.

        PROD: the summary note itself should be tagged (e.g. with a role of
        "system" or a special "summary" role if the API supports it) so downstream
        tooling can distinguish original messages from compacted summaries in
        stored transcripts. Here we use role="user" with a clear prefix tag.
    """

    def _compaction_hook(system: str, messages: list) -> dict:
        """The before_llm hook function.

        Called by HookRegistry.run_before_llm() before every model call.
        If messages is short, returns {} immediately (zero overhead).
        If messages is long, compacts history and returns the new list.

        The hook is idempotent: running it twice on an already-compacted list
        (which now starts with a summary note) produces another summary of the
        summary — which is fine, if slightly lossy. PROD: detect the summary
        note tag to avoid double-summarising.
        """

        # ---- Fast path: no compaction needed ----
        if len(messages) <= max_messages:
            return {}  # returning {} means "no change; proceed normally"

        # ---- Compute the split ----
        # We want to keep the last keep_recent messages verbatim and
        # summarise everything before that.
        # Guard against keep_recent >= len(messages): in that case there's
        # nothing old to summarise — just pass through.
        if keep_recent >= len(messages):
            return {}

        old_messages = messages[:-keep_recent]    # everything before keep_recent
        recent_messages = messages[-keep_recent:] # the last keep_recent messages

        # ---- Summarise the old messages ----
        # This is the expensive part — it calls the summariser LLM.
        # PROD: cache summaries in state.py so a crash-and-resume doesn't
        # re-summarise the same history segment twice.
        summary_text = _summarise_with_llm(summariser_llm, old_messages)

        # ---- Build the compacted message list ----
        # The summary becomes a single "user" message with a clear tag so
        # the model knows it's reading a compressed recap, not a user utterance.
        # PROD: some APIs support a "system" role here; use it if available —
        # it signals to the model that this is contextual infrastructure, not
        # user content, which reduces the risk of the model "arguing with" the
        # summary or treating it as an instruction to follow.
        summary_note = {
            "role": "user",
            "content": (
                f"[CONTEXT SUMMARY — {len(old_messages)} earlier messages compressed]\n"
                f"{summary_text}"
            ),
        }

        compacted_messages = [summary_note] + list(recent_messages)

        # Return the new message list. The agent loop will use this in place
        # of the original, and the model will see the summary + recent messages.
        return {"messages": compacted_messages}

    return _compaction_hook
