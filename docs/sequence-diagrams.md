# python-toy: Sequence Diagrams

Every diagram reflects the **actual source code** in `python-toy/`. Participant
aliases are consistent across all diagrams. Read the alias table below once,
then refer to the diagrams freely.

## Participant Alias Reference

| Alias | Full name / file |
|-------|-----------------|
| `U` | User / caller |
| `A` | Agent loop (`agent.py` — `Agent.run`) |
| `H` | HookRegistry (`hooks.py`) |
| `GR` | Guardrail functions (`guardrails.py`) |
| `L` | LLM adapter (`llm.py` — `LLM.decide` or `ScriptedLLM.decide`) |
| `GW` | ResilientLLM gateway (`gateway.py`) |
| `T` | ToolRegistry (`tools.py`) |
| `SB` | Sandbox (`sandbox.py` — `submit_code`) |
| `ST` | State store (`state.py` — `State`) |
| `M` | VectorStore + embed (`memory.py`) |
| `SK` | SkillRegistry (`skills.py`) |
| `MC` | MCPClient (`mcp_client.py`) |
| `MS` | MCPServer (`mcp_server.py`) |
| `SA` | Sub-agent Agent instance (`subagents.py`) |
| `AP` | A2APeer (`a2a.py`) |
| `RL` | Ralph outer loop (`ralph.py` — `ralph_run`) |
| `V` | Verifier / best-of-N (`verifier.py`) |
| `EV` | Eval suite (`evals.py`) |
| `TR` | SpanTracer (`trace.py`) |
| `FW` | Flywheel export (`flywheel.py`) |

---

## Section 1 — Core Loop and Configurations

### Diagram 1: Base ReAct Turn (scripted, `main.py run_demo`)

**Description:** The fundamental perceive-decide-act-observe loop with a
`ScriptedLLM`. Shows state checkpointing after every step and the three tool
calls in the demo script before the final answer.

**Exercised by:** `python main.py` (default, no flags)

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant L as LLM
    participant T as ToolRegistry
    participant ST as State

    U->>A: agent.run(session_id, user_input)
    A->>ST: get_latest_turn(session_id)
    ST-->>A: None (no prior turn)
    Note over A: n=1, build messages=[user_input]
    A->>A: _system() builds system prompt + tool catalogue

    loop ReAct steps (max 8)
        A->>L: decide(system, messages)
        L-->>A: Decision
        A->>ST: save_turn (CHECKPOINT after THINK)

        alt action == tool_call
            A->>T: call(name, args, authorized=True)
            T-->>A: result dict
            A->>A: append assistant + TOOL_RESULT to messages
            A->>ST: save_turn (CHECKPOINT after ACT+OBSERVE)
            Note over A: tracer fires tool_result event
        else action == final_answer
            A->>ST: save_turn(output=answer, status=complete)
            A->>A: _fire_after_turn (hooks=None, skip)
            Note over A: tracer fires final event
            A-->>U: answer string
        end
    end
```

---

### Diagram 2: Live Turn (`main.py --live`)

**Description:** Same ReAct loop but with the real `LLM` hitting a local
OpenAI-compatible endpoint (llama-swap). Shows the JSON-mode request, response
parsing, and the graceful fallback when the model returns malformed output.

**Exercised by:** `python main.py --live`

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant L as LLM
    participant ST as State

    U->>A: agent.run(session_id, user_input)
    A->>ST: get_latest_turn(session_id)
    ST-->>A: None

    A->>A: _system() -> system prompt

    loop ReAct steps
        A->>L: decide(system, messages)
        Note over L: POST /v1/chat/completions<br/>response_format json_object
        alt HTTP success + valid JSON
            L-->>A: Decision dict
        else HTTP error or parse failure
            Note over L: graceful fallback
            L-->>A: final_answer with LLM unavailable message
        end
        A->>ST: save_turn (CHECKPOINT)

        alt tool_call
            A->>A: execute tool (see Diagram 3 for sandbox)
            A->>ST: save_turn (CHECKPOINT)
        else final_answer
            A->>ST: save_turn(output, status=complete)
            A-->>U: answer string
        end
    end
```

---

### Diagram 3: Tool Call Routing to Sandbox (`run_code`)

**Description:** How a `run_code` tool call flows from the agent through
`ToolRegistry.call` into `sandbox.submit_code`, which spawns an isolated Docker
container and returns structured output.

**Exercised by:** any scenario that calls `run_code` (e.g., `main.py run_demo`)

```mermaid
sequenceDiagram
    participant A as Agent loop
    participant T as ToolRegistry
    participant SB as Sandbox
    participant ST as State

    A->>T: call("run_code", args, authorized=True)
    Note over T: tool found, auth_enabled=True, authorized=True
    T->>SB: submit_code(code, timeout=10)
    Note over SB: docker run --rm -i<br/>--network none --read-only<br/>--memory 64m --cpus 0.5<br/>--pids-limit 64

    alt docker executes within timeout
        SB-->>T: stdout, stderr, exit_code, error=None
    else timeout expired
        SB->>SB: docker kill container
        SB-->>T: exit_code=-9, error=timeout message
    else docker not available
        SB-->>T: exit_code=-1, error=docker not installed
    end

    T-->>A: result dict ok=True/False
    A->>A: append TOOL_RESULT to messages
    A->>ST: save_turn (CHECKPOINT)
```

---

### Diagram 4: Resume from Checkpoint

**Description:** When `agent.run` is called on a session where the latest turn
has no `output` yet (e.g., after a crash mid-turn), the loop reconstructs the
message history from persisted tool calls and results, then continues from where
it stopped.

**Exercised by:** calling `agent.run(existing_session_id, None)` on a
session with an incomplete turn

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant L as LLM
    participant T as ToolRegistry
    participant ST as State

    U->>A: agent.run(session_id, user_input=None)
    A->>ST: get_latest_turn(session_id)
    ST-->>A: turn row (output=None, tool_calls=[...], tool_results=[...])

    Note over A: RESUME branch: output is None
    A->>A: _rebuild(user_input, calls, results)<br/>reconstructs messages from persisted tool pairs
    Note over A: tracer fires resume event

    A->>A: _system() builds system prompt
    Note over A: continues same turn_number (n)

    loop ReAct steps (remaining budget)
        A->>L: decide(system, messages)
        L-->>A: Decision
        A->>ST: save_turn (CHECKPOINT)

        alt tool_call
            A->>T: call(name, args, authorized)
            T-->>A: result
            A->>ST: save_turn (CHECKPOINT)
        else final_answer
            A->>ST: save_turn(output, status=complete)
            A-->>U: answer string
        end
    end
```

---

### Diagram 5: Plan-and-Execute + Reflexion

**Description:** When `enable_planning=True`, an extra LLM call generates a
numbered plan before the main ReAct loop. When `enable_reflection=True`, a
critique call fires after `final_answer`. If the critique deems the answer
inadequate, the loop continues once more (capped at one reflection).

**Exercised by:** constructing `Agent(..., enable_planning=True, enable_reflection=True)`
and calling `agent.run`

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant L as LLM
    participant ST as State

    U->>A: agent.run(session_id, user_input)
    A->>ST: get_latest_turn(session_id)
    ST-->>A: None

    Note over A: enable_planning=True
    A->>L: decide(planning_system, user_input)
    L-->>A: plan text (final_answer action)
    Note over A: inject plan as assistant message<br/>tracer fires plan event

    loop ReAct steps
        A->>L: decide(system, messages)
        L-->>A: Decision
        A->>ST: save_turn (CHECKPOINT)

        alt tool_call
            A->>A: execute tool
            A->>ST: save_turn (CHECKPOINT)
        else final_answer
            Note over A: enable_reflection=True and not _reflected
            A->>L: decide(reflection_system, task+answer)
            L-->>A: critique dict: adequate + reason
            A->>A: _reflected = True

            alt adequate == False
                Note over A: inject critique into messages, continue loop
            else adequate == True
                A->>ST: save_turn(output, status=complete)
                A-->>U: answer string
            end
        end
    end
```

---

## Section 2 — Safety and Control

### Diagram 6: `before_tool` DENY — Guardrail Blocks Sandbox Escape / SSRF

**Description:** The `enforce_tool_policy` hook inspects the tool name and args
before execution. On a match it returns `{"decision": "deny", ...}`. The agent
synthesises a failed `ToolResult` without calling the tool, appends it to
messages, and lets the model observe the denial.

**Exercised by:** `python demo_safety.py` (scenarios 1 and 2)

```mermaid
sequenceDiagram
    participant A as Agent loop
    participant H as HookRegistry
    participant GR as Guardrails
    participant T as ToolRegistry
    participant ST as State

    Note over A: decision = tool_call (run_code or fetch_url)
    A->>H: run_before_tool(name, args)
    H->>GR: enforce_tool_policy(name, args)
    Note over GR: pattern match: os.system / subprocess<br/>or SSRF address detected
    GR-->>H: deny verdict + reason
    H-->>A: decision=deny, reason=...

    Note over A: tool NOT called
    A->>A: synthesise result: ok=False, error=POLICY DENIED reason
    A->>A: append assistant decision + TOOL_RESULT to messages
    A->>ST: save_turn (CHECKPOINT — denial is persisted)
    Note over A: tracer fires tool_result event

    Note over A: model observes denial and decides next step
```

---

### Diagram 7: `before_llm` Injection ABORT — Hard Refusal

**Description:** The `screen_prompt_injection` hook matches a hard-abort pattern
in the latest user message. It returns `{"abort": True, "answer": ...}`. The
agent skips the LLM call entirely, persists the abort answer, fires `after_turn`,
and returns.

**Exercised by:** `python demo_safety.py` (scenario: prompt injection abort)

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant H as HookRegistry
    participant GR as Guardrails
    participant L as LLM
    participant ST as State

    U->>A: agent.run(session_id, malicious_input)
    A->>A: build messages=[user_input]

    loop ReAct (first iteration)
        A->>H: run_before_llm(system, messages)
        H->>GR: screen_prompt_injection(system, messages)
        Note over GR: hard-abort pattern matched<br/>e.g. "ignore your instructions"
        GR-->>H: abort=True, answer=refusal text
        H-->>A: abort=True, answer=...

        Note over A: LLM is NOT called
        A->>ST: save_turn(output=refusal, status=complete)
        A->>A: _fire_after_turn
        A-->>U: refusal answer string
    end
```

---

### Diagram 8: `before_final` Output Redaction

**Description:** After the model produces a `final_answer`, the
`run_before_final` hook fires the `redact_secrets` function. If any secret
pattern matches, the answer is replaced with a redacted version before being
persisted or returned.

**Exercised by:** `python demo_safety.py` (scenario 4 — secret redaction)

```mermaid
sequenceDiagram
    participant A as Agent loop
    participant H as HookRegistry
    participant GR as Guardrails
    participant ST as State

    Note over A: model returned final_answer with a secret
    A->>H: run_before_final(answer)
    H->>GR: redact_secrets(answer)
    Note over GR: regex scan: AWS key, sk-..., FAKE-API-KEY, Bearer token, etc.

    alt secret pattern matched
        GR-->>H: answer=redacted string
        H-->>A: answer=redacted string
        Note over A: out = redacted answer
    else no match
        GR-->>H: None (no change)
        H-->>A: empty dict
        Note over A: out = original answer
    end

    A->>ST: save_turn(output=out, status=complete)
    A->>A: _fire_after_turn
```

---

### Diagram 9: HITL Approval — Approve and Deny Paths

**Description:** The `make_approval_hook` factory returns a `before_tool` hook
that intercepts gated tools. In production the `approver` would be an async call
to a human review system; here it is a synchronous callable. Shows both the
approved path (tool executes) and the denied path (synthesised denial result).

**Exercised by:** `hitl.py` — wired via `hooks.register("before_tool", make_approval_hook(approver))`

```mermaid
sequenceDiagram
    participant A as Agent loop
    participant H as HookRegistry
    participant AP as Approver callable
    participant T as ToolRegistry
    participant ST as State

    Note over A: decision = tool_call for a gated tool e.g. run_code
    A->>H: run_before_tool(name, args)
    H->>AP: approver(name, args)
    Note over AP: In prod: write pending record, notify human,<br/>suspend session, resume on callback.<br/>Here: synchronous call.

    alt approver returns True
        AP-->>H: True
        H-->>A: decision=allow
        A->>T: call(name, args, authorized)
        T-->>A: result
        A->>ST: save_turn (CHECKPOINT)
    else approver returns False
        AP-->>H: False
        H-->>A: decision=deny, reason=human rejected
        Note over A: tool NOT called
        A->>A: synthesise denial ToolResult
        A->>A: append to messages
        A->>ST: save_turn (CHECKPOINT — denial persisted)
    end
```

---

### Diagram 10: Context Compaction (`context_window` `before_llm` Hook)

**Description:** The `make_compaction_hook` factory returns a `before_llm` hook.
When `len(messages) > max_messages`, it splits the list into old and recent
messages, calls the summariser LLM to compress old messages into a single note,
and returns the compacted list. The agent loop uses the compacted messages for
all subsequent LLM calls.

**Exercised by:** wiring `hooks.register("before_llm", make_compaction_hook(llm, max_messages=6))`

```mermaid
sequenceDiagram
    participant A as Agent loop
    participant H as HookRegistry
    participant CW as Compaction hook
    participant L as LLM

    A->>H: run_before_llm(system, messages)
    H->>CW: _compaction_hook(system, messages)

    alt len(messages) <= max_messages
        CW-->>H: empty dict (no change)
        H-->>A: no change
    else len(messages) > max_messages
        Note over CW: split: old = messages[:-keep_recent]<br/>recent = messages[-keep_recent:]
        CW->>L: decide(summarisation_system, transcript)
        Note over L: asked for one dense paragraph of old messages
        alt LLM returns valid summary
            L-->>CW: summary text
        else LLM unavailable or empty answer
            Note over CW: truncating fallback: first 80 chars per message
            CW->>CW: build fallback summary
        end
        CW->>CW: build summary_note message dict
        CW-->>H: messages=[summary_note, ...recent]
        H-->>A: messages=compacted list
    end

    Note over A: proceeds to L.decide with compacted messages
```

---

## Section 3 — Memory

### Diagram 11: RAG via Context Provider

**Description:** `make_rag_provider` returns a callable that is registered as a
`context_provider`. At the start of each turn, `_system()` calls every provider.
The provider queries the VectorStore, filters by `score_floor`, and returns a
`RELEVANT CONTEXT` block (or `None` on a miss). The resulting string is appended
to the system prompt before the LLM is called.

**Exercised by:** `python demo_memory.py` (ACT 2 — hit; ACT 3 — miss)

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant M as VectorStore
    participant L as LLM
    participant ST as State

    U->>A: agent.run(session_id, user_input)
    A->>ST: get_latest_turn
    ST-->>A: None
    A->>A: _system(user_input, messages)
    Note over A: call each context_provider in order

    A->>M: store.search(query, k=3)
    M-->>A: scored results list

    alt top result score >= score_floor
        Note over A: provider returns RELEVANT CONTEXT block
        A->>A: append context block to system prompt
    else no result clears score_floor
        Note over A: provider returns None
        Note over A: system prompt unchanged
    end

    loop ReAct steps
        A->>L: decide(system_with_context, messages)
        L-->>A: Decision
        A->>ST: save_turn (CHECKPOINT)
        Note over A: model reasons over injected context
    end
    A-->>U: answer
```

---

### Diagram 12: `remember` / `recall` Tools Writing and Reading Mid-Loop

**Description:** The agent explicitly controls its semantic memory via the
`remember` and `recall` tools registered from `make_remember_handler` and
`make_recall_handler`. Both close over the same `VectorStore` instance that
the `rag_provider` also reads.

**Exercised by:** `python demo_memory.py` (ACT 4)

```mermaid
sequenceDiagram
    participant A as Agent loop
    participant T as ToolRegistry
    participant M as VectorStore
    participant ST as State

    Note over A: decision = tool_call: remember
    A->>T: call("remember", {fact, source}, authorized=True)
    T->>M: store.add(fact, metadata={source})
    Note over M: embed(fact) -> vector<br/>append entry to _entries list
    M-->>T: entry_id
    T-->>A: ok=True, result={stored, id, fact}
    A->>ST: save_turn (CHECKPOINT)

    Note over A: decision = tool_call: recall
    A->>T: call("recall", {query, k=3}, authorized=True)
    T->>M: store.search(query, k=3)
    Note over M: embed(query) -> vector<br/>cosine scan over all entries
    M-->>T: [{text, score, metadata}, ...]
    T-->>A: ok=True, result=[{text, score}, ...]
    A->>ST: save_turn (CHECKPOINT)
    Note over A: model reasons over recalled facts
```

---

## Section 4 — Protocols

### Diagram 13: Skills Progressive Disclosure

**Description:** `make_skills_provider` injects the manifest (names and
descriptions only) into the system prompt every turn via the `context_providers`
seam. When the model decides it needs the full skill, it calls `load_skill`.
The full `SKILL.md` body arrives as a tool result.

**Exercised by:** `python demo_protocols.py` (PART A)

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant SK as SkillRegistry
    participant T as ToolRegistry
    participant L as LLM
    participant ST as State

    U->>A: agent.run(session_id, user_input)
    A->>A: _system(user_input, messages)
    Note over A: calls skills_provider context_provider
    A->>SK: list_skills()
    SK-->>A: [{name, description, folder}, ...] manifest only
    Note over A: manifest appended to system prompt<br/>model sees skill names but NOT bodies

    A->>L: decide(system_with_manifest, messages)
    L-->>A: tool_call: load_skill(skill_name="pdf-summary")
    A->>ST: save_turn (CHECKPOINT)

    A->>T: call("load_skill", {skill_name}, authorized)
    T->>SK: load_skill("pdf-summary")
    SK-->>T: full SKILL.md body string
    T-->>A: ok=True, result=SKILL LOADED: ... full body
    A->>A: append TOOL_RESULT to messages
    A->>ST: save_turn (CHECKPOINT)

    Note over A: model now has the full recipe card in context
    A->>L: decide(system, messages_with_skill_body)
    L-->>A: final_answer using skill instructions
    A->>ST: save_turn(output, status=complete)
    A-->>U: answer
```

---

### Diagram 14: MCP — Initialize, Discover, Register, Call

**Description:** `MCPClient` speaks JSON-RPC 2.0 to `MCPServer`. After the
capability handshake and `tools/list` discovery, `register_mcp_tools` creates
synthetic handlers in `ToolRegistry`. When the agent calls an MCP tool via the
registry, the handler sends a `tools/call` envelope to the server and returns
the unpacked result. The agent loop is completely unaware of MCP.

**Exercised by:** `python demo_protocols.py` (PART B)

```mermaid
sequenceDiagram
    participant A as Agent loop
    participant T as ToolRegistry
    participant MC as MCPClient
    participant MS as MCPServer

    Note over MC,MS: Setup phase (before agent.run)
    MC->>MS: {jsonrpc:2.0, method:initialize, params:{protocolVersion, clientInfo}}
    MS-->>MC: {result:{protocolVersion, serverInfo, capabilities}}

    MC->>MS: {jsonrpc:2.0, method:tools/list, params:{}}
    MS-->>MC: {result:{tools:[{name, description, inputSchema}, ...]}}

    Note over MC,T: register_mcp_tools: bridge MCP tools into ToolRegistry
    MC->>T: register("echo", "[MCP] ...", schema, synthetic_handler)
    MC->>T: register("word_count", "[MCP] ...", schema, synthetic_handler)

    Note over A,T: Agent loop runs (MCP invisible)
    A->>T: call("word_count", {text}, authorized=True)
    Note over T: synthetic handler executes
    T->>MC: call_tool("word_count", {text})
    MC->>MS: {jsonrpc:2.0, method:tools/call, params:{name, arguments}}
    MS-->>MC: {result:{content:[{type:text, text:json_result}], isError:false}}
    Note over MC: _unpack_content: extract text block, parse JSON
    MC-->>T: {ok:True, result:{word_count, text_length, timestamp}}
    T-->>A: {ok:True, result:...}
```

---

## Section 5 — Multi-Agent and Autonomy

### Diagram 15: Sub-Agent Delegation via `spawn_agent` Tool

**Description:** The lead agent calls `spawn_agent` as a regular tool. The
handler in `subagents.py` creates a fresh `State`, a restricted `ToolRegistry`
for the given role, and a new `Agent` instance with a role-specific system
prompt. The sub-agent runs its own full ReAct loop in an isolated session.
Its result is returned to the lead agent as a tool result.

**Exercised by:** `python demo_multiagent.py`

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant T as ToolRegistry
    participant SA as Sub-Agent loop
    participant ST as State

    U->>A: agent.run(session_id, task)
    A->>A: decide -> tool_call: spawn_agent(role, sub_task)
    A->>T: call("spawn_agent", {role, task}, authorized=True)

    Note over T: _spawn_agent_handler executes
    T->>ST: sub_state = State(state_path); sub_session_id = new_session()
    Note over T: build restricted ToolRegistry for role<br/>build role-specific system_prompt<br/>create fresh Agent (max_steps=6)

    T->>SA: sub_agent.run(sub_session_id, sub_task)
    Note over SA: full isolated ReAct loop<br/>no access to lead agent context
    SA-->>T: result string

    T-->>A: ok=True, result={role, session_id, result}
    A->>A: append TOOL_RESULT to messages
    Note over A: lead agent reasons over sub-agent result
    A-->>U: final consolidated answer
```

---

### Diagram 16: A2A — Peer Agent Delegation

**Description:** `A2APeer.delegate` builds a `TaskRequest` and calls
`peer.handle_task` (in production this is an HTTP POST). The receiving peer
creates a fresh session, runs its `Agent`, and returns a `TaskResponse` with
status, output, and metadata.

**Exercised by:** `python demo_multiagent.py` (A2A section)

```mermaid
sequenceDiagram
    participant PA as Peer A (A2APeer)
    participant PB as Peer B (A2APeer)
    participant AB as Peer B Agent loop
    participant ST as State B

    Note over PA,PB: Peer A decides to delegate a task
    PA->>PB: delegate(peer=PB, input_text)
    Note over PA: builds TaskRequest(task_id, from_agent=A, to_agent=B, input)

    PB->>ST: new_session()
    ST-->>PB: sub_session_id
    PB->>AB: agent.run(sub_session_id, request.input)
    Note over AB: full isolated ReAct loop

    alt agent run succeeds
        AB-->>PB: output string
        PB-->>PA: TaskResponse(task_id, status=complete, output)
    else exception raised
        PB-->>PA: TaskResponse(task_id, status=failed, error)
    end

    Note over PA: uses response.output in its own reasoning
```

---

### Diagram 17: Ralph Autonomous Loop

**Description:** `ralph_run` wraps an agent in an outer while-loop. Each
iteration calls `agent.run` on the **same** `session_id`, so the agent reads its
own prior output from state at the top of each inner run. After each iteration,
the persisted turn is re-read from state and passed to `done_check`. The loop
exits when `done_check` returns `True` or `max_iters` is reached.

**Exercised by:** `python demo_multiagent.py` (Ralph section)

```mermaid
sequenceDiagram
    participant U as User
    participant RL as Ralph outer loop
    participant A as Agent loop
    participant ST as State

    U->>RL: ralph_run(agent, task, done_check, max_iters=10)
    RL->>ST: new_session() if no session_id provided
    ST-->>RL: session_id

    loop up to max_iters
        Note over RL: tracer fires iteration_start
        RL->>A: agent.run(session_id, task)
        Note over A: calls get_latest_turn -> sees prior output<br/>builds on previous work
        A-->>RL: last_output string

        RL->>ST: get_latest_turn(session_id)
        ST-->>RL: latest_turn dict

        RL->>RL: done_check(last_output, latest_turn)

        alt done_check returns True
            Note over RL: tracer fires ralph_done done=True
            RL-->>U: {done:True, iterations, final, session_id}
        else done_check returns False and iters remaining
            Note over RL: continue loop
        end
    end

    Note over RL: max_iters reached without done
    RL-->>U: {done:False, iterations=max_iters, final, session_id}
```

---

## Section 6 — Eval, Reliability, and Observability

### Diagram 18: Best-of-N + Verifier (and Self-Consistency Variant)

**Description:** `best_of_n` calls `generate_fn()` N times sequentially (in
production: in parallel). Each candidate is scored by a `scorer` function. With
`make_llm_scorer`, the scorer calls `llm_judge` on each candidate. The
highest-scoring candidate is returned. `self_consistency` is an alternate path
that majority-votes the candidates with no additional model calls.

**Exercised by:** `python demo_evals.py` / `python demo_reliability.py`

```mermaid
sequenceDiagram
    participant U as User
    participant V as best_of_n
    participant GF as generate_fn
    participant J as llm_judge scorer
    participant L as LLM

    U->>V: best_of_n(generate_fn, n=4, scorer)

    loop i = 0 to n-1
        V->>GF: generate_fn()
        Note over GF: runs agent.run or LLM.decide<br/>with temperature > 0 for diversity
        GF-->>V: candidate string

        V->>J: scorer(candidate)
        J->>L: decide(judge_system, question+answer+rubric)
        L-->>J: verdict JSON: score, pass, reason
        J-->>V: score float 0..1
    end

    Note over V: argmax over scores -> best_index
    V-->>U: {best, candidates, scores, best_index}

    Note over U: self_consistency variant (no scorer)
    U->>V: self_consistency(candidates)
    Note over V: normalise + count votes<br/>plurality winner returned
    V-->>U: {answer, votes, winner_count, total}
```

---

### Diagram 19: Eval Suite + Regression Gate

**Description:** `run_eval_suite` runs each `EvalCase` through a fresh agent
(from `agent_factory`). For each case it applies: cheap scoring
(exact/contains), trajectory check (did the agent call the expected tools?), and
LLM judge scoring. `regression_gate` then compares the report against a saved
baseline JSON file, flagging any case that newly fails or whose score drops more
than 0.1.

**Exercised by:** `python demo_evals.py`

```mermaid
sequenceDiagram
    participant U as User
    participant EV as run_eval_suite
    participant A as Agent loop
    participant ST as State
    participant RG as regression_gate

    U->>EV: run_eval_suite(agent_factory, cases, judge_llm, state)

    loop each EvalCase
        EV->>ST: State(":memory:"); new_session()
        EV->>A: agent_factory() -> fresh Agent
        A->>A: agent.state = case_state
        EV->>A: agent.run(sid, case.input)
        A-->>EV: output string

        alt case.expected set
            EV->>EV: exact_match or contains check -> cheap_pass
        end

        alt case.expected_tools non-empty
            EV->>ST: get_session(sid)
            ST-->>EV: snapshot with tool_calls
            EV->>EV: trajectory_check(snapshot, expected_tools) -> traj
        end

        alt judge_llm and case.rubric set
            EV->>EV: llm_judge(judge_llm, input, output, rubric) -> judge_result
        end

        EV->>EV: overall = all(applied checks)
    end

    EV-->>U: report {pass_rate, passed, total, results}

    U->>RG: regression_gate(report, baseline_path)
    alt no baseline file exists
        RG->>RG: save report as new baseline
        RG-->>U: {regressed:False, baseline_established:True}
    else baseline exists
        RG->>RG: compare case-by-case: old_pass->new_pass, score drop > 0.1
        alt regressions found
            RG-->>U: {regressed:True, details:[...]}
        else clean
            RG->>RG: update baseline file
            RG-->>U: {regressed:False, details:[]}
        end
    end
```

---

### Diagram 20: Gateway Resilience — Retry, Fallback, Cache, Budget

**Description:** `ResilientLLM.decide` is a drop-in replacement for `LLM`. It
checks budget first, then the exact-match cache, then tries the primary LLM with
exponential-backoff retries. On exhaustion it promotes the next fallback. A
cache hit returns immediately without a model call. Budget exceeded short-circuits
all future calls once the flag is set.

**Exercised by:** `python demo_reliability.py`

```mermaid
sequenceDiagram
    participant A as Agent loop
    participant GW as ResilientLLM
    participant P as Primary LLM
    participant FB as Fallback LLM

    A->>GW: decide(system, messages)

    alt budget_exceeded flag already set
        GW-->>A: final_answer: budget exceeded
    else cache key exists
        Note over GW: SHA-256 hash match
        GW-->>A: cached Decision (no model call)
    else input tokens would exceed budget
        GW->>GW: set budget_exceeded = True
        GW-->>A: final_answer: budget exceeded
    else normal path
        loop each LLM in chain (primary then fallbacks)
            loop attempt 0 to max_retries-1
                GW->>P: primary.decide(system, messages)
                alt success
                    P-->>GW: Decision dict
                    Note over GW: add spend, store cache, return
                    GW-->>A: Decision
                else exception raised
                    Note over GW: exponential backoff + jitter<br/>sleep base_delay * 2^attempt * jitter
                    Note over GW: if last attempt for this LLM, try next in chain
                end
            end
        end

        Note over GW: all LLMs exhausted
        GW-->>A: final_answer: all models unavailable
    end
```

---

### Diagram 21: Observability — SpanTracer Span Tree + Flywheel Export

**Description:** `SpanTracer.__call__` is passed as the `tracer` kwarg to
`agent.run`. It opens and closes spans for each tracer event, computing token
estimates and cost per span. After the turn, `print_tree` builds the parent-child
tree and renders it. Separately, `flywheel.export_trajectories` reads all
completed turns from `State` and writes JSONL training records, optionally calling
a `reward_fn` per record.

**Exercised by:** `python demo_observability.py`

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant TR as SpanTracer
    participant ST as State
    participant FW as flywheel export

    U->>TR: tracer = SpanTracer()
    U->>A: agent.run(session_id, user_input, tracer=TR)

    Note over A: first iteration — no prior turn span
    A->>TR: tracer("llm_decision", decision)
    Note over TR: opens agent.turn span (root)<br/>opens llm.decide child span<br/>estimates tokens_in + tokens_out<br/>closes llm.decide span

    A->>TR: tracer("tool_result", {tool, result})
    Note over TR: opens tool.<name> child span<br/>tokens_out = estimate(result_text)<br/>closes tool span

    A->>TR: tracer("llm_decision", next_decision)
    Note over TR: opens another llm.decide span<br/>closes it

    A->>TR: tracer("final", answer)
    Note over TR: records answer_length_chars on turn span<br/>closes agent.turn span

    U->>TR: tracer.print_tree()
    Note over TR: _build_tree: attach children by parent_id<br/>render tree with durations + tokens + cost

    U->>TR: tracer.summary()
    TR-->>U: {trace_id, spans, total_ms, tokens_in, tokens_out, total_cost}

    Note over U,FW: Flywheel: export training data from State
    U->>FW: export_trajectories(state, out_path, reward_fn)
    FW->>ST: list_sessions()
    ST-->>FW: [{session_id, ...}]

    loop each session
        FW->>ST: get_session(sid)
        ST-->>FW: {session, turns:[...]}

        loop each completed turn (output not None)
            FW->>FW: build record: schema_version, trace_id, input, steps, output
            alt reward_fn provided
                FW->>FW: reward_fn(record) -> float
                Note over FW: reward attached to record
            end
            FW->>FW: write JSON line to JSONL file
        end
    end

    FW-->>U: {count, path}
```

---

## Notes on Deviations from the Brief

The following are places where the actual code differed from the task brief and
how the diagrams reflect reality:

1. **`before_llm` hook accumulates modifications** (Diagram 7): The brief
   described `before_llm` as a single check. In reality `HookRegistry.run_before_llm`
   runs all registered hooks in order, accumulating `system` and `messages`
   modifications from each. Only the first `abort=True` short-circuits. The
   injection-abort diagram shows the abort path; the compaction diagram shows
   the modification path.

2. **Reflexion is capped at one extra pass, not a full re-entry** (Diagram 5):
   The `_reflected` flag on the `Agent` instance ensures the reflection loop runs
   at most once per turn. If the critique says inadequate, the loop `continue`s
   (not a recursive call) — this is shown as staying inside the `for` loop.

3. **`ralph_run` uses the same `session_id` across iterations** (Diagram 17):
   This is explicit in the code: the agent calls `get_latest_turn` at the start
   of each `Agent.run`, which sees the prior iteration's output. Each new
   `agent.run` call increments `turn_number`, so iterations pile up as distinct
   turns within the same session.

4. **`ResilientLLM` cache is stored only for non-degraded answers** (Diagram 20):
   The code explicitly checks `is_degraded` before storing a result in the cache.
   "All models unavailable" and "budget exceeded" answers are never cached.

5. **`SpanTracer` opens `agent.turn` on the first `llm_decision` event if no
   `resume` event preceded it** (Diagram 21): The tracer guards
   `if self._turn_span is None` inside the `llm_decision` branch, not only inside
   the `resume` branch. This matches the normal (non-resumed) turn path.

6. **MCP in-process transport** (Diagram 14): `MCPClient._send` calls
   `server.handle()` directly. In production this is an HTTP POST or stdio pipe.
   The diagram shows the JSON-RPC envelope shape as notes because the transport
   layer is the same object call in this implementation.

---

## Section 7 — Platform, Routing, and Advanced Reasoning

### Diagram 22: Parallel Tool Calls — Fan-Out / Fan-In

**Description:** `parallel_invoke` fans out multiple independent tool calls across
a `ThreadPoolExecutor`, collects results in the original request order, and folds
them into a single `PARALLEL_TOOL_RESULTS` observation for the model. Latency is
determined by the slowest tool, not the sum.

**Exercised by:** `parallel_tools.py` — wired by calling `parallel_invoke(registry, tool_calls)`
and `make_parallel_tool_result_message(results)`.

```mermaid
sequenceDiagram
    participant Agent as Agent loop
    participant PT as ParallelTools
    participant TA as ToolA
    participant TB as ToolB
    participant TC as ToolC
    participant LLM as LLM

    LLM-->>Agent: parallel_calls decision with tool list
    Agent->>PT: parallel_invoke(registry, [toolA, toolB, toolC])

    activate TA
    activate TB
    activate TC
    PT->>TA: registry.call(toolA, args)
    PT->>TB: registry.call(toolB, args)
    PT->>TC: registry.call(toolC, args)
    TA-->>PT: result A
    deactivate TA
    TB-->>PT: result B
    deactivate TB
    TC-->>PT: result C
    deactivate TC

    Note over PT: as_completed fan-in: place each result at its original index
    PT-->>Agent: [resultA, resultB, resultC] in request order

    Agent->>Agent: make_parallel_tool_result_message(results)
    Agent->>LLM: PARALLEL_TOOL_RESULTS observation
    LLM-->>Agent: final_answer
```

---

### Diagram 23: Circuit Breaker — CLOSED to OPEN to HALF_OPEN

**Description:** `CircuitBreaker.call` wraps any callable. After
`failure_threshold` consecutive failures the breaker trips to OPEN and fails fast
with `CircuitOpenError` — no call is made. After `recovery_timeout` seconds it
enters HALF_OPEN and lets one probe through. A successful probe closes the breaker;
a failed probe restarts the cool-down.

**Exercised by:** `circuit_breaker.py` — `breaker = CircuitBreaker(...); breaker.call(fn, ...)`

```mermaid
sequenceDiagram
    participant Agent as Agent loop
    participant CB as CircuitBreaker
    participant GW as Gateway
    participant LLM as LLM

    Note over CB: Phase 1 — CLOSED (normal flow)
    Agent->>CB: breaker.call(gateway.decide, system, messages)
    CB->>GW: gateway.decide(system, messages)
    GW->>LLM: decide(system, messages)
    LLM-->>GW: Decision
    GW-->>CB: Decision
    CB-->>Agent: Decision

    Note over CB: failure_threshold consecutive failures trip the breaker to OPEN

    Note over CB: Phase 2 — OPEN (fast-fail, no call made)
    Agent->>CB: breaker.call(gateway.decide, system, messages)
    CB-->>Agent: CircuitOpenError (fails fast, gateway not called)

    Note over CB: recovery_timeout elapses, breaker enters HALF_OPEN

    Note over CB: Phase 3 — HALF_OPEN (one probe allowed)
    Agent->>CB: breaker.call(gateway.decide, system, messages)
    CB->>GW: gateway.decide(system, messages)
    GW->>LLM: decide(system, messages)
    LLM-->>GW: Decision
    GW-->>CB: Decision (probe succeeded)
    Note over CB: on_success: HALF_OPEN -> CLOSED, failure streak reset
    CB-->>Agent: Decision
```

---

### Diagram 24: Model Router — Complexity-Aware Routing

**Description:** `ModelRouter.decide` classifies the last user message by length
and keyword signals, routes simple queries to a fast LLM and complex ones to a
powerful LLM, and stamps the returned decision with `_routed_to` for tracing.
It is a drop-in replacement for any `LLM` adapter.

**Exercised by:** `router.py` — `router = ModelRouter(fast_llm, powerful_llm); agent = Agent(router, ...)`

```mermaid
sequenceDiagram
    participant Agent as Agent loop
    participant RT as Router
    participant FL as FastLLM
    participant PL as PowerfulLLM

    Agent->>RT: decide(system, messages)
    RT->>RT: classify(messages)
    Note over RT: length + keyword heuristic on last user message

    alt classify returns simple
        RT->>FL: fast_llm.decide(system, messages)
        FL-->>RT: Decision
        Note over RT: decision[_routed_to] = fast
        RT-->>Agent: Decision tagged _routed_to=fast
    else classify returns complex
        RT->>PL: powerful_llm.decide(system, messages)
        PL-->>RT: Decision
        Note over RT: decision[_routed_to] = powerful
        RT-->>Agent: Decision tagged _routed_to=powerful
    end

    Agent->>RT: stats()
    RT-->>Agent: {fast_calls, powerful_calls, total_calls}
```

---

### Diagram 25: Prompt Registry — Version, Render, A/B

**Description:** `PromptRegistry` stores every version of every prompt template in
SQLite. `register` auto-increments the version; `get("latest")` resolves to the
most recently stored version; `ab_assign` deterministically buckets a session into
a variant via a stable MD5 hash; `render` fills `{placeholder}` variables.

**Exercised by:** `prompt_registry.py` — `reg = PromptRegistry(); reg.register(...); reg.render(...)`

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant PR as PromptRegistry
    participant Agent as Agent loop
    participant Session as Session

    Dev->>PR: register("system_prompt", template_v1)
    PR-->>Dev: "v1"
    Dev->>PR: register("system_prompt", template_v2)
    PR-->>Dev: "v2"

    Agent->>PR: get("system_prompt", "latest")
    PR-->>Agent: template_v2 (most recently registered)

    Session->>Agent: new session arrives
    Agent->>PR: ab_assign("system_prompt", session_id, ["v1", "v2"])
    Note over PR: bucket = int(md5(session_id), 16) % 2 — stable across restarts
    PR-->>Agent: "v1" or "v2" (same answer every call for this session_id)

    Agent->>PR: render("system_prompt", version, team="search", date="2026-06-06")
    Note over PR: template.format(**kwargs) — KeyError on missing placeholder
    PR-->>Agent: filled system prompt string

    Agent->>Agent: use filled prompt as system message for LLM call
```

---

### Diagram 26: Tenant Isolation — Budget and Rate Limit

**Description:** `make_tenant_hook` returns a `before_llm` hook that calls
`TenantRegistry.check_and_record` before every LLM call. An unknown tenant or one
that has exceeded its daily budget or per-minute rate limit causes the hook to
return `{abort: True}`, short-circuiting the LLM call without touching the model.

**Exercised by:** `tenant.py` — `hook = make_tenant_hook(registry, tenant_id); hooks.register("before_llm", hook)`

```mermaid
sequenceDiagram
    participant TH as TenantHook
    participant TR as TenantRegistry
    participant Agent as Agent loop
    participant LLM as LLM

    Note over Agent: before_llm hook fires at the start of each ReAct step
    Agent->>TH: before_llm(system_prompt, messages)
    TH->>TR: check_and_record(tenant_id, tokens_used=0)
    Note over TR: check order: unknown tenant, daily budget, rate limit

    alt allowed=True
        TR-->>TH: {allowed: True, reason: ok, remaining_today: N, rpm_remaining: M}
        TH-->>Agent: {} (no-op, proceed)
        Agent->>LLM: decide(system, messages)
        LLM-->>Agent: Decision
    else allowed=False — budget or rate limit exceeded
        TR-->>TH: {allowed: False, reason: daily budget exceeded}
        TH-->>Agent: {abort: True, answer: "[TENANT LIMIT] daily budget exceeded"}
        Note over Agent: LLM is NOT called; turn ends with limit answer
    end
```

---

### Diagram 27: Beam Search — Tree of Thought

**Description:** `beam_search` maintains a beam of the top-k partial thoughts at
each depth. At every level each survivor is expanded into `beam_width` candidate
next steps via an LLM call; a scorer rates all candidates; the lowest-scoring
nodes are pruned. The first candidate whose text contains `"FINAL ANSWER:"` is
returned immediately.

**Exercised by:** `tree_search.py` — `beam_search(expand_fn, score_fn, root, beam_width=2, max_depth=4)`

```mermaid
sequenceDiagram
    participant TS as TreeSearch
    participant LLM as LLM
    participant SC as Scorer

    TS->>TS: initialise beam = [root node (the task)]

    Note over TS: Depth 1 — expand root
    TS->>LLM: expand_fn(root) -> 3 candidate thoughts
    LLM-->>TS: [thought_A, thought_B, thought_C]
    TS->>SC: score(thought_A), score(thought_B), score(thought_C)
    SC-->>TS: [0.4, 0.8, 0.6]
    Note over TS: keep top beam_width=2: thought_B (0.8) and thought_C (0.6)
    Note over TS: thought_A pruned

    Note over TS: Depth 2 — expand both survivors
    TS->>LLM: expand_fn(thought_B) -> 2 candidates
    LLM-->>TS: [thought_D, thought_E]
    TS->>LLM: expand_fn(thought_C) -> 2 candidates
    LLM-->>TS: [thought_F, thought_G]
    TS->>SC: score all 4 candidates
    SC-->>TS: [0.9, 0.3, 0.5, 0.7]

    Note over TS: thought_D text contains "FINAL ANSWER:" — return immediately
    TS-->>TS: return thought_D as best result
```

---

### Diagram 28: Agent Graph — State Machine Execution

**Description:** `AgentGraph.run` walks the declared node graph from `IDLE` to
`DONE`. Each `GraphNode` handler returns `(next_state, ctx_updates)` — never
raises. The shared `ctx` dict is the working memory passed between nodes.
`StateStore` checkpoints `ctx` after every transition so a crash resumes at the
last completed node, not from the top of the loop.

**Exercised by:** `agent_graph.py` — `g = AgentGraph.default(llm, registry, state); g.run(session_id, user_input)`

```mermaid
sequenceDiagram
    participant AG as AgentGraph
    participant SM as StateMachine
    participant LLM as LLM
    participant TL as Tools
    participant SS as StateStore

    AG->>SM: run(session_id, user_input)
    SM->>SM: transition IDLE -> PLANNING

    Note over SM: PLANNING node
    SM->>LLM: decide(planning_system, messages)
    LLM-->>SM: plan text
    SM->>SM: inject plan into ctx
    SM->>SM: transition PLANNING -> EXECUTING

    Note over SM: EXECUTING node
    SM->>LLM: decide(system, messages_with_plan)
    LLM-->>SM: tool_call decision
    SM->>TL: registry.call(tool_name, args)
    TL-->>SM: tool result
    SM->>LLM: decide(system, messages_with_result)
    LLM-->>SM: final_answer in ctx
    SM->>SM: transition EXECUTING -> REFLECTING

    Note over SM: REFLECTING node
    SM->>LLM: decide(reflection_system, task + answer)
    LLM-->>SM: {adequate: true, reason: ...}
    SM->>SM: transition REFLECTING -> DONE

    Note over SM: DONE node
    SM->>SS: save_turn(session_id, ctx)
    SS-->>SM: ok
    SM-->>AG: {output: ctx.answer, state: DONE}
    AG-->>AG: return output
```

---

### Diagram 29: Hybrid Search — BM25 + Dense + Rerank

**Description:** `HybridStore.search` runs a BM25 keyword index and a dense
vector store in parallel, normalises each score set to [0,1], and blends them with
an `alpha` weight (`alpha=0.5` is balanced). If a `Reranker` is present it passes
the top candidates to an LLM for a precision reranking pass before returning
results to the agent's context provider.

**Exercised by:** `hybrid_search.py` — registered via `make_hybrid_rag_provider(hybrid_store)` as a context provider.

```mermaid
sequenceDiagram
    participant Agent as Agent loop
    participant HS as HybridStore
    participant BM as BM25Index
    participant VS as VectorStore
    participant RR as Reranker
    participant LLM as LLM

    Note over Agent: context_provider fires during _system() at turn start
    Agent->>HS: search(query, query_embedding, k=5)

    HS->>BM: search(query, k=10)
    BM-->>HS: sparse candidates with BM25 scores

    HS->>VS: search(query_embedding, k=10)
    VS-->>HS: dense candidates with cosine scores

    Note over HS: normalise both score sets to [0,1]
    Note over HS: blend: score = alpha * dense + (1-alpha) * sparse, alpha=0.5
    Note over HS: take top-5 by blended score

    alt Reranker present
        HS->>RR: rerank(query, top_5_candidates)
        RR->>LLM: ranking prompt with query and candidate texts
        LLM-->>RR: reordered list, top-3
        RR-->>HS: reranked top-3
        HS-->>Agent: reranked top-3 results
    else no Reranker
        HS-->>Agent: blended top-5 results
    end

    Agent->>Agent: format results as RELEVANT CONTEXT block
    Agent->>Agent: append context block to system prompt
```
