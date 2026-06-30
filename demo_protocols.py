"""
demo_protocols.py — Runnable Demo: Skills + MCP (the "live kitchen service").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
This script demonstrates Bundle C — the two capability-extension protocols —
in a runnable, dependency-free demo. It has two halves:

  PART A — SKILLS: Shows progressive disclosure in action. An agent is given a
  skills manifest via a context_provider (so it knows what skills exist cheaply,
  every turn). A ScriptedLLM forces a deterministic load_skill call so you can
  see the full skill body arrive in the tool result — exactly as a real model
  would trigger it when it decides it needs the full recipe.

  PART B — MCP: Shows the JSON-RPC 2.0 protocol in action. We spin up a toy
  MCPServer in-process, connect an MCPClient to it, print every JSON-RPC
  envelope exchanged, then call register_mcp_tools() so the MCP tools are
  visible inside our ToolRegistry. Finally we call one MCP tool through the
  registry — proving the agent loop is completely unaware it's talking to MCP.

Restaurant analogy: this is a "family meal" before dinner service — the team
runs through both the specials board system (skills) and the new supplier depot
connection (MCP) to make sure everything works before real customers arrive.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
An Azure DevOps pipeline integration test that fires up the agent runtime with
a mock model (ScriptedLLM), calls a skills provider pointing at Azure Blob
Storage, and calls an MCP tool server deployed as an Azure Function — all in a
single pipeline run, producing observable structured output for the test gate.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP: a Cloud Build integration test boots the runtime with a ScriptedLLM, a
skills provider backed by Cloud Storage, and an MCP tool server on Cloud Run
consumed via ADK's MCP toolset — one pipeline run, structured output for the
gate. DeepMind ships capabilities as MCP servers the runtime consumes uniformly.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
This script becomes an eval harness. ScriptedLLM becomes a deterministic eval
fixture; each "demo" becomes a scored test case with pass/fail criteria:
  - Does the agent load the correct skill for the given task? (precision)
  - Does the agent route to the correct MCP tool? (routing accuracy)
  - Does the MCP bridge correctly translate and return results? (bridge correctness)
Hundreds of these run in parallel on every PR. The demo output here is the
prototype of the eval report format — structured, readable, assertable.

================================================================================
## INTERVIEW ANGLE
================================================================================
This demo file is itself a design statement: the three concepts (Tool, Skill,
MCP) are exercised independently with the same agent loop, showing they are
COMPOSABLE — you can use any subset. Progressive disclosure (skills) and
protocol standardisation (MCP) solve different problems on the same capability
surface. The bridge adapter (register_mcp_tools) is the key pattern: it makes
the seam between external protocol and internal registry invisible to the loop.
"""

import json
import sys
import os

# Add the python-toy directory to the path so we can import our modules.
# (Needed when running from a different working directory.)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from state import State
from tools import ToolRegistry
from agent import Agent
from skills import SkillRegistry, make_skills_provider, make_load_skill_handler
from mcp_server import MCPServer
from mcp_client import MCPClient, register_mcp_tools

# Import ScriptedLLM from main.py (it lives there per the task spec).
from main import ScriptedLLM


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _banner(title: str):
    """Print a clearly visible section header."""
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _sub(title: str):
    """Print a sub-section divider."""
    print()
    print(f"--- {title} ---")


# ---------------------------------------------------------------------------
# PART A: SKILLS demo
# ---------------------------------------------------------------------------

def demo_skills():
    """Demonstrate progressive disclosure of skills via context_providers.

    What this shows:
    1. The agent's system prompt gets the MANIFEST automatically (cheap, every
       turn) — the model sees skill names and descriptions but NOT the bodies.
    2. The model calls load_skill (forced deterministically by ScriptedLLM).
    3. The full SKILL.md body arrives as a tool result — expensive, on demand.
    4. The model gives a final answer using the loaded instructions.

    We use ScriptedLLM to pin the model's decisions so this runs offline and
    deterministically. In a real deployment the model would read the manifest
    in the system prompt and decide for itself which skill to load.
    """
    _banner("PART A: SKILLS — Progressive Disclosure")

    # ---- 1. Build the skill registry ----------------------------------------
    _sub("Discovering skills from python-toy/skills/")
    registry = SkillRegistry()  # discovers from ./skills/ by default
    manifest = registry.list_skills()

    print(f"Found {len(manifest)} skill(s):")
    for s in manifest:
        print(f"  folder={s['folder']!r}  name={s['name']!r}")
        print(f"    desc: {s['description']}")

    # ---- 2. Build the context provider (manifest injection) ------------------
    _sub("Context provider: what the model sees in the system prompt (manifest only)")
    skills_provider = make_skills_provider(registry)

    # Simulate what the context_provider contributes on a real turn.
    # (user_input and messages are passed through so query-dependent retrieval
    # could filter the manifest; here we pass dummy values.)
    manifest_injection = skills_provider("help me summarise a PDF", [])
    print(manifest_injection)

    # ---- 3. Build tool registry with load_skill tool -------------------------
    _sub("Tool registry: registering load_skill tool")
    tool_registry = ToolRegistry()
    tool_registry.register(
        name="load_skill",
        description="Load the full instructions for a named skill into context. "
                    "Pass the skill's folder name (e.g. 'pdf-summary').",
        input_schema={"skill_name": "the folder name of the skill to load (required)"},
        handler=make_load_skill_handler(registry),
    )
    print("Registered tools:", [t["name"] for t in tool_registry.list_tools()])

    # ---- 4. Run the agent with ScriptedLLM -----------------------------------
    _sub("Agent run: ScriptedLLM forces load_skill then final_answer")

    # Script: the model reads the manifest (in system prompt), decides to load
    # the pdf-summary skill, then gives a final answer.
    scripted_llm = ScriptedLLM([
        # Step 1: model sees the manifest, decides to load the full pdf-summary skill.
        {
            "action": "tool_call",
            "tool": "load_skill",
            "args": {"skill_name": "pdf-summary"},
        },
        # Step 2: model has read the full skill body (in the tool result), gives answer.
        {
            "action": "final_answer",
            "answer": "I loaded the pdf-summary skill. It tells me to: (1) verify the "
                      "file path, (2) extract text via run_code, (3) detect section "
                      "headings, (4) generate key points from topic sentences, "
                      "(5) write a one-paragraph abstract, (6) return a JSON structure. "
                      "Guard-rails: 10 MB / 50-page cap; redact PII; report extraction "
                      "failures explicitly.",
        },
    ])

    # State uses a throwaway in-memory-equivalent path.
    state = State(os.path.join(_HERE, "_demo_skills.db"))
    sid = state.new_session()

    # context_providers=[skills_provider] is the seam — the manifest is injected
    # into the system prompt on every turn without touching agent.py.
    agent = Agent(
        llm=scripted_llm,
        tools=tool_registry,
        state=state,
        system_prompt="You are a helpful agent. Use skills when they apply.",
        context_providers=[skills_provider],
    )

    print(f"\nsession_id: {sid}")
    print("user input: 'Please summarise the quarterly report PDF for me.'")
    print()

    def _tracer(event, payload):
        if event == "llm_decision":
            action = payload.get("action")
            if action == "tool_call":
                print(f"  [THINK] tool_call -> {payload['tool']}({payload.get('args', {})})")
            else:
                print(f"  [THINK] final_answer")
        elif event == "tool_result":
            tool = payload["tool"]
            result = payload["result"]
            result_str = json.dumps(result)
            # Truncate long skill bodies in the trace — the full body is in the
            # agent's context; we just show the first 200 chars here.
            if len(result_str) > 200:
                result_str = result_str[:200] + "... [truncated for display]"
            print(f"  [ACT]   {tool} => {result_str}")
        elif event == "final":
            print(f"  [FINAL] {payload}")

    final = agent.run(sid, "Please summarise the quarterly report PDF for me.", tracer=_tracer)

    _sub("Skill body (what arrived in the tool result)")
    # Show the actual full body that was loaded (directly from registry for clarity).
    loaded_body = registry.load_skill("pdf-summary")
    # Show only the first 400 chars — the point is that it IS loaded, not the
    # entire content.
    print(loaded_body[:400] + "...\n[body continues — truncated here for display]")

    print()
    print("SKILLS DEMO COMPLETE.")
    print("Key observation: the manifest was injected for FREE every turn (context_provider).")
    print("The full body was loaded ONCE, ON DEMAND (load_skill tool call).")
    print("The agent loop (agent.py) was not modified.")

    # Clean up the throwaway DB.
    try:
        os.remove(os.path.join(_HERE, "_demo_skills.db"))
    except OSError:
        pass


# ---------------------------------------------------------------------------
# PART B: MCP demo
# ---------------------------------------------------------------------------

def demo_mcp():
    """Demonstrate the MCP JSON-RPC 2.0 protocol and the bridge adapter.

    What this shows:
    1. MCPServer and MCPClient exchange JSON-RPC 2.0 envelopes — we print every
       envelope so the protocol is visible.
    2. MCPClient.initialize() — the capability handshake.
    3. MCPClient.list_tools() — tool discovery without knowing the tools upfront.
    4. register_mcp_tools() — the bridge that makes MCP tools appear in our
       ToolRegistry as if they were built-in in-process tools.
    5. Calling an MCP tool through tool_registry.call() — the loop is unaware
       of MCP; it just calls a name.
    """
    _banner("PART B: MCP — JSON-RPC 2.0 Protocol + Bridge Adapter")

    # ---- 1. Spin up the MCP server ------------------------------------------
    _sub("Spinning up MCPServer (in-process, stands in for a real stdio/HTTP server)")
    server = MCPServer()
    print("MCPServer created. In production this would be a separate process.")
    print("Transport: stdio (newline-delimited JSON) or HTTP+SSE.")
    print("Here: in-process method calls — identical protocol, no plumbing noise.")

    # Instrument the server to print every JSON-RPC envelope exchanged.
    # We wrap server.handle() to intercept the envelopes for display purposes
    # without modifying mcp_server.py.
    _original_handle = server.handle

    def _instrumented_handle(request: dict) -> dict:
        print()
        print("  >> REQUEST envelope:")
        print("    ", json.dumps(request, indent=6).replace("\n", "\n    "))
        response = _original_handle(request)
        print("  << RESPONSE envelope:")
        print("    ", json.dumps(response, indent=6).replace("\n", "\n    "))
        return response

    server.handle = _instrumented_handle

    # ---- 2. Connect MCPClient and initialize --------------------------------
    _sub("MCPClient: initialize() — capability handshake")
    client = MCPClient(server, client_name="toy-agent", client_version="0.1.0")
    server_info = client.initialize()
    print(f"\nServer reported capabilities: {json.dumps(server_info, indent=2)}")

    # ---- 3. Tool discovery ---------------------------------------------------
    _sub("MCPClient: tools/list — discover tools from the server")
    mcp_tools = client.list_tools()
    print(f"\nDiscovered {len(mcp_tools)} MCP tool(s):")
    for t in mcp_tools:
        print(f"  name={t['name']!r}")
        print(f"    description: {t['description']}")
        print(f"    inputSchema: {json.dumps(t['inputSchema'])}")

    # ---- 4. Bridge adapter ---------------------------------------------------
    _sub("register_mcp_tools(): bridging MCP tools into our ToolRegistry")
    tool_registry = ToolRegistry()
    registered_names = register_mcp_tools(client, tool_registry)

    print(f"\nregistered_mcp_tools() returned: {registered_names}")
    print("ToolRegistry now contains:")
    for t in tool_registry.list_tools():
        print(f"  name={t['name']!r}  description={t['description']!r}")

    # ---- 5. Call MCP tool through our registry -------------------------------
    _sub("Calling MCP 'echo' tool through tool_registry.call() — no MCP awareness in caller")
    print("Calling: tool_registry.call('echo', {'text': 'hello from the agent loop'}, authorized=True)")
    print()

    result = tool_registry.call("echo", {"text": "hello from the agent loop"}, authorized=True)
    print(f"\nResult from tool_registry.call(): {json.dumps(result, indent=2)}")

    _sub("Calling MCP 'word_count' tool through tool_registry.call()")
    sample_text = "The MCP protocol bridges agents and tool servers using JSON-RPC 2.0."
    print(f"Calling: tool_registry.call('word_count', {{text: <sample>}}, authorized=True)")
    print(f"  text: {sample_text!r}")
    print()

    result2 = tool_registry.call("word_count", {"text": sample_text}, authorized=True)
    print(f"\nResult from tool_registry.call(): {json.dumps(result2, indent=2)}")

    # ---- 6. Run a full agent turn using MCP tools ----------------------------
    _sub("Full agent turn: ScriptedLLM calls MCP 'word_count' via the registry")

    # Turn off envelope printing for the agent run — we've already shown the protocol.
    server.handle = _original_handle

    scripted_llm = ScriptedLLM([
        {
            "action": "tool_call",
            "tool": "word_count",
            "args": {"text": "How many words are in this sentence right here?"},
        },
        {
            "action": "final_answer",
            "answer": "The sentence has 8 words.",
        },
    ])

    state = State(os.path.join(_HERE, "_demo_mcp.db"))
    sid = state.new_session()
    agent = Agent(
        llm=scripted_llm,
        tools=tool_registry,
        state=state,
        system_prompt="You are a helpful agent. MCP tools are available.",
    )

    def _mcp_tracer(event, payload):
        if event == "llm_decision":
            action = payload.get("action")
            if action == "tool_call":
                print(f"  [THINK] tool_call -> {payload['tool']}({payload.get('args', {})})")
            else:
                print(f"  [THINK] final_answer")
        elif event == "tool_result":
            print(f"  [ACT]   {payload['tool']} => {json.dumps(payload['result'])}")
        elif event == "final":
            print(f"  [FINAL] {payload}")

    print(f"\nsession_id: {sid}")
    print("user input: 'Count the words in: How many words are in this sentence right here?'")
    print()
    agent.run(
        sid,
        "Count the words in: How many words are in this sentence right here?",
        tracer=_mcp_tracer,
    )

    print()
    print("MCP DEMO COMPLETE.")
    print("Key observation: the agent loop called tool_registry.call('word_count', ...)")
    print("with ZERO knowledge that 'word_count' lives on an MCP server.")
    print("The bridge adapter (register_mcp_tools) made MCP invisible to the loop.")

    # Clean up.
    try:
        os.remove(os.path.join(_HERE, "_demo_mcp.db"))
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Summary: the three-line distinction
# ---------------------------------------------------------------------------

def print_distinction():
    """Print the Tool vs Skill vs MCP distinction — interview-ready."""
    _banner("SUMMARY: Tool vs Skill vs MCP")
    print("""
  TOOL  = a callable function; the model passes typed args and gets a result.
          Lives in the ToolRegistry; the agent DOES something with it.
          Example: calculator, fetch_url, run_code.

  SKILL = an instruction set loaded ON DEMAND (progressive disclosure).
          A folder with a SKILL.md: short manifest always in the system prompt;
          full body pulled only when the model calls load_skill.
          The model KNOWS HOW to tackle a class of task — which tools to call,
          in what order, with what guard-rails. Skills compose tools.
          Example: pdf-summary (tells the model HOW to summarise a PDF).

  MCP   = an open JSON-RPC 2.0 PROTOCOL — "USB-C for tools".
          Standardises tool DISCOVERY (tools/list) and INVOCATION (tools/call)
          across process and vendor boundaries so any MCP server plugs into any
          MCP-compliant agent. The bridge adapter (register_mcp_tools) makes MCP
          tools indistinguishable from built-in tools inside our ToolRegistry.
          Example: an external calculator server connected via MCP.

  Three lines for the interview:
    TOOL   = a callable function; the model passes args and gets a result.
    SKILL  = an instruction set, loaded on demand; guides WHICH tools to use and HOW.
    MCP    = the open protocol that standardises tool discovery + invocation across vendors.
""")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo_skills()
    demo_mcp()
    print_distinction()
