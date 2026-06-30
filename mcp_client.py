"""
mcp_client.py — The MCP Client + Bridge Adapter (the "procurement office").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
This file has two responsibilities:

1. MCPClient — speaks the MCP protocol to a server. It knows how to send the
   three core JSON-RPC 2.0 requests (initialize, tools/list, tools/call) and
   unpack the responses. It does NOT know what tools the server has; it discovers
   them at runtime via tools/list.

2. register_mcp_tools() — the BRIDGE ADAPTER. It takes an MCPClient and our
   in-process ToolRegistry and makes them talk to each other. It:
     a. Calls tools/list on the MCP server to discover available tools.
     b. For each discovered tool, registers a synthetic handler into our registry.
        That handler, when called by the agent loop, sends a tools/call JSON-RPC
        request to the MCP server and returns the result.
   After this, the agent loop is completely unaware that some tools live on an
   MCP server — it just calls tool_registry.call("echo", ...) the same way it
   calls "calculator". MCP is invisible to the agent loop. That is the value:
   the seam is pluggable.

Restaurant analogy: MCPClient is the procurement office. When the kitchen needs
a specialist ingredient (an MCP tool), the procurement office places the standard
order form (JSON-RPC request) with the correct supplier depot (MCP server) and
brings the delivery back to the kitchen in a familiar format (tool result dict).
The chef just sees "ingredient delivered" — they do not care which depot it came
from or what form was used.

Without MCP: the chef would need to know every supplier's unique ordering system.
With MCP: one standard order form works for every depot. Adding a new supplier
means deploying a new server, not changing the kitchen.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure API Management (APIM) connector pattern. The MCPClient is the generated
SDK/connector for an APIM-fronted service. The register_mcp_tools() bridge is
the Logic Apps / Power Automate "connector" that maps external API operations
into the internal tool vocabulary of an Azure AI Agent. In the Azure AI Foundry
SDK, this is called a "tool plugin" — the agent discovers remote capabilities
via OpenAPI spec (their equivalent of tools/list) and invokes them via HTTP.
MCP is a vendor-neutral version of that same pattern, now converging across
OpenAI, Anthropic, Google, and Microsoft.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
ADK's built-in MCP toolset support (MCPToolset) and Vertex AI's MCP integration
let an ADK agent connect to external MCP servers with a single configuration
block — no bespoke glue. The register_mcp_tools() bridge pattern is handled by
the framework, not hand-rolled per project.
DeepMind: MCP is the standard protocol so first- and third-party tool servers
plug into any agent runtime without bespoke integration on either side.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- MCPClient becomes an async client with connection pooling (aiohttp/httpx) and
  a per-call timeout + retry-with-backoff. A slow MCP server must not pin the
  agent loop; circuit breakers trip when error rates spike.
- The server is NOT an in-process object — MCPClient sends HTTP POST requests to
  a real URL (https://tool-server.internal/mcp) or spawns a subprocess and pipes
  stdin/stdout (local stdio transport). The rest of the code is identical.
- register_mcp_tools() runs at pod startup and refreshes on a TTL — new tools
  on the MCP server appear without restarting agent pods.
- Authentication: every MCPClient call carries a capability token (short-lived
  JWT or SPIFFE SVID) proving the agent is authorised. The MCP server validates
  it. Here we omit auth — PROD must not.
- Observability: MCPClient injects a trace_id into every request so a full agent
  turn is traceable across process and server boundaries.

================================================================================
## INTERVIEW ANGLE
================================================================================
MCPClient is a thin, dumb protocol driver — it sends envelopes and unpacks them.
All the intelligence is in register_mcp_tools(): that function is the BRIDGE
that makes external MCP capabilities indistinguishable from internal in-process
tools from the agent loop's perspective. That isolation is what makes the system
extensible: you can add an MCP server exposing 50 new tools without touching
agent.py, tools.py, or llm.py. The loop is stable; the capability surface grows
at the edges. That is the right architecture for a platform that must let 1000
teams ship tools independently.
"""

import json


# ---------------------------------------------------------------------------
# MCPClient
# ---------------------------------------------------------------------------

class MCPClient:
    """Speaks the MCP JSON-RPC 2.0 protocol to an MCP server.

    Wraps the three core methods (initialize, tools/list, tools/call) and
    handles the JSON-RPC envelope construction and response parsing.

    This implementation speaks to a server object (an MCPServer instance) via
    direct method calls, which is equivalent to reading/writing JSON lines over
    stdio. In a real deployment you would replace the `_send()` method with an
    HTTP POST or a subprocess pipe write — nothing else changes.

    Usage:
        server = MCPServer()
        client = MCPClient(server)
        client.initialize()
        tools = client.list_tools()
        result = client.call_tool("echo", {"text": "hello"})
    """

    def __init__(self, server, client_name="toy-agent", client_version="0.1.0"):
        """
        Args:
            server:         An MCPServer instance (or any object with a
                            .handle(request: dict) -> dict method). In a real
                            deployment this would be replaced by an HTTP session
                            or a subprocess pipe — the rest of the code is the same.
            client_name:    Sent in the initialize handshake so the server can log
                            which client connected.
            client_version: Client version string for the handshake.
        """
        self._server = server
        self._client_name = client_name
        self._client_version = client_version
        # Auto-incrementing request ID. JSON-RPC requires each request in a
        # session to have a unique id so responses can be correlated.
        self._next_id = 1
        # Tracks whether initialize() has been called. Tools should not be
        # listed or called before the handshake completes.
        self._initialized = False

    # ---- protocol methods ---------------------------------------------------

    def initialize(self) -> dict:
        """Send the MCP `initialize` request — the capability handshake.

        Must be called once before any other method. The server responds with
        its declared capabilities so the client knows what it can do.

        Returns:
            The server's capability description dict (protocolVersion, serverInfo).

        Raises:
            RuntimeError: if the server returns an error response.
        """
        response = self._send("initialize", {
            "protocolVersion": "2024-11-05",
            "clientInfo": {
                "name": self._client_name,
                "version": self._client_version,
            },
        })
        self._initialized = True
        return response

    def list_tools(self) -> list[dict]:
        """Send `tools/list` — discover what tools the server exposes.

        Returns a list of tool descriptors, each with:
          name        — string identifier
          description — human-readable purpose
          inputSchema — JSON Schema for the tool's arguments

        Returns:
            List of tool descriptor dicts.

        Raises:
            RuntimeError: if called before initialize() or if the server errors.
        """
        self._require_initialized()
        response = self._send("tools/list", {})
        # The result has a "tools" key containing the list.
        return response.get("tools", [])

    def call_tool(self, tool_name: str, arguments: dict) -> dict:
        """Send `tools/call` — invoke a named tool with the given arguments.

        Args:
            tool_name: The tool's name (must match a name from tools/list).
            arguments: Dict of arguments matching the tool's inputSchema.

        Returns:
            The tool's result content as parsed by _unpack_content().

        Raises:
            RuntimeError: if the server returns an error response.
        """
        self._require_initialized()
        response = self._send("tools/call", {
            "name": tool_name,
            "arguments": arguments,
        })
        # MCP wraps results in a "content" list of typed blocks.
        # We unpack it to a plain dict for compatibility with our registry.
        return self._unpack_content(response)

    # ---- internal helpers ---------------------------------------------------

    def _send(self, method: str, params: dict) -> dict:
        """Build a JSON-RPC 2.0 request, send it, and unpack the response.

        REAL TRANSPORT NOTE:
        In stdio mode this would be:
            line = json.dumps({"jsonrpc":"2.0","id":id,"method":method,"params":params})
            subprocess.stdin.write(line + "\n")
            response_line = subprocess.stdout.readline()
            return json.loads(response_line)

        In HTTP mode this would be:
            r = httpx.post(server_url, json=request, timeout=30)
            return r.json()

        Here we call server.handle() directly — the envelope structure is
        identical. This is the only line that changes when you add a real transport.

        Args:
            method: The JSON-RPC method name (e.g. "tools/list").
            params: The method parameters dict.

        Returns:
            The unwrapped result dict from the response envelope.

        Raises:
            RuntimeError: if the response contains an error object.
        """
        request_id = self._next_id
        self._next_id += 1

        # Build the JSON-RPC 2.0 request envelope.
        request = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params,
        }

        # PROD: replace this with: response = await http_client.post(url, json=request)
        # The server.handle() call is a stand-in for the network hop.
        response = self._server.handle(request)

        # Check for JSON-RPC error response.
        if "error" in response:
            err = response["error"]
            raise RuntimeError(
                f"MCP error {err['code']} from method {method!r}: {err['message']}"
            )

        return response.get("result", {})

    def _require_initialized(self):
        """Guard: raise if initialize() has not been called."""
        if not self._initialized:
            raise RuntimeError("MCPClient.initialize() must be called before using the client.")

    @staticmethod
    def _unpack_content(response: dict) -> dict:
        """Unpack an MCP tools/call response into a plain result dict.

        MCP wraps tool output in a content list:
          {"content": [{"type": "text", "text": "<json string>"}], "isError": false}

        We extract the first text block and parse it as JSON (if possible) so
        the caller gets a plain Python dict, not an MCP envelope.

        Args:
            response: The result dict from a tools/call response.

        Returns:
            A dict with the tool's output (parsed from the text block).
        """
        if response.get("isError"):
            return {"ok": False, "error": "MCP server reported isError=true"}

        content = response.get("content", [])
        if not content:
            return {"ok": True, "result": None}

        # Take the first text block (most tools return exactly one).
        first = content[0]
        if first.get("type") == "text":
            raw = first.get("text", "")
            try:
                return {"ok": True, "result": json.loads(raw)}
            except (json.JSONDecodeError, ValueError):
                # Not JSON — return as a plain string result.
                return {"ok": True, "result": raw}

        # Other content types (image, resource) — return the block as-is.
        return {"ok": True, "result": first}


# ---------------------------------------------------------------------------
# Bridge adapter: MCP -> ToolRegistry
# ---------------------------------------------------------------------------

def register_mcp_tools(mcp_client: MCPClient, tool_registry) -> list[str]:
    """Discover tools from an MCP server and register them into our ToolRegistry.

    This is the BRIDGE ADAPTER. After this call, the agent loop can call MCP
    tools exactly as it calls built-in in-process tools — via tool_registry.call()
    — with no awareness that some tools live on a remote MCP server.

    HOW IT WORKS:
    1. Calls tools/list on the MCP server to get the tool catalogue.
    2. For each MCP tool, creates a synthetic Python handler that, when called,
       sends a tools/call JSON-RPC request to the MCP server.
    3. Registers that handler into tool_registry under the MCP tool's name.

    The MCP inputSchema (JSON Schema) is also converted to our registry's simpler
    format (a dict of arg_name -> description) so list_tools() produces sensible
    output for the model's prompt.

    Args:
        mcp_client:    An initialised MCPClient instance.
        tool_registry: Our ToolRegistry instance to register tools into.

    Returns:
        List of tool names that were successfully registered.

    Note:
        If a tool name is already registered (e.g. a collision with a built-in
        tool), registration is skipped and a warning is printed. PROD: use a
        namespace prefix (e.g. "mcp__echo") to avoid collisions.
    """
    mcp_tools = mcp_client.list_tools()
    registered = []

    for tool_def in mcp_tools:
        name = tool_def["name"]
        description = tool_def.get("description", "(no description)")
        input_schema_json = tool_def.get("inputSchema", {})

        # Convert the JSON Schema inputSchema to our registry's simpler format.
        # Our format: {arg_name: "description or type"}.
        # JSON Schema format: {type: "object", properties: {arg_name: {type, description}}, required: [...]}
        simple_schema = _json_schema_to_simple(input_schema_json)

        # Build a synthetic handler that delegates to the MCP server.
        # IMPORTANT: use default-argument capture (mcp_client=mcp_client, name=name)
        # to avoid the classic Python closure-over-loop-variable bug — without
        # the defaults, all handlers would share the last value of `name`.
        def _make_handler(bound_client=mcp_client, bound_name=name):
            def _handler(**kwargs):
                """Delegate to the MCP server via tools/call JSON-RPC."""
                result = bound_client.call_tool(bound_name, kwargs)
                # The result is already {"ok": ..., "result": ...} from _unpack_content.
                # Our ToolRegistry wraps the handler's return in {"ok": True, "result": ...},
                # so we return the inner value to avoid double-wrapping.
                if result.get("ok"):
                    return result.get("result")
                else:
                    raise RuntimeError(result.get("error", "MCP call failed"))
            return _handler

        handler = _make_handler()

        try:
            tool_registry.register(
                name=name,
                description=f"[MCP] {description}",  # prefix so it's clear this is an MCP tool
                input_schema=simple_schema,
                handler=handler,
            )
            registered.append(name)
        except ValueError as exc:
            # Tool name collision — skip rather than crash.
            print(f"  [MCP BRIDGE WARN] skipping {name!r}: {exc}")

    return registered


def _json_schema_to_simple(json_schema: dict) -> dict:
    """Convert a JSON Schema object to our ToolRegistry's simple schema format.

    JSON Schema (what MCP uses):
        {
          "type": "object",
          "properties": {
            "text": {"type": "string", "description": "The text to echo."}
          },
          "required": ["text"]
        }

    Our simple format (what tools.py uses):
        {"text": "The text to echo. (required)"}

    This is a lossy conversion — we drop type constraints because our registry
    doesn't enforce them (type validation is a PROD concern). We keep the
    description and annotate required fields so the model's prompt is accurate.

    Args:
        json_schema: A JSON Schema dict (or empty dict if none).

    Returns:
        A simple {arg_name: description_string} dict.
    """
    simple = {}
    properties = json_schema.get("properties", {})
    required_fields = set(json_schema.get("required", []))

    for arg_name, arg_def in properties.items():
        desc = arg_def.get("description", arg_def.get("type", "value"))
        if arg_name in required_fields:
            desc = f"{desc} (required)"
        simple[arg_name] = desc

    return simple
