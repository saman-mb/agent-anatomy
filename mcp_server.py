"""
mcp_server.py — A Minimal MCP-Style Tool Server (the "supplier depot").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
MCP (Model Context Protocol) is an open standard — think of it as "USB-C for
AI tools". It defines a common language (JSON-RPC 2.0) so that any agent can
plug into any tool server without bespoke glue code. The server speaks JSON-RPC;
the client speaks JSON-RPC; a new tool server just needs to implement three
methods and it works with every compliant agent in the world.

This file is a MINIMAL IN-PROCESS STUB of an MCP server. It has:
  - Two toy tools: "echo" (repeats text) and "word_count" (counts words in text).
  - Three JSON-RPC 2.0 methods: initialize, tools/list, tools/call.
  - Proper JSON-RPC envelope handling: request format, success/error response.

WHY IN-PROCESS? In the real MCP specification, a server is a SEPARATE PROCESS
(or remote HTTP endpoint) connected to the client over stdio (newline-delimited
JSON-RPC) or HTTP+SSE. We implement it as a plain Python object here PURELY FOR
EDUCATIONAL CLARITY so you can read the protocol in one file without process
plumbing obscuring the structure. The protocol is identical; only the transport
is simplified.

Restaurant analogy: the MCP server is a specialist supplier depot. Your kitchen
(agent) doesn't know or care who supplies the truffles — it just places a
standard order form (JSON-RPC request). If you switch suppliers, the order form
stays the same. That standardisation is the whole value of MCP.

Without MCP: every agent has bespoke integration code for every tool vendor.
With MCP: tool servers and agent runtimes evolve independently. A server built
for Claude works with any MCP-compliant agent — GPT-based, Gemini-based, or a
toy like ours.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure API Management (APIM) + Azure Functions. APIM is the protocol layer
(routing, auth, rate limits, versioning) and each Azure Function is a tool. The
MCP `tools/list` method maps to APIM's API catalogue / OpenAPI spec endpoint;
`tools/call` maps to invoking a specific APIM-fronted function. The MCP spec
adds structured discovery and a standard envelope — APIM gives you the infra
but not the agent-specific schema contract.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
An MCP server exposing tools over JSON-RPC is deployable as a Cloud Run service
on GCP; ADK's MCPToolset then connects any ADK agent to it with minimal config.
The tools/list discovery and tools/call invocation are handled natively by the
ADK MCP integration, so no custom bridge adapter is required.
DeepMind: capability teams ship MCP servers independently; the agent runtime
consumes them uniformly via the same protocol, no per-team bespoke glue.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- The server is NOT in-process: it runs as a separate Deployment (k8s pod set)
  with its own autoscaler, independent of agent pods. You add a tool without
  touching the agent runtime — deploy a new server version, update the catalogue.
- Transport: stdio (subprocess pipes) for local tool use; HTTP+SSE for remote
  servers. Both are in the real MCP spec. We skip both for clarity.
- Auth: each tools/call carries a capability token (OAuth/SPIFFE) proving the
  caller is allowed to invoke this tool. The server validates it. Here we skip
  auth — PROD must not.
- Tool schema versioning: `tools/list` returns a `schema_version` per tool so
  agents can negotiate compatibility. Breaking a schema without versioning
  silently breaks in-flight agent sessions.
- Observability: every JSON-RPC envelope carries a trace_id propagated from the
  agent loop so a full agent turn is traceable across process boundaries.

================================================================================
## INTERVIEW ANGLE
================================================================================
Lead with the USB-C analogy: MCP standardises the plug shape so tool servers
and agent runtimes evolve independently. Then make the protocol point: JSON-RPC
2.0 is the wire format — id+method+params request, id+result|error response,
versioned with "jsonrpc":"2.0". The three mandatory methods are initialize
(capability handshake), tools/list (discovery), tools/call (invocation). That's
the whole protocol surface for tools; resources and prompts are additional
capability types in the full spec. The educational insight: the seam is the
SCHEMA CONTRACT on tools/list, not the transport — get that right and the
transport can change from stdio to HTTP without breaking either side.
"""

import json
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 envelope helpers
# ---------------------------------------------------------------------------
# The MCP wire format is JSON-RPC 2.0. Every message has a fixed shape.
# We keep these as plain dicts — no classes — to make the structure legible.

def _success(request_id, result: dict) -> dict:
    """Build a JSON-RPC 2.0 success response envelope.

    Args:
        request_id: The `id` from the matching request. Must be echoed back
                    so the client can correlate response to request.
        result:     The method-specific result payload (a dict).

    Returns:
        A dict matching the JSON-RPC 2.0 success response schema:
        {"jsonrpc": "2.0", "id": ..., "result": {...}}
    """
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id, code: int, message: str, data=None) -> dict:
    """Build a JSON-RPC 2.0 error response envelope.

    Standard error codes from the JSON-RPC 2.0 spec:
      -32700  Parse error       — invalid JSON received
      -32600  Invalid request   — not a valid request object
      -32601  Method not found  — method does not exist
      -32602  Invalid params    — invalid method parameters
      -32603  Internal error    — internal server error
      -32000 to -32099: reserved for implementation-defined server errors

    Args:
        request_id: The `id` from the matching request (None if parse failed).
        code:       JSON-RPC error code (int).
        message:    Human-readable error string.
        data:       Optional additional info (any JSON-serialisable value).
    """
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": err}


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------
# Each tool in the MCP catalogue has:
#   name        — unique identifier (string)
#   description — human-readable purpose, visible to the model
#   inputSchema — JSON Schema for the tool's arguments
#                 (MCP uses JSON Schema, not our bespoke dict format)
#
# NOTE: MCP's `inputSchema` field follows the JSON Schema spec (type, properties,
# required array). Our in-process ToolRegistry uses a simpler dict. The
# mcp_client.py adapter bridges the two schemas when registering MCP tools into
# our registry.

_TOOLS = {
    "echo": {
        "name": "echo",
        "description": "Repeat the input text back verbatim. Useful for testing the MCP pipeline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text to echo back."
                }
            },
            "required": ["text"]
        }
    },
    "word_count": {
        "name": "word_count",
        "description": "Count the number of words in the provided text. Returns the count and a timestamp.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text whose words you want to count."
                }
            },
            "required": ["text"]
        }
    },
}


# ---------------------------------------------------------------------------
# Tool handlers (the actual implementations)
# ---------------------------------------------------------------------------

def _handle_echo(text: str) -> dict:
    """Echo the input text. Trivial but proves the round-trip works."""
    return {"echoed": text, "length": len(text)}


def _handle_word_count(text: str) -> dict:
    """Count whitespace-delimited words in the input text."""
    words = text.split()
    return {
        "word_count": len(words),
        "text_length": len(text),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


_HANDLERS = {
    "echo": _handle_echo,
    "word_count": _handle_word_count,
}


# ---------------------------------------------------------------------------
# The MCP Server class
# ---------------------------------------------------------------------------

class MCPServer:
    """A minimal in-process MCP-style server.

    Implements the three core MCP methods for tools:
      initialize  — capability handshake (client says hello, server replies)
      tools/list  — discovery: return the full tool catalogue with schemas
      tools/call  — invocation: run a named tool with the given arguments

    REAL MCP TRANSPORT NOTE:
    In a real deployment this class would NOT exist as a Python object — the
    server is a separate process. The client connects via:
      - stdio: the server reads JSON-RPC requests from stdin, writes responses to
               stdout. The MCP spec calls this "local process" mode.
      - HTTP+SSE: the server is an HTTP server; the client POSTs requests and
                  listens on a Server-Sent Events stream for responses. This is
                  "remote" mode.
    We collapse both to an in-process method call for educational clarity: the
    protocol envelopes are identical, only the transport changes.

    Usage:
        server = MCPServer()
        response = server.handle({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
    """

    # The server's declared capabilities — the handshake payload the client
    # receives on initialize. Mirrors the real MCP `initialize` response shape.
    _SERVER_INFO = {
        "name": "toy-mcp-server",
        "version": "0.1.0",
        "capabilities": {
            "tools": {}   # signals that this server supports the tools capability
        },
    }

    def handle(self, request: dict) -> dict:
        """Dispatch a single JSON-RPC 2.0 request to the appropriate method.

        This is the server's entry point. In stdio mode this would be called
        once per line read from stdin. In HTTP mode, once per POST body.

        Args:
            request: A dict representing a parsed JSON-RPC 2.0 request object.
                     Expected keys: jsonrpc, id, method, params.

        Returns:
            A JSON-RPC 2.0 response dict (success or error envelope).
        """
        # Validate the JSON-RPC envelope version field.
        if request.get("jsonrpc") != "2.0":
            return _error(request.get("id"), -32600, "Invalid Request: jsonrpc must be '2.0'")

        request_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params", {})

        # Route to the correct handler by method name.
        if method == "initialize":
            return self._initialize(request_id, params)
        elif method == "tools/list":
            return self._tools_list(request_id, params)
        elif method == "tools/call":
            return self._tools_call(request_id, params)
        else:
            # Standard JSON-RPC error: method not found.
            return _error(request_id, -32601, f"Method not found: {method!r}")

    def _initialize(self, request_id, params: dict) -> dict:
        """Handle the MCP `initialize` method — the capability handshake.

        The client sends its name/version; the server responds with its own
        info and declared capabilities. After this the client knows what the
        server supports (tools, resources, prompts, etc.).

        In the real MCP spec, initialize also negotiates the protocol version
        to ensure backwards compatibility across spec releases.
        """
        # In a real server we'd inspect params["clientInfo"] and
        # params["protocolVersion"] to negotiate compatibility. Here we accept
        # everything and echo back our server info.
        return _success(request_id, {
            "protocolVersion": "2024-11-05",   # the MCP spec version we target
            "serverInfo": self._SERVER_INFO,
        })

    def _tools_list(self, request_id, params: dict) -> dict:
        """Handle `tools/list` — return the full tool catalogue.

        The result is a list of tool objects, each with `name`, `description`,
        and `inputSchema` (JSON Schema). This is how the client discovers what
        the server can do WITHOUT the model needing to be retrained — the schema
        is the runtime contract.

        In the full MCP spec, this also supports pagination via a `cursor` param
        for servers with very large catalogues. We skip that here.
        """
        tools_list = list(_TOOLS.values())   # [{name, description, inputSchema}, ...]
        return _success(request_id, {"tools": tools_list})

    def _tools_call(self, request_id, params: dict) -> dict:
        """Handle `tools/call` — invoke a named tool with the given arguments.

        The `params` dict must contain:
          name      — the tool name (string)
          arguments — the tool arguments (dict matching inputSchema)

        Returns a result with a `content` list — the MCP spec wraps tool output
        in content blocks (type: text | image | resource). We use text only.

        PROD: this method would:
          1. Validate arguments against the tool's inputSchema (JSON Schema lib).
          2. Check an authorization token in params (capability-based access).
          3. Call the tool handler with a per-call timeout.
          4. Emit an OpenTelemetry span with the request trace_id.
        """
        tool_name = params.get("name")
        arguments = params.get("arguments", {})

        # Validate: tool must exist.
        if tool_name not in _TOOLS:
            return _error(
                request_id, -32602,
                f"Invalid params: unknown tool {tool_name!r}",
                data={"available": list(_TOOLS.keys())}
            )

        # Validate: required arguments must be present.
        # We do a simple required-field check against the inputSchema.
        schema = _TOOLS[tool_name]["inputSchema"]
        required = schema.get("required", [])
        missing = [k for k in required if k not in arguments]
        if missing:
            return _error(
                request_id, -32602,
                f"Invalid params: missing required arguments {missing} for {tool_name!r}"
            )

        # Invoke the tool handler.
        try:
            result_data = _HANDLERS[tool_name](**arguments)
        except Exception as exc:
            # A tool bug becomes a JSON-RPC internal error, not a server crash.
            return _error(request_id, -32603, f"Internal error in tool {tool_name!r}: {exc}")

        # MCP wraps tool output in "content" blocks. The `type: text` block is
        # the simplest — just a text string. Other types: image (base64), resource
        # (a reference to an MCP resource URI).
        return _success(request_id, {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(result_data),   # tool result as JSON string
                }
            ],
            "isError": False,   # signals to the client that the call succeeded
        })
