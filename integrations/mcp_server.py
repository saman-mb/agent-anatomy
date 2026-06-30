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
3. AT SCALE (1000s of agent instances)
================================================================================
With thousands of agents, the in-process MCP server becomes a bottleneck.
Scaling concerns:

- SERVICE MESH. Each tool server runs as a microservice behind a sidecar proxy
  (e.g. Envoy) that handles mTLS, retries, circuit-breaking, and load balancing.
  Agents never talk to each other directly — all traffic routes through the mesh.

- REGISTRY + DISCOVERY. A central registry (etcd, Consul, or a database-backed
  service catalog) holds live tool endpoints. Tools register on startup; agents
  query the registry for tools/list equivalents. No hardcoded addresses.

- CONNECTION POOLING. Each agent process maintains a pool of HTTP/2 connections
  to tool servers, avoiding the cost of new TCP handshakes per call. Pools are
  bounded per server to prevent resource exhaustion.

- RATE LIMITING + QUOTAS. A policy engine (OPA, Kyverno, or a custom sidecar)
  enforces per-agent and per-tool rate limits. Prevents a runaway agent from
  DoS-ing a critical tool server.

- MESSAGE QUEUES for fan-out. When an agent broadcasts a tools/call to many
  tools simultaneously, a message queue (Kafka, NATS, RabbitMQ) decouples the
  request from the response. The agent gets an async receipt; results arrive
  via callback or polling.

- DISTRIBUTED STATE. Tool availability and capability metadata lives in a
  distributed DB (CockroachDB, DynamoDB-style). Schema migrations are
  additive — old agents see new tools they don't know about, new agents see
  tools that were removed. No crash on either side.

The pattern: thin agent → service mesh → registry → tool microservice. Each layer
adds resilience without the agent needing to know about it.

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
