"""Extended tool registry — simulated tools for demo scenarios.

Each handler is a deterministic, offline-safe simulation of a real tool.
No network, no Docker, no filesystem side-effects (except file_read/file_write
which operate on a throwaway temp directory).

These tools are registered by build_extended_registry() alongside the core
tools (calculator, fetch_url, run_code) to give demos richer scenarios.
"""

import json
import os
import uuid
import tempfile
from datetime import datetime

from core.tools import ToolRegistry


# ---------------------------------------------------------------------------
# Simulated data — deterministic, no network
# ---------------------------------------------------------------------------

_KNOWLEDGE_BASE = {
    "reset password": {
        "title": "How to reset your password",
        "url": "https://help.example.com/reset-password",
        "snippet": "Go to Settings > Security > Reset Password. You'll receive an email with a link valid for 24 hours.",
    },
    "billing": {
        "title": "Understanding your bill",
        "url": "https://help.example.com/billing",
        "snippet": "Your billing cycle starts on the 1st of each month. Charges are itemized in the Billing section of your account.",
    },
    "api rate limit": {
        "title": "API rate limits",
        "url": "https://docs.example.com/rate-limits",
        "snippet": "Free tier: 100 requests/minute. Pro tier: 1000 requests/minute. Exceeding the limit returns HTTP 429.",
    },
    "vpn setup": {
        "title": "Setting up VPN access",
        "url": "https://it.example.com/vpn-setup",
        "snippet": "Download the VPN client from IT portal. Use your SSO credentials. Contact IT support if you need the activation code.",
    },
}

_MOCK_DB_ROWS = [
    {"id": 1, "name": "Alice", "email": "alice@example.com", "plan": "pro", "mrr": 99.00},
    {"id": 2, "name": "Bob", "email": "bob@example.com", "plan": "free", "mrr": 0.00},
    {"id": 3, "name": "Charlie", "email": "charlie@example.com", "plan": "pro", "mrr": 99.00},
    {"id": 4, "name": "Diana", "email": "diana@example.com", "plan": "enterprise", "mrr": 499.00},
    {"id": 5, "name": "Eve", "email": "eve@example.com", "plan": "pro", "mrr": 99.00},
]


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------

def _web_search(query):
    """Simulate a web search. Returns relevant results from a mock knowledge base."""
    query_lower = query.lower()
    results = []
    for key, entry in _KNOWLEDGE_BASE.items():
        # Simple keyword match — in prod this would be vector search.
        if any(word in query_lower for word in key.split()):
            results.append(entry)
    if not results:
        # Return a generic result for any query.
        results = [{
            "title": f"Search results for: {query}",
            "url": f"https://search.example.com/q?q={query.replace(' ', '+')}",
            "snippet": f"No exact matches found for '{query}'. Try rephrasing your query.",
        }]
    return {"query": query, "results": results[:5]}


def _database_query(sql):
    """Simulate a SQL query against a mock users table."""
    sql_lower = sql.lower().strip()
    if "select" not in sql_lower:
        return {"error": "Only SELECT queries are allowed", "rows": [], "columns": []}
    if "drop" in sql_lower or "delete" in sql_lower or "update" in sql_lower:
        return {"error": "Write operations are not permitted", "rows": [], "columns": []}
    # Simulate a query against the users table.
    columns = ["id", "name", "email", "plan", "mrr"]
    if "where" in sql_lower:
        # Simulate filtering — return a subset.
        rows = [list(r.values()) for r in _MOCK_DB_ROWS[:2]]
    else:
        rows = [list(r.values()) for r in _MOCK_DB_ROWS]
    return {"columns": columns, "rows": rows, "row_count": len(rows)}


def _send_email(to, subject, body):
    """Simulate sending an email. Returns a confirmation with message ID."""
    if not to or "@" not in to:
        return {"error": "Invalid email address", "status": "failed"}
    message_id = f"msg_{uuid.uuid4().hex[:12]}"
    return {
        "status": "sent",
        "message_id": message_id,
        "to": to,
        "subject": subject,
        "timestamp": datetime.now().isoformat(),
    }


def _create_ticket(title, description, priority="medium"):
    """Simulate creating a support ticket. Returns ticket ID and URL."""
    if priority not in ("low", "medium", "high", "critical"):
        priority = "medium"
    ticket_id = f"TICKET-{uuid.uuid4().hex[:6].upper()}"
    return {
        "ticket_id": ticket_id,
        "url": f"https://tickets.example.com/{ticket_id}",
        "title": title,
        "priority": priority,
        "status": "open",
        "created_at": datetime.now().isoformat(),
    }


# Temp directory for file operations — isolated per session.
_FILE_ROOT = tempfile.mkdtemp(prefix="agent_demo_")


def _file_read(path):
    """Read a file from the demo workspace."""
    full_path = os.path.join(_FILE_ROOT, path)
    if not os.path.exists(full_path):
        return {"error": f"File not found: {path}", "content": None}
    try:
        content = open(full_path).read()
        return {"path": path, "content": content, "size": len(content)}
    except Exception as e:
        return {"error": str(e), "content": None}


def _file_write(path, content):
    """Write a file to the demo workspace."""
    full_path = os.path.join(_FILE_ROOT, path)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    try:
        with open(full_path, "w") as f:
            f.write(content)
        return {"path": path, "bytes_written": len(content), "status": "ok"}
    except Exception as e:
        return {"error": str(e), "status": "failed"}


# ---------------------------------------------------------------------------
# Registry builder
# ---------------------------------------------------------------------------

def build_extended_registry():
    """Build a registry with core + extended tools.

    Returns a ToolRegistry with 9 tools:
      Core:      calculator, fetch_url, run_code
      Extended:  web_search, database_query, send_email, create_ticket,
                 file_read, file_write
    """
    from core.main import build_registry
    r = build_registry()

    r.register(
        "web_search",
        "Search the web for information. Returns titles, snippets, and URLs.",
        {"query": "search query string"},
        _web_search,
    )
    r.register(
        "database_query",
        "Run a read-only SQL query against the users database. Returns columns and rows.",
        {"sql": "SELECT query (read-only)"},
        _database_query,
    )
    r.register(
        "send_email",
        "Send an email to a recipient. Returns a confirmation with message ID.",
        {"to": "recipient email", "subject": "email subject", "body": "email body"},
        lambda to="", subject="", body="": _send_email(to, subject, body),
        auth_enabled=True,
    )
    r.register(
        "create_ticket",
        "Create a support ticket. Returns ticket ID and URL.",
        {"title": "ticket title", "description": "ticket description", "priority": "low|medium|high|critical"},
        lambda title="", description="", priority="medium": _create_ticket(title, description, priority),
    )
    r.register(
        "file_read",
        "Read a file from the workspace. Returns the file content.",
        {"path": "file path relative to workspace"},
        lambda path="": _file_read(path),
    )
    r.register(
        "file_write",
        "Write content to a file in the workspace. Returns bytes written.",
        {"path": "file path relative to workspace", "content": "content to write"},
        lambda path="", content="": _file_write(path, content),
        auth_enabled=True,
    )

    return r
