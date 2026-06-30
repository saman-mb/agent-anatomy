"""
skills.py — The Skill Layer (the "specials board above the pass").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Skills are pre-packaged HOW-TO guides the model can pick up on demand. Think of
them as recipe cards locked in a cabinet. Every day the chef sees a short board
on the wall: "Specials today: Beef Wellington, Tarte Tatin." They do NOT see the
full recipes — just the names and one-line descriptions. Only when the chef calls
"load Beef Wellington" does the full recipe card come out of the cabinet.

That pattern is called PROGRESSIVE DISCLOSURE:
  - CHEAP: every turn, the agent gets the MANIFEST (names + descriptions only).
    The model sees "I have a pdf-summary skill" without loading the entire guide.
  - EXPENSIVE: only when the agent decides it actually needs a skill does it call
    the load_skill tool, which reads the full SKILL.md into the context.

Why does this matter? Because injecting every skill's full instructions every
turn would bloat the context window, slow the model, and cost tokens. Progressive
disclosure keeps the system prompt lean; the model pulls depth only when it needs
it — exactly like a chef scanning a short specials board, then asking for the
recipe only for the dish a customer actually orders.

How this differs from a TOOL:
  - A TOOL is a callable function: the model passes args, code runs, a result
    returns. Tools are for DOING things (calc, fetch, run code).
  - A SKILL is a loaded INSTRUCTION SET: the model reads it to know HOW to tackle
    a class of task. Skills are for KNOWING things. A skill can tell the model to
    call several tools in a specific order with specific guard-rails — it is a
    meta-recipe above the tools.

How this differs from MCP:
  - MCP (see mcp_client.py / mcp_server.py) is an open PROTOCOL for connecting
    agents to tool servers. It's about DISCOVERY and INVOCATION of callable tools
    across process boundaries. Skills are pure in-context knowledge, not protocol
    messages. MCP would be how you'd serve a skill library to a remote agent;
    skills.py is the in-process implementation of that knowledge layer.

Restaurant analogy: the specials board is the manifest (always visible, cheap).
The recipe card locked in the cabinet is the skill body (loaded on demand,
expensive). The cabinet key is the load_skill tool.

================================================================================
3. AT SCALE (1000s of agent instances)
================================================================================
With thousands of agents, loading skills from local disk breaks. Scaling
concerns:

- CENTRALIZED SKILL STORE. Skills live in a distributed DB (PostgreSQL,
  DynamoDB) or object store (S3-compatible) with a search index (Elasticsearch,
  Meilisearch). The manifest is an index entry; the body is a blob retrieved on
  demand. Consistent folder schema (skill-name/SKILL.md) maps to key-value keys.

- CDN + CACHING. Skill bodies are immutable once published. A CDN or local
  cache (Redis) serves frequently loaded skills. Cache invalidation is
  publish-once with a version stamp — no TTL drift.

- PROGRESSIVE DISCLOSURE AT SCALE. The manifest is injected into agent prompts
  via a sidecar or API gateway that intercepts every turn. The gateway maintains
  a shared manifest index; individual agents never query the DB directly.

- ACCESS CONTROL. A policy engine (OPA, Cedar) gates which agents can load
  which skills. The manifest is filtered per-agent before injection. Sensitive
  skills are only visible to agents with the right role token.

- AUDIT + ANALYTICS. Every load_skill call logs to a streaming pipeline
  (Kafka → warehouse). Teams track which skills are used, by which agents,
  and how often. This feeds back into manifest ordering (most-used first).

- VERSIONING. Skills carry a semver stamp. The manifest index supports
  version-aware queries — agents pin to a version range, upgrades roll out
  gradually via canary or blue-green deployment of the skill store.

The pattern: agent → manifest cache → load_skill → CDN/DB → cached body.
No agent hits the origin store on every turn.

"""

import os
import pathlib


# ---------------------------------------------------------------------------
# The skill folder contract (on disk)
# ---------------------------------------------------------------------------
# Each skill is a subdirectory under the SKILLS_DIR. The subdirectory MUST
# contain a SKILL.md file. That file has a simple "frontmatter-ish" header:
#
#   name: <human-readable name>
#   description: <one-line description>
#
#   ---
#
#   <body: full instructions, step-by-step guide, guard-rails, examples>
#
# The manifest is only `name` + `description` — what the model sees cheaply
# every turn. The body is loaded only when the model calls load_skill.
# ---------------------------------------------------------------------------

# Resolve the skills/ directory relative to THIS file so the runtime works
# regardless of the working directory the caller uses.
_HERE = pathlib.Path(__file__).parent
SKILLS_DIR = _HERE.parent / "skills"


def _parse_skill_md(path: pathlib.Path) -> dict:
    """Parse a SKILL.md file into {name, description, body, path}.

    The format is deliberately simple to avoid a third-party YAML parser
    (stdlib-only is the constraint for this whole project). We just read
    `name:` and `description:` lines from the top of the file; everything
    after the `---` separator is the body.

    If a required field is missing we fall back gracefully so a malformed
    SKILL.md does not crash the whole registry — it just appears with a
    "(malformed)" description in the manifest.
    """
    text = path.read_text(encoding="utf-8")
    name = "(unnamed)"
    description = "(no description)"
    body = text  # default: treat the whole file as the body

    # Split on the first `---` separator (the "frontmatter fence").
    # Everything before `---` is header lines; everything after is the body.
    if "---" in text:
        header_part, _, body = text.partition("---")
        body = body.strip()
    else:
        header_part = text
        body = ""

    # Parse `key: value` lines from the header section.
    for line in header_part.splitlines():
        line = line.strip()
        if line.startswith("name:"):
            # Strip the key prefix and surrounding whitespace.
            name = line[len("name:"):].strip()
        elif line.startswith("description:"):
            description = line[len("description:"):].strip()

    return {"name": name, "description": description, "body": body, "path": str(path)}


class SkillRegistry:
    """Discovers skills from the skills/ directory and serves them in two tiers.

    Tier 1 — MANIFEST (list_skills):
        Returns only {name, description} for every discovered skill.
        This is the cheap "specials board" injected every turn via the context
        provider. The model sees what's available without paying context tokens
        for the full bodies.

    Tier 2 — FULL BODY (load_skill):
        Returns the complete SKILL.md body for one named skill. Expensive but
        called only when the model decides it needs the full recipe card.

    PROD: the filesystem walk here becomes a catalogue service call. Skills would
    be versioned DB rows, not files, and load_skill would be an authenticated
    point-retrieval from Blob storage.
    """

    def __init__(self, skills_dir: str | pathlib.Path = SKILLS_DIR):
        """
        Args:
            skills_dir: Path to the directory containing skill subdirectories.
                        Defaults to python-toy/skills/ next to this file.
        """
        self._dir = pathlib.Path(skills_dir)
        # _catalogue: dict[folder_name -> parsed skill dict]
        # Populated lazily on first call to list_skills() or load_skill().
        self._catalogue: dict[str, dict] | None = None

    def _discover(self):
        """Walk the skills directory and parse every SKILL.md found.

        Called once and cached. If the directory does not exist we return an
        empty catalogue rather than crashing — graceful degradation.

        PROD: replace this with a service call (HTTP GET /skills/catalogue)
        refreshed on a short TTL or a push event so new skills appear without
        restarting agent pods.
        """
        if self._catalogue is not None:
            return  # already discovered; use the cache

        self._catalogue = {}
        if not self._dir.exists():
            # No skills directory — the agent runs with zero skills, not a crash.
            return

        for entry in sorted(self._dir.iterdir()):
            # Each skill is a subdirectory containing SKILL.md.
            skill_md = entry / "SKILL.md"
            if entry.is_dir() and skill_md.exists():
                try:
                    parsed = _parse_skill_md(skill_md)
                    # Keyed by folder name (canonical identifier for load_skill).
                    self._catalogue[entry.name] = parsed
                except Exception as exc:
                    # A broken SKILL.md does not crash the registry.
                    # PROD: emit a metric so the skills team is alerted.
                    print(f"  [SKILL REGISTRY WARN] could not parse {skill_md}: {exc}")

    def list_skills(self) -> list[dict]:
        """Return the MANIFEST — names and descriptions only.

        This is Tier 1: cheap, always injected. The model sees the board but
        NOT the recipe cards. Call load_skill to get the body.

        Returns:
            List of dicts, each with keys: `name`, `description`, `folder`.
            `folder` is the identifier to pass to load_skill().
        """
        self._discover()
        return [
            {
                "name": info["name"],
                "description": info["description"],
                "folder": folder,   # the key the model passes to load_skill
            }
            for folder, info in self._catalogue.items()
        ]

    def load_skill(self, name: str) -> str:
        """Return the FULL SKILL.md body for the named skill.

        This is Tier 2: expensive, pulled only on demand. `name` may be either
        the folder name (canonical) or the human-readable name field — we check
        both so the model's natural-language reference works.

        Args:
            name: The skill folder name (e.g. "pdf-summary") or the human-
                  readable name from the SKILL.md header.

        Returns:
            The full instruction body as a string.

        Raises:
            KeyError: if no skill matches the given name.
        """
        self._discover()

        # Try exact folder match first (most reliable).
        if name in self._catalogue:
            return self._catalogue[name]["body"]

        # Fallback: case-insensitive match on the human-readable `name` field.
        # This lets the model say "load pdf-summary" or "load PDF Summary" and
        # have both work — because LLMs are not always consistent with casing.
        name_lower = name.lower()
        for folder, info in self._catalogue.items():
            if info["name"].lower() == name_lower:
                return info["body"]

        raise KeyError(
            f"skill {name!r} not found. "
            f"Available: {list(self._catalogue.keys())}"
        )


# ---------------------------------------------------------------------------
# Context provider factory (the "specials board" seam into agent.py)
# ---------------------------------------------------------------------------

def make_skills_provider(registry: SkillRegistry):
    """Return a context_provider callable that injects the skill MANIFEST.

    The returned function matches the context_provider signature expected by
    Agent (see agent.py):
        fn(user_input: str, messages: list) -> str | None

    It is called once at the start of every agent turn. It returns a short
    text block listing available skills so the model knows to call load_skill
    when it decides a skill is relevant to the task.

    This is the PROGRESSIVE DISCLOSURE seam: the model always sees the cheap
    manifest; it only pays for full skill bodies when it explicitly loads one.

    PROD: in a real RAG system this function would also do query-dependent
    filtering — embed the user_input and retrieve only the top-K semantically
    relevant skills from a vector index, so a data-science agent doesn't see
    customer-service skills cluttering its context.

    Args:
        registry: A SkillRegistry instance to pull the manifest from.

    Returns:
        A callable compatible with Agent's context_providers list.
    """
    def _provider(user_input: str, messages: list) -> str | None:
        """Context provider: inject the skills manifest into the system prompt."""
        skills = registry.list_skills()
        if not skills:
            return None  # No skills registered — contribute nothing to the prompt.

        # Build the manifest block. The model reads this and knows it can call
        # the load_skill tool to get the full body of any listed skill.
        lines = ["AVAILABLE SKILLS (call load_skill tool with the folder name to read full instructions):"]
        for s in skills:
            # One line per skill: folder-key | human name | description.
            lines.append(f"  - {s['folder']!r}: {s['name']} — {s['description']}")

        return "\n".join(lines)

    return _provider


# ---------------------------------------------------------------------------
# load_skill tool handler (registered into a ToolRegistry by the caller)
# ---------------------------------------------------------------------------

def make_load_skill_handler(registry: SkillRegistry):
    """Return a tool handler that loads a skill's full body on demand.

    Register this into your ToolRegistry under the name "load_skill":

        tool_registry.register(
            name="load_skill",
            description="Load the full instructions for a named skill into context.",
            input_schema={"skill_name": "the folder name of the skill to load"},
            handler=make_load_skill_handler(registry),
        )

    The handler matches ToolRegistry's calling convention: called with **kwargs
    matching input_schema keys, returns a plain Python value (the loop wraps it
    in {"ok": True, "result": ...}).

    Args:
        registry: The SkillRegistry instance to load from.

    Returns:
        A handler callable: (skill_name: str) -> str
    """
    def _handler(skill_name: str) -> str:
        """Load and return the full SKILL.md body for the given skill name."""
        try:
            body = registry.load_skill(skill_name)
            # Prefix the body so the model clearly knows this is a skill body,
            # not a tool result in the normal sense.
            return f"[SKILL LOADED: {skill_name}]\n\n{body}"
        except KeyError as exc:
            # Return the error as a string rather than raising — the tool
            # infrastructure (tools.py) wraps this in {"ok": True, "result": ...}
            # and the model sees a clear error message it can reason about.
            return f"[SKILL NOT FOUND] {exc}"

    return _handler
