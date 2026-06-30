"""
prompt_registry.py — The Versioned Prompt Store (the "recipe cards on the board").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
The agent's system prompt is currently a bare string baked into the code. That
is fine until you want to CHANGE it — at which point you have no record of what
the old one said, no way to compare two wordings, and no way to roll back when
the new one makes the agent worse. This module fixes that: it stores every
version of every prompt in SQLite, auto-increments version numbers (v1, v2, v3),
lets you render a template with variables, lets you diff two versions, and lets
you run an A/B test by deterministically assigning each session to a variant.

The headline idea: PROMPTS ARE CODE. You version code, you review code, you roll
back code, you A/B test code behind a flag. A prompt is the single most powerful
lever on an LLM agent's behaviour and it deserves exactly the same discipline.

Restaurant analogy: the recipe cards pinned on the board above the pass. Each
card has a version number written in the corner. When the head chef tweaks the
sauce, they don't scribble over the old card — they pin a NEW card (v2) and keep
the old one. Before service the chef assigns tonight's menu (A/B variant) to each
table section, and the SAME section always gets the SAME menu for the whole
service, so when a dish comes back you know exactly which recipe made it.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Foundry prompt management (formerly the Prompt flow asset store): a
versioned catalogue of prompt templates with variants you can deploy and compare.
The variant routing and the link to the evaluation runs are the same shape as
what we build here — a versioned store plus deterministic A/B assignment plus a
hook into the eval framework.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
GCP Vertex AI prompt management — saved, versioned prompts in the Vertex AI
Studio prompt gallery, restorable and comparable, wired into Vertex AI
Evaluation. AWS Bedrock has the equivalent in Bedrock Prompt Management with
versions and variants. DeepMind treats the prompt as a first-class experiment
artefact: a prompt change is a tracked experiment with a hash, an owner, and an
eval result attached, exactly like a hyperparameter sweep.

OSS equivalents: PromptLayer, Langfuse prompt versioning, LangSmith prompt hub.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- The store moves from single-file SQLite to a globally-replicated catalogue
  (Spanner / Firestore) so any agent worker in any region resolves the same
  version for the same name+variant.
- "latest" stops being safe in prod: you PIN a specific version per deployment
  and promote a new version behind a flag, because a silent prompt change is a
  silent behaviour change. "latest" is a dev convenience only.
- A/B assignment moves to a central experiment service so one session's variant
  is consistent across MANY agents/services, not just one process. The hash is
  still the mechanism; the salt and bucketing live in the experiment platform.
- Every render is logged with (name, version, rendered_hash) so you can replay
  exactly which prompt produced any given trajectory months later for audit.

================================================================================
## INTERVIEW ANGLE
================================================================================
Lead with: "the fast improvement loop on an LLM product is prompt iteration, not
retraining — but that loop is only safe if prompts are versioned and A/B tested
like code." A prompt is a hyperparameter; you would never change a model
hyperparameter in prod without tracking the change and measuring the effect.

Then name the three design decisions:

  1. DETERMINISTIC A/B, NOT RANDOM: assignment is hash(session_id) % len(variants),
     so a given session ALWAYS lands in the same bucket. This is critical for
     two reasons — reproducibility (you can replay a session and get the same
     variant) and debugging (a user's whole conversation used one prompt, so the
     behaviour is consistent, not flickering mid-session). Random assignment per
     call would make trajectories impossible to interpret.

  2. WE RAISE HERE, DELIBERATELY: the rest of this codebase returns structured
     error dicts and never raises. The registry is the exception — a missing
     prompt name or a missing template variable is a PROGRAMMING error (you wired
     the wrong name / forgot a kwarg), caught in dev, not a runtime condition the
     agent should try to recover from. Failing loud is correct here.

  3. VERSION, DON'T MUTATE: register() never overwrites; it appends a new version.
     The old wording survives so you can diff and roll back. Immutability is what
     makes "roll back the prompt" a one-liner instead of an archaeology project.
"""

import json
import sqlite3
from datetime import datetime, timezone


def _now():
    return datetime.now(timezone.utc).isoformat()


class PromptRegistry:
    """A versioned, A/B-aware store for prompt templates, backed by SQLite.

    Same pragmatic SQLite pattern as state.py: one connection, Row factory,
    CREATE TABLE IF NOT EXISTS in __init__, no ORM. Shares the agent.db file so
    the registry, the session state, and the eval framework all live together.
    """

    def __init__(self, db_path="agent.db"):
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row
        # (name, version) is the primary key: one row per version of a prompt.
        # template is the raw string (with {placeholders} for render()).
        # metadata is a JSON blob — tags, author, description — kept opaque here.
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS prompts (
                name TEXT,
                version TEXT,
                template TEXT,
                metadata TEXT,
                created_at TEXT,
                PRIMARY KEY (name, version));
        """)
        self.db.commit()

    # ------------------------------------------------------------------
    # Registration — append-only. We never mutate an existing version.
    # ------------------------------------------------------------------

    def register(self, name, template, version=None, metadata=None) -> str:
        """Store a new version of a prompt template. Returns the version string.

        If `version` is None we auto-increment: the first registration of a name
        is "v1", the next "v2", and so on. We compute the next number from the
        COUNT of existing rows for this name (a new name starts at v1).

        `metadata` is any JSON-serialisable dict (tags / author / description);
        stored opaquely and handed straight back by list_versions().

        Note: we do NOT guard against re-registering an explicit version that
        already exists — the INSERT will raise sqlite3.IntegrityError on the
        PRIMARY KEY clash, which is the right loud failure for a dev mistake.
        """
        if version is None:
            # Auto-increment: count existing versions, the next one is N+1.
            # COUNT is fine here because versions are dense (v1..vN, no gaps);
            # we only ever append, never delete, so the count is the high-water.
            n = self.db.execute(
                "SELECT COUNT(*) AS c FROM prompts WHERE name=?", (name,)
            ).fetchone()["c"]
            version = f"v{n + 1}"

        self.db.execute(
            "INSERT INTO prompts (name, version, template, metadata, created_at) "
            "VALUES (?,?,?,?,?)",
            (name, version, template, json.dumps(metadata) if metadata else None, _now()),
        )
        self.db.commit()
        return version

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, name, version="latest") -> str:
        """Return the raw template string for (name, version).

        "latest" resolves to the most recently registered version (by created_at,
        then by rowid as a tiebreaker for same-millisecond inserts).

        Raises KeyError if the name (or the explicit version) is not found. This
        is the ONLY place we raise: an unknown prompt name is a programming error
        — you wired up the wrong name — not a runtime condition to recover from.
        """
        if version == "latest":
            row = self.db.execute(
                "SELECT template FROM prompts WHERE name=? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (name,),
            ).fetchone()
        else:
            row = self.db.execute(
                "SELECT template FROM prompts WHERE name=? AND version=?",
                (name, version),
            ).fetchone()
        if row is None:
            raise KeyError(f"prompt {name!r} version {version!r} not found")
        return row["template"]

    def list_versions(self, name) -> list[dict]:
        """List every version of `name`, newest first.

        Returns [{version, created_at, metadata}] — metadata decoded back into a
        dict (or None). Returns an empty list (not a raise) for an unknown name:
        "how many versions does this have?" is a legitimate question to ask of a
        name that turns out to have zero.
        """
        rows = self.db.execute(
            "SELECT version, created_at, metadata FROM prompts WHERE name=? "
            "ORDER BY created_at DESC, rowid DESC",
            (name,),
        ).fetchall()
        return [
            {
                "version": r["version"],
                "created_at": r["created_at"],
                "metadata": json.loads(r["metadata"]) if r["metadata"] else None,
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Rendering — fill the template's {placeholders} with real values.
    # ------------------------------------------------------------------

    def render(self, name, version="latest", **kwargs) -> str:
        """Fetch the template and fill it via str.format(**kwargs).

        Missing placeholder -> KeyError from str.format (a programming error: the
        caller forgot a variable the template needs). We let it propagate rather
        than swallow it — a half-rendered system prompt with a literal "{user}"
        left in it is far worse than a loud failure in dev.

        Example: template "You help {team}." rendered with team="search" ->
                 "You help search."
        """
        template = self.get(name, version)
        return template.format(**kwargs)

    # ------------------------------------------------------------------
    # A/B assignment — deterministic, no DB write.
    # ------------------------------------------------------------------

    def ab_assign(self, name, session_id, variants) -> str:
        """Assign `session_id` to one of `variants` deterministically.

        variants is a list of version strings, e.g. ["v1", "v2"]. We bucket on a
        STABLE hash of the session_id so the same session always lands in the
        same bucket — no DB write needed, the assignment is pure.

        Why not Python's built-in hash()? Because hash() of a str is salted
        per-process (PYTHONHASHSEED) since 3.3, so it gives a DIFFERENT bucket
        on every run — useless for reproducibility. We use a stable digest
        (md5) so the assignment is identical across processes, restarts, and
        machines. The hash is not security-sensitive; we only need stability.

        `name` is accepted for interface symmetry (and so the salt could include
        the experiment name in prod to decorrelate concurrent experiments); the
        toy version buckets on session_id alone.
        """
        if not variants:
            raise ValueError("ab_assign needs at least one variant")
        import hashlib
        digest = hashlib.md5(session_id.encode("utf-8")).hexdigest()
        bucket = int(digest, 16) % len(variants)
        return variants[bucket]

    # ------------------------------------------------------------------
    # Diff — just enough to see what changed between two versions.
    # ------------------------------------------------------------------

    def diff(self, name, version_a, version_b) -> dict:
        """Return a simple line-level diff between two versions of `name`.

        {"a": template_a, "b": template_b, "added_lines": [...], "removed_lines": [...]}

        This is a SET diff on lines, not a true sequence diff (difflib) — it
        answers "which lines appear in B but not A (added) and in A but not B
        (removed)". Good enough to eyeball a prompt change; for a real review you
        would render a proper unified diff. Kept deliberately small: the point is
        to make a prompt change reviewable, not to reimplement git.
        """
        a = self.get(name, version_a)
        b = self.get(name, version_b)
        a_lines = a.splitlines()
        b_lines = b.splitlines()
        a_set = set(a_lines)
        b_set = set(b_lines)
        return {
            "a": a,
            "b": b,
            # Preserve original order while filtering by set membership.
            "added_lines": [ln for ln in b_lines if ln not in a_set],
            "removed_lines": [ln for ln in a_lines if ln not in b_set],
        }


# ---------------------------------------------------------------------------
# Tiny self-check — run `python prompt_registry.py` to see it work end to end.
# Uses an in-memory DB so it never touches agent.db.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    reg = PromptRegistry(db_path=":memory:")

    v1 = reg.register(
        "system",
        "You are a helpful kitchen assistant.\nAlways be concise.",
        metadata={"author": "sam", "tags": ["baseline"]},
    )
    v2 = reg.register(
        "system",
        "You are a helpful kitchen assistant.\nAlways be concise.\nUse British English.",
        metadata={"author": "sam", "tags": ["adds-british-english"]},
    )
    print("registered:", v1, v2)

    print("latest:", repr(reg.get("system")))
    print("versions:", reg.list_versions("system"))

    print("render:", repr(
        reg.register("greeting", "Hello {team}, service starts at {time}.")
        and reg.render("greeting", team="search", time="18:00")
    ))

    # Deterministic A/B: same session -> same variant, every run.
    for sid in ("sess-abc", "sess-xyz", "sess-abc"):
        print(f"  {sid} -> {reg.ab_assign('system', sid, [v1, v2])}")

    d = reg.diff("system", v1, v2)
    print("added_lines:", d["added_lines"])
    print("removed_lines:", d["removed_lines"])

    try:
        reg.get("does-not-exist")
    except KeyError as e:
        print("KeyError as expected:", e)
