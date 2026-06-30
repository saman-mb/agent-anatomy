"""
tenant.py — Per-Team Namespacing, Budgets & Rate Limits (the "table tabs").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
This one agent platform serves many internal teams. If one team's agent goes
into a runaway loop, it must not burn the shared model quota and starve everyone
else. This module gives each team (tenant) three guarantees:

  - ISOLATION: each tenant's sessions live in their own namespace
    ("team-a::session-123") so team A can never read or collide with team B's
    sessions in state.py.
  - A DAILY BUDGET: a cap on tokens-per-day per tenant. Spend it and you're cut
    off until tomorrow — no single team can drain the shared spend.
  - A RATE LIMIT: a cap on requests-per-minute per tenant, so a burst from one
    team can't monopolise the model right now even if it's under its daily cap.

The budget is durable (SQLite, survives restarts). The rate-limit window is a
fast in-memory sliding window of recent timestamps — it's a throttle, not an
audit record, so it doesn't need to survive a restart.

Restaurant analogy: the manager gives each corporate client their own section of
the dining room (namespace), opens a tab with a spending limit (daily budget),
and caps how fast they can fire orders to the kitchen (rate limit). One table
ordering fifty courses can't eat the whole night's kitchen capacity — their tab
hits the limit and the kitchen keeps serving everyone else.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure API Management subscriptions with usage quotas and rate-limit policies:
each consumer gets a subscription key, a quota policy (calls/tokens per period),
and a rate-limit policy (calls per short window). Azure OpenAI also exposes
per-deployment TPM (tokens-per-minute) quotas you carve up between teams. The
isolation maps to separate APIM products / resource-group scoping per team.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
GCP API Gateway / Apigee quotas per API consumer (per-key quota + spike-arrest
for rate limiting). Vertex AI enforces per-project, per-region quotas; the
tenant-per-session isolation maps to Vertex AI Agent Engine's project-level
isolation, where each team's agents run under their own project boundary.
DeepMind runs admission control + fair-share scheduling at the gateway tier so
GPU time is allocated across teams by policy, not first-come-first-served.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- THIS MOVES OUT OF THE AGENT LOOP. In prod, tenancy is enforced at the API
  GATEWAY tier (a shared service in front of every agent), not inside each
  agent process. The concepts here are identical; the placement is different.
  Enforcing per-process means each replica has its own view of the limit — wrong.
- The rate-limit window moves to a SHARED store (Redis with a sliding-window or
  token-bucket script) so the limit is global across all replicas, not per-pod.
  An in-memory dict is correct for one process and wrong for a fleet.
- The daily budget moves to an atomic counter (Redis INCR or a Spanner row with
  a transaction) so two concurrent requests can't both pass the "is there budget
  left?" check and jointly overspend (the classic check-then-act race).
- Quotas get tiers and burst allowances, and overage triggers backpressure
  (429 + Retry-After) rather than a hard cut, so well-behaved clients degrade
  gracefully instead of failing.

================================================================================
## INTERVIEW ANGLE
================================================================================
Lead with the problem: "a platform serving ~20 internal teams needs FAIRNESS and
ISOLATION as first-class properties — one team's runaway agent must not starve
the others." Then name the three controls and why each exists:

  1. NAMESPACING is SECURITY (isolation), not just tidiness: prefixing the
     session id with the tenant id means a query for team A's sessions can never
     return team B's rows. It's the cheapest possible tenant boundary at the
     data layer. In prod you'd back it with row-level security too — defence in
     depth — but the namespace is the first wall.

  2. TWO DIFFERENT LIMITS FOR TWO DIFFERENT FAILURES: the daily budget bounds
     TOTAL spend (a slow leak); the per-minute rate limit bounds BURST (a sudden
     loop). You need both — a generous daily budget still lets a tight loop fire
     a thousand calls a second, and a tight rate limit still lets a steady
     trickle blow the monthly bill. They're orthogonal.

  3. CHECK-THEN-ACT IS A RACE: check_and_record does check-then-record in one
     method precisely because splitting them invites two requests to both see
     "budget OK" and both spend. In one process with one SQLite writer this is
     serialised for us; at scale you need an atomic counter (Redis INCR /
     transactional row). Call this out — it's the classic distributed-systems
     trap and interviewers look for it.

  4. WHERE THIS LIVES: be explicit that this belongs in the gateway tier in
     prod, not the agent loop. Putting it in the loop here is a teaching
     convenience — the make_tenant_hook() shows how the same check plugs into
     the agent's before_llm hook so the loop can pre-flight a rate-limit check.

  5. FAIL-OPEN vs FAIL-CLOSED for budgets: an UNKNOWN tenant is denied (fail
     closed — no implicit free tier). But note the asymmetry with safety hooks:
     a crashing SAFETY check fails closed; a crashing QUOTA check you might
     choose to fail OPEN in prod (don't take down a paying team because the
     quota store blipped) and reconcile spend later. Different blast radius,
     different default. The toy here never crashes, so it sidesteps this.

PROD equivalents: GCP API Gateway / Apigee quotas, Azure APIM subscriptions +
quotas, AWS API Gateway usage plans. Token-bucket / sliding-window rate limiting
is the standard algorithm; Redis is the standard shared store for it.
"""

import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timezone


def _now():
    return datetime.now(timezone.utc).isoformat()


def _today():
    """UTC calendar day, e.g. '2026-06-06'. The budget resets at UTC midnight.
    PROD: make the reset boundary configurable per tenant — a team in Tokyo may
    want its day to roll over on Tokyo midnight, not UTC."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class TenantRegistry:
    """Per-tenant namespacing, daily token budgets, and per-minute rate limits.

    Same pragmatic SQLite pattern as state.py: one connection, Row factory,
    CREATE TABLE IF NOT EXISTS in __init__, no ORM, shares agent.db. Two tables:

      tenants       — the durable config (budget + rate limit) per tenant.
      tenant_usage  — the durable running token total per tenant per day.

    Plus one IN-MEMORY structure: _rl_window, a dict of tenant_id -> list of
    recent call timestamps. The rate-limit window is a fast throttle, not an
    audit record, so it lives in RAM and is rebuilt naturally from incoming
    traffic — losing it on restart is harmless.
    """

    def __init__(self, db_path="agent.db"):
        self.db = sqlite3.connect(db_path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tenants (
                tenant_id TEXT PRIMARY KEY,
                token_budget_per_day INTEGER,
                rate_limit_rpm INTEGER,
                created_at TEXT);
            CREATE TABLE IF NOT EXISTS tenant_usage (
                tenant_id TEXT,
                day TEXT,
                tokens_used INTEGER,
                PRIMARY KEY (tenant_id, day));
        """)
        self.db.commit()
        # In-memory sliding window of recent call timestamps, per tenant.
        # PROD: this MUST be a shared store (Redis) so the limit is global across
        # replicas; an in-memory dict gives each pod its own private allowance.
        self._rl_window: dict[str, list[float]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Tenant configuration
    # ------------------------------------------------------------------

    def register_tenant(self, tenant_id, token_budget_per_day=100_000,
                        rate_limit_rpm=60) -> dict:
        """Create or update a tenant's config. Returns the config dict.

        Upsert on tenant_id: re-registering an existing tenant updates its
        budget/limit (e.g. bumping a team's quota) without losing its usage —
        usage lives in a separate table keyed by (tenant_id, day).
        """
        self.db.execute(
            "INSERT INTO tenants (tenant_id, token_budget_per_day, rate_limit_rpm, created_at) "
            "VALUES (?,?,?,?) "
            "ON CONFLICT(tenant_id) DO UPDATE SET "
            "  token_budget_per_day=excluded.token_budget_per_day, "
            "  rate_limit_rpm=excluded.rate_limit_rpm",
            (tenant_id, token_budget_per_day, rate_limit_rpm, _now()),
        )
        self.db.commit()
        return {
            "tenant_id": tenant_id,
            "token_budget_per_day": token_budget_per_day,
            "rate_limit_rpm": rate_limit_rpm,
        }

    def _get_tenant(self, tenant_id):
        return self.db.execute(
            "SELECT * FROM tenants WHERE tenant_id=?", (tenant_id,)
        ).fetchone()

    # ------------------------------------------------------------------
    # Isolation — the cheapest tenant boundary at the data layer.
    # ------------------------------------------------------------------

    def namespace_session(self, tenant_id, session_id) -> str:
        """Prefix a session id with the tenant id so sessions are isolated.

        Use the returned string as the session_id in EVERY state.py call for this
        tenant. "team-a::session-123" can never collide with or be returned by a
        query scoped to "team-b::". Isolation by construction, no extra column.
        """
        return f"{tenant_id}::{session_id}"

    # ------------------------------------------------------------------
    # The admission check — check-then-record in ONE method (avoids a race).
    # ------------------------------------------------------------------

    def check_and_record(self, tenant_id, tokens_used) -> dict:
        """Decide whether a tenant may make a call, and if so record the spend.

        Returns:
          {"allowed": bool, "reason": str,
           "remaining_today": int, "rpm_remaining": int}

        Checks run in order; the FIRST failure short-circuits:
          1. Unknown tenant            -> deny (fail closed, no implicit free tier).
          2. Daily budget would be     -> deny ("daily budget exceeded").
             exceeded by this spend.
          3. Rate limit already hit    -> deny ("rate limit exceeded").
             (calls in last 60s >= rpm)
          4. All pass                  -> record the call + tokens, allow.

        Never raises. check-and-record live together on purpose: splitting them
        lets two callers both pass the budget check and jointly overspend (the
        check-then-act race). In one process with one SQLite writer this is
        serialised; at scale you'd use an atomic counter — see the docstring.
        """
        tenant = self._get_tenant(tenant_id)

        # 1. Unknown tenant -> deny. No row, no allowance.
        if tenant is None:
            return {"allowed": False, "reason": "unknown tenant",
                    "remaining_today": 0, "rpm_remaining": 0}

        budget = tenant["token_budget_per_day"]
        rpm = tenant["rate_limit_rpm"]
        day = _today()

        used_row = self.db.execute(
            "SELECT tokens_used FROM tenant_usage WHERE tenant_id=? AND day=?",
            (tenant_id, day),
        ).fetchone()
        used = used_row["tokens_used"] if used_row else 0

        # 2. Daily budget: would this call push the day's total over the cap?
        if used + tokens_used > budget:
            return {"allowed": False, "reason": "daily budget exceeded",
                    "remaining_today": max(0, budget - used),
                    "rpm_remaining": self._rpm_remaining(tenant_id, rpm)}

        # 3. Rate limit: how many calls landed in the trailing 60-second window?
        window = self._prune_window(tenant_id)
        if len(window) >= rpm:
            return {"allowed": False, "reason": "rate limit exceeded",
                    "remaining_today": budget - used,
                    "rpm_remaining": 0}

        # 4. All checks pass — record the call (timestamp) and the token spend.
        window.append(time.monotonic())
        self.db.execute(
            "INSERT INTO tenant_usage (tenant_id, day, tokens_used) VALUES (?,?,?) "
            "ON CONFLICT(tenant_id, day) DO UPDATE SET "
            "  tokens_used = tokens_used + excluded.tokens_used",
            (tenant_id, day, tokens_used),
        )
        self.db.commit()

        return {"allowed": True, "reason": "ok",
                "remaining_today": budget - (used + tokens_used),
                "rpm_remaining": rpm - len(window)}

    # ------------------------------------------------------------------
    # Rate-limit window helpers — the trailing-60-seconds sliding window.
    # ------------------------------------------------------------------

    def _prune_window(self, tenant_id) -> list[float]:
        """Drop timestamps older than 60s and return the live window list.

        We use time.monotonic() (not wall-clock) for the window because it never
        jumps backwards on an NTP correction — the right clock for measuring
        elapsed time. The list is mutated in place and returned so the caller can
        append to the same object.
        """
        cutoff = time.monotonic() - 60.0
        window = self._rl_window[tenant_id]
        window[:] = [t for t in window if t > cutoff]
        return window

    def _rpm_remaining(self, tenant_id, rpm) -> int:
        return max(0, rpm - len(self._prune_window(tenant_id)))

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def usage_stats(self, tenant_id) -> dict:
        """A snapshot of a tenant's current consumption against its limits.

        Returns {tenant_id, today_tokens_used, token_budget_per_day, pct_used,
                 rate_limit_rpm, calls_in_last_minute}. For an unknown tenant the
        config fields are None and the counters are zero — a report, not a gate,
        so it never raises.
        """
        tenant = self._get_tenant(tenant_id)
        used_row = self.db.execute(
            "SELECT tokens_used FROM tenant_usage WHERE tenant_id=? AND day=?",
            (tenant_id, _today()),
        ).fetchone()
        used = used_row["tokens_used"] if used_row else 0
        budget = tenant["token_budget_per_day"] if tenant else None
        rpm = tenant["rate_limit_rpm"] if tenant else None
        pct = round(100.0 * used / budget, 1) if budget else 0.0
        return {
            "tenant_id": tenant_id,
            "today_tokens_used": used,
            "token_budget_per_day": budget,
            "pct_used": pct,
            "rate_limit_rpm": rpm,
            "calls_in_last_minute": len(self._prune_window(tenant_id)),
        }


# ---------------------------------------------------------------------------
# Hook factory — wire tenancy into the agent loop's before_llm hook.
#
# The hook contract (see hooks.py): before_llm(system_prompt, messages) -> dict.
#   {} / None                       -> proceed unchanged
#   {"abort": True, "answer": ..}   -> skip the LLM, return `answer` as final
# ---------------------------------------------------------------------------

def make_tenant_hook(tenant_registry, tenant_id):
    """Build a before_llm hook that PRE-CHECKS a tenant's rate limit.

    We pass tokens_used=0 so this is a pure pre-flight check — it confirms the
    tenant is registered and hasn't blown its rate limit BEFORE we spend a model
    call. We do NOT record token spend here; the real token count isn't known
    until after the call, so the loop records actual usage with a separate
    check_and_record(tenant_id, real_tokens) once the response comes back.

    Returns a callable matching the before_llm signature:
      - not allowed -> {"abort": True, "answer": "[TENANT LIMIT] <reason>"}
      - allowed     -> {} (no-op; let the call proceed)

    PROD: this pre-flight belongs in the gateway, not the loop — but the shape is
    identical. Note we check rate limit (a per-call gate) here; the daily-budget
    debit happens post-call when the true token count is known.
    """
    def before_llm(system_prompt, messages):
        verdict = tenant_registry.check_and_record(tenant_id, tokens_used=0)
        if not verdict["allowed"]:
            return {"abort": True,
                    "answer": f"[TENANT LIMIT] {verdict['reason']}"}
        return {}

    return before_llm


# ---------------------------------------------------------------------------
# Tiny self-check — run `python tenant.py` to see it work end to end.
# Uses an in-memory DB so it never touches agent.db.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tr = TenantRegistry(db_path=":memory:")

    print("register:", tr.register_tenant("team-search",
                                          token_budget_per_day=1000,
                                          rate_limit_rpm=3))

    print("namespace:", tr.namespace_session("team-search", "sess-42"))

    # Budget: spend 600 then 600 -> second call exceeds the 1000 cap.
    print("spend 600:", tr.check_and_record("team-search", 600))
    print("spend 600:", tr.check_and_record("team-search", 600))

    # Unknown tenant -> denied.
    print("unknown:", tr.check_and_record("team-ghost", 1))

    # Rate limit: rpm=3, so the 4th call in the window is denied (token-free).
    tr2 = TenantRegistry(db_path=":memory:")
    tr2.register_tenant("team-burst", token_budget_per_day=10_000, rate_limit_rpm=3)
    for i in range(4):
        v = tr2.check_and_record("team-burst", 1)
        print(f"  burst {i+1}: allowed={v['allowed']} reason={v['reason']} "
              f"rpm_remaining={v['rpm_remaining']}")

    print("stats:", tr2.usage_stats("team-burst"))

    # Hook: a denied tenant aborts the LLM call with a tenant-limit answer.
    hook = make_tenant_hook(tr2, "team-burst")
    print("hook (rate-limited):", hook("sys", []))
    print("hook (unknown):", make_tenant_hook(tr2, "team-ghost")("sys", []))
