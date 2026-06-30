"""
circuit_breaker.py — The Circuit Breaker (the "health inspector at the walk-in").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
When a dependency (a model endpoint, a tool service, a database) starts failing,
the worst thing you can do is keep calling it — every doomed call wastes a
timeout, piles load onto something already on fire, and slows down everyone
waiting behind it. A circuit breaker watches the failures and, after enough of
them in a row, TRIPS: it stops calling the dependency entirely and fails fast.
After a cool-down it lets ONE test call through; if that works, it closes again.

Three states, exactly like the breaker in your fuse box:
  CLOSED     — normal. Calls flow through. Count consecutive failures.
  OPEN       — tripped. Calls fail INSTANTLY (CircuitOpenError), no call made.
  HALF_OPEN  — testing. After the cool-down, let ONE call through to probe
               recovery. Success → CLOSED. Failure → back to OPEN.

The gateway (gateway.py) already does retries and fallbacks, but it has no
breaker STATE — it will keep retrying a dead dependency on every single call.
This is the missing piece: shed load instantly instead of hammering a corpse.

Restaurant analogy: the health inspector watching the walk-in fridge. After
three consecutive contamination reports (failure_threshold) they padlock the
fridge (OPEN) — no cook is allowed to touch it, full stop. After thirty minutes
(recovery_timeout) they unlock it for ONE test inspection (HALF_OPEN): a single
cook fetches one item. If it's clean, the fridge reopens for normal service
(CLOSED). If it's still contaminated, the padlock goes straight back on and the
thirty-minute timer restarts.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure API Management has built-in circuit breaker support on backend definitions
(failure thresholds over a time window that trip the backend). Polly — the .NET
resilience library Azure SDKs ship with — provides the CircuitBreaker policy
exactly as modelled here (closed/open/half-open). Azure App Configuration +
Service Bus dead-lettering round out the load-shedding story. The breaker is the
state machine; retries (gateway.py) are the stateless complement.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On GCP, the circuit breaker lives in the service mesh: Istio / Anthos Service
Mesh (Envoy) "outlier detection" ejects unhealthy upstream pods automatically,
and the GKE Inference Gateway sheds load off failing model backends. AWS's
equivalent is API Gateway + App Mesh outlier detection; the canonical library
implementations are Netflix Hystrix and Resilience4j. At DeepMind, the breaker is
a mesh-level concern so 1000s of agent pods share one consistent view of which
backends are ejected — not a per-pod in-memory counter like this toy.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- This breaker holds its state (failures, last_failure_at) in process memory.
  At scale that means each of 1000 pods has its OWN breaker and they disagree:
  pod A trips while pod B is still hammering the dead backend. The real breaker
  lives in the SHARED mesh (Envoy outlier detection) so all pods eject the same
  unhealthy backend at the same time.
- The trip decision moves from "N consecutive failures" to a rolling ERROR-RATE
  window (e.g. >50% errors over the last 10s with a minimum request volume).
  Consecutive-count is fragile under interleaved traffic; error-rate is robust.
- HALF_OPEN admits a small PERCENTAGE of probe traffic, not exactly one call, so
  recovery is tested without a thundering-herd reopen.
- Breaker state-changes emit metrics and alerts (breaker OPEN is a page-worthy
  signal) and carry the trace_id so you can see WHICH dependency tripped a turn.

================================================================================
## INTERVIEW ANGLE
================================================================================
The question that separates people who've operated systems from people who've
read about them: "you already have retries — why also a circuit breaker?"

Answer: retries and breakers solve OPPOSITE failure modes. A retry assumes the
failure is TRANSIENT (a blip) and the fix is to try again. A breaker assumes the
failure is SUSTAINED (the dependency is down) and the fix is to STOP trying.
Worse, retries make a sustained outage WORSE — they multiply load onto a service
that's already drowning, which is exactly how a partial outage cascades into a
total one (retry storm / metastable failure). The breaker sheds that load
instantly. You want both: retry the blips, trip on the outages. The STATE MACHINE
(closed/open/half-open) is what makes a breaker fundamentally different from a
retry loop — a retry has no memory of past calls; a breaker's whole job is memory.

Canonical implementations: Netflix Hystrix and Resilience4j (JVM), Polly (.NET),
Envoy outlier detection (mesh). Managed: Azure APIM and AWS API Gateway both
offer circuit breaking on backends.
"""

import time


class CircuitOpenError(Exception):
    """Raised by CircuitBreaker.call() when the breaker is OPEN and failing fast.

    This is the load-shedding signal: the breaker did NOT call the wrapped
    function — it short-circuited because the dependency is presumed down. Callers
    can catch this to trigger a fallback (e.g. the gateway promoting a backup
    model) without paying a doomed network round-trip first.
    """
    pass


# Breaker states as plain string constants — readable in stats() output and logs.
CLOSED = "CLOSED"
OPEN = "OPEN"
HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    """A CLOSED → OPEN → HALF_OPEN circuit breaker around any callable.

    Args:
        failure_threshold: Number of CONSECUTIVE failures while CLOSED before the
                           breaker trips to OPEN. PROD: replace with a rolling
                           error-RATE over a time window — consecutive-count is
                           fragile under interleaved multi-caller traffic.
        recovery_timeout:  Seconds to stay OPEN before allowing ONE probe call
                           (the OPEN → HALF_OPEN transition). The cool-down that
                           gives the dependency time to recover before we poke it.
        name:              Label for this breaker, surfaced in stats() and logs so
                           you can tell WHICH dependency tripped.

    The breaker NEVER swallows the wrapped function's exceptions. It records the
    failure (for its own state machine) and then RE-RAISES so the caller still
    sees the real error. The only exception the breaker itself originates is
    CircuitOpenError, raised when it fails fast in the OPEN state.

    Example:
        breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=30.0,
                                 name="model-gateway")
        try:
            result = breaker.call(llm.decide, system, messages)
        except CircuitOpenError:
            result = fallback_decision()   # shed load, don't wait for a timeout
    """

    def __init__(self, failure_threshold=3, recovery_timeout=30.0, name="default"):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.name = name

        # ---- State machine ----
        self._state = CLOSED
        # Consecutive failures while CLOSED. Reset to 0 on any success.
        self._failures = 0
        # When the breaker last tripped to OPEN — drives the recovery_timeout.
        self._opened_at = None

        # ---- Observability counters (never reset by the state machine) ----
        self._total_calls = 0       # every call() that reached fn (not fast-failed)
        self._total_errors = 0      # every failure recorded, across all states
        self._last_failure_at = None  # wall-clock of the most recent failure

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def call(self, fn, *args, **kwargs):
        """Invoke fn(*args, **kwargs) through the breaker.

        Behaviour by state:
          CLOSED     — call fn. On success, reset the failure counter. On failure,
                       increment it; if it reaches failure_threshold, trip to OPEN.
                       Either way the exception is RE-RAISED (we never swallow it).
          OPEN       — if the recovery_timeout has NOT elapsed, raise CircuitOpenError
                       immediately WITHOUT calling fn (fail fast / shed load). If it
                       HAS elapsed, transition to HALF_OPEN and attempt one probe.
          HALF_OPEN  — attempt the probe call. Success → CLOSED and reset counters.
                       Failure → back to OPEN and restart the recovery timer.

        Returns: whatever fn returns.
        Raises:  CircuitOpenError when failing fast; otherwise fn's own exception.
        """
        # ---- OPEN: decide between fail-fast and a probe ----
        if self._state == OPEN:
            if self._recovery_elapsed():
                # Cool-down is over — promote to HALF_OPEN and let ONE call probe.
                self._state = HALF_OPEN
            else:
                # Still cooling down — shed load instantly, do NOT call fn.
                raise CircuitOpenError(
                    f"circuit {self.name!r} is OPEN; failing fast "
                    f"(retry in {self._seconds_until_probe():.1f}s)"
                )

        # ---- CLOSED or HALF_OPEN: actually attempt the call ----
        self._total_calls += 1
        try:
            result = fn(*args, **kwargs)
        except Exception:
            # Record the failure for the state machine, then RE-RAISE untouched.
            self._on_failure()
            raise
        else:
            self._on_success()
            return result

    @property
    def state(self):
        """Current breaker state: "CLOSED" | "OPEN" | "HALF_OPEN".

        Reading the state can ADVANCE it: if we're OPEN and the recovery_timeout
        has elapsed, peeking reports HALF_OPEN (and transitions there) so callers
        and stats() see a consistent, up-to-date view. This mirrors call(), which
        makes the same OPEN → HALF_OPEN move when the cool-down is over.
        """
        if self._state == OPEN and self._recovery_elapsed():
            self._state = HALF_OPEN
        return self._state

    def stats(self):
        """Snapshot of breaker state and counters for logging / assertions.

        Returns a dict:
            state           — current state (reads via the .state property, so it
                              reflects an elapsed cool-down)
            failures        — consecutive failures in the current CLOSED streak
            total_calls     — calls that reached fn (excludes fast-failed OPEN calls)
            total_errors    — failures recorded across the breaker's whole life
            last_failure_at — wall-clock epoch of the most recent failure (or None)
            name            — this breaker's label
        """
        return {
            "state": self.state,
            "failures": self._failures,
            "total_calls": self._total_calls,
            "total_errors": self._total_errors,
            "last_failure_at": self._last_failure_at,
            "name": self.name,
        }

    def reset(self):
        """Force the breaker back to CLOSED and clear the failure streak.

        Useful in tests and for an operator "manual close" after a confirmed fix.
        Does NOT clear the lifetime observability counters (total_calls/errors) —
        those are a running history, not state-machine state.
        """
        self._state = CLOSED
        self._failures = 0
        self._opened_at = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _on_success(self):
        """A call succeeded. In HALF_OPEN this closes the breaker; in CLOSED it
        simply clears the consecutive-failure streak."""
        if self._state == HALF_OPEN:
            # The probe worked — the dependency has recovered. Close up.
            self._state = CLOSED
        # Any success resets the consecutive-failure counter.
        self._failures = 0

    def _on_failure(self):
        """A call failed. Update counters and possibly trip / re-trip the breaker."""
        self._total_errors += 1
        self._last_failure_at = time.time()

        if self._state == HALF_OPEN:
            # The probe failed — the dependency is still sick. Re-open and restart
            # the cool-down timer from now.
            self._trip()
            return

        # CLOSED: count the consecutive failure and trip if we hit the threshold.
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._trip()

    def _trip(self):
        """Move to OPEN and stamp the trip time so recovery_timeout can be measured."""
        self._state = OPEN
        self._opened_at = time.time()

    def _recovery_elapsed(self):
        """True once recovery_timeout seconds have passed since the breaker tripped."""
        if self._opened_at is None:
            return True
        return (time.time() - self._opened_at) >= self.recovery_timeout

    def _seconds_until_probe(self):
        """Seconds remaining before OPEN → HALF_OPEN (for the fail-fast message)."""
        if self._opened_at is None:
            return 0.0
        remaining = self.recovery_timeout - (time.time() - self._opened_at)
        return max(0.0, remaining)


def wrap(breaker, fn):
    """Convenience: return a callable that routes fn's calls through breaker.

    Lets you turn any function into a breaker-protected one without changing call
    sites — the returned wrapper has the same signature as fn.

    Example:
        safe_decide = wrap(breaker, llm.decide)
        decision = safe_decide(system, messages)   # protected by the breaker

    PROD: the equivalent is a decorator or a mesh sidecar policy; you rarely wrap
    by hand because the breaker lives in the network layer, not the call site.
    """
    def wrapped(*args, **kwargs):
        return breaker.call(fn, *args, **kwargs)
    return wrapped
