"""
sandbox.py — The Isolation Layer (the "hygiene / quarantine station").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
Runs untrusted code (e.g. code the MODEL wrote) without letting it touch your
machine. It launches a throwaway Docker container with the network off, the
filesystem read-only, tiny memory/CPU limits, and a hard timeout. You get back
stdout/stderr/exit_code. If the code misbehaves, the blast radius is one dead
container — your host is untouched.

Restaurant analogy: the hygiene/quarantine station. You never prep raw,
unknown ingredients (model-written code) on the main counter where they could
contaminate everything. You handle them in a sealed station with its own board,
gloves, and a bin — and you bleach it after every use (--rm).

================================================================================
3. AT SCALE (1000s of agent instances)
================================================================================
You don't `docker run` per call — cold-starting isolation per request is too
slow (200-500ms just for container create). At 1000s of concurrent code
executions:

  - WARM POOL: pre-isolated executor containers running, ready to accept code
    via stdin. A pool manager hands code to an idle executor and reclaims it
    after. Think: a pool of 50 executors serving 1000 agents via queuing.
  - STRONGER ISOLATION: Docker's shared kernel isn't enough for untrusted code
    from users. gVisor (runsc) or Firecracker microVMs give per-execution
    kernel isolation. Each executor gets its own syscall filter.
  - RESOURCE QUOTAS: at scale you need per-tenant CPU/memory/time budgets so
    one tenant's fork bomb doesn't exhaust the executor pool for everyone.
  - RESULT STREAMING: for long-running code, stream stdout/stderr back via a
    channel (gRPC stream or SSE) instead of waiting for the container to exit.
  - IMAGE CACHING: pre-pull the base image to every node; never pull on the
    first execution.

"""

import subprocess
import uuid

IMAGE = "python:3.11-slim"


def submit_code(code, timeout=10):
    """Run `code` in an isolated throwaway container. Never raises — a missing
    Docker or a misbehaving program comes back as a structured result."""
    name = "sbx-" + uuid.uuid4().hex[:10]
    cmd = [
        "docker", "run", "--rm", "-i",
        "--name", name,
        "--network", "none",        # no network: can't exfiltrate or call home
        "--read-only",              # filesystem is read-only
        "--memory", "64m",          # memory cap
        "--cpus", "0.5",            # CPU cap
        "--pids-limit", "64",       # fork-bomb guard
        IMAGE, "python3", "-",      # read program from stdin
    ]
    try:
        p = subprocess.run(cmd, input=code, capture_output=True, text=True,
                           timeout=timeout)
        return {"stdout": p.stdout, "stderr": p.stderr,
                "exit_code": p.returncode, "error": None}
    except subprocess.TimeoutExpired:
        # SIGKILL the container — the `docker run` client dying doesn't stop it.
        subprocess.run(["docker", "kill", name], capture_output=True)
        return {"stdout": "", "stderr": "", "exit_code": -9,
                "error": f"timeout after {timeout}s (SIGKILLed)"}
    except FileNotFoundError:
        return {"stdout": "", "stderr": "", "exit_code": -1,
                "error": "docker not installed/available on host"}
    except Exception as e:
        return {"stdout": "", "stderr": "", "exit_code": -1,
                "error": f"{type(e).__name__}: {e}"}
