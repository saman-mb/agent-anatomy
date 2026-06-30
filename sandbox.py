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
2. THE AZURE EQUIVALENT
================================================================================
Azure Container Instances (ACI) or Container Apps for ephemeral, sandboxed
execution; for stronger isolation, Azure's confidential computing / microVM
backed pools. In prod you don't `docker run` per call — you keep a WARM POOL of
pre-isolated executors and hand code to one, because cold-starting isolation per
request is too slow.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
GKE Sandbox (gVisor runtime), Cloud Run, or Gemini's built-in code execution
tool for per-task isolation without managing containers directly. DeepMind runs
untrusted and model-written code in microVM- or gVisor-isolated executors with
default-deny networking, so a compromised sandbox cannot reach internal services
or exfiltrate data.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- Docker shares the host kernel — a kernel exploit escapes the container. At
  scale, running thousands of untrusted programs, that risk is unacceptable, so
  you move up the ISOLATION SPECTRUM:
    Docker (shared kernel, namespaces+cgroups)
      -> gVisor (userspace kernel intercepts syscalls — smaller attack surface)
      -> Firecracker (a real micro-VM per task — hardware-enforced boundary)
  More isolation = more overhead; you pick per threat model.
- Executors run as a warm, autoscaled pool with no Docker socket exposed (socket
  access == host root). Egress is default-deny; any network is via an allowlist
  proxy.

================================================================================
## INTERVIEW ANGLE
================================================================================
This is the layer DeepMind cares about MOST: a frontier model writing and
running its own code is the highest-stakes capability you ship. Talk in terms of
the isolation spectrum and threat model — Docker shares the host kernel so a
kernel bug escapes; gVisor puts a userspace kernel in front of syscalls;
Firecracker gives each task its own micro-VM. Then: default-deny network,
read-only fs, no Docker socket, hard CPU/mem/time caps, warm pools for latency.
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
