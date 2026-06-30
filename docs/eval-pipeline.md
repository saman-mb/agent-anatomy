# How evaluation works — a plain-English study guide

> **TL;DR.** Evaluation ("eval") is quality control for an agent. It answers two
> questions: *did it get the right answer?* and *did it reason the right way?* Most eval
> runs **offline** — while you develop and in CI before you ship — not in the user's
> request. In production you **log what the agent did**, score a sample of it later, and
> feed that back to make the next version better. That feedback loop is the **flywheel**.
> The only evaluation in the user's live request is **guardrails** (safety) and, if you
> use it, a **verifier** that picks the best of several answers.

This guide builds up from "why bother" to "how a frontier lab like DeepMind does it." No
prior expertise assumed. The toy implements the core of it in
[`evals.py`](../evals.py), [`verifier.py`](../verifier.py), and [`flywheel.py`](../flywheel.py);
run [`demo_evals.py`](../demo_evals.py) to see it. Sequence diagrams 18 & 19 in
[`sequence-diagrams.md`](sequence-diagrams.md) show the flow.

---

## 1. Why eval exists

You wouldn't open a restaurant without tasting the food first. A language model is
**non-deterministic** — ask it the same thing twice and you can get different answers — so
you can't just "check it once and trust it forever." Worse, when you tweak a prompt or
swap the model, something that used to work can quietly break.

Eval is how you answer the only question that matters: **"How do I know it works — and
that I didn't make it worse when I changed something?"** Without eval you're shipping on
vibes.

---

## 2. Two things eval measures

Plain version: **the right answer** and **the right way of getting there**.

- **Outcome eval** — *Is the final answer correct?*
- **Trajectory eval** — *Did the agent take the right steps?* (Did it actually call the
  calculator, or did it just guess?)

Why you need both, with a concrete example: ask "what's 47 × 89?" A model might blurt out
"4183" by luck without ever using the calculator tool. The **outcome** is right, so an
outcome-only eval gives it a pass — but it got there by guessing, so it'll fail the *next*
sum. **Trajectory eval catches this**: it checks the agent genuinely used the calculator.

> In the toy: the agent saves every step to `state.py`, so the trajectory is recorded and
> can be inspected later. *Eval and the audit log are the same data.*

---

## 3. How you score an answer — cheap to expensive

There's a ladder. Use the cheapest rung that works.

1. **Exact match / contains** — does the answer equal (or contain) the known correct
   answer? Free, instant, dead simple. Use whenever you know the right answer.
2. **Trajectory check** — did the agent call the tools you expected? Still free and
   deterministic; just reads the recorded steps.
3. **LLM-as-judge** — use *a second AI* to mark the homework. You give the judge the
   question, the answer, and a **rubric** (the marking criteria); it returns a score and a
   reason. Use this only when the answer is open-ended (an essay, a summary) and there's no
   single "correct" string to match.

**The catch with AI judges** (worth knowing): they're biased — they tend to reward longer,
more confident-sounding answers, and they favour their own writing style. So you pin a
clear rubric, prefer "which of these two is better?" comparisons over absolute scores, and
occasionally check the judge against real human marking. An AI judge is a *starting point*,
not gospel.

---

## 4. The regression gate — unit tests, but for AI quality

Once you have a set of test cases, you run them **every time you change something** and
compare against the last known-good scores (the **baseline**). If any case got *worse*,
the gate **fails** and blocks the change from shipping. Exactly like the automated tests
that block a buggy code change — just measuring answer quality instead of code behaviour.

This habit has a name: **eval-driven development**. You don't ship a prompt change because
it "feels better" — you ship it because the eval numbers held or improved.

> In the toy: `regression_gate()` saves a baseline the first time, then flags any case that
> drops on later runs. `demo_evals.py` shows it firing.

---

## 5. Spending more compute to get a *better* answer (test-time compute)

Everything above *measures* quality. You can also use the same scoring idea to *improve*
the answer at the moment you generate it:

- **Best-of-N** — ask the model N times, score each answer with a judge/verifier, return
  the best one. More compute, better answer.
- **Self-consistency** — a cheaper cousin: generate several answers and take the **majority
  vote**. Works for short, comparable answers (maths); breaks on essays, where two correct
  paraphrases split the vote.
- **Tree search** (one line for completeness) — instead of waiting for whole answers,
  score *partial* answers as they're built and abandon bad branches early. Same idea,
  smarter search.

**The key mental link:** the "scorer" that picks the best answer is a **verifier**, and a
verifier is just a **reward model** — something that rates how good an output is. An AI
judge is the easy version; a *trained* reward model is far cheaper to run, which is what
makes "try 256 times and pick the best" affordable at scale. *(This generate-then-verify
loop is core to DeepMind's maths systems like AlphaProof.)*

---

## 6. WHEN does eval run? (this trips people up)

**The big point: the eval *suite* does not run inside the user's request.** It would slow
every reply down and double the cost (the judge is another AI call). Eval mostly runs
**before you ship**. Here's the whole timeline:

| When | What runs | Blocks…? | Does the *user* wait for it? |
|---|---|---|---|
| **While developing** | full eval suite, on your laptop | you, iterating | no |
| **On every code/prompt change (CI)** | the **regression gate** | the *merge* | no |
| **Before a release** | a bigger eval sweep + safety checks | the *deploy* | no |
| **Live, per request** | **guardrails** (safety/PII), *and a verifier if you use best-of-N* | the *response* | **yes** |
| **In production, in the background** | score a *sample* of real traffic; watch for drift | nothing | no (runs *after*, async) |

So there are really **three kinds** of evaluation, and only one touches the user:

1. **Offline eval** — the bulk. Dev + CI + release. Gates **shipping**, never the user.
2. **Online eval** — runs in production but **in the background, on a sample**. You log
   everything, then a separate job scores some of it later. The user never waits.
3. **Inline checks** — the only evaluation *in the live request*: **guardrails** always,
   plus a **verifier** if you opted into best-of-N. These are quality/safety *checks*, not
   the eval *suite* — easy to confuse, but distinct.

> **Your instinct was right:** the eval suite is not part of the user-facing runtime. The
> exceptions are guardrails (always) and the verifier (only if you're paying for it).

---

## 7. The flywheel — production makes the next version better

This is the loop you were picturing. In production you **log every run as a "trajectory"**
(the input, each step, each tool call, the final answer) — that's telemetry. Then:

```mermaid
graph LR
    prod["Agent in production"] --> logs["Log trajectories - telemetry"]
    logs --> signals["Add quality signals"]
    signals --> evalset["Grow the EVAL SET - real failures become test cases"]
    signals --> traindata["Build TRAINING DATA"]
    evalset --> gate["Regression gate catches that failure forever"]
    traindata --> train["Train a better model"]
    train --> prod
    gate --> prod
```

The signals come from:
- **Implicit** (cheap, everywhere): did the user accept the answer, retry, edit it, give a
  thumbs-up, or just give up? Behaviour *is* feedback.
- **Explicit**: ratings, human review of a sample.
- **Automated**: an AI judge scoring a sample in the background.

**The bit people miss:** telemetry feeds **two** places, not one — the **training data**
*and* the **eval set**. Every real production failure becomes a new test case, so once
you've seen a bug it can never silently come back. Your test suite grows from real life.

---

## 8. Two loops: fast (no retraining) vs slow (retraining)

"Feed into the next release" is really **two loops at different speeds** — and most fixes
happen in the fast one:

| Loop | What you change | Retrain the model? | How often | Gated by |
|---|---|---|---|---|
| **Fast** | the prompt, a tool, retrieval, guardrail settings, which model handles what | **No** | hours–days | offline eval + a careful rollout |
| **Slow** | the model itself (fine-tune on good runs, learn from preferences, RL) | **Yes** | weeks–months | a release eval + safety review |

You almost never retrain to fix a problem — you ship a prompt/retrieval/guardrail change
behind the eval gate. Retraining is the heavy loop you run for bigger capability jumps.

---

## 9. How a frontier lab (e.g. DeepMind) does it

Same loop as above — just at huge scale, with three emphases:

- **Verifiers and RL at the centre.** Human marking can't scale to that much traffic, so
  they lean on automated **verifiers/reward models** and **reinforcement learning**
  (generate → verify → keep the good ones → train). This is the lineage behind systems
  like AlphaProof/AlphaGeometry.
- **Safety is a release gate.** Publicly, DeepMind runs a **Frontier Safety Framework**:
  before a model ships, it's put through **dangerous-capability evaluations**, **red-teaming**
  (people actively trying to make it misbehave), and increasingly **chain-of-thought
  monitoring** (watching the model's reasoning for signs of trouble). Eval gates the
  deploy — in the *safety* dimension, not just the quality one.
- **Scale changes the plumbing, not the idea.** The trajectory log becomes a data lake; the
  background scorer becomes a fleet; the flywheel becomes a continuous pipeline. But it's
  the same loop your toy sketches.

---

## 10. What makes it hard (mention these — they signal you actually get it)

- **Goodhart's law / reward hacking** — "when a measure becomes a target, it stops being a
  good measure." Optimise too hard for the eval score and the agent learns to *game* it
  instead of actually improving. You keep humans in the loop and rotate in fresh, hidden
  test cases to catch this.
- **Privacy** — you can't just pour real user conversations into training. They need
  consent, personal data stripped out, and retention limits. The platform owns that
  filtering.
- **Judge drift & distribution shift** — AI judges change behaviour over time, and real
  traffic drifts away from your test set. Both quietly rot your signal if you don't watch them.

---

## 11. Who owns what — platform vs research

In a frontier lab the work splits cleanly:

- **The platform team (the layer this repo is about)** — captures the telemetry/trajectories
  with a stable format, runs the background (online) eval and the live guardrails, serves
  the model, and enforces the regression and safety **gates**. *It produces the raw material.*
- **The research team** — owns the reward model and the training recipe. *It consumes the
  raw material to make a better model.*
- **The handoff between them** is the **trajectory format** and the **eval sets**. That's
  why the toy flags `flywheel.py`'s output schema as "don't change this unilaterally" —
  change it and you silently break the training pipeline downstream.

---

## 12. Where each piece lives in this toy

| Concept | Toy file | What it does |
|---|---|---|
| Scoring (exact / trajectory / judge) + suite + regression gate | `evals.py` | measures quality (offline) |
| Best-of-N / self-consistency / verifier-as-scorer | `verifier.py` | improves the answer (runtime) |
| Trajectory export for training | `flywheel.py` | turns runs into data (the flywheel) |
| The recorded trajectory itself | `state.py` (turns) | what eval and training read |
| Live safety checks | `hooks.py` / `guardrails.py` | the only eval-ish thing in the hot path |
| Per-step telemetry | `trace.py` | spans, token/cost, trace_id |

Run `python3 demo_evals.py` to watch best-of-N pick a winner, the eval suite produce a
pass-rate, and the regression gate fire on a simulated regression.

---

## 13. Cloud equivalents (you'd buy these in production)

| Stage | Managed service (see [`tooling-map.md`](../../docs/tooling-map.md)) |
|---|---|
| Eval suite + AI judge | Vertex AI Gen AI Evaluation · Azure AI Foundry Eval · Amazon Bedrock Evaluations · OSS: Inspect AI / Ragas / promptfoo |
| Regression gate | a CI step (Cloud Build / GitHub Actions) that blocks promotion |
| Reward models / training | Vertex AI Training · SageMaker · OSS: TRL |
| Trajectory store | BigQuery · S3 + Athena · LangSmith / Argilla datasets |
| Online eval / monitoring | the observability stack scoring sampled traffic asynchronously |

---

## Quick revision — key terms in one line each

- **Eval** — quality control for an agent: does it get the right answer the right way?
- **Outcome eval** — is the final answer correct?
- **Trajectory eval** — did it take the right steps (e.g. actually use the tool)?
- **LLM-as-judge** — a second AI marks the answer against a rubric.
- **Rubric** — the marking criteria you give the judge.
- **Regression gate** — automated test that blocks a change if any case got worse.
- **Eval-driven development** — ship changes only when the eval numbers hold/improve.
- **Test-time compute** — spend more compute at answer time for a better answer.
- **Best-of-N** — generate N answers, score them, keep the best.
- **Self-consistency** — generate several, take the majority vote.
- **Verifier / reward model** — something that scores how good an output is.
- **Offline eval** — runs before shipping (dev/CI/release); gates the deploy.
- **Online eval** — runs in production, in the background, on a sample.
- **Guardrails** — live safety/PII checks; the one evaluation in the user's request.
- **Telemetry / trajectory** — the logged record of what the agent did.
- **Flywheel** — prod logs → eval set + training data → better model → repeat.
- **Goodhart / reward hacking** — optimising the metric until it stops meaning anything.

---

## What to say in the interview (steal these lines)

- *"Eval answers two questions: did it get the right answer, and did it reason the right
  way. Trajectory eval is the one people forget."*
- *"Offline eval gates the deploy; online eval watches production asynchronously; the only
  evaluation in the user's hot path is guardrails — plus a verifier if you're paying for
  test-time compute."*
- *"Production telemetry feeds two things: the training data, and the eval set — so every
  real failure becomes a regression test and can't silently come back."*
- *"Most fixes ship in the fast loop — a prompt or retrieval change behind the eval gate.
  Retraining is the slow loop for capability gains."*
- *"The platform produces the trajectory substrate and runs the gates; research owns the
  reward model and the RL. The handoff contract is the trajectory schema and the eval sets."*
- *"The verifier in best-of-N is just a reward model — an AI judge to start, a trained one
  when you need to run it hundreds of times cheaply."*
