# 🎯 CV grilling — questions they'll ask about my L&G experience

*Anticipated questions from my CV, weighted to the **regulated-environment / safety / governance** angle (my stated worry — and a frontier lab's favourite topic). Each: **the question · what they're testing · what to have ready.** Fill the "have ready" with my real specifics.*

> **Lead with this framing:** *"I've put agentic AI into production in one of the most heavily regulated environments there is — FCA-regulated pensions, customer-facing, millions of users. So safety, governance and eval-before-launch aren't theory for me; they're how I've had to ship."* For a lab whose stated #1 priority is safety, **this is a differentiator, not baggage.**

---

## A. Regulated environment / FCA (the section he's flagged)

- *"How did you stop the LLM chatbot from giving regulated financial **advice**?"* — **THE killer question.** Testing: do you know the **advice vs guidance boundary**? Giving a personal recommendation on a pension is *regulated advice* (needs FCA authorisation); factual info is *guidance*. **Have ready:** how you constrained scope to guidance only — system-prompt boundaries, a **classifier/guardrail that detects advice-seeking and refuses/escalates**, curated answer sources, and **human handoff** for anything advice-shaped. If you can't answer this crisply, you fail the section.
- *"What did the governance framework actually consist of — concretely?"* — Testing: substance vs buzzwords. A **control** = a *specific named mechanism* an auditor can verify, not an abstract pillar. **Don't say** *"we had compliance guardrails"*; **name the controls** *(tick the ones you actually built — be honest)*:
  - *Compliance guardrails:* **advice-boundary classifier** (refuse regulated advice → human), **PII detection/redaction** (Content Safety/DLP, in + out), **injection/jailbreak shield** (Prompt Shields), **grounding/citation check** (no ungrounded claims), **prohibited-topics limiter** + **"guidance not advice" disclaimer**, **vulnerable-customer → escalation**, **human handoff** for out-of-scope/low-confidence.
  - *Model evaluation:* **pre-launch eval suite with a defined pass bar** (accuracy/groundedness, handoff success), a **named sign-off gate** for go-live (change control), a **regression gate** on prompt/model changes, **ongoing monitoring + drift alerts**, **red-team** before launch.
  - *Access controls:* **Entra RBAC** (who can build/deploy an agent), **managed identity** (no static secrets) + **Key Vault**, **security-trimmed retrieval** (data scoped to the user), **network egress allow-list**.
  - *Audit:* **immutable interaction log** keyed by correlation id, retained for the regulatory period.

  **How to say it (pick 5–6, frame them — don't list all 20):** *"The advice boundary was the load-bearing control — an intent classifier that refused regulated-advice questions and routed to a human, plus curated answers for high-risk topics like transfers. Around that: grounding checks against an approved knowledge base so it couldn't hallucinate pension facts, PII redaction in and out, a pre-launch eval gate with a sign-off before go-live, and an immutable audit log keyed by correlation id for the regulator. A named senior owner was accountable under SM&CR."* — six named controls in three sentences. *(Tick only the ones I actually built; where one was lighter, say "that was the direction; here's what we had at launch.")*
- *"How do you handle a **vulnerable customer** or someone in distress?"* — Testing: awareness of **FCA vulnerable-customer duty**. **Have ready:** detection → immediate human escalation, no automated brush-off, conservative defaults, logged for review.
- *"How does **Consumer Duty** show up in how you built this?"* — Testing: do you connect tech to the regulation. **Have ready:** good customer outcomes evidenced — accuracy bar, clarity of answers, easy human escalation, monitoring that the bot *helps* not harms.
- *"When the AI gets it wrong, **who's accountable**?"* — Testing: **SM&CR** awareness + human-in-the-loop. **Have ready:** a named senior owner, the AI as decision-*support* not decision-*maker*, audit trail, complaints route.
- *"What's logged, and for how long?"* — Testing: **record-keeping / auditability**. **Have ready:** every interaction logged with a correlation id, retained per policy, explainable after the fact, PII handled under UK GDPR.
- *"Did the model make any **automated decisions** about customers?"* — Testing: **UK GDPR Art. 22** (right not to be subject to solely automated decisions with significant effect). **Have ready:** it's assistive/guidance, a human owns any decision with material effect.
- *"How did you govern the **LLM as a model** under model-risk rules?"* — Testing: model governance maturity (the FS sector is tightening, e.g. PRA model-risk direction). **Have ready:** versioning, validation before deploy, ongoing monitoring, a model inventory/register.

## B. The chatbot architecture (REST + WebSocket + Dynamics + Genesys)

- *"Walk me through the full journey: customer → chatbot → escalation → human agent. Where does the state live?"* — Testing: end-to-end system design. **Have ready:** REST to the AI agent, **WebSocket** to the live human agent via **Dynamics + Genesys**, and **how conversation context is carried across the AI→human handoff** so the customer doesn't repeat themselves.
- *"Why is **handoff reliability** a safety property, not just a UX one?"* — Testing: you understand the stakes. **Have ready:** a failed handoff in pensions can **strand a customer mid-problem** — a Consumer Duty / harm issue, not just annoyance. Hence you evaluated it before launch.
- *"What happens if the WebSocket drops mid-conversation?"* — Testing: failure-mode thinking. **Have ready:** reconnect, state persisted server-side, fallback queue, the customer never silently lost.
- *"Why WebSocket for the human leg but REST for the agent?"* — Testing: protocol judgement. **Have ready:** REST = request/response to the agent; **WebSocket = persistent bidirectional** for live human chat (low-latency, server-push).
- *"What were the launch evals — metrics, bar, sign-off?"* — Testing: rigour of *"structured evaluations on response quality and handoff reliability."* **Have ready:** the actual metrics (accuracy/groundedness, handoff success rate), the pass bar, and **who signed off** go-live. Be honest about how rigorous it was — don't oversell.
- *"How do you defend a **public-facing** bot against prompt injection / jailbreak?"* — Testing: security of an internet-exposed LLM. **Have ready:** input screening, Content Safety / Prompt Shields, scope limits, no secrets/tools reachable from the chat surface.

## C. Leadership & scale (1 → ~50 engineers, 5 teams)

- *"How do you take an org from 1 to 50? What broke at 5, 15, 30, 50?"* — Testing: genuine scaling experience. **Have ready:** the inflection points — first hires set the bar, then you add a management layer, then process/platform, then you make yourself removable.
- *"How did you structure the 5 cross-functional teams?"* — Testing: org design / Conway's law. **Have ready:** team boundaries mapped to product/domain seams, ownership, interfaces.
- *"You're hands-on daily at 50 engineers — how, realistically?"* — Testing: the **player-coach** tension (same as the DeepMind 30–50% split). **Have ready:** you code the load-bearing/risky bits and design reviews, delegate breadth.
- *"Tell me about developing talent that grew into bigger roles."* — Testing: the mentoring claim is real. **Have ready:** one or two concrete people you grew and where they went.

## D. Platform & reliability (EKS, Helm, ArgoCD, Datadog)

- *"You standardised IaC/deployment patterns **adopted across the wider org** — how, without authority to mandate it?"* — Testing: **platform-as-product** + influence (directly the DeepMind *"primary technical point-of-contact for teams building on the platform"* line). **Have ready:** made the golden path the *easy* path, good DX, advocacy, early-adopter teams.
- *"What were your SLOs, and tell me about an incident distributed tracing helped you crack."* — Testing: real SRE/observability practice. **Have ready:** a concrete SLO + a Datadog trace that found a root cause.
- *"Pension app on **AWS EKS**, AI on **Azure AI Foundry** — why two clouds? Isn't that complexity you'd avoid?"* — Testing: pragmatic trade-off judgement. **Have ready:** the honest reason (best-of-breed AI tooling on Azure, existing app estate on AWS) and how you managed the seam.

## E. The bridge / stakeholder role

- *"Give an example where commercial and engineering wanted opposite things — how did you resolve it?"* — Testing: the "technical bridge" claim. **Have ready:** one concrete story, the trade-off, the outcome.

---

## ⚠️ Two things to nail before you walk in
1. **Reconcile your numbers.** CV says **"1 → ~50 across 5 teams"**; in conversation you've also framed it as **~24 (12 direct + 12 contractors)**. Make the story consistent: e.g. *"~50 across the department / 5 teams; ~24 in my direct line."* An interviewer who spots a mismatch will probe it — own the framing.
2. **The advice-vs-guidance answer must be crisp and true.** It's the single most likely deep-dive on the regulated section, and the one where vagueness reads as "didn't really own the compliance side." Have the concrete control you used ready in one breath.

## The bridge to DeepMind (use it)
*"Shipping AI safely under the FCA — advice boundaries, model governance, eval-before-launch, human-in-the-loop, full auditability — is the same discipline as the Frontier Safety Framework: eval as a release gate, safety as the highest priority. I've done it where the regulator is watching."*

---

*CV grilling prep · L&G regulated/safety focus · 2026-06-09*
