# 🟦 Google DeepMind — what to know + questions to ask

*Enough context to show I understand who they are and where this role sits — plus sharp questions for the end. **Don't recite facts at them; connect your work to their world.** Check the current flagship Gemini version the morning of — model names move fast.*

---

## The facts to have (GDM in a nutshell)
- **Google DeepMind (GDM)** = the 2023 merger of **DeepMind** + **Google Brain** into one AI org. Led by **Demis Hassabis** (CEO, co-founder); **Koray Kavukcuoglu** (CTO). London HQ (King's Cross) + global; research-led, high-density technical teams.
- **Mission:** *"solve intelligence, and use it to advance science and benefit humanity."* AGI-oriented, **safety and ethics framed as the highest priority**.
- **Nobel Prize, Chemistry 2024** — Demis Hassabis + John Jumper, for **AlphaFold** (protein-structure prediction). The proof point for the "AI for science" mission — worth knowing.
- **Gemini** is the frontier model family (multimodal; the model behind much of Google now). **Gemma** = their open-weight models.

## The research that matters for THIS role
The job is **turning research into production-grade agentic systems** — so know the agent/verifier lineage, not just the trivia:
- **AlphaGo → AlphaZero → AlphaProof / AlphaGeometry** — the **search + verifier + RL** lineage. AlphaProof hit **silver-medal level at the 2024 IMO** using a generate-then-**verify** loop over a formal prover. *This is literally the "verifier = reward model, test-time search" story in my eval prep — name the connection.*
- **Agents:** **Project Astra** (real-time multimodal assistant), **Project Mariner** (browser/computer-use agent), **SIMA** (agents in game worlds), **Gemini "Deep Research"**. The org is pushing hard into agents — which is *why this platform team exists*.
- **Google's agent stack:** **ADK** (Agent Development Kit), **A2A** (their open agent-to-agent protocol), **Vertex AI Agent Engine** (managed runtime), **Model Armor** (guardrails). These are the GCP equivalents of what I've built.
- **Safety as a gate:** the **Frontier Safety Framework** — dangerous-capability evaluations + responsible scaling before a model ships. *This is the "eval gates the deploy, in the safety dimension" point from my prep.*

## The role in context (read the JD's subtext)
- *"GDM's transformation into an AI-first organization"* + *"pivot toward an innovation center"* → this team makes GDM **operate AI-first internally** — scaling intelligent workflows across the org.
- *"Bridge-technologies that turn research into production-grade agentic systems"* → the core gap: incredible research, but productionising it **reliably** is hard. **That's my lane** — I turn research into production and run the platform.
- *"Navigate upstream dependencies across Google and GDM (TPU/Compute)"* → a big part of the job is **dependency + partnership management**, not just code. My AWS capacity/cost/partner experience transfers.
- *"30–50% hands-on"* + *"high-density team of 4 staff engineers"* → a **player-coach** role on a small senior team.

## How to weave it in (connect, don't recite)
- *"The verifier-and-RL loop behind AlphaProof is exactly the test-time-compute and reward-model story I think about for eval — so the platform's job is to make that loop reproducible and gated."*
- *"You've got ADK and A2A as the agent stack — I've hand-built the equivalents (a catalogue, a LangGraph runtime, security-trimmed RAG), so I understand the seams, not just the APIs."*
- *"The Frontier Safety Framework is eval-as-a-release-gate in the safety dimension — that's the discipline I'd bring to the platform's gates."*

---

## Questions to ask at the end (pick 3–4 — specific, role-aware)

**On the platform & tech**
- *"What's the biggest reliability or consistency pain on the platform today — the thing you'd want fixed first?"*
- *"How much of the stack is built in-house vs Vertex AI Agent Engine / ADK — and where's the line you'd want to keep building yourselves?"*
- *"Where's the current handoff between this platform team and the research org — what's the contract, and where does it break down?"*

**On the role & impact**
- *"What would I realistically be committing code to in the first 90 days — where's the load-bearing work?"*
- *"You describe a high-density team of four staff engineers — how do you see it growing, and what's the first gap you'd want me to hire into?"*
- *"What separates someone who's *great* in this role from someone who's just good?"*

**On strategy & the pivot**
- *"The JD mentions the pivot toward an innovation center — what does success for this team look like 12 months out?"*
- *"What's the biggest barrier to internal teams adopting the platform right now — is it trust, capability, or toil?"*

**On navigating Google**
- *"How much of the challenge is the technical build vs navigating upstream dependencies across Google and the TPU/Compute teams?"*

**A strong closer (shows ownership):**
- *"If I'm sitting here in six months and you're thrilled with the hire — what did I do?"*

## Don't ask
- Anything a 30-second search answers (what's Gemini, who's the CEO).
- Comp/perks/holidays at this stage — save it for the recruiter.
- Generic *"what's the culture like?"* — ask something specific instead.

---

*DeepMind context + closing questions · 2026-06-09*
