"""
tree_search.py — Test-Time Search (the "try three, advance the best").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
verifier.py scores COMPLETE answers and picks the best of N. But by the time you
have a complete answer, you've already paid to generate the whole thing — even
for the eight candidates that went wrong on step one. Tree search fixes that: it
scores PARTIAL reasoning steps and prunes bad branches early, so you spend
inference compute where the model is still on track and stop spending it where
the branch has already gone off the rails.

Three search strategies here, in increasing sophistication:

  BEAM SEARCH (beam_search): keep the top-k partial thoughts at each depth. At
             every level, expand each surviving thought into beam_width candidate
             next steps, score them all, and keep only the best beam_width for the
             next level. This is MCTS WITHOUT the backpropagation — a breadth-
             limited, depth-bounded tree walk. It is the tractable approximation
             everyone actually ships.

  BEST-FIRST SEARCH (best_first_search): a priority queue over partial thoughts.
             Always expand the single globally-best node next, wherever it sits in
             the tree, until you find a terminal node or exhaust the node budget.
             Simpler than beam search and often faster when the quality signal is
             clean, because it doesn't waste expansions on a whole level of
             mediocre siblings.

  LLM THOUGHT SCORER (make_llm_thought_scorer): the reward signal. A scorer is a
             function thought_text -> float in [0, 1]. The default in beam_search
             is a length heuristic (a proxy: longer, more detailed thoughts score
             higher); the real one asks a verifier model to rate how promising a
             reasoning step is. In the TTC literature this scorer is a Process
             Reward Model (PRM) — it scores each step, not just the final answer.

Like the rest of the runtime, nothing here raises. A dead scorer returns a
neutral 0.5 (don't kill the branch on a parse failure); a dead LLM returns a
graceful fallback decision; malformed expansion JSON degrades to a newline split.

Restaurant analogy: the chef doesn't cook one version of the dish and hope. They
try three variations of each component (beam_width=3) — three ways to build the
sauce, three sears on the protein — taste each one (the scorer), and advance only
the best versions to the next cooking stage (the depth level). The bad branches
get binned before they waste the expensive ingredients downstream. Best-first
search is the chef who, instead of working one course at a time, always returns
to whichever half-finished plate looks most promising on the whole pass.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Inference returns n > 1 candidates per call, which gives you the
"expand into beam_width candidates" step in one round-trip per node. There is no
managed beam-search-over-reasoning primitive (2025) — you orchestrate the search
yourself (Durable Functions or a Semantic Kernel process), calling the chat
endpoint to expand each node and an Azure AI Evaluation pipeline (or a deployed
reward model) to score each partial step. The search algorithm is yours; Azure
provides the generate and score primitives.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On Vertex AI, candidateCount expands a node into N next-step candidates in a
single generateContent call; a custom Process Reward Model served on Vertex AI
Model Garden scores each partial step. At DeepMind this is the AlphaProof and
AlphaGeometry lineage: generate candidate proof/construction steps, score them
with a trained verifier, keep the best branches, recurse. The verifier there is a
trained neural reward model, not a prompted LLM judge — orders of magnitude
cheaper per call, so you can afford a wide beam and a deep tree. The search loop
itself (beam / best-first / full MCTS) is internal infrastructure, owned and
tuned, not delegated to a managed service.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- Node expansion is one parallel batched call per beam level, not beam_width
  sequential calls. All surviving nodes expand at once (the GPU batches the
  decode); latency per depth level is roughly one call, not beam_width * nodes.
- The scorer is a trained PRM endpoint, not an LLM judge. A reward model is
  10-100x cheaper per call than a prompted judge, so you score every candidate at
  every depth without breaking the per-turn token budget.
- Beam search becomes full MCTS: you add value backpropagation (a node's score
  updates its ancestors) and a selection policy (UCT/PUCT) that balances
  exploiting high-scoring branches against exploring under-visited ones. Beam
  search is MCTS with the backprop and the exploration term removed.
- The whole search runs under a wall-clock / token DEADLINE. Test-time compute is
  a dial: harder problems get a wider beam and deeper tree; easy ones get greedy
  decoding. The budget is set per-problem by a difficulty estimator, not fixed.
- At the serving layer, vLLM speculative decoding and n-sampling prune low-
  probability continuations inline, which is the model-layer analogue of pruning
  low-scoring branches at the scaffolding layer.

================================================================================
## INTERVIEW ANGLE
================================================================================
Tree search is the bridge between best-of-N and MCTS. Say the lineage in one
breath: "Best-of-N samples N complete answers and scores each — every wrong
branch is paid for in full. Beam search scores PARTIAL reasoning steps and keeps
the top-k at each depth, so you prune bad branches before you finish generating
them — it's MCTS without the backpropagation. Full MCTS adds value backprop and a
selection policy so the search concentrates compute where the model is most
uncertain. Same verifier in all three; different search algorithm wrapped around
it."

Then the test-time-compute headline (Snell et al. 2024, "Scaling LLM Test-Time
Compute"): you can make any fixed model smarter by spending more compute at
inference time on search. A small model + beam search often beats a model twice
its size with greedy decoding on STRUCTURED tasks — maths, code, proofs — where
the verifier gives a clean partial-credit signal. The corollary: inference budget
is not fixed, it's a dial you turn per-problem.

The catch to name unprompted: the search is only as good as the scorer. A noisy
or game-able reward model makes the search confidently wrong — it prunes the
right branch and advances a plausible-looking dead end. Beam search also has no
exploration term, so it can collapse the whole beam onto one early-committed
line of reasoning and never recover; that's exactly the failure MCTS's
exploration bonus is designed to prevent.

PROD note: MCTS (full backpropagation + exploration) is the production version;
beam search is the tractable approximation you reach for first. The scorer is a
trained reward model in prod, an LLM judge in the toy. DeepMind's Gemini does
chain-of-thought + search at the MODEL layer, not just the scaffolding layer —
this module is the scaffolding-layer version of the same idea.
"""

import json
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# The tree node
# ---------------------------------------------------------------------------

@dataclass
class TreeNode:
    """One node in the search tree: a partial reasoning chain plus its score.

    content: the thought / partial answer produced AT this node (one step).
    score:   cumulative score from the root down to here. We accumulate so a
             deep, consistently-good chain outranks a shallow lucky one; the
             search keeps the highest cumulative score at each frontier.
    depth:   distance from the root (root = 0). Bounds how deep we recurse.
    parent:  the node this one expanded from, or None for the root. Lets us
             reconstruct the whole chain after the search finds a winner.
    children: nodes expanded FROM this one. Kept for inspection/auditing the
             tree; the search itself only ever reads the frontier (the beam).
    """
    content: str
    score: float = 0.0
    depth: int = 0
    parent: Optional["TreeNode"] = None
    children: list = field(default_factory=list)

    def path(self) -> list[str]:
        """Return the chain of content from root to this node, in order.

        Walk parent pointers up to the root, collecting content, then reverse so
        the list reads root-first. This is the "reasoning chain so far" we feed
        back to the model when asking it to expand this node — the model sees the
        whole partial chain, not just the latest step.
        """
        chain = []
        node = self
        while node is not None:
            chain.append(node.content)
            node = node.parent
        chain.reverse()
        return chain


# ---------------------------------------------------------------------------
# Internal helpers — expansion and the default scorer
# ---------------------------------------------------------------------------

_TERMINAL_MARKER = "FINAL ANSWER:"


def _length_heuristic(content: str) -> float:
    """Default scorer: longer, more detailed thoughts score higher (capped 1.0).

    A crude PROXY for quality used only when no scorer is supplied. It rewards
    detail over terseness on the assumption that a fuller reasoning step is more
    likely to be on the right track. It is genuinely weak — a verbose wrong answer
    beats a terse correct one — which is exactly why the real signal is a verifier
    (make_llm_thought_scorer) or, in prod, a trained reward model.
    """
    return min(1.0, len(content or "") / 200.0)


def _expand(llm, system_prompt, node, beam_width):
    """Ask the LLM for beam_width candidate next steps from this node's chain.

    Returns a list of candidate strings (length up to beam_width). Never raises:
    if the model is dead or returns junk, we fall back to splitting its raw text
    on newlines and taking the first beam_width non-empty lines.

    The prompt hands the model the partial chain and asks for distinct next steps
    as a JSON list of strings. We ask the model (via the runtime's JSON contract)
    to put that list in its answer field; we parse the list out of there.
    """
    chain = node.path()
    chain_text = "\n".join(f"{i+1}. {step}" for i, step in enumerate(chain))

    expansion_system = (
        f"{system_prompt}\n\n"
        "You are exploring a reasoning tree. Given a partial reasoning chain, "
        f"propose {beam_width} DISTINCT next steps or conclusions. Each should be "
        "a single concrete step that advances the reasoning. If a step completes "
        f"the task, prefix it with '{_TERMINAL_MARKER}' and give the answer. "
        f"Return ONLY JSON in the answer field: a list of {beam_width} strings, "
        'e.g. {"action": "final_answer", "answer": "[\\"step one\\", \\"step two\\"]"}'
    )
    user = (
        f"PARTIAL REASONING CHAIN:\n{chain_text}\n\n"
        f"Give {beam_width} distinct next steps as a JSON list of strings."
    )

    # decide() never raises — a dead model returns a graceful fallback decision.
    decision = llm.decide(expansion_system, [{"role": "user", "content": user}])
    raw = decision.get("answer", "") or ""

    candidates = _parse_candidate_list(raw, beam_width)
    # Guarantee we always return at least one candidate so a branch never silently
    # vanishes; an empty expansion would otherwise drop the node from the search.
    if not candidates:
        candidates = [raw.strip() or "(no expansion produced)"]
    return candidates[:beam_width]


def _parse_candidate_list(raw, beam_width):
    """Parse a model expansion into a list of candidate strings. Never raises.

    Tries JSON first (the requested format). On any failure, degrades to splitting
    the raw text on newlines and taking the first beam_width non-empty lines —
    exactly the graceful-parse discipline the spec asks for.
    """
    text = (raw or "").strip()
    # Strip markdown fences the model may have added despite instructions.
    if text.startswith("```"):
        text = text.strip("`")
        # Drop a leading language tag like "json".
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    # Preferred path: a JSON list of strings.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            items = [str(x).strip() for x in parsed if str(x).strip()]
            if items:
                return items
        # A model sometimes wraps the list in a dict, e.g. {"steps": [...]}.
        if isinstance(parsed, dict):
            for value in parsed.values():
                if isinstance(value, list):
                    items = [str(x).strip() for x in value if str(x).strip()]
                    if items:
                        return items
    except (ValueError, TypeError):
        pass  # fall through to the newline split

    # Fallback: split on newlines, drop blanks and bullet/number prefixes.
    lines = []
    for line in text.splitlines():
        stripped = line.strip().lstrip("-*0123456789. )").strip()
        if stripped:
            lines.append(stripped)
    return lines[:beam_width]


def _is_terminal(content):
    """A node is terminal once its content carries the FINAL ANSWER marker."""
    return _TERMINAL_MARKER in (content or "")


def _terminal_answer(content):
    """Extract the text after the FINAL ANSWER marker (or the whole thing)."""
    text = content or ""
    if _TERMINAL_MARKER in text:
        return text.split(_TERMINAL_MARKER, 1)[1].strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Beam search — the headline algorithm
# ---------------------------------------------------------------------------

def beam_search(llm, task, system_prompt, beam_width=3, max_depth=4, scorer=None) -> str:
    """Tree-of-Thought beam search: keep the top-k partial thoughts per depth.

    Algorithm (breadth-limited, depth-bounded tree walk):
      1. Initialise the beam with one root node (content = the task).
      2. For each depth level up to max_depth:
         a. Expand every node in the beam into beam_width candidate next thoughts
            (one LLM call per node — PROD: one batched call for the whole level).
         b. Score every candidate with scorer(content) -> float. Cumulative score
            = parent.score + step_score, so a consistently-good deep chain
            outranks a shallow lucky one. If scorer is None, use the length
            heuristic (a weak proxy: longer thoughts score higher, capped 1.0).
         c. Keep only the top beam_width candidates (by cumulative score) as the
            beam for the next level — this is the prune.
         d. If any kept node is terminal (content contains "FINAL ANSWER:"),
            return its answer immediately.
      3. If max_depth is reached with no terminal node, return the content of the
         best-scoring leaf in the final beam.

    Args:
        llm:           LLM adapter implementing decide(system, messages) -> dict.
        task:          the task / question string (becomes the root node).
        system_prompt: base system prompt, threaded into every expansion call.
        beam_width:    branches kept at each depth (default 3). Wider = more
                       thorough, more expensive. This is a test-time-compute dial.
        max_depth:     maximum tree depth before forcing a final answer (default
                       4). Bounds cost and guarantees termination.
        scorer:        optional fn(content: str) -> float. None uses the length
                       heuristic. In prod this is a trained Process Reward Model.

    Returns:
        str: the best final answer found.

    Never raises. A dead LLM, a dead scorer, and malformed expansion JSON all
    degrade gracefully (fallback decision / neutral 0.5 / newline split).

    PROD note: expand the whole beam in ONE batched model call per depth, score
    with a reward-model endpoint, and run the search under a wall-clock deadline.
    """
    score_fn = scorer or _length_heuristic

    # The beam starts as a single root holding the task. The root's own content is
    # the task statement; we never score it — scoring starts at the first expansion.
    root = TreeNode(content=str(task), score=0.0, depth=0)
    beam = [root]

    best_leaf = root  # tracked so we can return the best partial chain on timeout

    for depth in range(max_depth):
        # ---- (a) EXPAND: every beam node into beam_width candidates ----------
        candidates = []
        for node in beam:
            for step_content in _expand(llm, system_prompt, node, beam_width):
                # ---- (b) SCORE: cumulative score from root to this candidate --
                step_score = _safe_score(score_fn, step_content)
                child = TreeNode(
                    content=step_content,
                    score=node.score + step_score,
                    depth=node.depth + 1,
                    parent=node,
                )
                node.children.append(child)
                candidates.append(child)
                print(f"    [beam d={depth+1}] cum_score={child.score:.3f}: "
                      f"{step_content[:60]!r}")

        if not candidates:
            # Nothing expanded (every node failed to produce a step). Bail out with
            # the best chain we have rather than looping uselessly.
            break

        # ---- (c) PRUNE: keep only the top beam_width by cumulative score -------
        candidates.sort(key=lambda c: c.score, reverse=True)
        beam = candidates[:beam_width]
        best_leaf = beam[0]  # the running best is the top of the current frontier

        # ---- (d) TERMINAL CHECK: return the first finished branch --------------
        for node in beam:
            if _is_terminal(node.content):
                answer = _terminal_answer(node.content)
                print(f"  [beam] terminal at depth {node.depth}, "
                      f"score={node.score:.3f}")
                return answer

    # max_depth reached (or expansion dried up) with no explicit terminal node.
    # Return the best leaf's content — the highest-scoring partial chain we found.
    print(f"  [beam] no terminal node; returning best leaf "
          f"(score={best_leaf.score:.3f})")
    return _terminal_answer(best_leaf.content)


def _safe_score(score_fn, content):
    """Call a scorer defensively; a thrown/garbage scorer yields neutral 0.5.

    The search must never crash on a bad scorer, and it must never let a parse
    failure silently kill a branch — a neutral 0.5 keeps the branch alive at the
    middle of the pack so a genuinely good sibling still wins, but a momentary
    scorer hiccup doesn't discard an otherwise-promising line of reasoning.
    """
    try:
        return float(score_fn(content))
    except Exception:
        return 0.5


# ---------------------------------------------------------------------------
# LLM-based process reward model (the step scorer)
# ---------------------------------------------------------------------------

def make_llm_thought_scorer(verifier_llm, task):
    """Return a scorer fn(thought_text) -> float backed by a verifier LLM.

    This is the Process Reward Model (PRM) instantiated as an LLM judge: it scores
    a single REASONING STEP for quality and relevance to the task, not a complete
    answer. That's the difference from verifier.make_llm_scorer, which is an
    Outcome Reward Model (ORM) scoring finished answers. Same idea, finer grain —
    the PRM is what lets beam search prune mid-chain instead of only at the end.

    The judge is asked for ONLY a JSON object {"score": 0.0-1.0}. We parse it
    robustly (strip fences, then a digit-scan fallback) and clamp to [0, 1].

    Args:
        verifier_llm: any object with .decide(system, messages) -> dict.
                      Best practice: a DIFFERENT model family from the generator
                      to avoid correlated failures; failing that, a different
                      temperature. In prod, replace this with a trained PRM
                      endpoint — 10-100x cheaper per call than a prompted judge.
        task:         the original task, given to the judge as relevance context.

    Returns:
        scorer: callable(thought_text: str) -> float in [0.0, 1.0].

    Returns 0.5 (neutral) on ANY parse failure — a parse hiccup must not kill an
    otherwise-promising branch by scoring it zero.
    """
    judge_system = (
        "You are a reasoning-step evaluator (a process reward model). Given a task "
        "and a single reasoning step, rate how promising and relevant that step is "
        "for solving the task. A strong, correct, on-track step scores near 1.0; an "
        "irrelevant, wrong, or rambling step scores near 0.0. "
        'Respond with ONLY a JSON object, no prose, no code fences: {"score": <float 0.0-1.0>}'
    )

    def scorer(thought_text: str) -> float:
        """Score one reasoning step. Never raises; neutral 0.5 on parse failure."""
        user = (
            f"TASK: {task}\n\n"
            f"REASONING STEP: {thought_text}\n\n"
            'Rate the step. Return JSON: {"score": 0.0-1.0}'
        )
        decision = verifier_llm.decide(judge_system,
                                       [{"role": "user", "content": user}])
        raw = (decision.get("answer", "") or "").strip()

        # Strip markdown fences the judge may add despite the instruction.
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        # Preferred path: parse the JSON object and read "score".
        try:
            verdict = json.loads(raw)
            score = float(verdict.get("score", 0.5))
            return max(0.0, min(1.0, score))
        except (ValueError, TypeError, AttributeError):
            pass  # fall through to the neutral default

        # Parse failed entirely — neutral score, don't kill the branch.
        return 0.5

    return scorer


# ---------------------------------------------------------------------------
# Best-first search — priority queue, expand the globally-best node
# ---------------------------------------------------------------------------

def best_first_search(llm, task, system_prompt, max_nodes=20, scorer=None) -> str:
    """Greedy best-first search: always expand the single globally-best node.

    The alternative to beam search. Instead of advancing a whole LEVEL of the
    top-k nodes, keep ONE frontier (a priority queue ordered by cumulative score)
    and always pop-and-expand the single highest-scoring node anywhere in the
    tree. Simpler than beam search and often finds a good answer with fewer total
    expansions when the quality signal is clean — it doesn't spend a whole level's
    worth of expansions on mediocre siblings.

    We use a plain list as a max-"heap": pop the max each iteration (O(n) per pop,
    fine at toy scale). PROD: use heapq with negated scores, or a real priority
    queue, when max_nodes is large.

    Algorithm:
      1. Frontier = [root(task)].
      2. Repeat up to max_nodes expansions:
         a. Pop the highest-cumulative-score node from the frontier.
         b. If it's terminal ("FINAL ANSWER:"), return its answer.
         c. Expand it into a few candidate next steps, score each (cumulative),
            and push the children back onto the frontier.
      3. On budget exhaustion, return the best node ever seen.

    Args:
        llm:           LLM adapter implementing decide(system, messages) -> dict.
        task:          the task / question string (the root node).
        system_prompt: base system prompt, threaded into every expansion call.
        max_nodes:     hard ceiling on expansions (default 20). Bounds cost and
                       guarantees termination — the search budget dial.
        scorer:        optional fn(content) -> float; None uses the length
                       heuristic.

    Returns:
        str: the best final answer found.

    Never raises — same graceful degradation as beam_search.

    PROD note: best-first is greedy and has NO exploration term, so on a deceptive
    quality signal it can charge confidently down a plausible dead end and never
    back out. Full MCTS adds the exploration bonus precisely to fix this; best-
    first is the cheap, greedy approximation you reach for when the signal is clean.
    """
    score_fn = scorer or _length_heuristic
    # Branching factor at each expansion. Smaller than a beam width because best-
    # first explores selectively rather than keeping a wide frontier at each level.
    branch = 3

    root = TreeNode(content=str(task), score=0.0, depth=0)
    frontier = [root]
    best_seen = root
    expansions = 0

    while frontier and expansions < max_nodes:
        # ---- (a) Pop the globally-best node (max cumulative score) -------------
        best_index = max(range(len(frontier)), key=lambda i: frontier[i].score)
        node = frontier.pop(best_index)

        # ---- (b) Terminal? Return immediately ----------------------------------
        if _is_terminal(node.content) and node is not root:
            print(f"  [best-first] terminal after {expansions} expansions, "
                  f"score={node.score:.3f}")
            return _terminal_answer(node.content)

        # ---- (c) Expand and score the children ---------------------------------
        expansions += 1
        for step_content in _expand(llm, system_prompt, node, branch):
            step_score = _safe_score(score_fn, step_content)
            child = TreeNode(
                content=step_content,
                score=node.score + step_score,
                depth=node.depth + 1,
                parent=node,
            )
            node.children.append(child)
            frontier.append(child)
            if child.score > best_seen.score:
                best_seen = child
            print(f"    [best-first exp={expansions}] cum_score={child.score:.3f}: "
                  f"{step_content[:60]!r}")

    # Budget exhausted (or frontier emptied) with no terminal node found.
    print(f"  [best-first] no terminal node after {expansions} expansions; "
          f"returning best seen (score={best_seen.score:.3f})")
    return _terminal_answer(best_seen.content)
