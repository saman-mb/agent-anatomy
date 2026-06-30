"""
verifier.py — Test-Time Compute (the "taste-test panel").

================================================================================
1. WHAT THIS DOES (ELI14)
================================================================================
What if instead of asking the agent once and hoping it's right, you ask it
MULTIPLE TIMES with different random seeds, then pick the best answer? That is
test-time compute (TTC) — you spend more inference budget at prediction time to
get a higher-quality answer, without changing the model at all.

Three strategies here, in increasing complexity:

  BEST-OF-N: generate N candidates, score each one, return the highest-scoring.
             Needs a scorer (a function: answer -> float). The scorer can be a
             deterministic rule (does the answer contain "4183"?) or a verifier
             model (judge: "is this answer correct on a scale of 0-1?").

  SELF-CONSISTENCY: generate N candidates, take a majority vote. No scorer
                    needed — works purely on repetition. Cheaper than a verifier
                    but fragile on open-ended text (two correct paraphrases vote
                    against each other). Works best for short, comparable answers
                    like "42" or "Paris".

  TREE SEARCH (ToT/MCTS): generalises best-of-N by exploring a tree of partial
                           reasoning steps rather than full answers. Not
                           implemented here (it needs the agent's loop to expose
                           intermediate states), but the verifier pattern below
                           is exactly the "outcome reward model" used in MCTS
                           — the same component, just plugged in differently.

Restaurant analogy: the taste-test panel. Instead of one taster clearing the
dish, you line up three versions of the dish (N=3), have the head sommelier
score each (scorer), and send the highest-scoring one to the table. Self-
consistency is "which dish did most tasters independently choose?" — no sommelier
needed, just a headcount.

================================================================================
2. THE AZURE EQUIVALENT
================================================================================
Azure AI Inference (chat completions) supports n > 1 in the request payload:
  POST /openai/deployments/{model}/chat/completions
  {"n": 5, "temperature": 0.7, ...}
This returns 5 candidates in one HTTP round-trip — more efficient than 5
separate calls because the server can batch the decoding. The scoring step is
then an Azure AI Evaluation pipeline call.

For process reward models (scoring intermediate steps, not just final answers):
Azure does not yet expose this natively (2025). The pattern is to call the
judge endpoint separately for each step and aggregate.

================================================================================
2b. THE GCP / DEEPMIND EQUIVALENT
================================================================================
On Vertex AI, candidateCount in the generateContent request returns N candidates
in a single round-trip, equivalent to our best_of_n loop but executed
server-side with batched decoding. Custom verifier and reward models are trained
and served on Vertex AI Training and Vertex AI Model Garden, providing the
scoring step without routing every evaluation through a large judge LLM. At
DeepMind, verifier-guided search and trained reward models are foundational
infrastructure — the AlphaProof and AlphaGeometry lineage runs exactly this
select-by-verifier loop at scale.

================================================================================
3. WHAT CHANGES AT DEEPMIND SCALE (1000s of agents, not 1)
================================================================================
- generate_fn() is called N times in parallel (asyncio.gather or a ThreadPool)
  instead of sequentially. Latency = single-call latency (plus a small overhead
  for the batch), not N * single-call latency.
- The scorer / verifier is itself a neural network (a trained reward model), not
  an LLM-judge call. A dedicated reward model is 10-100x cheaper per call than
  asking a large LLM to judge. Training a reward model is the expensive part;
  inference at scale is cheap.
- At DeepMind scale you don't separate "generate" and "score" phases — the
  speculative decoding framework integrates the verifier inline, pruning bad
  paths before they finish generating (beam search / MCTS).
- Best-of-N is the simplest form of test-time compute scaling. The scaling law
  (Snell et al., 2024 "Scaling LLM Test-Time Compute") shows that for hard
  problems, spending 4x more compute at inference time on a small model beats a
  model 2x larger. This re-frames compute budgeting: inference budget is not
  fixed; it's a dial you tune per-problem.

================================================================================
## INTERVIEW ANGLE
================================================================================
Three one-liners, say them in this order:

1. BEST-OF-N vs SELF-CONSISTENCY: "Best-of-N needs a scorer — which could be a
   trained verifier or another LLM — but it works for any output type. Self-
   consistency is scorer-free but only reliable when answers are short and
   comparable (majority vote on prose doesn't work). In practice you use both:
   self-consistency to prune obviously wrong candidates cheaply, then a verifier
   to pick the best of what's left."

2. VERIFIER = REWARD MODEL: "In the TTC literature the scorer IS a reward model
   — either an outcome reward model (ORM, scores the final answer) or a process
   reward model (PRM, scores each reasoning step). ORMs are cheaper to train and
   use; PRMs are more accurate but require step-level labels. What we call a
   'verifier' here is an ORM instantiated with an LLM judge rather than a
   trained neural network."

3. TREE SEARCH generalises best-of-N: "Best-of-N samples N independent full
   solutions. Tree-of-Thought / MCTS uses the verifier to score PARTIAL
   solutions and prune the search tree — so you spend inference compute where
   the model is most uncertain, not uniformly across all steps. Same verifier,
   different search algorithm."
"""

from evals import llm_judge


# ---------------------------------------------------------------------------
# Best-of-N sampling
# ---------------------------------------------------------------------------

def best_of_n(generate_fn, n: int, scorer) -> dict:
    """Generate N candidates, score each, return the highest-scoring one.

    This is the simplest form of test-time compute scaling. By generating
    multiple candidates and selecting the best, we trade inference cost for
    answer quality — without changing the model weights at all.

    Args:
        generate_fn: callable() -> str. Called N times independently. Each call
                     should use a DIFFERENT random seed / temperature so the
                     candidates are diverse. At temperature=0 all calls return
                     the same answer, making best-of-N pointless. Typical setup:
                       LLM(temperature=0.7).decide(system, messages)["answer"]
                     wrapped in a lambda.
        n:           number of candidates to generate. Typical values: 4–16 for
                     hard reasoning; 32–256 for coding benchmarks (pass@k).
                     PROD: cap n based on per-request inference budget.
        scorer:      callable(candidate: str) -> float. Returns a score in any
                     range (we argmax, so the scale doesn't matter as long as
                     it's consistent). Can be:
                       - A deterministic rule: lambda ans: 1.0 if "4183" in ans else 0.0
                       - An LLM judge wrapper: make_llm_scorer(verifier_llm, question)
                       - A trained reward model endpoint (prod)

    Returns:
        {
          "best":       str,            # the highest-scoring candidate
          "candidates": [str, ...],     # all N candidates
          "scores":     [float, ...],   # parallel scores for each candidate
          "best_index": int,            # index into candidates/scores
        }

    PROD note: generate N calls in parallel (asyncio.gather) so latency = one
    call's latency, not N * latency. The sequential implementation here is for
    clarity — never ship sequential N calls to a production API.
    """
    candidates = []
    scores = []

    for i in range(n):
        # PROD: these N calls run in parallel, not sequentially.
        # Each call should use a different seed for diversity; this is
        # handled by setting temperature > 0 in the LLM constructor so
        # sampling is stochastic across calls.
        candidate = generate_fn()
        candidates.append(candidate)

        # Score immediately so we can log per-candidate as we go.
        score = scorer(candidate)
        scores.append(score)

        print(f"    candidate[{i}] score={score:.3f}: {str(candidate)[:60]!r}")

    # Argmax: pick the candidate with the highest score.
    best_index = max(range(len(scores)), key=lambda i: scores[i])

    return {
        "best": candidates[best_index],
        "candidates": candidates,
        "scores": scores,
        "best_index": best_index,
    }


# ---------------------------------------------------------------------------
# Self-consistency — majority vote, no scorer needed
# ---------------------------------------------------------------------------

def self_consistency(candidates: list) -> dict:
    """Majority-vote over a list of candidate answers.

    Normalises each answer (strip whitespace, lowercase) before grouping so
    "4183" and "  4183  " count as the same vote. Returns the plurality winner.

    When there is a tie (two answers with equal votes), we return the one that
    appears first in the list — i.e. the model's "first instinct" wins ties.
    In prod you'd break ties by average judge score across tied answers.

    Args:
        candidates: list of answer strings (typically from best_of_n["candidates"]
                    or a list of Agent.run() outputs at temperature > 0).

    Returns:
        {
          "answer": str,        # plurality winner (original, un-normalised form)
          "votes":  {str: int}, # normalised_answer -> vote count
          "winner_count": int,  # votes for the winner
          "total": int,         # total candidates
        }

    Restaurant analogy: three chefs independently taste the stock and each says
    whether it needs salt. Two say "yes, needs salt", one says "it's fine". The
    plurality says "needs salt". No head sommelier needed — just a headcount.

    PROD note: self-consistency works well for short, discrete answers (numbers,
    single words, short phrases). For longer prose, semantic clustering is better
    than string normalisation — embed each answer and cluster by cosine similarity,
    then vote at the cluster level. Sentence-Transformers or the embedding endpoint
    on your model gateway handles this cheaply.

    Key interview insight: self-consistency is cheaper than a verifier because it
    needs NO additional model calls. The cost is N generation calls, period.
    Best-of-N costs N generation calls PLUS one scorer call per candidate.
    """
    if not candidates:
        return {"answer": "", "votes": {}, "winner_count": 0, "total": 0}

    # Map: normalised_answer -> (vote_count, first_seen_original)
    vote_map = {}
    for ans in candidates:
        # Normalise for grouping: strip outer whitespace and lowercase.
        # We don't normalise numbers further (e.g. "4,183" vs "4183") — that
        # requires domain knowledge. In prod, add numeric normalisation for math.
        key = str(ans).strip().lower()
        if key not in vote_map:
            vote_map[key] = {"count": 0, "original": str(ans)}
        vote_map[key]["count"] += 1

    # Plurality winner by vote count.
    winner_key = max(vote_map, key=lambda k: vote_map[k]["count"])
    winner = vote_map[winner_key]

    return {
        "answer": winner["original"],
        "votes": {k: v["count"] for k, v in vote_map.items()},
        "winner_count": winner["count"],
        "total": len(candidates),
    }


# ---------------------------------------------------------------------------
# LLM-based scorer factory
# ---------------------------------------------------------------------------

def make_llm_scorer(verifier_llm, question: str):
    """Return a scorer function: answer -> float, backed by llm_judge.

    This is "verifier-guided selection" — we use a second model (the verifier)
    to score each candidate before picking the best-of-N winner. The verifier
    is called once per candidate, so n=8 means 8 judge calls.

    In DeepMind terminology:
      - This verifier is an Outcome Reward Model (ORM): it scores complete,
        final answers. It does NOT score intermediate reasoning steps.
      - A Process Reward Model (PRM) would instead score each step of the chain-
        of-thought. PRMs are more accurate for complex multi-step problems but
        require step-level supervision data to train.
      - Both ORM and PRM are used in tree search (ToT, MCTS): the reward signal
        guides which branches to expand. best_of_n() + make_llm_scorer() is a
        degenerate tree where all N paths are expanded fully before any scoring.
        MCTS prunes partial paths early using the same verifier.

    Args:
        verifier_llm: any object with .decide(system, messages) -> dict.
                      Typically a DIFFERENT model family from the generator to
                      avoid correlated failures (a GPT-4 judge for Claude output,
                      or vice versa). If using the same model, at least use a
                      different temperature.
        question:     the original user question. Used as context for the judge.

    Returns:
        scorer: callable(answer: str) -> float in [0.0, 1.0]

    PROD: in production the verifier is a dedicated reward model endpoint
    (a fine-tuned classifier, not a prompted LLM). It's 10-100x cheaper per
    call than an LLM judge, so you can afford n=32 without breaking the budget.
    The LLM-judge pattern here is the right starting point before you have
    enough data to train a reward model.
    """
    # A simple rubric for the default case. Callers that need domain-specific
    # scoring should call llm_judge() directly with their own rubric.
    default_rubric = (
        "The answer must correctly and completely address the question. "
        "A correct numeric answer scores 1.0. A wrong or missing answer scores 0.0. "
        "Partial answers score between 0.0 and 1.0."
    )

    def scorer(answer: str) -> float:
        """Score one candidate answer using llm_judge."""
        result = llm_judge(verifier_llm, question, answer, default_rubric)
        # llm_judge returns {"score": float, "pass": bool, "reason": str}.
        return result["score"]

    return scorer
