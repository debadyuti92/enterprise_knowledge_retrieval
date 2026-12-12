"""Query expansion for short, generic queries such as "Tell me about auto claim".

A short query has few terms in common with the documents, so dense and sparse retrieval
score every chunk low and the abstain gate escalates. The expansion model rewrites the
query as one complete question in the vocabulary of the corpus. The original query is kept
in the retrieval text so exact identifiers still match.

If the model call fails or returns nothing usable, the original query is used unchanged.
"""

import re

from kra.config import HyperParams
from kra.llm import LLMError, chat

MAX_EXPANSION_WORDS = 40

EXPANSION_PROMPT = """You rewrite short customer queries for search over an insurance company's documents.
The documents cover motor, home, health and travel insurance: policy wordings, riders, claims guides,
wiki articles on claims, excess, waiting periods, notification deadlines, cancellation, documents needed,
claim status and complaints.

Rewrite the QUERY as ONE complete question that a customer could ask, using standard insurance terms
(for example "claim", "excess", "policy", "how to file a claim", "claim status", "documents needed").
Keep the product (motor, home, health, travel) if the query names one. Do not answer the question.
Do not add facts. Output only the rewritten question, on one line, with no quotes."""

_WORD_RE = re.compile(r"[A-Za-z0-9£']+")


def should_expand(query: str, hp: HyperParams, has_history: bool) -> bool:
    """Only short standalone queries. Follow-ups already get the previous question prepended."""
    if not hp.expansion_enabled or has_history:
        return False
    return 0 < len(query.split()) <= hp.expansion_max_words


def expand(query: str, hp: HyperParams, stats: dict, fallback: list) -> str:
    """Returns the query to retrieve with: the original plus the rewrite, or the original alone."""
    try:
        res = chat(hp.expansion_model, [{"role": "system", "content": EXPANSION_PROMPT},
                                        {"role": "user", "content": f"QUERY: {query}"}],
                   0.0, 80, hp.llm_timeout_s, retries=0)
    except LLMError as e:
        fallback.append(f"expansion:failed ({str(e)[:60]})")
        return query
    stats["prompt_tokens"] += res.prompt_tokens
    stats["completion_tokens"] += res.completion_tokens
    stats["cost"] += res.cost
    rewrite = " ".join(res.text.strip().splitlines()[0:1]).strip().strip('"')
    words = _WORD_RE.findall(rewrite)
    if len(words) < 2:
        fallback.append("expansion:empty")
        return query
    rewrite = " ".join(rewrite.split()[:MAX_EXPANSION_WORDS])
    return f"{query} {rewrite}"
