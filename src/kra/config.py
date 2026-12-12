"""Hyperparameters for one agent run. Every value is editable in the UI."""

from dataclasses import asdict, dataclass, field, fields


@dataclass
class HyperParams:
    pipeline: str = "v2"                 # v1 or v2 (retrieval version)
    final_k: int = 5                     # chunks passed to the model
    abstain_threshold: float | None = None  # top retrieval score below this -> escalate; None = per-pipeline default
    top_source_share: float = 0.4        # share of the context budget reserved for the top source
    context_budget_chars: int = 3000     # total characters of retrieved text in the prompt
    temperature: float = 0.1
    max_tokens: int = 500
    primary_model: str = "anthropic/claude-haiku-5.5"
    strong_model: str = "anthropic/claude-sonnet-5.5"
    fallback_model: str = "anthropic/claude-haiku-4.5"
    router_enabled: bool = True
    expansion_enabled: bool = True       # rewrite short standalone queries before retrieval
    expansion_max_words: int = 6         # queries with at most this many words are expanded
    expansion_model: str = "anthropic/claude-haiku-4.5"
    router_margin: float | None = None   # top-1 minus top-2 below this -> strong model; None = per-pipeline default
    history_turns: int = 3               # previous turns included in the prompt
    llm_timeout_s: float = 8.0
    llm_retries: int = 1
    simulate_llm_timeout: bool = False   # failure drill: primary and strong models time out
    simulate_retriever_fail: bool = False  # failure drill: dense retriever raises, BM25 takes over
    simulate_reranker_fail: bool = False   # failure drill: reranker skipped, fused scores used

    def __post_init__(self):
        if self.abstain_threshold is None:
            self.abstain_threshold = DEFAULT_THRESHOLD[self.pipeline]
        if self.router_margin is None:
            self.router_margin = DEFAULT_MARGIN[self.pipeline]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "HyperParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# Per-version abstain thresholds, taken from the tune-split sweep in eval/results/retrieval_<v>.json.
DEFAULT_THRESHOLD = {"v1": 0.7706, "v2": 2.8488}
DEFAULT_MARGIN = {"v1": 0.02, "v2": 0.1}  # router: top-1 minus top-2 score below this uses the strong model
