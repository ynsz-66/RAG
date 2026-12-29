import logging
from functools import cache

from rag.var import RERANK_CANDIDATES

log = logging.getLogger(__name__)


@cache  # once per index size, not once per question
def warn_few_chunks(k: int, reranker: bool, chunks: int) -> None:
    """Warn if the index has fewer ``chunks`` than what was asked."""
    if chunks < k:
        log.warning(f"K={k} but the index only has {chunks} chunks: "
                    f"using all of them")
    elif reranker and chunks < RERANK_CANDIDATES:
        log.warning(f"RERANK_CANDIDATES={RERANK_CANDIDATES} but the index "
                    f"only has {chunks} chunks: reranking all of them")
