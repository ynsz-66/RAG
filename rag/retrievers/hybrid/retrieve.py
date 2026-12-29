import logging
import time
from typing import List

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from rag.retrievers.embedding.indexing import embed_query, embed_target
from rag.retrievers.hybrid.indexing import TEXT_FIELD
from rag.retrievers.limits import warn_few_chunks
from rag.retrievers.rerank import rerank
from rag.validators import MinimalSource
from rag.var import (
    QDRANT_HYBRID_COLLECTION, QDRANT_URL,
    RERANK_CANDIDATES,
)

PREFETCH_LIMIT = 100

log = logging.getLogger(__name__)


def retrieve(
    query: str, k: int = 10, reranker: bool = False
) -> List[MinimalSource]:
    """Fuse dense and BM25 with RRF, return top-``k``, reranked if asked."""
    start_time = time.time()
    client = QdrantClient(url=QDRANT_URL)
    try:
        exists = client.collection_exists(QDRANT_HYBRID_COLLECTION)
    except ResponseHandlingException:
        raise ConnectionError(
            f"Qdrant unreachable at {QDRANT_URL}: run `make up` first"
        ) from None
    if not exists:
        raise FileNotFoundError(
            "Qdrant hybrid collection not found: index the corpus first"
        )

    candidates = max(k, RERANK_CANDIDATES) if reranker else k
    log.debug(f"embedding: calling {embed_target()}")
    vector = embed_query(query)
    log.debug(f"qdrant: hybrid search (dense + BM25, RRF) on {QDRANT_URL} "
              f"(collection {QDRANT_HYBRID_COLLECTION}, limit {candidates})")
    hits = client.query_points(
        QDRANT_HYBRID_COLLECTION,
        prefetch=[
            models.Prefetch(
                query=vector,
                limit=max(candidates, PREFETCH_LIMIT),
            ),
            models.Prefetch(
                query=models.TextQuery(text=query),
                using=TEXT_FIELD,
                limit=max(candidates, PREFETCH_LIMIT),
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=candidates,
    ).points
    if len(hits) < candidates:  # the search returned the whole collection
        warn_few_chunks(k, reranker, len(hits))

    sources = [
        MinimalSource(**{
            key: hit.payload[key] for key in MinimalSource.model_fields
        })
        for hit in hits
        if hit.payload is not None
    ]
    top = rerank(query, sources, k) if reranker else sources
    log.debug(f"time = {time.time() - start_time:.2f} seconds")
    return top
