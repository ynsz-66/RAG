import logging
from typing import List

from qdrant_client import QdrantClient, models

from rag.retrievers.embedding.indexing import run_indexing as embed_index
from rag.validators import Chunk
from rag.var import (
    QDRANT_HYBRID_COLLECTION, QDRANT_URL, STEMMER_LANG, STOPWORDS_EN_FR
)

TEXT_FIELD = "content"

log = logging.getLogger(__name__)


def run_indexing(
    raw_path: str,
    max_chunk_size: int = 2000,
    full: bool = False,
) -> List[Chunk]:
    """Store dense vectors in Qdrant, then BM25-index the chunk text."""
    # before embed_index, which changes the collection
    languages = [language.value for language in models.SnowballLanguage]
    if STEMMER_LANG not in languages:
        raise ValueError(
            f"BM25_STEMMER_LANG={STEMMER_LANG} is not supported by Qdrant, "
            f"use one of: {', '.join(languages)}"
        )
    chunks = embed_index(
        raw_path, max_chunk_size, full, collection=QDRANT_HYBRID_COLLECTION
    )

    log.info("Building Qdrant BM25 text index...")
    QdrantClient(url=QDRANT_URL, timeout=60).create_payload_index(
        QDRANT_HYBRID_COLLECTION,
        field_name=TEXT_FIELD,
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            stemmer=models.SnowballParams(
                type=models.Snowball.SNOWBALL,
                language=models.SnowballLanguage(STEMMER_LANG),
            ),
            stopwords=models.StopwordsSet(custom=list(STOPWORDS_EN_FR)),
            scoring=True,
        ),
        wait=True,
    )
    return chunks
