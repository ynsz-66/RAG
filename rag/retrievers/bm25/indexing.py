import logging
import json
import os
from functools import partial
from typing import List

import bm25s  # type: ignore
import bm25s.utils.corpus as saving_progress_bar  # type: ignore
from rag.chunking import create_chunk
from rag.validators import Chunk

from rag.var import (
    CHUNKS_DIR, CHUNKS_PATH, INDEX_DIR, STEMMER, STOPWORDS_EN_FR
)

log = logging.getLogger(__name__)

saving_progress_bar.find_newline_positions = partial(
    saving_progress_bar.find_newline_positions, show_progress=False
)


def run_indexing(
    raw_path: str,
    max_chunk_size: int = 2000,
    full: bool = False,
) -> List[Chunk]:
    """Rebuild the BM25 index, always in ``full``: scores depend on the
    whole corpus, and there is nothing slow to skip."""
    log.info("Create chunks...")
    chunks = create_chunk(raw_path, max_chunk_size=max_chunk_size)

    texts = [c.content for c in chunks]

    log.info("Tokenizing chunks...")
    texts_tokens = bm25s.tokenize(
        texts, stopwords=STOPWORDS_EN_FR, stemmer=STEMMER, show_progress=False
    )

    retriever = bm25s.BM25()
    log.info("Indexing chunks...")
    retriever.index(texts_tokens, show_progress=False)

    os.makedirs(CHUNKS_DIR, exist_ok=True)

    with open(CHUNKS_PATH, "w") as f:
        for c in chunks:
            f.write(json.dumps({
                "file_path": c.file_path,
                "content": c.content,
                "type": c.type,
                "first_character_index": c.first_character_index,
                "last_character_index": c.last_character_index,
            }) + "\n")

    log.info("Saving index...")
    retriever.save(INDEX_DIR)

    return chunks
