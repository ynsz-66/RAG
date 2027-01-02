import logging
import time
import uuid
from functools import lru_cache
from typing import Any, List, Set

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.models import Distance, PointStruct, VectorParams
from tqdm import tqdm  # type: ignore

from rag.chunking import create_chunk
from rag.openai_llm import load_openai
from rag.validators import Chunk
from rag.var import (
    EMBED_QUERY_INSTRUCT, OLLAMA_EMBED_MODEL, OLLAMA_EMBED_URL,
    QDRANT_COLLECTION, QDRANT_URL, VLLM_API_KEY, VLLM_EMBED_MODEL,
    VLLM_EMBED_URL, llm_backend, require_url,
)

BATCH_SIZE = 32
SAVE_SIZE = 32 * BATCH_SIZE  # a crash loses at most this many embeddings
SCROLL_SIZE = 10_000

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def embed_client() -> Any:
    return load_openai().OpenAI(
        base_url=require_url("VLLM_EMBED_URL", VLLM_EMBED_URL),
        api_key=VLLM_API_KEY, timeout=300,
    )


def embed_target() -> str:
    """'<model> on <host>' for the current backend (logs)."""
    if llm_backend() == "vllm":
        return f"{VLLM_EMBED_MODEL} on {VLLM_EMBED_URL}"
    return f"{OLLAMA_EMBED_MODEL} on {OLLAMA_EMBED_URL}"


def embed(texts: List[str]) -> List[List[float]]:
    """Embed texts: vLLM /v1/embeddings, or Ollama's native /api/embed."""
    if llm_backend() == "vllm":
        result = embed_client().embeddings.create(
            model=VLLM_EMBED_MODEL, input=texts
        )
        return [item.embedding for item in result.data]
    response = httpx.post(
        f"{require_url('OLLAMA_EMBED_URL', OLLAMA_EMBED_URL, '')}/api/embed",
        json={"model": OLLAMA_EMBED_MODEL, "input": texts},
        timeout=300,
    )
    response.raise_for_status()
    embeddings: List[List[float]] = response.json()["embeddings"]
    return embeddings


def embed_query(query: str) -> List[float]:
    """Embed a search query, prefixed with the model's instruction if set
    (documents are embedded raw by ``embed``)."""
    if EMBED_QUERY_INSTRUCT:
        query = f"Instruct: {EMBED_QUERY_INSTRUCT}\nQuery: {query}"
    return embed([query])[0]


def check_qdrant() -> None:
    """Fail before the slow embedding step if Qdrant does not answer."""
    try:
        QdrantClient(url=QDRANT_URL).get_collections()
    except ResponseHandlingException:
        raise ConnectionError(
            f"Qdrant unreachable at {QDRANT_URL}: run `make up` first"
        ) from None
    log.info(f"Qdrant is up at {QDRANT_URL}")


def chunk_id(chunk: Chunk) -> str:
    """Id from the backend, its embedding model and the whole chunk (path,
    text, offsets): same id, same vector and payload."""
    backend = llm_backend()
    model = VLLM_EMBED_MODEL if backend == "vllm" else OLLAMA_EMBED_MODEL
    return str(uuid.uuid5(
        uuid.NAMESPACE_OID, f"{backend}\n{model}\n{chunk.model_dump_json()}"
    ))


def stored_ids(client: QdrantClient, collection: str) -> Set[Any]:
    """Ids of all the points of ``collection``, empty if it is missing."""
    ids: Set[Any] = set()
    if not client.collection_exists(collection):
        return ids
    offset: Any = None
    while True:
        points, offset = client.scroll(
            collection, limit=SCROLL_SIZE, offset=offset,
            with_payload=False, with_vectors=False,
        )
        ids.update(point.id for point in points)
        if offset is None:
            return ids


def embed_chunks(chunks: List[Chunk], progress: tqdm) -> List[List[float]]:
    """Embed ``chunks``, ``BATCH_SIZE`` at a time."""
    vectors: List[List[float]] = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        vectors.extend(embed([c.content for c in batch]))
        progress.update(len(batch))
    return vectors


def prepare_collection(
    client: QdrantClient, collection: str, size: int, rebuild: bool
) -> None:
    """Empty ``collection`` if ``rebuild``, else stop if it holds vectors
    of another ``size``."""
    if rebuild:
        client.delete_collection(collection)
        client.create_collection(
            collection,
            vectors_config=VectorParams(size=size, distance=Distance.COSINE),
        )
        return
    stored = client.get_collection(collection).config.params.vectors
    if isinstance(stored, VectorParams) and stored.size != size:
        raise ValueError(
            f"{embed_target()} returns vectors of size {size}, but "
            f"collection {collection} has size {stored.size}: the model "
            f"changed under the same name. Re-embed everything with "
            f"`make index FULL=True` (CLI: --full)"
        )


def run_indexing(
    raw_path: str,
    max_chunk_size: int = 2000,
    full: bool = False,
    collection: str = QDRANT_COLLECTION,
) -> List[Chunk]:
    """Embed the chunks missing from ``collection`` and delete the stale
    ones; rebuild it if ``full`` or if no chunk is in common."""
    start_time = time.time()
    check_qdrant()
    log.info("Create chunks...")
    chunks = create_chunk(raw_path, max_chunk_size=max_chunk_size)

    client = QdrantClient(url=QDRANT_URL, timeout=60)
    by_id = {chunk_id(c): c for c in chunks}
    stored = set() if full else stored_ids(client, collection)
    rebuild = stored.isdisjoint(by_id)
    missing = [(i, c) for i, c in by_id.items() if i not in stored]
    stale = [] if rebuild else list(stored - by_id.keys())
    log.info(
        "Full indexing" if rebuild else
        f"{len(missing)} new chunks, {len(by_id) - len(missing)} unchanged, "
        f"{len(stale)} to delete"
    )

    log.info(f"Embedding {len(missing)} chunks with {embed_target()}, "
             f"saving to Qdrant at {QDRANT_URL} (collection {collection})...")
    # an index to replace stays in place until all the vectors are ready
    replace = rebuild and client.collection_exists(collection)
    step = len(missing) if replace else SAVE_SIZE
    with tqdm(total=len(missing), unit="chunk") as progress:
        for start in range(0, len(missing), step):
            part = missing[start:start + step]
            vectors = embed_chunks([c for _, c in part], progress)
            if start == 0:
                prepare_collection(
                    client, collection, len(vectors[0]), rebuild
                )
            client.upload_points(
                collection,
                points=[
                    PointStruct(id=i, vector=v, payload=c.model_dump())
                    for (i, c), v in zip(part, vectors)
                ],
                batch_size=256,
                wait=True,
            )
    if stale:  # last: a failure above keeps the old chunks searchable
        client.delete(collection, points_selector=stale)
    log.info(f"time = {time.time() - start_time:.2f} seconds")
    return chunks
