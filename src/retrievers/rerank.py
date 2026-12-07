import logging
from typing import Any, List

import httpx

from src.validators import MinimalSource
from src.var import (
    LLAMACPP_RERANK_URL, RERANK_CANDIDATES, VLLM_API_KEY,
    VLLM_RERANK_MODEL, VLLM_RERANK_URL, llm_backend, require_url,
)

log = logging.getLogger(__name__)


def no_jinja(text: str) -> str:
    """Break Jinja delimiters: vLLM renders rerank inputs through Jinja,
    so a chunk holding a chat template (``{%`` ... ``\\``) fails with
    ``unexpected char '\\'`` (400)."""
    for tag in ("{{", "{%", "{#", "}}", "%}", "#}"):
        text = text.replace(tag, f"{tag[0]} {tag[1]}")
    return text


def http_scores(
    url: str, query: str, texts: List[str], model: str | None = None,
    api_key: str | None = None,
) -> List[float]:
    """Score ``texts`` with a Jina-style ``POST {url}/rerank`` (vLLM or
    llama.cpp ``llama-server``, which serves one model: no ``model``)."""
    payload: dict[str, Any] = {
        "query": no_jinja(query),
        "documents": [no_jinja(t) for t in texts],
    }
    if model:
        payload["model"] = model
    response = httpx.post(
        f"{url.rstrip('/')}/rerank",
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        json=payload,
        timeout=300,
    )
    if response.is_error:
        # the server puts the reason (e.g. prompt too long) in the body
        raise RuntimeError(
            f"/rerank {response.status_code} at {response.url}: "
            f"{response.text}"
        )
    scores = [0.0] * len(texts)
    for result in response.json()["results"]:
        scores[result["index"]] = float(result["relevance_score"])
    return scores


def rerank(
    query: str, sources: List[MinimalSource], k: int
) -> List[MinimalSource]:
    """Score (query, chunk) pairs with the cross-encoder, keep top-``k``:
    vLLM with ``--llm vllm``, llama.cpp ``llama-server`` with ``ollama``."""
    if not sources:
        return []
    texts = [f"{s.file_path}\n{s.content}" for s in sources]
    vllm = llm_backend() == "vllm"
    url = (require_url("VLLM_RERANK_URL", VLLM_RERANK_URL) if vllm
           else require_url("LLAMACPP_RERANK_URL", LLAMACPP_RERANK_URL))
    target = f"{VLLM_RERANK_MODEL} on {url}" if vllm else f"llama.cpp on {url}"
    log.debug(f"reranker: calling {target} on {len(sources)} "
              f"candidates (RERANK_CANDIDATES={RERANK_CANDIDATES}) -> top {k}")
    if vllm:
        scores = http_scores(url, query, texts,
                             VLLM_RERANK_MODEL, VLLM_API_KEY)
    else:
        scores = http_scores(url, query, texts)
    ranked = sorted(
        zip(scores, sources), key=lambda pair: pair[0], reverse=True
    )
    return [source for _, source in ranked[:k]]
