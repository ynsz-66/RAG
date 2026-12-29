import os
from bm25s.stopwords import STOPWORDS_EN, STOPWORDS_FRENCH  # type: ignore
import Stemmer
from dotenv import find_dotenv, load_dotenv

# usecwd: the host project's .env, not one next to the installed package
load_dotenv(find_dotenv(usecwd=True))

SYSTEM = (
    "You answer questions using ONLY the provided sources. "
    "Rules: "
    "(1) Always answer in the same language as the user's prompt, "
    "regardless of the language of the sources. "
    "(2) If a source is in another language, translate the explanation, "
    "but keep technical/precise terms (API names, code identifiers, "
    "established jargon, proper nouns) in their original form. "
    "(3) Be self-contained. "
    "(4) If the sources don't contain the answer, say "
    "'Not found in the sources.' (in the language of the question). "
    "(5) Don't cite sources used."
)
MAX_TOKENS = 1024


def answer_prompt(query: str, contents: list[str]) -> str:
    """User message for the answer LLM: sources, then the question."""
    context = "\n\n".join(contents)
    return f"Sources:\n{context}\n\nQuestion: {query}"


STOPWORDS_EN_FR = STOPWORDS_EN + STOPWORDS_FRENCH
STEMMER_LANG = os.environ.get("BM25_STEMMER_LANG", "english").lower()
STEMMER = Stemmer.Stemmer(STEMMER_LANG)
INDEX_DIR = os.environ.get("BM25_INDEX_DIR", "data/processed/bm25_index/")
CHUNKS_DIR = os.environ.get("CHUNKS_DIR", "data/processed/chunks/")
CHUNKS_PATH = os.path.join(CHUNKS_DIR, "chunks.json")
# Server URLs (Ollama, vLLM, llama.cpp) have no default: the user sets them
# --llm ollama: Ollama (chat, embeddings) + llama.cpp (reranker)
OLLAMA_LLM_URL = os.environ.get("OLLAMA_LLM_URL", "")
OLLAMA_LLM_MODEL = os.environ.get("OLLAMA_LLM_MODEL", "qwen3:0.6b")
OLLAMA_EMBED_URL = os.environ.get("OLLAMA_EMBED_URL", "")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "BGE-M3")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "chunks")
QDRANT_HYBRID_COLLECTION = os.environ.get(
    "QDRANT_HYBRID_COLLECTION", "chunks_hybrid"
)
RERANK_CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", 50))
# --llm ollama: llama.cpp `llama-server --reranking`
LLAMACPP_RERANK_URL = os.environ.get("LLAMACPP_RERANK_URL", "")
# --llm ollama (default): Ollama + llama.cpp; vllm: OpenAI-compatible vLLM
LLM_BACKENDS = ("vllm", "ollama")
VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")
VLLM_LLM_URL = os.environ.get("VLLM_LLM_URL", "")
VLLM_LLM_MODEL = os.environ.get("VLLM_LLM_MODEL", "Qwen/Qwen3-8B-AWQ")
VLLM_EMBED_URL = os.environ.get("VLLM_EMBED_URL", "")
VLLM_EMBED_MODEL = os.environ.get("VLLM_EMBED_MODEL", "BAAI/bge-m3")
# query-side instruction (e.g. Qwen3-Embedding); empty = raw query
EMBED_QUERY_INSTRUCT = os.environ.get("EMBED_QUERY_INSTRUCT", "")
VLLM_RERANK_URL = os.environ.get("VLLM_RERANK_URL", "")
VLLM_RERANK_MODEL = os.environ.get(
    "VLLM_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"
)


def require_url(name: str, value: str, path: str = "/v1") -> str:
    """Return ``value``, or stop with how to set the ``name`` URL
    (``path``: what the URL ends with, ``/v1`` except for Ollama)."""
    if not value:
        raise ValueError(
            f"{name} is not set: add {name}=http://<host>:<port>{path} "
            f"to .env or export it"
        )
    return value


def llm_backend() -> str:
    """Current backend, read at call time (``CLI --llm`` sets the env)."""
    backend = os.environ.get("LLM_BACKEND", "ollama").lower()
    if backend not in LLM_BACKENDS:
        raise ValueError(
            f"--llm must be one of {LLM_BACKENDS}, got {backend!r}"
        )
    return backend
