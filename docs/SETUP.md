Setup installs the project and connects it to the servers it uses. Do it once, before indexing.

The project itself runs no model: it sends requests to servers that you start.

| Server        | Role                                    | Needed for                               |
|---------------|-----------------------------------------|------------------------------------------|
| Qdrant        | stores and searches the vectors         | `METHOD=embedding` or `hybrid` (default) |
| Embeddings    | turns text into vectors                 | `METHOD=embedding` or `hybrid` (default) |
| Chat model    | writes the answer, rewrites the question | `make answer`, `make demo`, `REWRITE=True` |
| Reranker      | re-scores the results                   | `RERANKER=True`                          |

- **Smallest setup:** searching with `METHOD=bm25` needs no server at all. `make index` always starts Qdrant, so to index without Docker, run `uv run python -m rag index <folder> --method bm25`.
- **Two backends:** `LLM=ollama` (default) is the simplest on one machine. `LLM=vllm` needs a GPU, with one server per model.

# Install

Requirements: Python ≥ 3.10, [`uv`](https://docs.astral.sh/uv/), [Docker](https://docs.docker.com/get-docker/)
(Qdrant, for `embedding` / `hybrid`), and a backend: [Ollama](https://ollama.com) or [vLLM](https://docs.vllm.ai).

```bash
git clone https://github.com/ynsz-66/RAG.git rag && cd rag
make install       # uv sync --extra vllm
cp .env.example .env
make up            # Qdrant container (make down to stop it)
```

Then set the server URLs in `.env`: they are empty in `.env.example`. With Ollama on the same machine:

```
OLLAMA_LLM_URL=http://localhost:11434
OLLAMA_EMBED_URL=http://localhost:11434
```

# `LLM=ollama` *(default)*

```bash
ollama serve                 # in another terminal, unless Ollama already runs
ollama pull qwen3:0.6b       # chat model (answer, rewrite)
ollama pull bge-m3           # embedding model
```

The reranker is optional (`RERANKER=True`). It runs on a [llama.cpp](https://github.com/ggml-org/llama.cpp) server, whose URL goes in `LLAMACPP_RERANK_URL`
(e.g. `llama-server -hf gpustack/bge-reranker-v2-m3-GGUF:Q8_0 --reranking -ngl 99 -c 8192 -np 4 -b 2048 -ub 2048 --port 8002`).

The models above are only defaults: set any model you have pulled in the variables below.

| Variable                 | Default                   | Used for                        |
|--------------------------|---------------------------|---------------------------------|
| `OLLAMA_LLM_URL`         | *(required)*              | chat (answer, rewrite), **without** `/v1` (e.g. `http://localhost:11434`) |
| `OLLAMA_LLM_MODEL`       | `qwen3:0.6b`              | chat model                      |
| `OLLAMA_REWRITE_MODEL`   | `OLLAMA_LLM_MODEL`        | chat model for the rewrite only |
| `OLLAMA_EMBED_URL`       | *(required)*              | embeddings, **without** `/v1` (e.g. `http://localhost:11434`) |
| `OLLAMA_EMBED_MODEL`     | `BGE-M3`                  | embedding model                 |
| `LLAMACPP_RERANK_URL`    | *(required with `RERANKER=True`)* | reranker: `llama-server --reranking` at this URL, **with** `/v1` (e.g. `http://localhost:8002/v1`) |

# `LLM=vllm`

One server per model, on any GPU machine; `vllm serve` downloads the model on first start:

```bash
vllm serve Qwen/Qwen3-8B-AWQ       --port 8000 --api-key <key> \
           --default-chat-template-kwargs '{"enable_thinking": false}'   # chat
vllm serve BAAI/bge-m3             --port 8001 --api-key <key> --runner pooling   # embeddings
vllm serve BAAI/bge-reranker-v2-m3 --port 8002 --api-key <key> --runner pooling   # reranker
```

These models are only defaults: serve any model vLLM supports, then set the same name in `VLLM_*_MODEL`
(it must match the name given to `vllm serve`).

| Variable            | Default                    | Used for                    |
|---------------------|----------------------------|-----------------------------|
| `VLLM_API_KEY`      | `EMPTY`                    | same value as `--api-key`; if you have none, generate it with `openssl rand -hex 32` |
| `VLLM_LLM_URL`      | *(required)*               | chat, **with** `/v1` (e.g. `http://localhost:8000/v1`) |
| `VLLM_LLM_MODEL`    | `Qwen/Qwen3-8B-AWQ`        | chat model                  |
| `VLLM_EMBED_URL`    | *(required)*               | embeddings, **with** `/v1` (e.g. `http://localhost:8001/v1`) |
| `VLLM_EMBED_MODEL`  | `BAAI/bge-m3`              | embedding model             |
| `VLLM_RERANK_URL`   | *(required with `RERANKER=True`)* | reranker, **with** `/v1` (e.g. `http://localhost:8002/v1`) |
| `VLLM_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3`  | reranker model              |

The server URLs have no default: set them in `.env` (`make` and the CLI stop with an explicit message if one the command needs is missing). Use the machine's address instead of `localhost` if the servers run elsewhere, and always set `--api-key` if they are reachable from the internet.

Changing the embedding model changes the vectors: re-run `make index` for `embedding` / `hybrid`.

If the embedding model expects an instruction on queries (e.g. `Qwen/Qwen3-Embedding-0.6B`), set `EMBED_QUERY_INSTRUCT` in `.env` (the variable is already in `.env.example`); leave it empty otherwise. Example:

```
EMBED_QUERY_INSTRUCT="Given a question about the vLLM codebase or docs, retrieve the code or documentation passages that answer it"
```

# Other settings

| Variable                   | Default                 | Description                                              |
|----------------------------|-------------------------|----------------------------------------------------------|
| `LLM_BACKEND`              | `ollama`                | Default backend, `ollama` or `vllm`; `LLM=` (make) and `--llm` (CLI) override it |
| `BM25_STEMMER_LANG`        | `english`               | Majority language of the corpus (any Snowball language); re-index after changing it |
| `QDRANT_URL`               | `http://localhost:6333` | Qdrant server                                            |
| `QDRANT_COLLECTION`        | `chunks`                | Collection of the `embedding` method                     |
| `QDRANT_HYBRID_COLLECTION` | `chunks_hybrid`         | Collection of the `hybrid` method                        |
| `RERANK_CANDIDATES`        | `50`                    | Candidates fetched before reranking                      |
| `CORPUS`                   | *(empty)*               | What the files are about, for the `REWRITE=True` prompts (e.g. `my cooking recipes`); `vllm` = prompts tuned for the evaluation corpus, set by `make` when `RAW` is the vLLM corpus |
| `BM25_INDEX_DIR`           | `data/processed/bm25_index/` | BM25 index, relative to the **current directory** |
| `CHUNKS_DIR`               | `data/processed/chunks/` | Chunks of the `bm25` method, relative to the **current directory** |
| `EMBED_QUERY_INSTRUCT`     | *(empty)*               | Query instruction for instruction-tuned embedders (e.g. Qwen3-Embedding) |

The Qdrant dashboard is at <http://localhost:6333/dashboard> (data in `qdrant_storage/`, deleted by `make fclean`):

<div align="center">
  <img src="../assets/qdrant-dashboard.png" alt="Qdrant dashboard: graph of the chunks collection" width="800">
</div>
