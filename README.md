<div align="center">

# RAG — Ask Questions about Your Docs

<img src="assets/demo_motion.gif" alt="RAG motion design" width="800">

**BM25, vector or hybrid search over your files, with optional query rewrite and reranking,
served by vLLM or a local Ollama.**

![Python](https://img.shields.io/badge/python-≥3.10-3776AB?logo=python&logoColor=white)
![vLLM](https://img.shields.io/badge/backend-vLLM%20%7C%20Ollama-000000)
![Retrieval](https://img.shields.io/badge/retrieval-BM25%20%7C%20embeddings%20%7C%20hybrid-orange)
![Qdrant](https://img.shields.io/badge/vector%20DB-Qdrant-DC244C)
![License](https://img.shields.io/github/license/ynsz-66/RAG)

</div>

---

Two ways to use it:

- **As a tool**: clone the repo and use the `make` commands, starting with [Setup](#setup).
- **As a library**: add it to your own `uv` project, see [Use it as a dependency](#use-it-as-a-dependency).

## Setup

### Install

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

### `LLM=ollama` *(default)*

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

### `LLM=vllm`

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

### Other settings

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
  <img src="assets/qdrant-dashboard.png" alt="Qdrant dashboard: graph of the chunks collection" width="800">
</div>

## Usage

```bash
make index    [RAW=path/] [METHOD=hybrid|bm25|embedding] [LLM=ollama|vllm]                      # start Qdrant, chunk + index a folder
make retrieve Q="your question" [K=10] [METHOD=...] [RERANKER=True] [REWRITE=True]             # print the top-K sources
make answer   Q="your question" [K=10] [KEEP=3] [METHOD=...] [RERANKER=True] [REWRITE=True]    # answer from the top KEEP sources
```

Index once (again after changing the corpus or the backend), then query as many times as you want.
Each target wraps `uv run python -m rag <index|retrieve|answer> ...`. Example:

```bash
make index    METHOD=hybrid
make retrieve Q="How do I load a LoRA adapter?" METHOD=hybrid RERANKER=True
make answer   Q="How do I load a LoRA adapter?" METHOD=hybrid RERANKER=True
```

### Use your own data

`RAW` (top of the `Makefile`, default `data/raw/vllm-0.10.1`) is the folder that gets indexed.
To try the RAG on your own documents, change that one line, e.g. `RAW = /path/to/my/docs`, then run `make index`:
`retrieve`, `answer`, `demo` and `search-dataset` all query the index built from `RAW`, so nothing else needs to change.
For a one-off run, pass it on the command line instead: `make index RAW=/path/to/my/docs`.
The evaluation datasets only match the vLLM corpus, so `evaluate` is meaningful only with the default `RAW`.

### Make commands

| Command            | Description                                              |
|--------------------|----------------------------------------------------------|
| `make help` / `make`        | List all targets and their variables                     |
| `make install`     | Install dependencies (`uv sync --extra vllm`)            |
| `make up` / `down` | Start / stop the Qdrant container                        |
| `make index`       | Start Qdrant, index `RAW` with `METHOD`                  |
| `make retrieve`    | Top-`K` chunks for `Q`                                   |
| `make answer`      | LLM answer for `Q`                                       |
| `make demo`        | Interactive question → answer loop (see [Demo](#demo))  |
| `make lint`        | flake8 + mypy                                            |
| `make test`        | pytest, no server needed                                 |
| `make clean`       | Stop Qdrant, remove venv and caches                      |
| `make fclean`      | `clean` + delete the Qdrant storage, BM25 index, chunks  |

## Use it as a dependency

In another [`uv`](https://docs.astral.sh/uv/concepts/projects/dependencies/) project, pin a version tag:

```bash
uv add git+https://github.com/ynsz-66/RAG --tag v0.1.0                # Ollama
uv add git+https://github.com/ynsz-66/RAG --tag v0.1.0 --extra vllm   # + vLLM (openai client)
```

`hybrid` and `embedding` need a Qdrant server (`bm25` doesn't):

```bash
docker run -d -p 127.0.0.1:6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant:v1.20.0
```

They also need an embedding server. Set it in your project's `.env`, here for Ollama (`ollama pull bge-m3`):

```
OLLAMA_EMBED_URL=http://localhost:11434
```

For vLLM, set `LLM_BACKEND=vllm` and the `VLLM_*` variables instead.

```python
import rag

rag.setup_logging(loggers=("rag", "my_app"))   # optional: importing rag never configures logging
rag.index("docs/", method="hybrid")
for source in rag.retrieve("How do I reset my password?", k=5, method="hybrid"):
    print(source.file_path, source.content)
```

- **Configuration**: the variables above, read once when `rag` is imported, from the environment first, then from the
  `.env` found in the current directory or its parents. Set them before the import.
- **Shared Qdrant**: indexing **deletes and rebuilds** its collection. Two projects on the same Qdrant must set different
  `QDRANT_COLLECTION` / `QDRANT_HYBRID_COLLECTION`, or each erases the other's index.
- **Files**: `BM25_INDEX_DIR` and `CHUNKS_DIR` are relative to the current directory: index and query from the same one,
  or set absolute paths.
- The CLI comes with it: `uv run python -m rag index docs/ --method bm25`.

## How it works

```
                                    ┌─ bm25 ──────▶ BM25 index (files on disk)
 docs folder ──▶ chunking ──▶ index ┤
                                    ├─ embedding ─▶ embeddings ──▶ Qdrant
                                    └─ hybrid ────▶ embeddings + BM25 text index ──▶ Qdrant

 question ──▶ [rewrite] ──▶ same method ──▶ candidates ──▶ [rerank] ──▶ top-k chunks ──▶ LLM ──▶ answer
```

- `bm25`: ranks chunks by shared keywords, exact on names and flags (`--max-model-len`).
- `embedding`: ranks chunks by meaning, with BGE-M3 vectors stored in Qdrant.
- `hybrid` *(default)*: runs both searches in Qdrant and fuses the two rankings with RRF (Reciprocal Rank Fusion).
- `RERANKER=True`: a cross-encoder (`bge-reranker-v2-m3`) re-scores `RERANK_CANDIDATES` candidates and keeps the top-k.
- `REWRITE=True` *(experimental)*: an LLM rewrites the question (keywords for BM25, a clear sentence for embeddings); the original is kept.

Files: `.md` (by headings), `.py` (by AST), `.pdf` (by page), `.txt` (by lines).
The answer is written in the question's language, **only** from the sources.

## Demo

`make demo` is an interactive question → answer loop for live presentations: ASCII banner,
a spinner while searching, the answer streamed as Markdown, then the source files used.
Each question is **independent**: no history is ever sent to the model, it is not a chatbot.

### Before the first demo

Run these once, in order. Without an index, the demo stops and prints the missing steps.

```bash
make install                      # dependencies
cp .env.example .env              # then set OLLAMA_LLM_URL and OLLAMA_EMBED_URL (see Install)
ollama serve                      # in another terminal, unless Ollama already runs
ollama pull qwen3:0.6b            # chat model
ollama pull bge-m3                # embeddings (embedding / hybrid only)
make up                           # Qdrant (embedding / hybrid only)
make fetch-vllm                   # the vLLM v0.10.1 docs = the corpus the demo answers from
make index METHOD=hybrid LLM=ollama
```

### Run it

```bash
make demo METHOD=hybrid LLM=ollama [RERANKER=True] [REWRITE=True] [K=10] [KEEP=3] [VERBOSE=True]
```

- Type a question and press Enter. `↑` / `↓` recall previous questions, `←` / `→` edit the line.
- `Ctrl+C` stops the current answer; `/quit`, `exit` or `Ctrl+D` leaves.
- `VERBOSE=True` shows the debug logs (rewrite, retrieval timings); keep it off in front of an audience.

### Avoiding errors

| Symptom | Fix |
|---------|-----|
| `Not ready` panel at startup | No index for this `METHOD` (or Qdrant down): run the steps above |
| Red `✗ ConnectError` or `Ollama unreachable` after a question | Ollama isn't running: `ollama serve` |
| Red error naming a model | Chat model not pulled: `ollama pull <model>` |
| Red `404` error on `/api/embed` | Embedding model not pulled: `ollama pull bge-m3` |
| `No sources found` | Nothing matched: rephrase, or try `METHOD=hybrid` |

Use the **same `METHOD` and `LLM`** for `make index` and `make demo`, and re-run `make index` after
switching backend: vectors from Ollama and vLLM aren't interchangeable.

## Evaluation

`evaluate` only measures **retrieval quality** (Recall@k of `retrieve`), not the answers.
The datasets in `datasets_public/` are used **only** for it: questions about
[vLLM](https://github.com/vllm-project/vllm) v0.10.1 (docs and code), each with its ground-truth sources
(file path + character range). `AnsweredQuestions_edited/` holds the same questions reworded to be vague, to test `REWRITE=True`
(docs: 100 questions, code: only 3).

```bash
make fetch-vllm        # the exact corpus the ground truth points to (data/raw/vllm-0.10.1/)
make index             # RAW defaults to it; METHOD=bm25 needs no embedding server

DS=datasets_public/public/AnsweredQuestions/dataset_docs_public.json
make search-dataset DATASET_PATH=$DS SAVE_DIRECTORY=results/search                           # top-K sources per question
make evaluate STUDENT_ANSWER_PATH=results/search/dataset_docs_public.json DATASET_PATH=$DS   # Recall@1/3/5/K
```

`search-dataset` accepts the same `METHOD`, `LLM`, `K`, `RERANKER`, `REWRITE` as `retrieve`; use one `SAVE_DIRECTORY`
per configuration (outputs keep the input's file name). Only `AnsweredQuestions[_edited]/` work with `evaluate`.
A ground-truth source is **found** when a retrieved chunk of the same file overlaps at least 5 % of it;
Recall@k is the share found in the top-k, averaged over the questions.
`make answer-dataset STUDENT_SEARCH_RESULTS_PATH=... SAVE_DIRECTORY=...` can also add an LLM answer per question (not scored).

Recall on the vLLM corpus (docs: 100 questions, code: 99):

| Mode | docs @1 | docs @10 | code @1 | code @10 |
|------|---------|----------|---------|----------|
| BM25              | 0.58 | 0.87 | 0.38 | 0.64 |
| Hybrid            | 0.63 | 0.91 | 0.47 | 0.82 |
| Hybrid + reranker | **0.79** | 0.91 | **0.54** | **0.90** |

Hybrid measured with `LLM=vllm`, `Qwen/Qwen3-Embedding-0.6B` and `BAAI/bge-reranker-v2-m3` (50 candidates); other models give other scores.

`REWRITE=True` is **experimental** and does not work perfectly yet.

## Stack

[`bm25s`](https://github.com/xhluca/bm25s) · [Qdrant](https://qdrant.tech) · [vLLM](https://docs.vllm.ai) (`openai` client) ·
Ollama (`ollama` client for chat, `httpx` for embeddings) · llama.cpp (`httpx`) · `pydantic` · `pypdf` · `fire` · `python-dotenv`

## License

See [LICENSE](LICENSE).
