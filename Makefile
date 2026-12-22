-include .env

PYTHON      = python3
ENV         = .venv/
VLLM_VERSION = 0.10.1
VLLM_DIR     = data/raw/vllm-$(VLLM_VERSION)
RAW          = $(VLLM_DIR)
MAX_CHUNK_SIZE  = 2000
# Corpus description for the rewrite prompts ("vllm": evaluation prompts)
CORPUS ?= $(if $(filter $(VLLM_DIR),$(RAW)),vllm)
export CORPUS

# Same defaults as rag/var.py, for fclean
BM25_INDEX_DIR ?= data/processed/bm25_index/
CHUNKS_DIR     ?= data/processed/chunks/

QDRANT_STORAGE  = qdrant_storage/

METHOD   = hybrid
LLM      = $(or $(LLM_BACKEND),ollama)
RERANKER = False
REWRITE  = False
VERBOSE  = False
K        = 10
KEEP     = 3
Q        =

DATASET_PATH                =
SAVE_DIRECTORY              =
STUDENT_SEARCH_RESULTS_PATH =
STUDENT_ANSWER_PATH         =

define require
@test -n "$($(1))" || { printf "$(RED)Missing $(1)=... (make $(MAKECMDGOALS) $(1)=path)$(RESET)\n"; exit 1; }
endef

# Server URLs have no default (see .env): check the ones a target will call.
# $(1): parts the target always uses; $(2): parts it uses only when
# REWRITE (llm), METHOD=embedding|hybrid (embed) or RERANKER (rerank) ask.
ON = $(filter True true 1,$(1))
URL_vllm_llm      = VLLM_LLM_URL
URL_vllm_embed    = VLLM_EMBED_URL
URL_vllm_rerank   = VLLM_RERANK_URL
URL_ollama_llm    = OLLAMA_LLM_URL
URL_ollama_embed  = OLLAMA_EMBED_URL
URL_ollama_rerank = LLAMACPP_RERANK_URL
parts = $(1) $(filter $(2),$(if $(call ON,$(REWRITE)),llm) \
	$(if $(filter embedding hybrid,$(METHOD)),embed) \
	$(if $(call ON,$(RERANKER)),rerank))
missing_urls = $(strip $(foreach v,$(sort $(foreach p,$(call parts,$(1),$(2)),\
	$(URL_$(LLM)_$(p)))),$(if $($(v)),,$(v))))

define require_urls
@test -z "$(call missing_urls,$(1),$(2))" || { printf "$(RED)Missing server URL(s) for LLM=$(LLM): $(call missing_urls,$(1),$(2))\n  set in .env or run: make $(MAKECMDGOALS) $(firstword $(call missing_urls,$(1),$(2)))=http://<host>:<port>$(if $(filter OLLAMA_%,$(firstword $(call missing_urls,$(1),$(2)))),,/v1)$(RESET)\n"; exit 1; }
endef

GREEN   = \033[0;32m
CYAN    = \033[0;36m
YELLOW  = \033[0;33m
RED     = \033[0;31m
BOLD    = \033[1m
RESET   = \033[0m

.PHONY: all help install lint test fetch-vllm \
	up down clean fclean re \
	index retrieve answer demo check-q \
	search-dataset answer-dataset evaluate

all: help

help:
	@printf "$(BOLD)RAG$(RESET) — available targets\n\n"
	@printf "$(BOLD)Setup$(RESET)\n"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "install"  "Install dependencies via uv"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "fetch-vllm" "Download vLLM v$(VLLM_VERSION) sources into $(VLLM_DIR)"
	@printf "\n$(BOLD)Services$(RESET)\n"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "up"       "Start the Qdrant container"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "down"     "Stop the Qdrant container"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "clean"    "down + remove venv and caches"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "fclean"   "clean + delete Qdrant storage, BM25 index, chunks"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "re"       "clean + up"
	@printf "\n$(BOLD)Pipeline$(RESET)\n"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "index"    "Start Qdrant + index RAW with METHOD"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "retrieve" "Top-K chunks for Q=\"...\""
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "answer"   "LLM answer for Q=\"...\""
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "demo"     "Interactive question -> answer loop"
	@printf "\n$(BOLD)Evaluation$(RESET)\n"
	@printf "  $(CYAN)%-16s$(RESET) %s\n" "search-dataset" "Top-K sources per question: DATASET_PATH -> SAVE_DIRECTORY"
	@printf "  $(CYAN)%-16s$(RESET) %s\n" "answer-dataset" "LLM answers: STUDENT_SEARCH_RESULTS_PATH -> SAVE_DIRECTORY"
	@printf "  $(CYAN)%-16s$(RESET) %s\n" "evaluate"       "Recall@1/3/5/K of STUDENT_ANSWER_PATH vs DATASET_PATH"
	@printf "\n$(BOLD)Lint$(RESET)\n"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "lint"        "flake8 + mypy (standard rules)"
	@printf "  $(CYAN)%-12s$(RESET) %s\n" "test"        "pytest, no server needed"
	@printf "\n$(BOLD)Overridable variables$(RESET)\n"
	@printf "  $(YELLOW)%-16s$(RESET) %s\n" "RAW"            "$(RAW)"
	@printf "  $(YELLOW)%-16s$(RESET) %s\n" "METHOD"         "$(METHOD)"
	@printf "  $(YELLOW)%-16s$(RESET) %s\n" "LLM"            "$(LLM) (vllm | ollama)"
	@printf "  $(YELLOW)%-16s$(RESET) %s\n" "K"              "$(K)"
	@printf "  $(YELLOW)%-16s$(RESET) %s\n" "RERANKER"       "$(RERANKER)"
	@printf "  $(YELLOW)%-16s$(RESET) %s\n" "REWRITE"        "$(REWRITE)"
	@printf "  $(YELLOW)%-16s$(RESET) %s\n" "KEEP"           "$(KEEP)"
	@printf "  $(YELLOW)%-16s$(RESET) %s\n" "MAX_CHUNK_SIZE" "$(MAX_CHUNK_SIZE)"
	@printf "  $(YELLOW)%-16s$(RESET) %s\n" "VERBOSE"        "$(VERBOSE) (True: debug logs + HTTP requests)"
	@printf "\n$(BOLD)Example$(RESET)\n"
	@printf "  make answer Q=\"what is BM25?\" K=5\n"

install:
	@uv sync --extra vllm

# Evaluation corpus: the datasets reference files under data/raw/vllm-0.10.1/
fetch-vllm:
	@if [ -d $(VLLM_DIR) ]; then \
		printf "$(GREEN)$(VLLM_DIR) already present$(RESET)\n"; \
	else \
		mkdir -p data/raw && \
		curl -fsSL https://github.com/vllm-project/vllm/archive/refs/tags/v$(VLLM_VERSION).tar.gz \
			| tar -xz -C data/raw && \
		printf "$(GREEN)vLLM v$(VLLM_VERSION) extracted to $(VLLM_DIR)$(RESET)\n"; \
	fi


up:
	@docker compose up -d

down:
	@docker compose down

clean: down
	@echo "$(GREEN)Cleaning temporary files and caches...$(RESET)"
	@rm -rf ${ENV}
	@rm -rf .uv_cache
	@rm -rf .hf_cache
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@find . -type f -name "*.pyo" -delete 2>/dev/null || true
	@find . -type f -name "*.pyd" -delete 2>/dev/null || true
	@find . -type f -name ".coverage" -delete 2>/dev/null || true
	@echo "$(GREEN)Clean complete!$(RESET)"

fclean: clean
	@rm -rf $(QDRANT_STORAGE)
	@rm -rf ${CHUNKS_DIR}
	@rm -rf ${BM25_INDEX_DIR}
	@printf "$(GREEN)Qdrant storage, BM25 index and chunks removed.$(RESET)\n"

re: clean up

check-q:
	@test -n "$(Q)" || { printf "$(RED)Usage: make $(MAKECMDGOALS) Q=\"your question\"$(RESET)\n"; exit 1; }

index: up
	$(call require_urls,,embed)
	@uv run $(PYTHON) -m rag index $(RAW) --max-chunk-size $(MAX_CHUNK_SIZE) --method $(METHOD) --llm $(LLM) --verbose $(VERBOSE)

retrieve: check-q
	$(call require_urls,,llm embed rerank)
	@uv run $(PYTHON) -m rag retrieve "$(Q)" -k $(K) --method $(METHOD) --reranker $(RERANKER) --rewrite $(REWRITE) --llm $(LLM) --verbose $(VERBOSE)

answer: check-q
	$(call require_urls,llm,embed rerank)
	@uv run $(PYTHON) -m rag answer "$(Q)" -k $(K) --keep $(KEEP) --method $(METHOD) --reranker $(RERANKER) --rewrite $(REWRITE) --llm $(LLM) --verbose $(VERBOSE)

demo:
	$(call require_urls,llm,embed rerank)
	@uv run $(PYTHON) -m rag demo -k $(K) --keep $(KEEP) --method $(METHOD) --reranker $(RERANKER) --rewrite $(REWRITE) --llm $(LLM) --verbose $(VERBOSE)

search-dataset:
	$(call require,DATASET_PATH)
	$(call require,SAVE_DIRECTORY)
	$(call require_urls,,llm embed rerank)
	@uv run $(PYTHON) -m rag search_dataset $(DATASET_PATH) $(SAVE_DIRECTORY) --k $(K) --method $(METHOD) --reranker $(RERANKER) --rewrite $(REWRITE) --llm $(LLM) --verbose $(VERBOSE)

answer-dataset:
	$(call require,STUDENT_SEARCH_RESULTS_PATH)
	$(call require,SAVE_DIRECTORY)
	$(call require_urls,llm,)
	@uv run $(PYTHON) -m rag answer_dataset $(STUDENT_SEARCH_RESULTS_PATH) $(SAVE_DIRECTORY) --keep $(KEEP) --llm $(LLM) --verbose $(VERBOSE)

evaluate:
	$(call require,STUDENT_ANSWER_PATH)
	$(call require,DATASET_PATH)
	@uv run $(PYTHON) -m rag evaluate $(STUDENT_ANSWER_PATH) $(DATASET_PATH) --k $(K)


test:
	@uv run pytest tests

lint:
	@echo "$(GREEN)Running linters...$(RESET)"
	@uv run flake8 --exclude=$(ENV),data/ .
	@uv run mypy . --exclude '$(ENV)|data/' \
		--warn-return-any --ignore-missing-imports \
		--disallow-untyped-defs --check-untyped-defs
	@echo "$(GREEN)Lint complete!$(RESET)"
