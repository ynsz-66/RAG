import fire  # type: ignore
from fire.decorators import SetParseFns  # type: ignore

import time
from rag.openai_llm import get_llm
import json
import logging
import os
import sys
from functools import partial
from typing import List

from rag.retrievers import get_retriever, index
from rag.retrievers.bm25.retrieve import load_index, query_index
from rich.console import Console

from rag.demo import Retriever, index_ready, not_ready, run_demo
from rag.logger import setup_logging
from rag.var import MAX_TOKENS, SYSTEM, answer_prompt, llm_backend
from rag.validators import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from rag.recall import recall_at

log = logging.getLogger("rag")


def parse_bool(value: str) -> bool:
    """Fire only knows ``True``/``False``: ``false`` would be a truthy str."""
    if value.lower() in ("true", "1"):
        return True
    if value.lower() in ("false", "0"):
        return False
    raise ValueError(f"expected True or False, got {value!r}")


@SetParseFns(verbose=parse_bool)
class CLI:
    """Local RAG: index a corpus, retrieve sources, answer questions.

    --method: hybrid (default) | bm25 | embedding
    --llm: ollama (default, env LLM_BACKEND) | vllm — backend for the
        answer LLM, the embeddings and the reranker
    --verbose: show debug logs (embedding, reranker, timings)
    """

    def __init__(self, llm: str | None = None, verbose: bool = False) -> None:
        if llm is not None:
            os.environ["LLM_BACKEND"] = str(llm)
        setup_logging(verbose)
        log.debug(f"backend: {llm_backend()}")

    @SetParseFns(full=parse_bool)
    def index(
        self,
        raw_path: str,
        max_chunk_size: int = 2000,
        method: str = "hybrid",
        full: bool = False,
    ) -> None:
        """Index a corpus: embed only what changed, or all with --full."""
        chunks = index(raw_path, max_chunk_size, method, full)
        print(f"{len(chunks)} chunks indexed from {raw_path}")

    # query=str: Fire would read "cats, dogs" as a tuple
    @SetParseFns(query=str, reranker=parse_bool)
    def retrieve(
        self,
        query: str,
        k: int = 10,
        method: str = "hybrid",
        reranker: bool = False,
    ) -> None:
        """Print the top-k sources for a query."""
        sources = get_retriever(method)(query, k, reranker)
        for i, source in enumerate(sources, 1):
            print(f"--- [{i}] {source.file_path}\n{source.content}\n")

    @SetParseFns(query=str, reranker=parse_bool)
    def answer(
        self, query: str,
        k: int = 10,
        keep: int = 3,
        method: str = "hybrid",
        reranker: bool = False,
    ) -> None:
        """Stream an LLM answer from the top sources."""
        sources = get_retriever(method)(query, k, reranker)[:keep]
        prompt = answer_prompt(query, [s.content for s in sources])
        llm = get_llm()
        log.debug(f"answer: calling {llm.model} on {llm.host}, "
                  f"{len(prompt)} chars prompt from "
                  f"{[s.file_path for s in sources]}")
        for delta in llm.chat_stream(SYSTEM, prompt, MAX_TOKENS):
            print(delta, end="", flush=True)
            time.sleep(0.01)
        print()

    @SetParseFns(reranker=parse_bool)
    def demo(
        self,
        k: int = 10,
        keep: int = 3,
        method: str = "hybrid",
        reranker: bool = False,
    ) -> None:
        """Interactive question → answer loop (no chat history)."""
        if not index_ready(method):
            not_ready(Console(), method)
            sys.exit(1)
        run_demo(loaded_retriever(method), method, k, keep, reranker)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
        keep: int = 3,
    ) -> None:
        """Generate answers from pre-computed search results.

        Args:
            student_search_results_path: Path to a ``StudentSearchResults``
                JSON file produced by ``search_dataset``.
            save_directory: Directory in which the enriched results will
                be written.
            keep: Number of top sources passed to the LLM as context.
        """
        try:
            with open(student_search_results_path) as f:
                searched = StudentSearchResults(**json.load(f))
        except FileNotFoundError:
            raise FileNotFoundError(
                f"{student_search_results_path} not found: "
                "run `search_dataset` first."
            )
        llm = get_llm()
        answers: List[MinimalAnswer] = []
        for i, res in enumerate(searched.search_results, 1):
            print(f"[{i}/{len(searched.search_results)}] {res.question_str}")
            prompt = answer_prompt(
                res.question_str,
                [s.content for s in res.retrieved_sources[:keep]],
            )
            answers.append(MinimalAnswer(
                **res.model_dump(),
                answer=llm.chat(SYSTEM, prompt, MAX_TOKENS),
            ))
        save_json(
            StudentSearchResultsAndAnswer(
                search_results=answers, k=searched.k
            ).model_dump_json(indent=2),
            save_directory,
            student_search_results_path,
        )

    @SetParseFns(reranker=parse_bool)
    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 10,
        method: str = "hybrid",
        reranker: bool = False,
    ) -> None:
        """Batch-search a dataset of questions.

        Args:
            dataset_path: Path to the input JSON dataset.
            save_directory: Directory in which results will be written.
            k: Number of results to retrieve per question.
            method: Retrieval method (bm25 | embedding | hybrid).
            reranker: Rerank candidates with the cross-encoder.
        """
        with open(dataset_path) as f:
            dataset = RagDataset(**json.load(f))
        retrieve = loaded_retriever(method)
        results: List[MinimalSearchResults] = []
        total = len(dataset.rag_questions)
        for i, q in enumerate(dataset.rag_questions, 1):
            print(f"[{i}/{total}] {q.question}")
            results.append(MinimalSearchResults(
                question_id=q.question_id,
                question_str=q.question,
                retrieved_sources=retrieve(q.question, k, reranker),
            ))
            print("-----------")
        save_json(
            StudentSearchResults(
                search_results=results, k=k
            ).model_dump_json(indent=2),
            save_directory,
            dataset_path,
        )

    def evaluate(
        self,
        student_answer_path: str, dataset_path: str, k: int = 10,
    ) -> None:
        """Compute Recall@1, @3, @5, @k against the ground truth."""
        try:
            with open(student_answer_path) as f:
                student = StudentSearchResults(**json.load(f))
        except Exception as e:
            raise ValueError(f"Student data is not valid: {e}") from e
        with open(dataset_path) as f:
            truth = RagDataset(**json.load(f))

        gt: dict[str, List[MinimalSource]] = {
            q.question_id: q.sources
            for q in truth.rag_questions
            if isinstance(q, AnsweredQuestion)
        }

        print(f"Questions evaluated: {len(student.search_results)}")
        for c in (1, 3, 5, k):
            print(f"Recall@{c}: {recall_at(gt, student, c):.3f}")
        print()


def loaded_retriever(method: str) -> Retriever:
    """Retriever for ``method``; bm25 loads its index once, up front."""
    if method == "bm25":
        return partial(query_index, *load_index())
    return get_retriever(method)


def save_json(data: str, save_directory: str, input_path: str) -> None:
    """Write ``data`` to ``save_directory`` under the input file's name."""
    os.makedirs(save_directory, exist_ok=True)
    path = os.path.join(save_directory, os.path.basename(input_path))
    with open(path, "w") as f:
        f.write(data)
    print(f"Saved to {path}")


def main() -> None:
    fire.Fire(CLI)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt as e:
        print(f"Goodbye! (KeyboardInterrupt: {e})")
        sys.exit(130)
    except Exception as e:
        print(f"Error: ({e.__class__.__name__}) {e}", file=sys.stderr)
        sys.exit(1)
