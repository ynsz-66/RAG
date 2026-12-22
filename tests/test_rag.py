"""Tests that need no server: chunking, recall, BM25, config, public API."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from rag.chunking import create_chunk
from rag.recall import recall_at
from rag.validators import (
    MinimalSearchResults, MinimalSource, StudentSearchResults,
)

REPO = Path(__file__).parent.parent
DOCS = {
    "cats.md": "# Cats\n\nCats purr when they are happy.\n\n"
               "# Food\n\nCats eat tuna.\n",
    "engine.py": "def start_engine(speed):\n    return speed * 2\n\n\n"
                 "class Gearbox:\n    def shift(self):\n        return 1\n",
    "notes.txt": "The harbour opens at dawn.\n",
    "ignored.csv": "purr,purr\n",
}


@pytest.fixture
def host(tmp_path: Path) -> Path:
    """A host project: its own folder, with a small corpus in docs/."""
    (tmp_path / "docs").mkdir()
    for name, text in DOCS.items():
        (tmp_path / "docs" / name).write_text(text)
    return tmp_path


def run(
    cwd: Path, *args: str, **env: str
) -> "subprocess.CompletedProcess[str]":
    """Run Python in ``cwd``: rag reads its configuration at import."""
    keep = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
    return subprocess.run(
        [sys.executable, *args], cwd=cwd, text=True, capture_output=True,
        env={**keep, "PYTHONPATH": str(REPO), **env},
    )


def test_chunks_match_their_offsets(host: Path) -> None:
    chunks = create_chunk(str(host / "docs"), max_chunk_size=60)
    assert {Path(c.file_path).name for c in chunks} == {
        "cats.md", "engine.py", "notes.txt"
    }
    for c in chunks:
        text = DOCS[Path(c.file_path).name]
        body = text[c.first_character_index:c.last_character_index]
        assert body and c.content.endswith(body)  # .py: after a header


def test_recall() -> None:
    def source(path: str, start: int, end: int) -> MinimalSource:
        return MinimalSource(file_path=path, first_character_index=start,
                             last_character_index=end)

    student = StudentSearchResults(k=2, search_results=[MinimalSearchResults(
        question_id="q", question_str="?",
        retrieved_sources=[source("b.md", 0, 100), source("a.md", 95, 200)],
    )])
    truth = {"q": [source("a.md", 0, 100)]}
    assert recall_at(truth, student, 1) == 0.0
    assert recall_at(truth, student, 2) == 1.0  # 5% overlap is enough
    truth = {"q": [source("a.md", 0, 99)]}
    assert recall_at(truth, student, 2) == 0.0


def test_bm25_end_to_end(host: Path) -> None:
    result = run(host, "-c", (
        "import rag\n"
        "assert rag.index('docs', method='bm25')\n"
        "top = rag.retrieve('happy cats purr', k=1, method='bm25')\n"
        "print(top[0].file_path)"
    ))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == os.path.join("docs", "cats.md")
    assert (host / "data/processed/bm25_index").is_dir()


def test_import_has_no_side_effect(host: Path) -> None:
    result = run(host, "-c", (
        "import logging, sys, rag\n"
        "assert all(hasattr(rag, name) for name in rag.__all__)\n"
        "assert not logging.getLogger().handlers\n"
        "assert 'openai' not in sys.modules"
    ))
    assert result.returncode == 0, result.stderr


def test_host_env_file_and_priority(host: Path) -> None:
    (host / ".env").write_text("QDRANT_COLLECTION=host\nCORPUS=file\n")
    result = run(host, "-c", (
        "from rag import var\n"
        "print(var.QDRANT_COLLECTION, var.CORPUS)"
    ), CORPUS="exported")
    assert result.stdout.split() == ["host", "exported"], result.stderr


@pytest.mark.parametrize("corpus, expected", [
    ("", "a user question into"),
    ("my recipes", "a user question about my recipes into"),
    ("vllm", "a user question about vLLM (an LLM inference engine)"),
])
def test_rewrite_prompt_follows_corpus(
    host: Path, corpus: str, expected: str
) -> None:
    result = run(
        host, "-c", "from rag import var; print(var.REWRITE_KEYWORDS_SYSTEM)",
        CORPUS=corpus,
    )
    assert expected in result.stdout, result.stderr
    assert ("vLLM" in result.stdout) == (corpus == "vllm")


@pytest.mark.parametrize("args", [
    ("retrieve", "cats", "--method", "bm25"),  # no index yet
    ("evaluate", "missing.json", "missing.json"),
    ("demo", "--method", "bm25"),
])
def test_cli_failure_exits_non_zero(host: Path, args: tuple[str, ...]) -> None:
    assert run(host, "-m", "rag", *args).returncode == 1


def test_index_stops_before_embedding_if_qdrant_is_down(host: Path) -> None:
    result = run(
        host, "-m", "rag", "index", "docs", QDRANT_URL="http://127.0.0.1:9",
        OLLAMA_EMBED_URL="http://127.0.0.1:9",
    )
    assert result.returncode == 1
    assert "method hybrid" in result.stderr
    assert "Qdrant unreachable" in result.stderr
    assert "Create chunks" not in result.stderr
