"""Tests that need no server: chunking, recall, BM25, config, public API."""

import os
import subprocess
import sys
from pathlib import Path

import fire  # type: ignore
import pytest

import rag.__main__ as cli
from rag.chunking import create_chunk
from rag.recall import recall_at
from rag.validators import (
    Chunk, MinimalSearchResults, MinimalSource, StudentSearchResults,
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


def test_chunks_match_their_offsets(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(host)  # short paths: they count in the chunk size
    chunks = create_chunk("docs", max_chunk_size=60)
    assert {Path(c.file_path).name for c in chunks} == {
        "cats.md", "engine.py", "notes.txt"
    }
    for c in chunks:
        text = DOCS[Path(c.file_path).name]
        body = text[c.first_character_index:c.last_character_index]
        assert body and c.content.endswith(body)  # .py: after a header


def chunk_file(folder: Path, name: str, text: str, size: int) -> list[Chunk]:
    """Chunk one file; every chunk must match its offsets in the source."""
    (folder / name).write_text(text)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        chunks = create_chunk(".", max_chunk_size=size)
    for c in chunks:
        body = text[c.first_character_index:c.last_character_index]
        assert body.strip() and c.content.endswith(body)
        assert len(c.content) <= size
        assert c.type == Path(name).suffix
    return chunks


def test_markdown_ignores_headings_in_code_blocks(tmp_path: Path) -> None:
    text = ("intro\n# A\n````bash\n# comment\n```\n# again\n````\n"
            "## B\nend\n")
    chunks = chunk_file(tmp_path, "a.md", text, 200)
    assert [c.content.split("\n\n")[0] for c in chunks] == [
        "# File: a.md",
        "# File: a.md\n# Section: A",
        "# File: a.md\n# Section: A > B",
    ]


def test_markdown_header_lists_parent_titles(tmp_path: Path) -> None:
    text = ("# Setup\n## Env ##\n#### API key\n" + "word\n" * 40 +
            "## Run\n# FAQ\n")
    chunks = chunk_file(tmp_path, "a.md", text, 120)
    sections = [c.content.split("\n")[1] for c in chunks]
    assert list(dict.fromkeys(sections)) == [
        "# Section: Setup",
        "# Section: Setup > Env",
        "# Section: Setup > Env > API key",
        "# Section: Setup > Run",
        "# Section: FAQ",
    ]
    assert sections.count("# Section: Setup > Env > API key") > 1


def test_markdown_keeps_oversized_paragraphs(tmp_path: Path) -> None:
    text = "# A\n\n" + "word " * 50 + "\n\nend\n"
    chunks = chunk_file(tmp_path, "a.md", text, 60)
    header = "# File: a.md\n# Section: A\n\n"
    assert "".join(c.content[len(header):] for c in chunks) == text


def test_python_async_decorators_and_blank_lines(tmp_path: Path) -> None:
    text = ("import os\n\n\n@cache\ndef f():\n    pass\n\n\n"
            "async def g():\n    pass\n\n\n@final\nclass A:\n    x = 1")
    chunks = chunk_file(tmp_path, "a.py", text, 200)
    assert [c.content.strip() for c in chunks] == [
        "# File: a.py\n\nimport os",
        "# File: a.py\n# Function: f\n\n@cache\ndef f():\n    pass",
        "# File: a.py\n# Function: g\n\nasync def g():\n    pass",
        "# File: a.py\n# Class: A\n\n@final\nclass A:\n    x = 1",
    ]


def test_python_split_chunks_name_all_their_parents(tmp_path: Path) -> None:
    body = "".join(f"            step_{i} = {i}\n" for i in range(30))
    text = ("class Outer:\n    class Inner:\n        async def run(self):\n"
            f"{body}\n\ndef top():\n    def nested():\n{body}")
    chunks = chunk_file(tmp_path, "a.py", text, 200)
    middle = {c.content.split("\n\n")[0] for c in chunks
              if "class " not in c.content and "def " not in c.content}
    assert middle == {
        "# File: a.py\n# Class: Outer\n# Class: Inner\n# Function: run",
        "# File: a.py\n# Function: top\n# Function: nested",
    }


def test_python_long_line_is_split_without_loss(tmp_path: Path) -> None:
    text = "def f():\n    x = '" + "a" * 300 + "'\n    return x\n"
    chunks = chunk_file(tmp_path, "a.py", text, 80)
    header = "# File: a.py\n# Function: f\n\n"
    assert all(c.content.startswith(header) for c in chunks)
    assert "".join(c.content[len(header):] for c in chunks) == text


@pytest.mark.parametrize("text", ["def broken(:\n    pass\n", "x = 1\0\n"])
def test_invalid_python_is_still_indexed(tmp_path: Path, text: str) -> None:
    chunks = chunk_file(tmp_path, "a.py", text, 200)
    assert [c.content for c in chunks] == ["# File: a.py\n\n" + text]


def test_non_utf8_file_does_not_stop_indexing(
    host: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (host / "docs" / "latin.txt").write_bytes("un café noir".encode("latin-1"))
    chunks = create_chunk(str(host / "docs"))
    texts = {Path(c.file_path).name: c.content for c in chunks}
    assert texts["latin.txt"] == "un caf\ufffd noir"
    assert set(texts) == {"cats.md", "engine.py", "notes.txt", "latin.txt"}
    assert [r.message.split(" is not")[0] for r in caplog.records] == [
        str(host / "docs" / "latin.txt")
    ]


def test_dependency_folders_are_ignored(host: Path) -> None:
    for folder in (".git", ".venv/lib", "sub/node_modules", ".github"):
        (host / "docs" / folder).mkdir(parents=True)
        (host / "docs" / folder / "a.md").write_text("# A\n")
    found = {Path(c.file_path).relative_to(host / "docs").as_posix()
             for c in create_chunk(str(host / "docs"))}
    assert found == {"cats.md", "engine.py", "notes.txt", ".github/a.md"}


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


@pytest.mark.parametrize("folder, message", [
    ("missing", "Folder not found: missing"),
    ("empty", "Nothing to index in empty"),
    ("docs/cats.md", "Not a folder: docs/cats.md"),
])
def test_index_without_content_keeps_the_old_index(
    host: Path, folder: str, message: str
) -> None:
    (host / "empty").mkdir()
    index = ("-m", "rag", "index", "--method", "bm25", "--raw_path")
    assert run(host, *index, "docs").returncode == 0
    chunks = host / "data/processed/chunks/chunks.json"
    before = chunks.read_text()
    result = run(host, *index, folder)
    assert result.returncode == 1
    assert message in result.stderr
    assert chunks.read_text() == before


def test_bm25_with_fewer_chunks_than_k(host: Path) -> None:
    result = run(host, "-c", (
        "import rag\n"
        "from rag.retrievers.bm25 import retrieve as bm25\n"
        "bm25.rerank = lambda query, sources, k: sources[:k]\n"
        "n = len(rag.index('docs', method='bm25'))\n"
        "for _ in range(2):\n"
        "    assert len(rag.retrieve('cats', k=99, method='bm25')) == n\n"
        "assert len(rag.retrieve('cats', 1, 'bm25', reranker=True)) == 1"
    ))
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("K=99 but the index only has") == 1
    assert "RERANK_CANDIDATES=50 but the index only has" in result.stderr


@pytest.mark.parametrize("flag, expected", [
    (("--reranker", "false"), False), (("--reranker", "0"), False),
    (("--reranker", "true"), True), (("--reranker",), True), ((), False),
])
def test_cli_reads_flags_and_query_as_typed(
    monkeypatch: pytest.MonkeyPatch, flag: tuple[str, ...], expected: bool
) -> None:
    calls: list[tuple[str, int, bool]] = []

    def retriever(query: str, k: int, reranker: bool) -> list[MinimalSource]:
        calls.append((query, k, reranker))
        return []

    monkeypatch.setattr(cli, "get_retriever", lambda method: retriever)
    fire.Fire(cli.CLI, ["retrieve", "cats, dogs", *flag])
    assert calls == [("cats, dogs", 10, expected)]


def test_cli_rejects_unknown_flag_value(host: Path) -> None:
    result = run(host, "-m", "rag", "retrieve", "cats", "--verbose", "maybe")
    assert result.returncode == 1
    assert "expected True or False, got 'maybe'" in result.stderr


def test_hybrid_checks_stemmer_before_embedding(host: Path) -> None:
    result = run(
        host, "-m", "rag", "index", "docs", BM25_STEMMER_LANG="porter",
        QDRANT_URL="http://127.0.0.1:9",
    )
    assert result.returncode == 1
    assert "BM25_STEMMER_LANG=porter is not supported" in result.stderr


def test_import_has_no_side_effect(host: Path) -> None:
    result = run(host, "-c", (
        "import logging, sys, rag\n"
        "assert all(hasattr(rag, name) for name in rag.__all__)\n"
        "assert not logging.getLogger().handlers\n"
        "assert 'openai' not in sys.modules"
    ))
    assert result.returncode == 0, result.stderr


def test_host_env_file_and_priority(host: Path) -> None:
    (host / ".env").write_text(
        "QDRANT_COLLECTION=host\nQDRANT_HYBRID_COLLECTION=file\n"
    )
    result = run(host, "-c", (
        "from rag import var\n"
        "print(var.QDRANT_COLLECTION, var.QDRANT_HYBRID_COLLECTION)"
    ), QDRANT_HYBRID_COLLECTION="exported")
    assert result.stdout.split() == ["host", "exported"], result.stderr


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
