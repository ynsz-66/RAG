"""Incremental indexing: in-memory Qdrant, fake embeddings, no server."""

from pathlib import Path
from typing import Callable, List

import pytest
from qdrant_client import QdrantClient

import rag.__main__ as cli
from rag.retrievers.embedding import indexing
from rag.retrievers.hybrid import indexing as hybrid

NAME = "test"


class Index:
    """A notes folder, its collection, and the texts sent to ``embed``."""

    def __init__(self, notes: Path) -> None:
        self.notes = notes
        self.client = QdrantClient(":memory:")
        self.embedded: List[str] = []

    def write(self, name: str, text: str) -> None:
        (self.notes / name).write_text(text)

    def embed(self, texts: List[str]) -> List[List[float]]:
        self.embedded.extend(texts)
        return [[float(len(t)), 1.0] for t in texts]

    def run(self, full: bool = False) -> List[str]:
        """Index the notes, return only the texts embedded by this run."""
        self.embedded.clear()
        indexing.run_indexing(str(self.notes), full=full, collection=NAME)
        return list(self.embedded)

    def stored(self) -> List[str]:
        points, _ = self.client.scroll(NAME, limit=100)
        return sorted(p.payload["content"] for p in points if p.payload)


@pytest.fixture
def index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Index:
    """Three notes, already indexed."""
    result = Index(tmp_path)
    monkeypatch.setenv("LLM_BACKEND", "ollama")
    for module in (indexing, hybrid):
        monkeypatch.setattr(module, "QdrantClient", lambda **_: result.client)
    monkeypatch.setattr(indexing, "embed", result.embed)
    for name in ("cats", "dogs", "birds"):
        result.write(f"{name}.md", f"# {name}\n\nAll about {name}.\n")
    assert len(result.run()) == 3
    return result


def test_unchanged_notes_are_not_embedded(index: Index) -> None:
    before = index.stored()
    assert index.run() == []
    assert index.stored() == before


def test_only_the_new_note_is_embedded(index: Index) -> None:
    index.write("fish.md", "# fish\n\nFish swim.\n")
    embedded = index.run()
    assert len(embedded) == 1 and "Fish swim." in embedded[0]
    assert len(index.stored()) == 4


def test_modified_note_replaces_its_old_chunks(index: Index) -> None:
    index.write("cats.md", "# cats\n\nCats purr.\n")
    embedded = index.run()
    assert len(embedded) == 1 and "Cats purr." in embedded[0]
    stored = "".join(index.stored())
    assert "Cats purr." in stored and "All about cats." not in stored
    assert len(index.stored()) == 3


def test_deleted_note_leaves_the_index(index: Index) -> None:
    (index.notes / "cats.md").unlink()
    assert index.run() == []
    assert len(index.stored()) == 2
    assert "cats" not in "".join(index.stored())


def test_all_stored_ids_are_read(
    index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(indexing, "SCROLL_SIZE", 2)  # 3 chunks: 2 pages
    assert index.run() == []


@pytest.mark.parametrize("change", [
    lambda index, patch: index.run(full=True),
    lambda index, patch: (
        patch.setattr(indexing, "OLLAMA_EMBED_MODEL", "other"), index.run()
    ),
    lambda index, patch: (
        patch.setenv("LLM_BACKEND", "vllm"),
        patch.setattr(
            indexing, "VLLM_EMBED_MODEL", indexing.OLLAMA_EMBED_MODEL
        ),
        index.run(),
    ),
], ids=["full", "other model", "same model on other backend"])
def test_everything_is_embedded_again(
    index: Index, monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Index, pytest.MonkeyPatch], object],
) -> None:
    change(index, monkeypatch)
    assert len(index.embedded) == 3
    assert len(index.stored()) == 3


@pytest.mark.parametrize("full", [False, True])
def test_failed_embedding_keeps_the_old_index(
    index: Index, monkeypatch: pytest.MonkeyPatch, full: bool
) -> None:
    def fail(texts: List[str]) -> List[List[float]]:
        raise RuntimeError("embedding server down")

    before = index.stored()
    index.write("cats.md", "# cats\n\nCats purr.\n")
    monkeypatch.setattr(indexing, "embed", fail)
    with pytest.raises(RuntimeError):
        index.run(full=full)
    assert index.stored() == before


def test_other_vector_size_advises_a_full_index(
    index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = index.stored()
    index.write("fish.md", "# fish\n\nFish swim.\n")
    monkeypatch.setattr(
        indexing, "embed", lambda texts: [[1.0] * 3] * len(texts)
    )
    with pytest.raises(ValueError, match="FULL=True"):
        index.run()
    assert index.stored() == before
    index.run(full=True)
    assert len(index.stored()) == 4


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
def test_cli_full_flag_reaches_the_hybrid_index(index: Index) -> None:
    command = cli.CLI(llm="ollama")
    for full, embedded in ((False, 3), (False, 0), (True, 3)):
        index.embedded.clear()
        command.index(str(index.notes), full=full)
        assert len(index.embedded) == embedded
