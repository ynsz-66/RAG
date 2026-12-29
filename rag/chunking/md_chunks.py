import re
from typing import List, Tuple

from rag.validators import Chunk

from .py_chunks import append_split

FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
# "## Title ##" -> level "##", title "Title"
HEADING = re.compile(r"(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")


def find_headings(content: str) -> List[Tuple[int, int, str]]:
    """Return each heading as ``(offset, level, title)``, ignoring fenced
    code blocks."""
    headings: List[Tuple[int, int, str]] = []
    fence = ""  # marker of the open code block, if any
    pos = 0
    for line in content.splitlines(keepends=True):
        marker = FENCE.match(line)
        heading = HEADING.match(line)
        if marker and not fence:
            fence = marker[1]
        elif marker and marker[1].startswith(fence):
            fence = ""
        elif heading and not fence:
            headings.append((pos, len(heading[1]), heading[2]))
        pos += len(line)
    return headings


def get_md_chunks(
    file_path: str,
    content: str,
    max_chunk_size: int,
    chunks: List[Chunk],
) -> None:
    """Chunk Markdown text on its heading boundaries.

    Each chunk is headed by its file path, then by its section's title and
    parent titles.
    """
    headings = find_headings(content)
    ends = [offset for offset, _, _ in headings] + [len(content)]
    file_line = f"# File: {file_path}\n"
    append_split(  # text before the first heading
        chunks, file_path, content[:ends[0]], 0, max_chunk_size,
        lambda _: file_line + "\n", ".md",
    )

    parents: List[Tuple[int, str]] = []
    for (start, level, title), end in zip(headings, ends[1:]):
        parents = [p for p in parents if p[0] < level] + [(level, title)]
        section = " > ".join(name for _, name in parents if name)
        header = file_line + (f"# Section: {section}\n" if section else "")
        append_split(
            chunks, file_path, content[start:end], start, max_chunk_size,
            lambda _: header + "\n", ".md",
        )
