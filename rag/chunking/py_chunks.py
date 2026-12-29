import ast
import logging
from typing import Callable, List, Literal, Tuple

from rag.validators import Chunk

log = logging.getLogger(__name__)

ChunkType = Literal[".py", ".md"]
DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def flush(
    chunks: List[Chunk],
    file_path: str,
    buf: str,
    start: int,
    header: str = "",
    chunk_type: ChunkType = ".py",
) -> None:
    """Append ``header + buf`` (``buf`` starting at ``start``) if not blank."""
    if not buf.strip():
        return
    chunks.append(Chunk(
        file_path=file_path,
        content=header + buf,
        type=chunk_type,
        first_character_index=start,
        last_character_index=start + len(buf),
    ))


def append_split(
    chunks: List[Chunk],
    file_path: str,
    content: str,
    start: int,
    max_chunk_size: int,
    header_at: Callable[[int], str],
    chunk_type: ChunkType = ".py",
) -> None:
    """Append ``content`` (at offset ``start``) as size-bounded chunks.

    ``header_at`` gives the header of the chunk starting at an offset.
    """
    header = header_at(start)
    if len(header) + len(content) <= max_chunk_size:
        flush(chunks, file_path, content, start, header, chunk_type)
        return

    buf = ""
    for line in content.splitlines(keepends=True):
        if buf and len(header) + len(buf) + len(line) > max_chunk_size:
            flush(chunks, file_path, buf, start, header, chunk_type)
            start += len(buf)
            buf = ""
        if not buf:
            header = header_at(start)
        buf += line
        while buf and len(header) + len(buf) > max_chunk_size:
            piece = buf[:max(1, max_chunk_size - len(header))]
            flush(chunks, file_path, piece, start, header, chunk_type)
            start += len(piece)
            buf = buf[len(piece):]
    flush(chunks, file_path, buf, start, header, chunk_type)


def get_python_chunks(
    file_path: str,
    content: str,
    max_chunk_size: int,
    chunks: List[Chunk],
) -> None:
    """Chunk Python source on top-level function/class boundaries.

    Each chunk is headed by its file path, then by every class/function its
    first character is in.
    """
    line_offsets: List[int] = [0]
    # not splitlines(): ast only ends a line on "\n"
    for line in content.split("\n"):
        line_offsets.append(line_offsets[-1] + len(line) + 1)

    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError) as e:  # ValueError: null bytes
        log.warning(f"{file_path}: invalid Python, split by lines ({e})")
        tree = ast.Module(body=[], type_ignores=[])

    # (start, end, header line); ast.walk yields parents before children
    scopes: List[Tuple[int, int, str]] = []
    bounds = [0]
    for node in ast.walk(tree):
        if not isinstance(node, DEFINITIONS):
            continue
        # node.lineno is the def/class line, below its decorators
        first_line = min(
            [node.lineno, *(d.lineno for d in node.decorator_list)]
        )
        start = line_offsets[first_line - 1]
        end = line_offsets[node.end_lineno or node.lineno]
        kind = "Class" if isinstance(node, ast.ClassDef) else "Function"
        scopes.append((start, end, f"# {kind}: {node.name}\n"))
        if node in tree.body:
            bounds += [start, end]
    bounds.append(len(content))

    def header_at(offset: int) -> str:
        names = [name for start, end, name in scopes if start <= offset < end]
        return "".join([f"# File: {file_path}\n", *names]) + "\n"

    for start, end in zip(bounds, bounds[1:]):
        append_split(
            chunks, file_path, content[start:end], start, max_chunk_size,
            header_at,
        )
