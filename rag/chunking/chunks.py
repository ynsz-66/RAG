import logging
import os
from typing import List, Union

from rag.validators import Chunk

from .md_chunks import get_md_chunks
from .py_chunks import get_python_chunks
from .pdf_chunks import get_pdf_chunks
from .txt_chunks import get_txt_chunks

EXTENSIONS = {".md", ".py", ".pdf", ".txt"}
IGNORED_FOLDERS = {".git", ".venv", "venv", "node_modules", "__pycache__"}

log = logging.getLogger(__name__)


def read_text(file_path: str) -> str:
    """Text of a UTF-8 file; unreadable characters become U+FFFD."""
    try:
        with open(file_path, encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        log.warning(f"{file_path} is not UTF-8: unreadable characters "
                    f"are replaced")
        with open(file_path, encoding="utf-8", errors="replace") as f:
            return f.read()


def dispatch(
    file_path: str,
    content: Union[str, bytes],
    ext: str,
    max_chunk_size: int,
    chunks: List[Chunk],
    md: bool = True,
    py: bool = True,
    pdf: bool = True,
    txt: bool = True,
) -> None:
    """Route loaded content to the chunker matching ``ext``."""
    if ext == ".md" and md and isinstance(content, str):
        get_md_chunks(file_path, content, max_chunk_size, chunks)
    elif ext == ".py" and py and isinstance(content, str):
        get_python_chunks(file_path, content, max_chunk_size, chunks)
    elif ext == ".pdf" and pdf and isinstance(content, bytes):
        get_pdf_chunks(file_path, content, max_chunk_size, chunks)
    elif ext == ".txt" and txt and isinstance(content, str):
        get_txt_chunks(file_path, content, max_chunk_size, chunks)


def create_chunk(
    what_to_read: str = "data/raw/",
    max_chunk_size: int = 2000,
    md: bool = True,
    py: bool = True,
    pdf: bool = True,
    txt: bool = True,
) -> List[Chunk]:
    """Walk ``what_to_read`` and return chunks of enabled file types,
    or stop if there are none."""
    if os.path.isfile(what_to_read):
        raise NotADirectoryError(f"Not a folder: {what_to_read}")
    if not os.path.isdir(what_to_read):
        raise FileNotFoundError(
            f"Folder not found: {what_to_read} "
            f"(vLLM corpus: run make fetch-vllm)"
        )
    chunks: List[Chunk] = []

    for directory, folders, files in os.walk(what_to_read):
        # in place: os.walk then skips them
        folders[:] = [f for f in folders if f not in IGNORED_FOLDERS]
        for name in files:
            # normpath: "./data/raw" and "data/raw" must yield the same ids
            file_path = os.path.normpath(os.path.join(directory, name))
            ext = os.path.splitext(name)[1].lower()
            if ext not in EXTENSIONS:
                continue

            content: Union[str, bytes]
            if ext == ".pdf":
                with open(file_path, "rb") as fb:
                    content = fb.read()
            else:
                content = read_text(file_path)

            dispatch(
                file_path, content, ext, max_chunk_size, chunks,
                md=md, py=py, pdf=pdf, txt=txt,
            )

    if not chunks:
        raise ValueError(
            f"Nothing to index in {what_to_read}: "
            f"no text found in .md, .py, .pdf or .txt files"
        )
    return chunks
