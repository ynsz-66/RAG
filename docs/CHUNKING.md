Chunking cuts your files into small pieces of text, called **chunks**.

**What are they for?** Chunks are the pieces of context sent to the LLM so that it can write its answer. The LLM has not read your files, and they are usually too long to send whole, so it only gets the few chunks that matter for the question.

**Who picks them?** The retrieval code: it searches all the chunks for the ones that best match the question (see [RETRIEVE.md](RETRIEVE.md)).

```
files ──▶ chunking ──▶ chunks ──▶ retrieval ──▶ best chunks + question ──▶ LLM ──▶ answer
          (cut)                   (search)                                 (write)
```

So a good chunk makes sense on its own: the LLM sees that piece, not the rest of the file.

# How it works

`create_chunk` walks the data folder and picks a method from the file extension. Other extensions are ignored.

- **Ignored folders:** `.git`, `.venv`, `venv`, `node_modules` and `__pycache__`, at any depth.
- **Encoding:** text files are read as UTF-8. In other encodings, unreadable characters are replaced and a warning names the file.
- **Size limit:** 2000 characters per chunk by default (`max_chunk_size`).
- **No overlap:** two neighbouring chunks never share text.
- **Position:** each chunk stores where it starts and ends in the file, so an answer can point back to its source.

# The header

The header is a few lines added on top of each Markdown and Python chunk. It says where the chunk comes from, because the LLM only sees that piece, not the rest of the file. PDF and text chunks have none.

**Markdown:** the file path, then the title of the section with all its parent titles.

```
# File: docs/setup.md
# Section: Setup > Environment variables > API key > How to get an API key

#### How to get an API key
Open your account settings, then...
```

Text before the first heading only gets the `# File` line.

**Python:** the file path, then every class and function the chunk starts in, from the outermost to the innermost.

```
# File: data/raw/vllm-0.10.1/vllm/entrypoints/llm.py
# Class: LLM
# Function: __init__

            if isinstance(worker_cls, type):
                kwargs["worker_cls"] = cloudpickle.dumps(worker_cls)
```

| The Python chunk starts in           | Lines after `# File: path`                         |
|--------------------------------------|----------------------------------------------------|
| A function                           | `# Function: name`                                 |
| A class, outside its methods         | `# Class: Name`                                    |
| A method                             | `# Class: Name`, then `# Function: method`         |
| A function inside another one        | `# Function: outer`, then `# Function: inner`      |
| Imports, constants, loose code       | none                                               |

When a whole class fits in one chunk, the header gives only the file and the class: its methods are visible in the code.

**Good to know**

- When a long section, class or method is split, every piece keeps its header.
- The words of the header are searched like the rest of the chunk.
- The path is the one used when indexing (`data/raw/...`).
- The header counts towards the size limit, but not in the stored position.

# Markdown (`.md`)

**Idea: one chunk per heading.**

1. Find every heading, from `#` to `######`. A `# comment` inside a fenced code block is not a heading.
2. Cut the file at each one. A section is a heading plus the text below it, up to the next heading. Text before the first heading is its own section.
3. If a section fits in the limit, it becomes one chunk.
4. If it is too long, it is split line by line: add lines until the next one no longer fits, then start a new chunk. A line longer than the limit is cut into pieces. Nothing is lost.

```
intro text            → chunk 1   (no section)
# Install
Run make install.     → chunk 2   # Section: Install
## Options
Set the URL.          → chunk 3   # Section: Install > Options
```

**Limit:** headings underlined with `===` or `---` are not recognised.

# Python (`.py`)

**Idea: one chunk per top-level function or class.**

1. Parse the file with `ast`, Python's own parser, which gives the first and last line of each function and class.
2. Each top-level function (`def` or `async def`) or class becomes one chunk, with its decorators. Methods stay inside their class.
3. Everything in between (imports, constants, loose code) goes into separate chunks. Blank chunks are skipped.
4. If a block is too long, it is split line by line: add lines until the next one no longer fits, then start a new chunk. A line longer than the limit is cut into pieces.

A file that `ast` cannot parse (a syntax error, for example) is split line by line with only the file path as header, and a warning is logged.

**Limit:** a chunk can cover several methods. The header names the one it starts in; the others are visible in the code.

# PDF (`.pdf`)

**Idea: one chunk per page.**

1. Extract the text of each page with `pypdf`. Pages without text, such as scans, are skipped.
2. If a page fits in the limit, it becomes one chunk.
3. If it is too long, it is split line by line, as for Python. A chunk never covers two pages.

**Limits**

- The stored position refers to the extracted text, not to the PDF file itself.
- An unreadable PDF gives no chunks: a warning is logged and indexing continues.

# Text (`.txt`)

**Idea: fill chunks line by line.**

1. Read the file from top to bottom, adding lines to the current chunk.
2. When the next line no longer fits, close the chunk and start a new one with that line.
3. A line longer than the limit is cut into pieces. Nothing is lost.

Plain text has no headings or functions to rely on, so the size limit alone decides where to cut.
