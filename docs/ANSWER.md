Answering turns the retrieved chunks into a reply written by an LLM. It is the last step, after retrieval (see [RETRIEVE.md](RETRIEVE.md)).

`make answer` answers one question. `make demo` does the same in a loop, with a nicer display.

- **Sources only:** the LLM is told to answer from the chunks, not from what it already knows.
- **No history:** each question is independent.
- **Length limit:** 1024 tokens per answer (`MAX_TOKENS` in `rag/var.py`).

# From chunks to prompt

**Idea: give the LLM a few good chunks, then the question.**

1. Retrieve the `K` best chunks (10 by default).
2. Keep only the first `KEEP` (3 by default). Fewer chunks means a shorter prompt and less noise for a small model.
3. Join their texts, best first, and add the question at the end:

```
Sources:
<text of chunk 1>

<text of chunk 2>

<text of chunk 3>

Question: How do I load a LoRA adapter?
```

A system prompt (`SYSTEM` in `rag/var.py`) gives the rules: use only the sources, answer in the language of the question, keep technical terms unchanged, and say "Not found in the sources." when the answer is missing.

**Limits**

- To give the LLM more context, raise `KEEP`. Raising `K` alone changes nothing here, as long as `K` is at least `KEEP` (and at most `RERANK_CANDIDATES` with the reranker).
- The LLM sees the file path of Markdown and Python chunks only (see [the header](CHUNKING.md#the-header)), so for other files it cannot say where an answer comes from.
- If retrieval misses the right chunk, the answer is wrong or "Not found".

# From prompt to answer

**Idea: show the text as it is written.**

1. Pick the client from `LLM`: `OllamaLLM` for `ollama`, `OpenLLM` for `vllm`. Both have the same methods, so the rest of the code does not change.
2. Send the system prompt and the message, with the model's "thinking" mode turned off.
3. Print each piece of text as soon as it arrives.

`make demo` then lists the files of the chunks it used. `make answer` prints only the answer: use `make retrieve` with the same options to see the sources, or `VERBOSE=True`.

**Limits**

- The rules are instructions, not a guarantee: a small model can still invent or ignore them.
- An answer longer than the limit is cut, without a warning.
- The project does not set the context size. With a large `KEEP`, check that the prompt fits in your server's limit.

# Many questions (`make answer-dataset`)

It reads a file made by `make search-dataset`, answers each question from its first `KEEP` chunks, and saves everything as JSON. The search is not run again. These answers are not scored (see [EVALUATION.md](EVALUATION.md)).
