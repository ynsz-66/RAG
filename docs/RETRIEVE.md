Retrieval finds the chunks most likely to answer a question. It comes after chunking (see [CHUNKING.md](CHUNKING.md)) and before the answer (see [ANSWER.md](ANSWER.md)).

It has two moments: `index` prepares the chunks once, then `retrieve` searches them for each question.

```
index:     chunks ──▶ BM25 index and/or vectors
retrieve:  question ──▶ search ──▶ [rerank] ──▶ top K chunks
```

- **Three methods:** `bm25`, `embedding` and `hybrid` (default), chosen with `METHOD`. Use the same one to index and to search.
- **One option:** `RERANKER=True` acts after the search. It is off by default.
- **Result:** the `K` best chunks (10 by default), best first, each with its file and position.
- **Small index:** with fewer chunks than `K` or `RERANK_CANDIDATES`, all of them are used, with a warning.
- **One folder per index:** after indexing, the index of that method matches the folder, and nothing else. If the folder gives no chunks, the old index stays.
- **Incremental:** `embedding` and `hybrid` only embed what changed (see [below](#incremental-indexing)). `bm25` is always rebuilt: its scores depend on the whole corpus, and it is fast.

Only the chunk text is searched. Markdown and Python chunks include their file path in it (see [the header](CHUNKING.md#the-header)); for other files, the file name is not searched.

# BM25 (`METHOD=bm25`)

**Idea: rank chunks by the words they share with the question.**

1. When indexing, split each chunk into lowercase words, drop common English and French words ("the", "le"), and reduce the others to their stem ("installing" → "instal").
2. Save the index in `BM25_INDEX_DIR` and the chunks in `CHUNKS_DIR`. No server is needed.
3. For a question, apply the same word processing, then score each chunk. A rare word counts more than a frequent one, and a match in a short chunk counts more than in a long one.
4. Return the `K` best scores.

```
question: "installing the project"  → words: instal, project
chunk A:  "Run make install."       → shares "instal"
chunk B:  "Set the URL."            → shares nothing
```

**Limits**

- Synonyms do not match: "remove" does not find "delete".
- It always returns `K` chunks, even when none shares a word with the question.
- Stems follow one language for the whole corpus (`BM25_STEMMER_LANG`).

# Embedding (`METHOD=embedding`)

**Idea: rank chunks by meaning.**

An embedding model turns a text into a vector, a list of numbers. Texts with a similar meaning get vectors pointing in similar directions.

1. When indexing, send the new chunks to the embedding model, 32 at a time.
2. Store each vector with its chunk in the Qdrant collection, then delete the chunks that no longer exist.
3. For a question, compute its vector with the same model. If `EMBED_QUERY_INSTRUCT` is set, it is added before the question only, never before the chunks.
4. Qdrant returns the `K` chunks whose vectors are closest (cosine similarity).

```
question: "How do I remove a model?"
chunk:    "Delete an adapter with ..."   → close, without a shared word
```

**Limits**

- Exact names and flags are matched less reliably than with BM25.
- It always returns the closest chunks, even when they are unrelated.
- Changing the embedding model or the backend requires a new `make index`. With vectors of the same size, forgetting it gives bad results **without any error**.

## Incremental indexing

Vectors are never compared. Each chunk gets an id: a hash of its path, text, position, embedding model and backend. Every file is read and split again, which is fast, then the ids are compared with those in Qdrant.

```
id only in the folder   → embed and store
id in both              → nothing to do
id only in Qdrant       → delete
```

- In a modified file, the chunks before the change are kept. Those after it are embedded again if their position moved.
- A renamed or moved file is embedded again: its path is part of the chunk.
- With no id in common (first run, other model, backend or folder), the collection is rebuilt.
- Vectors are saved every 1024 chunks. If indexing stops midway, run `make index` again: it resumes from the last save. Until then, a first `hybrid` index cannot be searched.
- When an existing collection is rebuilt, everything is saved at the end instead, so a crash while embedding keeps the old index.
- `FULL=True` (`--full` in the CLI) embeds everything again. Use it if the model changed under the same name.

# Hybrid (`METHOD=hybrid`)

**Idea: run both searches and merge the two rankings.**

1. When indexing, store the vectors as above, in a separate collection, then ask Qdrant to build a BM25 index on the chunk text.
2. For a question, Qdrant takes the 100 best chunks from each search.
3. It merges them with RRF (Reciprocal Rank Fusion), which looks at each chunk's **rank**, not its score, because the two scores are not on the same scale.
4. Return the `K` best chunks after the merge.

```
BM25:       A, B, C
Embedding:  D, A, E
Merged:     A comes first: it is near the top of both lists
```

This BM25 runs inside Qdrant: it does not use the files of `METHOD=bm25`.

**Limits**

- It needs both Qdrant and the embedding server, for indexing and for each question.
- Both searches have the same weight, whatever the question.

# Reranker (`RERANKER=True`)

**Idea: search wide, then re-read the candidates more carefully.**

1. The search returns 50 candidates (`RERANK_CANDIDATES`) instead of `K`, or `K` if it is larger.
2. A cross-encoder model reads the question together with each candidate (file path and text) and gives it a score. The search compared them separately, which is faster but less precise.
3. Sort by this score and keep the `K` best.

**Limits**

- It only reorders: a chunk missing from the candidates cannot come back.
- It needs one more server, and adds time to each question.
- If the server refuses a request, for example because a text is too long, the search stops with an error.
