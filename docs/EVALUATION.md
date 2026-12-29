Evaluation measures whether retrieval finds the right chunks. It compares the results with questions whose correct sources are already known.

It scores the search (see [RETRIEVE.md](RETRIEVE.md)), not the answers written by the LLM. The commands and the measured scores are in the [README](../README.md#evaluation).

- **Corpus:** the vLLM v0.10.1 sources, downloaded with `make fetch-vllm`.
- **Questions:** `datasets_public/`, one set about the docs and one about the code.
- **Correct source:** a file and a position in it (first and last character).

# Search (`make search-dataset`)

**Idea: ask every question once and save the results.**

1. Read the questions from `DATASET_PATH`.
2. Retrieve the `K` best chunks for each, with the chosen `METHOD`, `RERANKER` and `REWRITE`.
3. Save them in `SAVE_DIRECTORY`, under the same file name as the dataset.

Use one directory per configuration, otherwise the new results replace the old ones.

# Is a source found?

**Idea: the chunk must cover part of the correct passage.**

A correct source is found when a retrieved chunk:

1. comes from the same file, and
2. covers at least 5 % of the correct passage.

```
correct passage:  characters 1000 to 2000
chunk 1900-3000   → covers 100 characters, 10 %  → found
chunk 1980-3000   → covers 20 characters, 2 %    → not found
```

This is why each chunk stores its position.

# Recall@k (`make evaluate`)

**Idea: the share of correct sources present in the first k results.**

1. For each question, count the correct sources found in the first k chunks, and divide by the number of correct sources.
2. Average over all questions.
3. Repeat for k = 1, 3, 5 and `K`.

```
question 1: 1 source, found        → 1.0
question 2: 2 sources, 1 found     → 0.5
Recall                             → 0.75
```

Recall@1 shows whether the best chunk comes first. Recall@10 shows whether the right chunk is there at all. A large gap between the two means the order is the problem, which is what the reranker improves.

**Limits**

- 5 % is a low bar: a "found" chunk may not contain the full answer.
- Wrong chunks among the results do not lower the score.
- File paths must match exactly, so index the corpus from the project root with the default `RAW`.
- Only the `AnsweredQuestions` datasets work: the others have no correct sources.
- `K` in `make evaluate` should not be larger than the one used for the search: there would be no extra results to score.
