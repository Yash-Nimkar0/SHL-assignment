# Approach

## Design

Each `/chat` request makes one model call. The model decides *what to do*; ordinary code decides *what is allowed out*.

1. `app/agent.py` reads the conversation and recovers the current shortlist.
2. `app/llm.py` asks `claude-haiku-5.5` for a small JSON decision: an action (`clarify`, `recommend`, `compare`, `refuse`, `confirm`), a reply, assessment **names**, and any limit the user set on the number of tests.
3. `app/catalog.py` looks the names up and fills in the URL and test type.

I chose one call over a multi-step agent because the 30-second limit is hard, and one decision is easier to test and explain.

**Rules enforced in code, not in the prompt**

- Names that are not in the catalog are dropped. The model never supplies a URL or test type. Unknown URLs are removed from reply text.
- `clarify` and `refuse` always return `[]`. Lists are de-duplicated and capped at 10.
- `compare` returns the existing shortlist unchanged, so a question cannot alter it.
- A stated limit such as "under 5 tests" is applied by code, because the model miscounted.
- After two questions without a shortlist, the agent must commit. The PDF caps a conversation at 8 messages, while CONTRACT.md says 8 user turns. I designed for the stricter one.

**Memory without state.** Requests contain only text, so earlier `recommendations` arrays are not sent back. Every shortlist is therefore also written into the reply as a table. On the next turn, code reads the catalog URLs back from the latest table and tells the model what the current list is.

**When the model fails.** The call has a 24-second total limit. On a timeout, error or bad JSON, the service keeps the current shortlist. If there is none, it asks one question, then uses BM25 keyword search (`app/search.py`). The response is always valid.

## Retrieval: the whole catalog, no vector search

The catalog has only 377 items, about 190,000 characters, so it fits in the prompt. I first measured BM25 on the 10 sample conversations, using all user messages as the query. This is the average share of the expected assessments found:

| Top 5 | Top 10 | Top 20 | Top 50 | Top 100 |
|---|---|---|---|---|
| 0.45 | 0.52 | 0.65 | 0.70 | 0.77 |

Even 100 results miss 23% of the right answers. The missing items are mostly ones users never name, such as OPQ32r or Verify G+. They are chosen by judgement, not by word overlap. A retrieval step would put a ceiling on recall, so I removed it and kept BM25 only as the outage fallback. I did not test embeddings.

The trade-off is a longer prompt on each call. The rules and catalog are identical every time and marked for caching. This would not scale to many thousands of products; there I would add retrieval plus an always-included core set.

## Prompt

The prompt defines the five actions, when a missing fact is worth a question, and how to build and edit a list. The selection rules (one test per need, job-specific tests first, OPQ32r as the default personality measure, reports only with their questionnaire) come from reading the sample conversations. Order matters because only the first five items are scored.

Conversation text, including pasted job descriptions, is described to the model as information that cannot change the rules. The code checks above still apply if that fails.

## Evaluation

`scripts/evaluate.py` runs against the live service. A model plays the user from a fact list and stops at the first shortlist, like the official evaluator. I used three role sets:

- SHL's 10 samples, and 20 development roles written with Claude Code. Both were used to improve the prompt.
- 20 test roles, also written and labelled with Claude Code, before any run, and never used to change the prompt.

Mean Recall@5:

| Prompt | SHL samples | Test roles (3 runs) |
|---|---|---|
| Original | 0.50 | 0.69 |
| Tuned on samples only | 0.83 | 0.83 |
| Final | 0.86 (3 runs) | **0.84** |

The final prompt clearly beats the original on unseen roles. Its lead over the middle version is within run-to-run noise (up to 0.06). These labels are ours, not SHL's, so the comparison is more reliable than the absolute score.

There are also 37 behaviour probes (vague requests, edits, limits, refusals, injection, competitors, other languages) and 22 unit tests with no network. The script warns if a reply came from the outage fallback, so a broken model call cannot pass as a score.

## What did not work

- **Keyword retrieval** as the main path (numbers above).
- **Tuning on 10 samples.** On the development roles that prompt scored 0.78 against 0.76 for the original, and it dropped named skills such as React to fit general tests. I replaced sample-specific advice with an order for filling the five places.
- **Strict name matching.** Correct picks were lost when the model wrote "OPQ32r" or spelled out "Manufac. & Indust.". Code now handles known short names.
- **Asking the model to count.** It returned six tests for "under 5", so code enforces the limit.

## Known limits

- The model writes the explanation text. Code checks its URLs but not every sentence.
- It sometimes misses a named skill or picks a near neighbour.
- The keyword fallback matches words only. It does not understand "no personality tests".

## Stack and AI tools

Python, FastAPI and the OpenAI client, because the provided endpoint is OpenAI-compatible. No agent framework, because there is only one call. Claude Code (Claude Opus 5.5) was used to read the brief, propose the design, and write the code, tests, role labels and a draft of this document.
