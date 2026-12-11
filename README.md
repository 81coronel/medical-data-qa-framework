# Medical Data QA Framework

> A retrieval-augmented question-answering architecture for a regulated knowledge domain, with policy-aware access control, intent guardrails, and source-grounded answers.

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)

![Demo: retrieval, guardrails and two-tier visibility](docs/demo.png)

This repository documents the **architecture and design decisions** of a knowledge-QA system built for a regulated domain (healthcare data governance), and ships a **runnable reference implementation with a public demo corpus**. **No internal data, credentials, or production endpoints are included.**

## The problem

A knowledge-QA system in a regulated domain faces a tension that a generic chatbot does not:

- The knowledge base mixes **public** material (published policy, regulations, public case studies) with **restricted** material (internal analyses, unpublished cases, working notes).
- Users ask things the system **must refuse** — rankings, recommendations, off-domain questions — even when the underlying data exists.
- An answer without a traceable source is worse than no answer: in a policy or compliance context, every claim must be auditable.

We built a system that treats **refusal and traceability as first-class features**, not afterthoughts.

## Architecture at a glance

```
                    ┌──────────────────────────────┐
   User question ──▶│  1. Intent guardrails (5)     │
                    │  domain / timing / ranking /  │
                    │  recommendation / off-topic   │
                    └──────────────┬───────────────┘
                                   │ allowed
                    ┌──────────────▼───────────────┐
                    │  2. Visibility gate (P / I)   │
                    │  public view: P only          │
                    │  internal view: P + I          │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │  3. Retrieval + synthesis     │
                    │  knowledge cards / QA pairs / │
                    │  normalized entities          │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │  4. Source-grounded output    │
                    │  answer + hit list (trace)    │
                    └──────────────────────────────┘
```

### 1. Intent guardrails

Five rules decide whether a question should be answered at all:

| Guardrail | Behavior |
|---|---|
| Domain boundary | Out-of-domain questions (weather, chit-chat) are refused |
| Real-time queries | "Latest / today" questions are refused — the corpus is curated, not live |
| Ranking requests | Comparative rankings are refused — the system is not a scoreboard |
| Recommendation requests | Recommendations are refused — the system explains, not advises |
| Off-scope probes | Questions outside the curated scope are refused with a fixed, compliant message |

Refusals are deterministic and templated. The system never improvises a policy stance.

### 2. Two-tier visibility (P / I)

Every knowledge unit carries a visibility level:

- **P (public)** — safe for external demos, public writing, and customer-facing material.
- **I (internal)** — restricted to internal use; never leaves the organization.

A `--public` flag switches the entire query pipeline to the P-only view. This is enforced at retrieval time, not by post-processing the answer — so restricted content never enters the model context in public mode.

### 3. Source-grounded answers

Every answer is returned together with a hit list of the source units that contributed to it. Consumers are instructed to preserve the source list when relaying an answer. Traceability is the core value of the system: an answer without a source is treated as incomplete.

### 4. Scale characteristics

The production corpus is organized as three interlinked layers:

| Layer | Role |
|---|---|
| Knowledge cards | Atomic, citable units of domain knowledge |
| QA pairs | Curated question-answer examples for retrieval calibration |
| Normalized entities | Canonical names for policies, institutions, and events |

The separation lets the system cite a specific card while resolving an entity mentioned under multiple names.

## Quick start

The architecture is not just documented here — it ships as a working reference implementation, standard library only.

```bash
python qa_server.py
# QA service: http://127.0.0.1:8765  (mode: retrieve)
# internal token: generated on first run, stored in config.json
```

```bash
curl "http://127.0.0.1:8765/api/health"
curl --get --data-urlencode "q=数据资产入表有哪些模式" "http://127.0.0.1:8765/api/ask"
curl --get --data-urlencode "q=数据资产入表有哪些模式" "http://127.0.0.1:8765/api/ask?token=<internal_token>"
```

Run the self-test (starts a server in-process, exercises 7 cases plus the visibility-isolation check):

```bash
python selftest.py
```

Optional LLM mode — set `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `LLM_MODEL` and answers are generated from the retrieved context through any OpenAI-compatible endpoint. On error it degrades back to retrieval automatically.

## Repository contents

| File | Purpose |
|---|---|
| `README.md` | Architecture and design decisions (this file) |
| `README.zh-CN.md` | Chinese version |
| `qa_server.py` | Reference implementation — retrieval, guardrails, visibility gate, HTTP layer (354 lines, stdlib only) |
| `selftest.py` | End-to-end self-test: 7 query cases + two-tier isolation verification |
| `client.py` | Reference client — reads endpoint/token from environment variables |
| `config.example.json` | Example configuration (no real values) |
| `data/` | **Demo corpus** — 120 cards / 113 QA pairs / 77 entities, sampled from published industry articles |
| `.gitignore` | Excludes real configuration, credentials, and data |
| `LICENSE` | MIT |

**Not included, by design:** the production deployment, the full knowledge corpus, real endpoints and tokens, and any restricted (I-level) material. What ships here is a runnable reference implementation plus a small public demo corpus so the mechanics can be inspected and reproduced.

## Implementation notes

Four decisions worth calling out, because each one came from a failure mode observed in blind evaluation:

**Retrieval is an inverted index over CJK bigrams, not embeddings.** For a few thousand Chinese knowledge cards, IDF-weighted bigram overlap retrieves as well as embeddings — and it answers in about a millisecond with no model download, no vector store, and fully explainable scores. You can point at *why* a card ranked where it did. `retrieve()` is a single function; swap in embeddings when the corpus outgrows the approach.

**Guardrails run before retrieval, not after generation.** Prompt-level constraints on an LLM fail silently. Pattern-level intent classification fails loudly and deterministically. Four patterns cover the modes that actually appeared: vendor recommendation, sensitive-data request, institution ranking, out-of-domain chit-chat.

**The domain-coverage gate relaxes with query length.** A short technical question ("RWD vs RWE") needs a tight 0.40 bigram-overlap threshold or unrelated cards leak in. A long colloquial question never reaches 0.40 against any single card even when the right card was retrieved — so the threshold drops to 0.30 and then 0.25. Compliance-flavoured questions ("can we legally sell this") get a 0.15 floor plus a mandatory disclaimer, so they are not killed by dilution.

**Only the top QA answer is quoted verbatim.** Stacking the top three QA answers into one body was the single largest source of off-topic noise: positions two and three frequently answered a different question. One verbatim answer plus a one-line "related" list reads better and is more accurate.

## Reference client

```python
# Set environment variables first (no secrets in the repo):
#   export QA_ENDPOINT="https://your-service.example.com"
#   export QA_TOKEN="your-token"

python client.py "How is data asset capitalization handled?" --public
```

`--public` switches to the P-only view. Without it, the client requests the full view — only use this when connected to a service you are authorized to query at that level.

## Design principles

1. **Refusal is a feature.** A system that answers everything in a regulated domain is a liability.
2. **Visibility is enforced at retrieval, not at output.** Restricted content must never enter the context in public mode.
3. **No answer without a source.** Traceability enables audit, review, and correction.
4. **Configuration stays out of the repo.** Endpoints and tokens are environment-level concerns.
5. **Separate architecture from data.** The design is shareable; the corpus is not.

## Why this is public

The architecture — guardrails, visibility gating, source grounding — is the reusable part. Publishing it shares a design pattern for regulated-domain QA without exposing any organization's data or systems. If you are building something similar, steal the structure.

## License

MIT — see [LICENSE](LICENSE).
