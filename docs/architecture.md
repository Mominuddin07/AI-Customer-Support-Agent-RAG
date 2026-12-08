# Architecture

```
Customer message
      │
      ▼
1. Intent classifier ───────────── all-MiniLM-L6-v2 embeddings + logistic regression
      │                            (BANKING77, 77 intents) → intent + confidence
      ▼
2. Safety router ───────────────── security/fraud intents, "talk to a person",
      │                            requests needing a manual decision → escalate
      ▼                            (urgent ticket for security; safe first steps)
3. Tool planner ────────────────── LLM proposes tool calls (Ollama tool calling)
      │                              ↳ validated: allow-list, reference must appear in
      │                                the message, tool must fit the intent family
      │                              ↳ fallback: rule table intent → tool
      │                            general policy question → no tool
      │                            personal question without a reference → ask for it
      ▼
   Tools (SQLite demo DB) ──────── get_transfer_status · get_refund_status ·
      │                            get_card_status · create_support_ticket · escalate_to_human
      ▼
4. Knowledge-base search ───────── BM25 + bge-small dense → RRF fusion → cross-encoder rerank
      │                            over 38 help articles of a fictional bank
      ▼
5. Answer
      ├─ account status ────────── deterministic template from tool results (never generated)
      └─ explanation ───────────── local LLM (llama3.2:3b via Ollama), answers only from the
      │                            retrieved articles, cites [article-id]
      ▼
6. Guardrails ──────────────────── unsupported numbers removed · invalid citations stripped ·
      │                            never ask for PIN/passcode · NLI entailment check per sentence
      │                            (cross-encoder/nli-deberta-v3-small, premises = article
      │                            sentences and adjacent pairs) · extractive fallback
      ▼
7. Confidence routing ──────────── 0.35·intent + 0.45·retrieval + 0.20·grounded
                                   data-backed answers ≥ 0.80
                                   ≥ 0.75 auto · ≥ 0.50 answer + human review · else escalate
```

## Why these choices

| decision | reason |
|---|---|
| Local LLM (Ollama, Llama 3.2 3B) | Free, private, runs on a laptop. The pipeline is model-agnostic: swap `RESOLVEAI_LLM` or the client for a hosted model. |
| Account status from a template, not the LLM | In the first evaluation the 3B model ignored or hedged on account data it was given. Facts the customer acts on now come straight from the database. |
| LLM tool calls are validated, with a rule fallback | The small model sometimes called irrelevant tools (card status for a fee question). Calls must fit the intent family or use a reference present in the message. |
| NLI guardrail on top of number checks | Number checks miss invented advice without numbers ("try again once the expected date has passed"). Entailment catches most of these. |
| Short NLI premises (sentences + pairs) | Measured on labelled sentences: whole-article premises 8/12 correct, sentences or pairs 10/12. |
| Exact NumPy search instead of FAISS | FAISS `IndexFlatIP` is the same exact search, but the FAISS and PyTorch macOS wheels each bundle libomp and crash in one process. At 57K × 384 exact search takes ~3 ms/query. |
| Retrieval weighted above intent in confidence | BANKING77 has no intent for some help topics (e.g. statements), so a confident retrieval should count for more. |
| Hybrid search kept for the knowledge base | On the 23 KB scenarios, dense, weighted hybrid and hybrid+rerank all find the right article first; hybrid+rerank also supplies the relevance score used for confidence. |

## Components

| path | role |
|---|---|
| `src/resolveai/data/download.py` | BANKING77 (PolyAI GitHub) and FiQA (BEIR on Hugging Face) |
| `src/resolveai/intent/` | intent model training and wrapper |
| `src/resolveai/retrieval/search.py` | BM25, dense index, weighted RRF, cross-encoder reranker |
| `src/resolveai/retrieval/benchmark.py`, `tune_fusion.py` | FiQA benchmark; fusion weight tuned on dev queries |
| `knowledge_base/*.md`, `src/resolveai/kb/store.py` | help articles and their search |
| `src/resolveai/agent/` | agent, tools, mock DB, LLM client, guardrails |
| `src/resolveai/evaluation/` | labelled scenarios, end-to-end evaluation, report builder |
| `src/resolveai/api/` | FastAPI service and chat UI |
