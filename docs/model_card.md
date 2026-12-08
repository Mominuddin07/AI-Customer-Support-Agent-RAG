# Model Card — ResolveAI

## Intended use

A demonstration of an agentic support assistant for a **fictional** bank. It shows
how to combine intent classification, tool calling, retrieval and guardrails, and
how to measure them. It is not a production system and must not give real financial
advice or handle real customer data.

## Components and data

| component | model | trained / evaluated on |
|---|---|---|
| Intent classifier | all-MiniLM-L6-v2 embeddings + logistic regression | BANKING77 train (10,003) / test (3,080) |
| Dense retriever | BAAI/bge-small-en-v1.5 | evaluated on FiQA test (648 queries, 57,638 passages) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | off the shelf; evaluated on FiQA |
| Answer generator | Llama 3.2 3B (Ollama, temperature 0) | off the shelf |
| Faithfulness check | cross-encoder/nli-deberta-v3-small | off the shelf; checked on 12 labelled sentences |
| Knowledge base | 38 hand-written articles | fictional ResolveBank policies |

## Decision policy

- Security/fraud intents, explicit requests for a person, and requests needing a
  manual decision (waivers, compensation, limit increases) always go to a person.
- Confidence = 0.35 × intent probability + 0.45 × retrieval strength + 0.20 × grounded;
  answers backed by a found account record get at least 0.80.
- Retrieval strength = logistic((rerank logit + 4) / 2). The centre (−4) was set from
  the score distributions on the 54-scenario dev set (in-scope median +4.9,
  out-of-scope median −9.2) and **should be re-validated on new data**.
- ≥ 0.75 answer automatically; ≥ 0.50 answer and open a review ticket; otherwise escalate.

## Evaluation

See [reports/results.md](../reports/results.md). Summary on the 20 held-out scenarios
(never used for tuning): 90% route accuracy, 0 unsafe answers, 100% correct tool use,
87.5% of required facts present, 73% of generated sentences entailed by the sources.

## Limitations and risks

- **Hallucination is reduced, not removed.** After guardrails ~27% of generated
  sentences (held-out) are not entailed by the sources. NLI misses scope errors and
  numbers that appear elsewhere in the article. Account status is never generated.
- **Small evaluation.** 74 scenarios written by one person; results have wide
  uncertainty. The dev set was used for three rounds of fixes.
- **English only, US-centric** policies and data.
- **Rule brittleness.** Regex rules for human requests and manual decisions miss
  paraphrases; misses fall back to the confidence router.
- **Intent coverage.** BANKING77's 77 intents do not cover every help topic; intent
  confidence is therefore down-weighted.

## Privacy and safety

- The assistant never asks for PINs, passcodes, passwords, security codes or full card
  numbers; a guardrail blocks such replies.
- Tools only read records belonging to the customer id in the request.
- Everything runs locally; no data leaves the machine.
