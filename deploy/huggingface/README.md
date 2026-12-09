---
title: ResolveAI
emoji: 🏦
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Agentic support assistant with RAG, tools and guardrails
---

# ResolveAI: agentic customer-support assistant

Live demo of [ResolveAI](https://github.com/Mominuddin07/AI-Customer-Support-Agent-RAG):
an AI support agent for **ResolveBank, a fictional bank**. It classifies the customer's
intent, looks up their demo account through validated tool calls, retrieves help
articles with hybrid search, writes an answer grounded in those sources with a local
LLM (Llama 3.2 3B via Ollama), fact-checks it with an NLI guardrail, and decides whether
to answer, ask for details or hand over to a person.

Runs on the free CPU tier, so replies take longer than on a laptop. The first message
after the Space wakes up also loads the models.

All customers, accounts and policies are fictional. Code, evaluation and results:
[GitHub repository](https://github.com/Mominuddin07/AI-Customer-Support-Agent-RAG).
