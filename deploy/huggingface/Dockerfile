# Hugging Face Space (free "CPU basic": 2 vCPU, 16 GB RAM).
# One container runs everything: Ollama with Llama 3.2 3B, the four Hugging Face models,
# and the FastAPI app on port 7860. The code is cloned from the public GitHub repo, so a
# "Factory rebuild" of the Space picks up the latest commit.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl git ca-certificates zstd \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://ollama.com/install.sh | sh

# Spaces run as user 1000
RUN useradd -m -u 1000 user
RUN git clone --depth 1 https://github.com/Mominuddin07/AI-Customer-Support-Agent-RAG.git /app \
    && chown -R user /app
USER user
WORKDIR /app

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/app/.cache/huggingface \
    OLLAMA_MODELS=/app/.ollama \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_URL=http://127.0.0.1:11434 \
    RESOLVEAI_ROOT=/app \
    PYTHONUNBUFFERED=1

RUN pip install --user --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user --no-cache-dir -r requirements.txt \
 && pip install --user --no-cache-dir --no-deps .
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); CrossEncoder('cross-encoder/nli-deberta-v3-small')"
RUN (ollama serve > /tmp/ollama.log 2>&1 &) && sleep 5 && ollama pull llama3.2:3b

EXPOSE 7860
CMD ["sh", "-c", "ollama serve > /tmp/ollama.log 2>&1 & for i in $(seq 1 30); do curl -sf $OLLAMA_URL/api/version > /dev/null && break; sleep 1; done; exec uvicorn resolveai.api.main:app --host 0.0.0.0 --port 7860"]
