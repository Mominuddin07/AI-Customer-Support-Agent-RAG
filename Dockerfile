FROM python:3.12-slim

WORKDIR /app
# models are cached inside the image so the container starts offline-ready
ENV HF_HOME=/app/.cache/huggingface
# CPU-only PyTorch keeps the image small
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# download the four Hugging Face models before copying the code, so code changes don't re-download them
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); CrossEncoder('cross-encoder/nli-deberta-v3-small')"

COPY pyproject.toml .
COPY src/ src/
COPY knowledge_base/ knowledge_base/
COPY artifacts/intent_model.joblib artifacts/intent_model.joblib
COPY reports/ reports/
RUN pip install --no-cache-dir --no-deps .

ENV RESOLVEAI_ROOT=/app \
    OLLAMA_URL=http://host.docker.internal:11434 \
    PYTHONUNBUFFERED=1
RUN useradd --create-home app && mkdir -p data && chown -R app /app
USER app
EXPOSE 8100
CMD ["uvicorn", "resolveai.api.main:app", "--host", "0.0.0.0", "--port", "8100"]
