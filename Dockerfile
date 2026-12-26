FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SIGAP_DB_PATH=/app/data/sigap_owtl.db \
    SIGAP_MODEL_DIR=/app/model_sigap_final

WORKDIR /app

COPY requirements.txt .

# Install CPU-only PyTorch by default so VPS builds stay small and fast.
# Override TORCH_INDEX_URL=https://pypi.org/simple if deploying on a CUDA GPU host.
RUN pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" "torch>=2.1.0" \
    && pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data /app/model_sigap_final \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
