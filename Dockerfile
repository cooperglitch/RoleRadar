FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/.models HF_HOME=/tmp/hf \
    DB_PATH=/app/data/roleradar.db
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt
# Bake the embedding model into the image so cold starts don't download it.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/.models')"

COPY . .
RUN useradd -m -u 1000 user && mkdir -p /app/data && chown -R user /app
USER user

EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "7860"]
