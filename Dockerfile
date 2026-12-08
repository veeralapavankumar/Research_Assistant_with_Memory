# NOT BUILT OR RUN in the environment where this project was developed (no Docker available there).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv/app

# DejaVu gives the PDF export Unicode (non-Latin) glyphs.
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY frontend ./frontend

RUN useradd --create-home appuser && mkdir -p /data/chroma_db /data/sessions && chown -R appuser /data
USER appuser

ENV CHROMA_PERSIST_DIRECTORY=/data/chroma_db SESSIONS_DB_PATH=/data/sessions/sessions.db
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
