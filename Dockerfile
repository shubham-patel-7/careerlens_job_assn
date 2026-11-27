FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    CAREERLENS_DB=/app/data/careerlens.db
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home app && mkdir -p data .cache && chown app data .cache
USER app
COPY --chown=app careerlens careerlens
COPY --chown=app docker-entrypoint.sh .

# Build-time run: downloads the embedding model into the image and builds a first copy of the job data,
# so the first start is fast. At start-up the entrypoint refreshes it (incremental, no duplicates).
RUN python -m careerlens.refresh

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request,os;urllib.request.urlopen('http://localhost:%s/health'%os.environ.get('PORT','8000'))"
CMD ["sh", "docker-entrypoint.sh"]
