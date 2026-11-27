#!/bin/sh
# Refresh job data (incremental; a failed download changes nothing), then serve. Render sets $PORT.
python -m careerlens.refresh || echo "refresh failed; serving the data already on disk"
exec uvicorn --factory careerlens.api:create_app --host 0.0.0.0 --port "${PORT:-8000}"
