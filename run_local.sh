#!/usr/bin/env bash
set -euo pipefail
export PROJECT_ID=${PROJECT_ID:-al-qahera-news}
export REGION=${REGION:-us-central1}
export VIDEO_BUCKET_NAME=${VIDEO_BUCKET_NAME:-aqn_archive}
export VIDEO_PREFIX=${VIDEO_PREFIX:-videos/}
python 03_search_api.py
