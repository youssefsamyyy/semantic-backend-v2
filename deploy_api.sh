#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID=${PROJECT_ID:-al-qahera-news}
REGION=${REGION:-us-central1}
SERVICE_NAME=${SERVICE_NAME:-aqn-face-visual-search-api}
IMAGE="gcr.io/${PROJECT_ID}/${SERVICE_NAME}"


gcloud config set project "$PROJECT_ID"
gcloud builds submit --tag "$IMAGE"
gcloud run deploy "$SERVICE_NAME" \
  --image "$IMAGE" \
  --region "$REGION" \
  --platform managed \
  --allow-unauthenticated \
  --memory 4Gi \
  --cpu 2 \
  --timeout 900 \
  --set-env-vars PROJECT_ID="$PROJECT_ID",REGION="$REGION",VIDEO_BUCKET_NAME="${VIDEO_BUCKET_NAME:-aqn_archive}",VIDEO_PREFIX="${VIDEO_PREFIX:-videos/}"
