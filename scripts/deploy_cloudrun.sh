#!/usr/bin/env bash
# Deploy Searchlight to Cloud Run in the personal project searchlight-hack-2423.
#
#   scripts/deploy_cloudrun.sh            # trial Twilio account (turn-by-turn speech)
#   TRIAL=0 scripts/deploy_cloudrun.sh    # upgraded account (ConversationRelay), and
#                                          # visitors may ring their own phone (25 calls a day)
#
# Keyless: the service runs as its own service account (Gemini on Vertex AI); the two
# Twilio secrets live in Secret Manager. Billing is per request (scales to zero when
# nobody is using it); one instance holds every search in memory.
set -euo pipefail
export CLOUDSDK_CONFIG="$HOME/.config/gcloud-searchlight"   # never the work account
PROJECT=searchlight-hack-2423 REGION=us-central1 SERVICE=searchlight
SA="searchlight-run@$PROJECT.iam.gserviceaccount.com"
cd "$(dirname "$0")/.."
env_get() { grep -E "^$1=" .env | head -1 | cut -d= -f2- | tr -d "\"'"; }

gcloud config set project "$PROJECT" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com aiplatform.googleapis.com \
  cloudresourcemanager.googleapis.com iam.googleapis.com
# Charge gcloud's own API calls to this project's quota: gcloud's shared default quota
# is often exhausted (RESOURCE_EXHAUSTED on IAM steps).
export CLOUDSDK_BILLING_QUOTA_PROJECT="$PROJECT"

# The service's identity: may call Gemini on Vertex AI and read the two secrets.
gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 ||
  gcloud iam service-accounts create searchlight-run --display-name "Searchlight on Cloud Run"
gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$SA" \
  --role roles/aiplatform.user --condition=None >/dev/null
for NAME in TWILIO_AUTH_TOKEN TWILIO_API_SECRET; do
  SECRET=$(echo "$NAME" | tr 'A-Z_' 'a-z-')
  if ! gcloud secrets describe "$SECRET" >/dev/null 2>&1; then
    gcloud secrets create "$SECRET" --replication-policy automatic
    env_get "$NAME" | tr -d '\n' | gcloud secrets versions add "$SECRET" --data-file=- >/dev/null
  fi
  gcloud secrets add-iam-policy-binding "$SECRET" --member "serviceAccount:$SA" \
    --role roles/secretmanager.secretAccessor >/dev/null
done

NUMBER=$(gcloud projects describe "$PROJECT" --format 'value(projectNumber)')
URL="https://$SERVICE-$NUMBER.$REGION.run.app"
APP=$(uv run python scripts/twilio_prod_app.py "$URL")

gcloud run deploy "$SERVICE" --source . --region "$REGION" --quiet \
  --service-account "$SA" --allow-unauthenticated \
  --max-instances 1 --min-instances 0 --cpu 2 --memory 2Gi \
  --timeout 3600 --concurrency 80 --session-affinity \
  --set-env-vars "PUBLIC_URL=$URL,SEARCHLIGHT_VERTEX_PROJECT=$PROJECT,SEARCHLIGHT_VERTEX_LOCATION=global,SEARCHLIGHT_GEMINI_MODEL=$(env_get SEARCHLIGHT_GEMINI_MODEL),SEARCHLIGHT_GEMINI_THINKING=off,TWILIO_ACCOUNT_SID=$(env_get TWILIO_ACCOUNT_SID),TWILIO_API_KEY=$(env_get TWILIO_API_KEY),TWILIO_TWIML_APP_SID=$APP,SEARCHLIGHT_TWILIO_TRIAL=${TRIAL:-1},SEARCHLIGHT_PROXY_HOPS=1,TWILIO_FROM_NUMBER=$(env_get TWILIO_FROM_NUMBER),SEARCHLIGHT_ALLOW_PHONE_CALLS=$([ "${TRIAL:-1}" = 0 ] && echo 1 || echo 0),SEARCHLIGHT_REAL_CALLS_PER_DAY=25" \
  --set-secrets "TWILIO_AUTH_TOKEN=twilio-auth-token:latest,TWILIO_API_SECRET=twilio-api-secret:latest"

curl -sf "$URL/health" && echo && echo "Live at $URL"   # /healthz is reserved on Cloud Run
