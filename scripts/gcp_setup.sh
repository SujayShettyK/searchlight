#!/usr/bin/env bash
# One-time Google Cloud setup for Searchlight (personal account, separate gcloud config).
#   scripts/gcp_setup.sh <project-id> <billing-account-id>
# Creates the project, links billing, enables Vertex AI, makes it the quota project for
# application-default credentials, and adds a small budget alert (an email, not a cap)
# in the billing account's own currency: BUDGET_AMOUNT (default 500 for INR, else 5).
set -euo pipefail
PROJECT="$1"; BILLING="$2"
export CLOUDSDK_CONFIG="${CLOUDSDK_CONFIG:-$HOME/.config/gcloud-searchlight}"

if ! gcloud projects describe "$PROJECT" >/dev/null 2>&1; then
  gcloud projects create "$PROJECT" --name="Searchlight hackathon"
fi
gcloud billing projects link "$PROJECT" --billing-account="$BILLING" >/dev/null
gcloud services enable aiplatform.googleapis.com billingbudgets.googleapis.com --project "$PROJECT"
gcloud config set project "$PROJECT" >/dev/null
gcloud auth application-default set-quota-project "$PROJECT" >/dev/null

CURRENCY=$(gcloud billing accounts describe "$BILLING" --format="value(currencyCode)")
AMOUNT="${BUDGET_AMOUNT:-$([ "$CURRENCY" = "INR" ] && echo 500 || echo 5)}"
NAME="Searchlight ${AMOUNT} ${CURRENCY} alert"
if ! gcloud billing budgets list --billing-account="$BILLING" --project "$PROJECT" \
     --format="value(displayName)" 2>/dev/null | grep -qx "$NAME"; then
  gcloud billing budgets create --billing-account="$BILLING" --project "$PROJECT" \
    --display-name="$NAME" --budget-amount="${AMOUNT}${CURRENCY}" \
    --filter-projects="projects/$PROJECT" \
    --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0
fi
echo "ready: $PROJECT"
