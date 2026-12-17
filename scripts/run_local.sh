#!/usr/bin/env bash
# Run Searchlight locally with real Twilio browser calls.
#   scripts/run_local.sh            # trial account: turn-by-turn speech (Gather + Say)
#   TRIAL=0 scripts/run_local.sh    # upgraded account: ConversationRelay (streaming)
# Opens a temporary public URL (cloudflared), points the TwiML App at it, starts the
# server with Twilio signature checks on, and prints the link to open.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
PORT="${PORT:-8080}"; TRIAL="${TRIAL:-1}"
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is already in use: Searchlight is probably already running."
  echo "Use that one, or stop it first (Ctrl-C in its terminal). Nothing was changed."
  exit 1
fi
LOG=$(mktemp -t searchlight-tunnel)
cloudflared tunnel --url "http://localhost:$PORT" --no-autoupdate > "$LOG" 2>&1 &
TUNNEL=$!
trap 'kill $TUNNEL ${SERVER:-} 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do
  URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$LOG" | head -1 || true)
  [ -n "$URL" ] && break; sleep 1
done
[ -n "${URL:-}" ] || { echo "tunnel did not start"; cat "$LOG"; exit 1; }
uv run python - "$URL" <<'PY'
import os, sys
from twilio.rest import Client
url = sys.argv[1]
Client(os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"]).applications(
    os.environ["TWILIO_TWIML_APP_SID"]
).update(voice_url=f"{url}/twilio/client", voice_method="POST",
         status_callback=f"{url}/twilio/client-status", status_callback_method="POST")
print("TwiML App ->", url)
PY
PUBLIC_URL="$URL" SEARCHLIGHT_TWILIO_TRIAL="$TRIAL" uv run uvicorn searchlight.live.server:app \
  --port "$PORT" --log-level warning &
SERVER=$!
for _ in $(seq 1 60); do curl -sf "localhost:$PORT/healthz" >/dev/null && break; sleep 1; done
curl -s "localhost:$PORT/healthz"; echo
echo
echo "Open http://localhost:$PORT  (or /family). Keep 'Take a call in the browser' ticked."
echo "Ctrl-C stops the server and the tunnel."
wait $SERVER
