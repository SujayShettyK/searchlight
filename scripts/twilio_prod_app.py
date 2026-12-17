"""Create (once) the production TwiML App and point it at the deployed server.

Production gets its own TwiML App so that local runs (scripts/run_local.sh repoints the
development app at a temporary tunnel) never move the public site's calls. Prints the
app's SID; nothing secret is printed.

    uv run python scripts/twilio_prod_app.py https://searchlight-123.us-central1.run.app
"""

from __future__ import annotations

import sys

from twilio.rest import Client
from twilio_setup import read_env  # same folder

NAME = "searchlight-prod"


def main(base: str) -> None:
    env = read_env()
    client = Client(env["TWILIO_ACCOUNT_SID"], env["TWILIO_AUTH_TOKEN"])
    apps = client.applications.list(friendly_name=NAME, limit=1)
    app = apps[0] if apps else client.applications.create(friendly_name=NAME)
    app.update(
        voice_url=f"{base}/twilio/client",
        voice_method="POST",
        status_callback=f"{base}/twilio/client-status",
        status_callback_method="POST",
    )
    # Calling the demo number back plays a short explanation (server.py: /twilio/inbound).
    number = env.get("TWILIO_FROM_NUMBER", "")
    for n in client.incoming_phone_numbers.list(phone_number=number, limit=1) if number else []:
        n.update(voice_url=f"{base}/twilio/inbound", voice_method="POST")
    print(app.sid)


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
