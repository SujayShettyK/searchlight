"""One-time Twilio setup for browser calls (Voice JavaScript SDK -> TwiML App).

Creates, if not already in .env:
  * an API key (TWILIO_API_KEY / TWILIO_API_SECRET) to sign short-lived browser tokens
  * a TwiML App (TWILIO_TWIML_APP_SID) whose voice URL receives browser calls
The secret is written to .env only; nothing secret is printed. The app's URLs are
pointed at the current public address each run by scripts/run_local.sh.
"""

from __future__ import annotations

import os
from pathlib import Path

from twilio.rest import Client

ENV = Path(__file__).resolve().parent.parent / ".env"


def read_env() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in ENV.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("\"'")
    return out


def main() -> None:
    env = read_env()
    client = Client(env["TWILIO_ACCOUNT_SID"], env["TWILIO_AUTH_TOKEN"])
    additions: list[str] = []
    if not env.get("TWILIO_API_KEY"):
        key = client.new_keys.create(friendly_name="searchlight-browser-calls")
        additions += [f"TWILIO_API_KEY={key.sid}", f"TWILIO_API_SECRET={key.secret}"]
        print("created API key", key.sid)
    else:
        print("API key already set", env["TWILIO_API_KEY"])
    if not env.get("TWILIO_TWIML_APP_SID"):
        app = client.applications.create(
            friendly_name="searchlight-browser-calls",
            voice_url="https://example.invalid/twilio/client",
            voice_method="POST",
        )
        additions.append(f"TWILIO_TWIML_APP_SID={app.sid}")
        print("created TwiML App", app.sid)
    else:
        print("TwiML App already set", env["TWILIO_TWIML_APP_SID"])
    if additions:
        with ENV.open("a") as f:
            f.write("\n" + "\n".join(additions) + "\n")
        os.chmod(ENV, 0o600)
        print("wrote", len(additions), "settings to .env")


if __name__ == "__main__":
    main()
