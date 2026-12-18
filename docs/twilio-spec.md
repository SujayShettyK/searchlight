# Twilio facts this design depends on

Taken from twilio.com docs on 13 Dec 2026. Items marked **unconfirmed** need a live test before we rely on them.

## ConversationRelay
- **TwiML.** `<Connect action=…><ConversationRelay url="wss://…" …><Language …/><Parameter name value/></ConversationRelay></Connect>`.
- **Attributes we use:**
  - `dtmfDetection="true"`
  - `interruptible="any"`, `interruptSensitivity="medium"`
  - `reportInputDuringAgentSpeech="speech"`: the default, `none`, dropped the first words of a reply given just after our question (tested on real calls, 17–18 Dec 2026)
  - Not `turnDetection`: on a real call it returned nothing for a short answer, twice. When nothing comes back, the server asks again after a silence
  - `ttsProvider` (ElevenLabs is the default) and `voice`
  - `transcriptionProvider` (Deepgram `nova-3-general` is the default)
  - `hints`
  - `language`, plus `<Language>` for Spanish
  - `<Parameter>`, which arrives as `customParameters` in `setup`
- **Messages Twilio sends:** `setup`, `prompt` (`voicePrompt`, `lang`, `last`), `dtmf`, `interrupt` (`utteranceUntilInterrupt`, `durationUntilInterruptMs`), `info`, `error`.
- **Messages we send:**
  - `text` (`token`, `last`, `lang`, `interruptible`, `preemptible`): Twilio accepts one message per LLM token; Searchlight sends each scripted line whole, as one message with `last:true`
  - `play`
  - `sendDigits` (`0-9 w # *`): **this is how we get through business phone menus**
  - `language`, `config`, `hints`
  - `end` (`handoffData`)
- **Errors:** a malformed message gives error 64107. Ten in a row close the socket.
- **Dropped WebSocket:** with `applicationReconnect=false` (the default), the call fails.
- **Verifying Twilio:** the WebSocket handshake carries `X-Twilio-Signature`. Validate it with `RequestValidator.validate(wss_url, {}, sig)`, retrying with a trailing `/`.

## Voicemail / answering machines
- Use `calls.create(machine_detection="DetectMessageEnd", async_amd=True, async_amd_status_callback=…)`.
- **What the callback reports:** `AnsweredBy` is one of `human`, `machine_end_beep`, `machine_end_silence`, `machine_end_other`, `fax` or `unknown`.
- **Cost:** $0.0075 per call.
- **Timeout:** raise `machine_detection_timeout` above 30 s for business voicemail.
- **Voicemail plan:**
  1. When the callback says `machine_end_*`, send `{"type":"end","handoffData":"{\"reason\":\"voicemail\"}"}`.
  2. Twilio then requests the `<Connect action>` URL with `HandoffData`, and we return `<Say>` + `<Hangup/>`.
- **Unconfirmed:** that async AMD works together with ConversationRelay, and that Twilio runs the TwiML returned from the action URL. Test both.
- Don't send a `welcomeGreeting`. The agent speaks first once a human says hello, so the greeting doesn't play into voicemail.

## Limits
- **Calls per second:** 1 by default for outbound; anything above is queued, not rejected. Self-serve up to 30 in Console → Voice → Settings, which needs a Business Profile.
- **Trial accounts:** **ConversationRelay and `<Stream>` are blocked**. Also limited to 5 concurrent calls, 10 minutes per call, 75 minutes in total, and verified numbers only.
- **ConversationRelay concurrency:** no published limit. Error 64109 means "max concurrent sessions temporarily reached", so retry with backoff.

## Prices (US)
- ConversationRelay: $0.07/min.
- Outbound voice: $0.014/min.
- AMD: $0.0075/call.
- So a 90-second call costs about $0.14.
