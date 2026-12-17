# Phone calls (paid engine)

The paid engine can answer a phone number with a voice agent. A caller rings
the number, the agent answers and talks, and the caller can talk over the
agent at any time to stop it. Calls come in through Twilio, Telnyx or
Vonage (sections below for Telnyx and Vonage).

Phone calls need the paid engine and a plan that includes voice calls. The
free engine answers these routes with `voice_door_unavailable` (in the SDK,
`PaidPlanRequiredError`).

## What you need

- A Twilio account and a phone number that can take voice calls.
- The account's **auth token** (Twilio console, Account info). The engine
  answers only requests that Twilio signed with it.
- A public **HTTPS** address that reaches the engine, such as
  `https://voice.example.com`. Twilio connects only to `wss://` for the
  call's audio, so put the engine behind a TLS proxy or tunnel that passes
  WebSocket connections through.
- A chat model, the speech model and the voice model on the engine's
  machine, as for any voice call.

## Start the engine

```bash
oragon-serve --model qwen2.5-1.5b \
    --listen-http 127.0.0.1:8080 --auth-token "$ORAGON_AUTH_TOKEN" \
    --twilio-auth-token-file /etc/oragon/twilio-auth-token \
    --twilio-public-url https://voice.example.com
```

| Setting | What it is |
|---|---|
| `--twilio-auth-token-file FILE` (or `ORAGON_TWILIO_AUTH_TOKEN`) | The account's auth token. Keep the file readable by the engine's user only. The engine never prints it. |
| `--twilio-public-url URL` (or `ORAGON_TWILIO_PUBLIC_URL`) | The address Twilio calls, with no path. Twilio signs the exact URL it called, so behind a proxy this must be the public address, not the engine's own. Without it the engine uses `https://` and the request's `Host`. |

The engine prints one line at start that names the webhook URL, or says why
phone calls are off.

The phone routes do not use the engine's `--auth-token`: Twilio cannot send
it. Twilio's signature is the check, and a request without a valid one is
refused with `invalid_signature`.

## Point the phone number at the engine

In the Twilio console, open the phone number, and under **Voice
configuration** set **A call comes in** to **Webhook**, method **HTTP POST**:

```
https://voice.example.com/v1/voice/twilio/twiml
```

The webhook URL may carry the call's settings:

| Query setting | Meaning |
|---|---|
| `greeting` | What the agent says when it answers |
| `voice` | One of the engine's voices, for example `af_heart` |
| `speed` | Speaking speed, `1.0` is normal |
| `turn` | `smart` (default) or `silence` |
| `interruptions` | `on` (default) or `off` |
| `instructions` | What the agent is told to do |
| `dtmf_interrupt` | Keypad keys that stop the agent at once, for example `0` or `*#` |
| `dtmf_text` | `on`: keys the caller presses go into the conversation (see below) |
| `webhook` | Your server's address for this number's calls, instead of `--voice-webhook` |

For example:

```
https://voice.example.com/v1/voice/twilio/twiml?voice=af_heart&greeting=Hello%2C%20how%20can%20I%20help%3F
```

Each name and value together must be under 500 characters (a Twilio limit).
Other query settings are ignored.

## The keypad

Every key the caller presses (`0` to `9`, `*`, `#`) is sent to your webhook
as a `dtmf` event. Two settings make keys act on the call:

- `dtmf_interrupt=0`: pressing `0` stops the agent at once, as talking over
  it does. Give several keys to have any of them stop it.
- `dtmf_text=on`: the keys pressed become the caller's turn, for example a
  booking number. `#` sends them; so does a pause of 3 seconds. The agent
  reads them as "Pressed on the keypad: 1234".

## Your webhook: call events and tools

A phone call has no app attached to show what happens or to run your tools.
Give the engine your server's address and a secret, and it sends both
there:

```bash
oragon-serve ... \
    --voice-webhook https://hooks.example.com/calls \
    --voice-webhook-secret-file /etc/oragon/webhook-secret \
    --voice-tools-file /etc/oragon/tools.json
```

| Setting | What it is |
|---|---|
| `--voice-webhook URL` (or `ORAGON_VOICE_WEBHOOK`) | Where every call's events and tool calls go. `https://` only, or `http://` on this machine. A call can name its own with the `webhook` setting. |
| `--voice-webhook-secret-file FILE` (or `ORAGON_VOICE_WEBHOOK_SECRET`) | The secret each request is signed with. Required with a webhook. Never printed. |
| `--voice-tools-file FILE` | The tools the agent may call on a phone call: a JSON list of tool definitions, as for chat. |

Each request is a JSON `POST` with `call` (Twilio's Call SID), `carrier`
and `type`:

| `type` | When | Other fields |
|---|---|---|
| `voice_ready` | The call is answered | `settings`, `voice` |
| `dtmf` | A key is pressed | `digit` |
| `turn_end` | The caller has finished speaking | `text`, `by` |
| `reply_text` | Words of the agent's answer, as the caller hears them | `text` |
| `interrupt` | The agent was stopped | `reason`: `words` or `dtmf` |
| `tool_call` | The agent wants a tool run | `call_id`, `name`, `args` |
| `call_status` | A call the engine placed rings, is answered or ends | `status` |
| `voice_notice`, `error` | Something to know | `code`, `message` |
| `voice_closed` | The call is over | `voice_seconds` |

Answer events with any `2xx`. Answer a `tool_call` within 10 seconds with
`{"result": ...}` (or any JSON, or plain text); the agent carries on from
it. No answer in time, or an error status, and the agent is told the tool
could not be run. Events for one call arrive in order.

Check every request before you trust it. The `Oragon-Signature` header is
`t=<unix time>,v1=<signature>`, where the signature is HMAC-SHA256 of
`<t>.<body>` with your secret, in hex:

```python
import hashlib, hmac, time

def from_my_engine(headers, body: bytes, secret: bytes) -> bool:
    parts = dict(p.split("=", 1) for p in headers["Oragon-Signature"].split(","))
    expected = hmac.new(secret, parts["t"].encode() + b"." + body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, parts["v1"]) and abs(time.time() - int(parts["t"])) < 300
```

## Place a call

The engine can ring a number and let the agent talk with whoever answers.
It needs the account SID as well, and the engine's own `--auth-token`:

```bash
oragon-serve ... --auth-token "$ORAGON_AUTH_TOKEN" \
    --twilio-auth-token-file /etc/oragon/twilio-auth-token \
    --twilio-account-sid ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx \
    --twilio-public-url https://voice.example.com
```

```bash
curl -s https://voice.example.com/v1/voice/dial \
    -H "Authorization: Bearer $ORAGON_AUTH_TOKEN" \
    -d '{"to": "+15550100", "from": "+15550199", "greeting": "Hello, this is the clinic."}'
```

answers `{"call_sid": "CA...", "status": "queued"}`. From Python:

```python
sid = client.voice.dial("+15550100", "+15550199", greeting="Hello, this is the clinic.")
```

`from` is one of your Twilio numbers. The other fields are the call
settings above, plus `tools` (tool definitions) and `webhook`. The call's
progress (`call_status`: `initiated`, `ringing`, `in-progress`,
`completed`, `busy`, `no-answer`, `failed`) goes to its webhook.

| Setting | What it is |
|---|---|
| `--twilio-account-sid SID` (or `ORAGON_TWILIO_ACCOUNT_SID`) | The account calls are placed from (Twilio console, Account info). |
| `--twilio-api-url URL` (or `ORAGON_TWILIO_API_URL`) | Twilio's API address for an account in another region. Default `https://api.twilio.com`. |

| Answer | What to do |
|---|---|
| `401 invalid_api_key` | Send the engine's token, and start the engine with `--auth-token`. |
| `502 dial_failed` | Twilio would not place it; the message says why (a number it does not take, an unverified caller ID). |
| `503 unavailable` | Placing calls is not set up, or Twilio could not be reached. |

## How many calls

The plan sets how many calls the engine answers at once and how many voice
minutes it has a month. A call beyond that is not taken: the caller hears
"Sorry, we cannot take your call right now. Please try again later." The same
line is said if the engine stops during a call.

## Check it

```bash
curl -s -o /dev/null -w "%{http_code}\n" -X POST https://voice.example.com/v1/voice/twilio/twiml
```

prints `403`: the request was not signed by Twilio, so it is refused. Then
ring the number.

| Answer | What to do |
|---|---|
| `403 invalid_signature` on Twilio's own requests | The auth token or the public URL does not match what Twilio used. Check `--twilio-public-url` against the webhook URL in the console, including `https`. |
| `403 voice_door_unavailable` | The engine is the free one, or the plan does not include voice calls. |
| `503 unavailable` | No auth token was given at start. |

## Telnyx

1. In the Telnyx portal, create a **TeXML Application**. Set its voice URL
   to `https://voice.example.com/v1/voice/telnyx/texml`, method POST, and
   assign your number to it. The call settings above may go on the URL's
   query, as for Twilio.
2. Copy the account's public key (Mission Control, **Keys & Credentials**,
   Public Key) to a file readable by the engine's user only.
3. Start the engine with it:

```bash
oragon-serve ... --voice-public-url https://voice.example.com \
    --telnyx-public-key-file /etc/oragon/telnyx-public-key
```

| Setting | What it is |
|---|---|
| `--telnyx-public-key-file FILE` (or `ORAGON_TELNYX_PUBLIC_KEY`) | The public key Telnyx signs requests with. The engine answers only requests it signed in the last 5 minutes. |
| `--voice-public-url URL` (or `ORAGON_VOICE_PUBLIC_URL`) | The address Telnyx and Vonage call, with no path. Without it the engine uses `https://` and the request's `Host`. |

Keys, tools and the webhook work as for Twilio; `call` in the webhook's
requests is Telnyx's call control ID.

## Vonage

1. In the Vonage dashboard, create an application with **Voice** on. Set
   its Answer URL to `https://voice.example.com/v1/voice/vonage/answer` and
   its Event URL to `https://voice.example.com/v1/voice/vonage/event`, both
   HTTP POST, and turn on signed webhooks. Link your number to it. The call
   settings above may go on the Answer URL's query.
2. Copy the account's **signature secret** (API settings) to a file
   readable by the engine's user only.
3. Start the engine with it:

```bash
oragon-serve ... --voice-public-url https://voice.example.com \
    --vonage-signature-secret-file /etc/oragon/vonage-signature-secret
```

| Setting | What it is |
|---|---|
| `--vonage-signature-secret-file FILE` (or `ORAGON_VONAGE_SIGNATURE_SECRET`) | The secret Vonage signs requests with. The engine answers only requests it signed in the last 5 minutes. Never printed. |

The call's audio travels at 16 kHz. `call` in the webhook's requests is
Vonage's call UUID.

| Answer | What to do |
|---|---|
| `403 invalid_signature` on the carrier's own requests | The key or secret does not match the account, or the machine's clock is more than 5 minutes off. |
| `503 unavailable` | The carrier's key or secret was not given at start. |

## A SIP trunk

The engine can take calls straight from a SIP trunk (a carrier's, or your
own phone system's), with no webhook in between. It listens for SIP on UDP
and takes the call's audio as RTP in G.711 (PCMU or PCMA).

1. Give the engine a UDP port for SIP (usually 5060) and a range of UDP
   ports for the calls' audio, and open both to the trunk in your firewall.
2. Ask your trunk provider for the addresses its calls come from, and point
   your numbers at `sip:<number>@<this machine's public address>:5060`.
   If the trunk asks you to register instead, use `--sip-register` below.
3. Start the engine:

```bash
oragon-serve ... --sip-listen 0.0.0.0:5060 \
    --sip-allow 203.0.113.0/24 --sip-public-ip 198.51.100.20 \
    --sip-rtp-ports 10000-10999 \
    --sip-call-settings "greeting=Hello%2C%20how%20can%20I%20help%3F&dtmf_interrupt=0"
```

| Setting | What it is |
|---|---|
| `--sip-listen ADDR` (or `ORAGON_SIP_LISTEN`) | The UDP address SIP comes in on. |
| `--sip-allow RANGE` (or `ORAGON_SIP_ALLOW`, comma-separated) | The trunk's addresses, such as `203.0.113.0/24`. Repeat for more. Requests from any other address get no answer at all. Required unless you register. |
| `--sip-public-ip IP` (or `ORAGON_SIP_PUBLIC_IP`) | This machine's address as the trunk sees it, when it is behind a NAT. |
| `--sip-rtp-ports LOW-HIGH` (or `ORAGON_SIP_RTP_PORTS`) | The UDP ports for the calls' audio, one per call. Without it, any free port. |
| `--sip-call-settings QUERY` (or `ORAGON_SIP_CALL_SETTINGS`) | Every SIP call's settings, written as a webhook URL's query (the table above). |
| `--sip-register sip:USER@HOST` (or `ORAGON_SIP_REGISTER`) | Register with the trunk and keep the registration fresh. The trunk's own address is then let in. |
| `--sip-username USER` (or `ORAGON_SIP_USERNAME`) | The user name for registering, when it is not the one in `--sip-register`. |
| `--sip-password-file FILE` (or `ORAGON_SIP_PASSWORD`) | The password for registering. Never printed. |

Keys work as for Twilio: telephone events in the audio, or SIP INFO. The
webhook and tools work as for Twilio; `call` in the webhook's requests is
the SIP Call-ID and `carrier` is `sip`.

What the SIP door does not do: SIP over TCP or TLS, encrypted audio (SRTP;
an offer of it is refused with `488`), codecs other than G.711, video, and
placing calls over SIP. Keep the trunk on a private link or a VPN when the
audio must be encrypted on the way. `--sip-allow` checks where a request
says it came from, which UDP does not prove: also let only the trunk's
addresses through your firewall to the SIP port.

| Answer to the trunk | What to do |
|---|---|
| No answer at all | The trunk's address is not on `--sip-allow`. The engine's log names the address once. |
| `403`, Warning `voice_door_unavailable` | The engine is not the paid one, or the plan does not include voice calls. |
| `486`, Warning `voice_call_limit` | As many calls are open as the plan takes. |
| `488` | The trunk offered no G.711 audio, or offered SRTP. |
| `503`, Warning `voice_unavailable` | The engine lacks a model a call needs. |
