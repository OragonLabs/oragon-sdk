# Browser calls (paid engine)

The paid engine can hold a voice call with a web page. The visitor talks,
the agent answers out loud, and the visitor can talk over the agent at any
time to stop it. Speakers work: the visitor does not need headphones.

The page uses the JavaScript helper's `connectVoice` ("Voice calls in a
browser" in [js/README.md](../js/README.md)). The call itself runs on the
engine, over WebRTC: the visitor's microphone and the agent's voice travel as
audio, and the call's events travel beside them.

Browser calls need the paid engine and a plan that includes voice calls. The
free engine answers these routes with `voice_door_unavailable` (in the
SDKs, `PaidPlanRequiredError`).

## What you need

- A chat model, the speech model and the voice model on the engine's
  machine, as for any voice call.
- An HTTPS address for the page. Browsers give a page the microphone only
  over HTTPS (or on `localhost`).
- UDP from the visitors' browsers to the engine's machine: each call uses one
  UDP port. Open the range you choose with `--webrtc-udp-ports` in the
  firewall.
- For visitors behind a strict firewall or NAT: a TURN server (see below).

## How a call starts

1. Your backend asks the engine for a **call token**, with the engine's own
   token:

   ```bash
   curl -s https://voice.example.com/v1/voice/webrtc/token \
       -H "Authorization: Bearer $ORAGON_AUTH_TOKEN" \
       -d '{"voice": "af_heart", "instructions": "You are the shop assistant."}'
   ```

   ```json
   {"token": "oct1....", "expires_at": 1765900000,
    "ice_servers": [{"urls": ["stun:stun.example.com:3478"]},
                    {"urls": ["turn:turn.example.com:3478"], "username": "...", "credential": "..."}]}
   ```

2. Your backend hands `token` and `ice_servers` to the page.
3. The page calls `connectVoice({url, token, iceServers: ice_servers})`.

The engine's own token never reaches the browser.

### Why call tokens

A web page cannot keep a secret: anything it holds, a visitor can read. If
the page held the engine's token, anyone could copy it and use the engine for
anything. A call token can only open one call:

- it is good for one call, and refused if used again;
- it expires, by default after 2 minutes and at most after 15
  (`"expires_in"` in seconds);
- it opens a call and nothing else: no chat, no transcription, no new tokens.

Settings sent with the token request (`voice`, `speed`, `turn`,
`interruptions`, `instructions`, `greeting`, `history`, `tools`) are fixed by
the token: the page's own settings are then ignored, so a visitor cannot
change the agent's instructions. A token asked for with no settings takes
the page's.

The engine's own token is still taken for an offer, for a page you serve
yourself to people you trust (an internal tool, a test page).

### Minting tokens without asking the engine

Several engines behind one address, or a backend that should not call the
engine for each visitor, can share a secret instead. Give every engine the
same secret file:

```bash
--webrtc-token-secret-file /etc/oragon/webrtc-token-secret
```

and mint tokens in your backend: `oct1.` + the claims as base64url JSON, then
`.` and the HMAC-SHA256 of everything before that dot, keyed by the secret,
in base64url (no padding). The claims are `exp` (expiry, seconds since
1970, at most 15 minutes ahead), `jti` (a name used once, up to 128
characters) and, optionally, `call` (the call's settings, as above).

```python
import base64, hashlib, hmac, json, secrets, time

def call_token(secret: bytes, **settings) -> str:
    claims = {"exp": int(time.time()) + 120, "jti": secrets.token_hex(16)}
    if settings:
        claims["call"] = settings
    b64 = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()
    signed = "oct1." + b64(json.dumps(claims).encode())
    return signed + "." + b64(hmac.new(secret, signed.encode(), hashlib.sha256).digest())
```

Without a secret file the engine makes its own at start: its token route
works, and its tokens stop working when it restarts.

## Start the engine

```bash
oragon-serve --model qwen2.5-1.5b \
    --listen-http 0.0.0.0:8080 --auth-token "$ORAGON_AUTH_TOKEN" \
    --allowed-origin https://shop.example.com \
    --webrtc-udp-ports 50000-50199 \
    --webrtc-ice-server stun:turn.example.com:3478 \
    --webrtc-ice-server turn:turn.example.com:3478 \
    --webrtc-turn-secret-file /etc/oragon/turn-secret
```

| Setting | What it is |
|---|---|
| `--allowed-origin URL` | A site whose pages may call the engine, such as `https://shop.example.com`. Repeat for more. A page on a site not listed cannot read the engine's answer. Not needed for a page the engine's own address serves. |
| `--webrtc-udp-ports LOW-HIGH` (or `ORAGON_WEBRTC_UDP_PORTS`) | The UDP ports calls use, one per call. Default: any free port. |
| `--webrtc-public-ip IP` (or `ORAGON_WEBRTC_PUBLIC_IP`) | The machine's public address, when it sits behind a NAT (most cloud servers have a private address). Default: the address the browser reached the engine at. |
| `--webrtc-ice-server URL` (or `ORAGON_WEBRTC_ICE_SERVERS`, comma-separated) | A STUN or TURN server for browsers, `stun:`, `turn:` or `turns:`. Repeat for more. Handed out with each token. |
| `--webrtc-turn-secret-file FILE` (or `ORAGON_WEBRTC_TURN_SECRET`) | The TURN server's shared secret. Each token comes with TURN credentials of its own that expire after 6 hours. |
| `--webrtc-turn-username NAME` and `--webrtc-turn-password-file FILE` (or `ORAGON_WEBRTC_TURN_USERNAME`, `ORAGON_WEBRTC_TURN_PASSWORD`) | One TURN username and password for every visitor, for a TURN service that gives you fixed ones. |
| `--webrtc-token-secret-file FILE` (or `ORAGON_WEBRTC_TOKEN_SECRET`) | The secret call tokens are signed with (above). |

Keep secret files readable by the engine's user only. The engine never
prints a secret, a token or a TURN password.

The engine prints one line at start that names the routes, or nothing when
the plan does not include voice calls.

## TURN: visitors behind strict firewalls

Most browsers reach the engine directly. Some networks (offices, hotels,
some mobile carriers) let only web traffic out, and a browser there cannot
reach the engine's UDP port. For those visitors the call goes through a
TURN server, which relays it.

- Run a TURN server (coturn is the usual one) or use a TURN service, on an
  address the browsers can reach, ideally with `turns:` on port 443 as well.
- With coturn, set `use-auth-secret` and `static-auth-secret`, and give the
  engine the same secret with `--webrtc-turn-secret-file`. Visitors then get
  credentials that expire, never the secret.
- The TURN server must be able to reach the engine's UDP ports.

Without TURN, a visitor behind such a network gets a call that does not
connect: `connectVoice` rejects and says that a TURN server is needed.

## How many calls

The plan sets how many calls the engine holds at once and how many voice
minutes it has a month. An offer beyond that is refused with
`voice_call_limit` (429; in the helper, `VoiceCallLimitError`, which may be
retried once a call ends).

## Check it

```bash
curl -s -o /dev/null -w "%{http_code}\n" -X POST https://voice.example.com/v1/voice/webrtc/offer
```

prints `401`: the request carried no token. Then open your page and call.

| Answer | What to do |
|---|---|
| `401 invalid_call_token` | The token expired, was used already, or was signed with another secret. Ask for a new one for each call. |
| `401 invalid_api_key` | No token, or the engine's token is wrong. |
| `403 voice_door_unavailable` | The engine is the free one, or the plan does not include voice calls. |
| `403 forbidden` on the page's request | The page's site is not named with `--allowed-origin`. |
| `503 voice_unavailable` | A model a call needs is missing on the engine's machine. |
| The call never connects | UDP is blocked between the browser and the engine: open `--webrtc-udp-ports`, set `--webrtc-public-ip` behind a NAT, or add a TURN server. |
