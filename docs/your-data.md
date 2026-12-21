# Your data

Everything that crosses the network, so you can check it rather than trust it.

## With your own server (`base_url=`)

When your code talks to a server you named, **nothing is sent to Oragon**:
no check-in, no engine download, no update or message checks.

- Requests go only to the server you named. If that is a cloud API, your
  prompts go to that cloud; with a server on your machine or network, they
  stay there.
- To learn what the server can do, the SDK reads its model list and, where the
  runtime has them, its own information routes (for example Ollama's model
  details). `oragon doctor` and `base_url="auto"` check the usual local ports
  on this machine. Nothing else is contacted.
- What the server can do is kept in Oragon's data folder for a day, so the
  questions are not asked again on every start.
- The `oragon` command itself (`oragon doctor`, `oragon bench` and the rest)
  reads Oragon's messages once a day whatever it is pointed at (see the table
  below). Your code calling the SDK does not.

## With Oragon's engine

Your prompts, answers and audio never leave the machine, and they are never
used to train anyone's model. The exceptions are ones you choose: `--tunnel`
publishes your API through a relay, and a phone call travels over the phone
network (see the table). No crash reports, and no record of what you ask.

This is everything else the SDK sends or fetches:

| What | When | What it carries |
|---|---|---|
| **Free tier check-in** | About once a week, in the background, never in the way of a request | A device ID (a one-way hash, not the machine's own identifier), usage counts (chat requests and tokens, minutes of speech and the number of words transcribed, never the words), and what kind of machine it is (for example whether it is a server or a laptop). Never a hostname, an address or a serial number |
| **Speech start** | Each time speech starts | A short check with Oragon's server, which is why speech needs the internet to start. Nothing about the audio |
| **Engine download** | Once, the first time an engine is needed, and only where the package does not carry it (the macOS and Linux packages carry the free engine; a paid plan's engine is always downloaded) | Asks Oragon's server for the engine of the SDK's own version for this platform, then downloads it, checked against its hash |
| **NVIDIA support** | Once, only on a machine with an NVIDIA card | Downloads the engine's NVIDIA module, checked against its hash |
| **Model downloads** | The first time you use a model | Incoming only. An open model comes from its publisher (for example Hugging Face), at the exact file Oragon signed; Oragon's own models come from Oragon |
| **Oragon's model list** | When a name from it is needed: `oragon models`, the speech model, an Oragon model not yet on disk | A request for the list; nothing about you |
| **Update check** | At most once a day, at the first speech call, in the background | Asks whether a newer release of the installed speech model exists, and says so in the log. It never replaces a model on its own |
| **Oragon's messages** | At most once a day, in the background | Oragon's current wording for errors and warnings, and any announcements. Sends nothing but the SDK version, and uses only what Oragon signed. An announcement is logged once per computer. `ORAGON_ANNOUNCEMENTS=0` turns announcements off |
| **Licence check-in** | Only with a paid licence: when a machine first starts with a key or device token, then at most once a day | The licence key, usage counts (never content) in batches of up to 5,000 lines, a device ID, and deployment figures per five-minute period (requests answered and declined, cache and GPU fullness, latency percentiles, and the machine's hostname) |
| **Model trials** | Only while you try one of Oragon's own chat models on a free account | A short check with Oragon's server for each request, carrying token counts, never the prompt or the answer |
| **Tunnel** | Only with `--tunnel` | Downloads Cloudflare's `cloudflared` once (pinned, hash-checked), which connects out to Cloudflare's relay. Your API traffic, prompts and answers included, then travels through it to whoever has the link. `ORAGON_TUNNEL=0` in the system environment switches tunnels off for a fleet |
| **Phone calls** | Only on a paid plan, when the engine answers or places calls through Twilio, Telnyx, Vonage or a SIP trunk | The call's audio, both ways, travels over that provider's network, as any phone call's does. Placing a call asks the provider's API with your account's credentials, and tool calls during a call go to the webhook you name. Browser calls connect the browser and the engine directly, through a STUN or TURN server only if you name one |

Every request goes over HTTPS, so the server sees the address it comes from.
[tests/test_no_unexpected_traffic.py](../tests/test_no_unexpected_traffic.py)
refuses every connection beyond the machine and checks that nothing else
goes out.

## Offline and air-gapped

- **`ORAGON_AUTO_DOWNLOAD=0`** keeps the SDK off the network on its own: no
  downloads, no model-list read, no update check, no messages read. A command
  you run still goes online, because you asked: `oragon download`, `oragon
  import`, `oragon models`, `--tunnel`. The check-ins that free use and a
  licence run on are not downloads, and continue.
- **A paid licence** works offline for its whole validity, so an air-gapped
  site is fully supported with one. [air-gapped.md](air-gapped.md) covers the
  install.
- **The free tier is not air-gapped.** Free chat and speech work offline for
  about 10 days between check-ins (37 once connected to a free account), and
  speech needs the internet each time it starts.

## On your own machine

Every request is also summarized on your own machine (timings, token counts,
models, error codes), never prompts or answers, and never uploaded:

```sh
oragon stats             # last 7 days
oragon obs clear         # delete the local record
```

`ORAGON_OBSERVABILITY=0` turns local recording off.
