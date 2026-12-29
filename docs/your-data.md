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

**From 0.1.16 the engine asks first,** on the free tier and on every paid plan,
and does not start until someone has agreed:

| Where | How to agree |
|---|---|
| For your whole account | Sign in at [sdk-app.oragonlabs.com/login](https://sdk-app.oragonlabs.com/login) and agree once. Its key then works on every computer. New accounts agree at sign-up |
| At a terminal | Answer the question. A yes is remembered, and saved to your account when its key is in use |
| On a server, container or notebook | Use the key of an account that agreed, or set `ORAGON_CHECKIN=1` |

`ORAGON_CHECKIN=0` sends no usage, and the engine does not run, on any plan:
your code gets `CheckinConsentError`. The full list, with what each part is for:
[sdk-app.oragonlabs.com/docs/data](https://sdk-app.oragonlabs.com/docs/data).

A paid plan's machines send more than free ones. An account that agreed only to
the free list keeps running when it buys a plan, and the plan's records stay on
the machine until the account agrees to them.

This is everything else the SDK sends or fetches:

| What | When | What it carries |
|---|---|---|
| **Free tier check-in** | Once someone has agreed: at a computer's first start, once more soon after its first chat, then about once a week, and when free speech needs it | A one-way hash of the machine's ID, never the ID itself; usage counts (chat requests and tokens, minutes of speech and the number of words transcribed, never the words); requests and tokens for each Oragon catalogue model (a model file of your own is counted as "own-model", never by its name); the operating system and engine version; and your account key, if you set one. Oragon keeps a one-way hash of the network it came from, never the address. Never a hostname or a serial number |
| **Agreement check** | When an engine starts with an account key whose agreement this computer has not heard of yet | The key alone. The answer is whether the account agreed; a yes is remembered. A yes given at the terminal is saved to the account the same way |
| **Engine download** | Once, the first time an engine is needed, and only where the package does not carry it (the macOS and Linux packages carry the free engine; a paid plan's engine is always downloaded) | Asks Oragon's server for the engine of the SDK's own version for this platform, then downloads it, checked against its hash |
| **Engine updates** (from 0.1.18) | At most once a day, in the background, while Oragon's engine is in use; not in a container unless you ask | Reads the list of newer engines Oragon signed, sending the SDK version and nothing about you or this machine. A newer engine that works with your SDK is downloaded, checked against its hash, and runs from your program's next start; the log says so. `ORAGON_ENGINE_UPDATES=tell` only tells you, `=0` turns this off, and `ORAGON_ENGINE_VERSION` keeps one engine |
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
  downloads, no model-list read, no update check, no engine updates, no messages
  read. A command
  you run still goes online, because you asked: `oragon download`, `oragon
  import`, `oragon models`, `--tunnel`. The check-ins that free use and a
  licence run on are not downloads, and continue.
- **A paid licence** works offline for its whole validity, so an air-gapped
  site is fully supported with one. Set `ORAGON_CHECKIN=1` there: the engine
  needs an agreement on every plan, and cannot ask your account offline. [air-gapped.md](air-gapped.md) covers the
  install.
- **The free tier is not air-gapped.** Free chat and speech work offline for
  about 10 days between check-ins (37 once connected to a free account); the
  first use needs the internet.

## On your own machine

Every request is also summarized on your own machine (timings, token counts,
models, error codes), never prompts or answers, and never uploaded:

```sh
oragon stats             # last 7 days
oragon obs clear         # delete the local record
```

`ORAGON_OBSERVABILITY=0` turns local recording off.
