# Changelog

What changed in each release of Oragon, the Python SDK and the engine it runs,
newest first. Install or update with `pip install -U oragon`.

Only what you can see is listed: the names the SDK exports, the engine's
flags and endpoints, error codes, and defaults you can feel.

## 0.1.19

**`oragon import` works with its default setting on every model it can
convert.** A few models do not answer correctly at the smallest size, and the
default stopped with an error on them. It now stores
them at the next size up. Ask for `--quant compact` on such a model and the
error names what works: `--quant balanced` or `--quant accurate`.

**A 32-bit float model file is made smaller on import,** like a 16-bit one. It
was stored as it was.

**`DocumentQA` always gives a cited answer or `refused=True`.** Now and then a
small model answered without saying which source it used. It is now asked once
more, and refused if it still names none. Citations written `[1, 2]`, `[1-3]`
or `[source 1]` are read too. An `instruction=` of your own behaves as before.

**The server's messages say `--lanes`,** the name `oragon serve --help` uses.
`--slots` still works.

## 0.1.18

**Engine fixes reach you without an SDK upgrade.** On macOS and Linux, a newer
engine that works with your SDK is downloaded in the background and runs the
next time your program starts. A running engine is never changed, and the log
says which engine was installed.

- `ORAGON_ENGINE_UPDATES=tell` only tells you there is a newer engine, and `=0`
  turns updates off. `ORAGON_ENGINE_VERSION=0.1.18` keeps exactly that engine.
- `python -m oragon update` installs the newest engine for your SDK now, and
  `--check` only says whether there is one.
- Containers check nothing unless you ask (`ORAGON_ENGINE_UPDATES=1`, or
  `RUN python -m oragon update` in the image). An engine you installed yourself
  is never replaced, and `ORAGON_AUTO_DOWNLOAD=0` reads and fetches nothing.
- The first time a new engine starts, it is asked one short question with a
  known answer, which counts like any request. If it does not start, or
  answers wrongly where the engine before it is right, the one before it runs.
- Until a fix for a security fault is running, every start shows a clear
  warning that says what to do. Your engine still starts.
- When Oragon turns down free use on a computer, the log says why, what to do,
  and how to have it looked at.

**Faster on the CPU with many requests at once.** On an Apple M4, a 1.5B model
writes 8 to 13% more text per second with 4 or more requests at once, and a
0.5B model 3 to 6% more with 8 or more. The answers are the same as before.

**Two more model servers known by name.** With `base_url=`, Oragon now
recognises mistral.rs and the MLX server (`mlx_lm.server`).

## 0.1.17

- `ORAGON_CHECKIN=0` now sends nothing on a paid plan either. In 0.1.16 the
  start was refused as it should be, but a machine with a paid plan's licence
  first asked Oragon's server for the paid engine. The same went for a paid
  machine where nobody had agreed yet. No usage, prompts or answers were sent.

## 0.1.16

**Before you upgrade: agree once for your account.** Oragon's engine now needs
your agreement before it starts. Sign in at
https://sdk-app.oragonlabs.com/login and agree there, and your key works on
every computer and backend without a question. The question is a few lines:
what is sent, and that prompts, answers, documents and audio never are. The
full list: https://sdk-app.oragonlabs.com/docs/data.

- An account made from now on agrees at sign-up, for the free plan and the paid
  ones, so buying a plan asks nothing more.
- At a terminal where nobody has agreed yet, it asks once and remembers a yes.
  With your account's key in use, the yes is saved to your account, and your
  other computers do not ask. Press `l` for the full list.
- A paid plan's machines send more: request records, the hostname and load
  figures. An account that agreed to the free list only keeps running when it
  buys a plan, and those records stay on the machine until it agrees to them.
- On a server or container without an account that agreed, set
  `ORAGON_CHECKIN=1` once. Without either, the engine does not start, also
  where an earlier version ran, and the error says what to do.
- `ORAGON_CHECKIN=0` sends nothing, and every use of the engine raises the new
  `CheckinConsentError`, on every plan. Your own server (`base_url=`) still works.

**The free check-in sends less.** It no longer says what kind of machine it
runs on: container, cloud or virtual machine, battery, processor cores, how
busy chat was, and whether it served other machines. The first-run notice now
also names the operating system, engine version and account key it sends, and
the one-way hash of your network that Oragon keeps.

**Speech without an account is now 5 hours.** After that a free
account gives 10 hours a month, shared by your computers. Hours already used
count, so a computer past 5 needs a free account once you upgrade.

**Text to speech and voice call minutes are shared by all of a plan's
computers.** On Starter and Pro, each computer used to count its own month.
Now they draw from the plan's one month, as speech hours already do.

- That month starts on the day the plan is paid, not on the 1st. What it
  leaves unused does not carry over. Free keeps the calendar month.
- A computer that uses them connects now and then to draw its next minutes. It
  asks before it runs out, so requests over HTTP and phone calls carry on.
- When the month is used, new requests get `tts_allowance_used` or
  `voice_allowance_used` until the plan's next payment.
- A computer that is offline can use the minutes it already holds. Enterprise
  is unlimited and needs no connection for this, as before.
- `python -m oragon status` shows what is ready to use on the computer.

**A long prompt is no longer lost to a short request.** Coding agents such as
opencode send a short request beside each long one. The short one used to push
the long prompt out, so every new chat read all of it again. The engine now
keeps it, and only the new part is read.

**`oragon serve --remember-prompt` keeps a coding agent's instructions across
restarts.** They are saved the second time they are sent, and the first answer
after a restart no longer waits for them to be read. Off by default, because it
writes to disk; what users write is never saved this way.

**A model file is found whatever its capitals.** `oragon serve qwen3-4b` with
`Qwen3-4B-Q4_K_M.gguf` in the models folder said the model was already there,
then stopped because it could not find it. The SDK and the engine now ignore
capitals when no file matches the name as typed.

**A server says which size of model it runs.** `Qwen3-4B-Q4_K_M.gguf` was
served as `Qwen3`, without its size, so a request for `qwen3-1.7b` was accepted
and answered by the 4B model. It is now `Qwen3-4B`, and `qwen3-1.7b` gets a
`404`. Programs using `engine="shared"` also find a server started with
`oragon serve qwen3-4b`.

**A paid key on a new machine runs the paid engine from its first start.**
On a new server, container or notebook, a paid key could start the free
engine, which keeps the free tier's rules. The licence is now fetched first,
waiting no more than 10 seconds, so the engine that starts is the one the
plan pays for.

**A plan bought later reaches machines already set up.** A machine on a free
licence now finds out when its account buys a paid plan, without waiting for
its licence to run out. The paid engine is fetched in the background and used
from the next start, with one message to say so. A computer whose free speech or
minutes had run out is no longer refused once the plan covers it. With
`ORAGON_AUTO_DOWNLOAD=0`, the message gives the command instead:
`python -m oragon download engine`.

**A Starter or Pro computer is told why it checks in, not that it is free.**
Its first check-in now says it counts the plan's shared hours and minutes,
instead of showing the free tier's notice.

**A burst of chat requests waits its turn instead of being turned away.**
A request used to be declined after about a minute in the queue. It now waits
as long as its own `timeout=` allows, or ten minutes from a client that sends
none. If you set `max_queue_wait=` or `--max-queue-wait`, nothing changes.

**A declined request says when to send it again.**
`EngineBusyError.retry_after` holds the seconds, and over HTTP the answer has
`Retry-After` and `retry-after-ms` headers. The SDK's own retries use it.

**Short prompts are not stuck behind long ones.**
When requests are waiting, a long document gives way to short prompts that
arrive within a few seconds of it, however busy the machine is.

**An NVIDIA T4 answers many requests at once faster.**
The gain is largest when they share a long prompt, such as the same
instructions or document. Nothing to install or switch on.

**`oragon[gpu]` installs a vLLM version tested with Oragon.**
That is now anything below 0.37. A newer vLLM is allowed once it is tested.

**A full NVIDIA card makes new requests wait, not fail.**
They start as soon as running answers free the memory. Set
`gpu_memory_refuse=` to decline them instead, as before.

**The engine gives the NVIDIA card's memory back when it stops, even when it
is killed.** Stopping the engine or calling `close()` now ends every process
its GPU model server started, before it returns. A model server whose engine
was killed or crashed stops itself, and one that dies and is replaced no longer
leaves the replacement a full card.

**`oragon doctor` says an NVIDIA card serves when the GPU server is installed.**
With `oragon[gpu]` installed, doctor said the card was "not used" and chat ran
on the CPU, while models from Hugging Face were served on it. It now says those
models run on the card and only `.gguf` files run on the CPU.

## 0.1.15

**An Oragon Labs banner at start.** The engine, started from a terminal, and
the SDK, when it starts an engine, show the Oragon Labs mark and the version
once, before the model loads. `ORAGON_BANNER=0` turns it off; `NO_COLOR`
turns off its colour. Narrow terminals get one line.

**`try` says it is a quick test.** With its default small model, `python -m
oragon try` adds one line: a quick test that Oragon works, so answers can be
basic. Choose a bigger model with `--model`.

**A new computer's usage is reported sooner.** A computer checking in for
the first time sends its usage totals once more, about 10 minutes after its
first chat (or at its next start, if the program ended first), instead of
only at the next regular check-in. Totals only, never what was said.
Computers that already checked in are unchanged, and starts never wait for it.

**Safer files on disk.** The engine download refuses a hard link that points
outside its folder on Python 3.9 to 3.11 too (3.12 and later already did).
`oragon convert` takes only plain file names from a Hugging Face repository,
so a listed name with a folder or `..` is never written outside the download
folder.

**Licence wording.** The engine's licence is titled "Oragon Engine:
Proprietary Software License" (it said "Oragon SDK"; the SDK is Apache 2.0).
The package's `NOTICE` links `LICENSING.md`, which the package does not
include.

## 0.1.14

**Security: `oragon proxy` without a token answers only this machine.**
Without `--auth-token`, a web page you visited could send requests to the
proxy on 127.0.0.1, through a cross-site form post or DNS rebinding, and have
them forwarded to the upstream with your `--api-key`. The key was never
shown, but it could be spent, and a rebinding page could read the replies.
The proxy now refuses (HTTP 403, code `forbidden`) a request whose Host or
Origin is not this machine, or that a browser marks as cross-site. Programs on
this machine are served as before. With `--auth-token`, other host names are
accepted as before. Reported by Erlend Røsvik, Intelliapp AS.

**`python -m oragon try` works on a new computer.** On a computer that had
never run Oragon, its first message was refused with `checkin_required`:
`try` skipped the check-in that gives a new computer its free chat allowance.
It now checks in while the model loads, as `oragon serve` and the SDK do.

**A first start waits for Oragon's server.** On a computer's first start, if
Oragon's server is slow to answer, the SDK tries again for up to a minute and
says so once ("first start on this computer: checking in with Oragon so free
chat can start"), so the first message finds chat ready. Later starts never
wait.

**The check-in warning says what to do.** When a check-in fails, the warning
asks you to check the internet connection, and no longer shows a server
address.

**A remote server's timeout can be retried.** With `base_url=`, an
`EngineTimeoutError` now has `retryable` set: the request was fine, so asking
again is safe. The SDK does not retry it by itself, since a slow server asked
again at once is slower still.

The engine is the same as 0.1.13's, apart from its version number.

## 0.1.13

**Every start says where it runs.** One line, shown by default: "Oragon:
running on the GPU (Apple M4, 11.8 GiB)", "running on the CPU (16 cores). No
GPU found.", or "running on the CPU, as asked (cpu=True)". `oragon serve` opens
with the same, and `/v1/status` reports it as `runs_on`. An NVIDIA card left
unused is still named, with the reason.

**`client.embeddings` on the built-in engine.** `client.embeddings.create(texts)`
and `client.embeddings.rerank(query, documents)` now work with
`Oragon(engine=Engine.EMBEDDED, ...)`, the same calls as with `base_url=`. The
vectors come from the engine's embedding model (`embed_model=`); asking for a
different model is refused by name.

**`activate` honours `ORAGON_LICENSE_SERVER`.** Like everything else that uses
a key: `--server`, then `$ORAGON_LICENSE_SERVER`, then Oragon's server.

**`engine="shared"` on the free engine says what to do.** It raises
`PaidPlanRequiredError` (the shared engine is part of the paid plans; use
`engine="embedded"`, up to 16 at once, free) instead of failing as the engine
exits.

**`oragon serve` works beside an app on the shared engine.** When an app
already runs the shared engine for a model, `oragon serve` for the same model
serves over HTTP and says so, instead of failing to start.

## 0.1.12

**`oragon serve --auth-keys FILE`.** One key per application, each with its
own limits and named in usage, from a JSON file:
`{"keys": [{"key": ..., "tenant": ..., "max_inflight": 2, "requests_per_minute": 120}]}`.
The engine already took the file; `oragon serve` now passes it on.

## 0.1.11

**The engine comes inside the package on macOS and Linux.** `pip install
oragon` on macOS (Apple silicon), Linux x86-64 and Linux arm64 installs the
free engine with the package, so the first run downloads nothing and works
offline. Other systems, and a paid plan's engine, still download it once.
The NVIDIA module still downloads on first use on an NVIDIA machine.

**Up to 16 lanes free.** Free chat runs up to 16 requests at once on a machine
(it was 4); more needs a paid plan. With no `lanes=`, the engine runs as many
as the model's memory allows, up to 16, and says so when it runs fewer.
Speech and text to speech keep 4 free lanes each.

**Text to speech says its first word sooner.** `speak` and `speak_stream`
start speaking after the first clause or four words, with shorter pauses
between sentences. On an Apple M4 the first word is heard after about 0.16 s
(it was about 0.65 s). Voice calls start sooner too.

**Very short replies are no longer silent.** An updated voice model speaks
very short pieces such as "A." or "Mm." that came out silent before. An
installed copy is offered the update; nothing replaces it unasked.

**Faster on NVIDIA servers (`--gpu`).** More requests a second, and a card
without bfloat16 (such as a T4 or a V100) loads models without a flag.

**Document answers are checked against their sources.** `DocumentQA` checks
each answer against the passages it cites, and an answer they do not support
comes back as a refusal. Paid plans check every answer; a free Oragon account
checks 5,000 a month, then answers continue unchecked until the 1st, and the
SDK says so once. The checker downloads on the first document question (about
440 MB) and needs the internet to start. Streamed answers are not checked.

**More accurate document answers on several small models.**

**Small models make the right call about tools more often.** A request with
tools takes a little longer to its first token.

**JSON that must match a schema is about four times faster** with several
requests at once. At temperature 0, answers are unchanged.

**An engine that serves chat starts without the voice model.** It loads on
the first spoken request: about 370 MB less memory until then.

**A slow or unreachable licence server no longer holds up a start.** A
licence due for renewal renews in the background. A missing or expired one
is waited for at most 10 seconds; then the start goes ahead on up to 4 lanes
(warning `licence_renewal_pending`) and the renewal carries on. Asking for
more than 4 lanes by number still waits for the licence.

**Starting a model is about 0.1 s quicker.** A damaged model file header is
now refused as unreadable.

**A speech model named to a chat engine loads on first use,** so it no longer
slows start-up. One that cannot be opened refuses speech (`speech_failed`)
and leaves chat running.

**`oragon doctor` and `client.capabilities` describe other servers fairly.**
Servers that enforce JSON schemas (Ollama, the llama.cpp server, vLLM, LM
Studio, OpenAI) are reported as doing so.

**Public tunnels can be switched off for a fleet.** `ORAGON_TUNNEL=0` in the
system environment stops `serve --tunnel` and `try --tunnel`. It is never read
from a `.env` file.

**Signatures are checked by the `cryptography` library**, now a dependency.

**A test shows nothing unexpected leaves the machine.**
`tests/test_no_unexpected_traffic.py`: with `ORAGON_AUTO_DOWNLOAD=0` nothing
the SDK does on its own goes online, and with `base_url=` only that server is
contacted.

**Linux from Ubuntu 20.04, Debian 11 and Red Hat 8.** The engine now runs on
Ubuntu 20.04 and later, Debian 11 and later, and Red Hat, Rocky and Alma 8
and 9.

**Fair warning before chat needs a free account.** A computer chatting
without an account is told at 50%, 80% and 95% of its 10 million free
tokens, and again at 20,000 left; `oragon status` shows the share used. Each
message says what the free account gives: chat with open models with no
token limit (up to 16 at once), 5,000 answer checks and 10 hours of speech a
month, and one usage dashboard for all your computers. Free chat with open
models is never slowed.

**Speech and text to speech say their free terms once,** the first time a
computer with no account uses them.

**Usage from another account no longer blocks a renewal or an activation.**

## 0.1.10

0.1.9 did not reach PyPI; its changes arrive with this release.

**A setting the engine cannot read is refused at once.** `Settings(seed=-1)`
or `Settings(max_tokens=-5)` used to leave the call waiting; it now raises
`MalformedRequestError`.

**`ORAGON_AUTO_DOWNLOAD=0` keeps the SDK off the network on its own.**
Commands you run (`oragon download`, `oragon import`, `oragon models`,
`--tunnel`) still go online, because you asked.

**Every error the SDK raises can be imported from `oragon`.** Added:
`AmbiguousModelError`, `ChatTemplateError`, `EmptyPromptError`,
`EngineUnauthorizedError`, `InferenceError`, `MalformedRequestError`,
`SpeechError`. A NaN or infinite setting is refused before it is sent.

**The command line.** `python -m oragon --version` prints the version, and
`doctor` says when the install and the running code disagree.

**Text to speech.** `client.audio.speak(text)` says English text in a natural
voice on your machine (`Speech`: 16-bit PCM at 24 kHz, or WAV with
`format="wav"`; `speech.save()` writes a file). `speak_stream()` gives the
first words while the rest is made; `client.audio.voices()` lists the voices.
Numbers, dates and amounts are read as people say them. Over HTTP:
`POST /v1/audio/speech`. Free: two voices and a monthly allowance
(`TtsAllowanceError` once used), up to 4 lanes. The voice model downloads on
first use.

**Voice calls.** `client.voice.open()` starts a spoken conversation with an
agent: it listens, answers out loud, stops when you talk over it, ignores a
short "mm-hm", and remembers only what you heard. Settings: `instructions`,
`history`, `tools`, `voice`, `speed`, `interruptions`, and `turn`
(`"smart"`, `"silence"` or `"manual"` with `call.commit()`).
`oragon.voice.LocalAudio` uses this computer's microphone and speaker
(`pip install "oragon[voice]"`), or send your own audio with `call.send()`.
Async on `AsyncOragon`. Free: a monthly trial of call minutes, one call at a
time. New errors: `VoiceUnavailableError`, `VoiceTrialEndedError`,
`VoiceAllowanceError`, `VoiceCallLimitError`, `VoiceDialError`.

**Phone and browser calls (paid plans).** Answer phone numbers through Twilio,
Telnyx, Vonage or a SIP trunk, and calls from a web page over WebRTC, with
keypad input, a webhook for each call's events and tools, and outgoing calls
(`client.voice.dial()`, `POST /v1/voice/dial`). Free installs get
`PaidPlanRequiredError`. See the phone and browser call guides.

**The SDK on any server.** `Oragon(base_url=...)`, or `base_url="auto"`,
works with Ollama, the llama.cpp server, vLLM, LM Studio, other
OpenAI-compatible servers and Anthropic's API, with no engine download: the
same typed errors, checked JSON and tool calls. Also new: `fallback_urls=`,
`oragon proxy`, MCP tool servers in `act()`, `client.capabilities`,
`oragon bench`, `oragon eval`, `oragon doctor --report`, and adapters for
LangChain, Pydantic AI, LlamaIndex and `llm`.

**Clearer names for settings.** `lanes`, `context_size`, `shared_cache`,
`cache_precision` and `penalty_window` (and `--lanes`, `--context`,
`--shared-cache`). The old names work for one more release with a
`DeprecationWarning`.

## 0.1.9

Not published on PyPI; included in 0.1.10.

- `python -m oragon doctor` on a fresh install says the engine downloads on
  first use, instead of "NOT FOUND".
- An expired licence no longer reads as a fault: free use needs none, and on
  a paid plan `python -m oragon checkin` renews it.
- A request with no text in any message is refused with `empty_prompt`.

## 0.1.8

**Errors read the same however the engine stopped.**

**Paid plans with a token cap.** When the plan's tokens for the period are
used up, chat is refused with `license`. Other paid plans are unchanged.

**More throughput on CPU.** On a 10-core laptop, 16 requests at once got 22%
more tokens a second and 32 got 29% more, and the slowest first word came
about a third sooner. `--threads` and `--threads-batch` still set the counts
exactly. Answers are unchanged.

**Streamed answers end on time, and run faster on Apple GPUs.** A streamed
answer over HTTP could end up to a quarter of a second late; it now ends at
once. One streamed answer on an M4 runs at about 85 tokens a second (often 73
before).

**A running engine answers to a renamed model's old name.**

## 0.1.7

**The SDK is open source, and one small package.** `pip install oragon`
installs one plain Python package (Apache 2.0); the engine of the same
version downloads on first use and is checked before it runs.

**Open models download only from Oragon's signed catalogue,** at the exact
file, size and checksum it names.

**Oragon's messages.** Errors and warnings read as Oragon words them, and
Oragon can post announcements, without an SDK release. Every error keeps its
code. `ORAGON_ANNOUNCEMENTS=0` hides announcements.

**Safer by default.** `oragon import org/repo` works in a private folder; a
Hugging Face token goes to Hugging Face only; the engine is fetched over HTTPS
only; `serve --tunnel --insecure` is refused; `activate` asks for the key
instead of taking it on the command line.

**Oragon's models carry Oragon's name:** `oragon-speech-english-v2`
(`SpeechModel.ENGLISH_V2`) and `oragon-tidy-english`. The old names still
work, and a copy installed under one is used as it is.

**`python -m oragon models` lists every model,** Oragon's own first, from
Oragon's catalogue, so new models show on every SDK version.

**The default speech and tidy models follow Oragon's catalogue.** A machine
using one keeps it and is told when the default changes; `python -m oragon
download <name>` switches. A `tidy` request may name its model.

**The Linux x86-64 engine starts on minimal images** such as
`python:3.12-slim`, and the wheel is 10 MB smaller.

**NVIDIA cards: support downloads on first use.** The first start on a
machine with an NVIDIA card fetches and checks it; `pip install
"oragon[cuda]"` adds NVIDIA's CUDA 12 runtime, or use the one installed.
`python -m oragon download cuda` fetches it ahead of time. A card present but
unused is reported at startup and by `oragon doctor`, with the fix.

**Faster answers that repeat their input, on by default.** Copying or editing
a document ran 1.7 to 3.1 times faster on CPU on an Apple M4; open chat is
unchanged, and a seeded draw repeats as before. `draft_tokens=0` switches it
off.

**More lanes finish more work.** On an Apple GPU, eight lanes finish 67% more
requests and 32 lanes 27% more; on CPU, four lanes finish more than twice as
many while another app keeps a core busy. Figures in `benchmarks/`.

**Faster on Apple GPUs.** Four lanes finish 89% more requests on the GPU.
Accuracy scores are unchanged.

**Every model is spoken to in its own chat format,** checked across system
messages and several turns. For Qwen2.5, a request with no system message now
gets the model's own default system line; send your own to keep the old
answer exactly.

**A start is cheaper.** The first start of a model on a machine takes about a
second and a half longer; later starts are quick (`--reprobe` measures again).
Start to first answer went from 10.4 s to 1.8 s on CPU and 2.6 s to 0.8 s on
an Apple GPU, with a 1.5B model.

**The answer cache survives permission and tag changes** on a model file; a
changed model is still always caught.

**A speech model on your machine is never replaced on its own.** The SDK says
when a newer release is out; `python -m oragon download <model> --force`
fetches it when you choose.

**An Update button for speech.** `client.audio.updates()` says whether a newer
speech release is out (`SpeechUpdate`) and fetches nothing;
`client.audio.update(progress)` installs it once the engine is idle (else
`EngineBusyError`), and puts the old files back if the new ones do not work.
`AsyncOragon` has both.

**Your key, in code.** `Oragon(license_key=key)` (and `AsyncOragon`): every
machine the application runs on uses the key and its plan, with nothing
activated there. The key is sent only to Oragon over HTTPS, never written to
disk and never logged.

**Device tokens, for an application you ship.** Keep your key on your own
backend and have it request a short-lived token per machine
(`POST /v1/device-tokens`); the application passes
`Oragon(device_token=...)`, a token or a function that returns one. The key
never reaches a user's machine. Tokens expire, can be bound to one machine
(`oragon.device_fingerprint()`) and can be revoked.

**The first-generation speech model is withdrawn.** `speech-english` can no
longer be downloaded; a copy already downloaded still runs.

**Back on the CPU when the GPU fails.** An engine that crashes or hangs on
the GPU restarts on the CPU and stays there; `client.fell_back_to_cpu` says
so. `Oragon(cpu_fallback=False)` keeps the GPU. An engine that stops
answering is replaced on the next call.

**Your own words, favoured.** `client.audio.transcribe(...,
vocabulary=["Adebayo", "Paystack"])` and `client.audio.live(vocabulary=...)`:
up to 100 names and terms of up to 64 characters, written when heard. A
speech model that cannot use a list refuses it (`malformed_request`).

**Long recordings: progress, and a way to stop.**
`client.audio.transcribe(..., on_progress=..., cancel=...)` reports progress
(`TranscribeProgress`) and stops at once on `CancelToken.cancel()`, raising
`TranscriptionCancelledError` (`cancelled`); nothing more is counted.

## 0.1.6

**New speech models arrive without a new SDK.** Every file is checked against
its published size and SHA-256 before use.

**Tidy a transcript, without changing what was said.**
`client.audio.tidy(text)` takes out sounds with no meaning ("um", "uh") and
stutters, ends sentences that run past 40 words, and breaks the text into
paragraphs. Every other word comes back exactly as it was. A few milliseconds
a call; the tidy model (55 MB) downloads on first use. Each step can be
switched off: `fillers=False`, `repeats=False`, `sentences=False`,
`paragraphs=False`.

**`qwen3-1.7b` joins the catalogue** (`LocalModel.QWEN3_1_7B`): 1.8 GB,
Apache-2.0, small enough for any machine and able to call tools.

**PDFs are read page by page, with their layout kept.** `read_pages(path)`
returns `Page(number, name, text)`. `read_document` and `ingest` read PDFs the
same way: table rows come out as `label: value` lines, split words are joined,
and printed page numbers are left out.

**One document can be taken out of an index.** `EngineRetriever.remove(source)`
returns how many chunks went; searches then rank as if it was never added.

**An index can be kept across restarts.** `EngineRetriever(client,
index="memory", persist=True)` keeps it on disk and loads it at the next start,
exactly as saved.

**The keyword index uses about a ninth of the memory,** with identical scores
and faster ranking.

## 0.1.3

**Speech to text.** The engine transcribes English speech.

- `client.audio.transcribe(audio)` returns a `Transcript` (`text`, timed
  `segments`, `duration`, `speech_seconds`). Audio can be a path, file bytes
  (WAV, MP3, M4A, FLAC, Ogg, Opus), an open file, or 16-bit PCM with
  `sample_rate`.
- `client.audio.live()` opens a live session: `send(pcm)`, then `poll()` or
  `events()` for `LiveEvent`s (`partial`, `eager`, `resumed`, `final`,
  `closed`). Async on `AsyncOragon`.
- New names: `SpeechModel`, `SpeechModels`, `Transcript`, `Segment`,
  `LiveEvent`, and the errors `SpeechUnavailableError`, `SpeechAllowanceError`,
  `AudioError`, `LiveSessionEndedError`.
- Over HTTP: `POST /v1/audio/transcriptions` (OpenAI's shape) and live
  sessions over a WebSocket at `/v1/audio/live`. Flags: `--speech-model`,
  `--speech-idle-timeout`, `--speech-max-session`, `--speech-max-audio`,
  `--no-chat-model`, `--no-speech`.
- Speech has its own lanes: up to 4 free.
- Free speech: 10 hours, no sign-up needed; only speech is counted, never
  silence.

**A streaming speech model,** `speech-english-v2`, so a push-to-talk final no
longer waits longer for a longer take. It became the default in this release,
with fewer word errors, most on quiet, distant and noisy speech.

**Live sessions for push-to-talk.**

- `live()` takes `turn_detection` (`"auto"`, `"dictation"`, `"manual"`),
  `silence_ms`, `prefix_padding_ms`, `vad_threshold` and `max_utterance_ms`.
- `LiveSession.commit()` ends the utterance and keeps the session open;
  `LiveSession.abort()` throws a session away, and nothing more is counted.
- `LiveEvent` gains `seq`, `end_reason`, `latency_ms` and `code`.
- `close()` never raises and keeps every final; an error while closing is an
  `"error"` event among them.
- `send()` waits when the engine is busy instead of losing audio.
- The pause that ends an utterance is 500 ms (it was 250), and the longest
  utterance 30 s (it was 15).
- Unknown fields and out-of-range values are refused with
  `malformed_request` naming the field.

**Also in 0.1.3.**

- Transcripts write numbers as digits ("twenty-five thousand" is "25,000");
  `numbers=False` keeps the words.
- No currency sign is written that nobody said.
- A transcript that loops on unclear audio is cut back to one copy.
- A quiet voice that came back empty is tried again.
- The engine reports its version (`serve --version`, `info().version`).
- Free chat asks for a free account after a set number of tokens
  (`SignupRequiredError`, `signup_required`); set `ORAGON_LICENSE_KEY` or run
  `python -m oragon activate <key>`. Offline too long, free chat raises
  `CheckinRequiredError` (connect and retry).
- Free lanes are per computer, shared by every free engine on it.
- Starter and Pro keys work on any number of machines, sharing the plan's
  speech hours.
- NVIDIA cards on Linux x86-64 run on CUDA again, with Vulkan for AMD and
  Intel cards.
- Streamed requests with tools call them as buffered ones do.
- `DocumentQA` refuses a question its documents do not cover, instead of
  answering from the model's memory.
- A tool call whose result is already in the exchange is not returned again,
  so a loop never runs the same function twice for one request.
- A tool call naming an undeclared function, or missing a required argument,
  never reaches your code.

## 0.1.2

**A model is spoken to in its own chat template.** Llama 3 models and their
fine-tunes, phi-4-mini and the DeepSeek-R1 distills now answer as their
publishers' own code does; Qwen models are unchanged.
`python -m oragon template <model>` shows the exact prompt.

**`oragon import` tells you a name that loads.**

**`qwen3-4b` joins the catalogue** (`LocalModel.QWEN3_4B`): 2.4 GB, reasons
before it answers and calls tools.

**`act` forgives a tool call with the wrong arguments.** An unknown argument
is dropped; a missing one is answered with the tool's real parameters.

## 0.1.1

**`oragon serve` and `oragon try` work on the free tier.**

**The HTTP port is checked before the model loads.** A low port the system
refuses moves to 8080 or a free port, and says which; a taken port is refused
at once.

**Document Q&A recognises a refusal written out in words.**

**Licence.** The licence states free-tier use plainly: install and use,
including commercially, within the free tier's limits.

## 0.1.0

The first release.

**GPUs on Linux x86-64** through Vulkan.

**Concurrency.** Four lanes by default, however the engine is reached;
`--slots` (or `slots=`) sets the number.

**Backpressure.** `--max-queue` bounds how many requests wait and
`--max-queue-wait` how long (60 s). A declined request generated nothing, so
sending it again is safe.

**Structured output.** `response_schema=` returns the parsed value or raises
`ExtractionError`. With `stream=True` the last item is the parsed value.
`tools=` may be declared alongside a schema.

**OpenAI-compatible server.** `oragon serve` offers `/v1/chat/completions`,
`/v1/embeddings`, `/v1/models`, `/v1/pubsub`, `/health`, `/v1/status` and
`/metrics`. A token is required off loopback.

**Observability.** `/metrics`, `/v1/status` and `Oragon.stats()` report lanes,
queue depth, declines by reason and cache use.

**Compatibility.** `PROTOCOL_VERSION` is 1; a mismatch is refused at the
handshake.
