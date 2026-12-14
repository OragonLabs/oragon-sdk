# Your data

Everything that crosses the network, so you can check it rather than trust it.

- **Your prompts, answers and audio never leave the machine.** There is no
  code path that could send them, and they are never used to train anyone's
  model.
- **No crash reports.**
- **The free tier's check-in**, about once a week, in the background, never in
  the way of a request. It sends a device ID (a one-way hash, not the
  machine's own identifier), usage counts (chat requests and tokens, minutes
  of speech and the number of words transcribed, never the words), and what
  kind of machine it is (for example whether it is a server or a laptop).
  Never a hostname, an address or a serial number. Free chat and speech need
  it about once a week; they keep working offline in between.
- **The engine download**: once, the first time it is needed, the SDK asks
  Oragon's server for the engine of its own version for this platform, and
  downloads it.
- **Model downloads**: only the model you asked for, only incoming. An open
  model comes from its publisher (for example Hugging Face), at the exact
  file Oragon signed; Oragon's own models come from Oragon.
  `ORAGON_AUTO_DOWNLOAD=0` turns even that off.
- **Update checks**: at most once a day, in the background, the SDK asks
  whether a newer release of an installed speech model exists, and says so in
  the log. It never replaces a model on its own.
- **Oragon's messages**: at most once a day, in the background, the SDK reads
  Oragon's current wording for its errors and warnings, and any
  announcements. It sends nothing but the SDK version, and uses only what
  Oragon signed. An announcement is logged once per computer, as an info line
  (a warning only for something a developer must know).
  `ORAGON_ANNOUNCEMENTS=0` turns announcements off; `ORAGON_AUTO_DOWNLOAD=0`
  stops the read.
- **With a paid licence**: a licence check-in with usage counts (never
  content), at most once a day, in batches of up to 5,000 lines. Paid
  licences work offline for their whole validity.

Every request is also summarized on your own machine (timings, token counts,
models, error codes), never prompts or answers, and never uploaded:

```sh
oragon stats             # last 7 days
oragon obs clear         # delete the local record
```

`ORAGON_OBSERVABILITY=0` turns local recording off.
