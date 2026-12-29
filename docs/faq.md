# FAQ

**Is Oragon open source?**
The Python package and this repository are (Apache 2.0). The engine is free
to use and closed source.
See [LICENSING.md](../LICENSING.md).

**Is it really free?**
Yes, to try, to build with, and in production for organisations up to US$1M a
year in revenue, money raised or budget, with no limit on users or servers.

**Do I need an account?**
Not to start. Chat needs a free account only after a computer's first 10
million tokens. Speech gives every computer a 5-hour free trial, then needs a
free account (10 hours a month free).

**Why does it ask me to agree to something?**
The engine is free in exchange for usage counts, so it asks before it starts
(from 0.1.16). Counts are sent, never your prompts, answers, documents or
audio. Agree once for your account, at the terminal, or with
`ORAGON_CHECKIN=1` on a server. See [your-data.md](your-data.md).

**How is it different from Ollama?**
Ollama is great for one person chatting with a model. Oragon is built for many
users at once, in production: batching, shared prompts, a bounded queue,
validated output, cited answers and typed errors. For a single request with
no shared prompt, the two are about even on a Mac GPU, and Ollama is faster on
an NVIDIA T4. See [the benchmarks](../benchmarks/).

**Is this just llama.cpp?**
No, but it is built on it, and on vLLM for NVIDIA GPU servers. They run the
model. Oragon adds the scheduler, a bounded queue, a shared-prompt cache,
enforced output, licensing and sealed models, behind one API. See
[built-on.md](built-on.md).

**Does it need a GPU?**
No. It uses one automatically when there is one, and CPU is a first-class path.

**Does it work offline?**
Yes, once models are downloaded. Free chat and speech need the internet about
once a week; paid licences work offline for their whole validity.

**Which platforms?**
macOS on Apple silicon, and Linux on x86-64 and arm64. See
[Platforms](../README.md#platforms).

**Where do I report a bug?**
[GitHub Issues](../../../issues). Include the output of `oragon doctor`.
