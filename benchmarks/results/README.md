Benchmark results shared from real machines, one JSON file each, produced by
`benchmarks/concurrency.py --json` or `benchmarks/vs_ollama.py`.

- [m4-macbook-16gb-quality-vs-ollama.json](m4-macbook-16gb-quality-vs-ollama.json): the
  README's answer quality chart, Oragon and Ollama on an Apple M4 with 16 GB,
  same model files, from `benchmarks/quality.py`.
- [m4-macbook-16gb-voice-vs-ollama.json](m4-macbook-16gb-voice-vs-ollama.json)
  and [nvidia-t4-voice-vs-ollama.json](nvidia-t4-voice-vs-ollama.json): speech
  to text and text to speech, Oragon on the CPU on both machines, from
  `benchmarks/voice.py`.
- [m4-macbook-16gb-vs-ollama.json](m4-macbook-16gb-vs-ollama.json): the
  README's chart, Oragon and Ollama on an Apple M4 with 16 GB, same model
  file, both answering 4 requests at once.
