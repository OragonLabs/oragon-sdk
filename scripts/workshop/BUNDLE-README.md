# Oragon workshop bundle

Everything for a hands-on session on one Wi-Fi router or LAN, with no
mobile data. One host machine serves a small model; every laptop installs
the Python package from this folder.

## Check the copy

```sh
sha256sum -c SHA256SUMS          # Linux;  macOS: shasum -a 256 -c SHA256SUMS
```

## The host (one machine, 8 GB of memory or more)

1. Load the model (see `model/MODEL.md`): `ollama pull qwen2.5:1.5b` once
   while online, or `ollama create` from the file in `model/`.
2. Start the server for the room, then find its address (`ipconfig getifaddr en0`
   on macOS, `hostname -I` on Linux, `ipconfig` on Windows):

   ```sh
   OLLAMA_HOST=0.0.0.0:11434 OLLAMA_NUM_PARALLEL=4 ollama serve
   ```

   Ollama has no password: do this only on the workshop's own network, and
   stop it afterwards. For a key, use the llama.cpp server line in
   `model/MODEL.md` and give attendees the key.

## Every laptop

```sh
python -m venv oragon-env
source oragon-env/bin/activate            # Windows: oragon-env\Scripts\activate
pip install --no-index --find-links wheels oragon
export WORKSHOP_SERVER=http://<host address>:11434/v1     # Windows: set WORKSHOP_SERVER=...
cd examples
python 01_chat.py
python 02_checked_json.py
python 03_tools.py
```

`WORKSHOP_KEY` carries the key when the host uses one. Without
`WORKSHOP_SERVER`, the exercises use a server on the laptop itself.

## The invoice app

`examples/invoice-app/` is a complete small app with offline tests:

```sh
cd examples/invoice-app
ORAGON_BASE_URL=$WORKSHOP_SERVER python invoice_extractor.py invoices/*.txt
pip install --no-index --find-links ../../wheels pytest
python -m pytest -q
```
