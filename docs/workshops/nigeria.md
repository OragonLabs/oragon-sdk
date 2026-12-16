# Run a hands-on workshop with no mobile data

A guide for running a two-hour session on local AI with Python: a campus
club, a bootcamp track, a PyCon or GDG community day, an AI Saturdays
cohort. It is written for rooms in Nigeria, where data is paid for by the
gigabyte (about ₦575 per GB in 2025,
[TechCabal](https://techcabal.com/2025/09/01/nigeria-data-spend-721bn-monthly/))
and power can drop, but it works anywhere.

The rule: **nobody downloads anything in the room.** One host machine
serves a small open model over the local network; every laptop installs the
Python package from a folder passed around on USB or shared on the LAN.

## What you need

| Item | Notes |
|---|---|
| A host machine | 8 GB of memory or more, any OS; runs Ollama or the llama.cpp server |
| A Wi-Fi router or switch | No internet needed; everyone joins its network |
| The bundle | Built once with `scripts/workshop/make_offline_bundle.py` (below) |
| Two or three USB sticks | For laptops that cannot reach the shared folder |
| Power | A UPS or power bank for the host and the router; ask attendees to charge before |
| Python on each laptop | 3.9 to 3.13; check it in the invitation, not in the room |

Attendee laptops do not run the model, so any laptop that runs Python works.

## Before the day (on any internet connection, once)

```sh
git clone https://github.com/OragonLabs/oragon-sdk
cd oragon-sdk
python scripts/workshop/make_offline_bundle.py --out workshop-bundle --with-model
ollama pull qwen2.5:1.5b               # on the host
```

| Bundle part | Size |
|---|---|
| Wheels for Linux, macOS and Windows, Python 3.9 to 3.13 | Tens of MB |
| Exercises and the invoice app | Under 1 MB |
| The model file (`--with-model`) | About 1.1 GB, Apache 2.0 |

Leave out `--with-model` if the host already has the model through Ollama.
Narrow the wheels with `--platform` and `--python` when you know the room.
Then test the whole thing once on the host with its Wi-Fi off.

## In the room

The bundle's `README.md` has the exact commands. In short:

1. Host: `OLLAMA_HOST=0.0.0.0:11434 OLLAMA_NUM_PARALLEL=4 ollama serve`, and
   write its address on the board. Ollama has no password, so do this only on
   the workshop's own network and stop it afterwards.
2. Laptops: make a virtual environment,
   `pip install --no-index --find-links wheels oragon`, and set
   `WORKSHOP_SERVER=http://<host>:11434/v1`.
3. Run the exercises.

## A two-hour plan

| Time | Part | What people do |
|---|---|---|
| 0:00 | Setup | Join the network, install from the bundle, run `01_chat.py` |
| 0:20 | Local models | What runs where; why the host serves and laptops call it |
| 0:35 | Checked JSON | `02_checked_json.py`: a chatty order message into data, or an error to handle |
| 1:00 | Tools | `03_tools.py`: the model calls Python functions |
| 1:20 | Build | The invoice app: run it, read its tests, change the `Invoice` class |
| 1:50 | Next steps | Where to go from here; collect questions |

## Variations

- **Local languages.** A host with 16 GB of memory can serve N-ATLaS, an
  open model for Yoruba, Hausa, Igbo and English as spoken in Nigeria. Read its
  terms first; [recipes/n-atlas-local.md](../recipes/n-atlas-local.md) shows
  the setup. Have native speakers judge the answers.
- **No host machine.** Laptops with 8 GB of memory can each run
  `qwen2.5:0.5b` through Ollama; copy Ollama's model folder across on USB
  instead of pulling it.
- **A key on the server.** Use the llama.cpp server with `--api-key` (see
  the bundle's `model/MODEL.md`) and set `WORKSHOP_KEY` on laptops.

## After the workshop

Point people at [docs/fixes/](../fixes/) for the problems they will meet next,
and at [CONTRIBUTING.md](../../CONTRIBUTING.md) if they want to add a runtime
or an example. Organisers who want help, slides or a speaker can write to
[hello@oragonlabs.com](mailto:hello@oragonlabs.com).
