# Install on a machine with no internet

The `oragon` package is one plain Python wheel. On a machine that is never
online you install it from a folder of wheels (a wheelhouse) carried across
from a connected machine, then either point it at a model server you run
there, or give it the engine by hand.

| Step | Where | What |
|---|---|---|
| 1 | Connected machine | Pin every package with its hash |
| 2 | Connected machine | Download the wheels |
| 3 | Offline machine | Install from the folder, nothing from the network |
| 4 | Offline machine | Use a local server (`base_url`), or the engine |

## 1. Pin every package with its hash

On a connected machine, with [uv](https://docs.astral.sh/uv/) (or
`pip-compile --generate-hashes` from pip-tools):

```sh
echo "oragon==0.1.9" > requirements.in
uv pip compile requirements.in --generate-hashes \
    --python-version 3.9 --python-platform x86_64-manylinux_2_28 \
    -o requirements.lock
```

Set `--python-version` and `--python-platform` to the offline machine's, not
this one's: `x86_64-manylinux_2_28` for RHEL 9 and most x86 Linux,
`aarch64-manylinux_2_28` for Arm Linux, `aarch64-apple-darwin` for Apple
silicon. `requirements.lock` lists every package at one version, each with
its SHA-256. Review it; it is the whole list of what will be installed.

## 2. Download the wheels

```sh
pip download -r requirements.lock --require-hashes --only-binary=:all: \
    --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 \
    --python-version 3.9 --implementation cp -d wheelhouse/
```

`--platform` takes exact tags, so name both Linux tags (most compiled wheels
use the older one). For a Mac, use `--platform macosx_11_0_arm64`. Run it
without `--platform` and `--python-version` when this machine matches the
offline one.

To check the `oragon` wheel came from this repository's release workflow,
see [verify-a-release.md](verify-a-release.md). Copy `wheelhouse/` and
`requirements.lock` to the offline machine.

## 3. Install with no network

```sh
pip install --no-index --find-links wheelhouse/ --require-hashes -r requirements.lock
```

`--no-index` stops pip from looking anywhere else; `--require-hashes` refuses
any file whose hash is not in the lock.

## 4a. Use a model server you run there

The simplest offline setup needs nothing more. Point the package at
Ollama, vLLM, the llama.cpp server, LM Studio or any server that speaks the
OpenAI API on that machine or network:

```python
from oragon import Oragon, user

client = Oragon(base_url="http://10.0.0.5:8000/v1", model="qwen2.5-1.5b")
print(client.chat.generate(messages=[user("Hello")]).choices[0].message.content)
```

With `base_url`, the package downloads nothing, checks in nowhere and sends
nothing to Oragon (see [your-data.md](your-data.md)). Only Apache 2.0 applies.

## 4b. Use Oragon's engine

The engine is not in the wheel. On a connected machine with the **same
operating system and processor** as the offline one, and the **same
`oragon` version**:

```sh
python -m oragon download engine          # prints where the engine landed
python -m oragon download qwen2.5-1.5b    # each model you need
python -m oragon download cuda            # NVIDIA machines only
```

Copy across the engine's folder (the one the first command printed, with
every file in it) and the models folder. On the offline machine:

```sh
export ORAGON_SERVE_BIN=/opt/oragon/engine/oragon-serve   # the engine you copied
export ORAGON_MODEL_DIR=/opt/oragon/models                # the models you copied
export ORAGON_AUTO_DOWNLOAD=0                             # never try the network
export ORAGON_CHECKIN=1                                   # agree for this machine
```

From 0.1.16 the engine needs an agreement to its usage counts before it starts
([your-data.md](your-data.md)), and an offline machine cannot ask your account.

On macOS (Apple silicon) and Linux, the wheel you copy in already carries the
free engine, so `ORAGON_SERVE_BIN` is only needed for the paid engine or
another system. The engine has its own terms and its own network behaviour; both are on
[engine-download.md](engine-download.md). The free tier checks in about once
a week, so a machine that is never online needs a paid licence, which works
offline for its whole validity ([deploy.md](deploy.md)).

## Checklist for reviewers

| Question | Answer |
|---|---|
| Does `pip install` run code from the network? | No: one wheel, no build step, no `.pth` startup file |
| Does importing `oragon` open a connection? | No; the test suite holds it |
| With `base_url`, what leaves the machine? | Only requests to the server you named |
| Can installs be reproduced? | Yes: the lock pins every version and hash |
