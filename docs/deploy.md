# Deploying on servers

The same engine runs on a laptop, a server or a datacenter, on CPU or GPU.
Moving between them is a setting, not a rewrite.

## Before the first start

From 0.1.16 the engine needs an agreement to its usage counts before it runs,
and a server has nobody to ask. Do one of these, once:

- sign in at [sdk-app.oragonlabs.com/login](https://sdk-app.oragonlabs.com/login),
  agree, and deploy with that account's key (`ORAGON_LICENSE_KEY`);
- or set `ORAGON_CHECKIN=1` in the image, Helm values or service file.

Without either, the engine does not start, also on a server where an earlier
version ran, and the error says what to do. What is sent:
[your-data.md](your-data.md).

## Sizing

`oragon doctor` on the target machine reports its measured memory speed, the
generation speed to expect from each model, and how much context each one
has room for. Use it before choosing a model.

## CPU servers

CPU is a first-class path. `--shared-cache auto` sizes one shared cache from free
memory, so requests that share a prompt store it once and more lanes fit.

```sh
ORAGON_AUTH_TOKEN="$TOKEN" oragon serve qwen2.5-1.5b --host 0.0.0.0 --shared-cache auto
```

Keep the server on a private network, or put a TLS proxy (Caddy, nginx) in
front: the API is plain HTTP, so the token and prompts travel as they are.

## NVIDIA GPUs

```sh
pip install "oragon[gpu]"          # Linux, Python 3.10+, an NVIDIA driver
oragon serve Qwen/Qwen2.5-1.5B-Instruct --gpu auto --expose
```

This installs [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0), which
Oragon starts as its model server and uses as it ships. The Oragon engine stays
in front, with the same API, queue and errors. See [built-on.md](built-on.md).

New work is turned away before the card fills, while running requests finish,
so there is no out-of-memory crash to recover from. `--gpu-profile auto` reads
the card and sets itself up; `small`, `balanced` and `throughput` choose
explicitly.

## Containers and Kubernetes

A container usually has no stable machine identity, so it needs your account
key for chat and speech from the start. A free account works: sign up at
[sdk-app.oragonlabs.com](https://sdk-app.oragonlabs.com/) (or run
`oragon signup`), then set the key once and every container started with it
is connected:

```sh
docker build -t oragon deploy/docker
docker run -p 8080:8080 -v oragon-models:/models \
  -e ORAGON_AUTH_TOKEN=change-me -e ORAGON_LICENSE_KEY=your-account-key oragon
```

Without a key, requests are answered with a clear error saying so, and
`oragon status` inside the container says the same. Mount `/models` so models
are downloaded once, not on every start; fetch the speech model into it with
`oragon download oragon-speech-english-v2`.

For Kubernetes, push that image to a registry your cluster can pull from, put
its name in [deploy/kubernetes/oragon.yaml](../deploy/kubernetes/oragon.yaml),
create the `oragon` secret with your token and key, and apply it. The file's
header has the exact commands. The pod reports ready once the model is loaded;
the first start downloads it.

## Linux servers with systemd, and Macs

[deploy/systemd/oragon.service](../deploy/systemd/oragon.service) runs
`oragon serve` as its own user, restarts it if it stops, and keeps it out of
the rest of the system. Its header lists the install commands.

On a Mac, [deploy/launchd](../deploy/launchd/) starts it at login. launchd does
not read your shell's PATH, so put the full path from `which oragon` in the
file.

## Air-gapped sites

1. On a connected machine: `oragon download <model>` for each model.
2. Copy the model folder across and set `ORAGON_MODEL_DIR` to it.
3. Set `ORAGON_AUTO_DOWNLOAD=0` so nothing tries to go online, and
   `ORAGON_CHECKIN=1` to agree for the site.

Paid licences work offline for their whole validity, so air-gapped
deployments are fully supported. Air-gapped install bundles come with paid
support.

## Several machines

Each response carries an `X-Oragon-Affinity` header. Route on it, and requests
with the same system prompt land on the machine that already has it cached.

## Ready-made files

[deploy/](../deploy/) has a systemd unit, a launchd agent, a Dockerfile and a
Kubernetes deployment, each starting `oragon serve`.
