<p align="center">
  <img src="docs/media/oragon-logo.svg" width="120" alt="Oragon">
</p>

<h1 align="center">Oragon</h1>

<p align="center">
  <b>Motore di inferenza di livello produzione per LLM e voce.</b><br>
  Chat, strumenti, JSON e agenti vocali per molti utenti insieme, sulla tua CPU o GPU.<br>
  <b>2,3 volte il throughput di Ollama su CPU</b> con 16 richieste alla volta che condividono un lungo prompt di sistema, stesso file del modello.
</p>

<p align="center">
  <img alt="Continuous batching" src="https://img.shields.io/badge/-Continuous%20batching-1A16E8?style=flat">
  <img alt="Prefix caching" src="https://img.shields.io/badge/-Prefix%20caching-1A16E8?style=flat">
  <img alt="JSON schema" src="https://img.shields.io/badge/-JSON%20schema-1A16E8?style=flat">
  <img alt="Tool calling + MCP" src="https://img.shields.io/badge/-Tool%20calling%20%2B%20MCP-1A16E8?style=flat">
  <img alt="Voice agents" src="https://img.shields.io/badge/-Voice%20agents-1A16E8?style=flat">
  <img alt="OpenAI API" src="https://img.shields.io/badge/-OpenAI%20API-1A16E8?style=flat">
<br>
  <img alt="NVIDIA CUDA" src="https://img.shields.io/badge/-NVIDIA%20CUDA-76B900?style=flat">
  <img alt="vLLM" src="https://img.shields.io/badge/-vLLM-30A2FF?style=flat">
  <img alt="Apple Metal" src="https://img.shields.io/badge/-Apple%20Metal-555555?style=flat">
  <img alt="Vulkan" src="https://img.shields.io/badge/-Vulkan-A41E22?style=flat">
  <img alt="CPU" src="https://img.shields.io/badge/-CPU-6E6E6E?style=flat">
  <img alt="Docker + Kubernetes" src="https://img.shields.io/badge/-Docker%20%2B%20Kubernetes-2496ED?style=flat">
</p>

<p align="center">
  <a href="LICENSE"><img alt="SDK license: Apache 2.0" src="https://img.shields.io/badge/SDK%20license-Apache%202.0-blue"></a>
  <a href="https://pypi.org/project/oragon/"><img alt="PyPI" src="https://img.shields.io/pypi/v/oragon?label=pypi"></a>
  <img alt="python: 3.9 to 3.13" src="https://img.shields.io/badge/python-3.9--3.13-green">
  <img alt="platforms: macOS and Linux" src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux-black">
</p>

<p align="center">
  <a href="mailto:hello@oragonlabs.com">hello@oragonlabs.com</a> · <a href="https://www.oragonlabs.com">oragonlabs.com</a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.zh-CN.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.fr.md">Français</a> ·
  <b>Italiano</b>
</p>

<p align="center"><i>Traduzione: in caso di differenze, fa fede il README in inglese.</i></p>

<p align="center">
  <img src="docs/media/at-a-glance.svg" width="860" alt="Oragon / Ollama">
</p>

---

## Avvio rapido

```sh
pip install oragon
oragon try        # un modello piccolo, una chat
oragon serve      # un'API compatibile con OpenAI e un playground nel browser
```

```python
from oragon import Oragon, Engine, LocalModel, user

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B)
reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

## Oragon contro Ollama

Stessa macchina, un motore alla volta, 16 corsie per entrambi. Stesso file del modello su Apple M4; su NVIDIA T4 Oragon usa un modello a 16 bit e Ollama uno a 4 bit. Su Apple M4 (GPU e CPU) le richieste condividono un prompt di sistema di 1.577 token; sulla T4 no:

| Macchina | Oragon | Ollama |
|---|---|---|
| GPU Apple M4 | **721** | 496 |
| Solo CPU | **222** | 100 |
| NVIDIA T4 | **2,080** | 743 |

<sub>Testo scritto al secondo (token), 16 richieste alla volta</sub>

2.000 richieste insieme solo su CPU: Oragon le ha servite tutte (18 min); Ollama ne aveva 1.540 senza risposta dopo 10 min. Dati CPU: versione di Oragon non ancora pubblicata, 29 dicembre 2026. Voce: prima parola udita in 158 ms con Oragon, 187 ms con Ollama (Apple M4).

Dove Ollama è avanti: una volta avviata, la sua voce viene generata 4,7 volte più in fretta, sulla GPU Apple; e, sulla GPU dell'Apple M4, il traffico misto a 32 insieme e un'ondata di 2.000 richieste (5,6 min contro 6,9).

## Chat: risposte di cui il tuo codice si può fidare

| Chiedi | Ottieni |
|---|---|
| `response_schema=` | Dati conformi allo schema, oppure `ExtractionError` |
| `response_format={"type": "choice", ...}` | Esattamente una delle tue etichette, oppure `matched=False` |
| `DocumentQA(...).ask()` | Una risposta con citazioni, verificata sulle fonti, oppure `refused=True` |

## Voce

Riconoscimento vocale (file o dal vivo), sintesi vocale e agenti vocali full duplex che si possono interrompere, in un'unica installazione. Sulla tua macchina l'audio non esce mai. Le chiamate telefoniche e dal browser richiedono un piano a pagamento.

## Molti utenti insieme

Le richieste girano affiancate in corsie, raggruppate in lotti. Quando tutte le corsie sono occupate aspettano in una coda limitata; quando la coda è piena la richiesta viene respinta subito con un "occupato" da ripetere (HTTP `429`), e l'SDK la ripete per te.

## Un server, molte app

Una clinica usa un solo server Oragon per due app: un chatbot pubblico sul sito e uno strumento per il personale. Ogni app ha la sua chiave e i suoi limiti (`max_inflight`: risposte contemporanee; `requests_per_minute`: richieste al minuto), così un sito molto visitato non rallenta mai il personale. Una chiave trapelata si elimina senza toccare le altre.

```json
{"keys": [
  {"key": "web-chat-key", "tenant": "website-chatbot", "max_inflight": 2, "requests_per_minute": 60},
  {"key": "staff-key",    "tenant": "staff-tool"}
]}
```

```sh
oragon serve qwen2.5-1.5b --expose --auth-keys keys.json
```

Esempio completo: [README in inglese](README.md#one-server-many-apps).

## Piattaforme

|  | GPU | CPU |
|---|:---:|:---:|
| macOS, chip Apple | GPU Apple | sì |
| Linux, processori Intel o AMD (x86-64: Ubuntu, Debian, Red Hat, Fedora) | NVIDIA (CUDA), Vulkan | sì |
| Linux, processori ARM (arm64: AWS Graviton, Raspberry Pi) | per ora solo CPU | sì |
| Windows | non ancora | non ancora |

Python dalla 3.9 alla 3.13. Nessuna GPU necessaria; se c'è, viene usata.

## Per saperne di più

Tutti i dettagli, ogni benchmark e il suo metodo, la documentazione e gli esempi: il [README in inglese](README.md) e la [documentazione](https://sdk-app.oragonlabs.com/docs). L'SDK è open source con licenza Apache 2.0; su macOS (Apple silicon) e Linux il motore gratuito è incluso nel pacchetto, niente da scaricare al primo avvio; è gratuito secondo la [licenza Oragon](LICENSING.md).
