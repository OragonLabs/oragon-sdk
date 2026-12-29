<p align="center">
  <img src="docs/media/oragon-logo.svg" width="120" alt="Oragon">
</p>

<h1 align="center">Oragon</h1>

<p align="center">
  <b>Moteur d'inférence de niveau production pour les LLM et la voix.</b><br>
  Conversation, outils, JSON et agents vocaux pour de nombreux utilisateurs à la fois, sur votre CPU ou GPU.<br>
  <b>2,3 × le débit d'Ollama sur CPU</b> avec 16 requêtes à la fois partageant un long prompt système, même fichier de modèle.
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
  <b>Français</b> ·
  <a href="README.it.md">Italiano</a>
</p>

<p align="center"><i>Traduction : en cas de différence, le README anglais fait foi.</i></p>

<p align="center">
  <img src="docs/media/at-a-glance.svg" width="860" alt="Oragon / Ollama">
</p>

---

## Démarrage rapide

```sh
pip install oragon
oragon try        # un petit modèle, une conversation
oragon serve      # une API compatible OpenAI et un bac à sable dans le navigateur
```

```python
from oragon import Oragon, Engine, LocalModel, user

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B)
reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

## Oragon face à Ollama

Même machine, un moteur à la fois, 16 voies des deux côtés. Même fichier de modèle sur l'Apple M4 ; sur la NVIDIA T4, Oragon utilise un modèle 16 bits et Ollama un modèle 4 bits. Sur l'Apple M4 (GPU et CPU), les requêtes partagent un même prompt système de 1 577 tokens ; pas sur la T4 :

| Machine | Oragon | Ollama |
|---|---|---|
| GPU Apple M4 | **721** | 496 |
| CPU seul | **222** | 100 |
| NVIDIA T4 | **2,080** | 743 |

<sub>Texte écrit par seconde (tokens), 16 requêtes à la fois</sub>

2 000 requêtes à la fois sur CPU seul : Oragon les a toutes servies (18 min) ; Ollama en laissait 1 540 sans réponse au bout de 10 min. Chiffres CPU : version d’Oragon pas encore publiée, 29 décembre 2026. Voix : premier mot entendu en 158 ms pour Oragon, 187 ms pour Ollama (Apple M4).

Là où Ollama est devant : une fois lancée, sa voix est générée 4,7 fois plus vite, sur le GPU Apple ; et, sur le GPU de l'Apple M4, le trafic mixte à 32 à la fois et un afflux de 2 000 requêtes (5,6 min contre 6,9).

## Conversation : des réponses auxquelles votre code peut se fier

| Vous demandez | Vous obtenez |
|---|---|
| `response_schema=` | Des données conformes au schéma, ou `ExtractionError` |
| `response_format={"type": "choice", ...}` | Exactement une de vos étiquettes, ou `matched=False` |
| `DocumentQA(...).ask()` | Une réponse sourcée, vérifiée sur ses sources, ou `refused=True` |

## Voix

Reconnaissance vocale (fichiers ou en direct), synthèse vocale et agents vocaux en duplex intégral que l'on peut interrompre, en une seule installation. Sur votre machine, l'audio ne la quitte jamais. Les appels téléphoniques et dans le navigateur demandent une offre payante.

## De nombreux utilisateurs à la fois

Les requêtes s'exécutent côte à côte dans des voies, regroupées en lots. Quand toutes les voies sont occupées, elles attendent dans une file bornée ; quand la file est pleine, la requête est refusée aussitôt avec un « occupé » que l'on peut renvoyer (HTTP `429`), et le SDK la renvoie pour vous.

## Un serveur, plusieurs applications

Une clinique fait tourner un seul serveur Oragon pour deux applications : un chatbot public sur son site et un outil pour le personnel. Chaque application a sa propre clé et ses propres limites (`max_inflight` : réponses en même temps ; `requests_per_minute` : requêtes par minute), donc un site très fréquenté ne ralentit jamais le personnel. Une clé divulguée se supprime sans toucher aux autres.

```json
{"keys": [
  {"key": "web-chat-key", "tenant": "website-chatbot", "max_inflight": 2, "requests_per_minute": 60},
  {"key": "staff-key",    "tenant": "staff-tool"}
]}
```

```sh
oragon serve qwen2.5-1.5b --expose --auth-keys keys.json
```

Exemple complet : [README en anglais](README.md#one-server-many-apps).

## Plateformes

|  | GPU | CPU |
|---|:---:|:---:|
| macOS, puce Apple | GPU Apple | oui |
| Linux, processeurs Intel ou AMD (x86-64 : Ubuntu, Debian, Red Hat, Fedora) | NVIDIA (CUDA), Vulkan | oui |
| Linux, processeurs ARM (arm64 : AWS Graviton, Raspberry Pi) | CPU seulement pour l'instant | oui |
| Windows | pas encore | pas encore |

Python 3.9 à 3.13. Aucun GPU requis ; il est utilisé s'il est présent.

## En savoir plus

Tous les détails, chaque benchmark et sa méthode, la documentation et les exemples : le [README en anglais](README.md) et la [documentation](https://sdk-app.oragonlabs.com/docs). Le SDK est open source sous Apache 2.0 ; sur macOS (Apple silicon) et Linux, le moteur gratuit est inclus dans le paquet, rien à télécharger au premier lancement ; il est gratuit selon la [licence Oragon](LICENSING.md).
