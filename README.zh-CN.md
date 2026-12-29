<p align="center">
  <img src="docs/media/oragon-logo.svg" width="120" alt="Oragon">
</p>

<h1 align="center">Oragon</h1>

<p align="center">
  <b>面向生产环境的大模型（LLM）与语音推理引擎。</b><br>
  为大量并发用户提供对话、工具、JSON 和语音智能体，运行在你自己的 CPU 或 GPU 上。<br>
  <b>CPU 上达 Ollama 吞吐量的 2.3 倍</b>（16 个并发请求共用一个长系统提示词，同一模型文件）。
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
  <b>中文</b> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.it.md">Italiano</a>
</p>

<p align="center"><i>本文为译本；如有出入，以英文 README 为准。</i></p>

<p align="center">
  <img src="docs/media/at-a-glance.svg" width="860" alt="Oragon / Ollama">
</p>

---

## 快速开始

```sh
pip install oragon
oragon try        # 小模型，对话
oragon serve      # 兼容 OpenAI 的 API 和浏览器演练场
```

```python
from oragon import Oragon, Engine, LocalModel, user

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B)
reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

## Oragon 与 Ollama 对比

同一台机器，一次只运行一个，双方都是 16 条通道。Apple M4 上使用同一模型文件；NVIDIA T4 上 Oragon 运行 16 位模型，Ollama 运行 4 位模型。Apple M4（GPU 和 CPU）上所有请求共用一个 1,577 token 的系统提示词，T4 上不共用：

| 机器 | Oragon | Ollama |
|---|---|---|
| Apple M4 GPU | **721** | 496 |
| 仅 CPU | **222** | 100 |
| NVIDIA T4 | **2,080** | 743 |

<sub>每秒写出的文本量（token），16 个并发请求</sub>

仅用 CPU 同时发出 2,000 个请求：Oragon 全部答复（18 分钟）；Ollama 在 10 分钟时仍有 1,540 个未答复。CPU 数据于 2026 年 12 月 29 日用尚未发布的 Oragon 版本测得。语音：Oragon 说出第一个词用时 158 毫秒，Ollama 为 187 毫秒（Apple M4）。

Ollama 领先之处：在 Apple GPU 上开口之后，其语音生成速度快 4.7 倍；在 Apple M4 GPU 上，32 个并发的混合流量和 2,000 个请求的洪峰（5.6 分钟对 6.9 分钟）。

## 对话：你的代码可以信赖的答案

| 你请求 | 你得到 |
|---|---|
| `response_schema=` | 符合 Schema 的数据，或 `ExtractionError` |
| `response_format={"type": "choice", ...}` | 恰好一个你给定的标签，或 `matched=False` |
| `DocumentQA(...).ask()` | 带引用、并对照来源核查过的答案，或 `refused=True` |

## 语音

语音转文字（文件或实时）、文字转语音、可打断的全双工语音智能体，全部在一次安装中。你自己的机器上，音频不会离开本机。电话和浏览器通话需要付费方案。

## 大量用户同时使用

请求在并发通道中批量运行；通道全满时进入有界队列；队列满时立即返回可重试的“繁忙”（HTTP `429`），SDK 会自动重试。

## 一台服务器，多个应用

一家诊所用一台 Oragon 服务器同时支持两个应用：网站上的公开聊天机器人和员工工具。每个应用都有自己的密钥和限额（`max_inflight`：同时处理的回答数；`requests_per_minute`：每分钟请求数），因此网站再忙也不会拖慢员工工具。泄露的密钥可以单独删除，不影响其他密钥。

```json
{"keys": [
  {"key": "web-chat-key", "tenant": "website-chatbot", "max_inflight": 2, "requests_per_minute": 60},
  {"key": "staff-key",    "tenant": "staff-tool"}
]}
```

```sh
oragon serve qwen2.5-1.5b --expose --auth-keys keys.json
```

完整示例：[英文 README](README.md#one-server-many-apps)。

## 平台

|  | GPU | CPU |
|---|:---:|:---:|
| macOS，Apple 芯片 | Apple GPU | 支持 |
| Linux，Intel/AMD 处理器（x86-64：Ubuntu、Debian、Red Hat、Fedora） | NVIDIA（CUDA）、Vulkan | 支持 |
| Linux，ARM 处理器（arm64：AWS Graviton、Raspberry Pi） | 目前仅 CPU | 支持 |
| Windows | 暂不支持 | 暂不支持 |

Python 3.9 至 3.13。无需 GPU；有 GPU 时会自动使用。

## 更多

完整说明、所有基准测试与方法、文档和示例请见 [英文 README](README.md) 和 [文档](https://sdk-app.oragonlabs.com/docs)。SDK 以 Apache 2.0 开源；在 macOS（Apple 芯片）和 Linux 上，免费引擎已包含在安装包中，首次运行无需下载；引擎免费使用，遵循 [Oragon 许可](LICENSING.md)。
