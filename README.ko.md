<p align="center">
  <img src="docs/media/oragon-logo.svg" width="120" alt="Oragon">
</p>

<h1 align="center">Oragon</h1>

<p align="center">
  <b>프로덕션급 LLM·음성 추론 엔진.</b><br>
  채팅, 도구, JSON, 음성 에이전트를 많은 동시 사용자에게, 여러분의 CPU 또는 GPU에서.<br>
  <b>CPU에서 Ollama 처리량의 2.3배</b>(긴 시스템 프롬프트를 공유하는 동시 요청 16개, 같은 모델 파일).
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
  <b>한국어</b> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.it.md">Italiano</a>
</p>

<p align="center"><i>번역본입니다. 내용이 다르면 영어 README가 기준입니다.</i></p>

<p align="center">
  <img src="docs/media/at-a-glance.svg" width="860" alt="Oragon / Ollama">
</p>

---

## 빠른 시작

```sh
pip install oragon
oragon try        # 작은 모델로 채팅
oragon serve      # OpenAI 호환 API와 브라우저 플레이그라운드
```

```python
from oragon import Oragon, Engine, LocalModel, user

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B)
reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

## Oragon 대 Ollama

같은 기기, 한 번에 하나씩, 양쪽 모두 16레인. Apple M4에서는 같은 모델 파일, NVIDIA T4에서는 Oragon이 16비트, Ollama가 4비트 모델. Apple M4(GPU와 CPU)에서는 모든 요청이 1,577토큰 시스템 프롬프트를 공유하고, T4에서는 공유하지 않습니다:

| 기기 | Oragon | Ollama |
|---|---|---|
| Apple M4 GPU | **721** | 496 |
| CPU 전용 | **222** | 100 |
| NVIDIA T4 | **2,080** | 743 |

<sub>초당 작성하는 텍스트(토큰), 동시 요청 16개</sub>

CPU만으로 요청 2,000개를 동시에: Oragon은 모두 응답(18분), Ollama는 10분 시점에 1,540개 미응답. CPU 수치는 아직 출시되지 않은 Oragon 빌드로 2026년 12월 29일 측정. 음성: 첫 단어까지 Oragon 158ms, Ollama 187ms(Apple M4).

Ollama가 앞서는 부분: Apple GPU에서 말하기 시작한 뒤 음성 생성 속도가 4.7배 빠름, 그리고 Apple M4 GPU에서 동시 32의 혼합 트래픽과 요청 2,000개 폭주(5.6분 대 6.9분).

## 채팅: 코드가 믿을 수 있는 답변

| 요청 | 결과 |
|---|---|
| `response_schema=` | 스키마에 맞는 데이터, 또는 `ExtractionError` |
| `response_format={"type": "choice", ...}` | 여러분의 라벨 중 정확히 하나, 또는 `matched=False` |
| `DocumentQA(...).ask()` | 출처로 검증된 인용 답변, 또는 `refused=True` |

## 음성

음성→텍스트(파일 또는 실시간), 텍스트→음성, 끼어들 수 있는 전이중 음성 에이전트를 한 번의 설치로. 여러분의 기기에서는 오디오가 기기를 떠나지 않습니다. 전화와 브라우저 통화는 유료 플랜이 필요합니다.

## 많은 사용자를 동시에

요청은 레인에서 함께 배칭되어 실행됩니다. 모든 레인이 차면 제한된 큐에서 기다리고, 큐가 가득 차면 즉시 재시도 가능한 "busy"(HTTP `429`)를 돌려주며 SDK가 대신 재시도합니다.

## 서버 하나, 앱 여러 개

한 병원이 Oragon 서버 한 대로 두 앱을 운영합니다. 웹사이트의 공개 챗봇과 직원용 도구입니다. 앱마다 자체 키와 한도(`max_inflight`: 동시에 처리하는 답변 수, `requests_per_minute`: 분당 요청 수)가 있어서, 사이트가 붐벼도 직원용 도구는 느려지지 않습니다. 유출된 키는 다른 키에 영향 없이 삭제할 수 있습니다.

```json
{"keys": [
  {"key": "web-chat-key", "tenant": "website-chatbot", "max_inflight": 2, "requests_per_minute": 60},
  {"key": "staff-key",    "tenant": "staff-tool"}
]}
```

```sh
oragon serve qwen2.5-1.5b --expose --auth-keys keys.json
```

전체 예시: [영문 README](README.md#one-server-many-apps).

## 플랫폼

|  | GPU | CPU |
|---|:---:|:---:|
| macOS, Apple 실리콘 | Apple GPU | 지원 |
| Linux, Intel·AMD 프로세서 (x86-64: Ubuntu, Debian, Red Hat, Fedora) | NVIDIA(CUDA), Vulkan | 지원 |
| Linux, ARM 프로세서 (arm64: AWS Graviton, Raspberry Pi) | 현재는 CPU만 | 지원 |
| Windows | 아직 미지원 | 아직 미지원 |

Python 3.9 ~ 3.13. GPU가 없어도 되며, 있으면 사용합니다.

## 더 보기

자세한 설명, 모든 벤치마크와 측정 방법, 문서, 예제는 [영어 README](README.md)와 [문서](https://sdk-app.oragonlabs.com/docs)에 있습니다. SDK는 Apache 2.0 오픈소스이며, macOS(Apple 실리콘)와 Linux에서는 무료 엔진이 패키지에 포함되어 처음 실행할 때 내려받을 것이 없으며, 엔진은 [Oragon 라이선스](LICENSING.md)에 따라 무료입니다.
