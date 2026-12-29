<p align="center">
  <img src="docs/media/oragon-logo.svg" width="120" alt="Oragon">
</p>

<h1 align="center">Oragon</h1>

<p align="center">
  <b>本番運用向けの LLM・音声推論エンジン。</b><br>
  チャット、ツール、JSON、音声エージェントを多数の同時ユーザーへ、あなたの CPU や GPU で。<br>
  <b>CPU で Ollama の 2.3 倍のスループット</b>（長いシステムプロンプトを共有する同時 16 リクエスト、同じモデルファイル）。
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
  <b>日本語</b> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.it.md">Italiano</a>
</p>

<p align="center"><i>翻訳版です。内容が異なる場合は英語版 README が正となります。</i></p>

<p align="center">
  <img src="docs/media/at-a-glance.svg" width="860" alt="Oragon / Ollama">
</p>

---

## クイックスタート

```sh
pip install oragon
oragon try        # 小さなモデルでチャット
oragon serve      # OpenAI 互換 API とブラウザのプレイグラウンド
```

```python
from oragon import Oragon, Engine, LocalModel, user

client = Oragon(engine=Engine.EMBEDDED, model=LocalModel.QWEN2_5_1_5B)
reply = client.chat.generate(messages=[user("Name one primary color.")])
print(reply.choices[0].message.content)
```

## Oragon と Ollama の比較

同じマシン、一度に一つずつ、どちらも 16 レーン。Apple M4 では同じモデルファイル、NVIDIA T4 では Oragon が 16 ビット、Ollama が 4 ビットのモデル。Apple M4（GPU と CPU）では全リクエストが 1,577 トークンのシステムプロンプトを共有し、T4 では共有しません：

| マシン | Oragon | Ollama |
|---|---|---|
| Apple M4 GPU | **721** | 496 |
| CPU のみ | **222** | 100 |
| NVIDIA T4 | **2,080** | 743 |

<sub>1 秒あたりに書くテキスト量（トークン）、同時 16 リクエスト</sub>

CPU のみで 2,000 件を同時に送信：Oragon はすべて応答（18 分）、Ollama は 10 分の時点で 1,540 件が未応答。CPU の数値は未リリースの Oragon で 2026 年 12 月 29 日に測定。音声：最初の単語まで Oragon 158 ミリ秒、Ollama 187 ミリ秒（Apple M4）。

Ollama が先行する点：Apple GPU 上で話し始めた後の音声生成が 4.7 倍速いこと、そして Apple M4 GPU での 32 同時の混在トラフィックと 2,000 件の殺到（5.6 分対 6.9 分）。

## チャット：コードが信頼できる回答

| リクエスト | 得られるもの |
|---|---|
| `response_schema=` | スキーマに合うデータ、または `ExtractionError` |
| `response_format={"type": "choice", ...}` | 指定したラベルのうちちょうど一つ、または `matched=False` |
| `DocumentQA(...).ask()` | 出典で確認された引用付きの回答、または `refused=True` |

## 音声

音声認識（ファイルまたはリアルタイム）、音声合成、割り込みできる全二重の音声エージェントを一度のインストールで。あなたのマシンでは音声がマシンの外に出ません。電話とブラウザ通話は有料プランが必要です。

## 多数のユーザーを同時に

リクエストはレーンで並べてバッチ実行されます。すべてのレーンが埋まると上限付きのキューで待ち、キューが満杯ならすぐに再試行可能な「busy」（HTTP `429`）を返し、SDK が再試行します。

## 1 台のサーバー、複数のアプリ

あるクリニックは 1 台の Oragon サーバーで 2 つのアプリを動かしています。サイト上の公開チャットボットと、スタッフ用ツールです。アプリごとに専用のキーと上限（`max_inflight`：同時に処理する回答数、`requests_per_minute`：1 分あたりのリクエスト数）があるので、サイトが混んでもスタッフ側は遅くなりません。漏れたキーは、ほかのキーに影響を与えずに削除できます。

```json
{"keys": [
  {"key": "web-chat-key", "tenant": "website-chatbot", "max_inflight": 2, "requests_per_minute": 60},
  {"key": "staff-key",    "tenant": "staff-tool"}
]}
```

```sh
oragon serve qwen2.5-1.5b --expose --auth-keys keys.json
```

完全な例：[英語の README](README.md#one-server-many-apps)。

## プラットフォーム

|  | GPU | CPU |
|---|:---:|:---:|
| macOS、Apple シリコン | Apple GPU | 対応 |
| Linux（Intel / AMD プロセッサ、x86-64：Ubuntu、Debian、Red Hat、Fedora） | NVIDIA（CUDA）、Vulkan | 対応 |
| Linux（ARM プロセッサ、arm64：AWS Graviton、Raspberry Pi） | 現在は CPU のみ | 対応 |
| Windows | 未対応 | 未対応 |

Python 3.9 から 3.13。GPU は不要で、あれば使います。

## 詳しくは

詳しい説明、すべてのベンチマークと方法、ドキュメント、サンプルは[英語の README](README.md)と[ドキュメント](https://sdk-app.oragonlabs.com/docs)にあります。SDK は Apache 2.0 のオープンソースで、macOS（Apple シリコン）と Linux では無料のエンジンがパッケージに含まれているため初回実行時のダウンロードは不要で、エンジンは[Oragon ライセンス](LICENSING.md)のもとで無料です。
