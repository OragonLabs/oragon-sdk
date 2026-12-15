"""The framework adapters in `oragon.integrations`, against a fake server.

Each framework is used for real when it is installed. When it is not, a
small stand-in module with the same names takes its place, so what is
checked is the adapter's half: the server found, the request sent, the
answer, tool calls and usage handed back in the framework's shapes, and a
clear ImportError naming the extra when the framework is missing.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import types
import typing
from pathlib import Path

import pydantic
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fake_openai_server import FakeServer  # noqa: E402

from oragon import _observability  # noqa: E402
from oragon.integrations import _common  # noqa: E402
from oragon.runtimes import _discover, _profiles  # noqa: E402


@pytest.fixture(autouse=True)
def _private(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ORAGON_OBSERVABILITY", "0")
    _profiles._reset_for_tests()
    _common._reset_for_tests()
    yield
    _common._reset_for_tests()
    _profiles._reset_for_tests()


@pytest.fixture
def server():
    fake = FakeServer(flavor="ollama", models=["qwen2.5:1.5b"])
    yield fake
    fake.close()


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _fresh(module: str) -> typing.Any:
    sys.modules.pop(module, None)
    return importlib.import_module(module)


def _stub(monkeypatch, modules: typing.Dict[str, typing.Dict[str, typing.Any]]) -> None:
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)


# -- missing frameworks -------------------------------------------------------


@pytest.mark.parametrize("adapter,framework,extra", [
    ("oragon.integrations.langchain", "langchain_core", "langchain"),
    ("oragon.integrations.llama_index", "llama_index.core", "llama-index"),
    ("oragon.integrations.llm_plugin", "llm", "llm"),
])
def test_a_missing_framework_names_the_extra(monkeypatch, adapter, framework, extra):
    monkeypatch.setitem(sys.modules, framework, None)
    monkeypatch.delitem(sys.modules, adapter, raising=False)
    with pytest.raises(ImportError) as caught:
        importlib.import_module(adapter)
    assert f'pip install "oragon[{extra}]"' in str(caught.value)


def test_pydantic_ai_missing_names_the_extra(monkeypatch, server):
    monkeypatch.setitem(sys.modules, "pydantic_ai", None)
    monkeypatch.setitem(sys.modules, "pydantic_ai.models.openai", None)
    monkeypatch.setitem(sys.modules, "pydantic_ai.providers.openai", None)
    pai = _fresh("oragon.integrations.pydantic_ai")
    with pytest.raises(ImportError) as caught:
        pai.model(base_url=server.root)
    assert 'pip install "oragon[pydantic-ai]"' in str(caught.value)


def test_importing_the_package_imports_no_framework(monkeypatch):
    for name in ("langchain_core", "llama_index", "pydantic_ai", "llm"):
        monkeypatch.setitem(sys.modules, name, None)
    _fresh("oragon.integrations")


# -- LangChain ---------------------------------------------------------------


def _langchain_stub(monkeypatch) -> None:
    class _Message:
        type = "base"

        def __init__(self, content: typing.Any = "", **kw: typing.Any):
            self.content = content
            self.tool_calls = kw.pop("tool_calls", [])
            self.tool_call_chunks = kw.pop("tool_call_chunks", [])
            self.usage_metadata = kw.pop("usage_metadata", None)
            self.response_metadata = kw.pop("response_metadata", {})
            self.tool_call_id = kw.pop("tool_call_id", None)

    def kind(name: str, type_: str) -> type:
        return type(name, (_Message,), {"type": type_})

    class _Result:
        def __init__(self, **kw: typing.Any):
            self.__dict__.update(kw)

    class BaseChatModel(pydantic.BaseModel):
        def invoke(self, messages: typing.Any, **kw: typing.Any) -> typing.Any:
            return self._generate(messages, **kw).generations[0].message

        def stream(self, messages: typing.Any, **kw: typing.Any) -> typing.Iterator[typing.Any]:
            for chunk in self._stream(messages, **kw):
                yield chunk.message

        def bind(self, **bound: typing.Any) -> typing.Any:
            return types.SimpleNamespace(invoke=lambda messages: self.invoke(messages, **bound))

    class LLM(pydantic.BaseModel):
        def invoke(self, prompt: str, **kw: typing.Any) -> str:
            return self._call(prompt, **kw)

        def stream(self, prompt: str, **kw: typing.Any) -> typing.Iterator[str]:
            for chunk in self._stream(prompt, **kw):
                yield chunk.text

    def convert_to_openai_tool(tool: typing.Any) -> typing.Dict[str, typing.Any]:
        return tool if isinstance(tool, dict) else {"type": "function", "function": {"name": tool.__name__, "parameters": {}}}

    _stub(monkeypatch, {
        "langchain_core": {},
        "langchain_core.callbacks": {"CallbackManagerForLLMRun": object},
        "langchain_core.language_models": {},
        "langchain_core.language_models.chat_models": {"BaseChatModel": BaseChatModel},
        "langchain_core.language_models.llms": {"LLM": LLM},
        "langchain_core.messages": {
            "AIMessage": kind("AIMessage", "ai"), "AIMessageChunk": kind("AIMessageChunk", "AIMessageChunk"),
            "BaseMessage": _Message, "HumanMessage": kind("HumanMessage", "human"),
            "SystemMessage": kind("SystemMessage", "system"), "ToolMessage": kind("ToolMessage", "tool"),
        },
        "langchain_core.outputs": {
            "ChatGeneration": _Result, "ChatGenerationChunk": _Result, "ChatResult": _Result, "GenerationChunk": _Result,
        },
        "langchain_core.utils": {},
        "langchain_core.utils.function_calling": {"convert_to_openai_tool": convert_to_openai_tool},
    })


@pytest.fixture
def langchain(monkeypatch):
    if not _installed("langchain_core"):
        _langchain_stub(monkeypatch)
    module = _fresh("oragon.integrations.langchain")
    yield module
    sys.modules.pop("oragon.integrations.langchain", None)
    sys.modules.pop("oragon.llm", None)


def test_langchain_chat_model_on_any_server(langchain, server, monkeypatch):
    from langchain_core.messages import HumanMessage, SystemMessage

    monkeypatch.setenv("ORAGON_OBSERVABILITY", "1")
    server.reply("Niger, Benue, Kaduna", usage={"prompt_tokens": 12, "completion_tokens": 6})
    chat = langchain.OragonChatModel(base_url=server.root, temperature=0.2, max_tokens=50)
    answer = chat.invoke([SystemMessage(content="Be brief."), HumanMessage(content="Three rivers?")])
    assert answer.content == "Niger, Benue, Kaduna"
    assert answer.usage_metadata["input_tokens"] == 12 and answer.usage_metadata["output_tokens"] == 6
    sent = server.requests[-1]["body"]
    assert sent["model"] == "qwen2.5:1.5b" and sent["temperature"] == 0.2 and sent["max_tokens"] == 50
    assert [m["role"] for m in sent["messages"]] == ["system", "user"]
    # Counted with every other request, under the server's runtime.
    assert _observability.summary(days=1)["by_runtime"]["ollama"]["requests"] == 1


def test_langchain_tool_calls_come_back_parsed(langchain, server):
    from langchain_core.messages import HumanMessage

    server.reply(None, tool_calls=[{"id": "c1", "type": "function",
                                   "function": {"name": "lookup", "arguments": '{"word": "sun"}'}}],
                 finish_reason="tool_calls")
    tool = {"type": "function", "function": {"name": "lookup", "description": "Look a word up.",
                                             "parameters": {"type": "object", "properties": {"word": {"type": "string"}}}}}
    bound = langchain.OragonChatModel(base_url=server.root).bind_tools([tool])
    message = bound.invoke([HumanMessage(content="find sun")])
    assert message.tool_calls[0]["name"] == "lookup" and message.tool_calls[0]["args"] == {"word": "sun"}
    assert server.requests[-1]["body"]["tools"][0]["function"]["name"] == "lookup"


def test_langchain_messages_with_tool_turns_convert(langchain):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    wire = langchain.to_openai_messages([
        HumanMessage(content="hi"),
        AIMessage(content="", tool_calls=[{"name": "lookup", "args": {"word": "sun"}, "id": "c1"}]),
        ToolMessage(content="a star", tool_call_id="c1"),
    ])
    assert wire[1]["tool_calls"][0]["function"] == {"name": "lookup", "arguments": json.dumps({"word": "sun"})}
    assert wire[2] == {"role": "tool", "content": "a star", "tool_call_id": "c1"}


def test_langchain_streaming(langchain, server):
    from langchain_core.messages import HumanMessage

    server.stream([{"content": "Hel"}, {"content": "lo"}, {"finish_reason": "stop"}],
                  usage={"prompt_tokens": 3, "completion_tokens": 2})
    chunks = list(langchain.OragonChatModel(base_url=server.root).stream([HumanMessage(content="x")]))
    assert "".join(c.content for c in chunks) == "Hello"


def test_the_old_llm_class_works_on_any_server(langchain, server):
    server.reply("Arr, matey")
    from oragon.llm import OragonChat

    llm = OragonChat(base_url=server.root, model_name="qwen2.5:1.5b")
    assert llm.invoke("Say hi like a pirate") == "Arr, matey"
    sent = server.requests[-1]["body"]
    assert sent["messages"] == [{"role": "user", "content": "Say hi like a pirate"}]
    assert sent["max_tokens"] == 750


def test_the_old_llm_class_streams(langchain, server):
    server.stream([{"content": "a"}, {"content": "b"}, {"finish_reason": "stop"}])
    from oragon.llm import OragonChat

    assert "".join(OragonChat(base_url=server.root, streaming=True).stream("x")) == "ab"


# -- Pydantic AI ---------------------------------------------------------------


@pytest.fixture
def pydantic_ai(monkeypatch):
    if not _installed("pydantic_ai"):
        class OpenAIProvider:
            def __init__(self, base_url: str, api_key: str):
                self.base_url, self.api_key = base_url, api_key

        class OpenAIChatModel:
            def __init__(self, model_name: str, provider: typing.Any, **kw: typing.Any):
                self.model_name, self._provider, self.kw = model_name, provider, kw

            @property
            def base_url(self) -> str:
                return self._provider.base_url

        _stub(monkeypatch, {
            "pydantic_ai": {}, "pydantic_ai.models": {}, "pydantic_ai.providers": {},
            "pydantic_ai.models.openai": {"OpenAIChatModel": OpenAIChatModel},
            "pydantic_ai.providers.openai": {"OpenAIProvider": OpenAIProvider},
        })
    return _fresh("oragon.integrations.pydantic_ai")


def test_pydantic_ai_model_points_at_the_server(pydantic_ai, server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-this-server")
    found = pydantic_ai.model(base_url=server.root)
    assert found.model_name == "qwen2.5:1.5b"
    assert str(found.base_url).rstrip("/") == server.root + "/v1"
    provider = pydantic_ai.provider(base_url=server.root)
    assert str(provider.base_url).rstrip("/") == server.root + "/v1"


def test_pydantic_ai_with_no_model_on_the_server_says_how_to_get_one(pydantic_ai):
    from oragon.local.errors import ModelNotFoundError

    empty = FakeServer(flavor="ollama", models=[])
    try:
        with pytest.raises(ModelNotFoundError) as caught:
            pydantic_ai.model(base_url=empty.root)
        assert "ollama pull NAME" in str(caught.value)
    finally:
        empty.close()


@pytest.mark.skipif(not _installed("pydantic_ai"), reason="needs Pydantic AI installed")
def test_pydantic_ai_agent_runs_end_to_end(pydantic_ai, server, monkeypatch):
    from pydantic_ai import Agent

    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-this-server")
    server.reply("Abuja", usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6})
    result = Agent(pydantic_ai.model(base_url=server.root)).run_sync("Capital of Nigeria?")
    assert result.output == "Abuja"
    sent = server.requests[-1]
    assert sent["path"] == "/v1/chat/completions" and sent["body"]["model"] == "qwen2.5:1.5b"


# -- LlamaIndex ----------------------------------------------------------------


def _llama_stub(monkeypatch) -> None:
    class _Plain:
        def __init__(self, **kw: typing.Any):
            self.__dict__.update(kw)

    class ChatMessage(_Plain):
        def __init__(self, role: str = "user", content: typing.Optional[str] = None, **kw: typing.Any):
            super().__init__(role=role, content=content, **kw)

    class ChatResponse(_Plain):
        def __init__(self, message: typing.Any, delta: typing.Optional[str] = None, raw: typing.Any = None):
            super().__init__(message=message, delta=delta, raw=raw)

    class CompletionResponse(_Plain):
        def __init__(self, text: str, delta: typing.Optional[str] = None, raw: typing.Any = None):
            super().__init__(text=text, delta=delta, raw=raw)

    def passthrough() -> typing.Callable[[typing.Any], typing.Any]:
        return lambda fn: fn

    _stub(monkeypatch, {
        "llama_index": {}, "llama_index.core": {}, "llama_index.core.bridge": {},
        "llama_index.core.bridge.pydantic": {"Field": pydantic.Field},
        "llama_index.core.llms": {
            "ChatMessage": ChatMessage, "ChatResponse": ChatResponse, "ChatResponseGen": typing.Iterator,
            "CompletionResponse": CompletionResponse, "CompletionResponseGen": typing.Iterator,
            "CustomLLM": pydantic.BaseModel, "LLMMetadata": _Plain,
        },
        "llama_index.core.llms.callbacks": {"llm_chat_callback": passthrough, "llm_completion_callback": passthrough},
    })


@pytest.fixture
def llama_index(monkeypatch):
    if not _installed("llama_index.core"):
        _llama_stub(monkeypatch)
    module = _fresh("oragon.integrations.llama_index")
    yield module
    sys.modules.pop("oragon.integrations.llama_index", None)


def test_llama_index_complete_and_chat(llama_index, server):
    from llama_index.core.llms import ChatMessage

    server.reply("forty-two")
    server.reply("hello back")
    llm = llama_index.OragonLLM(base_url=server.root, max_tokens=20)
    assert llm.complete("the answer?").text == "forty-two"
    reply = llm.chat([ChatMessage(role="system", content="Be kind."), ChatMessage(role="user", content="hello")])
    assert reply.message.content == "hello back"
    assert [m["role"] for m in server.requests[-1]["body"]["messages"]] == ["system", "user"]
    assert server.requests[-1]["body"]["max_tokens"] == 20


def test_llama_index_streams(llama_index, server):
    server.stream([{"content": "Hel"}, {"content": "lo"}, {"finish_reason": "stop"}])
    parts = list(llama_index.OragonLLM(base_url=server.root).stream_complete("x"))
    assert [p.delta for p in parts] == ["Hel", "lo"] and parts[-1].text == "Hello"


def test_llama_index_reads_the_context_window_from_the_server(llama_index):
    studio = FakeServer(flavor="lmstudio", models=["llama-8b"], context=8192)
    try:
        meta = llama_index.OragonLLM(base_url=studio.root).metadata
        assert meta.context_window == 8192 and meta.model_name == "llama-8b" and meta.is_chat_model
    finally:
        studio.close()


# -- the llm command-line tool -------------------------------------------------


@pytest.fixture
def llm_plugin(monkeypatch):
    if not _installed("llm"):
        class Options(pydantic.BaseModel):
            pass

        class Model:
            pass

        _stub(monkeypatch, {"llm": {"Model": Model, "Options": Options, "hookimpl": lambda fn: fn}})
    module = _fresh("oragon.integrations.llm_plugin")
    yield module
    sys.modules.pop("oragon.integrations.llm_plugin", None)


class _Response:
    def __init__(self) -> None:
        self.usage: typing.Optional[typing.Tuple[typing.Any, typing.Any]] = None

    def set_usage(self, input: typing.Any = None, output: typing.Any = None, details: typing.Any = None) -> None:
        self.usage = (input, output)


def test_llm_plugin_registers_the_models_found(llm_plugin, server, monkeypatch):
    monkeypatch.setattr(_discover, "_candidates", lambda: [("127.0.0.1", server.port)])
    registered = []
    llm_plugin.register_models(registered.append)
    assert [m.model_id for m in registered] == ["ollama/qwen2.5:1.5b"]

    server.reply("Lagos", usage={"prompt_tokens": 8, "completion_tokens": 1})
    earlier = types.SimpleNamespace(prompt=types.SimpleNamespace(prompt="Hi"), text=lambda: "Hello")
    prompt = types.SimpleNamespace(prompt="Largest city?", system="Be brief.", options=None)
    response = _Response()
    out = "".join(registered[0].execute(prompt, False, response, types.SimpleNamespace(responses=[earlier])))
    assert out == "Lagos" and response.usage == (8, 1)
    assert [m["role"] for m in server.requests[-1]["body"]["messages"]] == ["system", "user", "assistant", "user"]


def test_llm_plugin_streams(llm_plugin, server):
    server.stream([{"content": "a"}, {"content": "b"}, {"finish_reason": "stop"}],
                  usage={"prompt_tokens": 2, "completion_tokens": 2})
    model = llm_plugin.OragonServerModel("ollama", server.root + "/v1", "qwen2.5:1.5b")
    response = _Response()
    prompt = types.SimpleNamespace(prompt="x", system=None, options=None)
    assert list(model.execute(prompt, True, response, None)) == ["a", "b"]
    assert response.usage == (2, 2)


def test_llm_plugin_discovery_can_be_turned_off(llm_plugin, monkeypatch):
    monkeypatch.setenv("ORAGON_LLM_DISCOVER", "0")
    monkeypatch.setattr(_discover, "discover", lambda: pytest.fail("looked for servers"))
    assert llm_plugin.models() == []
