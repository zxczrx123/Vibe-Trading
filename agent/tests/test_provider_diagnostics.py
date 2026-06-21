"""Provider capability and diagnostic regression tests."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import PrivateAttr

from src.providers.capabilities import get_provider_capabilities
from src.providers.llm import ChatOpenAIWithReasoning, build_llm, provider_diagnostics


def test_provider_diagnostics_redacts_secrets_and_proxy_values() -> None:
    """Doctor output must be useful without leaking keys or proxy credentials."""
    import src.providers.llm as llm_mod

    llm_mod._dotenv_loaded = True
    env = {
        "LANGCHAIN_PROVIDER": "deepseek",
        "LANGCHAIN_MODEL_NAME": "deepseek-v4-pro",
        "DEEPSEEK_API_KEY": "sk-super-secret",
        "DEEPSEEK_BASE_URL": "https://api.deepseek.com/v1?token=secret",
        "HTTPS_PROXY": "http://user:pass@proxy.local:8888",
        "NO_PROXY": "localhost,127.0.0.1,::1",
        "TIMEOUT_SECONDS": "7",
        "MAX_RETRIES": "5",
    }

    with patch.dict(os.environ, env, clear=True):
        diagnostics = provider_diagnostics()

    encoded = json.dumps(diagnostics, sort_keys=True)
    assert diagnostics["provider"] == "deepseek"
    assert diagnostics["model"] == "deepseek-v4-pro"
    assert diagnostics["base_url"] == "https://api.deepseek.com"
    assert diagnostics["timeout_seconds"] == 7
    assert diagnostics["max_retries"] == 5
    assert diagnostics["api_key"]["DEEPSEEK_API_KEY"] == "set"
    assert diagnostics["proxy"]["HTTPS_PROXY"] == "http://proxy.local:8888"
    assert diagnostics["proxy"]["NO_PROXY"] == "set"
    assert "langchain-openai" in diagnostics["packages"]
    assert "sk-super-secret" not in encoded
    assert "user:pass" not in encoded
    assert "token=secret" not in encoded


def test_provider_capabilities_are_provider_specific() -> None:
    """DeepSeek, Kimi, Gemini, and OpenRouter should not share one mutation bag."""
    deepseek = get_provider_capabilities("deepseek", "deepseek-v4-pro")
    kimi = get_provider_capabilities("moonshot", "kimi-k2.6")
    gemini = get_provider_capabilities("gemini", "gemini-3.5-flash")
    openrouter = get_provider_capabilities("openrouter", "deepseek/deepseek-v4-pro")

    assert deepseek.capture_reasoning is True
    assert deepseek.send_reasoning_content is False
    assert deepseek.gemini_thought_signatures is False

    assert kimi.capture_reasoning is True
    assert kimi.send_reasoning_content is True
    assert kimi.default_headers["User-Agent"].startswith("Vibe-Trading/")

    assert gemini.gemini_thought_signatures is True
    assert gemini.send_reasoning_content is False

    assert openrouter.openrouter_reasoning_body is True
    assert openrouter.send_reasoning_content is False


def test_reasoning_effort_extra_body_is_openrouter_only() -> None:
    """LANGCHAIN_REASONING_EFFORT should not leak into official DeepSeek payloads."""
    import src.providers.llm as llm_mod

    llm_mod._dotenv_loaded = True
    captured: dict = {}

    class _FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    env = {
        "LANGCHAIN_PROVIDER": "deepseek",
        "DEEPSEEK_API_KEY": "ds-test",
        "DEEPSEEK_BASE_URL": "https://api.deepseek.com/v1",
        "LANGCHAIN_MODEL_NAME": "deepseek-v4-pro",
        "LANGCHAIN_REASONING_EFFORT": "high",
        "VIBE_TRADING_DEEPSEEK_ADAPTER": "openai-compatible",
    }
    with patch.dict(os.environ, env, clear=True):
        with patch.object(llm_mod, "ChatOpenAIWithReasoning", _FakeChatOpenAI):
            build_llm()

    assert captured["extra_body"] is None


def test_openaicustom_uses_responses_api_reasoning_effort() -> None:
    """Custom OpenAI-compatible endpoints should use Responses API reasoning."""
    import src.providers.llm as llm_mod

    llm_mod._dotenv_loaded = True
    captured: dict = {}

    class _FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    env = {
        "LANGCHAIN_PROVIDER": "openaicustom",
        "OPENAICUSTOM_API_KEY": "sk-custom",
        "OPENAICUSTOM_BASE_URL": "https://example.test/v1",
        "LANGCHAIN_MODEL_NAME": "gpt-5.5",
        "LANGCHAIN_REASONING_EFFORT": "xhigh",
    }
    with patch.dict(os.environ, env, clear=True):
        with patch.object(llm_mod, "ChatOpenAIWithReasoning", _FakeChatOpenAI):
            build_llm()

    assert captured["use_responses_api"] is True
    assert captured["reasoning"] == {"effort": "xhigh"}
    assert captured["extra_body"] is None


def test_openaicustom_can_use_chat_completions_format() -> None:
    """Custom endpoints can opt out of Responses API for compatibility."""
    import src.providers.llm as llm_mod

    llm_mod._dotenv_loaded = True
    captured: dict = {}

    class _FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    env = {
        "LANGCHAIN_PROVIDER": "openaicustom",
        "OPENAICUSTOM_API_KEY": "sk-custom",
        "OPENAICUSTOM_BASE_URL": "https://example.test/v1",
        "OPENAICUSTOM_REQUEST_FORMAT": "chat",
        "LANGCHAIN_MODEL_NAME": "gpt-5.5",
        "LANGCHAIN_REASONING_EFFORT": "xhigh",
    }
    with patch.dict(os.environ, env, clear=True):
        with patch.object(llm_mod, "ChatOpenAIWithReasoning", _FakeChatOpenAI):
            build_llm()

    assert captured.get("use_responses_api") is None
    assert "reasoning" not in captured
    assert captured["extra_body"] is None


def test_reasoning_payload_mutation_skips_responses_api_shape() -> None:
    """Responses API payloads use input, not messages, so chat-only mutation must skip."""

    class _ResponsesPayloadLLM(ChatOpenAIWithReasoning):
        _vibe_provider: str | None = PrivateAttr(default="openaicustom")

        def _capabilities(self):
            return get_provider_capabilities("openaicustom", "gpt-5.5")

    with patch.object(
        ChatOpenAIWithReasoning.__mro__[1],
        "_get_request_payload",
        return_value={"model": "gpt-5.5", "input": [{"role": "user", "content": "hi"}]},
    ):
        llm = _ResponsesPayloadLLM(
            model="gpt-5.5",
            api_key="sk-test",
            base_url="https://example.test/v1",
            use_responses_api=True,
        )
        payload = llm._get_request_payload([{"role": "user", "content": "hi"}])

    assert payload == {"model": "gpt-5.5", "input": [{"role": "user", "content": "hi"}]}


def test_responses_api_null_annotations_are_normalized() -> None:
    """Some OpenAI-compatible relays emit output_text.annotations=null."""
    content = SimpleNamespace(type="output_text", annotations=None)
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                content=[content],
            )
        ]
    )

    ChatOpenAIWithReasoning._normalize_responses_api_annotations(response)

    assert content.annotations == []


def test_stream_responses_normalizes_completed_event_annotations() -> None:
    """Streaming Responses completed events carry the full response object."""
    content = SimpleNamespace(type="output_text", annotations=None)
    response_obj = SimpleNamespace(
        output=[SimpleNamespace(type="message", content=[content])],
    )
    chunk = SimpleNamespace(type="response.completed", response=response_obj)

    class _ContextManager:
        def __enter__(self):
            return iter([chunk])

        def __exit__(self, *args: object) -> None:
            return None

    class _Responses:
        def create(self, **kwargs: object) -> _ContextManager:
            return _ContextManager()

    class _RootClient:
        responses = _Responses()

    class _ResponsesStreamingLLM(ChatOpenAIWithReasoning):
        _vibe_provider: str | None = PrivateAttr(default="openaicustom")

    def _fake_convert(chunk_arg: object, *args: object, **kwargs: object):
        assert chunk_arg is chunk
        assert content.annotations == []
        return 0, 0, 0, None

    with patch.object(
        ChatOpenAIWithReasoning,
        "_get_request_payload",
        return_value={"model": "gpt-5.5", "input": [{"role": "user", "content": "hi"}]},
    ):
        with patch("src.providers.llm._convert_responses_chunk_to_generation_chunk", _fake_convert):
            llm = _ResponsesStreamingLLM(
                model="gpt-5.5",
                api_key="sk-test",
                base_url="https://example.test/v1",
                use_responses_api=True,
            )
            object.__setattr__(llm, "root_client", _RootClient())
            list(llm._stream_responses([{"role": "user", "content": "hi"}]))


def test_stream_routes_responses_api_to_normalized_streamer() -> None:
    """Responses streaming must use the local normalization wrapper."""
    calls: list[str] = []

    class _ResponsesStreamingLLM(ChatOpenAIWithReasoning):
        def _stream_responses(self, *args: object, **kwargs: object):
            calls.append("local")
            return iter(())

    llm = _ResponsesStreamingLLM(
        model="gpt-5.5",
        api_key="sk-test",
        base_url="https://example.test/v1",
        use_responses_api=True,
    )

    assert list(llm._stream([{"role": "user", "content": "hi"}])) == []
    assert calls == ["local"]


def test_kimi_user_agent_header_is_moonshot_only() -> None:
    """Kimi whitelist headers should be scoped to Moonshot/Kimi."""
    import src.providers.llm as llm_mod

    llm_mod._dotenv_loaded = True
    captured: dict = {}

    class _FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    env = {
        "LANGCHAIN_PROVIDER": "moonshot",
        "MOONSHOT_API_KEY": "mk-test",
        "MOONSHOT_BASE_URL": "https://api.moonshot.ai/v1",
        "LANGCHAIN_MODEL_NAME": "kimi-k2.6",
    }
    with patch.dict(os.environ, env, clear=True):
        with patch.object(llm_mod, "ChatOpenAIWithReasoning", _FakeChatOpenAI):
            build_llm()

    assert captured["default_headers"]["User-Agent"].startswith("Vibe-Trading/")

    captured.clear()
    env = {
        "LANGCHAIN_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-test",
        "OPENAI_BASE_URL": "https://api.openai.com/v1",
        "LANGCHAIN_MODEL_NAME": "gpt-4",
    }
    with patch.dict(os.environ, env, clear=True):
        with patch.object(llm_mod, "ChatOpenAIWithReasoning", _FakeChatOpenAI):
            build_llm()

    assert "default_headers" not in captured


def test_kimi_user_agent_respects_moonshot_user_agent_env_var() -> None:
    """MOONSHOT_USER_AGENT should override the default User-Agent header."""
    import src.providers.llm as llm_mod

    llm_mod._dotenv_loaded = True
    captured: dict = {}

    class _FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    env = {
        "LANGCHAIN_PROVIDER": "moonshot",
        "MOONSHOT_API_KEY": "mk-test",
        "MOONSHOT_BASE_URL": "https://api.moonshot.ai/v1",
        "LANGCHAIN_MODEL_NAME": "kimi-k2.6",
        "MOONSHOT_USER_AGENT": "MyCustomAgent/2.0",
    }
    with patch.dict(os.environ, env, clear=True):
        with patch.object(llm_mod, "ChatOpenAIWithReasoning", _FakeChatOpenAI):
            llm_mod._recent_caps = None  # ensure fresh build reads env
            build_llm()

    assert captured["default_headers"]["User-Agent"] == "MyCustomAgent/2.0"

    captured.clear()
    del env["MOONSHOT_USER_AGENT"]
    with patch.dict(os.environ, env, clear=True):
        with patch.object(llm_mod, "ChatOpenAIWithReasoning", _FakeChatOpenAI):
            build_llm()

    assert captured["default_headers"]["User-Agent"].startswith("Vibe-Trading/")


def test_kimi_inference_respects_custom_user_agent() -> None:
    """Model name inference to moonshot should still use the override User-Agent."""
    moonshot = get_provider_capabilities(None, "kimi-k2.6")
    assert moonshot.name == "moonshot"
    assert "User-Agent" in moonshot.default_headers


def test_deepseek_native_adapter_is_used_when_available(monkeypatch) -> None:
    """DeepSeek should prefer the optional native adapter when installed."""
    import sys
    from types import SimpleNamespace

    import src.providers.llm as llm_mod

    llm_mod._dotenv_loaded = True
    captured: dict = {}

    class _FakeChatDeepSeek:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "langchain_deepseek", SimpleNamespace(ChatDeepSeek=_FakeChatDeepSeek))
    env = {
        "LANGCHAIN_PROVIDER": "deepseek",
        "DEEPSEEK_API_KEY": "ds-test",
        "DEEPSEEK_BASE_URL": "https://api.deepseek.com/v1",
        "LANGCHAIN_MODEL_NAME": "deepseek-v4-pro",
    }

    with patch.dict(os.environ, env, clear=True):
        llm = build_llm()

    assert isinstance(llm, _FakeChatDeepSeek)
    assert captured["model"] == "deepseek-v4-pro"
    assert captured["api_key"] == "ds-test"
    assert captured["base_url"] == "https://api.deepseek.com/v1"
