import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from jinja2 import TemplateError

from serve_coding_agent import K2HorizonEngine, model_loading_options, parse_chat_request


@pytest.mark.parametrize(
    "body",
    [
        b"{",
        b"[]",
        b'{"messages":"wrong"}',
        b'{"messages":[],"tools":"wrong"}',
        b'{"messages":[],"max_tokens":0}',
        b'{"messages":[],"stream":"false"}',
        b"\xff",
    ],
)
def test_chat_request_rejects_invalid_payloads(body: bytes) -> None:
    with pytest.raises((TypeError, UnicodeDecodeError, ValueError)):
        parse_chat_request(body)


def test_chat_request_applies_optional_defaults() -> None:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Hello"}]
    parsed = parse_chat_request(
        json.dumps(
            {
                "messages": messages,
                "temperature": None,
                "top_p": None,
                "max_tokens": None,
                "stream": False,
            }
        ).encode()
    )
    assert parsed == (messages, None, 0.2, 0.95, 4096, False)


def test_prompt_falls_back_after_jinja_template_error() -> None:
    engine = object.__new__(K2HorizonEngine)
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.side_effect = TemplateError("unsupported tool role")
    engine.tokenizer = tokenizer
    prompt = engine.format_prompt([{"role": "user", "content": "Hello"}])
    assert "<|ifm|im_start|>user" in prompt
    assert prompt.endswith("<ifm|think>\n")


def test_remote_model_requires_full_commit_revision() -> None:
    with pytest.raises(ValueError, match="full 40-character commit hash"):
        model_loading_options("IFM/K2-Horizon-3.7B", None)
    with pytest.raises(ValueError, match="full 40-character commit hash"):
        model_loading_options("IFM/K2-Horizon-3.7B", "main")

    revision = "0123456789abcdef0123456789abcdef01234567"
    assert model_loading_options("IFM/K2-Horizon-3.7B", revision) == {"revision": revision}


def test_local_model_does_not_resolve_from_hub(tmp_path) -> None:
    assert model_loading_options(str(tmp_path), None) == {"local_files_only": True}
