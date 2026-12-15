"""Tests for lib.dataset module."""

import json
import logging
from importlib import import_module
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from lib.config import TrainingConfig
from lib.dataset import (
    ALPACA_PROMPT_TEMPLATE,
    CHATML_PROMPT_TEMPLATE,
    DEFAULT_RUST_SYSTEM_PROMPT,
    _expand_rows,  # pyright: ignore[reportPrivateUsage]
    check_training_lengths,
    format_alpaca_prompts,
    format_chatml_prompts,
    load_and_prepare_dataset,
)
from lib.engine import run_sft_training


def test_format_chatml_prompts_with_and_without_input() -> None:
    """Verify format_chatml_prompts handles records with input and without input."""
    examples = {
        "instruction": ["Explain Rust ownership", "Fix this code"],
        "input": ["", "fn main() { let x = 1; }"],
        "output": ["Ownership is a core Rust feature.", "Here is the fix."],
    }
    res = format_chatml_prompts(examples)
    assert "text" in res
    assert len(res["text"]) == 2

    # First record has no input, user_message should just be the instruction
    expected_msg_0 = CHATML_PROMPT_TEMPLATE.format(
        system_prompt=DEFAULT_RUST_SYSTEM_PROMPT,
        user_message="Explain Rust ownership",
        assistant_message="Ownership is a core Rust feature.",
    )
    assert res["text"][0] == expected_msg_0

    # Second record has input, user_message should be instruction + \n + input
    expected_msg_1 = CHATML_PROMPT_TEMPLATE.format(
        system_prompt=DEFAULT_RUST_SYSTEM_PROMPT,
        user_message="Fix this code\nfn main() { let x = 1; }",
        assistant_message="Here is the fix.",
    )
    assert res["text"][1] == expected_msg_1


def test_format_chatml_prompts_custom_system_prompt() -> None:
    """Verify custom system prompt in format_chatml_prompts."""
    examples = {
        "instruction": ["Do something"],
        "input": [""],
        "output": ["Done"],
    }
    custom_sys = "Custom system prompt."
    res = format_chatml_prompts(examples, system_prompt=custom_sys)
    assert custom_sys in res["text"][0]


def test_format_alpaca_prompts() -> None:
    """Verify format_alpaca_prompts generates Alpaca prompt format."""
    examples = {
        "instruction": ["Write a macro"],
        "input": ["macro_rules! my_macro"],
        "output": ["macro_rules! my_macro { () => {} }"],
    }
    res = format_alpaca_prompts(examples)
    assert "text" in res
    assert len(res["text"]) == 1

    expected = ALPACA_PROMPT_TEMPLATE.format(
        "Write a macro",
        "macro_rules! my_macro",
        "macro_rules! my_macro { () => {} }",
    )
    assert res["text"][0] == expected


def test_load_and_prepare_dataset_with_tokenizer() -> None:
    """Verify load_and_prepare_dataset loads, formats, and measures token length."""
    mock_raw_dataset = [{"instruction": "test", "input": "", "output": "result"}]

    class MockDataset(list[dict[str, str]]):
        def map(self, fn: object, batched: bool = True) -> "MockDataset":
            assert callable(fn) and batched
            return MockDataset([{"text": "Sample prompt text"}])

    mock_loaded = MockDataset(mock_raw_dataset)

    mock_tokenizer = MagicMock()
    mock_tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    logger = logging.getLogger("test_dataset")

    with patch("lib.dataset.load_dataset", return_value=mock_loaded) as mock_load:
        formatted = load_and_prepare_dataset(
            data_file="dummy.jsonl",
            prompt_formatter_fn=lambda x: x,
            tokenizer=mock_tokenizer,
            max_seq_length=1024,
            logger=logger,
        )
        mock_load.assert_called_once_with("json", data_files="dummy.jsonl", split="train")
        assert len(formatted) == 1
        assert formatted[0]["text"] == "Sample prompt text"
        mock_tokenizer.encode.assert_called_once_with("Sample prompt text")


def test_load_and_prepare_dataset_without_tokenizer_and_unsized() -> None:
    """Verify load_and_prepare_dataset when dataset is unsized and tokenizer is None."""

    class UnsizedDataset:
        def map(self, fn: object, batched: bool = True) -> list[dict[str, str]]:
            assert callable(fn) and batched
            return [{"text": "Mapped text"}]

    mock_loaded = UnsizedDataset()

    with patch("lib.dataset.load_dataset", return_value=mock_loaded):
        res = load_and_prepare_dataset(
            data_file="dummy.jsonl",
            prompt_formatter_fn=lambda x: x,
            tokenizer=None,
            logger=None,
        )
        assert len(res) == 1
        assert res[0]["text"] == "Mapped text"


def test_load_and_prepare_dataset_empty_with_tokenizer() -> None:
    """Verify load_and_prepare_dataset when formatted dataset has length 0."""

    class MockEmptyDataset(list[dict[str, str]]):
        def map(self, fn: object, batched: bool = True) -> "MockEmptyDataset":
            assert callable(fn) and batched
            return MockEmptyDataset()

    mock_loaded = MockEmptyDataset()
    mock_tokenizer = MagicMock()

    with patch("lib.dataset.load_dataset", return_value=mock_loaded):
        res = load_and_prepare_dataset(
            data_file="empty.jsonl",
            prompt_formatter_fn=lambda x: x,
            tokenizer=mock_tokenizer,
            max_seq_length=None,
        )
        assert len(res) == 0
        mock_tokenizer.encode.assert_not_called()


class CharacterTokenizer:
    eos_token = "<|im_end|>"

    def encode(self, text: str) -> list[int]:
        return [0, *map(ord, text)]


def _write_rows(path: Path, *rows: dict[str, str]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _row(output: str) -> dict[str, str]:
    return {"instruction": "Explain Rust 1.80", "input": "crate::Δ", "output": output}


def _chat(output: str) -> str:
    return format_chatml_prompts({k: [v] for k, v in _row(output).items()})["text"][0]


def test_standalone_exact_limit_and_template_overhead(tmp_path: Path) -> None:
    path = tmp_path / "custom.jsonl"
    _write_rows(path, _row("first"), _row("second"))
    tokenizer = CharacterTokenizer()
    limit = len(tokenizer.encode(_chat("second")))
    result = load_and_prepare_dataset(str(path), format_chatml_prompts, tokenizer, limit)
    assert isinstance(result, import_module("datasets").Dataset)
    assert result[:] == {
        **{key: [value, _row("second")[key]] for key, value in _row("first").items()},
        "text": [_chat("first"), _chat("second")],
    }
    with pytest.raises(ValueError, match=rf"custom.jsonl.*row 2.*{limit}.*{limit - 1}"):
        load_and_prepare_dataset(str(path), format_chatml_prompts, tokenizer, limit - 1)

    alpaca = ALPACA_PROMPT_TEMPLATE.format(*_row("second").values())
    length = len(tokenizer.encode(alpaca + tokenizer.eos_token))
    with pytest.raises(ValueError, match=rf"row 2.*{length}.*{length - 1}"):
        load_and_prepare_dataset(str(path), format_alpaca_prompts, tokenizer, length - 1)


def test_split_document_preserves_order_context_and_fences(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    code = "````rust\nfn demo() {\n\n    // ```\n}\n````\n"
    output = "First paragraph\n## Details\nsecond paragraph\n\n" + code + "Final Δ"
    _write_rows(path, _row("before"), _row(output), _row("after"))
    _write_rows(
        path.with_suffix(".provenance.jsonl"),
        {"kind": "answer"},
        {"kind": "document", "source_group": "book"},
        {"kind": "answer"},
    )
    original = path.read_bytes()
    tokenizer = CharacterTokenizer()
    limit = len(tokenizer.encode(_chat(code)))
    result = load_and_prepare_dataset(str(path), format_chatml_prompts, tokenizer, limit)
    assert result[0]["text"] == _chat("before")
    assert result[-1]["text"] == _chat("after")
    parts = list(result)[1:-1]
    assert "".join(part["output"] for part in parts) == output
    assert code in [part["output"] for part in parts]
    for part in parts:
        assert part["_source_row"] == 2
        assert part["text"] == _chat(part["output"])
        assert len(tokenizer.encode(part["text"])) <= limit
    assert path.read_bytes() == original


def test_standalone_document_requires_explicit_kind(tmp_path: Path) -> None:
    path = tmp_path / "custom.jsonl"
    output = "first\n\nsecond"
    tokenizer = CharacterTokenizer()
    limit = len(tokenizer.encode(_chat("first\n\n")))
    _write_rows(path, _row(output))
    with pytest.raises(ValueError, match="row 1"):
        load_and_prepare_dataset(str(path), format_chatml_prompts, tokenizer, limit)

    _write_rows(path, {**_row(output), "kind": "document", "id": "book"})
    result = load_and_prepare_dataset(str(path), format_chatml_prompts, tokenizer, limit)
    assert result[:]["output"] == ["first\n\n", "second"]
    assert result[:]["id"] == ["book", "book"]


def test_empty_document_is_rejected_without_dropping_its_row(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    _write_rows(path, _row(""))
    provenance = path.with_suffix(".provenance.jsonl")
    _write_rows(provenance, {"kind": "document"})
    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError, match="document has no content"):
        load_and_prepare_dataset(str(path), format_chatml_prompts, tokenizer, 1)


def test_list_datasets_are_expanded_when_document_parts_are_created(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    output = "first paragraph\n\nsecond paragraph"
    row = {**_row(output), "text": _chat(output)}
    provenance = tmp_path / "provenance.jsonl"
    _write_rows(provenance, {"kind": "document", "source_group": "book"})
    tokenizer = CharacterTokenizer()
    limit = len(tokenizer.encode(_chat("first paragraph\n\n")))
    result = check_training_lengths(
        [row],
        tokenizer,
        limit,
        str(path),
        format_chatml_prompts,
        provenance=provenance,
    )
    assert [part["output"] for part in result] == [
        "first paragraph\n\n",
        "second paragraph",
    ]

    with pytest.raises(ValueError, match="has no parts"):
        _expand_rows([row], {0: []})


def test_tokenizer_is_required_for_sequence_limit(tmp_path: Path) -> None:
    dataset = MagicMock()
    dataset.map.return_value = dataset
    with (
        patch(
            "lib.dataset.load_dataset",
            return_value=dataset,
        ),
        pytest.raises(ValueError, match="tokenizer is required"),
    ):
        load_and_prepare_dataset(
            str(tmp_path / "train.jsonl"),
            format_chatml_prompts,
            tokenizer=None,
            max_seq_length=10,
        )


@pytest.mark.parametrize(
    ("kind", "output"),
    [
        ("answer", "first\n\nsecond\n\nthird"),
        ("document", "~~~rust\none\n\ntwo\n~~~"),
        ("document", "first\n\none long paragraph"),
    ],
)
def test_indivisible_rows_block_training(tmp_path: Path, kind: str, output: str) -> None:
    path = tmp_path / "train.jsonl"
    _write_rows(path, _row(output))
    _write_rows(path.with_suffix(".provenance.jsonl"), {"kind": kind, "source_group": "book"})
    tokenizer = CharacterTokenizer()
    limit = len(tokenizer.encode(_chat("1234567890")))
    with pytest.raises(ValueError, match=rf"row 1.*book.*\d+ tokens.*{limit}"):
        load_and_prepare_dataset(str(path), format_chatml_prompts, tokenizer, limit)


@pytest.mark.parametrize(
    "columns",
    [{"text": ["short", "much longer"]}, {"input_ids": [[1], [2] * 17]}],
)
def test_direct_training_rejects_oversized_examples(
    columns: dict[str, list[str] | list[list[int]]],
) -> None:
    dataset = import_module("datasets").Dataset.from_dict(columns)
    config = TrainingConfig(model_path="test/model", max_seq_length=16)
    with patch("lib.engine.SFTTrainer") as trainer, pytest.raises(ValueError, match="row 2"):
        run_sft_training(None, CharacterTokenizer(), dataset, config)
    trainer.assert_not_called()
