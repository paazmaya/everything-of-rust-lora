"""
Dataset loading and prompt formatting utilities.
"""

import json
import logging
import re
from collections.abc import Callable, Iterator, Sized
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

_logger = logging.getLogger("rust_lora.dataset")

DEFAULT_RUST_SYSTEM_PROMPT = (
    "You are an expert Rust programmer, specializing in systems programming, "
    "async Rust, ESP32 embedded development, and popular Rust libraries."
)

CHATML_PROMPT_TEMPLATE = (
    "<|im_start|>system\n"
    "{system_prompt}<|im_end|>\n"
    "<|im_start|>user\n"
    "{user_message}<|im_end|>\n"
    "<|im_start|>assistant\n"
    "{assistant_message}<|im_end|>"
)

ALPACA_PROMPT_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""


def format_chatml_prompts(
    examples: dict[str, list[str]],
    system_prompt: str = DEFAULT_RUST_SYSTEM_PROMPT,
) -> dict[str, list[str]]:
    """Format instruction examples into standard ChatML format."""
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    texts: list[str] = []
    for instruction, input_text, output in zip(instructions, inputs, outputs, strict=False):
        user_msg = f"{instruction}\n{input_text}" if input_text else instruction
        text = CHATML_PROMPT_TEMPLATE.format(
            system_prompt=system_prompt,
            user_message=user_msg,
            assistant_message=output,
        )
        texts.append(text)
    return {"text": texts}


def format_alpaca_prompts(examples: dict[str, list[str]]) -> dict[str, list[str]]:
    """Format instruction examples into Alpaca prompt format."""
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    texts: list[str] = []
    for instruction, input_text, output in zip(instructions, inputs, outputs, strict=False):
        text = ALPACA_PROMPT_TEMPLATE.format(instruction, input_text, output)
        texts.append(text)
    return {"text": texts}


PromptFormatter = Callable[[dict[str, list[str]]], dict[str, list[str]]]


class _RawDataset(Protocol):
    def map(self, function: PromptFormatter, *, batched: bool) -> Any:
        """Apply a batched prompt formatter."""
        ...


class _LoadDataset(Protocol):
    def __call__(self, path: str, *, data_files: str, split: str) -> _RawDataset: ...


load_dataset: _LoadDataset = import_module("datasets").load_dataset


def format_probe_prompt(question: str, formatter: PromptFormatter) -> str:
    """Build a training-native prompt ending at the assistant answer."""
    marker = "__RUST_LORA_BENCHMARK_ANSWER__"
    text = formatter({"instruction": [question], "input": [""], "output": [marker]})["text"][0]
    if text.count(marker) != 1:
        raise ValueError(
            "Training prompt formatter must preserve the assistant answer exactly once"
        )
    return text.split(marker, 1)[0]


def _document_blocks(output: str) -> Iterator[str]:
    """Yield lossless Markdown units; even an unterminated fence stays together."""
    lines: list[str] = []
    fence = ""
    boundary = False
    for line in output.splitlines(keepends=True):
        stripped = line.strip()
        if fence:
            lines.append(line)
            if stripped.startswith(fence) and not stripped.strip(fence[0]):
                fence = ""
                boundary = True
            continue
        opener = re.match(r"`{3,}|~{3,}", stripped)
        heading = re.match(r"#{1,6}(?:\s|$)", stripped)
        if stripped and lines and (boundary or opener or heading):
            yield "".join(lines)
            lines.clear()
        lines.append(line)
        boundary = not stripped
        if opener:
            fence = opener.group()
    if lines:
        yield "".join(lines)


def _token_count(text: str, tokenizer: Any) -> int:
    # TRL appends EOS to plain text before applying the tokenizer's special tokens.
    eos = getattr(tokenizer, "eos_token", None)
    if isinstance(eos, str) and not text.endswith(eos):
        text += eos
    return len(tokenizer.encode(text))


def _split_document(
    row: dict[str, Any],
    formatter: PromptFormatter,
    tokenizer: Any,
    limit: int,
    identity: str,
) -> list[dict[str, Any]]:
    def measure(output: str) -> tuple[dict[str, Any], int]:
        """Format one output and measure its encoded length."""
        part: dict[str, Any] = {**row, "output": output}
        batch = {key: [value] for key, value in part.items() if key != "text"}
        part["text"] = formatter(batch)["text"][0]
        return part, _token_count(part["text"], tokenizer)

    parts: list[dict[str, Any]] = []
    current = None
    for block in _document_blocks(row["output"]):
        candidate, length = measure((current["output"] if current else "") + block)
        if length > limit and current:
            parts.append(current)
            candidate, length = measure(block)
        if length > limit:
            raise ValueError(f"{identity}: indivisible block has {length} tokens (limit {limit})")
        current = candidate
    if current:
        parts.append(current)
    else:
        raise ValueError(f"{identity}: document has no content")
    return parts


def _expand_rows(dataset: Any, expanded: dict[int, list[dict[str, Any]]]) -> Any:
    def expand(batch: dict[str, list[Any]], indices: list[int]) -> dict[str, list[Any]]:
        """Expand selected rows into prevalidated document parts."""
        result: dict[str, list[Any]] = {key: [] for key in batch}
        result.setdefault("_source_row", [])
        for offset, index in enumerate(indices):
            if index in expanded:
                parts = expanded[index]
                if not parts:
                    raise ValueError(f"Expanded source row {index + 1} has no parts")
            else:
                parts = [{key: values[offset] for key, values in batch.items()}]
            for part in parts:
                for key, values in result.items():
                    values.append(part.get(key, index + 1))
        return result

    if isinstance(dataset, list):
        dataset = import_module("datasets").Dataset.from_list(dataset)
    return dataset.map(expand, batched=True, with_indices=True, keep_in_memory=True)


def check_training_lengths(
    dataset: Any,
    tokenizer: Any,
    limit: int | None,
    data_file: str,
    formatter: PromptFormatter,
    *,
    provenance: Path | None = None,
) -> Any:
    """Check formatted examples, expanding only explicitly identified documentation."""
    replacements: dict[int, tuple[dict[str, Any], int]] = {}
    for index, row in enumerate(dataset):
        length = (
            len(row["input_ids"]) if "input_ids" in row else _token_count(row["text"], tokenizer)
        )
        if limit is None or length <= limit:
            continue
        replacements[index] = (row, length)

    if not replacements or limit is None:
        return dataset

    identities: dict[int, dict[str, Any]] = {}
    if provenance and provenance.is_file():
        with provenance.open(encoding="utf-8") as stream:
            identities = {i: json.loads(line) for i, line in enumerate(stream) if i in replacements}

    expanded: dict[int, list[dict[str, Any]]] = {}
    for index, (row, length) in replacements.items():
        meta = identities.get(index, row)
        source = meta.get("source_group") or meta.get("group") or meta.get("id") or ""
        identity = f"{data_file} row {index + 1} {source}".rstrip()
        if meta.get("kind") != "document" or "input_ids" in row:
            raise ValueError(f"{identity}: {length} tokens (limit {limit})")
        expanded[index] = _split_document(row, formatter, tokenizer, limit, identity)

    return _expand_rows(dataset, expanded)


def load_and_prepare_dataset(
    data_file: str,
    prompt_formatter_fn: PromptFormatter,
    tokenizer: Any | None = None,
    max_seq_length: int | None = None,
    logger: logging.Logger | None = None,
) -> Any:
    """Load JSONL dataset and format records using the model-specific prompt function."""
    log = logger or _logger
    log.info(f"Loading training dataset from: {data_file}")
    dataset = load_dataset("json", data_files=data_file, split="train")

    if isinstance(dataset, Sized):
        log.info(f"Loaded {len(dataset)} training examples")

    log.info("Formatting dataset with prompt template...")
    formatted_dataset = dataset.map(prompt_formatter_fn, batched=True)

    if tokenizer is None:
        if max_seq_length is not None:
            raise ValueError("A tokenizer is required to enforce max_seq_length")
        return formatted_dataset
    return check_training_lengths(
        formatted_dataset,
        tokenizer,
        max_seq_length,
        data_file,
        prompt_formatter_fn,
        provenance=Path(data_file).with_suffix(".provenance.jsonl"),
    )
