"""Offline checks across the raw record, chunk and training boundaries."""

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
from pytest import MonkeyPatch
from requests import Session

from lib.corpus import verify_artifacts
from lib.dataset import format_alpaca_prompts
from scripts.cache_utils import CachedSession, write_json

transform: Any = importlib.import_module("scripts.06_transform_data")
generate: Any = importlib.import_module("scripts.08_create_dataset")

Pipeline = tuple[Path, Path, Path]


@pytest.fixture
def pipeline(monkeypatch: MonkeyPatch, tmp_path: Path) -> Pipeline:
    monkeypatch.setenv("RUST_LORA_RUN", "fresh")
    monkeypatch.setattr(transform, "BASE_DIR", tmp_path)
    monkeypatch.setattr(transform, "RAW_DIR", tmp_path / "data/raw")
    monkeypatch.setattr(transform, "PROCESSED_DIR", tmp_path / "data/processed")

    def no_encoding(_name: str) -> None:
        del _name
        return None

    monkeypatch.setattr(transform.tiktoken, "get_encoding", no_encoding)
    raw = transform.RAW_DIR / "rust_book"
    raw.mkdir(parents=True)
    return raw, tmp_path / transform.DEFAULT_CHUNKS_FILE, tmp_path / "datasets"


def test_fresh_collection_bypasses_validators_and_atomic_failure_keeps_record(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    session = Mock(spec=Session)
    url = "https://example.org/doc"
    cached = CachedSession(session, tmp_path)
    cached.cache.update(url, {"etag": "old"})
    monkeypatch.setenv("RUST_LORA_RUN", "fresh")
    session.get.return_value = Mock(status_code=200, headers={})
    cached.get(url)
    assert "If-None-Match" not in session.get.call_args.kwargs["headers"]
    path = tmp_path / "doc.json"
    write_json(path, {"content": "naïve"}, "official_docs")
    with pytest.raises(TypeError):
        write_json(path, {"content": object()}, "official_docs")
    assert json.loads(path.read_text())["content"] == "naïve"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["doc.json", "fetch_metadata.json"]


def test_stale_missing_invalid_and_partial_sources(pipeline: Pipeline) -> None:
    raw, chunks, _ = pipeline
    chunks.parent.mkdir()
    chunks.write_text("previous")
    doc: dict[str, Any] = {
        "url": "https://example.org",
        "source": "book",
        "content": "pub type Id = u8;",
    }
    write_json(raw / "stale.json", doc)
    (raw / "bad.json").write_text("{")
    write_json(raw / "empty.json", {**doc, "url": " "}, "official_docs")
    worker = transform.DataTransformer()
    assert worker.validate_content({**doc, "content": "# 404 Not Found"}, "official_docs") == (
        False,
        "error_page",
    )
    with pytest.raises(ValueError, match="official_docs"):
        worker.run_all(("official_docs",))
    assert worker.counts["rust_book"] == {"invalid": 1, "previous_run": 1, "missing_url": 1}
    write_json(raw / "short.json", doc, "official_docs")
    with pytest.raises(ValueError, match="docs_rs"):
        transform.DataTransformer().run_all()
    assert chunks.read_text() == "previous"
    transform.DataTransformer().run_all(("official_docs",))
    assert json.loads(chunks.read_text())["content"] == doc["content"]
    with pytest.raises(ValueError, match="github"):
        generate.generate_dataset(chunks, pipeline[2], "2026-01-01", families=("github",))


def test_short_release_section_and_question_boundaries(pipeline: Pipeline) -> None:
    raw, _, _ = pipeline
    worker = transform.DataTransformer()
    doc: dict[str, Any] = {
        "source": "rustc_releases",
        "version": "1.81.0",
        "url": "https://example.org/release",
        "release_date": "2024-09-05",
        "sections": {"Libraries": "Fix a regression."},
        "content": "Libraries\n\nFix a regression.",
    }
    section, full = worker._build_doc_chunk(doc, "official_releases", raw / "release.json")
    assert section["metadata"]["release_date"] == "2024-09-05"
    assert full["content"] == doc["content"]
    example, _, _ = generate.format_alpaca(section, "2026-01-01")
    assert example["output"] == "Fix a regression."
    assert "stabilized" not in example["instruction"]
    assert (
        transform.document_text({"question_body": "Why?", "answer_body": "Because."})
        == "Why?\n\nBecause."
    )


def test_detail_and_aliases_reach_training_without_duplicate_rows(pipeline: Pipeline) -> None:
    raw, chunks, output = pipeline
    content = '```rust\n    const S: &str = "λ\n\n\nlast";\n```\n\nFinal detail.'
    for i in range(101):
        write_json(
            raw / f"{i}.json",
            {
                "source": "book",
                "url": f"https://example.org/{i}",
                "title": f"Topic {i % 100}",
                "version": "1.81.0",
                "content": f"Chapter {i % 100}\n\n{content}",
            },
            "official_docs",
        )
    transform.DataTransformer().run_all(("official_docs",))
    assert len(chunks.read_text().splitlines()) == 100
    generate.generate_dataset(chunks, output, "2026-01-01", families=("official_docs",))
    verify_artifacts(output / "train.jsonl")
    documents: list[dict[str, Any]] = []
    for split in ("train", "val"):
        records = (output / f"{split}.jsonl").read_text().splitlines()
        identities = (output / f"{split}.provenance.jsonl").read_text().splitlines()
        for record, identity in zip(records, identities, strict=True):
            meta = json.loads(identity)
            if meta["kind"] == "document":
                documents.append(meta)
                formatted = format_alpaca_prompts({k: [v] for k, v in json.loads(record).items()})
                assert content in formatted["text"][0]
    assert len(documents) == 100
    alias = next(d for d in documents if len(d["origins"]) == 2)
    assert {o["url"] for o in alias["origins"]} == {
        "https://example.org/0",
        "https://example.org/100",
    }
    (output / "train.provenance.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="provenance checksum"):
        verify_artifacts(output / "train.jsonl")


def test_standalone_and_legacy_artifacts_are_accepted(tmp_path: Path) -> None:
    unrelated = tmp_path / "notes.jsonl"
    unrelated.write_text("{}\n")
    verify_artifacts(unrelated)

    files = {}
    for name in ("train", "val"):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(f"{name}\n")
        files[name] = {
            "rows": 1,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (tmp_path / "split_manifest.json").write_text(
        json.dumps({"schema_version": 2, "splits": files})
    )
    verify_artifacts(tmp_path / "train.jsonl")


def test_github_collection_supports_missing_token(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    cast(Any, monkeypatch).syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    github: Any = importlib.import_module("scripts.03_collect_github")
    session = Mock()
    session.headers = {}
    with (
        patch.object(github.requests, "Session", return_value=session),
        patch.object(github, "CachedSession", return_value=Mock()),
        patch.object(github.GitHubCollector, "_validate_token") as validate,
    ):
        collector = github.GitHubCollector()
    assert collector.github_token == ""
    assert "Authorization" not in session.headers
    validate.assert_not_called()
