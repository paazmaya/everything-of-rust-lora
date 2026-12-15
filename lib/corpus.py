"""Integrity checks shared by dataset publication and training."""

import hashlib
import json
from pathlib import Path

FAMILIES = (
    "official_docs",
    "official_releases",
    "docs_rs",
    "github",
    "esp_rs",
    "blogs",
    "cybersec",
)


def require_coverage(required: tuple[str, ...], present: set[str]) -> None:
    """Fail when a required source family has no usable records."""
    missing = set(required) - present
    if missing:
        raise ValueError(
            f"No usable documents for required collectors: {', '.join(sorted(missing))}"
        )


def file_digest(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_artifacts(path: Path) -> None:
    """Verify generated split rows, checksums, and provenance."""
    if path.name not in {"train.jsonl", "val.jsonl"}:
        return
    directory = path.parent
    manifest = directory / "split_manifest.json"
    if not manifest.exists() and not any(directory.glob("*.provenance.jsonl")):
        return  # Standalone Alpaca input.
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    for name in ("train", "val"):
        expected = metadata["splits"][name]
        if not expected["rows"] or file_digest(directory / f"{name}.jsonl") != expected["sha256"]:
            raise ValueError(f"{name}: empty dataset or checksum mismatch")
        if metadata["schema_version"] >= 3:
            provenance = directory / f"{name}.provenance.jsonl"
            if file_digest(provenance) != expected["provenance_sha256"]:
                raise ValueError(f"{name}: provenance checksum mismatch")
