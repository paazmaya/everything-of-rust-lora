#!/usr/bin/env python3
"""Validate, normalize, and version-chunk collected source records."""

import argparse
import hashlib
import json
import logging
import os
import re
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import tiktoken
from tqdm import tqdm

from lib.config import DEFAULT_CHUNKS_FILE, DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR
from lib.corpus import FAMILIES, require_coverage
from scripts.cache_utils import is_record

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("rust_lora.transform")

BASE_DIR = Path(__file__).parent.parent
RAW_DIR = BASE_DIR / DEFAULT_RAW_DIR
PROCESSED_DIR = BASE_DIR / DEFAULT_PROCESSED_DIR


def _resolve_source_type(dir_name: str) -> str:
    if dir_name in {
        "rust_book",
        "rust_reference",
        "rust_edition_guide",
        "rustdoc",
        "rustc",
        "cargo",
        "std",
        "core",
        "rust_by_example",
        "rust_cookbook",
        "rust_error_index",
        "rustonomicon",
    }:
        return "official_docs"
    if dir_name == "rustc_releases":
        return "official_releases"
    if dir_name in {"esp_rs", "embedded"}:
        return "esp_rs"
    if dir_name in {"best_practices", "security", "web_frameworks"}:
        return "best_practices"
    if dir_name == "cybersec":
        return "cybersec"
    return dir_name


def family_for(source_type: str) -> str:
    """Map raw source types to required collector families."""
    return "blogs" if source_type == "best_practices" else source_type


def document_text(doc: dict[str, Any]) -> str:
    """Return the primary text representation of a raw record."""
    if doc.get("content"):
        return doc["content"]
    return "\n\n".join(filter(None, (doc.get("question_body"), doc.get("answer_body"))))


class DataTransformer:
    """Transform raw JSON records into deduplicated corpus chunks."""

    def __init__(self):
        self.output_dir = PROCESSED_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except (OSError, ValueError) as exc:
            logger.warning("Using approximate token counts: %s", exc)
            self.tokenizer = None

        # Patterns indicative of pure marketing/splash pages with no actual documentation
        self.boilerplate_patterns = [
            r"sign up for (our )?newsletter",
            r"subscribe to (our )?(newsletter|updates)",
            r"please enable javascript",
            r"cookie preferences.*accept all",
        ]

        # Statistics tracking
        self.skipped_too_short: int = 0
        self.skipped_boilerplate: int = 0
        self.skipped_low_quality: int = 0
        self.skipped_invalid: int = 0
        self.valid_chunks: int = 0
        self.counts: dict[str, Counter[str]] = {}

    def count_tokens(self, text: str) -> int:
        """Estimate the token count using the configured encoding."""
        return len(self.tokenizer.encode_ordinary(text)) if self.tokenizer else len(text) // 4

    def clean(self, text: str) -> str:
        """Remove control characters and outer line breaks."""
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        return text.strip("\r\n")

    def has_boilerplate(self, text: str) -> bool:
        """Check if text contains boilerplate patterns indicating low-quality content."""
        # Never reject documents that contain Rust code or definitions
        if "```" in text or re.search(
            r"\b(pub\s+)?(fn|struct|enum|trait|impl|type|const|static)\b", text
        ):
            return False

        # Only check short documents that might be landing/error/splash pages
        if len(text) > 500:
            return False

        text_lower = text.lower()
        for pattern in self.boilerplate_patterns:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return True
        return False

    def is_likely_nav_or_footer(self, text: str) -> bool:
        """Detect if content is primarily navigation or footer (high link density without substantive code or text)."""
        # If it contains code blocks or Rust definitions, it's documentation/code, not nav
        if "```" in text or re.search(
            r"\b(pub\s+)?(fn|struct|enum|trait|impl|type|const|static)\b", text
        ):
            return False

        text_without_links = re.sub(r"\[([^\]]*)\]\([^\)]*\)", r"\1", text)
        words = len(text_without_links.split())

        if words < 40:
            return False

        links = len(re.findall(r"\[[^\]]*\]\([^\)]*\)", text))
        # If links outnumber words by a huge margin (e.g. > 60% of words are links) and no code/definitions
        return (links / max(words, 1)) > 0.6

    def validate_content(
        self, doc_data: dict[str, Any], source_type: str | None = None
    ) -> tuple[bool, str | None]:
        """Validate content and return (is_valid, skip_reason)."""
        for field in ("source", "url"):
            if not isinstance(doc_data.get(field), str) or not doc_data[field].strip():
                self.skipped_invalid += 1
                return False, f"missing_{field}"
        if not isinstance(doc_data.get("metadata", {}), dict):
            self.skipped_invalid += 1
            return False, "invalid_metadata"
        if any(
            not isinstance(doc_data.get(field, ""), str)
            for field in ("content", "question_body", "answer_body")
        ):
            self.skipped_invalid += 1
            return False, "invalid_text"
        content = self.clean(document_text(doc_data))

        effective_source_type = doc_data.get("source_type") or source_type
        is_exempt_doc = (
            effective_source_type
            in [
                "official_docs",
                "official_releases",
                "rustc_releases",
                "cybersec",
                "api_docs",
                "esp_rs",
                "best_practices",
            ]
            or doc_data.get("source")
            in [
                "rustc_releases",
                "rustsec",
                "kali_tools",
                "lolbas",
                "gtfobins",
                "loobins",
                "powershell_lotl",
                "rust_hardening",
            ]
            or doc_data.get("is_changelog")
            or bool(doc_data.get("metadata", {}).get("is_changelog"))
        )

        if re.fullmatch(
            r"(?:#+\s*)?(?:404(?: not found)?|page not found|access denied|bad gateway|internal server error)[.!]?",
            content.strip(),
            re.IGNORECASE,
        ):
            self.skipped_invalid += 1
            return False, "error_page"
        if not re.search(r"\w", content) or (
            len(content.strip()) < 80
            and not re.search(
                r"```|`[^`]+`|\b(?:fn|struct|enum|trait|impl|type|const|static|mod|use|pub)\b",
                content,
            )
            and len(re.findall(r"\w+", content)) < 3
        ):
            self.skipped_too_short += 1
            return False, "content_too_short"

        # Check for boilerplate and navigation on non-exempt documents
        if not is_exempt_doc:
            # Check for boilerplate
            if self.has_boilerplate(content):
                self.skipped_boilerplate += 1
                return False, "boilerplate_detected"

            # Check for navigation/footer dominated content
            if self.is_likely_nav_or_footer(content):
                self.skipped_low_quality += 1
                return False, "nav_footer_content"

        self.valid_chunks += 1
        return True, None

    def count_json_files(self, dir_path: Path) -> int:
        """Count raw JSON files below a directory."""
        if not dir_path.exists():
            return 0
        return sum(1 for _ in dir_path.rglob("*.json") if _.is_file())

    def _extract_chunk_identity(
        self, doc: dict[str, Any], source_type: str, fp: Path
    ) -> tuple[str, str, str, bool, str, str, dict[str, Any]]:
        meta = doc.get("metadata", {})
        if not is_record(meta):
            meta = {}

        # Library / Source name
        library = str(
            doc.get("library")
            or meta.get("crate_name")
            or meta.get("library")
            or (str(meta.get("repo", "")).split("/")[-1] if meta.get("repo") else None)
            or doc.get("source")
            or "unknown"
        )

        # Version
        version = str(
            doc.get("version")
            or meta.get("version")
            or (
                fp.parent.name if fp.parent.name not in ["raw", source_type, library] else "current"
            )
            or "current"
        )
        if version in ["raw", "docs_rs", "github", "esp_rs", "blogs", "best_practices", library]:
            version = "current"

        version_type = str(doc.get("version_type") or meta.get("version_type") or "static")
        is_latest = bool(doc.get("is_latest", meta.get("is_latest", True)))
        title = str(doc.get("title", meta.get("title", library)))
        url = str(doc.get("url", meta.get("url", "")))

        return library, version, version_type, is_latest, title, url, meta

    def _build_section_chunks(
        self,
        sections: dict[str, str],
        source_type: str,
        library: str,
        version: str,
        version_type: str,
        is_latest: bool,
        url: str,
        meta: dict[str, Any],
    ) -> list[dict[str, Any]]:
        section_chunks: list[dict[str, Any]] = []
        for sec_title, sec_content in sections.items():
            clean_sec = self.clean(sec_content)
            if not clean_sec.strip():
                continue
            sec_full_title = f"Rust {version} - {sec_title}"
            comp_key = f"{source_type}:{library}:{version}:{sec_full_title}:{clean_sec}"
            chunk_hash = hashlib.sha256(comp_key.encode()).hexdigest()[:20]
            sec_meta: dict[str, Any] = {
                **meta,
                "library": library,
                "version": version,
                "version_type": version_type,
                "is_latest": is_latest,
                "url": url,
                "title": sec_full_title,
                "section": sec_title,
                "is_changelog": True,
            }
            section_chunks.append(
                {
                    "source_type": source_type,
                    "library": library,
                    "version": version,
                    "version_type": version_type,
                    "is_latest": is_latest,
                    "url": url,
                    "title": sec_full_title,
                    "content": clean_sec,
                    "metadata": sec_meta,
                    "hash": chunk_hash,
                    "tokens": self.count_tokens(clean_sec),
                    "transformed_at": datetime.now().isoformat(),
                }
            )
        return section_chunks

    def _build_doc_chunk(
        self,
        doc: dict[str, Any],
        source_type: str,
        fp: Path,
    ) -> list[dict[str, Any]]:
        effective_source_type = str(doc.get("source_type") or source_type)
        library, version, version_type, is_latest, title, url, meta = self._extract_chunk_identity(
            doc, effective_source_type, fp
        )
        meta = {
            **meta,
            **{
                k: doc[k]
                for k in (
                    "collected_at",
                    "release_date",
                    "published",
                    "cutoff_date",
                    "previous_version",
                    "from_version",
                    "to_version",
                    "post_type",
                )
                if k in doc
            },
        }

        is_changelog = bool(
            doc.get("is_changelog")
            or meta.get("is_changelog")
            or meta.get("is_changelog_section")
            or "CHANGELOG" in title
            or "Release Notes" in title
            or "Upgrade Summary" in title
        )

        chunks: list[dict[str, Any]] = []
        sections = doc.get("sections")
        if is_record(sections) and sections and effective_source_type == "official_releases":
            chunks.extend(
                self._build_section_chunks(
                    sections,
                    effective_source_type,
                    library,
                    version,
                    version_type,
                    is_latest,
                    url,
                    meta,
                )
            )

        content = self.clean(document_text(doc))
        comp_key = f"{effective_source_type}:{library}:{version}:{title}:{content}"
        chunk_hash = hashlib.sha256(comp_key.encode()).hexdigest()[:20]
        cutoff_date = doc.get("cutoff_date") or meta.get("cutoff_date")

        chunks.append(
            {
                "source_type": effective_source_type,
                "library": library,
                "version": version,
                "version_type": version_type,
                "is_latest": is_latest,
                "url": url,
                "title": title,
                "content": content,
                "cutoff_date": cutoff_date,
                "metadata": {
                    **meta,
                    "library": library,
                    "version": version,
                    "version_type": version_type,
                    "is_latest": is_latest,
                    "url": url,
                    "title": title,
                    "is_changelog": is_changelog,
                    **({"cutoff_date": cutoff_date} if cutoff_date else {}),
                },
                "hash": chunk_hash,
                "tokens": self.count_tokens(content),
                "transformed_at": datetime.now().isoformat(),
            }
        )
        return chunks

    def process_dir(self, dir_path: Path, source_type: str) -> list[dict[str, Any]]:
        """Transform valid current-run records from one raw directory."""
        chunks: list[dict[str, Any]] = []
        if not dir_path.exists():
            return chunks
        counts = self.counts.setdefault(dir_path.name, Counter())
        run = os.getenv("RUST_LORA_RUN")
        for fp in tqdm(sorted(dir_path.rglob("*.json")), desc=source_type, leave=False):
            try:
                with open(fp, encoding="utf-8") as f:
                    doc: object = json.load(f)
                if not is_record(doc):
                    raise ValueError("Expected a JSON object")
                if run and doc.get("collection_run") != run:
                    counts["previous_run"] += 1
                    continue
                is_valid, skip_reason = self.validate_content(doc, source_type=source_type)
                if not is_valid:
                    counts[str(skip_reason)] += 1
                    logger.debug(f"Skipped {fp.name}: {skip_reason}")
                    continue

                family = family_for(source_type)
                if doc.get("collector", family) != family:
                    raise ValueError(f"Unexpected collector for {dir_path.name}")
                for chunk in self._build_doc_chunk(doc, source_type, fp):
                    chunk["collector"] = family
                    chunk["origins"] = [
                        {
                            "collector": family,
                            "source": doc["source"],
                            "url": doc["url"],
                            "library": chunk["library"],
                            "version": chunk["version"],
                            "title": chunk["title"],
                            "raw_file": str(fp.relative_to(dir_path.parent)),
                            "collected_at": doc.get("collected_at"),
                            "collection_run": doc.get("collection_run"),
                        }
                    ]
                    chunks.append(chunk)
                counts["accepted"] += 1
            except (ValueError, TypeError, KeyError) as e:
                counts["invalid"] += 1
                logger.warning(f"Error processing {fp}: {type(e).__name__}: {e}")
                self.skipped_invalid += 1
        return chunks

    def run_all(self, families: tuple[str, ...] = FAMILIES) -> None:
        """Transform selected families and atomically publish the corpus."""
        print("Transforming data...")

        raw_dirs = sorted(
            [p for p in RAW_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")]
        )
        sources = [(p.name, _resolve_source_type(p.name)) for p in raw_dirs]
        all_chunks: list[dict[str, Any]] = []
        source_summary: list[tuple[str, str, int, int]] = []
        for raw_subdir, source_type in sources:
            if family_for(source_type) not in families:
                continue
            raw_path = RAW_DIR / raw_subdir
            raw_count = self.count_json_files(raw_path)
            if raw_count == 0:
                continue
            chunks = self.process_dir(raw_path, source_type)
            all_chunks.extend(chunks)
            source_summary.append((raw_subdir, source_type, raw_count, len(chunks)))

        print("\nTransformation results by source:")
        for raw_subdir, source_type, raw_count, chunk_count in source_summary:
            print(
                f"  {raw_subdir} ({source_type}): {raw_count} raw docs -> {chunk_count} valid chunks"
            )

        # Deduplicate using composite version-aware hash
        seen: dict[str, dict[str, Any]] = {}
        for chunk in all_chunks:
            original = seen.setdefault(chunk["hash"], chunk)
            if original is not chunk:
                original["origins"].extend(chunk["origins"])
                directory = Path(chunk["origins"][0]["raw_file"]).parts[0]
                self.counts[directory]["duplicate_chunks"] += 1
        unique = list(seen.values())
        print("Source outcomes:", json.dumps(self.counts, sort_keys=True))
        require_coverage(families, {c["collector"] for c in all_chunks})
        target = BASE_DIR / DEFAULT_CHUNKS_FILE
        with tempfile.NamedTemporaryFile(
            dir=target.parent, mode="w", encoding="utf-8", delete_on_close=False
        ) as f:
            for c in unique:
                f.write(json.dumps(c, ensure_ascii=False, allow_nan=False) + "\n")
            f.close()
            Path(f.name).replace(target)

        total_raw = sum(raw_count for _, _, raw_count, _ in source_summary)
        total_chunks = len(all_chunks)
        total_unique = len(unique)

        unique_combos = {(c["library"], c["version"]) for c in unique}
        unique_libs = {c["library"] for c in unique}

        print("\nValidation Summary:")
        print(f"  Valid chunks: {self.valid_chunks}")
        print(f"  Skipped (too short): {self.skipped_too_short}")
        print(f"  Skipped (boilerplate): {self.skipped_boilerplate}")
        print(f"  Skipped (nav/footer): {self.skipped_low_quality}")
        print(f"  Skipped (invalid): {self.skipped_invalid}")
        print("\nFinal result:")
        print(
            f"  Saved {total_unique} unique chunks from {total_chunks} validated chunks ({total_raw} raw source docs)."
        )
        print(
            f"  Version preservation: {len(unique_combos)} distinct (library, version) pairs tracked across {len(unique_libs)} libraries/sources."
        )
        if total_chunks > 0:
            dedup_ratio = 100 * (total_chunks - total_unique) / total_chunks
            print(
                f"  Deduplication removed {total_chunks - total_unique} duplicates within same version ({dedup_ratio:.1f}%)."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    DataTransformer().run_all(tuple(parser.parse_args().families))
