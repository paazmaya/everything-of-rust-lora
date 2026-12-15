#!/usr/bin/env python3
"""
HTTP cache utility for tracking remote content versions.
Stores ETags and Last-Modified headers to avoid re-downloading unchanged content.
Includes logging and error tracking for debugging.
Supports checkpoint/resume for resilient collection.
"""

import json
import logging
import os
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, TypeGuard, cast

import requests

# Configure logging for data collection
logger = logging.getLogger("rust_lora.cache")


def is_record(value: object) -> TypeGuard[dict[str, Any]]:
    """Return whether a value is a string-keyed JSON object."""
    return isinstance(value, dict) and all(
        isinstance(key, str) for key in cast(dict[object, object], value)
    )


def is_array(value: object) -> TypeGuard[list[object]]:
    """Return whether a value is a JSON array."""
    return isinstance(value, list)


def write_json(path: Path, record: dict[str, Any], family: str | None = None) -> None:
    """Publish only complete records, on the same filesystem as the destination."""
    if family:
        record = {**record, "collector": family, "collection_run": os.getenv("RUST_LORA_RUN")}
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete_on_close=False
    ) as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.close()
        Path(stream.name).replace(path)


class CacheMetadata:
    """Manages cache metadata for fetched URLs."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        if cache_dir is None:
            cache_dir = Path(__file__).parent.parent / "data" / ".cache"
        self.cache_dir: Path = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file: Path = self.cache_dir / "fetch_metadata.json"
        self.metadata: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        """Load existing cache metadata."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file) as f:
                    return json.load(f)
            except (OSError, ValueError) as exc:
                logger.warning("Ignoring unreadable fetch metadata %s: %s", self.cache_file, exc)
                return {}
        return {}

    def _save(self) -> None:
        """Save cache metadata to disk."""
        write_json(self.cache_file, self.metadata)

    def get(self, url: str) -> dict[str, str] | None:
        """Get cached metadata for a URL."""
        return self.metadata.get(url)

    def should_fetch(self, url: str, response_headers: Mapping[str, str]) -> bool:
        """
        Check if URL should be fetched based on cache.
        Returns True if:
        - URL not in cache
        - ETag differs
        - Last-Modified is newer
        """
        cached = self.get(url)
        if not cached:
            return True

        # Check ETag (exact match means no change)
        etag = response_headers.get("etag")
        if etag and cached.get("etag") == etag:
            return False

        # Check Last-Modified (if remote is newer, fetch it)
        last_modified = response_headers.get("last-modified")
        if last_modified and cached.get("last-modified") == last_modified:
            return False

        return True

    def update(self, url: str, response_headers: Mapping[str, str]) -> None:
        """Update cache metadata after a successful fetch."""
        headers_to_cache: dict[str, str] = {}
        if "etag" in response_headers:
            headers_to_cache["etag"] = response_headers["etag"]
        if "last-modified" in response_headers:
            headers_to_cache["last-modified"] = response_headers["last-modified"]

        self.metadata[url] = {
            **headers_to_cache,
            "fetched_at": datetime.now().isoformat(),
        }
        self._save()


class CollectionCheckpoint:
    """Tracks collection progress for resumable collection."""

    def __init__(
        self, cache_dir: Path | None = None, checkpoint_name: str = "collection_checkpoint"
    ) -> None:
        if cache_dir is None:
            cache_dir = Path(__file__).parent.parent / "data" / ".cache"
        self.cache_dir: Path = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_file: Path = self.cache_dir / f"{checkpoint_name}.json"
        self.checkpoint: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        """Load existing checkpoint."""
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file) as f:
                    return json.load(f)
            except (OSError, ValueError) as exc:
                logger.warning("Ignoring unreadable checkpoint %s: %s", self.checkpoint_file, exc)
                return {"processed_urls": set(), "last_run": None}
        return {"processed_urls": set(), "last_run": None}

    def _save(self) -> None:
        """Save checkpoint, converting sets to lists for JSON."""
        processed_list: list[str] = list(self.checkpoint.get("processed_urls", []))
        data: dict[str, Any] = {
            "processed_urls": processed_list,
            "last_run": self.checkpoint.get("last_run"),
            "checkpoint_time": datetime.now().isoformat(),
        }
        write_json(self.checkpoint_file, data)

    def is_processed(self, url: str) -> bool:
        """Check if URL has been processed."""
        processed: list[str] = list(self.checkpoint.get("processed_urls", []))
        return url in processed

    def mark_processed(self, url: str) -> None:
        """Mark URL as processed."""
        processed = set[str](self.checkpoint.get("processed_urls", []))
        processed.add(url)
        self.checkpoint["processed_urls"] = processed
        self._save()

    def get_stats(self) -> dict[str, Any]:
        """Get checkpoint statistics."""
        processed = self.checkpoint.get("processed_urls", [])
        count = len(processed)
        return {
            "processed_count": count,
            "last_run": self.checkpoint.get("last_run"),
        }


class CachedSession:
    """Session wrapper that handles conditional requests with error tracking."""

    def __init__(self, session: requests.Session, cache_dir: Path | None = None) -> None:
        self.session: requests.Session = session
        self.cache: CacheMetadata = CacheMetadata(cache_dir)
        self.skipped_count: int = 0
        self.fetched_count: int = 0
        self.error_count: int = 0
        self.errors: list[dict[str, str]] = []  # Track errors for reporting

    def get(self, url: str, *, refresh: bool = False, **kwargs: Any) -> requests.Response | None:
        """
        Fetch URL with conditional request support.
        Returns None if content hasn't changed (304 Not Modified).
        Returns response if content was fetched or 200 OK.
        Logs errors with full context for debugging.
        """
        # A validator alone cannot replay page links or recover missing parsed output.
        refresh = refresh or bool(os.getenv("RUST_LORA_RUN") or os.getenv("RUST_LORA_REFRESH"))
        cached = None if refresh else self.cache.get(url)

        # Add conditional headers if we have them cached
        headers = dict(kwargs.pop("headers", {}) or {})
        if cached:
            if cached.get("etag"):
                headers["If-None-Match"] = cached["etag"]
            if cached.get("last-modified"):
                headers["If-Modified-Since"] = cached["last-modified"]

        headers["User-Agent"] = headers.get("User-Agent", "RustLoRA/1.0")

        try:
            resp = self.session.get(url, headers=headers, **kwargs)

            if resp.status_code == 304:
                # Not Modified - content unchanged
                self.skipped_count += 1
                return None

            if resp.status_code == 200:
                # Update cache metadata
                self.cache.update(url, resp.headers)
                self.fetched_count += 1
                return resp

            # Other status codes - log as errors
            error_msg = f"HTTP {resp.status_code}: {url}"
            logger.warning(error_msg)
            self.error_count += 1
            self.errors.append({"url": url, "error": error_msg})
            return resp

        except requests.Timeout as e:
            error_msg = f"Timeout fetching {url}: {str(e)}"
            logger.warning(error_msg)
            self.error_count += 1
            self.errors.append({"url": url, "error": error_msg})
            return None
        except requests.ConnectionError as e:
            error_msg = f"Connection error fetching {url}: {str(e)}"
            logger.warning(error_msg)
            self.error_count += 1
            self.errors.append({"url": url, "error": error_msg})
            return None
        except requests.RequestException as e:
            error_msg = f"Error fetching {url}: {type(e).__name__}: {str(e)}"
            logger.warning(error_msg)
            self.error_count += 1
            self.errors.append({"url": url, "error": error_msg})
            return None

    def get_stats(self) -> dict[str, int]:
        """Return fetch statistics including errors."""
        return {
            "fetched": self.fetched_count,
            "skipped": self.skipped_count,
            "errors": self.error_count,
            "total_checked": self.fetched_count + self.skipped_count + self.error_count,
        }

    def get_errors(self) -> list[dict[str, str]]:
        """Return list of errors for detailed reporting."""
        return self.errors
