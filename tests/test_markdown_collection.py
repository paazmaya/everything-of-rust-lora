"""Offline Markdown fixtures for release and repository collectors."""

import importlib
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

releases = importlib.import_module("scripts.01b_collect_rust_releases")


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[1] / "scripts"), *sys.path])
    return importlib.import_module("scripts.03_collect_github")


def test_release_boundaries_sections_and_summary():
    text = """# Version 1.81.0 (2024-09-05)
Intro
<a id="libs"></a>
Libraries
---------
First fix
### Stabilized APIs
New API
### Libraries
Second fix
#### Platform Support (Tier 2)
New target
```markdown
## Language
Example only
```
Version 1.81.0-beta.1 (2024-08-01)
==================================
Beta only
Version 1.80.0 (2024-07-25)
============================
Older details
"""
    old, new = releases.parse_releases_md(text.replace("\n", "\r\n"))
    assert new["previous_version"] == old["version"] == "1.80.0"
    assert new["release_date"] == "2024-09-05"
    assert "Beta only" not in new["content"]
    sections = new["sections"]
    assert sections["Overview"] == "Intro"
    assert sections["Libraries"] == "First fix\n\nSecond fix"
    assert "Language" not in sections
    assert "Example only" in sections["Platform Support (Tier 2)"]
    summary = releases.build_consecutive_diff_summary(old, new)
    for change in ("First fix", "Second fix", "New API"):
        assert change in summary["lib_changes"]
    for body in sections.values():
        assert body in summary["content"]


@pytest.mark.parametrize(
    "header",
    [
        "---\ntitle: Rust's release\ndate: 2024-09-05\nauthor: Team\n---",
        '+++\ntitle = "Rust\'s release"\ndate = 2024-09-05\n+++',
        "+++\ntitle = \"Rust's release\"\npath = '2024/09/05/rust.html'\n+++",
    ],
)
def test_blog_metadata_and_body(header: str):
    body = "Details\n---\nMore"
    assert releases._parse_blog_frontmatter(f"{header}\n{body}", "1.81.0") == (
        "Rust's release",
        "2024-09-05",
        body,
    )


def test_changelog_versions_and_examples(github: ModuleType):
    text = """## [Unreleased]
Future changes
## [v2.0.0-rc-1+build.7] - 2025-01-01
```md
## 9.9.9
```
### Added
Example
Version 1.2.3
-------------
Fix
## 1.2.2
Patch
"""
    sections: list[tuple[str, str]] = github.split_changelog(text)
    assert [v for v, _ in sections] == ["2.0.0-rc-1+build.7", "1.2.3", "1.2.2"]
    assert "## 9.9.9" in sections[0][1]
    assert sections[-1][1] == "## 1.2.2\nPatch"


@pytest.mark.parametrize("ref", ["v1.2.3", None])
def test_short_release_file_keeps_source_ref(
    github: ModuleType, monkeypatch: pytest.MonkeyPatch, ref: str | None
):
    collector = Mock()
    collector.output_base = Path("unused")
    collector.repo_to_name = {"org/lib": "lib"}
    collector._resolve_repo_version.return_value = ("v1.2.3", "1.2.3")
    text = "## 1.2.3\nFix"
    expected_ref = ref or "HEAD"

    def get_file(repo: str, path: str, ref: str | None = None) -> str | None:
        assert repo == "org/lib"
        return text if path == "RELEASES.md" and (ref or "HEAD") == expected_ref else None

    collector.get_file.side_effect = get_file
    monkeypatch.setattr(Path, "mkdir", Mock())
    monkeypatch.setattr(github.time, "sleep", Mock())
    github.GitHubCollector.collect_repo(collector, "org/lib")
    collector._save_changelog_sections.assert_called_once_with(
        "org/lib", "org_lib", "lib", text, expected_ref, "RELEASES.md", "1.2.3"
    )
    collector._save_repo_doc.assert_called_once()
    assert collector._save_repo_doc.call_args.args[2:4] == (
        "1.2.3" if ref else "HEAD",
        expected_ref,
    )
