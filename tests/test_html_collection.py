import importlib
import io
import sys
import zipfile
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlparse

import pytest
from bs4 import BeautifulSoup


@pytest.fixture(autouse=True)
def scripts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]
    )


def test_markdown_preserves_code_and_page_structure():
    html = importlib.import_module("html_utils")
    soup = BeautifulSoup(
        """<main><nav>Skip this</nav><h2><a class="header" href="#x">Example</a></h2>
        <p><a href="#end">See below</a> and <a href="other.html">more</a></p>
        <pre><code class="language-rust edition2024">
    <span>fn</span> foo&lt;T&gt;() {
\tlet s = "```";  \n
    }

</code></pre>
        <table><tr><th>Type</th><th>Use</th></tr>
        <tr><td><code>a  | b</code></td><td>Union</td></tr></table>
        <p id="end">End <code>Vec&lt;T&gt;</code></p></main>""",
        "lxml",
    )
    md = html.to_markdown(soup.main)
    assert md.startswith("## Example")
    assert "[See below](#end)" in md and "[more](other.html)" in md
    assert '````rust\n\n    fn foo<T>() {\n\tlet s = "```";  \n\n    }\n\n````' in md
    assert "Type| Use" in md and "---|---" in md and r"`a  \| b`| Union" in md
    assert md.endswith("End `Vec<T>`")
    assert (
        soup.select_one("main nav")
        and soup.select_one("main pre code")
        and soup.select_one("main h2 a")
    )


def test_book_short_page_and_empty_page():
    book = importlib.import_module("01_collect_rust_book")
    collector = book.RustDocCollector.__new__(book.RustDocCollector)
    collector._save = Mock()
    url = "https://doc.rust-lang.org/std/type.Result.html"
    assert collector._is_valid_page_url(urlparse(url), "doc.rust-lang.org", "/std/")
    for body in ("<nav>Next</nav>", "<h2>Using <code>Result</code></h2><p>It’s short.</p>"):
        collector._process_page_content(
            BeautifulSoup(f"<main>{body}</main>", "lxml"), url, "std", Path(".")
        )
    collector._save.assert_called_once()
    assert collector._save.call_args.args[2:4] == (
        "Using Result",
        "## Using `Result`\n\nIt’s short.",
    )


def test_rustdoc_zip_and_http_keep_the_same_late_details(monkeypatch: pytest.MonkeyPatch):
    docs = importlib.import_module("02_collect_docs_rs")
    collector = docs.DocsRsCollector.__new__(docs.DocsRsCollector)
    collector._save_doc = Mock(side_effect=dict)
    monkeypatch.setattr(docs.time, "sleep", Mock())
    raw = """<meta charset="utf-8"><main><h1>Type <span>Id</span><button>Copy</button></h1>
        <pre class="rust item-decl"><code>pub type Id = u32;</code></pre>
        <div class="docblock">A short alias.</div><details><summary><h4>fn last()</h4></summary>
        <div class="docblock">Final detail — here.</div></details></main>""".encode()
    collector.session = Mock()
    collector.session.get.return_value.content = raw
    entry = "demo/type.Id.html"
    url = f"https://docs.rs/demo/1.0/{entry}"
    index = BeautifulSoup(
        '<a href="type.Id.html#last">Id</a><a href="/demo/0.9/demo/type.Id.html">Old</a>'
        '<a href="https://example.org/demo/1.0/demo/type.Id.html">Other</a>',
        "lxml",
    )
    assert collector._extract_doc_links(index, "demo", "1.0", url) == {url}
    with zipfile.ZipFile(io.BytesIO(), "w") as archive:
        archive.writestr(entry, raw)
        zipped = collector._parse_and_save_zip_entry(
            archive, entry, "demo", "1.0", True, {}, Path(".")
        )
    linked = collector._process_doc_link(url, {}, "demo", "1.0", True, Path("."))
    assert zipped == linked
    assert linked["title"] == "Type Id"
    md = linked["content"]
    assert "```rust\npub type Id = u32;\n```" in md
    assert "A short alias." in md and "#### fn last()" in md
    assert md.endswith("Final detail — here.")


def test_docs_index_without_item_links_is_persisted(tmp_path: Path):
    docs = importlib.import_module("02_collect_docs_rs")
    collector = docs.DocsRsCollector.__new__(docs.DocsRsCollector)
    url = "https://docs.rs/demo/1.0/demo/"
    soup = BeautifulSoup("<main><h1>Demo</h1><p>Read the crate overview.</p></main>", "lxml")
    collector._fetch_crate_index = Mock(return_value=(soup, url))
    records = collector._crawl_crate_index({}, "demo", "1.0", True, tmp_path)
    assert len(records) == 1 and records[0]["url"] == url
    assert records[0]["content"].endswith("Read the crate overview.")
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_legacy_rustdoc_without_main_keeps_all_docblocks():
    html = importlib.import_module("html_utils")
    soup = BeautifulSoup(
        '<div class="docblock">First</div><div class="docblock">Second</div>', "lxml"
    )
    _, md = html.rustdoc_page(soup, "demo")
    assert "First" in md and "Second" in md


def test_esp_print_chapters_keep_intro_and_trailing_text():
    esp = importlib.import_module("04_collect_esp_rs")
    collector = esp.ESPCollector.__new__(esp.ESPCollector)
    soup = BeautifulSoup(
        "<main><p>Intro</p><h1>First</h1>short<h1>Last</h1><pre>  end</pre></main>", "lxml"
    )
    first, last = collector._group_chapters_by_h1(soup.main)
    assert first[0] == "First" and last[0] == "Last"
    assert "".join(str(e) for e in first[1]) == "<p>Intro</p><h1>First</h1>short"
    assert "".join(str(e) for e in last[1]) == "<h1>Last</h1><pre>  end</pre>"
