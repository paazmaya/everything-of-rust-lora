"""Shared HTML extraction for documentation collectors."""

import re
from copy import deepcopy
from uuid import uuid4

import html2text
from bs4 import BeautifulSoup, Tag

_CONTROLS = "button, .copy-path, #copy-path, .copy-button, a.doc-anchor"


def page_title(main: Tag, fallback: str) -> str:
    """Extract a cleaned heading from a documentation fragment."""
    heading = main.find("h1") or main.find(["h2", "h3"])
    if not heading:
        return fallback
    heading = deepcopy(heading)
    for control in heading.select(_CONTROLS):
        control.decompose()
    return " ".join(heading.get_text().split()) or fallback


def _language(pre: Tag) -> str:
    for tag in (pre.find("code"), pre):
        if tag:
            classes = tag.get("class")
            if isinstance(classes, str):
                classes = [classes]
            elif not isinstance(classes, list):
                continue
            for cls in classes:
                if cls.startswith(("language-", "lang-")):
                    return cls.split("-", 1)[1].split(",")[0]
                if cls in ("rust", "rust-example-rendered", "playground"):
                    return "rust"
    return ""


def _delimiter(code: str, minimum: int) -> str:
    longest = max((len(run) for run in re.findall(r"`+", code)), default=0)
    return "`" * max(minimum, longest + 1)


def _protect_blocks(root: Tag, prefix: str, snippets: dict[str, str]) -> None:
    for pre in root.find_all("pre"):
        for br in pre.find_all("br"):
            br.replace_with("\n")
        code = pre.get_text()
        if not code.strip():
            pre.decompose()
            continue
        fence = _delimiter(code, 3)
        if not code.endswith("\n"):
            code += "\n"
        key = f"{prefix}{len(snippets)}X"
        snippets[key] = f"{fence}{_language(pre)}\n{code}{fence}"
        pre.name = "p"
        pre.string = key


def _protect_inline(root: Tag, prefix: str, snippets: dict[str, str]) -> None:
    for inline in root.find_all("code"):
        if inline.find("a"):
            continue
        code = inline.get_text()
        if not code:
            inline.decompose()
            continue
        delimiter = _delimiter(code, 1)
        if code.startswith("`") or code.endswith("`"):
            code = f" {code} "
        if inline.find_parent(["td", "th"]):
            code = code.replace("|", r"\|")
        key = f"{prefix}{len(snippets)}X"
        snippets[key] = f"{delimiter}{code}{delimiter}"
        inline.replace_with(key)


def to_markdown(main: Tag) -> str:
    """Convert a documentation fragment while preserving code boundaries."""
    # Crawlers still need the original links after extraction.
    root = deepcopy(main)
    for node in root.select(f"script, style, nav, {_CONTROLS}"):
        node.decompose()
    for anchor in root.select('a.header[href^="#"]'):
        anchor.unwrap()
    for summary in root.find_all("summary"):
        summary.name = "div"

    # html2text indents pre blocks and normalizes whitespace. Restore verbatim
    # snippets only after all prose (including tables) has been converted.
    prefix = uuid4().hex
    snippets: dict[str, str] = {}
    _protect_blocks(root, prefix, snippets)
    _protect_inline(root, prefix, snippets)

    for cell in root.find_all(["th", "td"]):
        for text in cell.find_all(string=re.compile(r"\|")):
            text.replace_with(text.replace("|", r"\|"))

    converter = html2text.HTML2Text()
    converter.body_width = 0
    converter.skip_internal_links = False
    converter.unicode_snob = True
    markdown = converter.handle(str(root)).strip()
    return re.sub(prefix + r"\d+X", lambda match: snippets[match[0]], markdown)


def rustdoc_page(soup: BeautifulSoup, fallback: str) -> tuple[str, str]:
    """Extract the title and Markdown body from a rustdoc page."""
    main = soup.find("main") or soup.find(id="main-content")
    if not main:
        blocks = soup.select(".docblock")
        if not blocks:
            return fallback, ""
        main = soup.new_tag("div")
        for block in blocks:
            if not block.find_parent(class_="docblock"):
                main.append(deepcopy(block))
    return page_title(main, page_title(soup, fallback)), to_markdown(main)
