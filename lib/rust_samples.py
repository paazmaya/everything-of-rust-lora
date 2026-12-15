"""Derive short exercises only from explicit Rust documentation evidence."""

import re
from typing import Any, cast


def extract_micro_qa_pairs(chunk: dict[str, Any]) -> list[dict[str, str]]:
    """Derive version and MSRV questions from explicit stabilization records."""
    raw_meta = chunk.get("metadata")
    if not isinstance(raw_meta, dict):
        return []
    metadata = cast(dict[str, Any], raw_meta)
    if metadata.get("section") != "Stabilized APIs":
        return []
    version = str(chunk.get("version") or metadata.get("version"))
    release = re.fullmatch(r"1\.([1-9]\d*)(?:\.0)?", version)
    if not release or chunk.get("source_type") not in {"official_releases", "rustc_releases"}:
        return []
    minor = int(release[1])
    pairs: list[dict[str, str]] = []
    # Do not infer stabilization from general release bullets or const promotions.
    names = re.findall(
        r"^[-*] \[`([\w]+(?:::\w+)*)`\]\(https://doc\.rust-lang\.org/[^)\s]+\)[.]?[ \t]*$",
        str(chunk.get("content", "")),
        re.MULTILINE,
    )
    for name in list(dict.fromkeys(names))[:5]:
        answer = f"`{name}` was stabilized in Rust 1.{minor}.0."
        pairs.append(
            {
                "instruction": f"When did `{name}` become stable in Rust?",
                "input": "",
                "output": answer,
            }
        )
        for target, decision in ((minor - 1, "No"), (minor, "Yes")):
            pairs.append(
                {
                    "instruction": f"Can a crate with MSRV 1.{target} use `{name}` on stable Rust?",
                    "input": "",
                    "output": f"{decision}. {answer}",
                }
            )
    return pairs


def coding_example(chunk: dict[str, Any]) -> dict[str, str] | None:
    """Extract a complete source-backed Rust example when available."""
    if chunk.get("source_type") != "official_docs":
        return None
    match = re.search(
        r"^([^\n`]{15,180}:)\n\n?```rust\n([^`]{15,1500})\n```",
        str(chunk.get("content", "")),
        re.MULTILINE,
    )
    if (
        not match
        or "fn main()" not in match[2]
        or re.search(r"^# |todo!|unimplemented!|\.\.\.", match[2], re.MULTILINE)
    ):
        return None
    return {
        "instruction": f"Write a Rust example for this description: {match[1].rstrip(':')}",
        "input": "",
        "output": f"```rust\n{match[2]}\n```",
    }
