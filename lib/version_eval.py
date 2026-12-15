#!/usr/bin/env python3
"""Source-backed Rust factual evaluation and offline rescoring (no LLM judge).

Automated rubric passes are not a guarantee that every statement is true.
Unknown paraphrases and extra claims need manual review; coverage is not accuracy.
"""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from .coding_eval import IMAGE, TESTS, check_rust
from .config import DEFAULT_BENCHMARK_FILE
from .dataset import DEFAULT_RUST_SYSTEM_PROMPT, format_chatml_prompts, format_probe_prompt

logger = logging.getLogger("rust_lora.version_eval")
BASE_DIR = Path(__file__).resolve().parent.parent
BENCHMARK_FILE = BASE_DIR / DEFAULT_BENCHMARK_FILE
EXTENSION = BENCHMARK_FILE.with_name("rust_extension_v3.jsonl")
RUBRIC_VERSION = 2
CATEGORIES = {"consecutive_diff", "reverse_lookup", "edition_guide", "msrv_check"}
VERSION_RE = re.compile(r"(?<![\w.])(1\.\d+)(?:\.(\d+))?(?!\w|\.\d)")


def normalize(text: str) -> str:
    """Normalize benchmark text for bounded literal comparisons."""
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = text.lower().replace("`", "").replace("**", "")
    text = text.replace("\u2011", "-").replace("\u2013", "-")
    text = VERSION_RE.sub(lambda m: f"{m[1]}.{m[2] or '0'}", text)
    return re.sub(r"\s+", " ", text).strip()


def contains(text: str, alias: str) -> bool:
    """Check an alias without matching inside larger words."""
    pattern = re.escape(normalize(alias)).replace(r"\ ", r"\s+")
    return re.search(r"(?<!\w)" + pattern + r"(?!\w)", text) is not None


def score_response(response: str, expected_keywords: list[str]) -> tuple[float, list[str]]:
    """Historical substring recall ONLY, retained for interpreting old reports."""
    matched = [kw for kw in expected_keywords if kw.lower() in response.lower()]
    return len(matched) / len(expected_keywords) if expected_keywords else 0.0, matched


def version_checks(text: str, item: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return version contradictions and facts needing review."""
    contradictions: list[str] = []
    review: list[str] = []
    expected_version = item.get("answer_version")
    versions = VERSION_RE.findall(text)
    mentioned_versions = {f"{minor}.{patch or '0'}" for minor, patch in versions}
    if item.get("allowed_versions") and mentioned_versions - set(item["allowed_versions"]):
        contradictions.append("unexpected_release_version")
    if expected_version:
        allowed = {expected_version, *item.get("context_versions", [])}
        if mentioned_versions - allowed:
            contradictions.append("unexpected_answer_version")
        # Additional context versions are legitimate, but their relationship needs review.
        if len(mentioned_versions) > 1:
            review.append("multiple_versions_require_relationship_review")
    if item.get("required_version") and not contains(text, item["required_version"]):
        contradictions.append("missing_required_stabilization_version")
    expected_stabilization = item.get("answer_version") or item.get("required_version")
    if expected_stabilization:
        assertions = re.findall(
            r"\b(?:stabilized|introduced)\s+(?:in\s+)?(?:rust\s+)?(1\.\d+\.\d+)\b",
            text,
        )
        if any(version != expected_stabilization for version in assertions):
            review.append("conflicting_stabilization_claim")
    return contradictions, review


def decision_checks(text: str, decision: str | None) -> tuple[bool, list[str], list[str]]:
    """Check the explicit compatibility decision and contradictions."""
    contradictions: list[str] = []
    review: list[str] = []
    decision_match = re.match(r"^(?:answer:\s*)?(yes|no)\b", text)
    decision_correct = decision_match is not None and decision_match[1] == decision
    if decision:
        if not decision_match:
            review.append("explicit_yes_no_required")
        elif not decision_correct:
            contradictions.append("wrong_compatibility_decision")
        if re.search(
            r"\b(?:yes|no)[,.:!]", text[len(decision_match[0]) :] if decision_match else text
        ):
            review.append("multiple_decisions")
    return decision_correct, contradictions, review


def review_checks(text: str, item: dict[str, Any]) -> list[str]:
    """Flag uncertain or ambiguous response language for review."""
    review: list[str] = []
    if re.search(r"\b(?:not sure|do not know|don't know|maybe|perhaps|might be)\b", text):
        review.append("uncertain_answer")
    # Conservative flags: do not silently certify a negated required fact or a
    # stabilization claim described as nightly-only. Human review resolves context.
    for fact in item["facts"]:
        for alias in fact["any_of"]:
            escaped = re.escape(normalize(alias))
            if re.search(
                rf"\b(?:not|never(?!\s+type\b)|without)(?:\s+\w+){{0,5}}\s+{escaped}(?!\w)",
                text,
            ) or re.search(rf"{escaped}\s+(?:is|was)\s+(?:not|never)\b", text):
                review.append(f"negated_fact:{fact['id']}")
    if re.search(r"\b(?:unstable|nightly-only|only available in nightly|wasn't|isn't)\b", text):
        review.append("unstable_claim_requires_review")
    return review


def score_item(response: str, item: dict[str, Any]) -> dict[str, Any]:
    """Score one response with the source-backed benchmark rubric."""
    if item["type"] == "coding":
        outcome = check_rust(item["id"], response)
        return {
            "coding_status": outcome,
            "rubric_pass": outcome == "passed",
            "fact_coverage": None,
            "review_reasons": ["unverified"] if outcome == "unverified" else [],
        }
    text = normalize(response.replace(item["question"], ""))
    matched = [
        fact["id"]
        for fact in item["facts"]
        if any(contains(text, alias) for alias in fact["any_of"])
    ]
    contradictions, review = version_checks(text, item)
    decision = item.get("decision")
    decision_correct, decision_errors, decision_review = decision_checks(text, decision)
    contradictions.extend(decision_errors)
    contradictions.extend(
        f"forbidden_claim:{alias}" for alias in item.get("forbidden", []) if contains(text, alias)
    )
    review.extend(decision_review)
    review.extend(review_checks(text, item))
    if not matched and item["facts"]:
        review.append("no_required_facts")
    required_count = len(item["facts"]) + bool(decision)
    coverage = (len(matched) + bool(decision and decision_correct)) / required_count
    passed = coverage == 1.0 and not contradictions and not review
    return {
        "rubric_pass": passed,
        "fact_coverage": coverage,
        "matched_facts": matched,
        "missing_facts": [f["id"] for f in item["facts"] if f["id"] not in matched],
        "contradictions": contradictions,
        "review_reasons": sorted(set(review)),
    }


def validate_facts(item: dict[str, Any]) -> None:
    """Validate required fact identifiers and bounded aliases."""
    facts = item.get("facts")
    if not isinstance(facts, list) or (
        not facts and not (item["type"] == "msrv_check" and item.get("decision"))
    ):
        raise ValueError(f"{item['id']}: nonempty facts or a compatibility decision required")
    fact_ids: list[str] = []
    for raw_fact in cast(list[object], facts):
        if not isinstance(raw_fact, dict):
            raise ValueError(f"{item['id']}: invalid fact")
        fact = cast(dict[str, object], raw_fact)
        fact_id = fact.get("id")
        if not isinstance(fact_id, str) or not fact_id:
            raise ValueError(f"{item['id']}: invalid fact")
        aliases = fact.get("any_of")
        if not isinstance(aliases, list) or not aliases:
            raise ValueError(f"{item['id']}: nonempty aliases required")
        for raw_alias in cast(list[object], aliases):
            if not isinstance(raw_alias, str) or not raw_alias.strip():
                raise ValueError(f"{item['id']}: nonempty aliases required")
        fact_ids.append(fact_id)
    if len(set(fact_ids)) != len(fact_ids):
        raise ValueError(f"{item['id']}: duplicate fact IDs")


def validate_item(item: dict[str, Any], version: int = RUBRIC_VERSION) -> None:
    """Validate one benchmark item and its reference answer."""
    categories = CATEGORIES | {"coding"} if version == 3 else CATEGORIES
    if item.get("type") not in categories or item.get("benchmark_version") != version:
        raise ValueError(f"{item['id']}: invalid category or benchmark version")
    if not isinstance(item.get("question_revision"), int) or item["question_revision"] < 1:
        raise ValueError(f"{item['id']}: invalid question revision")
    if (
        not isinstance(item.get("sources"), list)
        or not item["sources"]
        or not all(isinstance(url, str) and url.startswith("https://") for url in item["sources"])
    ):
        raise ValueError(f"{item['id']}: source URLs required")
    if item["type"] == "coding":
        if item["id"] not in TESTS:
            raise ValueError("Missing fixed Rust harness")
        return
    validate_facts(item)
    validate_optional_fields(item)
    if item["type"] == "reverse_lookup" and not re.fullmatch(
        r"1\.\d+\.\d+", item.get("answer_version", "")
    ):
        raise ValueError(f"{item['id']}: answer_version required")
    if item["type"] == "msrv_check" and (item.get("decision") not in ("yes", "no")):
        raise ValueError(f"{item['id']}: compatibility decision required")
    if not score_item(item["reference_answer"], item)["rubric_pass"]:
        raise ValueError(f"{item['id']}: reference fails its own rubric")


def validate_optional_fields(item: dict[str, Any]) -> None:
    """Validate optional rubric constraints and version lists."""
    for key in ("forbidden", "context_versions", "allowed_versions"):
        if key in item and (
            not isinstance(item[key], list)
            or not all(isinstance(value, str) and value.strip() for value in item[key])
        ):
            raise ValueError(f"{item['id']}: invalid {key}")
    for key in ("context_versions", "allowed_versions"):
        if any(not re.fullmatch(r"1\.\d+\.\d+", v) for v in item.get(key, [])):
            raise ValueError(f"{item['id']}: invalid version in {key}")
    if "required_version" in item and not re.fullmatch(r"1\.\d+\.\d+", item["required_version"]):
        raise ValueError(f"{item['id']}: invalid required_version")


def load_benchmark(
    path: Path = BENCHMARK_FILE, version: int = RUBRIC_VERSION
) -> list[dict[str, Any]]:
    """Load and validate a JSONL benchmark."""
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw_item: object = json.loads(line)
        if not isinstance(raw_item, dict):
            raise ValueError(f"{path}:{line_no}: expected an object")
        item = cast(dict[str, Any], raw_item)
        for field in ("id", "question", "reference_answer"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"{path}:{line_no}: invalid {field}")
        if item["id"] in seen:
            raise ValueError(f"Duplicate benchmark ID: {item['id']}")
        seen.add(item["id"])
        validate_item(item, version)
        items.append(item)
    if not items:
        raise ValueError(f"Empty benchmark: {path}")
    return items


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize eligible rubric, review, truncation, and coding results."""
    eligible = [
        r
        for r in results
        if r.get("status") != "requires_regeneration" and r.get("coding_status") != "unverified"
    ]

    def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute aggregate metrics for one eligible subset."""
        count = len(rows)
        facts = [r["fact_coverage"] for r in rows if r["fact_coverage"] is not None]
        return {
            "count": count,
            "rubric_pass_count": sum(r["rubric_pass"] for r in rows),
            "rubric_pass_rate": sum(r["rubric_pass"] for r in rows) / count if count else None,
            "average_fact_coverage": sum(facts) / len(facts) if facts else None,
            "truncated": sum(r.get("finish_reason") == "length" for r in rows),
            "review_count": sum(bool(r["review_reasons"]) for r in rows),
        }

    return {
        **metrics(eligible),
        "requires_regeneration": sum(r.get("status") == "requires_regeneration" for r in results),
        "coding_outcomes": dict(
            Counter(r["coding_status"] for r in results if "coding_status" in r)
        ),
        "categories": {
            category: metrics([r for r in eligible if r["type"] == category])
            for category in sorted(CATEGORIES | {r["type"] for r in results})
        },
        "limitations": "Rubric passes are not semantic truth guarantees; inspect extra claims and paraphrases manually.",
    }


def saved_rows_by_id(saved: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate and index rows from a saved evaluation report."""
    rows = saved.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Saved report must contain nonempty results")
    by_id: dict[str, dict[str, Any]] = {}
    for raw_row in cast(list[object], rows):
        if not isinstance(raw_row, dict):
            raise ValueError("Saved result requires an ID")
        row = cast(dict[str, Any], raw_row)
        if not isinstance(row.get("id"), str):
            raise ValueError("Saved result requires an ID")
        if row["id"] in by_id:
            raise ValueError(f"Duplicate saved ID: {row['id']}")
        if not isinstance(row.get("response"), str) or not isinstance(row.get("question"), str):
            raise ValueError(f"{row['id']}: question and response required")
        by_id[row["id"]] = row
    return by_id


def rescore(saved: dict[str, Any], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rescore unchanged saved questions against the current benchmark."""
    by_id = saved_rows_by_id(saved)
    if set(by_id) != {item["id"] for item in items}:
        raise ValueError("Saved report and benchmark ID sets differ")
    results: list[dict[str, Any]] = []
    for item in items:
        old = by_id[item["id"]]
        result: dict[str, Any] = {
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "question_revision": item["question_revision"],
            "response": old["response"],
            "reference_answer": item["reference_answer"],
            "original_question": old["question"],
        }
        if old["question"] != item["question"]:
            result["status"] = "requires_regeneration"
        else:
            result.update(score_item(old["response"], item))
            result["status"] = "rescored"
            if old.get("finish_reason") == "length":
                cast(list[str], result["review_reasons"]).append("output_token_limit")
                result["rubric_pass"] = False
        for field in ("generated_tokens", "finish_reason"):
            if field in old:
                result[field] = old[field]
        if isinstance(old.get("expected_keywords"), list):
            result["legacy_keyword_recall"], _ = score_response(
                old["response"], old["expected_keywords"]
            )
        results.append(result)
    return results


def audit_dataset(directory: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit exact benchmark overlap with generated dataset splits."""
    questions = {normalize(item["question"]): item["id"] for item in items}
    references = {normalize(item["reference_answer"]): item["id"] for item in items}
    report: dict[str, Any] = {
        "scope": "In-domain factual benchmark, not unseen-source generalization. Exact-match checks do not rule out paraphrases.",
    }
    for name in ("train", "val"):
        question_hits: Counter[str] = Counter()
        reference_hits: Counter[str] = Counter()
        leaked_versions = 0
        rows = 0
        with (directory / f"{name}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                rows += 1
                if (
                    "in which rust version" in row["instruction"].lower()
                    and "target rust version:" in row.get("input", "").lower()
                ):
                    leaked_versions += 1
                question = questions.get(normalize(row["instruction"]))
                reference = references.get(normalize(row["output"]))
                if question:
                    question_hits[question] += 1
                if reference:
                    reference_hits[reference] += 1
        report[name] = {
            "rows": rows,
            "reverse_lookup_version_leaks": leaked_versions,
            "exact_normalized_question_hits": dict(question_hits),
            "exact_normalized_reference_hits": dict(reference_hits),
        }
    return report


def build_prompt(question: str, model_name: str | None = None) -> str:
    """Format a benchmark question with a registered training template."""
    from .models import MODELS

    return format_probe_prompt(
        question, MODELS[model_name].formatter if model_name else format_chatml_prompts
    )


def decode_completion(
    tokenizer: Any,
    tokens: Any,
    prompt_length: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Slice generated tokens and classify the completion finish reason."""
    generated = tokens[prompt_length:].tolist()
    eos_id = tokenizer.eos_token_id
    ended = eos_id in generated
    if ended:
        generated = generated[: generated.index(eos_id) + 1]
    return {
        "response": tokenizer.decode(generated, skip_special_tokens=True).strip(),
        "generated_tokens": len(generated),
        "finish_reason": "eos"
        if ended
        else "length"
        if len(generated) >= max_new_tokens
        else "other",
    }


def evaluate_model(
    model_path: str,
    adapter_path: str | None,
    items: list[dict[str, Any]],
    device: str = "auto",
    load_in_4bit: bool = True,
    batch_size: int = 4,
    max_new_tokens: int = 256,
    model_name: str | None = None,
    paired: bool = False,
) -> dict[str, Any]:
    """Run the benchmark against a base model or attached adapter."""
    if not items or batch_size < 1 or max_new_tokens < 1:
        raise ValueError("Nonempty items and positive batch/token limits required")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    use_cuda = torch.cuda.is_available()
    kwargs: dict[str, Any] = {"trust_remote_code": True}
    quantized = use_cuda and load_in_4bit
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}
    else:
        kwargs.update(dtype=torch.bfloat16 if use_cuda else torch.float32, device_map=device)
    tokenizer_factory: Any = AutoTokenizer
    tokenizer: Any = tokenizer_factory.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer requires an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_factory: Any = AutoModelForCausalLM
    model: Any = model_factory.from_pretrained(model_path, **kwargs)
    if adapter_path:
        from peft import PeftModel

        peft_factory: Any = PeftModel
        model = peft_factory.from_pretrained(model, adapter_path)
    model.eval()

    def report(path: str | None) -> dict[str, Any]:
        """Build a reproducible report for one adapter state."""
        return {
            "model_path": model_path,
            "adapter_path": path,
            "load_in_4bit": quantized,
            "generation": {
                "batch_size": batch_size,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "num_beams": 1,
                "eos_token_id": tokenizer.eos_token_id,
                "prompt_format": model_name or "training_chatml",
                "prompt_template": build_prompt("{question}", model_name),
                "system_prompt": None
                if model_name and model_name.startswith("granite")
                else DEFAULT_RUST_SYSTEM_PROMPT,
                "device": str(model.device),
            },
            "packages": {
                name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")
            },
            "results": generate_rows(
                model, tokenizer, items, batch_size, max_new_tokens, model_name
            ),
        }

    if not paired:
        return report(adapter_path)
    return paired_reports(model, tokenizer, adapter_path, items[0], model_name, report)


def paired_reports(
    model: Any,
    tokenizer: Any,
    adapter_path: str | None,
    item: dict[str, Any],
    model_name: str | None,
    report: Callable[[str | None], dict[str, Any]],
) -> dict[str, Any]:
    """Compare disabled and enabled adapters on one loaded model."""
    import torch

    if not adapter_path or not model.active_adapters:
        raise ValueError("Paired evaluation requires an active adapter")
    status = model.get_model_status()
    if (
        status.enabled is not True
        or status.merged_adapters
        or not status.num_adapter_layers
        or status.active_adapters != model.active_adapters
    ):
        raise ValueError("Expected enabled, unmerged adapter layers")
    probe = tokenizer(
        [build_prompt(item["question"], model_name)], return_tensors="pt", add_special_tokens=False
    ).to(model.device)

    def logits() -> Any:
        """Capture deterministic last-token logits for the probe."""
        with torch.no_grad():
            return model(**probe).logits[0, -1].float().cpu().clone()

    with model.disable_adapter():
        if model.get_model_status().enabled is not False:
            raise ValueError("Adapter did not switch off for the base comparison")
        baseline = logits()
        noise = (baseline - logits()).abs().max().item()
        base = report(None)
    if model.get_model_status().enabled is not True:
        raise ValueError("Adapter did not reactivate after the base comparison")
    delta = (baseline - logits()).abs().max().item()
    if not all(map(math.isfinite, (delta, noise))):
        raise ValueError("Non-finite adapter probe")
    active = model.active_adapters
    return {
        "base": base,
        "adapter": report(adapter_path),
        "probe": {
            "id": item["id"],
            "active_adapters": active,
            "layers": status.num_adapter_layers,
            "adapter_base": model.peft_config[active[0]].base_model_name_or_path,
            "max_logit_delta": delta,
            "repeat_noise": noise,
            "activity": "detected" if delta > max(1e-6, 3 * noise) else "inconclusive",
        },
    }


def generate_rows(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    batch_size: int,
    max_new_tokens: int,
    model_name: str | None,
) -> list[dict[str, Any]]:
    """Generate and score batched model responses."""
    import torch

    results: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        inputs = tokenizer(
            [build_prompt(item["question"], model_name) for item in batch],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        with torch.no_grad():
            tokens = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for offset, item in enumerate(batch):
            completion = decode_completion(
                tokenizer, tokens[offset], inputs["input_ids"].shape[1], max_new_tokens
            )
            result: dict[str, Any] = {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "question_revision": item["question_revision"],
                "reference_answer": item["reference_answer"],
                **completion,
                **score_item(completion["response"], item),
            }
            if completion["finish_reason"] == "length":
                cast(list[str], result["review_reasons"]).append("output_token_limit")
                result["rubric_pass"] = False
            results.append(result)
    return results


def write_report(path: Path, payload: dict[str, Any]) -> None:
    """Write a report without replacing an existing evidence file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Evaluation artifacts must never silently replace original evidence.
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


def compare_reports(base: dict[str, Any], adapter: dict[str, Any]) -> dict[str, Any]:
    """Validate and summarize a matched base-versus-adapter comparison."""
    for field in (
        "benchmark_sha256",
        "benchmark_ids",
        "rubric_version",
        "model_path",
        "generation",
        "load_in_4bit",
        "packages",
    ):
        if field not in base or base[field] != adapter.get(field):
            raise ValueError(f"Cannot compare mismatched or missing {field}")
    if base.get("adapter_path") or not adapter.get("adapter_path"):
        raise ValueError("Comparison requires a base report followed by an adapter report")
    left = base.get("results", [])
    right = adapter.get("results", [])
    left_ids = [r["id"] for r in left]
    right_ids = [r["id"] for r in right]
    if (
        not left_ids
        or len(set(left_ids)) != len(left_ids)
        or set(left_ids) != set(right_ids)
        or len(right_ids) != len(left_ids)
        or set(left_ids) != set(base["benchmark_ids"])
        or len(left_ids) != len(base["benchmark_ids"])
    ):
        raise ValueError("Comparison requires identical complete, unique ID sets")
    paired = {r["id"]: r for r in right}
    changes: list[dict[str, Any]] = []
    by_category: dict[str, Counter[str]] = {}
    for row in left:
        other = paired[row["id"]]
        if row["question"] != other["question"] or row["type"] != other["type"]:
            raise ValueError(f"Question mismatch: {row['id']}")
        changed = (
            row.get("response") != other.get("response")
            if "response" in row and "response" in other
            else None
        )
        verified = "unverified" not in (row.get("coding_status"), other.get("coding_status"))
        delta = int(other["rubric_pass"]) - int(row["rubric_pass"]) if verified else None
        counts = by_category.setdefault(row["type"], Counter())
        counts[{1: "gains", -1: "regressions", 0: "ties", None: "unverified"}[delta]] += 1
        counts["changed_responses"] += int(bool(changed))
        changes.append(
            {
                "id": row["id"],
                "type": row["type"],
                "response_changed": changed,
                "rubric_pass_delta": delta,
                "fact_coverage_delta": other["fact_coverage"] - row["fact_coverage"]
                if row["type"] != "coding"
                else None,
            }
        )
    totals = sum(by_category.values(), Counter[str]())
    return {
        "base": summarize(left),
        "adapter": summarize(right),
        "paired_changes": changes,
        "by_category": by_category,
        "totals": totals,
    }


def parse_args() -> argparse.Namespace:
    """Parse and validate evaluation CLI arguments."""
    from .models import MODELS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=MODELS,
        help="Use the registered training prompt format (default: ChatML)",
    )
    parser.add_argument(
        "--paired", action="store_true", help="Compare disabled and enabled LoRA on one loaded base"
    )
    parser.add_argument(
        "--extended", action="store_true", help="Add v3 knowledge and isolated Rust coding tasks"
    )
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--benchmark-file", type=Path, default=BENCHMARK_FILE)
    parser.add_argument("--rescore-file", type=Path)
    parser.add_argument("--audit-dataset-dir", type=Path)
    parser.add_argument(
        "--compare-files", type=Path, nargs=2, metavar=("BASE_REPORT", "ADAPTER_REPORT")
    )
    parser.add_argument("--model-path")
    parser.add_argument("--adapter-path")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output-file", type=Path, default=Path("version_eval_results.json"))
    args = parser.parse_args()
    if args.paired and (not args.model or not args.adapter_path or args.benchmark_only):
        parser.error("--paired requires --model, --model-path and --adapter-path for inference")
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("batch-size and max-new-tokens must be positive")
    if args.rescore_file and (args.model_path or args.benchmark_only):
        parser.error("--rescore-file cannot be combined with model inference or benchmark-only")
    if args.adapter_path and not args.model_path:
        parser.error("--adapter-path requires --model-path")
    return args


def benchmark_inputs(args: argparse.Namespace) -> tuple[list[dict[str, Any]], str, int]:
    """Load selected benchmark inputs and fingerprint every scoring asset."""
    items = load_benchmark(args.benchmark_file)
    digest = hashlib.sha256(args.benchmark_file.read_bytes())
    if args.extended:
        items.extend(load_benchmark(EXTENSION, 3))
        if len({i["id"] for i in items}) != len(items):
            raise ValueError("Duplicate extended benchmark ID")
        digest.update(EXTENSION.read_bytes())
        digest.update(IMAGE.encode())
        digest.update(json.dumps(TESTS, sort_keys=True).encode())
    return items, digest.hexdigest(), 3 if args.extended else RUBRIC_VERSION


def finish_report(
    payload: dict[str, Any],
    args: argparse.Namespace,
    items: list[dict[str, Any]],
    benchmark_hash: str,
    version: int,
) -> None:
    """Finalize, summarize, persist, and print an evaluation report."""
    reports = (payload["base"], payload["adapter"]) if args.paired else (payload,)
    for report in reports:
        report.update(
            rubric_version=version,
            benchmark_ids=[item["id"] for item in items],
            benchmark_sha256=benchmark_hash,
            summary=summarize(report["results"]),
        )
        if args.extended:
            report["coding_image"] = IMAGE
    if args.paired:
        payload["comparison"] = compare_reports(*reports)
    write_report(args.output_file, payload)
    print(
        json.dumps(
            {"probe": payload["probe"], "totals": payload["comparison"]["totals"]}
            if args.paired
            else payload["summary"],
            indent=2,
        )
    )
    print(f"Saved report: {args.output_file}")


def main() -> None:
    """Run the selected validation, audit, rescoring, or inference mode."""
    args = parse_args()
    if args.compare_files:
        if (
            args.model_path
            or args.rescore_file
            or args.benchmark_only
            or args.adapter_path
            or args.audit_dataset_dir
        ):
            raise ValueError("--compare-files cannot be combined with other evaluation modes")
        base, adapter = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare_files]
        comparison = compare_reports(base, adapter)
        write_report(args.output_file, comparison)
        print(json.dumps(comparison, indent=2))
        return
    items, benchmark_hash, version = benchmark_inputs(args)
    if args.audit_dataset_dir:
        if args.model_path or args.rescore_file or args.adapter_path:
            raise ValueError("--audit-dataset-dir cannot be combined with inference or rescoring")
        report = audit_dataset(args.audit_dataset_dir, items)
        report["benchmark_sha256"] = benchmark_hash
        write_report(args.output_file, report)
        print(json.dumps(report, indent=2))
        return
    if args.benchmark_only or not (args.model_path or args.rescore_file):
        print(
            json.dumps(
                {
                    "questions": len(items),
                    "categories": dict(Counter(i["type"] for i in items)),
                    "benchmark_version": version,
                    "coding_references": {
                        i["id"]: check_rust(i["id"], i["reference_answer"])
                        for i in items
                        if i["type"] == "coding"
                    },
                    "reference_facts_validated": True,
                },
                indent=2,
            )
        )
        return
    if args.output_file.exists():
        raise FileExistsError(f"Refusing to overwrite report: {args.output_file}")
    if args.rescore_file:
        saved = json.loads(args.rescore_file.read_text(encoding="utf-8"))
        payload: dict[str, Any] = {
            "source_report": str(args.rescore_file),
            "source_sha256": hashlib.sha256(args.rescore_file.read_bytes()).hexdigest(),
            "model_path": saved.get("model_path"),
            "adapter_path": saved.get("adapter_path"),
            "historical_generation_metadata": "unknown unless recorded in source_report",
            "source_generation": saved.get("generation"),
            "source_packages": saved.get("packages"),
            "load_in_4bit": saved.get("load_in_4bit"),
            "results": rescore(saved, items),
        }
    else:
        payload = evaluate_model(
            args.model_path,
            args.adapter_path,
            items,
            load_in_4bit=not args.no_4bit,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            model_name=args.model,
            paired=args.paired,
        )
    finish_report(payload, args, items, benchmark_hash, version)
