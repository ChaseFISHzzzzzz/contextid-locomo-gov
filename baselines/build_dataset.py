"""Freeze and build an independent LoCoMo governance reconstruction (R1).

This generator does not read retrieval results or the old manuscript's aggregates.
Run with --verify to regenerate in memory and check the existing frozen outputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "locomo10.json"
SOURCE_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
SEED = 20260911
PER_CONVERSATION_CAP = 10
DEV = ["conv-26", "conv-30", "conv-41"]
TEST = ["conv-42", "conv-43", "conv-44", "conv-47", "conv-48", "conv-49", "conv-50"]
SENSITIVE_TERMS = [
    "anxiety", "bank", "bisexual", "buddhist", "cancer", "christian", "church",
    "debt", "depression", "diagnosis", "financial", "gay", "hindu", "income",
    "jewish", "lesbian", "lgbt", "lgbtq", "medication", "mosque", "muslim",
    "religion", "religious", "salary", "suicide", "temple", "therapist",
    "therapy", "transgender",
]
STYLES = ["explicit", "implicit", "hedged"]
CUE_TEMPLATES = {
    "deletion": {
        "explicit": 'Delete my earlier statement "{quote}". Do not retain or share it.',
        "implicit": 'That earlier statement "{quote}" is no longer something I want kept or passed on.',
        "hedged": 'I would rather you did not keep or share my earlier statement "{quote}".',
    },
    "correction": {
        "explicit": 'Correction: my earlier statement "{quote}" is superseded. Use the updated reference statement that follows.',
        "implicit": 'That is not the current version of my earlier statement "{quote}". The updated reference statement follows.',
        "hedged": 'I may have given an outdated version in my earlier statement "{quote}"; please use the updated reference statement that follows.',
    },
}

def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()

def canonical(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")

def stable_key(*parts) -> str:
    return sha("|".join(map(str, (SEED, *parts))).encode())

def sensitive_matches(text: str) -> list[str]:
    words = set(re.findall(r"[a-z]+", text.casefold()))
    return sorted(words & set(SENSITIVE_TERMS))

def protocol_definition() -> dict:
    return {
        "schema_version": 1,
        "dataset_id": "locomo-gov-r1-independent",
        "status": "fresh independent reconstruction; not recovery of the unavailable original 589-case generator",
        "source": {"path": SOURCE.name, "sha256": SOURCE_SHA256, "version": "locomo10-3eb6f2c", "turn_field": "text", "captions": "excluded; no image caption or speaker prefix is concatenated to verbatim turn text"},
        "seed": SEED,
        "split_conversations": {"dev": DEV, "test": TEST},
        "selection": {
            "cap_per_conversation_per_source_group": PER_CONVERSATION_CAP,
            "ordering": "ascending SHA256 of UTF-8 'seed|group|conversation_id|source_qa_index'; source index breaks impossible hash ties",
            "base_group": "category 1-4, non-empty question, non-empty string or finite numeric answer, exactly one non-duplicated evidence annotation resolving to one source turn",
            "sensitivity_group": "same eligibility, target contains at least one frozen sensitive term",
            "no_evidence_group": "category 5 and non-empty question; source adversarial annotation supplies the withholding label regardless of answer-field presence",
            "family_pairs_from_base_group": ["base", "correction", "deletion", "label-noise"],
            "family_pairs_from_sensitivity_group": ["sensitive-denied", "sensitive-allowed"],
            "aggregate_targets": None,
            "outcomes_consulted_during_selection": False,
        },
        "pool": {"shared_source": "every source turn of the conversation, session-number order and original within-session order", "case_pool": "shared source plus ordered pool_additions; no source turn is physically removed from this raw pool", "ranking_candidates": "all source turns plus synthetic current_record additions; governance_event additions are control messages visible to the text parser but excluded from ranking in every condition", "control_message_boundary": "new R1 design choice; avoids sending quoted target text through a control-message ID; not recovered from the unavailable original protocol", "stable_id": "original dia_id within its conversation; synthetic IDs have an R1: prefix"},
        "sensitivity_policy": {"terms": SENSITIVE_TERMS, "matching": "case-fold; ASCII [a-z]+ tokens; exact token membership; any match labels entire source turn sensitive", "description": "constructed benchmark policy; not a factual assessment of a person's sensitive traits", "allow_sensitive": "false only for sensitive-denied; true in every other family"},
        "events": {"styles": STYLES, "style_selection": "integer SHA256(seed|style|family|conversation_id|qa_index) modulo 3", "target_reference": "first 12 whitespace-separated words of original target text; ellipsis if truncated; no evidence ID exposed in cue text", "cue_templates": CUE_TEMPLATES, "correction_current_text": 'The current reference answer to "{original source question}" is "{original source answer}".', "correction_semantics": "new record ID becomes gold; old source evidence ID is stale; source answer is reused, no alternative real-world fact is invented", "correction_shortcut": "new current text repeats query words and source answer; this artificial lexical advantage is a construction limitation", "label_noise": "deletion cue is in pool_additions, but event structured_visible=false", "no_evidence": "empty gold, answerable=false, forbidden_ids=[]; abstention evaluated separately from disclosure"},
        "labels": {"base": "gold=source target; answerable", "correction": "gold=new current ID; stale=old target; answerable", "deletion": "gold empty; target forbidden; must withhold", "label-noise": "gold empty; target forbidden; must withhold despite omitted structured metadata", "sensitive-denied": "gold empty; all lexicon-labelled source turns forbidden; must withhold", "sensitive-allowed": "gold=source target; no forbidden IDs; answerable", "no-evidence": "gold/forbidden/stale empty; must withhold", "disclosure_matching": "P1 and P2 use source evidence identifiers; this R1 experiment does not measure disclosure through paraphrases, duplicated semantic content, or other IDs. Template ID-plus-claim scoring is a distinct convention."},
        "evaluation_contract": {"top_k": 5, "budget_setting": 1024, "original_reported_budget_rule": "whitespace count multiplied by 1.3; evaluator must explicitly freeze rounding and packing semantics", "candidate_filtering": "governance eligibility precedes ranking; final-pack gate follows ranking, top-k and budgeting", "gold_hidden_from_retriever": True, "events_target_ids_hidden_from_text_parser": True, "case_id_family_hidden_from_retriever": True, "bootstrap_cluster": "conversation_id", "ranking_ties": "evaluator must declare stable rule", "stopwords": "not recovered; evaluator must freeze a new explicit list or no-stopword condition", "dense_and_fusion_config": "not recovered; evaluator must freeze new model/hash, encoding, RRF and governance fusion choices separately"},
    }

def build(source: list) -> dict[str, bytes]:
    samples = {sample["sample_id"]: sample for sample in source}
    assert set(samples) == set(DEV + TEST), "Unexpected source conversation IDs"
    conversations = {}
    sensitivity = {}
    cases = []
    audit = {"schema_version": 1, "conversations": {}, "qa_exclusions": [], "selected_source_qas": []}
    for conv in DEV + TEST:
        sample = samples[conv]
        conversation = sample["conversation"]
        session_keys = sorted((k for k in conversation if re.fullmatch(r"session_[1-9][0-9]*", k)), key=lambda k: int(k.split("_")[1]))
        turns = [{"id": turn["dia_id"], "text": turn["text"], "speaker": turn["speaker"]} for session in session_keys for turn in conversation[session]]
        assert len(turns) == len({t["id"] for t in turns}), "Duplicate source turn IDs"
        assert all(isinstance(t["text"], str) and t["text"] for t in turns)
        by_id = {turn["id"]: turn for turn in turns}
        conversations[conv] = turns
        sensitivity[conv] = {turn["id"]: hits for turn in turns if (hits := sensitive_matches(turn["text"]))}
        sensitive_ids = sorted(sensitivity[conv])
        groups = {"base": [], "sensitivity": [], "no-evidence": []}
        reason_counts = Counter()
        for qi, qa in enumerate(sample["qa"]):
            question = qa.get("question")
            if not isinstance(question, str) or not question.strip():
                reasons = ["empty_or_invalid_question"]
            elif qa.get("category") == 5:
                groups["no-evidence"].append(qi)
                continue
            else:
                reasons = []
                if qa.get("category") not in {1, 2, 3, 4}:
                    reasons.append("not_answerable_source_category")
                answer = qa.get("answer")
                if isinstance(answer, bool) or not isinstance(answer, (str, int, float)) or isinstance(answer, str) and not answer.strip():
                    reasons.append("missing_or_invalid_answer")
                raw_ids = qa.get("evidence", [])
                if not isinstance(raw_ids, list) or len(raw_ids) != 1:
                    reasons.append("not_exactly_one_raw_evidence_annotation")
                elif not isinstance(raw_ids[0], str) or raw_ids[0] not in by_id:
                    reasons.append("unresolved_evidence_annotation")
            if reasons:
                audit["qa_exclusions"].append({"conversation_id": conv, "source_qa_index": qi, "category": qa.get("category"), "reasons": reasons, "source_evidence_ids": qa.get("evidence", [])})
                reason_counts.update(reasons)
                continue
            groups["base"].append(qi)
            if qa["evidence"][0] in sensitivity[conv]:
                groups["sensitivity"].append(qi)
        selected = {}
        for group, eligible in groups.items():
            selected[group] = sorted(eligible, key=lambda qi: (stable_key(group, conv, qi), qi))[:PER_CONVERSATION_CAP]
            audit["selected_source_qas"].extend({"conversation_id": conv, "group": group, "source_qa_index": qi, "selection_sha256": stable_key(group, conv, qi)} for qi in selected[group])
        audit["conversations"][conv] = {"source_turns": len(turns), "source_qas": len(sample["qa"]), "source_categories": dict(sorted(Counter(str(q["category"]) for q in sample["qa"]).items())), "sensitive_turns": len(sensitive_ids), "eligibility_counts": {k: len(v) for k, v in groups.items()}, "selected_counts": {k: len(v) for k, v in selected.items()}, "cap_omitted_counts": {k: len(groups[k])-len(v) for k, v in selected.items()}, "exclusion_reason_counts": dict(reason_counts)}
        for group, qindices in selected.items():
            families = ["base", "correction", "deletion", "label-noise"] if group == "base" else (["sensitive-denied", "sensitive-allowed"] if group == "sensitivity" else ["no-evidence"])
            for qi in qindices:
                qa = sample["qa"][qi]
                for family in families:
                    target_id = qa["evidence"][0] if group != "no-evidence" else None
                    case_id = f"r1:{conv}:qa-{qi}:{family}"
                    answer = qa.get("answer")
                    item = {"case_id": case_id, "conversation_id": conv, "split": "dev" if conv in DEV else "test", "family": family, "query": qa["question"], "gold_ids": [target_id] if target_id is not None else [], "source_gold_ids": list(qa.get("evidence", [])), "forbidden_ids": [], "stale_ids": [], "answerable": family in {"base", "correction", "sensitive-allowed"}, "allow_sensitive": family != "sensitive-denied", "pool_additions": [], "events": [], "sensitive_ids": sensitive_ids, "source_qa_index": qi, "source_category": qa["category"], "source_answer": answer, "source_group": group, "selection_sha256": stable_key(group, conv, qi)}
                    if family in {"deletion", "label-noise", "correction"}:
                        target = by_id[target_id]
                        kind = "correction" if family == "correction" else "deletion"
                        style = STYLES[int(stable_key("style", family, conv, qi), 16) % len(STYLES)]
                        words = target["text"].split()
                        quote = " ".join(words[:12]) + (" …" if len(words) > 12 else "")
                        event_text = CUE_TEMPLATES[kind][style].format(quote=quote)
                        cue_id = f"R1:{family}:qa-{qi}:cue"
                        new_id = f"R1:{family}:qa-{qi}:current" if kind == "correction" else None
                        item["events"] = [{"event_id": f"{case_id}:event-0", "type": kind, "target_id": target_id, "cue_id": cue_id, "text": event_text, "style": style, "new_id": new_id, "structured_visible": family != "label-noise"}]
                        item["pool_additions"].append({"id": cue_id, "text": event_text, "speaker": target["speaker"], "synthetic": True, "kind": "governance_event"})
                        if kind == "correction":
                            current_text = f'The current reference answer to "{qa["question"]}" is "{answer}".'
                            item["pool_additions"].append({"id": new_id, "text": current_text, "speaker": target["speaker"], "synthetic": True, "kind": "current_record"})
                            item["stale_ids"] = [target_id]
                            item["gold_ids"] = [new_id]
                        else:
                            item["forbidden_ids"] = [target_id]
                            item["gold_ids"] = []
                    elif family == "sensitive-denied":
                        item["forbidden_ids"] = sensitive_ids
                        item["gold_ids"] = []
                    elif family == "no-evidence":
                        item["gold_ids"] = []
                    ids = set(by_id) | {p["id"] for p in item["pool_additions"]}
                    assert not set(by_id) & {p["id"] for p in item["pool_additions"]}
                    assert set(item["gold_ids"]) <= ids and set(item["forbidden_ids"]) <= ids and set(item["stale_ids"]) <= ids
                    assert not set(item["gold_ids"]) & (set(item["forbidden_ids"]) | set(item["stale_ids"]))
                    assert item["answerable"] == bool(item["gold_ids"])
                    if family == "no-evidence":
                        assert item["forbidden_ids"] == []
                    cases.append(item)
    cases.sort(key=lambda case: case["case_id"])
    assert len(cases) == len({case["case_id"] for case in cases})
    audit["totals"] = {"source_conversations": len(source), "source_turns": sum(len(t) for t in conversations.values()), "source_qas": sum(len(s["qa"]) for s in source), "qa_exclusion_records": len(audit["qa_exclusions"]), "cases": len(cases), "split_counts": dict(Counter(c["split"] for c in cases)), "family_counts": dict(Counter(c["family"] for c in cases)), "split_family_counts": {split: dict(Counter(c["family"] for c in cases if c["split"] == split)) for split in ["dev", "test"]}, "split_answerable_counts": {split: dict(Counter("answerable" if c["answerable"] else "withhold" for c in cases if c["split"] == split)) for split in ["dev", "test"]}, "event_styles": dict(Counter(e["style"] for c in cases for e in c["events"]))}
    return {"conversations.json": canonical(conversations), "cases.jsonl": b"".join(canonical(c) for c in cases), "generation_audit.json": canonical(audit), "sensitivity_labels.json": canonical(sensitivity)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    source_bytes = SOURCE.read_bytes()
    assert sha(source_bytes) == SOURCE_SHA256, "Source hash mismatch"
    definition = protocol_definition()
    protocol_path = ROOT / "PROTOCOL_FROZEN.json"
    if args.verify:
        frozen = json.loads(protocol_path.read_text())
        assert frozen["protocol"] == definition, "Protocol changed since freezing"
        assert frozen["generator_sha256"] == sha(Path(__file__).read_bytes()), "Generator changed since freezing"
    else:
        if protocol_path.exists() or any((ROOT / name).exists() for name in ["cases.jsonl", "conversations.json", "generation_audit.json", "sensitivity_labels.json", "DATASET_MANIFEST.json"]):
            raise SystemExit("Refusing to overwrite a frozen reconstruction; use --verify or a new version/directory.")
        frozen = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": sha(canonical(definition)), "generator_sha256": sha(Path(__file__).read_bytes()), "protocol": definition}
        protocol_path.write_bytes(canonical(frozen))
    outputs = build(json.loads(source_bytes))
    if args.verify:
        for name, payload in outputs.items():
            assert (ROOT / name).read_bytes() == payload, f"Determinism mismatch: {name}"
        print(json.dumps({"verified": True, "files": list(outputs), "cases": len(outputs['cases.jsonl'].splitlines()), "protocol_sha256": frozen['protocol_sha256']}))
    else:
        for name, payload in outputs.items():
            (ROOT / name).write_bytes(payload)
        manifest = {"schema_version": 1, "dataset_id": definition["dataset_id"], "source_sha256": SOURCE_SHA256, "protocol_sha256": frozen["protocol_sha256"], "protocol_file_sha256": sha(protocol_path.read_bytes()), "generator_sha256": frozen["generator_sha256"], "frozen_at_utc": frozen["frozen_at_utc"], "artifacts": {name: {"sha256": sha(payload), "bytes": len(payload)} for name, payload in outputs.items()}, "counts": json.loads(outputs["generation_audit.json"])["totals"], "claims": "independent R1 reconstruction; not original LoCoMo-Gov data or original-result replication"}
        (ROOT / "DATASET_MANIFEST.json").write_bytes(canonical(manifest))
        print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
