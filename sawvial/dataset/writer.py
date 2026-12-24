"""
sawvial.dataset.writer
=========================
Writes the canonical dataset (JSONL, per master-spec section 22),
because each knowledge unit is then independently readable/processable
without loading a single giant JSON array into memory:

    dataset/
        documents.jsonl
        knowledge_units.jsonl
        qa.jsonl
        dataset_statistics.json
        taxonomy.json           (copy, for reproducibility)
        validation_report.json
        build_metadata.json
"""
from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    """Write via a temp file + os.replace so a crash never leaves a half-written dataset file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _qa_record(ku: Dict[str, Any], qa: Dict[str, Any]) -> Dict[str, Any]:
    source = ku.get("source", {})
    provenance = ku.get("provenance", {})
    question = qa.get("question", "")
    qa_id = qa.get("id")
    if not qa_id:
        identity = "\n".join((
            str(source.get("document_id") or ""),
            str(provenance.get("evidence_hash") or ""),
            str(question).casefold().strip(),
            str(qa.get("answer") or "").casefold().strip(),
        ))
        qa_id = "QA_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return {
        "id": qa_id,
        "document_id": source.get("document_id"),
        "knowledge_unit_id": ku.get("id"),
        "question": question,
        "answer": qa.get("answer", ""),
        "question_type": qa.get("question_type"),
        "evidence_reference": qa.get("evidence_reference") or {
            "document_id": source.get("document_id"),
            "knowledge_unit_id": ku.get("id"),
            "page": provenance.get("page", source.get("page")),
            "section": provenance.get("section", source.get("section")),
            "evidence_hash": provenance.get("evidence_hash"),
        },
        "source_metadata": qa.get("source_metadata") or {
            key: source.get(key) for key in ("title", "authors", "year", "journal", "doi", "url")
        },
        "validation_status": qa.get("validation_status", "accepted"),
        "origin": qa.get("origin"),
        "verified": qa.get("verified", False),
        "primary_domain": (ku.get("classification") or {}).get("primary_domain"),
    }


def _write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def merge_into_dataset(output_dir: str, documents: List[Dict[str, Any]], units: List[Dict[str, Any]],
                       taxonomy, extraction_cfg, id_prefix: str = "SWM",
                       preserve_ids: bool = False) -> Dict[str, Any]:
    """Append new documents/units to an existing dataset: de-duplicates against what is already
    there by exact PDF fingerprint, assigns continuing IDs, validates, then
    rewrites the dataset files atomically and recomputes statistics from the real data."""
    from sawvial.dedup.deduplicator import file_sha256
    from sawvial.dataset.quality import (
        dataset_integrity_report,
        dataset_summary,
        metadata_validation_report,
        validate_qa_records,
    )
    from sawvial.stats.stats import compute_statistics
    from sawvial.validation.validator import validate_knowledge_unit

    out = Path(output_dir)
    old_docs, old_units = _read_jsonl(out / "documents.jsonl"), _read_jsonl(out / "knowledge_units.jsonl")
    before_summary = dataset_summary(old_docs, old_units, _read_jsonl(out / "qa.jsonl"))
    seen_document_ids = {d.get("document_id") for d in old_docs}
    seen_file_hashes = set()
    for d in old_docs:
        file_hash = d.get("pdf_sha256") or d.get("file_sha256")
        source_path = Path(d.get("source_path") or "")
        if not file_hash and source_path.is_file():
            file_hash = file_sha256(source_path)
        if file_hash:
            seen_file_hashes.add(file_hash)
    seen_evidence = {
        (u.get("source", {}).get("document_id"),
         u.get("provenance", {}).get("evidence_hash"))
        for u in old_units
    }

    added_docs, skipped_docs = [], []
    metadata_candidates = []
    for d in documents:
        metadata = d["metadata"]
        file_hash = metadata.get("pdf_sha256") or metadata.get("file_sha256")
        source_path = Path(metadata.get("source_path") or "")
        if not file_hash and source_path.is_file():
            file_hash = file_sha256(source_path)
            metadata["pdf_sha256"] = file_hash
        if (file_hash and file_hash in seen_file_hashes) or d["document_id"] in seen_document_ids:
            skipped_docs.append(d["document_id"])
            continue
        if file_hash:
            seen_file_hashes.add(file_hash)
        seen_document_ids.add(d["document_id"])
        added_docs.append({"document_id": d["document_id"], **d["metadata"],
                           "n_candidate_chunks": d["n_candidate_chunks"]})
    for existing in old_docs:
        for added in added_docs:
            left_title = re.sub(r"[^a-z0-9]+", "", str(existing.get("title") or "").casefold())
            right_title = re.sub(r"[^a-z0-9]+", "", str(added.get("title") or "").casefold())
            if left_title and left_title == right_title:
                metadata_candidates.append({
                    "document_ids": [existing.get("document_id"), added.get("document_id")],
                    "source_paths": [existing.get("source_path"), added.get("source_path")],
                    "reasons": ["same_normalized_title"],
                    "decision": "review_only",
                })
    keep_ids = {d["document_id"] for d in added_docs}

    start = 1 + max((int(u["id"].split("_")[1]) for u in old_units if u["id"].startswith(id_prefix + "_")),
                    default=0)
    existing_ids = {u["id"] for u in old_units}
    added_units = []
    duplicate_units = []
    for u in units:
        evidence_key = (u.get("source", {}).get("document_id"),
                        u.get("provenance", {}).get("evidence_hash"))
        if u["source"]["document_id"] not in keep_ids:
            continue
        if evidence_key in seen_evidence:
            duplicate_units.append(u.get("id"))
            continue
        if preserve_ids and u["id"] in existing_ids:
            continue
        seen_evidence.add(evidence_key)
        if not preserve_ids:
            u["id"] = f"{id_prefix}_{start + len(added_units):06d}"
        result = validate_knowledge_unit(u, taxonomy, extraction_cfg)
        forced = u["quality"].pop("forced_status", None)
        u["quality"]["validation_status"] = forced or result.status
        added_units.append(u)

    all_docs, all_units = old_docs + added_docs, old_units + added_units
    qa_rejected, qa_validation_report = validate_qa_records(all_units)
    old_rejected = _read_jsonl(out / "qa_rejected.jsonl")
    all_rejected = old_rejected + qa_rejected
    qa_validation_report["duplicate_candidates"]
    qa_rows = [_qa_record(unit, qa) for unit in all_units for qa in unit.get("qa", [])]
    metadata_report = metadata_validation_report(all_docs, all_units)
    integrity_report = dataset_integrity_report(all_docs, all_units, qa_rows, all_rejected)
    after_summary = dataset_summary(all_docs, all_units, qa_rows)
    statuses = [u["quality"]["validation_status"] for u in all_units]
    stats = compute_statistics(all_docs, all_units, statuses)
    stats["qa_rejected"] = len(all_rejected)
    _write_jsonl(out / "documents.jsonl", all_docs)
    _write_jsonl(out / "knowledge_units.jsonl", all_units)
    _write_jsonl(out / "qa.jsonl", qa_rows)
    _write_jsonl(out / "qa_rejected.jsonl", all_rejected)
    _write_json(out / "dataset_statistics.json", stats)
    _write_json(out / "metadata_validation_report.json", metadata_report)
    _write_json(out / "qa_validation_report.json", qa_validation_report)
    _write_json(out / "dataset_integrity_report.json", integrity_report)
    _write_json(out / "duplicate_documents_report.json", {
        "input_documents": len(documents),
        "kept_documents": len(added_docs),
        "exact_duplicates_removed": len(skipped_docs),
        "exact_duplicates": [{"duplicate_document_id": value, "reason": "exact_pdf_or_document_id"} for value in skipped_docs],
        "metadata_candidates": metadata_candidates,
    })
    _write_json(out / "duplicate_knowledge_units_report.json", {
        "input_units": len(units),
        "kept_units": len(added_units),
        "exact_duplicates_removed": len(duplicate_units),
        "exact_duplicates": [
            {"duplicate_unit_id": unit_id, "reason": "identical_evidence_within_same_document",
             "decision": "removed"}
            for unit_id in duplicate_units
        ],
        "near_duplicate_candidates": [],
        "near_duplicate_policy": "uncertain matches are retained for review",
    })
    duplicate_qa_report = qa_validation_report.get("duplicate_candidates", {})
    _write_json(out / "duplicate_qa_report.json", duplicate_qa_report)
    _write_json(out / "qa_audit.json", {
        "generated_at": qa_validation_report["generated_at"],
        "qa_pairs_total": qa_validation_report["total_processed"],
        "qa_pairs_accepted": qa_validation_report["accepted"],
        "qa_pairs_rejected": qa_validation_report["rejected"],
        "issue_counts": qa_validation_report["issue_counts"],
        "exact_duplicates_removed": duplicate_qa_report.get("exact_duplicates_removed", 0),
        "near_duplicate_candidates": duplicate_qa_report.get("near_duplicate_candidate_count", 0),
        "note": "Accepted QA answers are extractive evidence sentences; automated checks are not expert scientific verification.",
    })
    _write_json(out / "dataset_quality_report.json", {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": integrity_report["passed"] and metadata_report["error_count"] == 0,
        "before_after": {"before": before_summary, "after": after_summary},
        "deduplication": {
            "documents_removed": len(skipped_docs),
            "knowledge_units_removed": len(duplicate_units),
            "qa_removed": duplicate_qa_report.get("exact_duplicates_removed", 0),
        },
        "integrity": integrity_report,
    })

    taxonomy_source = Path(taxonomy.path)
    taxonomy_target = out / "taxonomy.json"
    taxonomy_changed = (not taxonomy_target.exists()
                        or taxonomy_target.read_bytes() != taxonomy_source.read_bytes())
    if taxonomy_changed:
        taxonomy_tmp = out / "taxonomy.json.tmp"
        shutil.copyfile(taxonomy_source, taxonomy_tmp)
        os.replace(taxonomy_tmp, taxonomy_target)

    metadata_path = out / "build_metadata.json"
    if added_docs or added_units or taxonomy_changed:
        if metadata_path.exists():
            with open(metadata_path, encoding="utf-8") as f:
                metadata = json.load(f)
            metadata["build_timestamp"] = datetime.now(timezone.utc).isoformat()
            metadata["taxonomy_version"] = taxonomy.version
            metadata["extraction_config"] = extraction_cfg.__dict__
            metadata_tmp = out / "build_metadata.json.tmp"
            metadata_tmp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(metadata_tmp, metadata_path)

    return {"documents_added": len(added_docs), "documents_skipped_duplicate": len(skipped_docs),
            "units_added": len(added_units), "new_unit_ids": [u["id"] for u in added_units]}


def write_dataset(
    output_dir: str,
    documents: List[Dict[str, Any]],
    knowledge_units: List[Dict[str, Any]],
    validation_report: Dict[str, Any],
    statistics: Dict[str, Any],
    build_metadata: Dict[str, Any],
    taxonomy_path: str,
    reports: Dict[str, Any] | None = None,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    _write_jsonl(out / "documents.jsonl", documents)
    _write_jsonl(out / "knowledge_units.jsonl", knowledge_units)

    qa_records = []
    for ku in knowledge_units:
        for qa in ku.get("qa", []):
            qa_records.append(_qa_record(ku, qa))
    _write_jsonl(out / "qa.jsonl", qa_records)
    _write_jsonl(out / "qa_rejected.jsonl", (reports or {}).get("qa_rejected", []))

    _write_json(out / "dataset_statistics.json", statistics)

    _write_json(out / "validation_report.json", validation_report)

    _write_json(out / "build_metadata.json", build_metadata)

    shutil.copy(taxonomy_path, out / "taxonomy.json")
    for filename, report in (reports or {}).items():
        if filename == "qa_rejected":
            continue
        _write_json(out / f"{filename}.json", report)
