"""
sawvial.pipeline
==================
Orchestrates the full offline knowledge-corpus construction pipeline:

    PDFs -> ingestion -> preprocessing -> document_understanding ->
    chunking -> extraction -> classification -> knowledge building ->
    QA generation -> validation -> dedup -> canonical dataset (JSONL)
    -> embeddings -> FAISS

This module contains no PDF-parsing, regex, or ML logic itself — it
wires the single-responsibility modules together and keeps the whole
thing auditable end-to-end.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any

from tqdm import tqdm

from sawvial.config import BuildConfig
from sawvial.eligibility import injection_flags
from sawvial.ingestion.pdf_loader import PDFLoadError, load_pdf
from sawvial.preprocessing.metadata_extractor import extract_metadata
from sawvial.document_understanding.structure import build_structured_document
from sawvial.chunking.semantic_chunker import build_candidate_chunks, CandidateChunk
from sawvial.extraction.entities import ScientificEntityExtractor
from sawvial.extraction.context_extractor import ContextExtractor
from sawvial.extraction.numeric import extract_structured_facts
from sawvial.extraction.importance import ImportanceScorer
from sawvial.classification.domain_classifier import DomainClassifier
from sawvial.knowledge.knowledge_builder import build_knowledge_unit, make_id, KnowledgeUnitInputs
from sawvial.qa.qa_generator import generate_qa
from sawvial.validation.validator import validate_knowledge_unit
from sawvial.dedup.deduplicator import (
    deduplicate_documents_with_report,
    deduplicate_knowledge_units_with_report,
    document_hash,
    file_sha256,
)
from sawvial.dataset.writer import write_dataset
from sawvial.dataset.quality import (
    dataset_integrity_report,
    dataset_summary,
    metadata_validation_report,
    validate_qa_records,
)
from sawvial.stats.stats import compute_statistics
from sawvial.embeddings.embedder import load_embedder, embed_texts
from sawvial.index.faiss_builder import build_index

log = logging.getLogger("sawvial.pipeline")


def collect_pdf_paths(input_dir: str) -> List[Path]:
    base = Path(input_dir)
    if not base.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    paths = sorted(base.rglob("*.pdf"))
    log.info(f"Found {len(paths)} PDF file(s) in '{input_dir}'")
    return paths


def _document_id(file_hash: str) -> str:
    return f"DOC_{file_hash}"


def process_document(pdf_path: Path, cfg: BuildConfig,
                      entity_extractor: ScientificEntityExtractor,
                      context_extractor: ContextExtractor,
                      importance_scorer: ImportanceScorer,
                      classifier: DomainClassifier,
                      raw_doc=None, meta_override: Dict[str, Any] | None = None,
                      initial_status: str | None = None) -> tuple:
    """Runs the full per-document pipeline (structure -> chunk ->
    extract -> classify -> knowledge unit -> QA -> validate) and
    returns (document_record, list_of_knowledge_units).

    raw_doc / meta_override let the online-research workflow feed already-fetched documents
    through the very same pipeline; initial_status (e.g. "pending_review") overrides the
    automatic validation status of every resulting unit.
    """
    raw_doc = raw_doc or load_pdf(pdf_path, ocr=cfg.ocr, ocr_language=cfg.ocr_language)
    meta = extract_metadata(raw_doc)
    meta.update({k: v for k, v in (meta_override or {}).items() if v not in (None, "", [])})
    pdf_hash = file_sha256(pdf_path) if Path(pdf_path).is_file() else None
    full_text = raw_doc.full_plain_text
    meta["pdf_sha256"] = pdf_hash
    meta["source_hash"] = document_hash(full_text)
    doc_id = meta.get("document_id") or (
        _document_id(pdf_hash) if pdf_hash else f"DOC_TEXT_{meta['source_hash']}"
    )
    meta["document_id"] = doc_id
    meta["extraction"] = raw_doc.extraction.to_dict()
    if raw_doc.extraction.status == "no_text":      # nothing to learn from; reported, not indexed
        return {"document_id": doc_id, "metadata": meta, "full_text": "", "n_candidate_chunks": 0}, []

    structured = build_structured_document(raw_doc)

    candidates: List[CandidateChunk] = build_candidate_chunks(structured, cfg.chunking)

    knowledge_units: List[Dict[str, Any]] = []
    for chunk in candidates:
        text = chunk.text
        concepts = entity_extractor.unique_concepts(text)
        classification = classifier.classify(text, section=chunk.section)
        importance = importance_scorer.score(text, chunk.section, concept_hits=len(concepts))
        context = context_extractor.as_knowledge_context(text)
        facts = [f.to_dict() for f in extract_structured_facts(text)]

        ku_inputs = KnowledgeUnitInputs(
            evidence=text,
            section=chunk.section,
            page=chunk.page,
            document_meta=meta,
            classification={
                "primary_domain": classification.primary_domain,
                "secondary_domains": classification.secondary_domains,
                "subdomains": classification.subdomains,
                "topics": classification.topics,
                "confidence": classification.confidence,
            },
            context=context,
            structured_facts=facts,
            concepts=concepts,
            importance_score=importance.total,
            chunk_type=chunk.chunk_type,
        )
        ku = build_knowledge_unit(ku_inputs, unit_id="PENDING")
        ku["quality"]["document_incomplete"] = raw_doc.extraction.incomplete
        flags = injection_flags(text)
        if flags:                                  # instruction-like text inside a document
            ku["quality"]["flags"] = ["possible_prompt_injection"]
            ku["quality"]["flag_detail"] = flags
        if initial_status:
            ku["quality"]["forced_status"] = initial_status

        if (importance.total >= cfg.extraction.review_importance_score
                and ku["classification"]["primary_domain"] and not initial_status):
            ku["qa"] = generate_qa(ku)

        knowledge_units.append(ku)

    document_record = {
        "document_id": doc_id,
        "metadata": meta,
        "full_text": full_text,
        "n_candidate_chunks": len(candidates),
    }
    return document_record, knowledge_units


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _existing_dataset_summary(output_dir: Path) -> Dict[str, Any]:
    units_path = output_dir / "knowledge_units.jsonl"
    if not units_path.is_file():
        return {"available": False}
    try:
        documents = _read_jsonl(output_dir / "documents.jsonl")
        units = _read_jsonl(units_path)
        qa_rows = _read_jsonl(output_dir / "qa.jsonl")
    except (OSError, json.JSONDecodeError) as exc:
        return {"available": False, "error": f"{exc.__class__.__name__}: {exc}"}
    return {"available": True, **dataset_summary(documents, units, qa_rows)}


def _promote_staged_dataset(staging_dir: Path, output_dir: Path) -> Path | None:
    backup_dir = None
    if output_dir.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir = output_dir.with_name(
            f"{output_dir.name}.backup-{stamp}-{uuid.uuid4().hex[:8]}"
        )
        output_dir.rename(backup_dir)
    try:
        staging_dir.rename(output_dir)
    except Exception:
        if backup_dir and backup_dir.exists() and not output_dir.exists():
            backup_dir.rename(output_dir)
        raise
    return backup_dir


def run_build(cfg: BuildConfig) -> Dict[str, Any]:
    """Build and validate in a sibling temporary directory before promoting the dataset."""
    output_dir = Path(cfg.output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    before_summary = _existing_dataset_summary(output_dir)
    staging_dir = Path(tempfile.mkdtemp(
        prefix=f".{output_dir.name}.building-", dir=str(output_dir.parent)
    ))
    try:
        staged_cfg = replace(cfg, output_dir=str(staging_dir))
        result = _run_build_to_directory(staged_cfg, before_summary)
        if not result:
            return result
        quality = result["reports"]["dataset_quality_report"]
        integrity = result["reports"]["dataset_integrity_report"]
        if not quality["passed"]:
            raise RuntimeError(
                "Staged dataset failed quality validation: "
                f"metadata_errors={result['reports']['metadata_validation_report']['error_count']}, "
                f"integrity_issues={integrity['issue_counts']}"
            )
        backup_dir = _promote_staged_dataset(staging_dir, output_dir)
        result["output_dir"] = str(output_dir)
        if backup_dir:
            result["backup_dir"] = str(backup_dir)
        log.info("Validated dataset promoted to %s", output_dir)
        return result
    except Exception as exc:
        if staging_dir.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            failed_dir = output_dir.with_name(
                f"{output_dir.name}.failed-{stamp}-{uuid.uuid4().hex[:8]}"
            )
            staging_dir.rename(failed_dir)
            log.error("Failed staged dataset retained for inspection at %s", failed_dir)
            raise RuntimeError(f"{exc}; staged output retained at {failed_dir}") from exc
        raise
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


def _run_build_to_directory(
    cfg: BuildConfig, before_summary: Dict[str, Any],
) -> Dict[str, Any]:
    entity_extractor = ScientificEntityExtractor(cfg.taxonomy)
    context_extractor = ContextExtractor(cfg.taxonomy)
    importance_scorer = ImportanceScorer(cfg.taxonomy)
    classifier = DomainClassifier(cfg.taxonomy, entity_extractor)

    pdf_paths = collect_pdf_paths(cfg.input_dir)
    if not pdf_paths:
        log.error("No PDFs found. Nothing to build.")
        return {}

    document_records: List[Dict[str, Any]] = []
    all_units: List[Dict[str, Any]] = []

    ingestion: List[Dict[str, Any]] = []
    for pdf_path in tqdm(pdf_paths, desc="Processing documents"):
        try:
            doc_record, units = process_document(
                pdf_path, cfg, entity_extractor, context_extractor, importance_scorer, classifier,
            )
            document_records.append(doc_record)
            all_units.extend(units)
            ex = doc_record["metadata"]["extraction"]
            ingestion.append({"file": str(pdf_path), "status": ex["status"], "units": len(units),
                              "warnings": ex["warnings"]})
        except (PDFLoadError, Exception) as e:       # recorded in ingestion_report.json
            log.warning(f"Skipped {pdf_path.name}: {e}")
            ingestion.append({"file": str(pdf_path), "status": "failed", "units": 0, "warnings": [str(e)]})

    document_records, document_dedup_report = deduplicate_documents_with_report(document_records)
    kept_doc_ids = {d["document_id"] for d in document_records}
    all_units = [u for u in all_units if u["source"]["document_id"] in kept_doc_ids]

    for i, unit in enumerate(all_units, start=1):
        unit["id"] = f"KU_CANDIDATE_{i:06d}"
    all_units, knowledge_dedup_report = deduplicate_knowledge_units_with_report(all_units)

    # Assign final sequential deterministic IDs after dedup so IDs are
    # stable for a given (deduplicated) build.
    final_ids = {}
    for i, ku in enumerate(all_units, start=1):
        final_ids[ku["id"]] = make_id(i)
        ku["id"] = final_ids[ku["id"]]
    for duplicate in knowledge_dedup_report["exact_duplicates"]:
        duplicate["duplicate_unit_id"] = final_ids.get(
            duplicate["duplicate_unit_id"], duplicate["duplicate_unit_id"]
        )
        duplicate["kept_unit_id"] = final_ids.get(
            duplicate["kept_unit_id"], duplicate["kept_unit_id"]
        )
    for candidate in knowledge_dedup_report["near_duplicate_candidates"]:
        candidate["unit_ids"] = [
            final_ids.get(unit_id, unit_id) for unit_id in candidate["unit_ids"]
        ]

    # Validate every unit; never silently drop — status is recorded.
    validation_log = []
    for ku in all_units:
        result = validate_knowledge_unit(ku, cfg.taxonomy, cfg.extraction)
        forced = ku["quality"].pop("forced_status", None)
        ku["quality"]["validation_status"] = forced or result.status
        validation_log.append({"id": ku["id"], "status": ku["quality"]["validation_status"],
                               "reasons": result.reasons})

    qa_rejected, qa_validation_report = validate_qa_records(all_units)
    duplicate_qa_report = qa_validation_report.pop("duplicate_candidates")
    accepted_qa = [
        {
            "id": qa["id"],
            "document_id": qa["document_id"],
            "knowledge_unit_id": qa["knowledge_unit_id"],
            "question": qa["question"],
            "answer": qa["answer"],
            "evidence_reference": qa["evidence_reference"],
        }
        for unit in all_units for qa in unit.get("qa", [])
    ]

    statuses = [v["status"] for v in validation_log]
    statistics = compute_statistics(document_records, all_units, statuses)
    statistics["qa_rejected"] = len(qa_rejected)
    statistics["duplicate_documents_removed"] = document_dedup_report["exact_duplicates_removed"]
    statistics["duplicate_knowledge_units_removed"] = knowledge_dedup_report["exact_duplicates_removed"]
    statistics["duplicate_qa_removed"] = duplicate_qa_report["exact_duplicates_removed"]
    validation_report = {
        "total_checked": len(validation_log),
        "status_counts": statistics["validation_status_distribution"],
        "details": validation_log,
    }

    # Documents don't need full_text persisted in the canonical dataset —
    # keep documents.jsonl lightweight (metadata + stats only).
    documents_out = [
        {"document_id": d["document_id"], **d["metadata"], "n_candidate_chunks": d["n_candidate_chunks"]}
        for d in document_records
    ]

    metadata_report = metadata_validation_report(documents_out, all_units)
    integrity_report = dataset_integrity_report(
        documents_out, all_units, accepted_qa, qa_rejected
    )
    after_summary = dataset_summary(documents_out, all_units, accepted_qa)
    quality_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": integrity_report["passed"] and metadata_report["error_count"] == 0,
        "source_pdf_count": len(pdf_paths),
        "processed_files": len(ingestion),
        "problem_files": sum(item["status"] not in ("ok", "duplicate") for item in ingestion),
        "document_count": len(documents_out),
        "knowledge_unit_count": len(all_units),
        "accepted_qa_count": len(accepted_qa),
        "rejected_qa_count": len(qa_rejected),
        "deduplication": {
            "documents_removed": document_dedup_report["exact_duplicates_removed"],
            "knowledge_units_removed": knowledge_dedup_report["exact_duplicates_removed"],
            "qa_removed": duplicate_qa_report["exact_duplicates_removed"],
            "document_metadata_candidates": len(document_dedup_report["metadata_candidates"]),
            "knowledge_unit_review_candidates": knowledge_dedup_report["near_duplicate_candidate_count"],
            "qa_review_candidates": duplicate_qa_report["near_duplicate_candidate_count"],
        },
        "metadata_validation_errors": metadata_report["error_count"],
        "integrity": integrity_report,
        "before_after": {
            "before": before_summary,
            "after": after_summary,
        },
    }

    build_metadata = cfg.build_metadata()
    build_metadata.update({
        "dataset_version": "2.1",
        "source_pdf_count": len(pdf_paths),
        "processed_document_count": len(documents_out),
        "deduplication_statistics": quality_report["deduplication"],
        "validation_statistics": {
            "knowledge_units": validation_report["status_counts"],
            "qa_accepted": len(accepted_qa),
            "qa_rejected": len(qa_rejected),
        },
    })
    reports = {
        "dataset_quality_report": quality_report,
        "duplicate_documents_report": document_dedup_report,
        "duplicate_knowledge_units_report": knowledge_dedup_report,
        "duplicate_qa_report": duplicate_qa_report,
        "metadata_validation_report": metadata_report,
        "qa_validation_report": qa_validation_report,
        "dataset_integrity_report": integrity_report,
        "qa_rejected": qa_rejected,
        "qa_audit": {
            "generated_at": qa_validation_report["generated_at"],
            "qa_pairs_total": qa_validation_report["total_processed"],
            "qa_pairs_accepted": qa_validation_report["accepted"],
            "qa_pairs_rejected": qa_validation_report["rejected"],
            "issue_counts": qa_validation_report["issue_counts"],
            "exact_duplicates_removed": duplicate_qa_report["exact_duplicates_removed"],
            "near_duplicate_candidates": duplicate_qa_report["near_duplicate_candidate_count"],
            "note": "Accepted QA answers are extractive evidence sentences; automated checks are not expert scientific verification.",
        },
    }
    write_dataset(
        output_dir=cfg.output_dir,
        documents=documents_out,
        knowledge_units=all_units,
        validation_report=validation_report,
        statistics=statistics,
        build_metadata=build_metadata,
        taxonomy_path=str(cfg.taxonomy.path),
        reports=reports,
    )

    problems = [i for i in ingestion if i["status"] != "ok"]
    ingestion_data = {
        "n_files": len(ingestion),
        "n_problem_files": len(problems),
        "n_duplicate_files": document_dedup_report["exact_duplicates_removed"],
        "files": ingestion,
    }
    ingestion_path = Path(cfg.output_dir) / "ingestion_report.json"
    ingestion_tmp = ingestion_path.with_suffix(".json.tmp")
    ingestion_tmp.write_text(json.dumps(ingestion_data, indent=2), encoding="utf-8")
    os.replace(ingestion_tmp, ingestion_path)
    for i in problems:
        log.warning("INGESTION %s: %s -> %s", i["status"].upper(), i["file"], "; ".join(i["warnings"]) or "-")
    log.info(f"Canonical dataset written to {cfg.output_dir}")
    log.info(f"Documents: {len(documents_out)} | Knowledge units: {len(all_units)} | "
             f"QA pairs: {statistics['total_qa_pairs']}")

    return {
        "documents": documents_out,
        "knowledge_units": all_units,
        "statistics": statistics,
        "validation_report": validation_report,
        "reports": reports,
    }


def run_embed_and_index(cfg: BuildConfig, knowledge_units: List[Dict[str, Any]] = None) -> Dict[str, Any]:
    """(Re)builds the retrieval index from the canonical dataset. Always a DERIVED step.

    Only answerable records are indexed (see sawvial/eligibility.py). The new index replaces
    the old one atomically; on any failure the previous working index stays in place.
    """
    import json

    dataset_file = Path(cfg.output_dir) / "knowledge_units.jsonl"
    if knowledge_units is None:
        with open(dataset_file, encoding="utf-8") as f:
            knowledge_units = [json.loads(line) for line in f if line.strip()]
    dense = None
    if not cfg.embedding.offline:
        embedder = load_embedder(cfg.embedding.model_name, False)
        dense = embedder if hasattr(embedder, "model_name") else None   # TF-IDF fallback -> lexical only
        if dense is None:
            log.warning("Dense model unavailable; building a lexical-only index")
    return build_index(knowledge_units, cfg.index_dir, dataset_file=dataset_file, dense_embedder=dense)


def run_add_pdfs(cfg: BuildConfig, pdf_paths: List[Path]) -> Dict[str, Any]:
    """Incrementally add PDFs to an existing dataset (no full rebuild, existing IDs unchanged)."""
    from sawvial.dataset.writer import merge_into_dataset

    entity_extractor = ScientificEntityExtractor(cfg.taxonomy)
    context_extractor = ContextExtractor(cfg.taxonomy)
    importance_scorer = ImportanceScorer(cfg.taxonomy)
    classifier = DomainClassifier(cfg.taxonomy, entity_extractor)
    docs, units, report = [], [], []
    for path in pdf_paths:
        try:
            doc, new_units = process_document(Path(path), cfg, entity_extractor, context_extractor,
                                              importance_scorer, classifier)
        except Exception as exc:
            report.append({"file": str(path), "status": "failed", "reason": str(exc)})
            log.warning("Could not ingest %s: %s", path, exc)
            continue
        ex = doc["metadata"]["extraction"]
        if ex["status"] == "no_text":
            report.append({"file": str(path), "status": "no_text", "reason": "; ".join(ex["warnings"])})
            continue
        docs.append(doc)
        units.extend(new_units)
        report.append({"file": str(path), "status": ex["status"], "units": len(new_units),
                       "warnings": ex["warnings"]})
    result = merge_into_dataset(cfg.output_dir, docs, units, cfg.taxonomy, cfg.extraction)
    result["files"] = report
    return result
