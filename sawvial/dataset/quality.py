"""Metadata, provenance, QA, and dataset-integrity reports."""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List


_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
_PATH_LIKE_TITLE_RE = re.compile(
    r"(?:^[A-Za-z]:[\\/]|^[/\\]|\.pdf$|\.lnk$|google.?drive|shortcut)",
    re.IGNORECASE,
)


def _issue(issues: List[Dict[str, Any]], record_type: str, record_id: Any,
           code: str, severity: str = "warning", detail: Any = None) -> None:
    row = {"record_type": record_type, "record_id": record_id,
           "code": code, "severity": severity}
    if detail is not None:
        row["detail"] = detail
    issues.append(row)


def metadata_validation_report(
    documents: List[Dict[str, Any]], units: List[Dict[str, Any]],
) -> Dict[str, Any]:
    issues: List[Dict[str, Any]] = []
    document_ids = [doc.get("document_id") for doc in documents]
    unit_ids = [unit.get("id") for unit in units]
    counts = Counter(document_ids)
    for doc in documents:
        doc_id = doc.get("document_id")
        if not doc_id:
            _issue(issues, "document", doc_id, "missing_document_id", "error")
        if counts.get(doc_id, 0) > 1:
            _issue(issues, "document", doc_id, "duplicate_document_id", "error")
        title = doc.get("title")
        if not isinstance(title, str) or not title.strip():
            _issue(issues, "document", doc_id, "missing_title")
        elif _PATH_LIKE_TITLE_RE.search(title.strip()):
            _issue(issues, "document", doc_id, "title_looks_like_path", "error", title)
        authors = doc.get("authors")
        if not isinstance(authors, list) or not any(
            isinstance(author, str) and author.strip() for author in authors
        ):
            _issue(issues, "document", doc_id, "missing_authors")
        year = doc.get("year")
        if not isinstance(year, int) or not 1500 <= year <= datetime.now(timezone.utc).year + 1:
            _issue(issues, "document", doc_id, "missing_or_invalid_year", detail=year)
        doi = doc.get("doi")
        if doi and not _DOI_RE.fullmatch(str(doi).strip()):
            _issue(issues, "document", doc_id, "invalid_doi", "error", doi)
        elif not doi:
            _issue(issues, "document", doc_id, "missing_doi")
        source_path = doc.get("source_path")
        if source_path:
            path = Path(str(source_path))
            if path.suffix.casefold() in {".lnk", ".gshortcut"} or "shortcut" in path.name.casefold():
                _issue(issues, "document", doc_id, "shortcut_source_path", "error", source_path)
            elif path.suffix.casefold() != ".pdf" or not path.is_file():
                _issue(issues, "document", doc_id, "invalid_source_path", "error", source_path)
        elif doc.get("document_type") == "research_paper":
            _issue(issues, "document", doc_id, "missing_source_path")
        file_hash = doc.get("pdf_sha256") or doc.get("file_sha256")
        if file_hash and not re.fullmatch(r"[a-f0-9]{64}", str(file_hash), re.IGNORECASE):
            _issue(issues, "document", doc_id, "invalid_pdf_sha256", "error", file_hash)

    unit_id_counts = Counter(unit_ids)
    document_id_set = {value for value in document_ids if value}
    for unit in units:
        unit_id = unit.get("id")
        source = unit.get("source") or {}
        provenance = unit.get("provenance") or {}
        evidence = (unit.get("knowledge") or {}).get("evidence")
        if not unit_id:
            _issue(issues, "knowledge_unit", unit_id, "missing_knowledge_unit_id", "error")
        if unit_id_counts.get(unit_id, 0) > 1:
            _issue(issues, "knowledge_unit", unit_id, "duplicate_knowledge_unit_id", "error")
        doc_id = source.get("document_id") or provenance.get("document_id")
        if not doc_id or doc_id not in document_id_set:
            _issue(issues, "knowledge_unit", unit_id, "broken_document_reference", "error", doc_id)
        if source.get("document_id") != provenance.get("document_id"):
            _issue(issues, "knowledge_unit", unit_id, "document_provenance_mismatch", "error")
        page = provenance.get("page", source.get("page"))
        if not isinstance(page, int) or page < 1:
            _issue(issues, "knowledge_unit", unit_id, "missing_or_invalid_page")
        if not isinstance(evidence, str) or len(evidence.strip()) < 20:
            _issue(issues, "knowledge_unit", unit_id, "missing_or_invalid_evidence", "error")
        if source.get("title") and _PATH_LIKE_TITLE_RE.search(str(source["title"]).strip()):
            _issue(issues, "knowledge_unit", unit_id, "title_looks_like_path", "error",
                   source.get("title"))
        for field in ("title", "authors", "year", "doi"):
            value = source.get(field)
            if value in (None, "", []):
                _issue(issues, "knowledge_unit", unit_id, f"missing_source_{field}")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "documents_checked": len(documents),
        "knowledge_units_checked": len(units),
        "issue_counts": dict(Counter(issue["code"] for issue in issues)),
        "error_count": sum(issue["severity"] == "error" for issue in issues),
        "warning_count": sum(issue["severity"] == "warning" for issue in issues),
        "issues": issues,
    }


def dataset_integrity_report(
    documents: List[Dict[str, Any]], units: List[Dict[str, Any]],
    qa_rows: Iterable[Dict[str, Any]], rejected_qa_rows: Iterable[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    qa_rows, rejected_qa_rows = list(qa_rows), list(rejected_qa_rows)
    doc_ids = [doc.get("document_id") for doc in documents]
    unit_ids = [unit.get("id") for unit in units]
    unit_by_id = {unit.get("id"): unit for unit in units}
    issues: List[Dict[str, Any]] = []
    for value, label in ((doc_ids, "document_id"), (unit_ids, "knowledge_unit_id")):
        if None in value or "" in value:
            _issue(issues, "dataset", label, f"missing_{label}", "error")
        duplicates = [key for key, count in Counter(value).items() if count > 1]
        for duplicate in duplicates:
            _issue(issues, "dataset", duplicate, f"duplicate_{label}", "error")
    known_docs = {value for value in doc_ids if value}
    for unit in units:
        unit_id = unit.get("id")
        source_doc = (unit.get("source") or {}).get("document_id")
        provenance_doc = (unit.get("provenance") or {}).get("document_id")
        if source_doc not in known_docs or source_doc != provenance_doc:
            _issue(issues, "knowledge_unit", unit_id, "invalid_document_reference", "error")

    qa_ids = [row.get("id") for row in qa_rows]
    if any(not qa_id for qa_id in qa_ids):
        _issue(issues, "qa", None, "missing_qa_id", "error")
    for duplicate in (key for key, count in Counter(qa_ids).items() if key and count > 1):
        _issue(issues, "qa", duplicate, "duplicate_qa_id", "error")
    for row in qa_rows:
        qa_id = row.get("id")
        unit = unit_by_id.get(row.get("knowledge_unit_id"))
        if unit is None:
            _issue(issues, "qa", qa_id, "broken_knowledge_unit_reference", "error")
            continue
        if row.get("document_id") != (unit.get("source") or {}).get("document_id"):
            _issue(issues, "qa", qa_id, "document_reference_mismatch", "error")
        evidence = (unit.get("knowledge") or {}).get("evidence") or ""
        answer = (row.get("answer") or "").strip()
        if not answer or answer not in evidence:
            _issue(issues, "qa", qa_id, "answer_not_verbatim_evidence", "error")
        if not (row.get("question") or "").strip():
            _issue(issues, "qa", qa_id, "empty_question", "error")
        reference = row.get("evidence_reference") or {}
        if reference.get("evidence_hash") != (unit.get("provenance") or {}).get("evidence_hash"):
            _issue(issues, "qa", qa_id, "invalid_evidence_reference", "error")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": not any(issue["severity"] == "error" for issue in issues),
        "documents": len(documents),
        "knowledge_units": len(units),
        "accepted_qa": len(qa_rows),
        "rejected_qa": len(rejected_qa_rows),
        "issue_counts": dict(Counter(issue["code"] for issue in issues)),
        "issues": issues,
    }


def dataset_summary(
    documents: List[Dict[str, Any]], units: List[Dict[str, Any]],
    qa_rows: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    qa_rows = list(qa_rows)
    normalized_questions = [
        re.sub(r"[^a-z0-9]+", " ", str(row.get("question") or "").casefold()).strip()
        for row in qa_rows
    ]
    return {
        "documents": len(documents),
        "knowledge_units": len(units),
        "qa_pairs": len(qa_rows),
        "duplicate_document_ids": len(documents) - len({
            doc.get("document_id") for doc in documents
        }),
        "duplicate_knowledge_unit_ids": len(units) - len({
            unit.get("id") for unit in units
        }),
        "repeated_normalized_questions": len(normalized_questions) - len(set(normalized_questions)),
    }


def _qa_id(unit: Dict[str, Any], qa: Dict[str, Any]) -> str:
    source = unit.get("source") or {}
    provenance = unit.get("provenance") or {}
    identity = "\n".join((
        str(source.get("document_id") or provenance.get("document_id") or ""),
        str(provenance.get("evidence_hash") or ""),
        re.sub(r"\s+", " ", str(qa.get("question") or "").casefold()).strip(),
        re.sub(r"\s+", " ", str(qa.get("answer") or "").casefold()).strip(),
    ))
    return "QA_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _qa_evidence_reference(unit: Dict[str, Any]) -> Dict[str, Any]:
    source = unit.get("source") or {}
    provenance = unit.get("provenance") or {}
    return {
        "document_id": source.get("document_id"),
        "knowledge_unit_id": unit.get("id"),
        "page": provenance.get("page", source.get("page")),
        "section": provenance.get("section", source.get("section")),
        "evidence_hash": provenance.get("evidence_hash"),
    }


def validate_qa_records(
    units: List[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Keep accepted extractive QA on its evidence unit and report every rejection."""
    from sawvial.dedup.deduplicator import deduplicate_qa_with_report
    from sawvial.validation.qa_checks import is_hard, qa_issues

    rejected: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []
    processed = 0
    for unit in units:
        source = unit.get("source") or {}
        accepted = []
        for qa in unit.get("qa", []):
            processed += 1
            qa["id"] = _qa_id(unit, qa)
            issues = qa_issues(unit, qa)
            decision = "rejected" if is_hard(issues) else "accepted"
            row = {
                "id": qa["id"],
                "knowledge_unit_id": unit.get("id"),
                "document_id": source.get("document_id"),
                "question": qa.get("question"),
                "answer": qa.get("answer"),
                "evidence_reference": _qa_evidence_reference(unit),
                "source_metadata": {
                    key: source.get(key)
                    for key in ("title", "authors", "year", "journal", "doi", "url")
                },
                "issues": issues,
                "decision": decision,
                "validation_status": decision,
            }
            details.append(row)
            if decision == "rejected":
                rejected.append(row)
            else:
                accepted.append(qa)
        unit["qa"] = accepted

    dedup_report = deduplicate_qa_with_report(units)
    for duplicate in dedup_report["exact_duplicates"]:
        rejected_row = next(
            (row for row in details
             if row.get("knowledge_unit_id") == duplicate.get("duplicate_unit_id")
             and row.get("question") == duplicate.get("question")
             and row.get("answer") == duplicate.get("answer")
             and row.get("decision") == "accepted"),
            None,
        )
        if rejected_row is None:
            unit = next(unit for unit in units if unit.get("id") == duplicate.get("duplicate_unit_id"))
            rejected_row = {
                "id": _qa_id(unit, {"question": duplicate.get("question")}),
                "knowledge_unit_id": duplicate.get("duplicate_unit_id"),
                "document_id": duplicate.get("document_id"),
                "question": duplicate.get("question"),
                "answer": duplicate.get("answer"),
                "evidence_reference": _qa_evidence_reference(unit),
                "source_metadata": {
                    key: (unit.get("source") or {}).get(key)
                    for key in ("title", "authors", "year", "journal", "doi", "url")
                },
                "issues": [],
            }
            details.append(rejected_row)
        rejected_row["issues"].append("exact_duplicate_same_evidence")
        rejected_row["decision"] = "rejected"
        rejected_row["validation_status"] = "rejected"
        rejected_row["duplicate_of"] = duplicate.get("kept_unit_id")
        rejected.append(rejected_row)

    for unit in units:
        source = unit.get("source") or {}
        provenance = unit.get("provenance") or {}
        for qa in unit.get("qa", []):
            qa["id"] = _qa_id(unit, qa)
            qa["document_id"] = source.get("document_id")
            qa["knowledge_unit_id"] = unit.get("id")
            qa["evidence_reference"] = _qa_evidence_reference(unit)
            qa["source_metadata"] = {
                key: source.get(key) for key in ("title", "authors", "year", "journal", "doi", "url")
            }
            qa["validation_status"] = "accepted"

    return rejected, {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_processed": processed,
        "accepted": sum(len(unit.get("qa", [])) for unit in units),
        "rejected": len(rejected),
        "issue_counts": dict(Counter(
            issue for row in details for issue in row.get("issues", [])
        )),
        "details": details,
        "duplicate_candidates": dedup_report,
    }
