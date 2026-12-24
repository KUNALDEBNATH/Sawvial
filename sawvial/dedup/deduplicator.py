"""
sawvial.dedup.deduplicator
=============================
Document-level and knowledge-unit-level deduplication, replacing the
old "hash of first 2000 chars" approach (fragile: two different
papers sharing a common boilerplate abstract intro would collide;
two versions of the same paper with a different cover page would not).

Document dedup key (any match => duplicate):
    - DOI (if present)
    - normalized (title, first-author) pair
    - full-document content hash (normalized whitespace/case)

Knowledge-unit near-duplicate detection:
    - exact evidence_hash match -> duplicate
    - high Jaccard similarity (word shingles) on evidence text AND same
      primary_domain -> near-duplicate (kept only if genuinely
      different numbers/conditions are present, since two units citing
      different treatments must not be merged away)
"""
from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", str(text or "").lower()).strip()


def document_hash(full_text: str) -> str:
    normalized = _normalize(full_text)
    normalized = re.sub(r"\s+", " ", normalized)
    return hashlib.sha256(normalized.encode()).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def document_dedup_key(meta: Dict[str, Any], full_text: str) -> Tuple[str, str]:
    """Return an exact identity key and its provenance.

    Bibliographic fields are deliberately not identity keys: the same DOI or title can
    describe corrected editions, conference and journal versions, or distinct experiments.
    """
    file_hash = meta.get("pdf_sha256") or meta.get("file_sha256")
    if file_hash:
        return f"pdf_sha256:{file_hash.lower()}", "pdf_sha256"
    document_id = meta.get("document_id")
    if document_id:
        return f"document_id:{document_id}", "document_id"
    title_key = _normalize(meta.get("title", ""))
    first_author = _normalize(meta.get("authors", [""])[0]) if meta.get("authors") else ""
    if title_key and first_author:
        return f"candidate:title_author:{title_key}|{first_author}", "title_author_candidate"
    if title_key:
        return f"candidate:title:{title_key}", "title_candidate"
    return f"unidentified:{document_id or 'unknown'}", "unidentified"


def _document_metadata_candidates(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates = []
    for left, right in combinations(records, 2):
        a, b = left.get("metadata", {}), right.get("metadata", {})
        doi_a = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(a.get("doi") or "").strip(), flags=re.I)
        doi_b = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(b.get("doi") or "").strip(), flags=re.I)
        same_doi = bool(doi_a and doi_b and doi_a.casefold() == doi_b.casefold())
        title_a, title_b = _normalize(a.get("title", "")), _normalize(b.get("title", ""))
        same_title = bool(title_a and title_a == title_b)
        authors_a = a.get("authors") or []
        authors_b = b.get("authors") or []
        same_author = bool(
            authors_a and authors_b and _normalize(authors_a[0]) == _normalize(authors_b[0])
        )
        same_year = bool(a.get("year") and b.get("year") and a["year"] == b["year"])
        similar_title = bool(
            title_a and title_b and SequenceMatcher(None, title_a, title_b).ratio() >= 0.92
        )
        if same_doi or same_title or (similar_title and (same_author or same_year)):
            reasons = []
            if same_doi:
                reasons.append("same_doi")
            if same_title:
                reasons.append("same_normalized_title")
            elif similar_title:
                reasons.append("similar_normalized_title")
            if same_author:
                reasons.append("same_first_author")
            if same_year:
                reasons.append("same_year")
            candidates.append({
                "document_ids": [a.get("document_id"), b.get("document_id")],
                "source_paths": [a.get("source_path"), b.get("source_path")],
                "reasons": reasons,
                "decision": "review_only",
            })
    return candidates


def deduplicate_documents_with_report(
    records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Remove only byte-identical PDFs; retain metadata matches for human review."""
    seen_hashes: Dict[str, Dict[str, Any]] = {}
    unique = []
    exact_duplicates = []
    for record in records:
        metadata = record.get("metadata", {})
        file_hash = metadata.get("pdf_sha256") or metadata.get("file_sha256")
        if file_hash and file_hash in seen_hashes:
            exact_duplicates.append({
                "duplicate_document_id": metadata.get("document_id"),
                "duplicate_source_path": metadata.get("source_path"),
                "kept_document_id": seen_hashes[file_hash].get("document_id"),
                "kept_source_path": seen_hashes[file_hash].get("source_path"),
                "pdf_sha256": file_hash,
                "reason": "identical_source_pdf_sha256",
                "decision": "removed",
            })
            continue
        if file_hash:
            seen_hashes[file_hash] = {
                "document_id": metadata.get("document_id"),
                "source_path": metadata.get("source_path"),
            }
        unique.append(record)

    report = {
        "input_documents": len(records),
        "kept_documents": len(unique),
        "exact_duplicates_removed": len(exact_duplicates),
        "exact_duplicates": exact_duplicates,
        "metadata_candidates": _document_metadata_candidates(unique),
        "metadata_candidate_policy": "flagged for review; never automatically removed",
    }
    return unique, report


def deduplicate_documents(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Backward-compatible exact-file deduplication wrapper."""
    return deduplicate_documents_with_report(records)[0]


def _shingles(text: str, k: int = 5) -> Set[str]:
    words = _normalize(text).split()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _semantic_shingles(text: str, k: int = 5) -> Set[str]:
    """Ignore numeric value differences for candidate detection, never for duplicate removal."""
    without_values = re.sub(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*(?!\w)", "number", text or "")
    return _shingles(without_values, k)


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")


def _numeric_fingerprint(evidence: str) -> frozenset:
    """Numbers mentioned in the evidence (commas stripped), used to tell apart two passages
    that read almost the same but report different values, ranges or conditions (e.g. two
    fertilizer-dose trials written with near-identical wording but different kg/ha figures)."""
    return frozenset(n.replace(",", "") for n in _NUMBER.findall(evidence or ""))


def _crop_fingerprint(unit: Dict[str, Any]) -> frozenset:
    crops = (unit.get("context") or {}).get("crop") or []
    return frozenset(str(c).strip().lower() for c in crops if isinstance(c, str) and c.strip())


def deduplicate_knowledge_units_with_report(
    units: List[Dict[str, Any]], similarity_threshold: float = 0.85,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Remove repeated evidence only within one source document; report, never drop, near matches."""
    seen_evidence: Dict[Tuple[str, str], Dict[str, Any]] = {}
    kept: List[Dict[str, Any]] = []
    fingerprints_by_domain_shingle: Dict[
        Tuple[str, str], List[Tuple[Dict[str, Any], Set[str], frozenset, frozenset]]
    ] = {}
    exact_duplicates = []
    near_candidates = []
    reported_pairs = set()

    for unit in units:
        provenance = unit.get("provenance", {})
        document_id = provenance.get("document_id") or unit.get("source", {}).get("document_id")
        ev_hash = provenance.get("evidence_hash")
        identity = (str(document_id or ""), str(ev_hash or ""))
        if ev_hash and identity in seen_evidence:
            previous = seen_evidence[identity]
            exact_duplicates.append({
                "duplicate_unit_id": unit.get("id"),
                "kept_unit_id": previous.get("id"),
                "document_id": document_id,
                "evidence_hash": ev_hash,
                "reason": "identical_evidence_within_same_document",
                "decision": "removed",
            })
            continue
        evidence = unit.get("knowledge", {}).get("evidence", "")
        domain = unit.get("classification", {}).get("primary_domain")
        shingles = _semantic_shingles(evidence)
        numbers = _numeric_fingerprint(evidence)
        crops = _crop_fingerprint(unit)
        candidates = {}
        for shingle in shingles:
            for other, other_shingles, other_numbers, other_crops in fingerprints_by_domain_shingle.get(
                (str(domain or ""), shingle), []
            ):
                candidates[str(other.get("id"))] = (
                    other, other_shingles, other_numbers, other_crops
                )
        for other, other_shingles, other_numbers, other_crops in candidates.values():
            similarity = _jaccard(shingles, other_shingles)
            pair = tuple(sorted((str(other.get("id")), str(unit.get("id")))))
            if similarity >= similarity_threshold and pair not in reported_pairs:
                other_doc = (other.get("provenance", {}).get("document_id")
                             or other.get("source", {}).get("document_id"))
                reason = (
                    "identical_evidence_across_distinct_documents"
                    if ev_hash and ev_hash == other.get("provenance", {}).get("evidence_hash")
                    and other_doc != document_id
                    else "similar_evidence_is_not_sufficient_to_merge_scientific_findings"
                    if other_doc == document_id
                    else "similar_evidence_across_documents_requires_review"
                )
                near_candidates.append({
                    "unit_ids": [other.get("id"), unit.get("id")],
                    "document_ids": [other_doc, document_id],
                    "similarity": round(similarity, 4),
                    "same_numeric_fingerprint": numbers == other_numbers,
                    "same_crop_fingerprint": crops == other_crops,
                    "decision": "retained_for_review",
                    "reason": reason,
                })
                reported_pairs.add(pair)
        if ev_hash:
            seen_evidence[identity] = unit
        for shingle in shingles:
            fingerprints_by_domain_shingle.setdefault(
                (str(domain or ""), shingle), []
            ).append((unit, shingles, numbers, crops))
        kept.append(unit)

    return kept, {
        "input_units": len(units),
        "kept_units": len(kept),
        "exact_duplicates_removed": len(exact_duplicates),
        "exact_duplicates": exact_duplicates,
        "near_duplicate_candidates": near_candidates,
        "near_duplicate_candidate_count": len(near_candidates),
        "near_duplicate_policy": "kept; candidates require human review",
    }


def deduplicate_knowledge_units(
    units: List[Dict[str, Any]], similarity_threshold: float = 0.85,
) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper; uncertain semantic matches are retained."""
    return deduplicate_knowledge_units_with_report(units, similarity_threshold)[0]


def deduplicate_qa_with_report(
    units: List[Dict[str, Any]], similarity_threshold: float = 0.8,
) -> Dict[str, Any]:
    """Drop exact repeated QA only for the same evidence; retain all other candidates."""
    question_stop_words = {
        "what", "which", "how", "did", "does", "do", "the", "a", "an", "of", "for",
        "in", "on", "at", "under", "during", "with", "by", "was", "were", "is", "are",
        "study", "source", "report", "reported", "result", "results", "finding", "findings",
        "effect", "effects", "regarding", "about", "observed", "found", "number",
    }
    seen_exact: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    seen_questions: List[Dict[str, Any]] = []
    question_index: Dict[str, List[int]] = {}
    exact_question_index: Dict[str, List[int]] = {}
    exact_duplicates = []
    candidates = []
    total = 0

    for unit in units:
        source = unit.get("source", {})
        provenance = unit.get("provenance", {})
        document_id = source.get("document_id") or provenance.get("document_id")
        evidence_hash = provenance.get("evidence_hash") or ""
        kept_qa = []
        for qa in unit.get("qa", []):
            total += 1
            question = _normalize(qa.get("question", ""))
            answer = _normalize(qa.get("answer", ""))
            key = (str(document_id or ""), str(evidence_hash), question, answer)
            if key in seen_exact:
                previous = seen_exact[key]
                exact_duplicates.append({
                    "duplicate_unit_id": unit.get("id"),
                    "kept_unit_id": previous.get("unit_id"),
                    "document_id": document_id,
                    "question": qa.get("question"),
                    "answer": qa.get("answer"),
                    "reason": "same_normalized_question_answer_and_evidence",
                    "decision": "removed",
                })
                continue

            tokens = frozenset(
                re.sub(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*(?!\w)", "number", question).split()
            ) - question_stop_words
            candidate_indices = {
                index for token in tokens for index in question_index.get(token, [])
            }
            candidate_indices.update(exact_question_index.get(question, []))
            for index in sorted(candidate_indices):
                previous = seen_questions[index]
                similarity = _jaccard(tokens, previous["tokens"])
                same_question = question == previous["question"]
                same_answer = answer == previous["answer"]
                if same_question or similarity >= similarity_threshold:
                    same_evidence = (
                        document_id == previous["document_id"]
                        and evidence_hash == previous["evidence_hash"]
                    )
                    candidates.append({
                        "unit_ids": [previous["unit_id"], unit.get("id")],
                        "document_ids": [previous["document_id"], document_id],
                        "questions": [previous["raw_question"], qa.get("question")],
                        "similarity": round(similarity, 4),
                        "same_evidence": same_evidence,
                        "same_normalized_answer": same_answer,
                        "decision": "retained_for_review",
                        "reason": "similar_questions_may_refer_to_distinct_scientific_findings",
                    })

            if evidence_hash:
                seen_exact[key] = {"unit_id": unit.get("id")}
            seen_questions.append({
                "unit_id": unit.get("id"),
                "document_id": document_id,
                "evidence_hash": evidence_hash,
                "question": question,
                "tokens": tokens,
                "answer": answer,
                "raw_question": qa.get("question"),
            })
            question_index_entry = len(seen_questions) - 1
            exact_question_index.setdefault(question, []).append(question_index_entry)
            for token in tokens:
                question_index.setdefault(token, []).append(question_index_entry)
            kept_qa.append(qa)
        unit["qa"] = kept_qa

    return {
        "input_qa_pairs": total,
        "kept_qa_pairs": sum(len(unit.get("qa", [])) for unit in units),
        "exact_duplicates_removed": len(exact_duplicates),
        "exact_duplicates": exact_duplicates,
        "near_duplicate_candidates": candidates,
        "near_duplicate_candidate_count": len(candidates),
        "near_duplicate_policy": "only same-evidence exact duplicates are removed; all other candidates are retained",
    }
