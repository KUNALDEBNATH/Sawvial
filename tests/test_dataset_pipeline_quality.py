import hashlib
import json
import shutil
from pathlib import Path

from sawvial.config import BuildConfig, ChunkingConfig, EmbeddingConfig, ExtractionConfig, Taxonomy
from sawvial.dataset.quality import metadata_validation_report, validate_qa_records
from sawvial.dedup.deduplicator import (
    deduplicate_documents_with_report,
    deduplicate_knowledge_units_with_report,
)
from sawvial.extraction.numeric import extract_structured_facts
from sawvial.knowledge.knowledge_builder import _extract_limitations
from sawvial.qa.qa_generator import generate_qa
from sawvial.validation.qa_checks import is_hard, qa_issues
from tests.conftest import make_text_pdf, make_unit


ROOT = Path(__file__).resolve().parent.parent


def _document(document_id, pdf_hash, title="Irrigation study", path="paper.pdf"):
    return {
        "document_id": document_id,
        "metadata": {
            "document_id": document_id,
            "pdf_sha256": pdf_hash,
            "title": title,
            "authors": ["A. Rao"],
            "year": 2022,
            "doi": None,
            "source_path": path,
            "document_type": "research_paper",
        },
        "full_text": "identical extracted text",
    }


def _unit(uid, doc_id, evidence):
    unit = make_unit(uid, evidence, ["groundnut"], doc=doc_id)
    unit["source"]["document_id"] = doc_id
    unit["provenance"]["document_id"] = doc_id
    unit["provenance"]["evidence_hash"] = hashlib.sha256(evidence.encode()).hexdigest()
    return unit


def test_document_dedup_removes_identical_pdfs_but_only_flags_metadata_matches():
    same = _document("doc-a", "a" * 64, path="one.pdf")
    exact_copy = _document("doc-b", "a" * 64, path="copy.pdf")
    same_title_other_pdf = _document("doc-c", "c" * 64, path="new-edition.pdf")

    kept, report = deduplicate_documents_with_report([same, exact_copy, same_title_other_pdf])

    assert [row["document_id"] for row in kept] == ["doc-a", "doc-c"]
    assert report["exact_duplicates_removed"] == 1
    assert report["exact_duplicates"][0]["reason"] == "identical_source_pdf_sha256"
    assert report["metadata_candidates"][0]["decision"] == "review_only"


def test_knowledge_dedup_preserves_distinct_findings_and_reports_near_matches():
    evidence = "Drip irrigation increased groundnut yield by 18 percent in the summer season."
    close_result = "Drip irrigation increased groundnut yield by 24 percent in the summer season."
    rows = [
        _unit("SWM_1", "doc-a", evidence),
        _unit("SWM_2", "doc-a", evidence),
        _unit("SWM_3", "doc-a", close_result),
        _unit("SWM_4", "doc-b", evidence),
    ]

    kept, report = deduplicate_knowledge_units_with_report(rows)

    assert [row["id"] for row in kept] == ["SWM_1", "SWM_3", "SWM_4"]
    assert report["exact_duplicates_removed"] == 1
    assert any("SWM_1" in candidate["unit_ids"] and "SWM_3" in candidate["unit_ids"]
               for candidate in report["near_duplicate_candidates"])
    assert any(candidate["reason"] == "identical_evidence_across_distinct_documents"
               for candidate in report["near_duplicate_candidates"])


def test_qa_generation_and_validation_require_a_supported_evidence_anchor():
    evidence = "Drip irrigation increased pod yield of groundnut by 18% over flood irrigation in summer."
    unit = _unit("SWM_1", "doc-a", evidence)
    unit["classification"]["topics"] = ["groundnut_yield"]
    unit["structured_facts"] = [{
        "fact_type": "effect",
        "parameter": "Drip irrigation",
        "effect": "increase",
        "magnitude": 18,
        "unit": "%",
        "raw_text": "Drip irrigation increased pod yield of groundnut by 18%",
    }]

    generated = generate_qa(unit)
    assert generated
    assert all(qa["answer"] in evidence for qa in generated)
    assert all(qa["evidence_anchor"].casefold() in qa["question"].casefold()
               for qa in generated)
    assert all(not is_hard(qa_issues(unit, qa)) for qa in generated)

    unit["qa"] = generated + [{
        "question": "What effect did electrical conductivity have?",
        "answer": evidence,
        "question_type": "factual",
        "evidence_anchor": "electrical conductivity",
    }]
    rejected, report = validate_qa_records([unit])
    assert report["accepted"] >= 1
    assert any("question_not_grounded" in row["issues"] for row in rejected)
    accepted = unit["qa"]
    assert all(qa["document_id"] == "doc-a" for qa in accepted)
    assert all(qa["evidence_reference"]["evidence_hash"] == unit["provenance"]["evidence_hash"]
               for qa in accepted)


def test_qa_generation_skips_objectives_and_generic_crop_labels():
    evidence = (
        "A field experiment was conducted to evaluate the impact of integrated nutrient "
        "management on growth, yield and economics of brinjal."
    )
    unit = _unit("SWM_2", "doc-a", evidence)
    unit["source"]["title"] = "Impact of integrated nutrient management on brinjal"
    unit["classification"]["topics"] = ["integrated_nutrient_management"]
    unit["context"]["crop"] = ["fruits"]

    assert generate_qa(unit) == []


def test_qa_validation_rejects_non_results_and_incomplete_answers():
    evidence = (
        "A field experiment was conducted to evaluate the impact of integrated nutrient "
        "management on growth and yield of brinjal. "
        "observed may be because of increased nitrogen availability through drip irrigation. "
        "The treatment increased groundnut yield by 18 percent compared with flood irrigation"
    )
    unit = _unit("SWM_3", "doc-a", evidence)
    unit["context"]["crop"] = ["fruits"]
    result_question = "What result did the study report about integrated nutrient management in fruits?"
    mid_sentence_question = "What result did the study report about nitrogen?"
    truncated_question = "What result did the study report about groundnut yield?"
    unit["qa"] = [
        {
            "question": result_question,
            "answer": (
                "A field experiment was conducted to evaluate the impact of integrated nutrient "
                "management on growth and yield of brinjal."
            ),
            "question_type": "factual",
            "evidence_anchor": "integrated nutrient management",
        },
        {
            "question": mid_sentence_question,
            "answer": "observed may be because of increased nitrogen availability through drip irrigation.",
            "question_type": "factual",
            "evidence_anchor": "nitrogen",
        },
        {
            "question": truncated_question,
            "answer": (
                "The treatment increased groundnut yield by 18 percent compared with flood irrigation"
            ),
            "question_type": "factual",
            "evidence_anchor": "groundnut yield",
        },
    ]

    rejected, report = validate_qa_records([unit])

    assert report["accepted"] == 0
    assert report["rejected"] == 3
    issues_by_question = {row["question"]: set(row["issues"]) for row in rejected}
    assert "answer_not_a_reported_result" in issues_by_question[result_question]
    assert "question_uses_generic_crop_label" in issues_by_question[result_question]
    assert "answer_starts_mid_sentence" in issues_by_question[mid_sentence_question]
    assert "answer_truncated" in issues_by_question[truncated_question]


def test_metadata_report_flags_path_titles_and_broken_provenance():
    document = {
        "document_id": "doc-a",
        "title": r"C:\papers\paper.pdf",
        "authors": [],
        "year": None,
        "doi": "not-a-doi",
        "source_path": r"C:\papers\missing.pdf",
        "document_type": "research_paper",
    }

    report = metadata_validation_report([document], [])

    codes = {issue["code"] for issue in report["issues"]}
    assert {"title_looks_like_path", "missing_authors", "missing_or_invalid_year",
            "invalid_doi", "invalid_source_path"} <= codes
    assert report["error_count"] >= 3


def test_numeric_extraction_keeps_full_years_and_does_not_invent_reversed_ranges():
    facts = extract_structured_facts("The trial ran from 2015–2016; the printed page range was 311–5.")

    ranges = [fact.to_dict() for fact in facts if fact.fact_type == "range"]
    assert any(row["low"] == 2015 and row["high"] == 2016 for row in ranges)
    assert not any(row["raw_text"] == "311–5" for row in ranges)


def test_explicit_scientific_limitations_are_preserved_verbatim():
    evidence = (
        "The treatment increased yield in the trial. "
        "The study was not assessed for long-term groundwater impacts."
    )

    assert _extract_limitations(evidence) == [
        "The study was not assessed for long-term groundwater impacts."
    ]


def test_rebuild_stages_and_keeps_a_backup_of_the_existing_dataset(tmp_path):
    input_dir = tmp_path / "papers"
    input_dir.mkdir()
    pdf = input_dir / "paper.pdf"
    make_text_pdf(pdf)
    shutil.copyfile(pdf, input_dir / "copy.pdf")

    output_dir = tmp_path / "dataset"
    output_dir.mkdir()
    (output_dir / "keep.txt").write_text("prior dataset", encoding="utf-8")
    cfg = BuildConfig(
        taxonomy=Taxonomy(ROOT / "taxonomy.json"),
        chunking=ChunkingConfig(),
        extraction=ExtractionConfig(),
        embedding=EmbeddingConfig(offline=True),
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        index_dir=str(tmp_path / "index"),
    )

    from sawvial.pipeline import run_build
    result = run_build(cfg)

    assert result["reports"]["dataset_integrity_report"]["passed"]
    assert result["reports"]["duplicate_documents_report"]["exact_duplicates_removed"] == 1
    assert Path(result["backup_dir"], "keep.txt").read_text(encoding="utf-8") == "prior dataset"
    documents = [json.loads(line) for line in (output_dir / "documents.jsonl").read_text().splitlines()]
    assert len(documents) == 1
    assert len(documents[0]["pdf_sha256"]) == 64
    for report_name in (
        "dataset_quality_report.json",
        "duplicate_documents_report.json",
        "duplicate_knowledge_units_report.json",
        "duplicate_qa_report.json",
        "metadata_validation_report.json",
        "qa_validation_report.json",
    ):
        assert (output_dir / report_name).is_file()


def test_failed_staged_validation_leaves_the_existing_dataset_untouched(tmp_path, monkeypatch):
    output_dir = tmp_path / "dataset"
    output_dir.mkdir()
    marker = output_dir / "keep.txt"
    marker.write_text("prior dataset", encoding="utf-8")
    cfg = BuildConfig(
        taxonomy=Taxonomy(ROOT / "taxonomy.json"),
        input_dir=str(tmp_path / "papers"),
        output_dir=str(output_dir),
        index_dir=str(tmp_path / "index"),
    )

    import sawvial.pipeline as pipeline
    monkeypatch.setattr(pipeline, "_run_build_to_directory", lambda *_: {
        "reports": {
            "dataset_quality_report": {"passed": False},
            "dataset_integrity_report": {"passed": False, "issue_counts": {"bad": 1}},
            "metadata_validation_report": {"error_count": 1},
        },
    })

    import pytest
    with pytest.raises(RuntimeError, match="failed quality validation"):
        pipeline.run_build(cfg)

    assert marker.read_text(encoding="utf-8") == "prior dataset"
    assert len(list(tmp_path.glob("dataset.failed-*"))) == 1
    assert not list(tmp_path.glob(".dataset.building-*"))


def test_validation_preserves_original_before_after_baseline(tmp_path):
    from build_dataset import _baseline_summary_for_validation

    baseline = {"documents": 262, "knowledge_units": 17730, "qa_pairs": 4340}
    current = {"documents": 267, "knowledge_units": 26020, "qa_pairs": 2249}
    (tmp_path / "dataset_quality_report.json").write_text(
        json.dumps({"before_after": {"before": baseline, "after": current}}),
        encoding="utf-8",
    )

    assert _baseline_summary_for_validation(tmp_path, current) == baseline


def test_revalidation_report_includes_persisted_rejections():
    from build_dataset import _include_prior_qa_rejections

    accepted = [{"id": "QA_accepted"}]
    prior_rejection = {"id": "QA_rejected", "decision": "rejected",
                       "issues": ["answer_truncated"]}
    report = {
        "total_processed": 1,
        "accepted": 1,
        "rejected": 0,
        "issue_counts": {},
        "details": [{"id": "QA_accepted", "decision": "accepted"}],
    }

    result = _include_prior_qa_rejections(report, accepted, [prior_rejection])

    assert result["total_processed"] == 2
    assert result["accepted"] == 1
    assert result["rejected"] == 1
    assert result["issue_counts"] == {"answer_truncated": 1}
    assert [row["id"] for row in result["details"]] == ["QA_accepted", "QA_rejected"]
