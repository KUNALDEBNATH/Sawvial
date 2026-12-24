from pathlib import Path
import json
from types import SimpleNamespace

from sawvial.config import Taxonomy
from sawvial.classification.domain_classifier import DomainClassifier
from sawvial.extraction.entities import ScientificEntityExtractor
from sawvial.extraction.importance import ImportanceScorer
from tests.conftest import make_unit


def test_direct_soil_suitability_statement_meets_review_threshold():
    taxonomy_path = Path(__file__).resolve().parents[1] / "taxonomy.json"
    taxonomy = Taxonomy(taxonomy_path)
    text = (
        "Potato grows well at pH 5.5 to 8.5 in sandy loam, sandy and clay loam "
        "soils but the best soil is with pH 6.0 to 7.0."
    )
    concepts = ScientificEntityExtractor(taxonomy).unique_concepts(text)

    score = ImportanceScorer(taxonomy).score(
        text, section="introduction", concept_hits=len(concepts)
    )

    assert score.total >= 0.4


def test_soil_classification_is_recognized_as_answerable_soil_knowledge():
    taxonomy_path = Path(__file__).resolve().parents[1] / "taxonomy.json"
    taxonomy = Taxonomy(taxonomy_path)
    text = (
        "The earliest investigations on soils of India by Voelcker dates back to 1893 and by Leather to 1898. "
        "They categorized the soils of the country into four major groups, namely the Indo-Gangetic alluvium, "
        "the black cotton soil or regur, red soil and laterite soil. Schokalskaya published a soil map of India "
        "in 1932 following the Russian concept and described 16 soil groups based on climate, vegetation, "
        "soil-forming materials, salinity, alkalinity, swamps and peats."
    )
    entities = ScientificEntityExtractor(taxonomy)
    concepts = entities.unique_concepts(text)
    classification = DomainClassifier(taxonomy, entities).classify(text, "beginning_of_soil_study")
    score = ImportanceScorer(taxonomy).score(
        text, section="beginning_of_soil_study", concept_hits=len(concepts)
    )

    assert "soil_classification" in concepts
    assert classification.primary_domain == "soil_management"
    assert score.total >= 0.4


def test_validate_refreshes_saved_importance_score_before_status_assignment(tmp_path):
    import importlib.util

    builder_path = Path(__file__).resolve().parents[1] / "build_dataset.py"
    spec = importlib.util.spec_from_file_location("sawvial_root_build_dataset", builder_path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)

    text = (
        "Potato grows well at pH 5.5 to 8.5 in sandy loam, sandy and clay loam "
        "soils but the best soil is with pH 6.0 to 7.0."
    )
    unit = make_unit("SWM_002160", text, ["potato"], status="needs_review")
    unit["quality"].update(scientific_importance_score=0.336, metadata_confidence=0.9)
    unit["provenance"]["section"] = "introduction"

    (tmp_path / "knowledge_units.jsonl").write_text(json.dumps(unit) + "\n", encoding="utf-8")
    (tmp_path / "documents.jsonl").write_text("", encoding="utf-8")

    builder.cmd_validate(SimpleNamespace(
        taxonomy=builder.DEFAULT_TAXONOMY_PATH,
        min_importance=0.28,
        review_importance=0.4,
        output_dir=str(tmp_path),
    ))

    updated = json.loads((tmp_path / "knowledge_units.jsonl").read_text(encoding="utf-8"))
    assert updated["quality"]["scientific_importance_score"] >= 0.4
    assert updated["quality"]["validation_status"] == "validated"
