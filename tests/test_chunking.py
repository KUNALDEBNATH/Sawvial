from sawvial.chunking.semantic_chunker import build_candidate_chunks
from sawvial.config import ChunkingConfig
from sawvial.document_understanding.structure import Paragraph, Section, StructuredDocument
from sawvial.document_understanding.structure import _is_heading_block
from sawvial.ingestion.pdf_loader import TextBlock


def test_paragraphs_over_target_are_split_at_sentence_boundaries():
    sentences = [
        "Tomato grows best in well drained sandy loam soil.",
        "Keep the soil moist during early growth.",
        "Avoid waterlogging around the roots.",
        "Add compost before planting when available.",
        "Use healthy seedlings from a reliable source.",
    ]
    text = " ".join(sentences)
    doc = StructuredDocument(
        sections=[Section(name="recommendation", paragraphs=[
            Paragraph(text=text, page=2, section="recommendation")
        ])]
    )
    cfg = ChunkingConfig(min_chunk_chars=20, target_chunk_chars=100, max_chunk_chars=1000)

    chunks = build_candidate_chunks(doc, cfg)

    assert len(chunks) > 1
    assert " ".join(chunk.text for chunk in chunks) == text
    assert all(chunk.page == 2 and chunk.section == "recommendation" for chunk in chunks)


def test_numeric_page_marker_is_not_classified_as_a_section_heading():
    block = TextBlock(text="1594", page=2, font_size=12, bold=True, bbox=(0, 0, 10, 10))

    assert _is_heading_block(block, body_font_size=10) is None
