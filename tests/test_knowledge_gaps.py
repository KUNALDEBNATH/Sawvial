from sawvial.research.store import ResearchStore


def test_gap_tracking_deduplicates_and_preserves_later_research_outcomes(tmp_path):
    store = ResearchStore(tmp_path)
    understanding = {
        "crops": ["potato"],
        "domain": "crop_production",
        "subdomains": ["cultivation"],
        "problems": [],
        "intent": "cultivation",
    }

    first = store.record_gap(
        "How should I grow potatoes?",
        understanding,
        local_evidence_count=2,
        local_evidence_relevant=False,
        online_research_attempted=True,
        research_outcome="no_relevant_passages",
    )
    second = store.record_gap(
        "HOW SHOULD I GROW POTATOES?",
        understanding,
        local_evidence_count=2,
        local_evidence_relevant=False,
        online_research_attempted=True,
        research_outcome="search_failed",
    )

    assert first["query_key"] == second["query_key"]
    assert second["attempt_count"] == 2
    assert second["local_evidence_available"]
    assert second["research_outcome"] == "search_failed"
    assert len(store.gaps()) == 1
    assert store.unresolved_gaps()[0]["original_question"] == "How should I grow potatoes?"


def test_gap_can_be_resolved_after_local_evidence_is_added(tmp_path):
    store = ResearchStore(tmp_path)
    store.record_gap(
        "How should I grow potatoes?",
        {"crops": ["potato"], "domain": "crop_production", "subdomains": ["cultivation"],
         "problems": [], "intent": "cultivation"},
        local_evidence_count=0,
        local_evidence_relevant=False,
        online_research_attempted=False,
        research_outcome="no_local_evidence",
    )

    assert store.resolve_gap("How should I grow potatoes?")
    assert store.gaps()[0]["knowledge_gap_status"] == "resolved_by_local_evidence"
    assert store.unresolved_gaps() == []
