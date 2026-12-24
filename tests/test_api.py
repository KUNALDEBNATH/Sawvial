import types

import pytest
from fastapi.testclient import TestClient

import api
from sawvial.index.retriever import load_index_bundle


@pytest.fixture()
def client(built, monkeypatch):
    from sawvial import settings
    monkeypatch.setattr(settings, "ONLINE_RESEARCH", False)      # these tests cover the LOCAL path; research has its own tests
    monkeypatch.setitem(api.CFG, "mock", False)
    api.STATE.clear()
    api.STATE.update(bundle=load_index_bundle(built["index"], built["dataset"]), embedder=None, tok=None,
                     model=None, translator=None, loaded=True, llm_status={"mode": "adapter", "adapter_status": "ok"})
    api.LIMITER.hits.clear()
    yield TestClient(api.app)
    api.STATE.clear()


def set_llm(fn):
    api.STATE["rag"] = types.SimpleNamespace(answer=fn)


def good_llm(tok, model, q, passages, mx, history=None, cancel_event=None):
    p = passages[0]
    return f"{p['text'].split('. ')[0].rstrip('.')} [{p['id']}]."


def test_normal_question_is_grounded_with_real_sources(client):
    set_llm(good_llm)
    j = client.post("/api/ask", json={"question": "mulching moisture conservation in rainfed farming"}).json()
    assert j["grounded"] and j["grounding"]["status"] == "supported" and "[SWM" not in j["answer"]
    assert [s["id"] for s in j["sources"] if s["cited"]] == ["SWM_000005"]
    s = j["sources"][0]
    assert s["title"] == "A study" and s["authors"] == ["A. Rao"] and s["year"] == 2022 and s["page"] == 3
    assert set(j["timings_ms"]) >= {"retrieval", "generation", "grounding", "total"}


def test_fabricated_citation_and_unsupported_sentences_are_removed(client):
    def bad(tok, model, q, passages, mx, history=None, cancel_event=None, feedback=None):
        p = passages[0]
        return (f"{p['text'].split('. ')[0].rstrip('.')} [{p['id']}]. Yields doubled everywhere [{p['id']}]. "
                "Biochar fixes everything [ZZZ_000001].")
    set_llm(bad)
    j = client.post("/api/ask", json={"question": "mulching moisture conservation in rainfed farming"}).json()
    assert j["grounding"]["status"] == "partially_supported" and j["grounding"]["invalid_citations"] == ["ZZZ_000001"]
    assert "doubled" not in j["answer"] and "Biochar" not in j["answer"]
    assert "partially_supported" in j["grounding"]["notes"]
    assert all(s["id"] in {"SWM_000005", "SWM_000004", "SWM_000001", "SWM_000002", "SWM_000003", "SWM_000006"} for s in j["sources"])


def test_model_output_with_nothing_supported_falls_back_to_quoted_evidence(client):
    set_llm(lambda *a, **k: "Totally invented advice with no citations at all.")
    j = client.post("/api/ask", json={"question": "mulching moisture conservation in rainfed farming"}).json()
    assert j["grounding"]["status"] == "extractive_fallback" and j["answer"].startswith("According to the retrieved")
    assert "extractive_fallback" in j["grounding"]["notes"]


def test_crop_without_evidence_says_so_and_skips_the_llm(client):
    def must_not_run(*a, **k): raise AssertionError("LLM must not run without evidence")
    set_llm(must_not_run)
    j = client.post("/api/ask", json={"question": "How much water do mango orchards need?"}).json()
    assert not j["grounded"] and j["grounding"]["status"] == "insufficient_evidence" and j["sources"] == []
    assert "mango" in j["answer"] and "does not currently contain enough evidence" in j["answer"]


def test_out_of_scope_and_greeting(client):
    set_llm(lambda *a, **k: 1 / 0)
    assert client.post("/api/ask", json={"question": "What is the capital of France?"}).json()["grounding"]["reason"] == "out_of_scope"
    assert not client.post("/api/ask", json={"question": "hello"}).json()["grounded"]


@pytest.mark.parametrize("question", [
    "What does the source report about bulk density?",
    "What was found regarding electrical conductivity during monsoon?",
    "What does EC indicate in soil?",
])
def test_agricultural_soil_measurement_questions_are_in_scope(client, question):
    assert api.is_agriculture_question(question, api.STATE["bundle"])


def test_known_crop_specific_question_is_in_scope_even_without_registered_terms(client):
    assert api.is_agriculture_question(
        "What causes leaf curl in okra?", api.STATE["bundle"])


def test_source_links_are_sanitised(client, built):
    from tests.conftest import make_unit
    p = {"id": "SWM_000001", "title": "A study", "doi": "doi: 10.1000/xyz.9.",
         "url": "javascript:alert(1)", "score": 0.5, "text": "t"}
    e = api.source_entry(p, True)
    assert e["doi"] == "10.1000/xyz.9" and e["doi_url"] == "https://doi.org/10.1000/xyz.9" and e["url"] is None
    assert e["source_verification"] == "traceable_metadata_unverified"
    assert not e["publication_metadata_verified"]
    assert api.source_entry({**p, "url": "https://x.org/a.pdf", "doi": None}, False)["url"] == "https://x.org/a.pdf"
    assert api.source_entry({"id": "U", "score": 0, "text": ""}, False)["doi_url"] is None      # nothing invented


def test_untraceable_source_records_are_not_citable():
    assert not api.citation_source_traceable({
        "title": "In situ moisture conservation", "authors": [], "year": 2022,
    })
    assert api.citation_source_traceable({
        "title": "Soil drainage guidance", "doi": "10.1234/example",
    })
    assert api.citation_source_traceable({
        "title": "Official soil guidance", "url": "https://agritech.tnau.ac.in/soil.html",
    })
    local = {
        "title": "A local research paper", "origin": "local",
        "document_id": "DOC_123", "page": 18,
    }
    assert api.citation_source_traceable(local)
    assert api.source_verification_status(local) == "local_provenance_unverified"
    assert not api.citation_source_traceable({**local, "origin": "web"})


def test_online_research_runs_before_missing_crop_clarification(client, monkeypatch, tmp_path):
    from sawvial import settings
    from sawvial.research import live as live_module

    monkeypatch.setattr(settings, "ONLINE_RESEARCH", True)
    monkeypatch.setattr(settings, "RESEARCH_DIR", tmp_path / "research")
    events = []
    research_questions = []
    passage = {
        "id": "SWR_123456", "document_id": "waterlogging-guide",
        "title": "Waterlogging checks in field crops", "authors": ["Agricultural Research Team"],
        "year": 2024, "doi": "10.1234/waterlogging.1",
        "url": "https://agritech.tnau.ac.in/waterlogging.html",
        "source_type": "official_guidance", "trust_tier": "official", "trusted_source": True,
        "origin": "web", "score": 0.9,
        "text": ("Check for standing water and saturated soil in the root zone. "
                 "Waterlogged soil can cause yellowing of the lower leaves."),
        "context": {"crop": []},
    }

    def local_retrieval(*_args, **_kwargs):
        events.append("local")
        return {"passages": [], "crops": [], "crop_missing": False, "aspect": "waterlogging",
                "aspect_unmet": False}

    def research(*_args, **_kwargs):
        research_questions.append(_args[0])
        events.append("online")
        return {"report": {"attempted": True, "status": "used", "providers": [], "documents": []},
                "passages": [passage], "crop_missing": False}

    def answer(_tok, _model, _question, _passages, *_args, **_kwargs):
        events.append("generate")
        return ("Check for standing water and saturated soil in the root zone [SWR_123456]. "
                "Waterlogged soil can cause yellowing of the lower leaves [SWR_123456].")

    monkeypatch.setattr(api, "retrieve_passages", local_retrieval)
    monkeypatch.setattr(live_module, "live_research", research)
    set_llm(answer)

    question = (
        "Water stays in my field for a day or two after irrigation, and the lower leaves are turning yellow. "
        "What should I check first?"
    )
    result = client.post("/api/ask", json={"question": question}).json()

    assert events == ["local", "online", "generate"]
    assert len(research_questions) == 1
    assert research_questions[0].endswith("What should I check first?")
    assert not research_questions[0].endswith(
        "waterlogging waterlogged standing water stagnant water ponding drainage soil saturation"
    )
    assert result["grounded"] and result["research"]["attempted"]
    assert result["answer"].startswith("Check for standing water")
    assert "Which crop and region" in result["answer"] and "soil type" in result["answer"]
    assert result["sources"][0]["source_verification"] == "trusted_page_fetched_metadata_unverified"


def test_online_partial_tomato_evidence_returns_a_cited_excerpt(client, monkeypatch, tmp_path):
    from sawvial import settings
    from sawvial.research import live as live_module

    monkeypatch.setattr(settings, "ONLINE_RESEARCH", True)
    monkeypatch.setattr(settings, "RESEARCH_DIR", tmp_path / "research")
    passage = {
        "id": "SWR_123456", "document_id": "tomato-guide",
        "title": "Tomato cultivation guide", "authors": ["Agricultural Research Team"],
        "year": 2024, "url": "https://agritech.tnau.ac.in/tomato.html",
        "source_type": "official_guidance", "trust_tier": "official", "trusted_source": True,
        "origin": "web", "score": 0.9,
        "text": "Tomato cultivation uses raised beds for planting.",
        "answer_context": "Tomato cultivation uses raised beds for planting.",
        "context": {"crop": ["tomato"]},
    }

    monkeypatch.setattr(
        api, "retrieve_passages",
        lambda *_args, **_kwargs: {"passages": [], "crops": [], "crop_missing": False, "aspect": "cultivation",
                                   "aspect_unmet": False},
    )
    monkeypatch.setattr(
        live_module, "live_research",
        lambda *_args, **_kwargs: {
            "report": {"attempted": True, "status": "used", "providers": [], "documents": []},
            "passages": [passage], "crop_missing": False,
        },
    )
    set_llm(lambda *_args, **_kwargs: "Tomatoes need full sun and regular watering.")

    result = client.post("/api/ask", json={"question": "How do I grow tomatoes?"}).json()

    assert result["grounded"]
    assert result["grounding"]["status"] == "evidence_limited_follow_up"
    assert "Tomato cultivation uses raised beds for planting." in result["answer"]
    assert result["verification"]["answer_completeness"]["complete"] is False
    assert result["sources"][0]["id"] == "SWR_123456" and result["sources"][0]["cited"]
    assert "does not currently contain enough evidence" not in result["answer"]
    assert "evidence_limited_follow_up" in result["grounding"]["notes"]


def test_online_fragment_only_evidence_is_reported_as_limited_not_as_dataset_absence(
        client, monkeypatch, tmp_path):
    from sawvial import settings
    from sawvial.research import live as live_module

    monkeypatch.setattr(settings, "ONLINE_RESEARCH", True)
    monkeypatch.setattr(settings, "RESEARCH_DIR", tmp_path / "research")
    passage = {
        "id": "SWR_123457", "document_id": "tomato-fragment",
        "title": "Tomato cultivation guide", "url": "https://agritech.tnau.ac.in/tomato.html",
        "source_type": "official_guidance", "trust_tier": "official", "trusted_source": True,
        "origin": "web", "score": 0.9,
        "text": "Tomato cultivation under protected conditions",
        "answer_context": "Tomato cultivation under protected conditions",
        "context": {"crop": ["tomato"]},
    }

    monkeypatch.setattr(
        api, "retrieve_passages",
        lambda *_args, **_kwargs: {"passages": [], "crops": [], "crop_missing": False, "aspect": "cultivation",
                                   "aspect_unmet": False},
    )
    monkeypatch.setattr(
        live_module, "live_research",
        lambda *_args, **_kwargs: {
            "report": {"attempted": True, "status": "used", "providers": [], "documents": []},
            "passages": [passage], "crop_missing": False,
        },
    )
    set_llm(lambda *_args, **_kwargs: "Unsupported answer without citations.")

    result = client.post("/api/ask", json={"question": "How do I grow tomatoes?"}).json()

    assert result["grounding"]["status"] == "evidence_limited_follow_up"
    assert "readable text does not support a complete answer" in result["answer"]
    assert result["sources"][0]["id"] == "SWR_123457" and result["sources"][0]["cited"]
    assert "does not currently contain enough evidence" not in result["answer"]


def test_selected_crop_allows_follow_up_search_without_agriculture_keywords(client, monkeypatch, tmp_path):
    from sawvial import settings
    from sawvial.research import live as live_module

    monkeypatch.setattr(settings, "ONLINE_RESEARCH", True)
    monkeypatch.setattr(settings, "RESEARCH_DIR", tmp_path / "research")
    searched = []
    monkeypatch.setattr(
        api, "retrieve_passages",
        lambda *_args, **_kwargs: {"passages": [], "crops": [], "crop_missing": False, "aspect": None,
                                   "aspect_unmet": False},
    )

    def research(*_args, **_kwargs):
        searched.append(True)
        return {"report": {"attempted": True, "status": "no_results", "providers": [], "documents": []},
                "passages": [], "crop_missing": False}

    monkeypatch.setattr(live_module, "live_research", research)
    set_llm(lambda *_args, **_kwargs: "")
    result = api.run_ask("Why are the leaves curling?", "en", 5, selected_crop="tomato")

    assert searched
    assert result["grounding"]["reason"] != "out_of_scope"


def test_request_validation_and_limits(client):
    set_llm(good_llm)
    assert client.post("/api/ask", json={"question": "  "}).status_code == 400
    assert client.post("/api/ask", json={"question": "x" * 1100}).status_code == 400
    assert client.post("/api/ask", json={"question": "soil", "top_k": 99}).status_code == 422
    assert client.post("/api/ask", json={"question": "soil", "history": [{"role": "system", "content": "x"}]}).status_code == 422


def test_rate_limit(client, monkeypatch):
    set_llm(good_llm)
    monkeypatch.setattr(api.LIMITER, "per_minute", 3)
    codes = [client.post("/api/ask", json={"question": "mulching moisture"}).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]


def test_not_ready_returns_503(client):
    api.STATE["loaded"] = False
    assert client.post("/api/ask", json={"question": "soil"}).status_code == 503


def test_lock_not_held_during_retrieval_or_grounding(client, monkeypatch):
    seen = {}
    real = api.retrieve_passages
    def spy(*a, **k):
        seen["retrieval_locked"] = api.INFER_LOCK.locked(); return real(*a, **k)
    monkeypatch.setattr(api, "retrieve_passages", spy)
    def llm(*a, **k):
        seen["generation_locked"] = api.INFER_LOCK.locked(); return good_llm(*a, **k)
    set_llm(llm)
    client.post("/api/ask", json={"question": "mulching moisture conservation"})
    assert seen == {"retrieval_locked": False, "generation_locked": True}


def test_generator_receives_only_question_relevant_passages(client, monkeypatch):
    relevant = {
        "id": "SWM_000005",
        "document_id": "d1",
        "title": "A study",
        "doi": "10.1234/mulch.1",
        "text": "Mulching with crop residue reduced soil evaporation and conserved moisture in rainfed farming systems.",
        "score": 0.5,
        "context": {"crop": []},
    }
    unrelated = {
        "id": "SWM_000006",
        "document_id": "d2",
        "title": "Another study",
        "text": "Cotton pests were monitored during the growing season.",
        "score": 0.4,
        "context": {"crop": []},
    }
    monkeypatch.setattr(api, "retrieve_passages", lambda *a, **k: {
        "passages": [relevant, unrelated], "crops": [], "crop_missing": False,
        "aspect": None, "aspect_unmet": False,
    })
    monkeypatch.setattr(api.grounding, "assess_question_relevance", lambda *a, **k: {
        "sufficient": True, "aspect": None, "relevant_passage_ids": ["SWM_000005"],
        "checks": [], "reason": None,
    })

    def answer(_tok, _model, _question, passages, *_args, **_kwargs):
        assert [p["id"] for p in passages] == ["SWM_000005"]
        return f"{passages[0]['text']} [SWM_000005]."

    set_llm(answer)
    result = client.post(
        "/api/ask", json={"question": "mulching moisture conservation in rainfed farming"}
    ).json()

    assert result["grounded"]
    assert [source["id"] for source in result["sources"]] == ["SWM_000005"]


def test_missing_translator_degrades_to_english(client):
    set_llm(good_llm)
    j = client.post("/api/ask", json={"question": "mulching moisture conservation", "language": "hi"}).json()
    assert j["answer_language"] == "hi" and j["text_language"] == "en" and "translation_unavailable" in j["warnings"]


def test_health_reports_adapter_and_index(client):
    h = client.get("/api/health").json()
    assert h["llm"]["mode"] == "adapter" and h["index"]["n_units"] == 6 and h["answerable_statuses"] == ["validated", "verified"]
    assert isinstance(h["speech_local"], list)


def test_cors_is_not_wildcard(client):
    r = client.options("/api/ask", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") != "*" and "evil.example" not in r.headers.get("access-control-allow-origin", "")


def test_speech_unavailable_language_returns_clear_503(client, monkeypatch):
    import speech
    monkeypatch.setattr(speech, "is_cached", lambda lang: False)
    r = client.post("/api/speech/stream", json={"text": "hello", "language": "ta"})
    assert r.status_code == 503 and "download_models" in r.json()["detail"]
