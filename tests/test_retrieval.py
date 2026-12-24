from sawvial.index.passages import (aspect_filter, normalize_farmer_question,
                                    retrieve_passages)
from sawvial.index import passages as passage_module
from sawvial.index.retriever import detect_crops, expand_query, load_index_bundle
from common import format_context


def bundle(built):
    return load_index_bundle(built["index"], built["dataset"])


def test_crop_question_returns_only_that_crop(built):
    r = retrieve_passages(bundle(built), "How does drip irrigation affect groundnut?", 4)
    assert r["crops"] == ["groundnut"] and not r["crop_missing"]
    assert r["passages"] and all(p["crop_labeled"] for p in r["passages"])
    assert {p["id"] for p in r["passages"]} <= {"SWM_000001", "SWM_000002"}


def test_no_generic_substitution_when_crop_has_no_evidence(built):
    # mango exists only as needs_review (not answerable) -> must say "no evidence", not return generic irrigation text
    r = retrieve_passages(bundle(built), "How much drip irrigation water do mango orchards need?", 4)
    assert r["crops"] == ["mango"] and r["crop_missing"] and r["passages"] == []


def test_selected_crop_replaces_a_different_crop_named_in_the_query(built):
    r = retrieve_passages(
        bundle(built),
        "How much drip irrigation water does groundnut need?",
        4,
        selected_crop="tomato",
    )

    assert r["crops"] == ["tomato"] and r["crop_missing"] and r["passages"] == []


def test_soil_acidity_retrieval_allows_general_evidence_for_named_crop(monkeypatch):
    question = "Could soil acidity be contributing to poor potato growth at pH 5.2?"
    evidence = (
        "Problematic acid soils have pH below 5.5. At low pH, high aluminum availability "
        "can restrict root growth and nutrient uptake."
    )
    hit = {
        "evidence": evidence, "context": {"crop": []},
        "source": {"title": "Soil acidity management"},
        "provenance": {"document_id": "acid-soil-paper", "page": 1, "section": "abstract"},
        "knowledge_unit_id": "SWM_123703", "validation_status": "validated",
        "score": 1.0, "finding": None, "recommendation": None,
        "structured_facts": [], "graph_match": False,
    }
    seen = {}

    def retrieve(_bundle, _embedder, _question, top_k, crops=None):
        seen.update(crops=crops, top_k=top_k)
        return [hit]

    monkeypatch.setattr(passage_module, "retrieve", retrieve)
    result = retrieve_passages({"crop_names": ["potato"]}, question, 4)

    assert seen["crops"] is None
    assert seen["top_k"] >= 20
    assert result["crops"] == ["potato"] and not result["crop_missing"]
    assert result["passages"] and "acid soils" in result["passages"][0]["text"]


def test_synonyms_paddy_corn_peanut():
    assert detect_crops("paddy water saving") == ["rice"]
    assert detect_crops("corn nitrogen") == ["maize"]
    assert detect_crops("peanut irrigation") == ["groundnut"]
    assert detect_crops("Which crops need less water?") == []          # multi-crop question: no gating
    assert "water use efficiency" in expand_query("how to raise WUE")
    assert "irrigation" in expand_query("how often should I water")
    assert "electrical conductivity" in expand_query("EC in soil")


def test_listing_a_crop_among_many_is_not_crop_evidence(built):
    # SWM_000007 (needs_review anyway) lists banana among many crops; even if it were indexed it must not count
    r = retrieve_passages(bundle(built), "banana water requirement", 4)
    assert r["crop_missing"]


def test_generic_question_not_crop_gated(built):
    r = retrieve_passages(bundle(built), "mulching moisture conservation", 3)
    assert r["crops"] == [] and r["passages"][0]["id"] == "SWM_000005"


def test_graph_candidates_do_not_displace_lexically_ranked_evidence(monkeypatch):
    from sawvial.index import retriever as R
    from sawvial.index.retriever import bundle_from_units, query
    from tests.conftest import make_unit

    units = [
        make_unit("SWM_000201", "Applying crop-residue mulching reduced soil evaporation and conserved soil moisture in rainfed farming systems across several growing seasons.", doc="d201"),
        make_unit("SWM_000202", "Groundnut cultivation used drip irrigation in the summer season under the local field conditions.", ["groundnut"], doc="d202"),
    ]
    local = bundle_from_units(units, frozenset({"validated"}))
    monkeypatch.setattr(R, "graph_candidate_ids", lambda *_args, **_kwargs: ["SWM_000202"])

    results = query(local, None, "mulching moisture conservation", top_k=2)

    assert [r["knowledge_unit_id"] for r in results] == ["SWM_000201", "SWM_000202"]
    assert results[1]["graph_match"] is True


def test_generic_soil_types_question_uses_classification_not_fertilizer_evidence():
    soil_groups = (
        "The major soil groups of India include alluvial soils, black soils, red soils, "
        "laterite soils, desert soils, and mountain soils."
    )
    fertilizer = "Nitrogen fertilizer improved soil fertility and nutrient availability."

    r = retrieve_passages(
        _local_bundle(soil_groups, fertilizer),
        "What are the types of soil?",
        4,
    )

    assert r["aspect"] == "soil classification"
    assert [p["text"] for p in r["passages"]] == [soil_groups]
    assert r["passages"][0]["graph_match"] is True


def test_soil_degradation_categories_do_not_answer_generic_soil_types():
    degradation = (
        "Saline and sodic soils are types of soil degradation characterized by high salt "
        "concentrations that can reduce soil fertility."
    )

    r = retrieve_passages(_local_bundle(degradation), "What are the types of soil?", 4)

    assert r["aspect"] == "soil classification"
    assert r["passages"] == [] and r["aspect_unmet"]


def test_site_specific_soil_series_and_measurements_do_not_answer_generic_soil_types():
    passages = [
        (
            "The conventional soil classification identified 22 soil series across the watershed. "
            "The study found red loamy soils on hillsides and alluvial soils in the valley."
        ),
        (
            "The soil type of this site is Calcaric Fluvisol, with 12% sand, 66% silt, "
            "22% clay, and a mean pH of 7.1."
        ),
        (
            "The soil texture of this watershed ranges from clay to silty loam, and the "
            "measured soil types vary across the study area."
        ),
    ]

    for text in passages:
        r = retrieve_passages(_local_bundle(text), "What are the types of soil?", 4)
        assert r["aspect"] == "soil classification"
        assert r["passages"] == [] and r["aspect_unmet"]


def test_passages_carry_traceable_metadata(built):
    p = retrieve_passages(bundle(built), "cotton drip water use efficiency", 2)["passages"][0]
    for k in ("id", "document_id", "title", "authors", "year", "journal", "doi", "url", "page", "text", "score"):
        assert k in p
    assert p["id"] == "SWM_000006" and p["page"] == 3 and p["authors"] == ["A. Rao"]


# ---- relevance: the passage must be about what the QUESTION asks, not just mention the crop ------------------
def _local_bundle(*texts):
    from sawvial.index.retriever import bundle_from_units
    from tests.conftest import make_unit
    us = [make_unit(f"SWM_0002{i:02d}", t, ["tomato"], doc=f"d{i}") for i, t in enumerate(texts)]
    return bundle_from_units(us, frozenset({"validated"}), origin="local")


IRRIGATION_ONLY = ("The crop coefficient of tomato starts low and rises during fruit development, so the irrigation water requirement "
                   "of tomato in the field was estimated at several hundred mm over the whole growing season of the crop.")
SOIL_TEXT = ("Tomato grows best in well drained sandy loam soils rich in organic matter with a soil pH between six and seven, "
             "while heavy clay soils with poor drainage are unsuitable for tomato.")


def test_crop_matched_but_wrong_aspect_passages_do_not_count_as_evidence():
    r = retrieve_passages(_local_bundle(IRRIGATION_ONLY), "Which type of soil is good for growing tomatoes?", 4)
    assert r["passages"] == [] and r["aspect"] == "soil suitability" and r["aspect_unmet"] and not r["crop_missing"]


def test_growing_question_accepts_relevant_cultivation_vocabulary():
    tnau_tomato_guidance = (
        "Spacing for Varieties | PKM 1, Paiyur 1, COTH 2, | TNAU Tomato Hybrid CO 3: "
        "60 x 45 cm | Mulching | Mulch with black LDPE sheets of 25 micron thickness "
        "and bury both the ends into the soil | Weed Control | Apply pre-emergence "
        "herbicide, followed by hand weeding once at 30 days after planting. | Mulching in Tomato"
    )

    result = retrieve_passages(
        _local_bundle(tnau_tomato_guidance),
        "How do I grow tomatoes?",
        4,
    )

    assert result["passages"] and not result["crop_missing"]


def test_crop_label_and_background_mention_do_not_make_a_passage_crop_specific():
    from sawvial.index.retriever import bundle_from_units
    from tests.conftest import make_unit

    text = (
        "Fertilizer improved growth and yield in the replicated brinjal field trial over two seasons. "
        "Tomato was only mentioned in background."
    )
    unit = make_unit(
        "SWM_000250", text, ["tomato"], title="Brinjal fertilizer study", doc="brinjal"
    )
    local_bundle = bundle_from_units([unit], frozenset({"validated"}))

    result = retrieve_passages(local_bundle, "What fertilizer improves tomato growth?", 4)

    assert result["passages"] == [] and result["crop_missing"]


def test_crop_in_source_title_keeps_topical_web_evidence_retrievable():
    from sawvial.index.retriever import bundle_from_units
    from tests.conftest import make_unit

    unit = make_unit(
        "SWR_000251",
        "Subsurface drainage removes excess water and lowers the water table in the field.",
        [],
        status="pending_review",
        title="Subsurface drainage for rice",
    )
    web_bundle = bundle_from_units([unit], frozenset({"pending_review"}))

    result = retrieve_passages(
        web_bundle,
        "How does subsurface drainage address waterlogging in rice?",
        4,
    )

    assert result["passages"] and result["passages"][0]["id"] == "SWR_000251"


def test_single_crop_mention_with_question_topic_in_same_sentence_is_usable():
    result = retrieve_passages(
        _local_bundle(
            "Fertilizer application improved tomato growth and fruit yield in a replicated field trial "
            "under the local growing conditions."
        ),
        "What fertilizer improves tomato growth?",
        4,
    )

    assert result["passages"] and result["passages"][0]["crop_mentions"] == 1


def test_fertilizer_selection_focuses_on_crop_growth_not_unrelated_soil_metrics():
    introduction = "Green manure is an organic fertilizer for tomato growth."
    relevant = (
        "Incorporating leguminous green manure increased tomato fruit yield by 10%-30% "
        "relative to animal manure alone."
    )
    unrelated = (
        "Green manure increased soil microbial biomass carbon and nitrogen by 20.0% and 18.5%."
    )
    result = retrieve_passages(
        _local_bundle(f"{introduction} {relevant} {unrelated}"),
        "Which fertilizer helps tomato growth?",
        4,
    )

    assert result["aspect"] == "fertilizer / nutrients"
    assert len(result["passages"]) == 1
    context = result["passages"][0]["answer_context"]
    assert "leguminous green manure" in context
    assert "microbial biomass" not in context


def test_passage_about_the_asked_aspect_is_kept_and_wrong_ones_dropped():
    r = retrieve_passages(_local_bundle(IRRIGATION_ONLY, SOIL_TEXT), "Which type of soil is good for growing tomatoes?", 4)
    assert [p["text"] for p in r["passages"]] == [SOIL_TEXT] and r["passages"][0]["rank"] == 1 and not r["aspect_unmet"]


def test_farmer_phrasings_of_crop_soil_questions_route_to_suitability():
    for question in (
        "soil for tomatoes",
        "what type of soil for tomatoes",
        "which kind of earth helps tomatoes grow",
        "what type of dirt is good for growing tomatoes",
    ):
        r = retrieve_passages(_local_bundle(SOIL_TEXT), question, 4)
        assert r["aspect"] == "soil suitability"
        assert r["passages"] and "sandy loam" in r["passages"][0]["answer_context"]


def test_common_planting_transcription_errors_are_normalized():
    question = "how far apart should I planned my tomato seedings"

    assert normalize_farmer_question(question) == "how far apart should I plant my tomato seedlings"
    r = retrieve_passages(
        _local_bundle(
            "In the tomato field trial, seedlings were spaced 50 cm apart, and plant growth was measured at harvest."
        ),
        question,
        4,
    )
    assert r["aspect"] == "plant spacing" and r["passages"]


def test_short_soil_for_crop_query_ranks_suitability_over_fertilizer_text():
    relevant = (
        "Tomato was grown in sandy clay loam soil in the farmer's field. "
        "It is suitable for cultivation."
    )
    fertilizer = (
        "Tomato soil fertility declined with continuous chemical fertilizer use and lower nutrient availability."
    )

    r = retrieve_passages(_local_bundle(fertilizer, relevant), "soil for tomatoes", 4)

    assert r["aspect"] == "soil suitability"
    assert [p["text"] for p in r["passages"]] == [relevant]
    assert "sandy clay loam" in r["passages"][0]["answer_context"]


def test_soil_measurement_study_does_not_answer_which_soil_type():
    measurements = (
        "Soil from tomato rhizospheres was analyzed after treatment. Soil pH, organic matter, "
        "temperature, available potassium, phosphorus, and nitrogen were measured."
    )
    r = retrieve_passages(_local_bundle(measurements), "Which soil is good for growing tomatoes?", 4)
    assert r["passages"] == [] and r["aspect_unmet"]


def test_official_soil_profile_table_row_answers_crop_soil_question():
    from sawvial.index.passages import aspect_filter

    question = "What soil does TNAU recommend for chilli?"
    passage = {
        "text": "Soil | Well drained loamy soils rich in organic matter with pH range 6.5-7.5.",
        "source_type": "official_guidance",
        "trust_tier": "official",
    }

    kept, aspect = aspect_filter(question, [passage])
    rejected, _ = aspect_filter(question, [{**passage, "trust_tier": "unknown"}])

    assert aspect == "soil suitability"
    assert kept == [passage]
    assert rejected == []


def test_soil_preparation_question_keeps_only_explicit_preparation_evidence():
    observed_soil = (
        "Tomato fields had sandy clay loam soil. It was suitable for cultivation but became saline."
    )
    general_benefit = (
        "Biochar improves soil structure and may support healthier tomato growth."
    )
    fertilizer_application = (
        "At the time of land preparation, urea and NPK were applied to soil as a basal dose."
    )
    preparation = (
        "For tomato, green manure can be incorporated into the soil through plowing or composting."
    )

    r = retrieve_passages(
        _local_bundle(observed_soil, general_benefit, fertilizer_application, preparation),
        "How should I prepare soil before planting tomatoes?",
        4,
    )

    assert r["aspect"] == "soil preparation"
    assert [p["text"] for p in r["passages"]] == [preparation]
    assert "incorporated into the soil" in r["passages"][0]["answer_context"]


def test_biochar_yield_question_in_saline_soil_surfaces_matching_evidence():
    evidence = (
        "In tomato, biochar improved plant growth and yield under saline soil stress. "
        "The source cautions that efficacy in highly saline, arid field conditions needs further validation."
    )
    green_manure = (
        "In tomato, green manure increased fruit yield and improved field productivity."
    )
    field_preparation = (
        "Tomato field preparation included plowing and incorporation of compost before planting."
    )

    result = retrieve_passages(
        _local_bundle(evidence, green_manure, field_preparation),
        "My tomato field is in an arid area with saline soil; "
        "can biochar help improve plant growth and yield?",
        4,
        selected_crop="tomato",
    )

    assert result["aspect"] is None
    assert [passage["text"] for passage in result["passages"]] == [evidence]


def test_soil_type_evidence_does_not_answer_a_soil_preparation_question():
    r = retrieve_passages(
        _local_bundle(SOIL_TEXT),
        "How should I prepare soil before planting tomatoes?",
        4,
    )

    assert r["passages"] == []
    assert r["aspect"] == "soil preparation" and r["aspect_unmet"]


def test_soil_health_question_keeps_improvement_actions_and_drops_caveats():
    action = (
        "Green manure can improve soil structure and fertility. "
        "Green manure can be incorporated into the soil through plowing or composting."
    )
    caveat = (
        "However, improper incorporation timing or excessive use may disrupt soil balance."
    )
    unrelated = {"text": "Tomato plants were irrigated once every two days."}
    table = {
        "text": "Tomato waste compost | 3 years | Soil total nitrogen increased by 125% | study"
    }
    question = "What can I do to improve my soil health naturally?"
    kept, aspect = aspect_filter(
        question, [unrelated, table, {"text": f"{action} {caveat}"}])

    from sawvial.index.passages import _question_focused_evidence

    assert aspect == "soil health" and len(kept) == 1
    context = _question_focused_evidence(question, aspect, kept[0]["text"])
    assert "improve soil structure" in context
    assert "incorporated into the soil" in context
    assert "However" not in context


def test_observed_soil_class_is_not_mistaken_for_a_recommendation():
    observed_soil = "Tomato fields in the study had sandy clay loam soil. Soil pH and nutrients were measured."
    r = retrieve_passages(_local_bundle(observed_soil), "Which soil is good for growing tomatoes?", 4)
    assert r["passages"] == [] and r["aspect_unmet"]


def test_explicit_soil_measurement_question_can_retrieve_measurement_evidence():
    measurements = (
        "Soil from tomato rhizospheres was analyzed after treatment. Soil pH, organic matter, "
        "temperature, available potassium, phosphorus, and nitrogen were measured."
    )
    r = retrieve_passages(_local_bundle(measurements), "What soil pH was measured for tomatoes?", 4)
    assert r["passages"] and r["aspect"] == "soil suitability"


def test_aspect_filter_searches_beyond_top_k_before_truncating(monkeypatch):
    from sawvial.index import passages as passage_module

    def hit(uid, text):
        return {
            "knowledge_unit_id": uid, "evidence": text,
            "context": {"crop": ["tomato"]}, "source": {"title": "A study"},
            "provenance": {"document_id": uid, "page": 1, "section": "results"},
            "finding": None, "recommendation": None, "structured_facts": [],
            "validation_status": "validated", "score": 1.0,
        }

    irrelevant = hit(
        "SWM_000001",
        "Tomato soil pH and organic matter were measured during the growing study.",
    )
    suitable = hit(
        "SWM_000002",
        "Tomato grows best in well drained sandy loam soil.",
    )
    monkeypatch.setattr(passage_module, "retrieve", lambda *args, **kwargs: [irrelevant] * 4 + [suitable])

    r = passage_module.retrieve_passages({}, "Which soil is good for growing tomatoes?", 1)
    assert [p["id"] for p in r["passages"]] == ["SWM_000002"]


def test_other_questions_about_the_same_crop_still_use_the_irrigation_passage():
    r = retrieve_passages(_local_bundle(IRRIGATION_ONLY), "How much water does tomato need?", 4)
    assert len(r["passages"]) == 1 and r["aspect"] == "water requirement"


def test_common_farmer_wording_filters_unrelated_passages():
    cases = [
        ("How often should I water tomato plants?", "water requirement",
         "Tomato plants were watered once every two days based on crop water needs."),
        ("How much sunlight do tomato plants need?", "light requirement",
         "Tomato plants require sunlight for healthy growth."),
        ("How far apart should tomato plants be spaced?", "plant spacing",
         "Tomato plants were spaced 50 cm apart."),
        ("When should I transplant tomato seedlings?", "planting time",
         "Tomato seedlings were transplanted during the early planting season."),
        ("How deep should I plant potato seed pieces?", "planting depth",
         "Potato seed pieces were planted at a depth of 10 cm."),
        ("When should I harvest potatoes?", "harvest timing",
         "Potato tubers were harvested at maturity."),
        ("What causes buttoning in cauliflower?", "cauliflower buttoning",
         "Cauliflower buttoning can occur when curd development is interrupted."),
    ]
    unrelated = {"text": "Figure 3. Mean plant height of crop plants across experimental locations."}
    for question, expected_aspect, relevant in cases:
        kept, aspect = aspect_filter(question, [unrelated, {"text": relevant}])
        assert aspect == expected_aspect and [p["text"] for p in kept] == [relevant]


def test_specific_soil_problem_aspects_precede_broad_soil_rules():
    from sawvial.query_understanding import understand_question

    cases = [
        (
            "My soil becomes hard and crusty when it dries, and rainwater runs off instead "
            "of soaking in. What might be causing this, and how can I improve it?",
            "soil_crusting",
            "Crusting and sealing is encountered during early crop growth; shallow tillage "
            "can break up the crust and improve infiltration.",
        ),
        (
            "My soil test shows a pH of 5.2, and my crop is growing poorly. How can I confirm "
            "whether soil acidity is the problem?",
            "soil_acidity",
            "Soil acidity can affect crop growth, and soil pH was measured in the field study.",
        ),
    ]
    for question, expected_aspect, relevant in cases:
        retrieval_query = understand_question(question).rewritten_query
        unrelated = {"text": "Compost can improve soil health and structure."}
        kept, aspect = aspect_filter(retrieval_query, [unrelated, {"text": relevant}])
        assert aspect == expected_aspect
        assert [p["text"] for p in kept] == [relevant]


def test_specific_problem_query_skips_generic_soil_health_expansion(monkeypatch):
    from sawvial.index import passages as passage_module
    from sawvial.query_understanding import understand_question

    question = (
        "My soil becomes hard and crusty when it dries, and rainwater runs off instead "
        "of soaking in. What might be causing this, and how can I improve it?"
    )
    retrieval_query = understand_question(question).rewritten_query
    captured = {}

    def retrieve(_bundle, _embedder, query, top_k, crops=None):
        captured["query"] = query
        return []

    monkeypatch.setattr(passage_module, "retrieve", retrieve)
    passage_module.retrieve_passages({}, retrieval_query, 4)

    assert "green manure compost biochar" not in captured["query"]
    assert "soil crusting surface crust" in captured["query"]


def test_when_to_water_requires_irrigation_schedule_not_spray_evidence():
    pest_spray = {
        "text": "At the initial crop growth stage, leaf miner was controlled by spraying "
                "monocrotophos at 2 ml per litre of water."
    }
    irrigation = {"text": "Tomato plants were irrigated once every two days."}

    kept, aspect = aspect_filter(
        "When should I water my tomato plants?",
        [pest_spray, irrigation],
    )

    assert aspect == "water requirement" and kept == [irrigation]


def test_transplant_spacing_is_not_mistaken_for_planting_time():
    from sawvial.index.passages import _question_focused_evidence

    spacing_only = {"text": "Tomato seedlings were transplanted at a spacing of 60 x 45 cm."}
    timing = {"text": "Tomato seedlings were transplanted during the early planting season."}

    kept, aspect = aspect_filter("When should tomato seedlings be transplanted?", [spacing_only, timing])

    assert aspect == "planting time" and kept == [timing]
    assert _question_focused_evidence(
        "When should tomato seedlings be transplanted?", aspect, timing["text"]
    ) == "A study transplanted seedlings during the early planting season."


def test_planting_date_matches_explicit_day_and_month():
    from sawvial.index.passages import _question_focused_evidence

    treatment_timing = {
        "id": "treatment",
        "text": "The application was made at 75 and 160 days after sowing and increased tomato yield.",
    }
    transplant_date = {
        "id": "transplant-date",
        "text": "The results showed that early transplanting on 15th March led to the highest yield.",
    }

    kept, aspect = aspect_filter("When should I plant tomatoes?", [treatment_timing, transplant_date])
    assert aspect == "planting time" and [p["id"] for p in kept] == ["transplant-date"]
    assert _question_focused_evidence(
        "When should I plant tomatoes?", aspect, transplant_date["text"]
    ) == "A study transplanted seedlings on 15th March."

    relative_date = {"id": "relative-date", "text": "Tomato seedlings were transplanted 30 days after sowing."}
    kept, aspect = aspect_filter("When should I plant tomatoes?", [treatment_timing, relative_date])
    assert aspect == "planting time" and [p["id"] for p in kept] == ["relative-date"]


def test_month_followup_requires_a_calendar_month_not_days_after_sowing():
    treatment_timing = {
        "id": "treatment",
        "text": "The application was made at 75 and 160 days after sowing and increased tomato yield.",
    }
    transplant_date = {
        "id": "transplant-date",
        "text": "The results showed that early transplanting on 15th March led to the highest yield.",
    }

    kept, aspect = aspect_filter(
        "When should I plant tomatoes? In which month?",
        [treatment_timing, transplant_date],
    )

    assert aspect == "planting month" and [p["id"] for p in kept] == ["transplant-date"]


def test_water_frequency_requires_a_repeating_schedule():
    schedule = {"text": "Potato irrigation was applied once in every two days."}
    cutoff = {"text": "Stop irrigation about 10 days before dehaulming potatoes."}
    one_time = {"text": "Potato irrigation was applied once immediately after planting."}

    kept, aspect = aspect_filter("How often should I water potatoes?", [schedule, cutoff, one_time])

    assert aspect == "water requirement" and kept == [schedule]


def test_water_amount_requires_a_measured_quantity():
    schedule_only = {"text": "Potato irrigation was applied once in every two days."}
    generic = {
        "text": "Providing the required amount of water is important for potato production."
    }
    measured = {"text": "The potato irrigation water requirement was 350 mm."}
    measured_range = {
        "text": "Potatoes received 250 to 300 millimeters of irrigation water during the trial."
    }
    approximate = {
        "text": "The tomato irrigation water requirement was several hundred mm."
    }

    kept, aspect = aspect_filter(
        "How much water do potatoes need?",
        [schedule_only, generic, measured, measured_range, approximate],
    )

    assert aspect == "water requirement" and kept == [measured, measured_range, approximate]


def test_harvest_timing_rejects_planting_dates_and_passing_harvest_mentions():
    planting = {"text": "Potatoes were planted in November. Harvest yield was compared by treatment."}
    harvest = {"text": "Potato tubers were harvested at maturity."}

    kept, aspect = aspect_filter("When should I harvest potatoes?", [planting, harvest])

    assert aspect == "harvest timing" and kept == [harvest]


def test_soil_type_context_omits_unrequested_chemical_values():
    r = retrieve_passages(_local_bundle(SOIL_TEXT), "Which soil is best for growing tomatoes?", 4)

    context = format_context(r["passages"])

    assert "sandy loam" in context
    assert "pH" not in context and "six and seven" not in context


def test_adjacent_soil_suitability_and_graph_retrieval_find_field_evidence():
    observed_then_explained = (
        "Tomato was grown in sandy clay loam soil in the farmer's field. "
        "It is suitable for cultivation, although low rainfall and high evaporation "
        "made the soil saline."
    )
    distractors = [
        f"Tomato soil pH and available nutrients were measured after treatment {i}. "
        "The study compared irrigation and plant growth under experimental conditions."
        for i in range(24)
    ]

    r = retrieve_passages(
        _local_bundle(*distractors, observed_then_explained),
        "Which soil is better for growth of tomatoes?",
        3,
    )

    assert r["aspect"] == "soil suitability" and len(r["passages"]) == 1
    passage = r["passages"][0]
    assert passage["text"] == observed_then_explained
    assert passage["graph_match"] is True
    assert "sandy clay loam" in passage["answer_context"]
    assert "saline" not in passage["answer_context"]


def test_water_frequency_context_excludes_unrelated_harvest_sentences():
    text = (
        "Tomato plants were watered once every two days. "
        "Tomato fruits were harvested manually at their maturity stage."
    )
    r = retrieve_passages(_local_bundle(text), "How often should I water tomato plants?", 4)

    context = format_context(r["passages"])

    assert "once every two days" in context
    assert "harvested manually" not in context


def test_distance_question_requires_a_measured_spacing():
    qualitative = {"text": "Potato crops need enough intra-row and inter-row spacing."}
    measured = {"text": "Potato plants were spaced 30 cm apart."}

    kept, aspect = aspect_filter("How far apart should I plant potatoes?", [qualitative, measured])

    assert aspect == "plant spacing" and kept == [measured]


def test_spacing_context_removes_unrelated_measurements():
    text = (
        "Maximum tomato leaf length was 65.66 cm where plants were spaced at "
        "60 cm x 45 cm in the study."
    )
    r = retrieve_passages(_local_bundle(text), "How far apart should I plant tomatoes?", 4)

    context = format_context(r["passages"])

    assert "60 x 45 cm" in context
    assert "65.66" not in context


def test_planting_depth_does_not_match_plant_height():
    height = {"text": "Potato plants were about 8-10 cm tall after planting."}
    depth = {"text": "Potato seed pieces were placed at a depth of 5-7 cm."}

    kept, aspect = aspect_filter("How deep should I plant potato seed pieces?", [height, depth])

    assert aspect == "planting depth" and kept == [depth]
