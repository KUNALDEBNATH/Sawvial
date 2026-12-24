from sawvial import grounding as g

P = [{"id": "SWM_000001", "document_id": "d1", "text": "Drip irrigation increased water-use efficiency by 24% compared with flood irrigation in cotton during the kharif season."},
     {"id": "SWM_000002", "document_id": "d2", "text": "Mulching with straw reduced soil evaporation and conserved moisture in wheat fields."}]


def test_supported_sentence_passes():
    a = g.assess("Drip irrigation raised water use efficiency by 24% over flood irrigation in cotton [SWM_000001].", P)
    assert a["n_claims"] == 1 and a["n_supported"] == 1 and not a["invalid_citations"]


def test_fabricated_id_is_rejected_and_reported():
    a = g.assess("Biochar is great for every crop [SWM_999999].", P)
    assert a["invalid_citations"] == ["SWM_999999"] and a["n_supported"] == 0
    assert g.compose_supported_answer(a) == ("", [])


def test_uncited_claim_not_supported():
    a = g.assess("Cotton needs a lot of water in summer.", P)
    assert a["sentences"][0]["reason"] == "no_citation" and a["n_supported"] == 0


def test_invented_number_is_rejected():
    a = g.assess("Mulching cut evaporation by 60% in wheat [SWM_000002].", P)
    assert not a["sentences"][0]["supported"] and a["sentences"][0]["reason"].startswith("number_not_in_evidence")


def test_citation_to_wrong_passage_is_rejected():
    a = g.assess("Drip irrigation raised water use efficiency by 24% in cotton [SWM_000002].", P)
    assert not a["sentences"][0]["supported"]


def test_only_supported_sentences_survive_and_ids_are_real():
    raw = ("Drip irrigation raised water use efficiency by 24% over flood irrigation in cotton [SWM_000001]. "
           "Plant trees for shade [SWM_000001]. Unrelated [SWM_999999].")
    text, ids = g.compose_supported_answer(g.assess(raw, P))
    assert "trees" not in text and "[SWM" not in text and ids == ["SWM_000001"]


def test_each_clause_needs_its_own_evidence_support():
    raw = (
        "Drip irrigation improved water-use efficiency in cotton and eliminated pest attacks "
        "[SWM_000001]."
    )

    report = g.assess(raw, P)

    assert report["n_claims"] == 2 and report["n_supported"] == 1
    assert report["sentences"][0]["supporting_ids"] == ["SWM_000001"]
    assert not report["sentences"][1]["supported"]
    assert g.compose_supported_answer(report) == ("", [])


def test_compound_claims_must_each_be_supported_by_a_single_cited_passage():
    raw = (
        "Drip irrigation raised water use efficiency by 24% over flood irrigation in cotton "
        "[SWM_000001] and mulching with straw reduced soil evaporation and conserved moisture "
        "in wheat fields [SWM_000002]."
    )

    report = g.assess(raw, P)
    text, ids = g.compose_supported_answer(report)

    assert report["n_claims"] == 3 and report["n_supported"] == 3
    assert "mulching with straw" in text and ids == ["SWM_000001", "SWM_000002"]


def test_refusal_is_not_a_claim():
    a = g.assess("The provided sources do not contain enough information to answer this question.", P)
    assert a["is_refusal"] and a["n_claims"] == 0


def test_generation_prompt_requires_sentence_level_citations():
    from llm.common import SYSTEM_PROMPT, make_user_prompt

    feedback_prompt = make_user_prompt("source text", "question", feedback="previous answer had uncited claims")

    assert "citation at the end of a paragraph does not support earlier sentences" in SYSTEM_PROMPT
    assert "correct record id at the end of every factual sentence" in feedback_prompt


def test_extractive_answer_is_verbatim_and_none_when_unrelated():
    out = g.extractive_answer("effect of drip irrigation on water use efficiency in cotton", P)
    assert out and "24%" in out[0] and out[1]["id"] == "SWM_000001"
    assert g.extractive_answer("tractor engine maintenance schedule", P) is None


def test_evidence_excerpt_is_complete_cited_and_explicitly_partial():
    passage = {
        "id": "SWR_123456",
        "title": "Tomato cultivation guide",
        "text": "Tomato cultivation uses raised beds for planting.",
        "answer_context": "Tomato cultivation uses raised beds for planting.",
        "score": 0.5,
    }

    answer, source = g.evidence_excerpt_answer("How do I grow tomatoes?", [passage])
    report = g.assess(answer, [source])
    completeness = g.assess_answer_completeness("How do I grow tomatoes?", answer)

    assert answer == "Tomato cultivation uses raised beds for planting. [SWR_123456]"
    assert report["n_supported"] == report["n_claims"] == 1
    assert not completeness["complete"]
    assert g.evidence_excerpt_answer(
        "How do I grow tomatoes?",
        [{**passage, "text": "Tomato cultivation under protected conditions",
          "answer_context": "Tomato cultivation under protected conditions"}],
    ) is None


def test_evidence_excerpt_keeps_author_abbreviation_with_complete_sentence():
    evidence = (
        "Nitrogen, as an essential nutrient, is vital for crops to grow, especially in "
        "greenhouse tomato cultivation (Ren et al. 2022)."
    )
    passage = {
        "id": "SWR_013239",
        "title": "Tomato cultivation research",
        "text": evidence,
        "answer_context": evidence,
    }

    answer, _source = g.evidence_excerpt_answer("How do I grow tomatoes?", [passage])

    assert g.split_sentences(evidence) == [evidence]
    assert answer == f"{evidence} [SWR_013239]"


def test_fallbacks_never_present_a_title_citation_as_an_answer():
    title = "A lysimetric study at Ludhiana for weather based irrigation scheduling for kharif maize - Variety Vijay"
    passage = {
        "id": "SWR_007671",
        "title": title,
        "text": f"�{title}�, MAUSAM, vol. 32, no. 3, pp. 273-276, Jul. 1981, doi: 10.54302/mausam.v32i3.3380.",
        "answer_context": f"�{title}�, MAUSAM, vol. 32, no. 3, pp. 273-276, Jul. 1981, doi: 10.54302/mausam.v32i3.3380.",
    }

    question = "What result did the study report about drip irrigation in maize during kharif?"

    assert g.extractive_answer(question, [passage]) is None
    assert g.excerpt_answer([passage]) is None
    assert g.focused_evidence_answer([passage]) is None


def test_fallback_skips_a_citation_title_when_real_evidence_follows():
    title = "A lysimetric study at Ludhiana for weather based irrigation scheduling for kharif maize - Variety Vijay"
    evidence = (
        "The seasonal march of evapotranspiration of kharif maize in relation to pan evaporation, "
        "rainfall and irrigation at Ludhiana in 1977 and 1978 is presented."
    )
    passage = {"id": "SWR_007668", "title": title, "text": f"{title}. {evidence}"}

    result = g.excerpt_answer([passage])

    assert result and evidence in result[0]
    assert title not in result[0]


def test_focused_evidence_fallback_uses_only_question_filtered_context():
    passage = {
        "id": "SWM_000123",
        "text": "Potato seed pieces were placed at a depth of 5-7 cm from the top of ridges.",
        "answer_context": "The source reports a planting depth of 5-7 cm.",
    }

    answer, source = g.focused_evidence_answer([passage])
    report = g.assess(f"{answer} [SWM_000123]", [passage])

    assert source["id"] == "SWM_000123"
    assert "5-7 cm" in answer
    assert report["n_supported"] == 1


def test_grounding_rejects_other_findings_from_the_same_retrieved_chunk():
    passage = {
        "id": "SWM_012269",
        "text": (
            "Incorporating leguminous green manure increased tomato fruit yield by 10%-30% "
            "relative to animal manure alone. Green manure increased soil microbial biomass "
            "carbon and nitrogen by 20.0% and 18.5%."
        ),
        "answer_context": (
            "Incorporating leguminous green manure increased tomato fruit yield by 10%-30% "
            "relative to animal manure alone."
        ),
        "strict_answer_context": True,
    }

    relevant = g.assess("Leguminous green manure increased tomato fruit yield [SWM_012269].", [passage])
    unrelated = g.assess("Green manure increased soil microbial biomass [SWM_012269].", [passage])

    assert relevant["n_supported"] == 1
    assert unrelated["n_supported"] == 0


def test_evidence_level():
    assert g.evidence_level(["SWM_000001"], P) == "single_source"
    assert g.evidence_level(["SWM_000001", "SWM_000002"], P) == "multiple_sources"


def test_question_relevance_rejects_same_crop_but_wrong_problem():
    result = g.assess_question_relevance(
        "Water remains in the field after irrigation and lower leaves turn yellow.",
        [{"id": "A_1", "score": 0.8,
          "text": "Tomato irrigation scheduling increased water use efficiency in the field."}],
    )

    assert not result["sufficient"]
    assert not result["checks"][0]["problem_match"]


def test_question_relevance_checks_crop_problem_and_intent_separately():
    result = g.assess_question_relevance(
        "How should I grow potatoes?",
        [{"id": "A_1", "score": 0.7,
          "text": "Potato seed tubers should be planted in prepared soil."}],
    )

    assert result["sufficient"]
    assert result["checks"][0]["crop_match"]
    assert result["checks"][0]["problem_match"]
    assert result["checks"][0]["intent_match"]


def test_tomato_pest_evidence_must_link_the_reported_leaf_curl_and_insects():
    question = (
        "If my tomato leaves curl and I find tiny insects underneath, "
        "how can I identify the pest and manage it safely?"
    )
    treatment_ranking = {
        "id": "SWM_018493",
        "title": "Integrated pest management in tomato",
        "text": (
            "T1 > T3 > T6 > T2 > T4 > T5 was the order of performance "
            "for sucking pests, leaf feeders, and borers."
        ),
    }
    linked_evidence = {
        "id": "SWM_000001",
        "title": "Tomato leaf curl and whitefly",
        "text": (
            "Whiteflies can transmit tomato leaf curl virus. Avoid pesticide spraying "
            "until the pest is confirmed, and follow label directions if treatment is needed."
        ),
    }

    unrelated = g.assess_question_relevance(question, [treatment_ranking])
    relevant = g.assess_question_relevance(question, [linked_evidence])

    assert not unrelated["sufficient"]
    assert not unrelated["checks"][0]["symptoms_match"]
    assert relevant["sufficient"]

    bad_answer = g.assess_answer_completeness(question, treatment_ranking["text"])
    good_answer = g.assess_answer_completeness(question, linked_evidence["text"])
    assert not bad_answer["complete"]
    assert {"pest_identification", "symptom_and_pest_link", "safe_management"} <= set(
        bad_answer["missing_facets"]
    )
    assert good_answer["complete"]


def test_chilli_cultivation_relevance_requires_the_requested_soil_texture():
    question = "hey buddy how to grow Chilli properly in sandy soil"
    fertilizer_calculation = {
        "id": "SWM_001735",
        "title": "Balanced Nutrient Recommendations for Dry Chilli",
        "text": (
            "Initial soil data, dry chilli yield, plant biomass yield and nutrient uptake "
            "were used to calculate fertilizer adjustment equations."
        ),
    }
    sandy_loam_cultivation = {
        "id": "SWM_001559",
        "title": "Chilli cultivation in sandy loam",
        "text": (
            "Chilli seedlings were transplanted into sandy loam soil and the crop was irrigated."
        ),
    }

    unrelated = g.assess_question_relevance(question, [fertilizer_calculation])
    relevant = g.assess_question_relevance(question, [sandy_loam_cultivation])

    assert not unrelated["sufficient"]
    assert not unrelated["checks"][0]["intent_match"]
    assert not unrelated["checks"][0]["soil_type_match"]
    assert relevant["sufficient"]
    assert relevant["checks"][0]["soil_type_match"]


def test_official_chilli_guidance_for_another_soil_is_context_only():
    question = "How do I grow chilli properly in sandy soil?"
    passage = {
        "id": "SWR_000001",
        "origin": "web",
        "source_type": "official_guidance",
        "trust_tier": "official",
        "text": (
            "Chilli seeds should be sown in a nursery. Well drained loamy soils "
            "rich in organic matter with pH range 6.5-7.5."
        ),
    }

    result = g.assess_question_relevance(question, [passage])
    answer = g.soil_type_context_answer(question, [{
        **passage,
        "url": "https://agritech.tnau.ac.in/horticulture/chilli.html",
        "title": "Horticulture :: Vegetables :: Chilli",
    }])

    assert not result["sufficient"]
    assert result["context_only_passage_ids"] == ["SWR_000001"]
    assert result["checks"][0]["soil_type_context_only"]
    assert answer is not None
    assert "Well drained loamy soils" in answer[0]
    assert "does not establish" in answer[0]
    assert "[SWR_000001]" in answer[0]


def test_answer_completeness_is_separate_from_claim_grounding():
    question = "How can better water management increase fruit production?"

    assert not g.assess_answer_completeness(question, "Water management can help crops.")["complete"]
    assert not g.assess_answer_completeness(
        question, "Better irrigation management can increase fruit production."
    )["complete"]
    result = g.assess_answer_completeness(
        question, "Use drip irrigation scheduled from soil moisture measurements to support fruit production."
    )

    assert result["complete"]
    assert result["required_facets"] == [
        "specific_water_management_action", "fruit_or_yield_response"
    ]


def test_official_waterlogging_evidence_is_usable_for_the_reported_field_problem():
    result = g.assess_question_relevance(
        "Water stays in my field after irrigation, lower leaves turn yellow. "
        "What should I check first?",
        [{
            "id": "SWR_000001",
            "origin": "web",
            "source_type": "official_guidance",
            "trust_tier": "official",
            "text": "Closed sub-surface drainage can ameliorate waterlogging in a canal command area.",
        }],
    )

    assert result["sufficient"]
    assert result["checks"][0]["problem_match"]
    assert result["checks"][0]["symptoms_match"]
    assert result["checks"][0]["diagnostic_method_match"]


def test_waterlogging_limited_fallback_is_cited_and_actionable():
    passage = {
        "id": "SWR_000001",
        "title": "Closed sub-surface drainage to ameliorate waterlogging",
        "text": "Closed sub-surface drainage can ameliorate waterlogging and salinity.",
        "finding": "Waterlogging and surface ponding have destroyed natural wetland environments.",
    }
    candidate = g.evidence_limited_follow_up(
        "Water stays in my field after irrigation, lower leaves turn yellow. "
        "What should I check first?",
        [passage],
    )

    assert candidate is not None
    answer, cited = candidate
    assert "[SWR_000001]" in answer
    assert "Check field drainage" in answer
    assert cited["id"] == "SWR_000001"


def test_regional_rice_drainage_study_is_limited_to_context_not_field_diagnosis():
    question = (
        "Rice in the Coimbatore region of Tamil Nadu grows in clayey soil. "
        "Water remains after irrigation and lower leaves are yellow. "
        "How can I check waterlogging, poor drainage, or salinity?"
    )
    passage = {
        "id": "SWR_000002",
        "origin": "web",
        "source_type": "research_paper",
        "trust_tier": "reputable",
        "title": "Underground tile drainage for rice in wetland sodic soil",
        "text": (
            "A study was conducted at the Soil Salinity Research Centre, Trichy during 1986-1988 "
            "to evaluate sub-surface drainage in wet land sodic soil using rice."
        ),
    }
    saline_soil_paper = {
        "id": "SWR_000003",
        "source_type": "research_paper",
        "title": "Rice growth and yield formation in heterogeneous sodic and saline-sodic soils",
        "text": "Rice growth is affected by heterogeneous saline-sodic soils.",
    }

    relevance = g.assess_question_relevance(question, [passage])
    fallback = g.evidence_limited_follow_up(question, [saline_soil_paper, passage])

    assert relevance["sufficient"]
    assert fallback is not None
    answer, source = fallback
    assert "[SWR_000002]" in answer
    assert "from Trichy" in answer
    assert "not direct verification for your field in Coimbatore, Tamil Nadu" in answer
    assert "does not prove harmful waterlogging" in answer
    assert "Yellow lower leaves are not specific to one cause" in answer
    assert answer.index("measure the water depth") < answer.index("tested locally")
    assert "electrical conductivity (EC)" in answer
    assert source["id"] == "SWR_000002"

    trichy_question = question.replace("Coimbatore", "Trichy")
    trichy_fallback = g.evidence_limited_follow_up(trichy_question, [passage])
    assert trichy_fallback is not None
    assert "relevant local context" in trichy_fallback[0]
    assert "Coimbatore" not in trichy_fallback[0]


def test_diagnostic_relevance_requires_the_questioned_symptom_and_a_check():
    question = (
        "Water stays in my field after irrigation, lower leaves turn yellow. "
        "What should I check first?"
    )
    topical_only = g.assess_question_relevance(question, [{
        "id": "A_1",
        "text": "Waterlogging can occur where excess water accumulates in fields.",
    }])
    diagnostic = g.assess_question_relevance(question, [{
        "id": "A_2",
        "text": (
            "Waterlogged soil can cause yellow leaves; inspect the roots and drainage "
            "in low areas of the field."
        ),
    }])

    assert not topical_only["sufficient"]
    assert not topical_only["checks"][0]["symptoms_match"]
    assert not topical_only["checks"][0]["diagnostic_method_match"]
    assert diagnostic["sufficient"]


def test_soil_acidity_relevance_requires_a_confirmation_method():
    question = (
        "My soil test shows pH 5.2, and my crop is growing poorly. "
        "How can I confirm whether soil acidity is the problem?"
    )
    topical_only = g.assess_question_relevance(question, [{
        "id": "A_1",
        "text": "Soil acidity can reduce crop growth and cause aluminum toxicity.",
    }])
    diagnostic = g.assess_question_relevance(question, [{
        "id": "A_2",
        "text": "A soil test measures pH and exchangeable aluminum to diagnose soil acidity.",
    }])

    assert not topical_only["sufficient"]
    assert not topical_only["checks"][0]["diagnostic_method_match"]
    assert diagnostic["sufficient"]


def test_soil_acidity_threshold_is_diagnostic_evidence():
    question = (
        "My soil test shows pH 5.2, and my crop is growing poorly. "
        "How can I confirm whether soil acidity is the problem?"
    )
    result = g.assess_question_relevance(question, [{
        "id": "ICAR_1",
        "text": (
            "Problematic acid soils in India have pH below 5.5. High aluminum "
            "availability in these soils can restrict root growth and water and nutrient uptake."
        ),
    }])

    assert result["sufficient"]
    assert result["checks"][0]["diagnostic_method_match"]


def test_soil_pH_effects_study_is_not_a_diagnostic_method():
    question = (
        "My soil test shows pH 5.2, and my crop is growing poorly. "
        "How can I confirm whether soil acidity is the problem?"
    )
    result = g.assess_question_relevance(question, [{
        "id": "SWR_000001",
        "title": "Effect of Soil pH on Ambrosia growth",
        "text": "Plant growth and reproduction changed between soil pH 5 and pH 6.",
    }])

    assert not result["sufficient"]
    assert not result["checks"][0]["diagnostic_method_match"]


def test_mars_regolith_potato_paper_is_not_farmer_cultivation_evidence():
    result = g.assess_question_relevance(
        "Tell me how we can grow potatoes in our field.",
        [{
            "id": "SWR_000002",
            "title": "Potato cultivation on Mars regolith simulant",
            "text": "Potato plants were grown in pots with a simulated regolith substrate.",
        }],
    )

    assert not result["sufficient"]
    assert not result["checks"][0]["intent_match"]


def test_soil_acidity_completeness_requires_a_confirmation_method():
    question = (
        "My crop is growing poorly. How can I confirm whether soil acidity is the problem?"
    )
    topic_only = g.assess_answer_completeness(
        question, "Soil acidity can reduce crop growth and cause aluminum toxicity."
    )
    actionable = g.assess_answer_completeness(
        question,
        "Confirm with a representative laboratory soil test and compare pH and "
        "exchangeable aluminum with the affected crop's threshold.",
    )

    assert not topic_only["complete"]
    assert "soil_diagnostic_method" in topic_only["missing_facets"]
    assert actionable["complete"]


def test_soil_acidity_completeness_uses_a_pH_result_already_in_the_question():
    question = (
        "My soil test shows pH 5.2, and my crop is growing poorly. "
        "How can I confirm whether soil acidity is the problem?"
    )
    result = g.assess_answer_completeness(
        question,
        "Problematic acid soils have pH below 5.5. At low pH, high aluminum availability "
        "can restrict root growth and uptake of water and nutrients.",
    )

    assert result["complete"]
    assert "soil_diagnostic_method" not in result["required_facets"]


def test_soil_acidity_diagnostic_excerpt_is_cited_and_threshold_specific():
    question = (
        "My soil test shows pH 5.2, and my crop is growing poorly. "
        "How can I confirm whether soil acidity is the problem?"
    )
    passage = {
        "id": "SWR_123700",
        "text": (
            "Problematic acid soils of India have pH below 5.5. At low pH, high aluminum "
            "availability can severely restrict root growth and thus, uptake of nutrients and water."
        ),
    }

    excerpt = g.soil_acidity_diagnostic_excerpt(question, [passage])

    assert excerpt is not None
    answer, source = excerpt
    assessment = g.assess(answer, [passage])
    assert source is passage
    assert "pH below 5.5" in answer and "root growth" in answer
    assert assessment["n_supported"] == 2
    assert not assessment["invalid_citations"]
    assert g.assess_answer_completeness(question, answer)["complete"]


def test_soil_acidity_diagnostic_excerpt_does_not_apply_above_threshold():
    question = (
        "My soil test shows pH 6.2, and my crop is growing poorly. "
        "How can I confirm whether soil acidity is the problem?"
    )
    passage = {
        "id": "SWR_123701",
        "text": (
            "Problematic acid soils of India have pH below 5.5. At low pH, high aluminum "
            "availability can severely restrict root growth and thus, uptake of nutrients and water."
        ),
    }

    assert g.soil_acidity_diagnostic_excerpt(question, [passage]) is None


def test_generic_soil_acidity_evidence_can_support_a_crop_context():
    question = (
        "My potato crop is growing poorly and the soil pH is 5.2. "
        "Could soil acidity be contributing?"
    )
    passage = {
        "id": "SWR_123702",
        "text": (
            "Problematic acid soils of India have pH below 5.5. At low pH, high aluminum "
            "availability can severely restrict root growth and thus, uptake of nutrients and water."
        ),
    }

    relevance = g.assess_question_relevance(question, [passage])

    assert relevance["sufficient"]
    assert not relevance["checks"][0]["crop_match"]
    assert relevance["checks"][0]["generic_soil_evidence"]


def test_general_potato_cultivation_requires_multiple_practical_facets():
    question = "Tell me how we can grow potatoes in our field."

    assert not g.assess_answer_completeness(
        question, "Weeding and earthing up potato plants is done after planting."
    )["complete"]
    complete = g.assess_answer_completeness(
        question,
        "Plant healthy potato seed tubers in prepared soil, irrigate and weed as the crop grows, "
        "and harvest after the plants mature.",
    )

    assert complete["complete"]
    without_unasked_harvest = g.assess_answer_completeness(
        question,
        "Plant potato seed tubers in prepared soil, then weed and earth up as the crop grows.",
    )
    assert without_unasked_harvest["complete"]


def test_cultivation_completeness_rejects_soil_and_plant_mentions_as_steps():
    question = "How to grow chilli properly in sandy soil?"
    fertilizer_excerpt = (
        "Initial soil data, dry chilli yield, plant biomass yield and nutrient uptake "
        "were used to calculate fertilizer adjustment equations."
    )
    complete = (
        "Plant chilli seedlings in prepared soil with a sandy loam texture, irrigate the crop, "
        "and mulch the beds."
    )

    assert not g.assess_answer_completeness(question, fertilizer_excerpt)["complete"]
    assert g.assess_answer_completeness(question, complete)["complete"]


def test_potato_evidence_fallback_cites_distinct_growing_facets():
    question = "Tell me how we can grow potatoes in our field."
    passages = [
        {
            "id": "SWM_002164",
            "text": (
                "Potato planting depth determines the time and energy the sprout requires to emerge. "
                "Tuber expansion, yield, and tuber quality are affected by planting depth."
            ),
        },
        {
            "id": "SWM_002160",
            "text": (
                "Soil/ field preparation Potato grows well at pH 5.5 to 8.5 in sandy loam. "
                "Potato crop production demands well prepared soil since expansion of tuber needs "
                "optimum textured soil and also for ease of harvesting."
            ),
        },
        {
            "id": "SWM_002234",
            "text": (
                "Weeding and earthing up of crop is done at 20-25 days after planting "
                "when potato plants are about 8-10 cm high."
            ),
        },
    ]

    result = g.cultivation_evidence_answer(question, passages)

    assert result is not None
    answer, sources = result
    assert {source["id"] for source in sources} == {
        "SWM_002160", "SWM_002164", "SWM_002234",
    }
    assert "Planting depth affects" in answer
    assert "well-prepared soil with suitable texture" in answer and "pH" not in answer
    assert g.assess_answer_completeness(question, answer)["complete"]
    assessment = g.assess(answer, passages)
    unsupported = [sentence for sentence in assessment["sentences"]
                   if not sentence["refusal"] and not sentence["supported"]]
    assert not unsupported, unsupported
    assert assessment["n_claims"] >= 3
    assert not assessment["invalid_citations"]


def test_potato_evidence_fallback_uses_available_dataset_passages_with_region_context():
    question = "How do I grow potato in Tamil Nadu?"
    passages = [
        {
            "id": "SWM_002970",
            "text": (
                "The number of generative tubers decreased with increasing planting depth. "
                "Planting potato in shallow depth results with declined marketable yield. "
                "Rapid sprout emergence is restricted by less soil moisture content."
            ),
        },
        {
            "id": "SWM_002943",
            "text": (
                "Potato grows well at pH 5.5.to 8.5 in sandy loam, sandy and clay loam soils "
                "but the best soil is with pH 6.0 to 7.0."
            ),
        },
        {
            "id": "SWM_003060",
            "text": (
                "Potato is grown as a rainfed crop in hilly areas and in plains and low-lying "
                "areas following the conventional furrow irrigation method. The first irrigation "
                "should be given 8-10 days after planting for quick and uniform emergence. "
                "Potato crop should not face moisture stress at stolon formation and tuberization."
            ),
        },
        {
            "id": "SWM_003059",
            "text": (
                "Weeding and earthing up of crop is done at 20-25 days after planting when "
                "potato plants are of about 8-10 cm height."
            ),
        },
    ]

    result = g.cultivation_evidence_answer(question, passages)

    assert result is not None
    answer, sources = result
    assert {source["id"] for source in sources} == {
        "SWM_002970", "SWM_002943", "SWM_003060", "SWM_003059",
    }
    completeness = g.assess_answer_completeness(question, answer)
    assert completeness["complete"], completeness
    assessment = g.assess(answer, passages)
    unsupported = [sentence for sentence in assessment["sentences"]
                   if not sentence["refusal"] and not sentence["supported"]]
    assert not unsupported, unsupported
    assert not assessment["invalid_citations"]


def test_soil_crusting_answer_needs_cause_and_improvement_action():
    question = (
        "Soil becomes hard and crusty when dry, and rainwater runs off instead of soaking in. "
        "What might be causing this, and how can I improve it?"
    )
    topical_only = g.assess_answer_completeness(
        question, "A soil crust can cause runoff and reduce infiltration."
    )
    practical = g.assess_answer_completeness(
        question,
        "Raindrop impact on bare soil can cause a crust that limits infiltration and runoff; "
        "retain crop residue as surface cover to protect the soil.",
    )

    assert not topical_only["complete"]
    assert practical["complete"]


def test_evidence_limited_crusting_answer_cites_action_and_requests_context():
    question = (
        "My soil becomes hard and crusty when it dries, and rainwater runs off instead "
        "of soaking in. What might be causing this, and how can I improve it?"
    )
    passage = {
        "id": "SWM_009398",
        "text": (
            "Under stress conditions, shallow tillage as an additional inter-cultivation "
            "has been found to be effective in breaking up the crust, improving infiltration."
        ),
    }

    result = g.evidence_limited_follow_up(question, [passage])

    assert result is not None
    answer, source = result
    assert source is passage
    assert "[SWM_009398]" in answer
    assert "does not establish what caused the crust" in answer
    assert "What crop and soil type" in answer
    assert g.assess_answer_completeness(question, answer)["complete"]
    assessment = g.assess(answer, [passage])
    assert assessment["n_claims"] == assessment["n_supported"] == 1


def test_waterlogging_completeness_requires_a_diagnostic_check():
    question = (
        "Water stays in my field after irrigation, and lower leaves turn yellow. "
        "What should I check first?"
    )
    topic_only = g.assess_answer_completeness(
        question, "Waterlogging can cause lower leaves to turn yellow."
    )
    practical = g.assess_answer_completeness(
        question,
        "Check drainage and inspect the roots where waterlogging and yellow leaves occur.",
    )

    assert not topic_only["complete"]
    assert "diagnostic_check" in topic_only["missing_facets"]
    assert practical["complete"]
