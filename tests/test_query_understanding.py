from sawvial.query_understanding import understand_question


def test_water_staying_after_irrigation_is_waterlogging_not_deficit():
    plan = understand_question(
        "Water remains in the field for 1-2 days after irrigation, and lower leaves turn yellow."
    )

    assert plan.primary_problem == "waterlogging"
    assert "drainage" in plan.subdomains
    assert "water_deficit" not in plan.problems
    assert plan.symptoms == ["leaf_yellowing"]
    assert plan.conditions["duration"] == "1-2 days"
    assert plan.conditions["following_event"] == "irrigation"
    assert "waterlogging" in plan.rewritten_query


def test_low_soil_ph_is_classified_as_possible_acidity():
    plan = understand_question("Soil pH is 5.2; is acidity affecting crop growth?")

    assert plan.conditions["soil_pH"] == "5.2"
    assert plan.primary_problem == "soil_acidity"
    assert plan.intent == "diagnosis"


def test_crop_and_tamil_nadu_are_preserved_from_a_clarification_reply():
    plan = understand_question(
        "My soil pH is 5.2 and acidity may be affecting growth. Potato in Tamil Nadu"
    )

    assert plan.crops == ["potato"]
    assert plan.conditions["region"] == "Tamil Nadu"
    assert plan.primary_aspect == "soil_acidity"


def test_diagnostic_intent_takes_priority_over_growing_word():
    plan = understand_question(
        "My soil test shows a pH of 5.2, and my crop is growing poorly. "
        "How can I confirm whether soil acidity is the problem?"
    )

    assert plan.primary_problem == "soil_acidity"
    assert plan.intent == "diagnosis"


def test_potato_how_to_grow_is_cultivation_intent():
    plan = understand_question("How should I grow potatoes?")

    assert plan.crops == ["potato"]
    assert plan.intent == "cultivation"
    assert plan.domain == "crop_production"


def test_yield_question_with_salinity_context_is_not_misclassified_as_soil_preparation():
    plan = understand_question(
        "My tomato field is in an arid area with saline soil; "
        "can biochar help improve plant growth and yield?"
    )

    assert plan.intent == "yield_improvement"
    assert plan.primary_aspect == "yield_improvement"
    assert "soil_preparation" not in plan.subdomains


def test_water_management_for_fruit_production_decomposes_both_aspects():
    plan = understand_question("How can better water management increase fruit production?")

    assert plan.intent == "yield_improvement"
    assert plan.primary_aspect == "water_yield_management"
    assert {"irrigation", "yield_improvement"} <= set(plan.subdomains)
    assert plan.subqueries and "fruit production" in plan.subqueries[0]


def test_crop_specific_acidity_and_fruit_questions_request_missing_crop_context():
    acidity = understand_question(
        "My soil test shows pH 5.2, and my crop is growing poorly. "
        "How can I confirm whether soil acidity is the problem?"
    )
    fruit = understand_question("How can I increase fruit production using better water management?")

    assert acidity.clarification and "Which crop and region" in acidity.clarification
    assert fruit.clarification and "Which fruit crop and region" in fruit.clarification


def test_crop_unspecified_waterlogging_diagnosis_requests_relevant_context():
    plan = understand_question(
        "Water stays in my field for a day or two after irrigation, and the lower leaves "
        "are turning yellow. What should I check first?"
    )

    assert plan.primary_aspect == "waterlogging"
    assert plan.clarification
    assert "Which crop and region" in plan.clarification
    assert "soil type" in plan.clarification


def test_dry_crusting_with_runoff_is_detected():
    plan = understand_question(
        "Soil becomes hard when dry and rainwater runs off instead of infiltrating."
    )

    assert "soil_crusting" in plan.problems
    assert "runoff_infiltration" in plan.problems
    assert "soil crusting" in plan.rewritten_query


def test_dry_soil_moisture_retention_is_not_misread_as_water_deficit():
    plan = understand_question(
        "My soil is dry, and I want to improve soil moisture retention and infiltration."
    )

    assert "water_deficit" not in plan.problems
    assert "runoff_infiltration" in plan.problems
    assert plan.primary_aspect == "runoff_infiltration"
    assert "infiltration" in plan.rewritten_query


def test_sandy_soil_wilting_is_soil_moisture_management():
    plan = understand_question(
        "My soil is sandy and dries out quickly. My vegetable plants wilt "
        "between waterings. How can I manage the soil moisture?"
    )

    assert "soil_moisture_management" in plan.problems
    assert plan.primary_aspect == "soil_moisture_management"
    assert "mulch" in plan.rewritten_query


def test_fertilizer_burn_signs_are_classified_as_fertilizer_injury():
    plan = understand_question(
        "After applying fertilizer, leaf edges turned brown and a white crust "
        "appeared on the soil. What might have happened?"
    )

    assert "fertilizer_injury" in plan.problems
    assert plan.primary_aspect == "fertilizer_injury"
    assert "salt" in plan.rewritten_query


def test_tomato_leaf_curl_with_insects_is_classified_as_plant_pest():
    plan = understand_question(
        "My tomato leaves are curling, and I see small insects underneath them."
    )

    assert plan.crops == ["tomato"]
    assert "plant_pest" in plan.problems
    assert plan.primary_aspect == "plant_pest"
    assert plan.symptoms == ["leaf_curl", "insect_presence"]
    assert "whiteflies" in plan.rewritten_query
    assert plan.clarification and "clear photo" in plan.clarification


def test_common_voice_transcription_errors_are_normalized():
    plan = understand_question("Water loging and poor drainge are a problem.")

    assert "waterlogging" in plan.problems
    assert "drainage" in plan.problems


def test_vague_diagnosis_requests_clarifying_details():
    plan = understand_question("What is wrong with my crop?")

    assert plan.clarification
    assert plan.problems == []
