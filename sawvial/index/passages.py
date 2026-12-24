"""
sawvial.index.passages
======================
Turns raw retrieval hits into the *passages* the LLM sees and the API cites.
Torch-free on purpose, so it can be imported and tested without the model stack.

Crop rule: when the question names a crop, only records that actually concern that crop
(labelled in context.crop or mentioned in the evidence text) may be returned. If there
are none, ``crop_missing`` is reported and the caller must say the knowledge base has
no evidence for that crop - generic records are never substituted.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from sawvial.index.retriever import (CROP_SYNONYMS, _crop_pattern, _other_crops_near_mention,
                                     detect_crops, expand_query, query as retrieve)
from sawvial.index.soil import (SOIL_CLASSIFICATION_QUESTION, has_soil_classification_evidence,
                                has_soil_suitability_evidence, is_soil_classification_question,
                                soil_classification_context, soil_suitability_context)
from sawvial.query_understanding import aspect_evidence_match, understand_question

QUERY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "between", "by", "can", "could",
    "did", "do", "does", "during", "effect", "find", "found", "for", "from", "give",
    "how", "i", "in", "into", "is", "it", "me", "my", "of", "on", "or", "over", "report",
    "reported", "result", "results", "say", "should", "show", "source", "study", "tell",
    "the", "their", "these", "this", "those", "to", "was", "were", "what", "when", "where",
    "which", "while", "who", "why", "with", "would", "you", "your",
    "agriculture", "agricultural", "crop", "crops", "farming", "farmer", "research",
    "system", "systems", "year", "years", "about", "much", "many", "need", "use", "best",
}


def normalize_term(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("oes") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and len(word) > 4:
        return word[:-1]
    return word


def _plural(crop: str) -> str:
    if crop.endswith("y"):
        return crop[:-1] + "ies"
    if crop.endswith(("o", "ch", "sh", "x", "z", "s")):
        return crop + "es"
    return crop + "s"


def focus_crop_labeled_evidence(evidence: str, crops: List[str], requested: set) -> tuple[str, bool]:
    """For records like 'wheat: ...; rice: ...' keep only the requested crop's segment."""
    markers = []
    for crop in crops:
        name = str(crop).strip().lower()
        if not name:
            continue
        pat = re.compile(rf"(?<!\w)(?:{re.escape(name)}|{re.escape(_plural(name))})\s*:", re.I)
        markers.extend((m.start(), m.end(), name) for m in pat.finditer(evidence))
    markers.sort()
    if not markers:
        return evidence, False
    targets = requested.intersection(crops)
    target_markers = [m for m in markers if m[2] in targets]
    if not targets or {m[2] for m in target_markers} != targets:
        return evidence, False
    segments = []
    for start, end, crop in target_markers:
        nxt = next((s for s, _, _ in markers if s > start), len(evidence))
        detail = evidence[end:nxt].strip(" \t\r\n;,:")
        if detail:
            segments.append(f"{crop}: {detail}")
    return ("; ".join(segments), True) if segments else (evidence, False)


_TEMPLATED_FINDING = re.compile(r"^\s*(?:a (?:range|value) of\b|findings? relate to\b)", re.I)


def clean_finding(finding: Optional[str]) -> Optional[str]:
    """Auto-generated 'a value of 2.0 was reported' findings carry no meaning; hide them."""
    if not finding or _TEMPLATED_FINDING.match(str(finding)):
        return None
    return finding


# ---- aspect check: does a passage talk about what the QUESTION asks about? --------------------------------------
# Crop gating + a similarity score are not enough: a tomato passage about irrigation does not answer "which soil is
# good for tomato". Each rule says: if the question asks about X, a passage only counts if it uses X-type vocabulary.
# These rules describe what evidence must be ABOUT; they contain no answers and no crop-specific facts.
_SOIL_UNAMBIGUOUS = re.compile(
    r"\b(loam\w*|sand\w*|clay\w*|silt\w*|textur\w*|ph|drain\w*|organic (?:matter|carbon)|soil (?:type|reaction|structure|texture|depth)|"
    r"alluvial|laterite|vertisol\w*|black soil|red soil|waterlog\w*|fertile|fertility)\b", re.I)
_SOIL_TYPE_QUESTION = re.compile(
    r"\b(?:which|what)\s+(?:(?:kind|type|texture)\s+of\s+)?soils?"
    r"(?=\s*(?:\?|$)|\s+(?:is|are|was|were|type|types|class|classes|texture|for|good|better|best|ideal|suitable|grow\w*|help\w*)\b)"
    r"|\b(?:kind|type|texture)\s+of\s+soil\b"
    r"|\bsoil\b.{0,40}\b(?:good|better|best|ideal|suitable)\b"
    r"|\b(?:good|better|best|ideal|suitable)\b.{0,40}\bsoil\b", re.I)
_SOIL_MEASUREMENT_QUESTION = re.compile(
    r"\b(?:p\s*h|organic matter|organic carbon|nitrogen|phosphorus|potassium|fertility|salinity)\b", re.I)
_SOIL_AMBIGUOUS_TERM = re.compile(r"\b(?:saline|sodic|acid\w*|alkalin\w*)\b", re.I)
_SOIL_WORD = re.compile(r"\bsoils?\b", re.I)
_SOIL_PROFILE_ROW = re.compile(
    r"(?:^|[|\n])\s*soil(?:\s+(?:type|requirement))?\s*[|:]\s*[^|\n]*"
    r"\b(?:loam\w*|sand\w*|clay\w*|silt\w*)\b", re.I)
_SOIL_ALIASES = re.compile(r"\b(?:earth|dirt)\b", re.I)
_SOIL_FOR_CROP_QUESTION = re.compile(r"\bsoils?\b.{0,40}\bfor\b", re.I)
_SOIL_HEALTH_QUESTION = re.compile(
    r"\bsoil\s+(?:health|quality|structure|fertility)\b"
    r"|\b(?:improv\w*|restore\w*|build\w*)\b.{0,50}\bsoil\b"
    r"|\bsoil\b.{0,50}\b(?:health|quality|structure|fertility)\b"
    r"|\b(?:dry soil|moisture retention|retain moisture|conserve moisture|soil moisture conservation)\b", re.I)
_SOIL_HEALTH_INTERVENTION = re.compile(
    r"\b(?:green manure|compost|manure|biochar|mulch\w*|cover crops?|crop rotation|"
    r"reduced tillage|organic amendments?)\b", re.I)
_BIOCHAR_TERM = re.compile(r"\bbio[-\s]?char\w*\b", re.I)
_SOIL_HEALTH_EFFECT = re.compile(
    r"\b(?:improv\w*|enhanc\w*|promot\w*|increas\w*|boost\w*|conserv\w*|retain\w*|reduce\w*)\b.{0,80}\b"
    r"(?:soil (?:health|structure|fertility|quality)|organic matter|microbial|moisture|soil moisture|evaporation)\b"
    r"|\b(?:soil (?:health|structure|fertility|quality)|organic matter|microbial|moisture|soil moisture|evaporation)\b"
    r".{0,80}\b(?:improv\w*|enhanc\w*|promot\w*|increas\w*|boost\w*|conserv\w*|retain\w*|reduce\w*)\b", re.I)
_SOIL_PREPARATION_QUESTION = re.compile(
    r"\b(?:soil\s+preparation|prepar\w*|condition\w*|amend\w*)\b.{0,60}\bsoil\b"
    r"|\bsoil\b.{0,30}\b(?:prepar\w*|condition\w*|amend\w*)\b"
    r"|\bimprov\w*\s+(?:the\s+)?soil\b|\bsoil\s+improv\w*\b", re.I)
_SOIL_PREPARATION_EVIDENCE = re.compile(
    r"\bsoil\s+preparation\b|\bprepar\w*\s+(?:the\s+)?soil\b"
    r"|\b(?:incorporat\w*|amend\w*|mix\w*|plow\w*|plough\w*|till\w*)\b.{0,60}\bsoil\b"
    r"|\bsoil\b.{0,60}\b(?:incorporat\w*|amend\w*|mix\w*|plow\w*|plough\w*|till\w*)\b",
    re.I)
_FERTILIZER_SELECTION_QUESTION = re.compile(
    r"\b(?:which|what)\s+(?:(?:kind|type)\s+of\s+)?(?:organic\s+)?"
    r"(?:fertili[sz]\w*|manure|compost|biofertili[sz]\w*)\b", re.I)
_FERTILIZER_INPUT = re.compile(
    r"\b(?:green manure|biofertili[sz]\w*|fertili[sz]\w*|manure|compost|npk)\b", re.I)
_FERTILIZER_BENEFIT = re.compile(
    r"\b(?:improv\w*|increas\w*|enhanc\w*|boost\w*|help\w*|promot\w*|growth|yield|"
    r"productiv\w*|greater|higher)\b", re.I)


def _normalize_soil_question(question: str) -> str:
    return _SOIL_ALIASES.sub("soil", question or "")

_WATER_FREQUENCY_QUESTION = re.compile(
    r"\b(?:how often|how frequently|how many times|frequency|interval|schedule)\b"
    r"|\bwhen\b.{0,35}\b(?:water|irrigat\w*)\b", re.I)
_WATER_AMOUNT_QUESTION = re.compile(r"\b(?:how much|amount|quantity)\b", re.I)
_WATER_WORD = re.compile(r"\b(?:water\w*|irrigat\w*|rainfall)\b", re.I)
_WATER_FREQUENCY_EVIDENCE = re.compile(
    r"\b(?:daily|weekly|fortnightly|biweekly)\b"
    r"|\b(?:every|each)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|other)"
    r"\s*(?:hours?|days?|weeks?|months?)\b"
    r"|\b(?:once|twice|thrice)\s+(?:in\s+)?(?:every|a|per)\s+"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)?\s*"
    r"(?:hours?|days?|weeks?|months?)\b"
    r"|\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"[- ](?:day|week|month)\s+intervals?\b"
    r"|\b(?:frequency|interval)\s+(?:of|was|is)\s+"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
    r"(?:hours?|days?|weeks?|months?)\b", re.I)
_WATER_AMOUNT_VALUE = (
    r"(?:\d+(?:,\d{3})*(?:\.\d+)?|a few|few|several|zero|one|two|three|four|"
    r"five|six|seven|eight|nine|ten)(?:\s+hundred)?"
)
_WATER_AMOUNT_UNIT = (
    r"(?:mm|millimeters?|millimetres?|cm|centimeters?|centimetres?|m3|m³|"
    r"cubic meters?|cubic metres?|liters?|litres?|gallons?|inches)"
)
_WATER_AMOUNT_EVIDENCE = re.compile(
    rf"\b(?:water|irrigat\w*|rainfall)\b.{{0,80}}\b{_WATER_AMOUNT_VALUE}\s*"
    rf"(?:(?:to|[-–—])\s*{_WATER_AMOUNT_VALUE}\s*)?{_WATER_AMOUNT_UNIT}\b"
    rf"|\b{_WATER_AMOUNT_VALUE}\s*"
    rf"(?:(?:to|[-–—])\s*{_WATER_AMOUNT_VALUE}\s*)?{_WATER_AMOUNT_UNIT}\b"
    rf".{{0,80}}\b(?:water|irrigat\w*|rainfall)\b", re.I)
_SPACING_DISTANCE_QUESTION = re.compile(r"\bhow far apart\b|\bwhat spacing\b", re.I)
_SPACING_DISTANCE_EVIDENCE = re.compile(
    r"\b(?:spac\w*|distance between|row-to-row|plant-to-plant|plants? apart)\b"
    r".{0,50}\b\d+(?:\.\d+)?\s*(?:cm|centimeters?|mm|meters?|m)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:cm|centimeters?|mm|meters?|m)\b"
    r".{0,50}\b(?:spac\w*|distance between|row-to-row|plant-to-plant|plants? apart)\b", re.I)
_PLANTING_DEPTH_QUESTION = re.compile(r"\bhow deep\b|\bplanting depth\b", re.I)
_PLANTING_DEPTH_EVIDENCE = re.compile(
    r"\bdepth\b.{0,35}\b\d+(?:\.\d+)?\s*(?:(?:to|[-–—\ufffd])\s*\d+(?:\.\d+)?\s*)?"
    r"(?:cm|centimeters?|mm|meters?|m)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:cm|centimeters?|mm|meters?|m)\b.{0,25}\b(?:depth|deep)\b", re.I)
_PLANTING_EVENT = re.compile(r"\b(?:plant\w*|transplant\w*|sow\w*)\b", re.I)
_MONTH_NAMES = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_MONTH_CUE = re.compile(rf"\b{_MONTH_NAMES}\b", re.I)
_PLANTING_MONTH_QUESTION = re.compile(
    r"\bmonth\b.{0,60}\b(?:plant\w*|transplant\w*|sow\w*)\b"
    r"|\b(?:plant\w*|transplant\w*|sow\w*)\b.{0,60}\bmonth\b", re.I)
_RELATIVE_PLANTING_CUE = re.compile(
    r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
    r"(?:to\s+\d+\s*)?(?:days?|weeks?|months?)\s+(?:after|before)\s+"
    r"(?:sowing|planting|transplanting|germination)\b", re.I)
_PLANTING_TIME_CUE = re.compile(
    r"\b(?:during|in|before|after)\s+(?:(?:the|a|an)\s+)?"
    r"(?:(?:early|late|rainy|wet|dry|summer|winter|spring|autumn|fall|monsoon|"
    r"kharif|rabi|zaid)(?:\s+(?:planting|growing)\s+season)?|planting season|growing season|"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b"
    r"|\b(?:on\s+)?\d{1,2}(?:st|nd|rd|th)?\s+" + _MONTH_NAMES + r"\b"
    r"|\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
    r"(?:to\s+\d+\s*)?(?:days?|weeks?|months?)\s+(?:after|before)\s+"
    r"(?:sowing|planting|transplanting|germination)\b"
    r"|\b\d+(?:\.\d+)?[- ](?:day|week|month)[- ]old\b"
    r"|\b\d+(?:\.\d+)?\s+(?:days?|weeks?|months?)\s+old\b", re.I)
_DEPTH_VALUE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:(?:to|[-–—\ufffd])\s*(\d+(?:\.\d+)?))?\s*"
    r"(cm|centimeters?|mm|meters?|m)\b", re.I)
_SPACING_PAIR = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:cm|mm|m)?\s*[x×\ufffd]\s*"
    r"(\d+(?:\.\d+)?)\s*(cm|mm|m)\b", re.I)
_SPACING_SINGLE = re.compile(
    r"\b(?:spac\w*|distance between|row-to-row|plant-to-plant|plants? apart)\b"
    r".{0,35}\b(\d+(?:\.\d+)?)\s*(cm|mm|m)\b", re.I)
_WATER_SCHEDULE_PHRASE = re.compile(
    r"\bonce\s+(?:in\s+)?every\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"\s+(?:hours?|days?|weeks?|months?)\b"
    r"|\bevery\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|other)"
    r"\s+(?:hours?|days?|weeks?|months?)\b"
    r"|\b(?:once|twice|thrice)\s+(?:a|per)\s+(?:day|week|month)\b"
    r"|\b(?:daily|weekly|fortnightly|biweekly)\b"
    r"|\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"[- ](?:day|week|month)\s+intervals?\b", re.I)
_HARVEST_TIMING_EVIDENCE = re.compile(
    r"\bready (?:to|for) harvest\b"
    r"|\bharvest\w*\s+(?:at|after|within|in|around|when)\s+"
    r"(?:matur\w*|\d+(?:\.\d+)?\s*(?:days?|weeks?|months?))\b"
    r"|\bmatur\w*\s+(?:after|within|in)\s+"
    r"\d+(?:\.\d+)?\s*(?:days?|weeks?|months?)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:days?|weeks?)\s+(?:to|until)\s+harvest\b"
    r"|\b\d+(?:\.\d+)?\s*(?:days?|weeks?)\s+(?:after|from)\s+planting\b"
    r".{0,50}\bharvest\w*\b", re.I)


def _soil_aspect_evidence(text: str) -> bool:
    """"saline"/"sodic"/"acidic"/"alkaline" describe soil in "saline soil"/"sodic soils" - but just as
    commonly describe WATER ("saline water", "alkaline water quality"), a different topic entirely. So
    unlike the other, unambiguous soil vocabulary, those four only count as soil-suitability evidence
    when the word "soil(s)" actually appears nearby (checked with a window, not a fixed word-count regex,
    so it catches both orders: "saline soils" and "the soil ... was saline")."""
    if _SOIL_UNAMBIGUOUS.search(text):
        return True
    for m in _SOIL_AMBIGUOUS_TERM.finditer(text):
        window = text[max(0, m.start() - 40):m.end() + 40]
        if _SOIL_WORD.search(window):
            return True
    return False


def _soil_type_recommendation(text: str, structured_profile: bool = False) -> bool:
    """Accept an explicit soil-profile table row from official guidance as well as prose claims."""
    return (has_soil_suitability_evidence(text)
            or (structured_profile and bool(_SOIL_PROFILE_ROW.search(text))))


def _soil_health_evidence(text: str) -> bool:
    """Require a soil-health intervention linked to a stated improvement."""
    if (text or "").count("|") >= 2:
        return False
    return _soil_health_answer_context(text) is not None


def _soil_health_answer_context(text: str) -> Optional[str]:
    """Keep the useful action and its stated soil-health benefit, not caveats alone."""
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    focused = [
        sentence.strip() for sentence in sentences
        if _SOIL_HEALTH_INTERVENTION.search(sentence)
        and (_SOIL_HEALTH_EFFECT.search(sentence)
             or _SOIL_PREPARATION_EVIDENCE.search(sentence))
    ]
    return " ".join(focused[:2]) or None


def normalize_farmer_question(question: str) -> str:
    """Repair a small set of common speech/transcription errors without changing other wording."""
    normalized = re.sub(
        r"\b(should|could|would|can|must)\s+(i|we|you)\s+planned\b",
        r"\1 \2 plant", question or "", flags=re.I)
    return re.sub(r"\bseedings\b", "seedlings", normalized, flags=re.I)


def _crop_soil_suitability_question(question: str) -> bool:
    question = _normalize_soil_question(question)
    return bool(detect_crops(question)
                and not _SOIL_MEASUREMENT_QUESTION.search(question)
                and not _SOIL_HEALTH_QUESTION.search(question)
                and not _SOIL_PREPARATION_QUESTION.search(question)
                and (_SOIL_TYPE_QUESTION.search(question)
                     or _SOIL_FOR_CROP_QUESTION.search(question)))


def _soil_type_answer_context(text: str) -> Optional[str]:
    """Keep only positively described soil classes, omitting unrequested measurements."""
    return soil_suitability_context(text)


def _harvest_timing_evidence(text: str) -> bool:
    """Require a harvest timeline or maturity stage, not a passing mention."""
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    return any(_HARVEST_TIMING_EVIDENCE.search(sentence) for sentence in sentences)


def _water_frequency_evidence(text: str) -> bool:
    """Require an irrigation cadence, not any time interval near an irrigation mention."""
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    return any(_WATER_WORD.search(sentence) and _WATER_FREQUENCY_EVIDENCE.search(sentence)
               for sentence in sentences)


def _water_amount_evidence(text: str) -> bool:
    """Require a water requirement or a measured quantity, not merely a watering event."""
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    return any(_WATER_WORD.search(sentence) and _WATER_AMOUNT_EVIDENCE.search(sentence)
               for sentence in sentences)


def _water_frequency_answer_context(text: str) -> Optional[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for sentence in sentences:
        if not (_WATER_WORD.search(sentence) and _WATER_FREQUENCY_EVIDENCE.search(sentence)):
            continue
        schedule = _WATER_SCHEDULE_PHRASE.search(sentence)
        if not schedule:
            continue
        phrase = schedule.group(0)
        if re.match(r"^(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)[- ]", phrase, re.I):
            return f"A study applied irrigation at {phrase}."
        return f"A study applied irrigation {phrase}."
    return None


def _spacing_answer_context(text: str) -> Optional[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for sentence in sentences:
        if not _SPACING_DISTANCE_EVIDENCE.search(sentence):
            continue
        pairs = list(dict.fromkeys(
            f"{m.group(1)} x {m.group(2)} {m.group(3)}" for m in _SPACING_PAIR.finditer(sentence)))
        if pairs:
            value = " and ".join(pairs)
            return f"A study compared plant spacings of {value}."
        single = _SPACING_SINGLE.search(sentence)
        if single:
            return f"A study used plant spacing of {single.group(1)} {single.group(2)}."
    return None


def _planting_depth_answer_context(text: str) -> Optional[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for sentence in sentences:
        if not _PLANTING_DEPTH_EVIDENCE.search(sentence):
            continue
        value = _DEPTH_VALUE.search(sentence)
        if value:
            extent = f"{value.group(1)}-{value.group(2)}" if value.group(2) else value.group(1)
            return f"The source reports a planting depth of {extent} {value.group(3)}."
    return None


def _planting_time_evidence(text: str) -> bool:
    """Require planting timing, not a treatment interval that merely follows sowing."""
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for sentence in sentences:
        if not (_PLANTING_EVENT.search(sentence) and _PLANTING_TIME_CUE.search(sentence)):
            continue
        if (_RELATIVE_PLANTING_CUE.search(sentence)
                and not re.search(r"\btransplant\w*\b", sentence, re.I)):
            continue
        return True
    return False


def _planting_month_evidence(text: str) -> bool:
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    return any(_PLANTING_EVENT.search(sentence) and _MONTH_CUE.search(sentence)
               for sentence in sentences)


def _planting_time_answer_context(text: str) -> Optional[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for sentence in sentences:
        if not (_PLANTING_EVENT.search(sentence) and _PLANTING_TIME_CUE.search(sentence)):
            continue
        if (_RELATIVE_PLANTING_CUE.search(sentence)
                and not re.search(r"\btransplant\w*\b", sentence, re.I)):
            continue
        age = re.search(
            r"\b(\d+(?:\.\d+)?(?:\s*(?:to|[-–—])\s*\d+(?:\.\d+)?)?\s*"
            r"(?:days?|weeks?|months?))\s+old\b", sentence, re.I)
        if age:
            return f"A study transplanted seedlings when they were {age.group(1)} old."
        relative = re.search(
            r"\b(\d+(?:\.\d+)?\s*(?:to\s+\d+(?:\.\d+)?\s*)?(?:days?|weeks?|months?)\s+"
            r"(?:after|before)\s+(?:sowing|planting|transplanting|germination))\b", sentence, re.I)
        if relative:
            return f"A study transplanted seedlings {relative.group(1)}."
        cue = _PLANTING_TIME_CUE.search(sentence)
        if cue:
            return f"A study transplanted seedlings {cue.group(0).strip()}."
    return None


def _focused_sentences(text: str, matcher) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    focused = [sentence.strip() for sentence in sentences if matcher(sentence)]
    return " ".join(focused)


def _question_focused_evidence(question: str, aspect: Optional[str], text: str) -> Optional[str]:
    if not aspect:
        return None
    soil_question = _normalize_soil_question(question)
    if aspect == "fertilizer / nutrients":
        focused = _fertilizer_answer_context(question, text)
        if focused:
            return focused
    if aspect == "soil classification":
        return soil_classification_context(text) or text
    if aspect == "soil health":
        return _soil_health_answer_context(text) or text
    if (aspect == "soil suitability"
            and (_SOIL_TYPE_QUESTION.search(soil_question) or _SOIL_FOR_CROP_QUESTION.search(soil_question))
            and not _SOIL_MEASUREMENT_QUESTION.search(question)):
        return _soil_type_answer_context(text) or text
    if aspect == "water requirement":
        if _WATER_FREQUENCY_QUESTION.search(question):
            return (_water_frequency_answer_context(text)
                    or _focused_sentences(text, _water_frequency_evidence) or text)
        if _WATER_AMOUNT_QUESTION.search(question):
            return _focused_sentences(text, _water_amount_evidence) or text
    if aspect == "plant spacing" and _SPACING_DISTANCE_QUESTION.search(question):
        return _spacing_answer_context(text) or _focused_sentences(
            text, _SPACING_DISTANCE_EVIDENCE.search)
    if aspect == "planting depth" and _PLANTING_DEPTH_QUESTION.search(question):
        return _planting_depth_answer_context(text) or _focused_sentences(
            text, _PLANTING_DEPTH_EVIDENCE.search)
    if aspect == "planting month":
        return _focused_sentences(text, _planting_month_evidence)
    if aspect == "planting time":
        return _planting_time_answer_context(text) or _focused_sentences(text, _planting_time_evidence) or text
    if aspect == "harvest timing":
        return _focused_sentences(text, _HARVEST_TIMING_EVIDENCE.search)
    for label, q_rule, ev_rule in ASPECT_RULES:
        if label == aspect and q_rule.search(question):
            matcher = ev_rule.search if hasattr(ev_rule, "search") else ev_rule
            return _focused_sentences(text, matcher) or text
    return text


def _fertilizer_answer_context(question: str, text: str) -> Optional[str]:
    """Keep crop-specific fertilizer effects, not unrelated measurements from the same chunk."""
    if not _FERTILIZER_SELECTION_QUESTION.search(question):
        return None
    crops = detect_crops(question)
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    focused = []
    for sentence in sentences:
        if not (_FERTILIZER_INPUT.search(sentence) and _FERTILIZER_BENEFIT.search(sentence)):
            continue
        if crops and not any(
                _crop_pattern(CROP_SYNONYMS.get(crop, [crop])).search(sentence) for crop in crops):
            continue
        focused.append(sentence.strip())
    return " ".join(focused[:2]) or None


ASPECT_RULES = [
    ("soil classification", SOIL_CLASSIFICATION_QUESTION, has_soil_classification_evidence),
    ("soil health", _SOIL_HEALTH_QUESTION, _soil_health_evidence),
    ("soil preparation", _SOIL_PREPARATION_QUESTION, _SOIL_PREPARATION_EVIDENCE),
    ("soil suitability",
     re.compile(r"\b(?:which|what)\s+(?:(?:kind|type|texture)\s+of\s+)?soils?"
                r"(?=\s*(?:\?|$)|\s+(?:is|are|was|were|type|types|class|classes|texture|for|good|better|best|ideal|suitable|grow\w*|help\w*)\b)"
                r"|\bsoils?\b.*\b(type|types|kind|kinds|texture|suitable|suitability|requirements?|good|better|best|ideal|ph|drainage)\b"
                r"|\b(type|types|kind|kinds|texture|suitable|requirements?|good|better|best|ideal)\b.*\bsoils?\b"
                r"|\bsoils?\b.{0,40}\bfor\b", re.I),
     _soil_aspect_evidence),
    ("water requirement",
     re.compile(r"\b(how much|how often|how frequently|requirements?|needs?|schedul\w*|when|interval|frequency|amount|quantity)\b.*\b(water|irrigat\w*)\b"
                r"|\b(water|irrigat\w*)\b.*\b(requirements?|needs?|schedul\w*|interval|frequency|amount|quantity)\b", re.I),
     re.compile(r"\b(water(?:ing)?|irrigat\w*|rainfall|moisture (?:requirement|stress|deficit)|soil moisture|mm|litres?|liters?)\b", re.I)),
    ("fertilizer / nutrients",
     re.compile(r"\b(fertili[sz]\w*|nutrients?|manure|npk|nitrogen|phosph\w*|potash|potassium)\b", re.I),
     re.compile(r"\b(fertili[sz]\w*|nutrients?|manure|npk|nitrogen|phosph\w*|potash|potassium|kg ha|kg/ha|dose|compost)\b", re.I)),
    ("light requirement",
     re.compile(r"\b(sunlight|sunshine|daylight|light)\b.*\b(need\w*|require\w*|much|hours?|grow\w*)\b"
                r"|\b(need\w*|require\w*|much|hours?)\b.*\b(sunlight|sunshine|daylight|light)\b", re.I),
     re.compile(r"\b(sunlight|sunshine|daylight|full sun|light requirement|light intensity|photoperiod)\b", re.I)),
    ("plant spacing",
     re.compile(r"\b(spacing|spaced|space|far apart|distance between)\b", re.I),
     re.compile(r"\b(spac\w*|distance between|plant-to-plant|row-to-row|plants? apart)\b", re.I)),
    ("planting month", _PLANTING_MONTH_QUESTION, _planting_month_evidence),
    ("planting time",
     re.compile(r"\b(when|time|date|season)\b.{0,35}\b(plant\w*|transplant\w*|sow\w*)\b"
                r"|\b(planting|transplanting|sowing) (time|date|season|window)\b", re.I),
     _planting_time_evidence),
    ("planting depth",
     re.compile(r"\b(how deep|planting depth|depth of planting|plant\w*).{0,35}\b(depth|deep)\b"
                r"|\b(depth|deep)\b.{0,35}\b(plant\w*|seed pieces?)\b", re.I),
     re.compile(r"\b(planting depth|depth of planting|planted at a depth|plant\w* deep|shallow planting|deep planting)\b", re.I)),
    ("harvest timing",
     re.compile(r"\b(when|time|days?)\b.{0,35}\b(harvest\w*|matur\w*)\b"
                r"|\b(harvest\w*|matur\w*)\b.{0,35}\b(when|time|days?)\b", re.I),
     re.compile(r"\b(harvest\w*|matur\w*|days? to harvest)\b", re.I)),
    ("cauliflower buttoning",
     re.compile(r"\b(buttoning|button|curd)\b", re.I),
     re.compile(r"\b(buttoning|button|curd initiation|premature curd\w*)\b", re.I)),
]


def aspect_filter(question: str, passages: List[Dict[str, Any]]) -> tuple:
    """-> (kept_passages, label_or_None). If the question matches an aspect rule only passages that use the
    matching vocabulary are kept (possibly none -> the caller treats local evidence as insufficient)."""
    intent_question = _normalize_soil_question(question)
    plan = understand_question(intent_question)
    strict_aspect = plan.primary_aspect
    crop_soil_question = bool(detect_crops(intent_question) and _SOIL_FOR_CROP_QUESTION.search(intent_question))
    if strict_aspect in {
        "waterlogging", "soil_acidity", "soil_crusting", "runoff_infiltration",
        "nutrient_deficiency", "crop_disease", "seed_quality", "cultivation",
        "water_yield_management", "fertilizer_injury", "soil_moisture_management",
        "plant_pest",
    }:
        relevant = []
        for passage in passages:
            evidence = " ".join(filter(None, (
                passage.get("text"), passage.get("answer_context"),
                passage.get("finding"), passage.get("recommendation"),
            )))
            if aspect_evidence_match(strict_aspect, evidence):
                relevant.append(passage)
        return relevant, strict_aspect

    for label, q_rule, ev_rule in ASPECT_RULES:
        if q_rule.search(intent_question):
            if (label == "soil classification"
                    and (not is_soil_classification_question(intent_question) or crop_soil_question)):
                continue
            matches = ev_rule.search if hasattr(ev_rule, "search") else ev_rule
            if (label == "soil suitability"
                    and (_SOIL_TYPE_QUESTION.search(intent_question)
                         or _SOIL_FOR_CROP_QUESTION.search(intent_question))
                    and not _SOIL_MEASUREMENT_QUESTION.search(question)):
                return [
                    p for p in passages
                    if _soil_type_recommendation(
                        " ".join((p.get("text") or "", p.get("recommendation") or "")),
                        structured_profile=(
                            p.get("source_type") == "official_guidance"
                            and p.get("trust_tier") == "official"
                        ),
                    )
                ], label
            elif label == "water requirement":
                if _WATER_FREQUENCY_QUESTION.search(question):
                    matches = _water_frequency_evidence
                elif _WATER_AMOUNT_QUESTION.search(question):
                    matches = _water_amount_evidence
            elif label == "plant spacing" and _SPACING_DISTANCE_QUESTION.search(question):
                matches = _SPACING_DISTANCE_EVIDENCE.search
            elif label == "planting depth" and _PLANTING_DEPTH_QUESTION.search(question):
                matches = _PLANTING_DEPTH_EVIDENCE.search
            elif label == "harvest timing":
                matches = _harvest_timing_evidence
            elif (label == "fertilizer / nutrients"
                  and _FERTILIZER_SELECTION_QUESTION.search(intent_question)):
                return [p for p in passages if _fertilizer_answer_context(
                    intent_question, p.get("text") or "")], label
            return [p for p in passages if matches(
                " ".join((p.get("text") or "", p.get("recommendation") or "")))], label
    return passages, None


_CITATION_YEAR = re.compile(r"\((?:19|20)\d{2}\)")


def _looks_like_bibliography(text: str) -> bool:
    """A reference list that leaked into a knowledge unit (e.g. the document's "references" section
    not being recognised as such, so its last few citations got attributed to whatever heading came
    before it) reads nothing like a finding - it's a run of "<n>. Author, Title. Journal V, pp (YEAR)."
    entries. Three or more "(YEAR)" citation markers in one passage's evidence is a strong, cheap
    signal of this (a real single-finding sentence essentially never cites three different years),
    and such text must never be presented as if it were a scientific finding or answer."""
    return len(_CITATION_YEAR.findall(text or "")) >= 3


def retrieve_passages(bundle: Dict[str, Any], question: str, top_k: int,
                      embedder=None, selected_crop: Optional[str] = None) -> Dict[str, Any]:
    """Return {"passages": [...], "crops": [...], "crop_missing": bool}.

    `selected_crop` is the crop chosen in the vegetable picker. When present, it replaces
    auto-detected crop names so retrieval stays within that crop. The API rejects explicit
    questions about another crop before local retrieval or online research."""
    question = normalize_farmer_question(question)
    crops = detect_crops(question, bundle.get("crop_names"))
    if selected_crop:
        selected = detect_crops(str(selected_crop).strip().lower(), bundle.get("crop_names"))
        if selected:
            crops = selected
    query_plan = understand_question(question)
    soil_acidity_question = query_plan.primary_aspect == "soil_acidity"
    crop_filter = [] if soil_acidity_question else crops
    rank_question = question
    specific_problem = query_plan.primary_aspect in {
        "waterlogging", "soil_acidity", "soil_crusting", "runoff_infiltration",
        "nutrient_deficiency", "crop_disease", "seed_quality", "fertilizer_injury",
        "soil_moisture_management", "plant_pest",
    }
    if not specific_problem and _SOIL_HEALTH_QUESTION.search(question):
        rank_question = f"{question} green manure compost biochar mulch soil structure fertility"
    elif not specific_problem and re.search(
        r"\b(?:dry soil|moisture retention|retain moisture|conserve moisture|soil moisture conservation)\b",
        question, re.I):
        rank_question = f"{question} mulch soil evaporation moisture conservation cover crop organic matter"
    elif not specific_problem and _SOIL_PREPARATION_QUESTION.search(question):
        rank_question = f"{question} soil preparation ploughing incorporated manure composting"
    elif not specific_problem and _WATER_FREQUENCY_QUESTION.search(question):
        rank_question = f"{question} irrigation schedule frequency daily every two days"
    elif not specific_problem and _crop_soil_suitability_question(question):
        rank_question = f"{question} suitable soil type growing"
    hits = retrieve(bundle, embedder, rank_question, top_k=max(top_k * 4, 20), crops=crop_filter or None)
    if not hits and not crop_filter and re.search(
        r"\b(?:dry soil|moisture retention|retain moisture|conserve moisture|soil moisture conservation)\b",
        question, re.I):
        hits = retrieve(bundle, embedder,
                       "mulch soil moisture conservation evaporation reduction cover crop organic matter",
                       top_k=max(top_k * 4, 20), crops=None)
    crop_missing = bool(crop_filter) and not hits

    expanded = expand_query(rank_question)
    if query_plan.intent == "cultivation":
        expanded = f"{expanded} {query_plan.rewritten_query}"
    crop_words = {w for c in crop_filter for f in CROP_SYNONYMS.get(c, [c]) for w in f.lower().split()}
    crop_words |= {_plural(w) for w in crop_words}
    query_terms = {normalize_term(w) for w in re.findall(r"[a-z]{2,}", expanded.lower())
                   if w not in QUERY_STOPWORDS and w not in crop_words}
    requested = set(crop_filter)

    passages: List[Dict[str, Any]] = []
    biochar_requested = bool(_BIOCHAR_TERM.search(question))
    for r in hits:
        text = r["evidence"]
        if _looks_like_bibliography(text):
            continue                                 # a reference list, not a finding - never cite it as evidence
        if biochar_requested and not _BIOCHAR_TERM.search(text):
            continue
        ev_terms = {normalize_term(w) for w in re.findall(r"[a-z]{2,}", text.lower())}
        if query_terms and not query_terms & ev_terms:
            continue                                 # shares only the crop name, not the topic
        labels = [str(c).strip().lower() for c in r["context"].get("crop", [])
                  if isinstance(c, str) and c.strip()]
        focused, crop_focused = focus_crop_labeled_evidence(text, labels, requested)
        context = {"crop": sorted(set(labels) & requested)} if crop_focused else r["context"]
        crop_labeled = bool(set(labels) & requested)
        crop_mentions = sum(len(_crop_pattern(CROP_SYNONYMS.get(c, [c])).findall(text)) for c in crop_filter)
        # context.crop is inferred by vocabulary matching, so a label alone can come from a passing
        # mention in a paper about another crop. For a single mention, require the crop in the title
        # or in the same sentence as a term relevant to the question; repeated crop mentions also
        # count. Independently reject sentences that list multiple other crops.
        other_crops_mentioned = _other_crops_near_mention(text, requested) if requested else 0
        source_title = str(r["source"].get("title") or "")
        title_matches_crop = any(
            _crop_pattern(CROP_SYNONYMS.get(c, [c])).search(source_title) for c in crops
        )
        crop_patterns = [_crop_pattern(CROP_SYNONYMS.get(c, [c])) for c in crop_filter]
        crop_and_topic_share_sentence = any(
            any(pattern.search(sentence) for pattern in crop_patterns)
            and bool(query_terms & {
                normalize_term(word) for word in re.findall(r"[a-z]{2,}", sentence.lower())
            })
            for sentence in re.split(r"(?<=[.!?])\s+", text)
        )
        is_crop_specific = (
            (crop_mentions >= 2 or title_matches_crop
             or (crop_labeled and crop_and_topic_share_sentence))
            and other_crops_mentioned <= 1
        )
        if crop_filter and not is_crop_specific:
            continue         # a single passing mention, or a multi-crop list, is not crop-specific evidence
        src, prov = r["source"], r["provenance"]
        passages.append({
            "id": r["knowledge_unit_id"], "document_id": prov.get("document_id"),
            "title": src.get("title"), "authors": src.get("authors") or [],
            "year": src.get("year"), "journal": src.get("journal"),
            "doi": src.get("doi"), "url": src.get("url"),
            "page": prov.get("page"), "section": prov.get("section"),
            "text": focused,
            "finding": None if crop_focused else clean_finding(r["finding"]),
            "recommendation": None if crop_focused else r["recommendation"],
            "context": context,
            "structured_facts": [] if crop_focused else r["structured_facts"],
            "origin": bundle.get("origin", "local"),
            "source_type": src.get("source_type"), "trust_tier": src.get("trust_tier"),
            "trusted_source": src.get("trusted_source", False),
            "retrieved_at": src.get("retrieved_at"), "published": src.get("published"),
            "crop_focused": crop_focused, "crop_labeled": crop_labeled,
            "crop_mentions": crop_mentions, "status": r["validation_status"],
            "score": r["score"], "graph_match": r.get("graph_match", False),
            "rank": len(passages) + 1,
        })
    if crop_filter and not passages:
        crop_missing = True
    aspect = None
    if passages:
        passages, aspect = aspect_filter(question, passages)
        strict_answer_context = (
            aspect == "fertilizer / nutrients"
            and _FERTILIZER_SELECTION_QUESTION.search(question) is not None
        )
        for passage in passages:
            passage["answer_context"] = _question_focused_evidence(
                _normalize_soil_question(question), aspect, passage.get("text") or "")
            if strict_answer_context:
                passage["strict_answer_context"] = True
        passages = passages[:top_k]
        for i, p in enumerate(passages, 1):
            p["rank"] = i
    return {"passages": passages, "crops": crops, "crop_missing": crop_missing, "aspect": aspect,
            "aspect_unmet": bool(aspect) and not passages}


def get_passages(bundle, embedder, question, top_k):
    """Backward-compatible wrapper returning just the passage list."""
    return retrieve_passages(bundle, question, top_k, embedder)["passages"]
