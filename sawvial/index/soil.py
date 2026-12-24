"""Shared soil-suitability checks for retrieval and graph-index construction."""
from __future__ import annotations

import re
from typing import Optional

SOIL_TYPES = re.compile(
    r"\b(?:loam\w*|sand\w*|clay\w*|silt\w*|alluvial|laterit\w*|vertisol\w*|"
    r"black soil|red soil|desert soil|arid soil|forest soil|mountain soil|saline soil|sodic soil|peat)\b", re.I)
SOIL_TYPE_NAMES = re.compile(
    r"\b(?:sandy clay loam|silty clay loam|sandy loam|clay loam|silt loam|loamy sand|"
    r"black cotton soil|black soils?|red (?:and yellow )?soils?|vertisols?|alluvial soils?|"
    r"laterit\w* soils?|desert soils?|arid soils?|forest soils?|mountain soils?|"
    r"saline soils?|sodic soils?|peat soils?|alluvial|laterit\w*|loam\w*|sand\w*|clay\w*|silt\w*)\b", re.I)
SOIL_SUITABILITY_CLAIM = re.compile(
    r"\b(?:best|ideal|suitable|recommend\w*|prefer\w*|grow\w* well|perform\w* well|thrive\w*)\b", re.I)
SOIL_ANAPHORA = re.compile(r"^\s*(?:it|this soil|that soil|such soil)\b", re.I)
SOIL_CLASSIFICATION_QUESTION = re.compile(
    r"\b(?:what|which)\s+(?:are\s+)?(?:the\s+)?(?:(?:main|major|common|different|various)\s+)?"
    r"(?:types?|kinds?|classes?|groups?)\s+of\s+soils?\b"
    r"|\bsoil\s+(?:types?|classes?|groups?)\b"
    r"|\bclassification\s+of\s+soils?\b"
    r"|\bsoil\s+texture\s+classes?\b", re.I)
_SOIL_CLASSIFICATION_MARKER = re.compile(
    r"\bmajor\s+soil\s+(?:types|classes|groups)\b"
    r"|\b(?:four|five|six|seven|eight|nine|ten|\d+)\s+major\s+(?:soil\s+)?groups\b"
    r"|\bsoil\s+(?:types|classes|groups)\s+(?:include|are|comprise|consist of|:)\b"
    r"|\b(?:types|kinds|classes|groups)\s+of\s+soils?\s+(?:include|are|comprise|consist of|:)\b"
    r"|\b(?:soil\s+)?texture\s+classes\b"
    r"|\bsoils?\s+(?:are|were|can be)\s+(?:classified|grouped)\s+into\b"
    r"|\b(?:categorized|categorised|classified|grouped)\b.{0,80}\bsoils?\b.{0,80}\b"
    r"(?:major\s+)?(?:groups|types|classes)\b", re.I)
_SOIL_DEGRADATION_TYPES = re.compile(r"\b(?:types?|kinds?)\s+of\s+soil\s+degradation\b", re.I)
_SOIL_CLASSIFICATION_SUITABILITY_CUE = re.compile(
    r"\b(?:good|better|best|ideal|suitable|recommend\w*|grow\w*|growth)\b", re.I)


def _soil_classification_names(text: str) -> list[str]:
    names = []
    for match in SOIL_TYPE_NAMES.finditer(text or ""):
        name = match.group(0).lower()
        if name in {"sand", "silt", "clay"}:
            before = text[max(0, match.start() - 16):match.start()]
            after = text[match.end():match.end() + 16]
            if (re.search(r"\d+(?:\.\d+)?\s*%?\s*$", before)
                    or re.match(r"\s*(?:\(\s*)?\d+(?:\.\d+)?\s*%", after)):
                continue
        if not any(name in existing for existing in names):
            names = [existing for existing in names if existing not in name]
            names.append(name)
    return names


def soil_type_names(text: str) -> list[str]:
    """Return distinct named soil classes, preferring longer classes over their parts."""
    names = []
    for match in SOIL_TYPE_NAMES.finditer(text or ""):
        name = match.group(0).lower()
        if not any(name in existing for existing in names):
            names = [existing for existing in names if existing not in name]
            names.append(name)
    return names


def is_soil_classification_question(question: str) -> bool:
    """Distinguish a request to list soil groups from a crop-suitability question."""
    return bool(SOIL_CLASSIFICATION_QUESTION.search(question or "")
                and not _SOIL_CLASSIFICATION_SUITABILITY_CUE.search(question or ""))


def has_soil_classification_evidence(text: str) -> bool:
    """Require a classification cue and multiple named classes, not fertility or degradation claims."""
    text = text or ""
    if _SOIL_DEGRADATION_TYPES.search(text) or not _SOIL_CLASSIFICATION_MARKER.search(text):
        return False
    return len(_soil_classification_names(text)) >= 3


def soil_classification_context(text: str) -> Optional[str]:
    """Keep the soil-group explanation and names, excluding unrelated study details."""
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    focused = [
        sentence.strip() for sentence in sentences
        if not _SOIL_DEGRADATION_TYPES.search(sentence)
        and (_SOIL_CLASSIFICATION_MARKER.search(sentence)
             or len(_soil_classification_names(sentence)) >= 3)
    ]
    return " ".join(focused[:4]) or None


def has_soil_suitability_evidence(text: str) -> bool:
    """Accept a same-sentence claim or a clear adjacent pronoun reference."""
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for i, sentence in enumerate(sentences):
        if SOIL_TYPES.search(sentence) and SOIL_SUITABILITY_CLAIM.search(sentence):
            return True
        if (SOIL_TYPES.search(sentence) and i + 1 < len(sentences)
                and SOIL_ANAPHORA.search(sentences[i + 1])
                and SOIL_SUITABILITY_CLAIM.search(sentences[i + 1])):
            return True
    return False


def soil_suitability_context(text: str) -> Optional[str]:
    """Create a short, attributed context without turning study soil into universal advice."""
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for i, sentence in enumerate(sentences):
        clauses = re.split(r"\b(?:but|while|whereas|although|however|yet)\b", sentence, flags=re.I)
        for clause in clauses:
            if SOIL_SUITABILITY_CLAIM.search(clause):
                names = soil_type_names(clause)
                if names:
                    joined = ", ".join(names[:-1]) + f", and {names[-1]}" if len(names) > 1 else names[0]
                    return f"The crop grows well in {joined} soils."
        if (SOIL_TYPES.search(sentence) and i + 1 < len(sentences)
                and SOIL_ANAPHORA.search(sentences[i + 1])
                and SOIL_SUITABILITY_CLAIM.search(sentences[i + 1])):
            names = soil_type_names(sentence)
            if names:
                joined = ", ".join(names[:-1]) + f", and {names[-1]}" if len(names) > 1 else names[0]
                return f"In this field study, {joined} soil was described as suitable for cultivation."
    return None
