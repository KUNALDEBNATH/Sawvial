"""Generate extractive questions only when a specific finding is present in evidence."""
from __future__ import annotations

import re
from typing import Any, Dict, List


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_GENERIC_CROP_LABELS = {"crop", "crops", "fruit", "fruits", "vegetable", "vegetables"}


def _contains_phrase(text: str, phrase: str) -> bool:
    return bool(phrase and phrase.casefold() in text.casefold())


def _topic_phrase(ku: Dict[str, Any], evidence: str) -> str:
    for topic in ku.get("classification", {}).get("topics", []):
        phrase = str(topic).replace("_", " ").strip()
        if _contains_phrase(evidence, phrase):
            return phrase
    for topic in ku.get("classification", {}).get("subdomains", []):
        phrase = str(topic).replace("_", " ").strip()
        if _contains_phrase(evidence, phrase):
            return phrase
    return ""


def _context_phrase(ku: Dict[str, Any], evidence: str) -> str:
    context = ku.get("context") or {}
    phrases = []
    for key, prefix in (
        ("crop", "in"),
        ("season", "during"),
        ("location", "at"),
        ("agro_climatic_zone", "under"),
    ):
        for value in context.get(key, []):
            value = str(value).strip()
            if key == "crop" and value.casefold() in _GENERIC_CROP_LABELS:
                continue
            if value and _contains_phrase(evidence, value):
                phrases.append(f"{prefix} {value}")
                break
    return " ".join(phrases)


def _sentences(evidence: str) -> List[str]:
    return [sentence.strip() for sentence in _SENTENCE_SPLIT_RE.split(evidence.strip()) if sentence.strip()]


def _answer_sentence(evidence: str, anchor: str, result_signal: re.Pattern) -> str:
    for sentence in _sentences(evidence):
        if (anchor and _contains_phrase(sentence, anchor) and len(sentence) >= 40
                and result_signal.search(sentence)):
            return sentence
    return ""


def generate_qa(ku: Dict[str, Any], max_pairs: int = 2) -> List[Dict[str, Any]]:
    from sawvial.validation.qa_checks import (
        RESULT_ASSERTION_RE,
        is_hard,
        qa_issues,
    )

    evidence = ku.get("knowledge", {}).get("evidence", "").strip()
    if not evidence or max_pairs <= 0:
        return []

    context = _context_phrase(ku, evidence)
    pairs: List[Dict[str, Any]] = []
    seen = set()

    def add(question: str, anchor: str, answer: str, question_type: str) -> None:
        question, answer = question.strip(), answer.strip()
        key = (question.casefold(), answer.casefold())
        if (len(pairs) >= max_pairs or not anchor or not answer or key in seen
                or not _contains_phrase(question, anchor)):
            return
        seen.add(key)
        pairs.append({
            "question": question,
            "answer": answer,
            "question_type": question_type,
            "evidence_anchor": anchor,
            "origin": "template_from_evidence",
            "verified": False,
        })

    for fact in ku.get("structured_facts", []):
        if fact.get("fact_type") != "effect":
            continue
        anchor = str(fact.get("parameter") or "").strip()
        answer = _answer_sentence(
            evidence, str(fact.get("raw_text") or anchor), RESULT_ASSERTION_RE
        )
        if not answer:
            answer = _answer_sentence(evidence, anchor, RESULT_ASSERTION_RE)
        if answer:
            add(f"What effect did the study report for {anchor}{(' ' + context) if context else ''}?",
                anchor, answer, "quantitative")

    recommendation = (ku.get("knowledge") or {}).get("recommendation")
    if recommendation:
        recommendation = str(recommendation).strip()
        anchor = _topic_phrase(ku, recommendation) or _topic_phrase(ku, evidence)
        if anchor:
            answer = next((sentence for sentence in _sentences(evidence)
                           if _contains_phrase(sentence, recommendation)), "")
            if not answer and _contains_phrase(evidence, recommendation):
                answer = recommendation
            add(f"What practice did the source recommend about {anchor}"
                f"{(' ' + context) if context else ''}?",
                anchor, answer, "practice_recommendation")

    topic = _topic_phrase(ku, evidence)
    if topic:
        for sentence in _sentences(evidence):
            if (len(sentence) >= 40 and _contains_phrase(sentence, topic)
                    and RESULT_ASSERTION_RE.search(sentence)):
                add(f"What result did the study report about {topic}"
                    f"{(' ' + context) if context else ''}?",
                    topic, sentence, "factual")
                if len(pairs) >= max_pairs:
                    break

    return [pair for pair in pairs if not is_hard(qa_issues(ku, pair))]
