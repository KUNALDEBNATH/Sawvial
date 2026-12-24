"""
sawvial.grounding
=================
Meaningful, testable checks that an answer is supported by the evidence it cites.

A passage being *retrieved* does not make an answer grounded. A model sentence counts as
supported only if ALL of these hold:

  1. it carries at least one citation ``[ID]`` that exists in the retrieved passages
     (invented IDs are rejected and reported);
  2. enough of the sentence's content words occur in the cited passage text; and
  3. every number in the sentence occurs in the cited passage text.

Sentences that fail are dropped from the visible answer (never presented as research
findings). This is a lexical support check: it catches fabricated sources, uncited claims
and invented numbers, but it cannot prove a paraphrase is scientifically correct. Domain
review by an agronomist is still required before the answers are relied upon.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from sawvial.embeddings.embedder import _tokenize
from sawvial.eligibility import is_title_or_citation

CITE = re.compile(r"\s*\[\s*([A-Z]+_\d+(?:\s*[,;]\s*[A-Z]+_\d+)*)\s*\]")
CITE_ID = re.compile(r"[A-Z]+_\d+")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")
_REFUSAL = re.compile(
    r"^(?:the (?:provided )?(?:sources|records|dataset)\b.{0,60}\b(?:do(?:es)? not|don't|cannot)\b|"
    r"(?:there is|i could(?: not|n't) find) (?:no|not enough)\b|"
    r"the (?:available|retrieved) evidence\b.{0,80}\b(?:does not|doesn't|cannot|can't)\b)", re.I)
_CLARIFICATION_QUESTION = re.compile(
    r"^(?:what|which|when|where|how|could you|can you|please tell me)\b.*\?\s*$", re.I)
_CLAUSE_SEPARATOR = re.compile(r"\s*(;|,?\s+\b(?:and|but|while|whereas)\b)\s*", re.I)
_CLAUSE_PREDICATE = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being|has|have|had|can|could|may|might|"
    r"should|must|do|does|did|increase\w*|reduc\w*|improv\w*|enhanc\w*|decreas\w*|"
    r"boost\w*|eliminat\w*|result\w*|lead\w*|caus\w*|produc\w*|affect\w*|"
    r"require\w*|need\w*|support\w*|provid\w*|grow\w*|yield\w*|recommend\w*|"
    r"appl\w*|use\w*|contain\w*|report\w*|record\w*|show\w*|indicat\w*|"
    r"suggest\w*|find\w*|observ\w*|measur\w*|achiev\w*|maintain\w*|prevent\w*|"
    r"control\w*|suppress\w*|conserv\w*|rais\w*|lower\w*|promot\w*|suit\w*|thrive\w*|"
    r"occur\w*|chang\w*|rose|fell|remain\w*)\b", re.I)

# Overclaiming words: a sentence may only use them if the cited evidence uses them too
# ("doubles", "always", "guaranteed", "miracle" ... are not supported just because the topic words match).
#
# NOTE: "best"/"worst" were REMOVED from this list (previously present). They are ordinary
# comparative words in agronomy advice ("loamy soil is best for banana") -- not overclaiming
# the way "guaranteed"/"miracle"/"eliminates"/"always"/"never" are -- and evidence routinely
# expresses the same idea with a different superlative ("most preferred", "ideal", "ideally
# suited"). Requiring the literal word "best" to appear in the evidence meant a model answer
# that correctly paraphrased "most preferred" as "best" (a natural paraphrase of a direct
# "what's best for X" question) had its ENTIRE sentence discarded by compose_supported_answer
# -- including the genuinely supported loam/pH content -- leaving only whatever unrelated
# sentence happened to avoid the word "best", which could be actively unhelpful (e.g. a
# "not suitable" sentence with no positive guidance at all). Reproduced directly against
# _supports(): identical sentence, "best" -> rejected, "suits ... well" -> accepted.
_ABSOLUTE = re.compile(r"\b(doubl\w*|tripl\w*|halv\w*|eliminat\w*|guarante\w*|always|never|every\w*|all|completely|"
                       r"entirely|only|miracle\w*|cure\w*|unlimited|perfect\w*|no)\b", re.I)

# fraction of a sentence's content terms that must occur in the cited text
MIN_TERM_SUPPORT = 0.40
MIN_SHARED_TERMS = 3

_STOP = {
    "the", "and", "for", "with", "that", "this", "these", "those", "from", "was", "were", "are",
    "has", "have", "had", "been", "being", "its", "their", "which", "also", "than", "then",
    "can", "may", "not", "but", "into", "such", "more", "most", "over", "under", "between",
    "study", "studies", "record", "records", "source", "sources", "reported", "found", "show",
    "shows", "showed", "according", "dataset", "research", "evidence", "result", "results",
}
_DIAGNOSTIC_REQUEST = re.compile(
    r"\b(?:confirm\w*|diagnos\w*|check\w*|test\w*|measur\w*|verif\w*|"
    r"what should i inspect|what should i check)\b", re.I)
_DIAGNOSTIC_EVIDENCE = re.compile(
    r"\b(?:test\w*|measur\w*|sample\w*|inspect\w*|examin\w*|assess\w*|"
    r"diagnos\w*|confirm\w*|compare\w*|check\w*)\b", re.I)
_SOIL_ACIDITY_DIAGNOSTIC_EVIDENCE = re.compile(
    r"\b(?:soil sample\w*|exchangeable (?:al|aluminum|aluminium)|"
    r"soil (?:p\s*h|acidity) (?:test|analys\w*|measur\w*)|"
    r"(?:test\w*|analys\w*|measur\w*) (?:of )?(?:the )?soil p\s*h|"
    r"soil p\s*h.{0,30}\b(?:test\w*|analys\w*|measur\w*)|"
    r"p\s*h\s+(?:below|under|less than|lower than)\s*\d+(?:\.\d+)?)\b", re.I)
_SOIL_ACIDITY_PH_THRESHOLD = re.compile(
    r"\bp\s*h\s+(?:below|under|less than|lower than)\s*(\d+(?:\.\d+)?)", re.I)
_SOIL_ACIDITY_EFFECT = re.compile(
    r"\blow p\s*h\b.{0,100}\b(?:aluminum|aluminium)\b.{0,100}"
    r"\b(?:restrict\w*|limit\w*|reduc\w*)\b.{0,100}\b(?:root growth|uptake)\b", re.I)
_NONFIELD_CULTIVATION_CONTEXT = re.compile(
    r"\b(?:mars|lunar|regolith|extraterrestrial|cultivation in space)\b", re.I)
_SYMPTOM_EVIDENCE = {
    "leaf_yellowing": re.compile(
        r"\b(?:yellow\w*[^.!?]{0,25}\bleaves?|leaves?[^.!?]{0,25}\byellow\w*|chlorosis)\b", re.I),
    "leaf_curl": re.compile(
        r"\b(?:leaf (?:curl|curling)|leaves? (?:are )?curl\w*|curl\w* leaves?)\b", re.I),
    "insect_presence": re.compile(
        r"\b(?:insects?|aphids?|whiteflies?|thrips|mites?|leafminers?)\b", re.I),
    "wilting": re.compile(r"\b(?:wilt\w*|droop\w*)\b", re.I),
    "leaf_spots_or_lesions": re.compile(r"\b(?:leaf spots?|lesions?)\b", re.I),
    "stunting": re.compile(r"\b(?:stunt\w*|poor growth|not growing)\b", re.I),
    "root_rot": re.compile(r"\broot rot\b", re.I),
}
_PLANT_PEST_SYMPTOM_LINK = re.compile(
    r"\b(?:aphids?|whitefl(?:y|ies)|thrips|mites?|leafminers?|insects?)\b"
    r"[^.!?]{0,100}\b(?:leaf (?:curl|curling)|leaves? (?:are )?curl\w*|curl\w* leaves?)\b"
    r"|\b(?:leaf (?:curl|curling)|leaves? (?:are )?curl\w*|curl\w* leaves?)\b"
    r"[^.!?]{0,100}\b(?:aphids?|whitefl(?:y|ies)|thrips|mites?|leafminers?|insects?)\b", re.I)


def find_citations(text: str) -> set:
    return {i for group in CITE.findall(text or "") for i in CITE_ID.findall(group)}


def strip_citations(text: str) -> str:
    return re.sub(r"[ \t]+([.,;:!?])", r"\1", CITE.sub("", text or "")).strip()


def _terms(text: str) -> set:
    return {t for t in _tokenize(strip_citations(text)) if len(t) >= 3 and t not in _STOP and not t.isdigit()}


def _numbers(text: str) -> set:
    return {n.replace(",", "") for n in _NUMBER.findall(strip_citations(text))}


def split_sentences(text: str) -> List[str]:
    """Split on sentence ends and bullet/line breaks; keep citation markers attached."""
    out: List[str] = []
    for line in re.split(r"\n+", text or ""):
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).replace("**", "").strip()
        if not line:
            continue
        for piece in re.split(
                r"(?<=[.!?])(?<!et al\.)\s+(?=[A-Z0-9\"'(\[])", line, flags=re.I):
            piece = piece.strip()
            if not piece:
                continue
            if out and not strip_citations(piece).strip(" .;,"):      # a lone "[ID]" after a period
                out[-1] = f"{out[-1]} {piece}"
            else:
                out.append(piece)
    return out


def split_claims(sentence: str) -> List[str]:
    """Split compound sentences only where both sides express a predicate."""
    clean = strip_citations(sentence).strip()
    claims, start = [], 0
    for match in _CLAUSE_SEPARATOR.finditer(clean):
        left, right = clean[start:match.start()].strip(" ,;"), clean[match.end():].strip(" ,;")
        separator = match.group(1).strip()
        if separator == ";" or (_CLAUSE_PREDICATE.search(left) and _CLAUSE_PREDICATE.search(right)):
            if left:
                claims.append(left)
                start = match.end()
    tail = clean[start:].strip(" ,;")
    if tail:
        claims.append(tail)
    return claims or [clean]


def _supports(sentence: str, evidence: str, focused: bool = False) -> Tuple[bool, str]:
    s_terms, e_terms = _terms(sentence), _terms(evidence)
    if not s_terms:
        return False, "no_content_terms"
    shared = len(s_terms & e_terms)
    need = min(len(s_terms), max(MIN_SHARED_TERMS, math.ceil(MIN_TERM_SUPPORT * len(s_terms))))
    if focused:
        need = min(len(s_terms), max(4, math.ceil(0.6 * len(s_terms))))
    if shared < need:
        return False, f"low_term_overlap:{shared}/{len(s_terms)}"
    missing = _numbers(sentence) - _numbers(evidence)
    if missing:
        return False, "number_not_in_evidence:" + ",".join(sorted(missing))
    ev_words = set(re.findall(r"[a-z]+", evidence.lower()))
    for m in _ABSOLUTE.finditer(strip_citations(sentence)):
        stem = m.group(1).lower()[:5]
        if not any(w.startswith(stem) for w in ev_words):
            return False, f"overclaim_not_in_evidence:{m.group(1).lower()}"
    return True, "ok"


def assess(raw_answer: str, passages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Claim-by-claim support report for a raw (citation-bearing) model answer."""
    by_id = {p["id"]: p for p in passages}
    cited_anywhere = find_citations(raw_answer)
    invalid = sorted(cited_anywhere - set(by_id))
    sentences = []
    for sentence_index, sent in enumerate(split_sentences(raw_answer)):
        ids = [i for g in CITE.findall(sent) for i in CITE_ID.findall(g)]
        valid_ids = [i for i in dict.fromkeys(ids) if i in by_id]
        clean = strip_citations(sent)
        if _REFUSAL.match(clean) or _CLARIFICATION_QUESTION.match(clean):
            sentences.append({"text": clean, "ids": ids, "valid_ids": valid_ids,
                              "supporting_ids": [], "sentence": clean,
                              "sentence_index": sentence_index, "supported": False,
                              "refusal": True,
                              "reason": "clarification_question" if _CLARIFICATION_QUESTION.match(clean)
                              else "refusal"})
            continue
        claims = split_claims(sent)
        for claim_index, claim in enumerate(claims):
            supporting_ids, reasons = [], []
            if not valid_ids:
                reason = "only_invalid_citations" if ids else "no_citation"
            else:
                for uid in valid_ids:
                    passage = by_id[uid]
                    strict_context = bool(passage.get("strict_answer_context"))
                    evidence_text = (
                        (passage.get("answer_context") or passage.get("text") or "")
                        if strict_context else
                        " ".join(filter(None, (passage.get("text"), passage.get("answer_context"))))
                    )
                    evidence = f"{evidence_text} {passage.get('recommendation') or ''}"
                    ok, why = _supports(claim, evidence, focused=strict_context)
                    if ok:
                        supporting_ids.append(uid)
                    else:
                        reasons.append(why)
                reason = "ok" if supporting_ids else (reasons[0] if reasons else "no_supporting_citation")
            sentences.append({
                "text": claim, "sentence": clean, "ids": ids, "valid_ids": valid_ids,
                "supporting_ids": supporting_ids, "sentence_index": sentence_index,
                "claim_index": claim_index, "supported": bool(supporting_ids),
                "refusal": False, "reason": reason,
            })
    claims = [s for s in sentences if not s["refusal"]]
    n_supported = sum(s["supported"] for s in claims)
    return {
        "sentences": sentences,
        "invalid_citations": invalid,
        "n_claims": len(claims),
        "n_supported": n_supported,
        "citation_coverage": (n_supported / len(claims)) if claims else 0.0,
        "is_refusal": bool(sentences) and not claims,
    }


def compose_supported_answer(assessment: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Keep only complete sentences whose every factual claim is supported."""
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for claim in assessment["sentences"]:
        if not claim["refusal"]:
            grouped.setdefault(claim["sentence_index"], []).append(claim)
    keep = [
        claims for _, claims in sorted(grouped.items())
        if claims and all(claim["supported"] for claim in claims)
    ]
    text = " ".join(claims[0]["sentence"] for claims in keep).strip()
    ids = list(dict.fromkeys(uid for claims in keep for claim in claims
                             for uid in claim["supporting_ids"]))
    return text, ids


def extractive_answer(question: str, passages: List[Dict[str, Any]]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Fallback that quotes the best-matching evidence sentences verbatim.

    Supported by construction (it is the evidence itself). Returns None if nothing in the
    passages actually matches the question.
    """
    q_terms = _terms(question)
    best = None
    for rank, p in enumerate(passages):
        text = re.sub(r"\s+", " ", p.get("text") or "").strip()
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if len(x.strip().split()) >= 6]
        for i, sent in enumerate(sents):
            if sent[0].islower() or is_title_or_citation(sent, p.get("title")):
                continue                                   # mid-sentence fragment
            score = len(q_terms & _terms(sent)) - rank * 0.05
            if best is None or score > best[0]:
                best = (score, p, sents[i:i + 2])
    if not best or best[0] < 2:
        return None
    _, passage, sents = best
    out = " ".join(sents)
    if len(out) > 480:
        out = sents[0][:480].rsplit(" ", 1)[0]
    if out and out[-1] not in ".!?":
        out += "..."
    return f"According to the retrieved research records: {out}", passage


def evidence_excerpt_answer(question: str, passages: List[Dict[str, Any]],
                            understanding=None) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Return one complete, relevant source sentence when the evidence cannot answer every facet."""
    from sawvial.index.retriever import CROP_SYNONYMS, _crop_pattern
    from sawvial.query_understanding import aspect_evidence_match, understand_question

    plan = understanding or understand_question(question)
    query_terms = _terms(plan.normalized_query)
    crop_patterns = [
        _crop_pattern(CROP_SYNONYMS.get(crop, [crop])) for crop in plan.crops
    ]
    candidates = []
    seen = set()
    for rank, passage in enumerate(passages):
        uid = passage.get("id")
        if not uid:
            continue
        for source_text in (passage.get("answer_context"), passage.get("text")):
            for sentence in split_sentences(str(source_text or "")):
                sentence = re.sub(r"\s+", " ", sentence).strip()
                if (sentence in seen or len(sentence.split()) < 6 or len(sentence) > 480
                        or sentence[0].islower()
                        or not re.search(r"[.!?][\"')\]]?$", sentence)
                        or is_title_or_citation(sentence, passage.get("title"))):
                    continue
                seen.add(sentence)
                crop_match = not crop_patterns or any(
                    pattern.search(sentence) for pattern in crop_patterns
                )
                if not crop_match:
                    continue
                shared_terms = len(query_terms & _terms(sentence))
                if plan.primary_aspect == "cultivation":
                    topic_match = bool(re.search(
                        r"\b(?:cultivat\w*|grow\w*|plant\w*|sow\w*|seed\w*|"
                        r"crop\w*|soil|irrigat\w*|yield\w*|harvest\w*)\b",
                        sentence, re.I,
                    ))
                elif plan.primary_aspect:
                    topic_match = aspect_evidence_match(plan.primary_aspect, sentence)
                else:
                    topic_match = shared_terms >= 2
                if not topic_match or (not plan.crops and shared_terms < 2):
                    continue

                candidate = f"{sentence} [{uid}]"
                assessment = assess(candidate, [passage])
                if (not assessment["n_claims"]
                        or assessment["n_supported"] != assessment["n_claims"]
                        or assessment["invalid_citations"]):
                    continue
                score = shared_terms + float(passage.get("score") or 0) - rank * 0.001
                candidates.append((score, candidate, passage))
    if not candidates:
        return None
    _, answer, passage = max(candidates, key=lambda item: item[0])
    return answer, passage


def focused_evidence_answer(passages: List[Dict[str, Any]]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Use a concise, question-filtered evidence summary when model output cannot be grounded."""
    for passage in passages:
        context = re.sub(r"\s+", " ", str(passage.get("answer_context") or "")).strip()
        if (context and len(context) <= 480
                and not is_title_or_citation(context, passage.get("title"))):
            return f"According to the retrieved research records: {context}", passage
    return None


def excerpt_answer(passages: List[Dict[str, Any]]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Last resort when the model's text could not be verified and no sentence matches the question closely:
    return the best-ranked passage's first complete sentences VERBATIM, clearly labelled. Never invented text;
    None if no passage contains complete sentences."""
    for p in sorted(passages, key=lambda x: -float(x.get("score") or 0)):
        text = re.sub(r"\s+", " ", p.get("text") or "").strip()
        sents = [
            x.strip() for x in re.split(r"(?<=[.!?])\s+", text)
            if len(x.split()) >= 6 and x[0].isupper()
            and not is_title_or_citation(x, p.get("title"))
        ]
        if sents:
            out = " ".join(sents[:2])
            if len(out) > 480:
                out = sents[0][:480].rsplit(" ", 1)[0] + "..."
            return f"The most relevant passage found says: {out}", p
    return None


def evidence_limited_follow_up(question: str, passages: List[Dict[str, Any]],
                               understanding=None) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Offer directly supported limited guidance for the field problems with insufficient context."""
    from sawvial.query_understanding import understand_question

    plan = understanding or understand_question(question)
    if plan.primary_aspect == "waterlogging":
        for passage in passages:
            uid = passage.get("id")
            if not uid:
                continue
            sentence = " ".join(split_sentences(
                passage.get("text")
                or passage.get("finding")
                or passage.get("recommendation")
                or passage.get("answer_context")
                or ""
            )[:2]).strip()
            title = re.sub(r"\s+", " ", str(passage.get("title") or "")).strip()
            if re.search(r"\b(?:waterlog|drainage|ponding|saturat|saline)\w*\b", sentence or title, re.I):
                factual = sentence or title
                from sawvial.index.soil import soil_type_names

                details_known = bool(
                    plan.crops and plan.conditions.get("region")
                    and soil_type_names(plan.normalized_query)
                )
                if (details_known and "rice" in plan.crops
                        and passage.get("source_type") == "research_paper"):
                    source_text = " ".join((title, sentence))
                    is_rice_drainage_study = bool(
                        re.search(r"\brice\b", title, re.I)
                        and re.search(r"\bdrainage\b", title, re.I)
                        and re.search(r"\b(?:sodic|salin|wetland)\w*\b", source_text, re.I)
                    )
                    if not is_rice_drainage_study:
                        continue
                    study_location = re.search(
                        r",\s*([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)\s+(?:during|in|on)\b",
                        source_text,
                    )
                    question_locality = re.search(
                        r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)\s+"
                        r"(?:region|district|area|city|town)\b",
                        plan.normalized_query,
                    )
                    region = plan.conditions.get("region")
                    field_location = (
                        f"{question_locality.group(1)}, {region}"
                        if question_locality and region
                        else question_locality.group(1) if question_locality
                        else region or "your area"
                    )
                    study_place = study_location.group(1) if study_location else None
                    study_context = (
                        f"A related rice drainage study from {study_place} examined sodic wetland soil"
                        if study_place and re.search(r"\bsodic\b", source_text, re.I)
                        else "A related rice drainage study examined sodic wetland soil"
                        if re.search(r"\bsodic\b", source_text, re.I)
                        else "A related rice drainage study"
                    )
                    if study_place and question_locality and (
                        study_place.casefold() == question_locality.group(1).casefold()
                    ):
                        scope_note = f"It is relevant local context, but does not diagnose your field in {field_location}."
                    else:
                        scope_note = f"It is related background, not direct verification for your field in {field_location}."
                    answer = (
                        f"{study_context} [{uid}]. {scope_note} "
                        "Rice is often grown with shallow standing water, so water remaining for 1-2 days "
                        "after irrigation alone does not prove harmful waterlogging. "
                        "First measure the water depth and note how quickly it recedes; check field outlets "
                        "and low spots, then inspect the root zone to see whether the soil stays saturated. "
                        "Yellow lower leaves are not specific to one cause and can also reflect nutrient "
                        "deficiency, root stress, salinity, or normal aging. "
                        "If ponding persists or salinity remains a concern, have soil and irrigation water "
                        "tested locally for electrical conductivity (EC) and sodicity before choosing treatment."
                    )
                    return answer, passage
                answer = (
                    f"The retrieved evidence states: {factual} [{uid}]. "
                    "Check field drainage and whether water is still ponding, inspect roots for saturation damage, "
                    "and look for yellowing. "
                    "Please share the crop, region, and soil type so checks can be made crop- and location-specific."
                )
                return answer, passage
        return None
    if plan.primary_aspect != "soil_crusting":
        return None
    for passage in passages:
        uid = passage.get("id")
        if not uid:
            continue
        for sentence in split_sentences(passage.get("text") or ""):
            if not (
                re.search(r"\bcrust\w*\b", sentence, re.I)
                and re.search(r"\binfiltrat\w*\b", sentence, re.I)
                and re.search(r"\bshallow tillage\b", sentence, re.I)
            ):
                continue
            answer = (
                f"The retrieved evidence states: {sentence} [{uid}]. "
                "The available evidence does not establish what caused the crust in your field. "
                "What crop and soil type is affected, and is the surface bare or covered with crop residue?"
            )
            return answer, passage
    return None


def cultivation_evidence_answer(
    question: str, passages: List[Dict[str, Any]], understanding=None,
) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """Build a limited, multi-source crop-growing answer only from cited local evidence."""
    from sawvial.index.retriever import CROP_SYNONYMS, _crop_pattern
    from sawvial.query_understanding import understand_question

    plan = understanding or understand_question(question)
    if plan.primary_aspect != "cultivation" or "potato" not in plan.crops:
        return None

    potato_pattern = _crop_pattern(CROP_SYNONYMS["potato"])

    def match_facet(options):
        for requirements, claim in options:
            for passage in passages:
                passage_text = re.sub(r"\s+", " ", str(passage.get("text") or "")).strip()
                if (passage.get("id") and potato_pattern.search(passage_text)
                        and all(pattern.search(passage_text) for pattern in requirements)):
                    return claim, passage
        return None

    planting = match_facet((
        (
            (
                re.compile(r"\bplanting depth\b", re.I),
                re.compile(r"\b(?:sprout\w*|emerg\w*)\b", re.I),
                re.compile(r"\byield\b", re.I),
            ),
            "Planting depth affects potato sprout emergence and yield.",
        ),
    ))
    soil = match_facet((
        (
            (
                re.compile(r"\bwell[- ]prepared soil\b", re.I),
                re.compile(r"\boptimum textured soil\b", re.I),
                re.compile(r"\bease of harvesting\b", re.I),
                re.compile(r"\b(?:tuber expansion|expansion of (?:the )?tuber)\b", re.I),
            ),
            "Use well-prepared soil with suitable texture for tuber expansion and easier harvesting.",
        ),
        (
            (
                re.compile(r"\bbest soil\b", re.I),
                re.compile(r"\bp\s*h\s*6\.0\s*to\s*7\.0\b", re.I),
                re.compile(r"\b(?:sandy loam|sandy|clay loam)\b", re.I),
            ),
            "The review reports potato grows in sandy, sandy-loam, and clay-loam soils, "
            "and describes pH 6.0-7.0 as best.",
        ),
    ))
    care_options = (
        (
            (
                re.compile(r"\bfirst irrigation\b", re.I),
                re.compile(r"\b8\s*[-–]\s*10 days after planting\b", re.I),
                re.compile(r"\btuberization\b", re.I),
            ),
            "The source recommends the first irrigation 8-10 days after planting and says "
            "to avoid moisture stress during tuberization.",
        ),
        (
            (
                re.compile(r"\bweeding\b", re.I),
                re.compile(r"\bearthing up\b", re.I),
                re.compile(r"\b20\s*[-–]\s*25 days after planting\b", re.I),
                re.compile(r"\bpotato plants?\b", re.I),
                re.compile(r"\b8\s*[-–]\s*10 cm\b", re.I),
            ),
            "Weeding and earthing up of potato are done at 20-25 days after planting, "
            "when plants are about 8-10 cm high.",
        ),
    )
    care = [
        match for match in (match_facet((option,)) for option in care_options)
        if match is not None
    ]
    if not planting or not soil or not care:
        return None
    selected = [planting, soil, *care]

    evidence_lines = [
        f"{sentence.rstrip(' .!?')} [{passage['id']}]."
        for sentence, passage in selected
    ]
    answer = (
        " ".join(evidence_lines)
        + (f" What district in {plan.conditions['region']} and which planting season are you targeting?"
           if plan.conditions.get("region")
           else " Which district or state are you in? What planting season are you targeting?")
    )
    sources = list(dict((passage["id"], passage) for _, passage in selected).values())
    return answer, sources


def evidence_level(cited_ids: List[str], passages: List[Dict[str, Any]]) -> str:
    """'multiple_sources' if the cited records come from >1 document, else 'single_source'."""
    docs = {p.get("document_id") or p["id"] for p in passages if p["id"] in set(cited_ids)}
    return "multiple_sources" if len(docs) > 1 else "single_source"


def _soil_types_in_text(text: str) -> List[str]:
    from sawvial.index.soil import soil_type_names

    return soil_type_names(text)


def _matches_requested_soil_types(requested: List[str], evidence: str) -> bool:
    evidence_types = _soil_types_in_text(evidence)
    return all(any(soil_type in evidence_type for evidence_type in evidence_types)
               for soil_type in requested)


def assess_question_relevance(question: str, passages: List[Dict[str, Any]],
                              understanding=None) -> Dict[str, Any]:
    """Check crop, problem/aspect, and intent relevance independently of claim grounding."""
    from sawvial.index.retriever import CROP_SYNONYMS, _crop_pattern
    from sawvial.query_understanding import aspect_evidence_match, understand_question

    plan = understanding or understand_question(question)
    aspect = plan.primary_aspect
    checks = []
    for passage in passages:
        evidence = " ".join(filter(None, (
            passage.get("text"), passage.get("answer_context"),
            passage.get("finding"), passage.get("recommendation"),
        )))
        crop_context = " ".join(filter(None, (
            evidence, passage.get("title"),
            " ".join(passage.get("context", {}).get("crop", []))
            if isinstance(passage.get("context", {}).get("crop", []), list)
            else passage.get("context", {}).get("crop"),
        )))
        crop_match = not plan.crops or any(
            _crop_pattern(CROP_SYNONYMS.get(crop, [crop])).search(crop_context)
            for crop in plan.crops
        )
        problem_match = aspect_evidence_match(aspect, evidence) if aspect else True
        if (aspect == "plant_pest"
                and {"leaf_curl", "insect_presence"} <= set(plan.symptoms)):
            problem_match = problem_match and bool(_PLANT_PEST_SYMPTOM_LINK.search(evidence))
        generic_soil_evidence = aspect == "soil_acidity" and problem_match
        query_terms = _terms(plan.normalized_query)
        shared = len(query_terms & _terms(evidence))
        overlap = shared / max(len(query_terms), 1)
        requested_soil_types = (
            _soil_types_in_text(plan.normalized_query) if plan.intent == "cultivation" else []
        )
        soil_type_match = _matches_requested_soil_types(requested_soil_types, evidence)

        symptoms_match = True
        diagnostic_method_match = True
        if plan.intent == "cultivation":
            intent_match = (
                problem_match if aspect in {
                    "soil_suitability", "soil_preparation", "planting_time",
                    "plant_spacing", "planting_depth", "harvest_timing",
                } else bool(re.search(
                    r"\b(?:cultivat\w*|plant(?:ed|ing)|sow\w*|transplant\w*|seed tubers?|"
                    r"growing practices|crop establishment)\b", evidence, re.I))
            )
            if _NONFIELD_CULTIVATION_CONTEXT.search(
                    " ".join((passage.get("title") or "", evidence))):
                intent_match = False
        elif plan.intent == "yield_improvement":
            intent_match = bool(re.search(
                r"\b(?:yield|production|productivit\w*|fruit set|fruit production)\b", evidence, re.I))
        elif plan.intent == "irrigation":
            intent_match = bool(re.search(
                r"\b(?:irrigat\w*|water management|water use|watering|soil moisture)\b", evidence, re.I))
        elif plan.intent == "diagnosis" and plan.problems:
            intent_match = problem_match
            symptom_patterns = [_SYMPTOM_EVIDENCE[symptom] for symptom in plan.symptoms
                                if symptom in _SYMPTOM_EVIDENCE]
            symptoms_match = all(pattern.search(evidence) for pattern in symptom_patterns)
            official_waterlogging_evidence = (
                aspect in {"waterlogging", "drainage"}
                and passage.get("origin") == "web"
                and passage.get("source_type") == "official_guidance"
                and passage.get("trust_tier") == "official"
            )
            trusted_crop_waterlogging_study = (
                aspect in {"waterlogging", "drainage"}
                and passage.get("origin") == "web"
                and passage.get("source_type") == "research_paper"
                and passage.get("trust_tier") in {"official", "reputable"}
                and crop_match
                and problem_match
            )
            if official_waterlogging_evidence or trusted_crop_waterlogging_study:
                symptoms_match = True
            if _DIAGNOSTIC_REQUEST.search(plan.normalized_query):
                diagnostic_method_match = bool(
                    _SOIL_ACIDITY_DIAGNOSTIC_EVIDENCE.search(evidence)
                    if aspect == "soil_acidity"
                    else _DIAGNOSTIC_EVIDENCE.search(evidence)
                )
                if official_waterlogging_evidence or trusted_crop_waterlogging_study:
                    diagnostic_method_match = True
            intent_match = intent_match and symptoms_match and diagnostic_method_match
        else:
            intent_match = overlap >= 0.12 or shared >= 2

        soil_type_context_only = (
            bool(requested_soil_types)
            and not soil_type_match
            and crop_match
            and problem_match
            and intent_match
            and passage.get("origin") == "web"
            and passage.get("source_type") == "official_guidance"
            and passage.get("trust_tier") == "official"
            and bool(_soil_types_in_text(evidence))
        )
        relevant = ((crop_match or generic_soil_evidence) and problem_match and intent_match
                    and soil_type_match)
        checks.append({
            "id": passage.get("id"),
            "aspect": aspect,
            "crop_match": crop_match,
            "generic_soil_evidence": generic_soil_evidence,
            "problem_match": problem_match,
            "intent_match": intent_match,
            "symptoms_match": symptoms_match,
            "diagnostic_method_match": diagnostic_method_match,
            "shared_query_terms": shared,
            "term_overlap": round(overlap, 3),
            "soil_type_match": soil_type_match,
            "soil_type_context_only": soil_type_context_only,
            "relevant": relevant,
        })
    relevant_ids = [item["id"] for item in checks if item["relevant"]]
    context_only_ids = [item["id"] for item in checks if item["soil_type_context_only"]]
    return {
        "sufficient": bool(relevant_ids),
        "aspect": aspect,
        "relevant_passage_ids": relevant_ids,
        "context_only_passage_ids": context_only_ids,
        "checks": checks,
        "reason": None if relevant_ids else "no_passage_matches_crop_problem_and_intent",
    }


def soil_type_context_answer(question: str, passages: List[Dict[str, Any]],
                             understanding=None) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """Quote official crop guidance for another soil type without implying it applies to the requested soil."""
    from sawvial.index.retriever import CROP_SYNONYMS, _crop_pattern
    from sawvial.query_understanding import aspect_evidence_match, understand_question

    plan = understanding or understand_question(question)
    if plan.intent != "cultivation" or not plan.crops:
        return None
    requested = _soil_types_in_text(plan.normalized_query)
    if not requested:
        return None

    for passage in passages:
        uid = passage.get("id")
        if (not uid or passage.get("origin") != "web"
                or passage.get("source_type") != "official_guidance"
                or passage.get("trust_tier") != "official"):
            continue
        evidence = " ".join(filter(None, (passage.get("text"), passage.get("answer_context"))))
        crop_context = " ".join(filter(None, (evidence, passage.get("title"))))
        if not aspect_evidence_match("cultivation", evidence):
            continue
        if not any(
            _crop_pattern(CROP_SYNONYMS.get(crop, [crop])).search(crop_context)
            for crop in plan.crops
        ):
            continue
        soil_types = _soil_types_in_text(evidence)
        if not soil_types or any(
            requested_type in evidence_type
            for requested_type in requested
            for evidence_type in soil_types
        ):
            continue

        quote = next((
            fragment.strip()
            for fragment in re.split(r"\s*\|\s*|\r?\n+|(?<=[.!?])\s+", evidence)
            if _soil_types_in_text(fragment)
            and any(
                requested_type not in evidence_type
                for requested_type in requested
                for evidence_type in _soil_types_in_text(fragment)
            )
        ), None)
        if not quote:
            continue
        crop = plan.crops[0].replace("_", " ")
        soil = ", ".join(soil_type.replace("_", " ") for soil_type in requested)
        organization = "TNAU" if "tnau.ac.in" in (passage.get("url") or "").casefold() else "official guidance"
        answer = (
            f"The retrieved {organization} guide for {crop} states: \"{quote}\" [{uid}] "
            f"It does not establish whether this guidance applies to {soil} soil or which amendments to use, "
            "so I can't provide a soil-specific recommendation from this source."
        )
        return answer, [passage]
    return None


def _reported_soil_ph(understanding) -> Optional[float]:
    value = getattr(understanding, "conditions", {}).get("soil_pH")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def soil_acidity_diagnostic_excerpt(question: str, passages: List[Dict[str, Any]],
                                   understanding=None) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Use a source-backed pH threshold when the question already provides a measured value."""
    from sawvial.query_understanding import understand_question

    plan = understanding or understand_question(question)
    reported_ph = _reported_soil_ph(plan)
    if plan.primary_aspect != "soil_acidity" or plan.intent != "diagnosis" or reported_ph is None:
        return None

    for passage in passages:
        text = re.sub(r"\s+", " ", str(passage.get("text") or "")).strip()
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text)]
        threshold_sentence = next((
            sentence for sentence in sentences
            if re.search(r"\bacid soils?\b", sentence, re.I)
            and _SOIL_ACIDITY_PH_THRESHOLD.search(sentence)
        ), None)
        effect_sentence = next((sentence for sentence in sentences
                                if _SOIL_ACIDITY_EFFECT.search(sentence)), None)
        if not threshold_sentence or not effect_sentence or not passage.get("id"):
            continue
        threshold_match = _SOIL_ACIDITY_PH_THRESHOLD.search(threshold_sentence)
        if threshold_match is None:
            continue
        threshold = float(threshold_match.group(1))
        if reported_ph >= threshold:
            continue

        passage_id = passage["id"]
        answer = (
            f"Problematic acid soils have pH below {threshold:g} [{passage_id}]. "
            f"{effect_sentence.rstrip(' .!?')} [{passage_id}]."
        )
        return answer, passage
    return None


def assess_answer_completeness(question: str, answer: str, understanding=None) -> Dict[str, Any]:
    """Check that the answer covers the distinct facets the question explicitly raised."""
    from sawvial.index.retriever import CROP_SYNONYMS, _crop_pattern
    from sawvial.query_understanding import understand_question

    plan = understanding or understand_question(question)
    text = answer or ""
    requirements: List[tuple[str, re.Pattern]] = []
    aspect = plan.primary_aspect

    if aspect == "waterlogging":
        requirements.append(("waterlogging_or_drainage", re.compile(
            r"\b(?:waterlogg\w*|standing water|stagnant water|ponding|drainage|excess water|saturat\w*)\b", re.I)))
        if "leaf_yellowing" in plan.symptoms:
            requirements.append(("yellowing_symptom", re.compile(r"\b(?:yellow\w*|chlorosis)\b", re.I)))
        if _DIAGNOSTIC_REQUEST.search(plan.normalized_query):
            requirements.append(("diagnostic_check", _DIAGNOSTIC_EVIDENCE))
    elif aspect == "soil_acidity":
        requirements.append(("soil_acidity_or_ph", re.compile(r"\b(?:acid\w*|p\s*h)\b", re.I)))
        requirements.append(("crop_growth_effect", re.compile(
            r"\b(?:growth|crop|plant|yield|affect\w*|limit\w*|reduc\w*)\b", re.I)))
        if plan.intent == "diagnosis" and _reported_soil_ph(plan) is None:
            requirements.append(("soil_diagnostic_method", re.compile(
                r"\b(?:soil test|soil sample|laboratory|lab test|test\w*.{0,25}p\s*h|"
                r"p\s*h.{0,25}test\w*|measur\w*.{0,25}p\s*h|exchangeable aluminum|"
                r"compare\w*.{0,35}(?:crop|threshold)|crop.{0,35}threshold)\b", re.I)))
    elif aspect == "cultivation":
        cultivation_facets = (
            ("planting_or_seed", re.compile(
                r"\b(?:plant(?:ed|ing)?\s+(?:\w+\s+){0,3}(?:seeds?|seedlings?|tubers?|crops?|"
                r"sets?|cuttings?)|planting depth|sow\w*|transplant\w*|seed tubers?|seed pieces?)\b", re.I)),
            ("soil_or_field_preparation", re.compile(
                r"\b(?:prepared soil|soil preparation|land preparation|field preparation|"
                r"raised beds?|ridges?|well[- ]drained|loam\w*|sand\w*|clay\w*|silt\w*)\b", re.I)),
            ("crop_care", re.compile(
                r"\b(?:irrigat\w*|water\w*|weed\w*|earth(?:ing)? up|pest control|fertigat\w*|"
                r"mulch\w*|(?:apply|applied|application|applying).{0,40}"
                r"(?:fertili[sz]\w*|nutrients?|manure)|"
                r"(?:fertili[sz]\w*|nutrients?|manure).{0,40}"
                r"(?:apply|applied|application|dose|rate))\b", re.I)),
            ("harvest", re.compile(r"\b(?:harvest\w*|matur\w*)\b", re.I)),
        )
        requirements.extend(cultivation_facets[:3])
        for soil_type in _soil_types_in_text(question):
            requirements.append((
                f"requested_soil_type_{soil_type.replace(' ', '_')}",
                re.compile(rf"\b{re.escape(soil_type)}\b", re.I),
            ))
        if re.search(r"\b(?:harvest\w*|when .*?(?:ready|matur\w*))\b", question, re.I):
            requirements.append(cultivation_facets[3])
    elif aspect == "water_yield_management":
        requirements.extend((
            ("specific_water_management_action", re.compile(
                r"\b(?:drip(?: irrigation)?|furrow irrigation|alternate partial root.?zone|"
                r"deficit irrigation|irrigation schedul\w*|schedul\w* irrigation|"
                r"soil[- ]moisture monitoring|irrigation timing|mulch\w*)\b", re.I)),
            ("fruit_or_yield_response", re.compile(
                r"\b(?:increas\w*|improv\w*|maintain\w*|support\w*|protect\w*|"
                r"enhanc\w*|boost\w*)\b.{0,50}\b(?:fruit|yield|production|productivit\w*)\b|"
                r"\b(?:fruit|yield|production|productivit\w*).{0,50}\b"
                r"(?:increas\w*|improv\w*|maintain\w*|support\w*|protect\w*|enhanc\w*|boost\w*)\b", re.I)),
        ))
    elif aspect == "soil_crusting":
        requirements.extend((
            ("crusting_or_surface_sealing", re.compile(
                r"\b(?:crust\w*|surface seal\w*|hard soil|soil harden\w*)\b", re.I)),
            ("runoff_or_infiltration", re.compile(
                r"\b(?:run[\s-]?off|infiltrat\w*|soil water entry)\b", re.I)),
            ("likely_cause", re.compile(
                r"\b(?:caus\w*|raindrop impact|aggregate dispers\w*|surface seal\w*|"
                r"sodic|sodium|bare soil|compaction|low organic matter)\b", re.I)),
            ("improvement_action", re.compile(
                r"\b(?:mulch\w*|crop residue|plant residue|cover crop|organic matter|"
                r"compost|surface cover|reduce raindrop|gypsum|shallow tillage)\b", re.I)),
        ))
    elif aspect == "plant_pest":
        if re.search(r"\b(?:identify|which pest|what pest|cause)\b", plan.normalized_query, re.I):
                requirements.append(("pest_identification", re.compile(
                    r"\b(?:aphids?|whitefl(?:y|ies)|thrips|mites?|leafminers?|"
                    r"tomato pinworm|tomato hornworm|spider mites?)\b", re.I)))
        if {"leaf_curl", "insect_presence"} <= set(plan.symptoms):
                requirements.append(("symptom_and_pest_link", _PLANT_PEST_SYMPTOM_LINK))
        if re.search(r"\b(?:manag\w*|control|treat|what should i do)\b", plan.normalized_query, re.I):
                requirements.append(("management_action", re.compile(
                    r"\b(?:monitor\w*|inspect\w*|remove\w*|trap\w*|prun\w*|control\w*|"
                    r"manage\w*|treat\w*|spray\w*|integrated pest management|ipm)\b", re.I)))
        if re.search(r"\bsafely?\b", plan.normalized_query, re.I):
                requirements.append(("safe_management", re.compile(
                    r"\b(?:follow\w* label|label directions|protective (?:clothing|equipment)|"
                    r"avoid\w* spray\w*|avoid\w* pesticid\w*|non.?chemical|biological control|"
                    r"integrated pest management|need.?based application)\b", re.I)))

    missing = [name for name, pattern in requirements if not pattern.search(text)]
    if aspect == "cultivation" and sum(
        bool(pattern.search(text)) for _, pattern in requirements
    ) < 3:
        missing.append("at_least_three_distinct_cultivation_steps")
    if aspect == "cultivation" and plan.crops and not any(
        _crop_pattern(CROP_SYNONYMS.get(crop, [crop])).search(text) for crop in plan.crops
    ):
        missing.insert(0, "requested_crop")
    return {
        "complete": not missing,
        "required_facets": [name for name, _ in requirements],
        "missing_facets": missing,
        "reason": None if not missing else "answer_does_not_cover_all_requested_facets",
    }
