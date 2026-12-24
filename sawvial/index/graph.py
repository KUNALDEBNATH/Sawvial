"""Lightweight typed graph sidecar for crop- and topic-focused retrieval."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Set

from sawvial.index.soil import (SOIL_TYPES, has_soil_classification_evidence,
                                has_soil_suitability_evidence, is_soil_classification_question,
                                soil_type_names)

GRAPH_SCHEMA_VERSION = 1

_GRAPH_INTENTS = {
    "soil": re.compile(r"\bsoil|loam|clay|sand|silt|p\s*h\b|drainage\b", re.I),
    "water": re.compile(r"\bwater|irrigat|rainfall|moisture\b", re.I),
    "spacing": re.compile(r"\bspac\w*|apart\b", re.I),
    "planting_depth": re.compile(r"\bplant\w*.{0,30}\bdepth|how deep\b", re.I),
    "planting_time": re.compile(
        r"\bwhen (?:to|should|can)\s+(?:plant\w*|transplant\w*|sow\w*)\b"
        r"|\bplanting time|sowing time|transplanting time\b", re.I),
    "harvest": re.compile(r"\bharvest|matur\w*\b", re.I),
    "fertilizer": re.compile(r"\bfertili[sz]\w*|manure|compost|nutrient\w*\b", re.I),
}
_ASPECT_PATTERNS = {
    "soil": re.compile(r"\bsoil|loam|clay|sand|silt|p\s*h\b|drainage\b", re.I),
    "water": re.compile(r"\bwater|irrigat|rainfall|moisture\b", re.I),
    "spacing": re.compile(r"\bspac\w*|apart\b", re.I),
    "planting_depth": re.compile(r"\bdepth\b|\bplant\w*\b.{0,30}\bdeep\b", re.I),
    "planting_time": re.compile(r"\bplant\w*|sow\w*\b", re.I),
    "harvest": re.compile(r"\bharvest|matur\w*\b", re.I),
    "fertilizer": re.compile(r"\bfertili[sz]\w*|manure|compost|nutrient\w*\b", re.I),
}
_SOIL_SUITABILITY_QUESTION = re.compile(
    r"\b(?:good|better|best|ideal|suitable|recommend\w*|growth|grow\w*)\b.{0,50}\bsoil\b"
    r"|\bsoil\b.{0,50}\b(?:good|better|best|ideal|suitable|recommend\w*|growth|grow\w*)\b", re.I)


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _values(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    return []


def build_graph_index(units: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Build typed entity/topic-to-unit edges, retaining the canonical evidence unit IDs."""
    adjacency: Dict[str, Set[str]] = defaultdict(set)
    for unit in units:
        uid = str(unit["id"])
        context = unit.get("context", {})
        classification = unit.get("classification", {})
        evidence = str(unit.get("knowledge", {}).get("evidence", ""))
        text = f"{evidence} {unit.get('retrieval', {}).get('semantic_text', '')}"
        crop_keys = {_key(value) for value in _values(context.get("crop"))}
        for crop in crop_keys:
            adjacency[f"crop:{crop}"].add(uid)

        for field in ("soil_type", "irrigation_method", "irrigation_source", "season", "location"):
            for value in _values(context.get(field)):
                adjacency[f"{field}:{_key(value)}"].add(uid)
        for soil_type in soil_type_names(text):
            adjacency[f"soil_type:{_key(soil_type)}"].add(uid)

        for field, prefix in (("primary_domain", "domain"), ("subdomains", "subdomain"),
                              ("topics", "topic")):
            for value in _values(classification.get(field)):
                adjacency[f"{prefix}:{_key(value)}"].add(uid)

        for intent, pattern in _ASPECT_PATTERNS.items():
            if pattern.search(text) or (intent == "soil" and SOIL_TYPES.search(text)):
                adjacency[f"aspect:{intent}"].add(uid)

        if has_soil_classification_evidence(evidence):
            adjacency["aspect:soil_classification"].add(uid)

        if has_soil_suitability_evidence(evidence):
            adjacency["aspect:soil_suitability"].add(uid)
            for crop in crop_keys:
                adjacency[f"relation:{crop}:soil_suitability"].add(uid)

    return {
        "schema_version": GRAPH_SCHEMA_VERSION,
        "adjacency": {node: sorted(ids) for node, ids in sorted(adjacency.items())},
    }


def graph_candidate_ids(graph: Dict[str, Any], question: str, crops: List[str]) -> List[str]:
    """Return graph-neighbor IDs, including corpus-wide soil-classification evidence."""
    adjacency = graph.get("adjacency", {})
    if is_soil_classification_question(question):
        return sorted(adjacency.get("aspect:soil_classification", []))
    if not crops:
        return []
    crop_ids: Set[str] = set()
    for crop in crops:
        crop_ids.update(adjacency.get(f"crop:{_key(crop)}", []))

    if _SOIL_SUITABILITY_QUESTION.search(question) and "soil" in question.lower():
        direct: Set[str] = set()
        for crop in crops:
            direct.update(adjacency.get(f"relation:{_key(crop)}:soil_suitability", []))
        if direct:
            return sorted(direct)

    intents = [name for name, pattern in _GRAPH_INTENTS.items() if pattern.search(question)]
    if not intents:
        return sorted(crop_ids)

    topic_ids: Set[str] = set()
    for intent in intents:
        topic_ids.update(adjacency.get(f"aspect:{intent}", []))
        for node, ids in adjacency.items():
            if node.startswith(("domain:", "subdomain:", "topic:")) and intent in node:
                topic_ids.update(ids)
    if crop_ids:
        focused = crop_ids & topic_ids
        if focused:
            return sorted(focused)
        return sorted(crop_ids)
    return sorted(topic_ids)
