"""
sawvial.index.retriever
=======================
Query-time retrieval over the index written by ``faiss_builder``.

* The fitted TF-IDF vectorizer and sparse matrix are loaded once and re-used.
* Crop filtering happens BEFORE ranking, so a crop-specific question never has its
  top slots filled with generic records.
* When the index also contains a dense (sentence-transformers) FAISS index, lexical and
  dense rankings are merged with reciprocal-rank fusion (hybrid retrieval). Otherwise
  retrieval is lexical only. Both paths return the same payload.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import scipy.sparse as sp

from sawvial.index.faiss_builder import FORMAT_VERSION, file_sha256
from sawvial.index.graph import GRAPH_SCHEMA_VERSION, build_graph_index, graph_candidate_ids

log = logging.getLogger("sawvial.retriever")

REBUILD_HINT = "python build_dataset.py --skip-build --build-index"


class IndexRebuildNeeded(RuntimeError):
    """The on-disk index is missing, incomplete, from an old format or an incompatible scikit-learn version.
    ensure_index_bundle() repairs this automatically."""

# ---- agricultural vocabulary -------------------------------------------------
# canonical crop name (as used in dataset context.crop) -> surface forms
CROP_SYNONYMS: Dict[str, List[str]] = {
    "rice": ["rice", "paddy"], "wheat": ["wheat"], "maize": ["maize", "corn"],
    "cotton": ["cotton"], "sugarcane": ["sugarcane", "sugar cane"],
    "soybean": ["soybean", "soyabean", "soya bean"],
    "groundnut": ["groundnut", "peanut"], "sunflower": ["sunflower"],
    "mustard": ["mustard", "rapeseed"], "barley": ["barley"],
    "jowar": ["jowar", "sorghum"], "bajra": ["bajra", "pearl millet"],
    "ragi": ["ragi", "finger millet"], "lentil": ["lentil"],
    "chickpea": ["chickpea", "bengal gram"],
    "pigeon pea": ["pigeon pea", "pigeonpea", "arhar", "red gram"],
    "potato": ["potato"], "tomato": ["tomato"], "onion": ["onion"],
    "chilli": ["chilli", "chili"],
    # crops that may be asked about even if the knowledge base has no evidence for them
    "banana": ["banana"], "mango": ["mango"], "brinjal": ["brinjal", "eggplant", "aubergine"],
    "cabbage": ["cabbage"], "cauliflower": ["cauliflower"], "tea": ["tea plant", "tea garden"],
    "coffee": ["coffee"], "jute": ["jute"], "okra": ["okra", "lady's finger", "ladies finger", "bhindi"],
    "cucumber": ["cucumber", "khira"], "carrot": ["carrot", "gajar"],
    "citrus": ["citrus", "orange", "lemon"],
    "apple": ["apple"], "grape": ["grape"], "papaya": ["papaya"], "coconut": ["coconut"],
    "turmeric": ["turmeric"], "ginger": ["ginger"], "millet": ["millet"],
}
GENERIC_CROP_WORDS = {"vegetables", "fruits", "pulses", "crop", "crops"}
MULTI_CROP_QUESTION = re.compile(
    r"\b(which|what|other|another|different|various|all|any|best)\s+(kind\s+of\s+|types?\s+of\s+)?crops?\b", re.I)

QUERY_SYNONYMS: Dict[str, List[str]] = {
    "wue": ["water use efficiency"], "iwue": ["irrigation water use efficiency"],
    "ec": ["electrical conductivity"], "conductivity": ["electrical conductivity"],
    "fym": ["farmyard manure"], "soc": ["soil organic carbon"], "npk": ["nitrogen phosphorus potassium"],
    "earth": ["soil"], "dirt": ["soil"],
    "drip": ["drip irrigation", "micro irrigation"], "sprinkler": ["sprinkler irrigation"],
    "water": ["irrigation", "watering", "moisture"], "spacing": ["spaced", "row spacing"],
    "sunlight": ["sunshine", "light requirement"], "harvest": ["harvesting", "maturity"],
    "buttoning": ["premature curding", "curd initiation"],
    "irrigate": ["irrigation"], "irrigating": ["irrigation"], "watering": ["irrigation"],
    "salty": ["salinity", "saline"], "salt": ["salinity"], "alkaline": ["sodicity", "alkalinity"],
    "fertile": ["fertility"], "fertiliser": ["fertilizer"], "fertilisers": ["fertilizer"],
    "mulch": ["mulching"], "waterlogged": ["waterlogging", "drainage"],
    "erode": ["erosion"], "eroded": ["erosion"], "runoff": ["run-off", "surface runoff"],
    "compost": ["organic manure", "organic amendment"], "manure": ["organic manure"],
    "drought": ["water stress", "moisture stress"], "harvesting": ["rainwater harvesting"],
    "tillage": ["conservation tillage", "zero tillage"], "yield": ["productivity"],
    "acidic": ["acidity", "lime"], "lime": ["liming"],
}
_ABBREV = {"WUE", "IWUE", "FYM", "SOC", "NPK", "EC"}


def expand_query(text: str) -> str:
    """Append agricultural synonyms for words/abbreviations found in the query."""
    words = re.findall(r"[A-Za-z]+", text)
    extra: List[str] = []
    for w in words:
        key = w.lower()
        if key in QUERY_SYNONYMS and (key not in {a.lower() for a in _ABBREV} or w.upper() in _ABBREV):
            extra.extend(QUERY_SYNONYMS[key])
    return f"{text} {' '.join(extra)}" if extra else text


def _crop_pattern(forms: List[str]) -> re.Pattern:
    alt = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
    return re.compile(rf"\b(?:{alt})(?:s|es)?\b", re.I)


def detect_crops(question: str, extra_crops: Optional[set] = None) -> List[str]:
    """Canonical crop names explicitly asked about (empty for multi-crop/generic questions)."""
    if MULTI_CROP_QUESTION.search(question):
        return []
    table = dict(CROP_SYNONYMS)
    for c in (extra_crops or set()):
        if c not in table and c not in GENERIC_CROP_WORDS:
            table[c] = [c]
    return [crop for crop, forms in table.items() if _crop_pattern(forms).search(question)]


# ---- loading -------------------------------------------------------------------
def load_index_bundle(index_dir: str | Path, dataset_dir: str | Path,
                      load_dense_model: bool = True) -> Dict[str, Any]:
    idx, ds = Path(index_dir), Path(dataset_dir)
    meta_file = idx / "index_metadata.json"
    if not meta_file.exists():
        raise IndexRebuildNeeded(f"No index at {idx}. Build it with: {REBUILD_HINT}")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise IndexRebuildNeeded(f"Index at {idx} uses an old format (no format_version={FORMAT_VERSION}). "
                                 f"Rebuild it with: {REBUILD_HINT}")

    missing_files = [n for n in ("id_map.json", "lexical_vectorizer.joblib", "lexical_matrix.npz",
                                 "graph_index.json")
                     if not (idx / n).exists()]
    if missing_files:
        raise IndexRebuildNeeded(f"Index at {idx} is incomplete (missing {', '.join(missing_files)}; the large index "
                           f"files are not stored in git). Rebuild it with: {REBUILD_HINT}")
    import sklearn
    built_with = meta.get("sklearn_version")
    if built_with and built_with != sklearn.__version__:
        raise IndexRebuildNeeded(f"Index at {idx} was built with scikit-learn {built_with}, this is {sklearn.__version__}. "
                                 f"Rebuild it with: {REBUILD_HINT}")
    ids = json.loads((idx / "id_map.json").read_text(encoding="utf-8"))
    graph = json.loads((idx / "graph_index.json").read_text(encoding="utf-8"))
    if graph.get("schema_version") != GRAPH_SCHEMA_VERSION:
        raise IndexRebuildNeeded(f"Index at {idx} has an incompatible graph sidecar. Rebuild with: {REBUILD_HINT}")
    try:
        vectorizer = joblib.load(idx / "lexical_vectorizer.joblib")
    except Exception as exc:                                  # corrupt / incompatible pickle
        raise IndexRebuildNeeded(f"Index vectorizer at {idx} cannot be read ({exc.__class__.__name__}). "
                                 f"Rebuild it with: {REBUILD_HINT}") from exc
    matrix = sp.load_npz(idx / "lexical_matrix.npz").tocsr()
    if matrix.shape[0] != len(ids):
        raise IndexRebuildNeeded(f"Corrupt index at {idx} (rows != ids). Rebuild with: {REBUILD_HINT}")

    ds_file = ds / "knowledge_units.jsonl"
    wanted = set(ids)
    units: Dict[str, Any] = {}
    crop_names: set = set()
    with open(ds_file, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ku = json.loads(line)
            if ku["id"] in wanted:
                units[ku["id"]] = ku
                crop_names.update(str(c).strip().lower() for c in ku.get("context", {}).get("crop", [])
                                  if isinstance(c, str) and c.strip())
    missing = wanted - set(units)
    if missing:
        raise RuntimeError(f"{len(missing)} indexed ids are missing from {ds_file}; "
                           f"the dataset changed since the index was built. Rebuild with: {REBUILD_HINT}")

    stale = bool(meta.get("dataset_sha256")) and meta["dataset_sha256"] != file_sha256(ds_file)
    if stale:
        log.warning("knowledge_units.jsonl changed since the index was built - new/changed records "
                    "are NOT searchable yet. Run: %s", REBUILD_HINT)

    bundle: Dict[str, Any] = {
        "ids": ids, "vectorizer": vectorizer, "matrix": matrix, "units_by_id": units,
        "index_meta": meta, "stale": stale, "crop_names": crop_names, "graph": graph,
        "dense_index": None, "dense_embedder": None, "_crop_masks": {},
    }
    if meta.get("dense") and (idx / "faiss.index").exists():
        try:
            import faiss
            bundle["dense_index"] = faiss.read_index(str(idx / "faiss.index"))
            if load_dense_model:
                from sawvial.embeddings.embedder import SentenceTransformerEmbedder
                bundle["dense_embedder"] = SentenceTransformerEmbedder(meta["dense"]["model_name"])
        except Exception as exc:
            log.warning("Dense index present but unusable (%s); using lexical retrieval only", exc)
            bundle["dense_index"] = bundle["dense_embedder"] = None
    return bundle


def _answerable_mask(bundle: Dict[str, Any]) -> np.ndarray:
    mask = bundle.get("_answerable_mask")
    if mask is None:
        from sawvial.eligibility import is_answerable

        mask = np.fromiter(
            (is_answerable(bundle["units_by_id"][uid]) for uid in bundle["ids"]),
            dtype=bool,
            count=len(bundle["ids"]),
        )
        bundle["_answerable_mask"] = mask
    return mask


_ALL_CROP_PATTERNS = {c: _crop_pattern(forms) for c, forms in CROP_SYNONYMS.items()}


def _crops_in_text(bundle: Dict[str, Any]) -> List[set]:
    """Per index row: the set of known crops mentioned anywhere in the evidence text (cached).
    Kept for warm_up() / anything that wants "does this record mention crop X at all" without the
    multi-crop specificity judgement - crop_mask() itself now uses the sentence-scoped check below
    instead, since this whole-text version is too coarse for that purpose (see _other_crops_near_mention)."""
    if "_text_crops" not in bundle:
        rows = []
        for uid in bundle["ids"]:
            text = bundle["units_by_id"][uid]["knowledge"]["evidence"]
            rows.append({c for c, pat in _ALL_CROP_PATTERNS.items() if pat.search(text)})
        bundle["_text_crops"] = rows
    return bundle["_text_crops"]


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _other_crops_near_mention(text: str, requested) -> int:
    """How many crops OUTSIDE `requested` co-occur, in the same sentence, with at least one of the
    requested crop(s)' mentions.

    Checking the whole evidence text (as crop_mask() originally did) means a long, multi-sentence
    excerpt that mentions a requested crop once in one sentence and two unrelated crops in a
    completely different sentence elsewhere gets penalised as if it were a six-crop list - that's
    too coarse, especially for longer excerpts (common in freshly-ingested web/online research text,
    which tends to carry more surrounding context per passage than the tighter curated-dataset
    excerpts this check was first written against). The real question "is the record a multi-crop
    list/comparison rather than being specifically about the requested crop(s)" is best answered at
    the sentence a mention actually occurs in. Returns the SMALLEST other-crop count across every
    sentence that mentions at least one requested crop, so one well-scoped sentence is enough to
    qualify even if another sentence nearby is more general. `requested` may be a single crop name
    (str) or a set of crop names (for a question naming more than one crop, e.g. a comparison).
    """
    requested = {requested} if isinstance(requested, str) else set(requested)
    patterns = {c: (_ALL_CROP_PATTERNS.get(c) or _crop_pattern([c])) for c in requested}
    best: Optional[int] = None
    for sent in _SENT_SPLIT.split(text):
        if not any(p.search(sent) for p in patterns.values()):
            continue
        others = sum(1 for c, p in _ALL_CROP_PATTERNS.items() if c not in requested and p.search(sent))
        if best is None or others < best:
            best = others
    return best if best is not None else 0  # no sentence matched (e.g. a sentence-boundary quirk) -
                                              # don't penalise for that; the caller already confirmed
                                              # a requested crop appears somewhere in the text


def ensure_index_bundle(index_dir: str | Path, dataset_dir: str | Path, load_dense_model: bool = True) -> Dict[str, Any]:
    """Load the index; if it is missing, incomplete, old, built with another scikit-learn, or STALE (the dataset changed),
    rebuild it from the dataset automatically (lexical, ~15 s) and load the fresh one. No manual command needed."""
    from sawvial.index.faiss_builder import build_index
    ds_file = Path(dataset_dir) / "knowledge_units.jsonl"
    bundle, reason = None, None
    try:
        bundle = load_index_bundle(index_dir, dataset_dir, load_dense_model)
        if bundle["stale"]:
            reason = "the dataset changed since the index was built"
    except IndexRebuildNeeded as exc:
        reason = str(exc).split(" Rebuild", 1)[0].split(" Build it", 1)[0]
    if reason is None:
        return bundle
    if not ds_file.exists():
        raise RuntimeError(f"The index needs rebuilding ({reason}) but {ds_file} does not exist.")
    log.warning("Rebuilding the search index automatically: %s", reason)
    with open(ds_file, encoding="utf-8") as f:
        units = [json.loads(line) for line in f if line.strip()]
    dense_embedder = bundle.get("dense_embedder") if bundle else None
    if bundle and bundle["index_meta"].get("dense") and dense_embedder is None:
        raise RuntimeError(
            "The stale index includes dense retrieval, but its embedding model is unavailable. "
            "Restore the model cache or explicitly rebuild the index with --dense."
        )
    build_index(units, index_dir, dataset_file=ds_file, dense_embedder=dense_embedder)
    return load_index_bundle(index_dir, dataset_dir, load_dense_model)


def bundle_from_units(units: List[Dict[str, Any]], statuses: frozenset, origin: str = "web") -> Optional[Dict[str, Any]]:
    """Small in-memory index over freshly collected records, with the SAME structure as the on-disk bundle,
    so crop gating, synonyms and passage building are shared with local retrieval. Only records that pass the
    normal eligibility rules (usable evidence, no flags, ...) for the given statuses are included.
    Returns None when nothing is eligible."""
    from sawvial.eligibility import is_answerable
    from sawvial.embeddings.embedder import make_tfidf_vectorizer
    eligible = [u for u in units if is_answerable(u, statuses)]
    if not eligible:
        return None
    vec = make_tfidf_vectorizer(max_features=None)
    matrix = vec.fit_transform([u["retrieval"]["semantic_text"] for u in eligible]).tocsr().astype(np.float32)
    crops = {str(c).strip().lower() for u in eligible for c in u.get("context", {}).get("crop", [])
             if isinstance(c, str) and c.strip()}
    return {"ids": [u["id"] for u in eligible], "vectorizer": vec, "matrix": matrix,
            "units_by_id": {u["id"]: u for u in eligible}, "index_meta": {"n_units": len(eligible), "memory": True},
            "stale": False, "crop_names": crops, "graph": build_graph_index(eligible),
            "dense_index": None, "dense_embedder": None,
            "_answerable_mask": np.ones(len(eligible), dtype=bool),
            "_crop_masks": {}, "origin": origin}


def warm_up(bundle: Dict[str, Any]) -> None:
    """Pre-compute the crop-mention cache so the first user request is not slow."""
    _crops_in_text(bundle)


def crop_mask(bundle: Dict[str, Any], crop: str) -> np.ndarray:
    """Boolean mask over index rows: the record is genuinely about `crop`.

    A record qualifies if it mentions the crop (in its context.crop labels or its evidence text)
    AND at most one other crop. A table/list that merely names the crop among many others is NOT
    crop-specific evidence.

    IMPORTANT: context.crop is populated by sawvial.extraction.context_extractor purely from
    vocabulary matches against the raw text - it has no notion of "primary subject" vs. "mentioned
    in a list." Earlier this function treated `crop in labels` as an unconditional match (skipping
    the other-crop check entirely), which meant a record whose context.crop happens to include the
    crop - i.e. almost any record that mentions it at all - bypassed the very check this docstring
    describes. That let e.g. a land-configuration passage listing "cotton, pearl millet, maize,
    chillies, tomato etc." be served as if it were specifically about tomato. The other-crop check
    now always applies, regardless of which signal (context label or text search) found the crop.
    """
    cache = bundle["_crop_masks"]
    if crop not in cache:
        pat = _ALL_CROP_PATTERNS.get(crop) or _crop_pattern([crop])
        mask = np.zeros(len(bundle["ids"]), dtype=bool)
        for pos, uid in enumerate(bundle["ids"]):
            ku = bundle["units_by_id"][uid]
            labels = {str(c).strip().lower() for c in ku.get("context", {}).get("crop", [])}
            evidence = ku["knowledge"]["evidence"]
            title = str(ku.get("source", {}).get("title") or "")
            if crop in labels or pat.search(evidence) or pat.search(title):
                mask[pos] = _other_crops_near_mention(evidence, crop) <= 1
        cache[crop] = mask
    return cache[crop]


def query(bundle: Dict[str, Any], embedder, query_text: str, top_k: int = 5,
          crops: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Ranked, eligible, optionally crop-filtered hits with the full traceable payload."""
    n = len(bundle["ids"])
    allowed = _answerable_mask(bundle).copy()
    if crops:
        crop_allowed = np.zeros(n, dtype=bool)
        for crop in crops:
            crop_allowed |= crop_mask(bundle, crop)
        allowed &= crop_allowed
        if not allowed.any():
            return []
    elif not allowed.any():
        return []

    qvec = bundle["vectorizer"].transform([expand_query(query_text)])
    lex = (bundle["matrix"] @ qvec.T).toarray().ravel()
    lex = np.where(allowed, lex, 0.0)

    dense = None
    dense_embedder = embedder if hasattr(embedder, "encode") else bundle.get("dense_embedder")
    if bundle.get("dense_index") is not None and dense_embedder is not None:
        qd = dense_embedder.encode([query_text]).astype(np.float32)
        d_scores, d_idx = bundle["dense_index"].search(qd, n)
        dense = np.full(n, -1.0, dtype=np.float32)
        dense[d_idx[0][d_idx[0] >= 0]] = d_scores[0][d_idx[0] >= 0]
        dense = np.where(allowed, dense, -1.0)

    if dense is None:
        cand = np.flatnonzero(lex > 0)
        order = cand[np.argsort(lex[cand])[::-1]]
        fused = {int(p): float(lex[p]) for p in order}
    else:                                   # reciprocal-rank fusion, k=60
        lex_rank = {int(p): r for r, p in enumerate(np.argsort(lex)[::-1][:200]) if lex[p] > 0}
        den_rank = {int(p): r for r, p in enumerate(np.argsort(dense)[::-1][:200]) if dense[p] > 0.3}
        scores = {}
        for p in set(lex_rank) | set(den_rank):
            scores[p] = sum(1.0 / (60 + r[p]) for r in (lex_rank, den_rank) if p in r)
        order = sorted(scores, key=scores.get, reverse=True)
        fused = {int(p): scores[p] for p in order}

    graph_crops = crops if crops is not None else detect_crops(query_text, bundle.get("crop_names"))
    graph_ids = graph_candidate_ids(bundle.get("graph", {}), query_text, graph_crops)
    positions = {uid: pos for pos, uid in enumerate(bundle["ids"])}
    graph_order = [positions[uid] for uid in graph_ids if uid in positions and allowed[positions[uid]]]
    graph_position_set = set(graph_order)
    # Graph membership is a candidate-generation signal, not a relevance score. Keep
    # lexical/RRF ordering intact and use graph-only records only to fill empty slots.
    order = list(fused)[:top_k]
    for pos in graph_order:
        if len(order) >= top_k:
            break
        if pos not in fused:
            order.append(pos)
            fused[pos] = 0.0
    fused = {pos: float(fused[pos]) for pos in order}

    results = []
    for rank, pos in enumerate(fused, start=1):
        uid = bundle["ids"][pos]
        ku = bundle["units_by_id"][uid]
        graph_match = pos in graph_order if graph_order else False
        primary = float(lex[pos]) if lex[pos] > 0 else float(dense[pos]) if dense is not None else 0.0
        if graph_match:
            primary = max(primary, 0.12)
        results.append({
            "rank": rank, "score": primary, "fused_score": fused[pos],
            "graph_match": graph_match,
            "dense_score": float(dense[pos]) if dense is not None else None,
            "knowledge_unit_id": uid,
            "evidence": ku["knowledge"]["evidence"],
            "finding": ku["knowledge"].get("finding"),
            "recommendation": ku["knowledge"].get("recommendation"),
            "structured_facts": ku.get("structured_facts", []),
            "validation_status": ku.get("quality", {}).get("validation_status"),
            "primary_domain": ku["classification"]["primary_domain"],
            "subdomains": ku["classification"]["subdomains"],
            "context": ku["context"], "source": ku["source"], "provenance": ku["provenance"],
        })
    return results
