"""
Live research used by /api/ask when the local knowledge base cannot answer.

    discover (configured site search, provider-dependent) -> fetch + extract relevant documents
    -> keep them as pending_review in the research store (NOT verified, NOT in the answerable index)
    -> rank their passages for THIS question with the same retrieval/crop-gating code as local evidence.

Everything returns a report (never raises for network problems) so the API can tell the user honestly what
happened: search failed, nothing relevant was found, or which sources were read.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

from sawvial import settings
from sawvial import grounding
from sawvial.index.passages import retrieve_passages
from sawvial.index.retriever import bundle_from_units, detect_crops
from sawvial.query_understanding import understand_question
from sawvial.research.search import (
    SearchUnavailable, discover, matches_aspect_terms, tier_allowed, trust_tier,
)
from sawvial.research.store import ResearchStore
from sawvial.research import workflow

LIVE_STATUSES = frozenset({"pending_review", "verified"})


def _use_recent_cached_research(
    question: str,
    top_k: int,
    crops: List[str],
    store: ResearchStore,
    query_plan,
    report: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not crops:
        return None

    started = time.monotonic()
    now = datetime.now(timezone.utc)
    max_age = timedelta(days=max(0, settings.RESEARCH_CACHE_DAYS))
    allowed_domains = {
        domain.casefold().lstrip(".") for domain in settings.RESEARCH_ALLOWED_DOMAINS
    }
    cached_records = []
    requested_crops = {str(crop).casefold() for crop in crops}
    for record in store.records():
        if record.get("quality", {}).get("validation_status") not in LIVE_STATUSES:
            continue
        source = record.get("source") or {}
        if source.get("origin") != "online_research":
            continue
        source_url = source.get("final_url") or source.get("url")
        host = (urlparse(source_url or "").hostname or "").casefold()
        if not host or not tier_allowed(trust_tier(source_url)):
            continue
        if allowed_domains and not any(
                host == domain or host.endswith("." + domain) for domain in allowed_domains):
            continue
        try:
            retrieved_at = datetime.fromisoformat(
                str(source.get("retrieved_at", "")).replace("Z", "+00:00"))
            if retrieved_at.tzinfo is None:
                retrieved_at = retrieved_at.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        age = now - retrieved_at
        if age < timedelta(0) or age > max_age:
            continue
        record_crops = record.get("context", {}).get("crop") or []
        if isinstance(record_crops, str):
            record_crops = [record_crops]
        if not {str(crop).casefold() for crop in record_crops}.intersection(requested_crops):
            continue
        title_crops = set(detect_crops(str(source.get("title") or "")))
        if title_crops and not title_crops.issubset(requested_crops):
            continue
        cached_records.append(record)

    aspect_records = [
        record for record in cached_records
        if matches_aspect_terms(
            str((record.get("source") or {}).get("title") or ""),
            query_plan.primary_aspect,
        )
    ]
    if aspect_records:
        cached_records = aspect_records

    bundle = bundle_from_units(cached_records, LIVE_STATUSES, origin="web")
    if bundle is None:
        return None
    found = retrieve_passages(bundle, question, top_k)
    relevance = grounding.assess_question_relevance(question, found["passages"], query_plan)
    relevant_ids = set(relevance["relevant_passage_ids"])
    passages = [
        passage for passage in found["passages"]
        if passage.get("id") in relevant_ids
        and float(passage.get("score") or 0) >= settings.MIN_RETRIEVAL_SCORE
    ]
    report.setdefault("timings_ms", {})["cache_retrieval"] = int(
        (time.monotonic() - started) * 1000)
    if not passages:
        return None

    cached_documents = {}
    for passage in passages:
        url = passage.get("url")
        key = passage.get("document_id") or url
        if not key or key in cached_documents:
            continue
        cached_documents[key] = {
            "url": url,
            "title": passage.get("title"),
            "status": "cached",
            "tier": trust_tier(url),
            "source_type": passage.get("source_type"),
            "reason": "reused recent, relevant research",
        }
    report["documents"] = list(report.get("documents", [])) + list(cached_documents.values())
    report.update(
        status="used",
        cache_used=True,
        cached_documents=len(cached_documents),
        sources_used=sorted({
            passage.get("document_id") for passage in passages if passage.get("document_id")
        }),
    )
    return {
        "report": report,
        "passages": passages,
        "crop_missing": False,
        "records_collected": len(cached_records),
    }


def live_research(question_en: str, top_k: int, store: Optional[ResearchStore] = None,
                  progress: Optional[Callable[..., None]] = None, cancel_event=None) -> Dict[str, Any]:
    """-> {"report": {...}, "passages": [...], "crop_missing": bool}"""
    emit = progress or (lambda *a, **k: None)
    report: Dict[str, Any] = {"attempted": True, "status": "search_failed", "providers": [], "candidates": 0,
                              "documents": [], "documents_read": 0, "failures": [], "queries_for": question_en}
    store = store or ResearchStore()
    if not settings.ONLINE_RESEARCH:
        report.update(attempted=False, status="disabled")
        return {"report": report, "passages": [], "crop_missing": False}
    query_plan = understand_question(question_en)
    search_query = query_plan.rewritten_query
    crops = query_plan.crops or detect_crops(question_en)
    report["query_understanding"] = query_plan.to_dict()
    emit("online_search")
    search_started = time.monotonic()
    try:
        cands, providers = discover(search_query, crops, max_results=settings.RESEARCH_MAX_DOCS * 4)
    except SearchUnavailable as exc:
        report["timings_ms"] = {"search": int((time.monotonic() - search_started) * 1000)}
        report.update(status="search_failed", error=str(exc))
        cached = _use_recent_cached_research(
            question_en, top_k, crops, store, query_plan, report)
        if cached:
            return cached
        return {"report": report, "passages": [], "crop_missing": False}
    report.update(providers=providers, candidates=len(cands),
                  timings_ms={"search": int((time.monotonic() - search_started) * 1000)})
    if not cands:
        report["status"] = "no_results"
        cached = _use_recent_cached_research(
            question_en, top_k, crops, store, query_plan, report)
        if cached:
            return cached
        return {"report": report, "passages": [], "crop_missing": False}

    deadline = time.monotonic() + settings.RESEARCH_TIME_BUDGET_S
    pipe = workflow.get_pipeline()
    reading_started = time.monotonic()
    urls: List[str] = []
    attempts = 0
    records: List[Dict[str, Any]] = []
    bundle = None
    found = {"passages": [], "crop_missing": bool(crops)}
    passages: List[Dict[str, Any]] = []
    context_passages: Dict[str, Dict[str, Any]] = {}
    emit("reading", n=min(len(cands), settings.RESEARCH_MAX_DOCS))
    for c in cands:
        if len(urls) >= settings.RESEARCH_MAX_DOCS or attempts >= settings.RESEARCH_MAX_DOCS * 3:
            break
        if time.monotonic() > deadline:
            report["failures"].append({"url": c.target, "reason": "research time budget exhausted"})
            break
        if cancel_event is not None and cancel_event.is_set():
            break
        targets = [c.target]
        if c.pdf_url and c.landing_url and c.pdf_url != c.landing_url:
            targets.append(c.landing_url)
        reached_source_limit = False
        for target in targets:
            if attempts >= settings.RESEARCH_MAX_DOCS * 3 or time.monotonic() > deadline:
                break
            if cancel_event is not None and cancel_event.is_set():
                break
            attempts += 1
            o = workflow.ingest_url(target, store, pipe, hint=c, cancel_event=cancel_event,
                                    fetch_timeout_s=settings.RESEARCH_FETCH_TIMEOUT_S, deadline=deadline)
            entry = {"url": o.get("final_url") or target, "title": o.get("title") or c.title, "status": o["status"],
                     "tier": o.get("tier"), "source_type": o.get("source_type"), "reason": o.get("reason")}
            report["documents"].append(entry)
            if o["status"] in ("ok", "cached", "duplicate") and o.get("source_url"):
                urls.append(o["source_url"])
                records = store.records_for_urls(urls)
                bundle = bundle_from_units(records, LIVE_STATUSES, origin="web")
                if bundle is not None:
                    found = retrieve_passages(bundle, question_en, top_k)
                    relevance = grounding.assess_question_relevance(
                        question_en, found["passages"], query_plan)
                    relevant_ids = set(relevance["relevant_passage_ids"])
                    context_only_ids = set(relevance.get("context_only_passage_ids", []))
                    context_passages.update({
                        p["id"]: p for p in found["passages"]
                        if p.get("id") in context_only_ids
                        and float(p["score"]) >= settings.MIN_RETRIEVAL_SCORE
                    })
                    passages = [p for p in found["passages"]
                                if p.get("id") in relevant_ids
                                and float(p["score"]) >= settings.MIN_RETRIEVAL_SCORE]
                    relevant_sources = {p.get("document_id") for p in passages if p.get("document_id")}
                    if len(relevant_sources) >= min(2, settings.RESEARCH_MAX_DOCS):
                        reached_source_limit = True
                        break
                break
            report["failures"].append({"url": target, "reason": o.get("reason")})
            if cancel_event is not None and cancel_event.is_set():
                break
            if time.monotonic() > deadline:
                report["failures"].append({"url": target, "reason": "research time budget exhausted"})
                break
        if reached_source_limit:
            break
        if cancel_event is not None and cancel_event.is_set():
            break
        if time.monotonic() > deadline:
            break

    report["timings_ms"]["reading"] = int((time.monotonic() - reading_started) * 1000)
    report["documents_read"] = len(set(urls))
    if not passages:
        cached = _use_recent_cached_research(
            question_en, top_k, crops, store, query_plan, report)
        if cached:
            return cached
    if not passages and context_passages:
        report["status"] = "context_only"
        report["soil_type_context_only"] = True
        report["context_sources"] = sorted({
            p.get("document_id") for p in context_passages.values() if p.get("document_id")
        })
        return {
            "report": report, "passages": [],
            "context_passages": list(context_passages.values()),
            "crop_missing": False, "records_collected": len(records),
        }
    if bundle is None:
        report["status"] = "no_usable_documents" if report["documents"] else "no_results"
        return {"report": report, "passages": [], "crop_missing": bool(crops)}
    report["status"] = "used" if passages else "no_relevant_passages"
    report["sources_used"] = sorted({p.get("document_id") for p in passages if p.get("document_id")})
    return {"report": report, "passages": passages, "crop_missing": found["crop_missing"] and not passages,
            "records_collected": len(records)}
