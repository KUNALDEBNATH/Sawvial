"""
Online discovery for agricultural questions.

Sources (key-less; each failure is reported - never faked):
  * OpenAlex and Crossref  - scholarly metadata (papers, many with open-access PDFs).
  * Official site search and sitemaps - AGRIS, ICAR, TNAU, FAO/FAOSTAT, Data.gov.in, and selected agricultural universities.
  No API key is used or stored anywhere. Third-party search-engine result pages are never scraped;
  official-site result links are discovery metadata only, and extracted document text is required as evidence.

Trust vs permission
  * "May we fetch it?"            safe_http (public addresses only, limits) + optional allowed-domain list.
  * "May it support an answer?"   trust_tier() of the FINAL url after redirects:
        official   research/extension institutions (ICAR, TNAU, FAO, CGIAR/ICRISAT ...)
        reputable  universities, learned publishers, Vikaspedia, PubMed/EuropePMC
        unknown    everything else
    The tier is NEVER inherited from the search provider, from doi.org, or from where a link was found.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote, unquote, urljoin, urlparse
from urllib.robotparser import RobotFileParser

from sawvial import settings
from sawvial.index.retriever import CROP_SYNONYMS, _crop_pattern
from sawvial.index.soil import soil_type_names
from sawvial.query_understanding import QueryUnderstanding, understand_question
from sawvial.research.safe_http import FetchError, UnsafeURL, fetch

OFFICIAL_DOMAINS = (
    "icar.gov.in", "icar.org.in", "epubs.icar.org.in", "krishi.icar.gov.in", "kvk.icar.gov.in",
    "agritech.tnau.ac.in", "tnau.ac.in", "icrisat.org", "iari.res.in", "fao.org", "agris.fao.org",
    "data.gov.in", "api.data.gov.in", "cgiar.org",
    "ars.usda.gov", "nrcs.usda.gov", "extension.org",
    "icar-crida.res.in", "krishikosh.egranth.ac.in", "iiwm.icar.gov.in",
    "nbsslup.icar.gov.in", "cazri.res.in",
)
REPUTABLE_DOMAINS = (
    "vikaspedia.in", "nih.gov", "europepmc.org", "sciencedirect.com", "springer.com", "nature.com",
    "wiley.com", "mdpi.com", "frontiersin.org", "plos.org", "tandfonline.com", "cambridge.org",
    "oup.com", "sagepub.com", "researchgate.net", "masujournal.org",
)
REPUTABLE_SUFFIXES = (".edu", ".ac.in", ".res.in", ".ac.uk", ".edu.au", ".ac.za", ".gov.in")
# Resolvers/aggregators: allowed to be FETCHED, but they say nothing about the destination's trustworthiness.
RESOLVER_DOMAINS = ("doi.org", "dx.doi.org", "hdl.handle.net")
TIER_RANK = {"unknown": 0, "reputable": 1, "official": 2}


class SearchUnavailable(RuntimeError):
    """No provider could be reached/used. The message lists every provider's reason."""


_DISCOVERY_CACHE: Dict[tuple, tuple] = {}
_DISCOVERY_CACHE_LOCK = threading.Lock()
_DISCOVERY_CACHE_TTL_S = 600
_DISCOVERY_CACHE_MAX_ENTRIES = 128


def _host(url: Optional[str]) -> str:
    return (urlparse(url or "").hostname or "").lower().rstrip(".")


def _in(host: str, domains) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def trust_tier(url: Optional[str]) -> str:
    h = _host(url)
    if not h or _in(h, RESOLVER_DOMAINS):
        return "unknown"
    if _in(h, OFFICIAL_DOMAINS):
        return "official"
    if _in(h, REPUTABLE_DOMAINS) or h.endswith(REPUTABLE_SUFFIXES):
        return "reputable"
    return "unknown"


def tier_allowed(tier: str, minimum: Optional[str] = None) -> bool:
    minimum = (minimum or settings.RESEARCH_MIN_TRUST).lower()
    return True if minimum == "any" else TIER_RANK[tier] >= TIER_RANK.get(minimum, 1)


def is_trusted(url: Optional[str]) -> bool:      # kept for callers: "trusted" = official or reputable
    return trust_tier(url) != "unknown"


def classify_source(final_url: str, doi: Optional[str], provider: str, content_type: str) -> str:
    """What kind of statement does this source make?
       research_paper       -> a finding from a specific study/experiment
       official_guidance    -> a recommendation published by an official research/extension body
       informational_article-> a general explanatory page"""
    scholarly = bool(doi) or provider in ("openalex", "crossref", "europepmc") or "journal" in _host(final_url)
    if scholarly or (content_type == "application/pdf" and trust_tier(final_url) == "reputable"):
        return "research_paper"
    if trust_tier(final_url) == "official":
        return "official_guidance"
    return "informational_article"


@dataclass
class Candidate:
    title: str
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    doi: Optional[str] = None
    venue: Optional[str] = None
    landing_url: Optional[str] = None
    pdf_url: Optional[str] = None
    provider: str = ""
    snippet: str = ""

    @property
    def target(self) -> Optional[str]:
        return self.pdf_url or self.landing_url

    @property
    def tier(self) -> str:                     # pre-fetch estimate only; the FINAL url decides later
        return trust_tier(self.target)

    def to_dict(self) -> Dict[str, Any]:
        d = self.__dict__.copy(); d["tier"] = self.tier
        return d


OFFICIAL_RESOURCE_SITES = (
    ("icar.gov.in", "https://icar.gov.in"),
    ("epubs.icar.org.in", "https://epubs.icar.org.in"),
    ("tnau.ac.in", "https://agritech.tnau.ac.in"),
    ("fao.org", "https://www.fao.org"),
    ("data.gov.in", "https://data.gov.in"),
    ("icrisat.org", "https://www.icrisat.org"),
    ("iari.res.in", "https://iari.res.in"),
    ("pau.edu", "https://www.pau.edu"),
    ("hau.ac.in", "https://hau.ac.in"),
    ("gbpuat.ac.in", "https://gbpuat.ac.in"),
)
OFFICIAL_SEARCH_SITES = (
    ("agris.fao.org", "https://agris.fao.org/search/en", "query", "/records/"),
    ("tnau.ac.in", "https://www.tnau.ac.in/", "s", ""),
    ("agritech.tnau.ac.in", "https://agritech.tnau.ac.in/horticulture/", "", "/horticulture/"),
    ("epubs.icar.org.in", "https://epubs.icar.org.in/index.php/IndFarm/search/search", "query", "/article/view/"),
)
_SITEMAP_TYPES = {
    "application/xml", "text/xml", "text/plain", "application/octet-stream",
    "application/gzip", "application/x-gzip",
}
_SITEMAP_MAX_UNCOMPRESSED_BYTES = 8 * 1024 * 1024
_MAX_NESTED_SITEMAPS_PER_INDEX = 4
_MAX_SITEMAP_URLS = 5000
PREFERRED_SOURCE_RANK = (
    ("agris.fao.org", 5),
    ("tnau.ac.in", 4),
    ("epubs.icar.org.in", 4),
    ("icar.gov.in", 3),
    ("icar.org.in", 3),
    ("fao.org", 2),
    ("data.gov.in", 1),
)
_SITE_SEARCH_ASPECTS = {
    "soil_acidity": "soil pH",
    "soil_suitability": "soil",
    "soil_preparation": "soil preparation",
    "soil_crusting": "soil crusting",
    "waterlogging": "waterlogging drainage salinity electrical conductivity",
    "drainage": "soil drainage",
    "nutrient_deficiency": "nutrient deficiency",
    "runoff_infiltration": "runoff infiltration",
    "irrigation": "irrigation",
    "cultivation": "cultivation",
    "planting_time": "planting season",
    "plant_spacing": "plant spacing",
    "planting_depth": "planting depth",
    "harvest_timing": "harvest maturity",
}
_URL_ASPECT_GROUPS = {
    "waterlogging": (("waterlogging", "waterlogged", "drainage", "ponding", "excess water",
                      "water management", "watermanagement", "salinity", "sodic", "salt"),),
    "drainage": (("drainage", "waterlogging", "ponding", "excess water",
                  "water management", "watermanagement"),),
    "soil_acidity": (("acid", "ph", "liming", "lime"),),
    "soil_crusting": (("crust", "surface seal", "runoff"), ("infiltration", "runoff", "water entry")),
    "runoff_infiltration": (("runoff", "infiltration", "water entry"),),
    "nutrient_deficiency": (("deficiency", "deficient", "nutrient", "nitrogen", "phosphorus"),),
    "crop_disease": (("disease", "blight", "rot", "rust", "mildew", "pest"),),
    "seed_quality": (("seed quality", "germination", "viability", "seed health"),),
    "cultivation": (("cultivation", "planting", "growing", "crop production"),),
    "irrigation": (("irrigation", "water management", "watering"),),
    "yield_improvement": (("yield", "production", "productivity", "fruit"),),
    "water_yield_management": (
        ("irrigation", "water management", "watering"),
        ("yield", "production", "productivity", "fruit"),
    ),
    "soil_suitability": (("soil", "texture", "drainage", "pH", "soil type"),),
    "soil_preparation": (("soil preparation", "land preparation", "tillage", "soil amendment"),),
    "planting_time": (("planting", "sowing", "season", "month", "calendar"),),
    "plant_spacing": (("spacing", "distance", "row"),),
    "planting_depth": (("planting depth", "sowing depth", "depth"),),
    "harvest_timing": (("harvest", "maturity", "maturation"),),
}


def _sitemap_locations(content: bytes) -> Tuple[List[str], List[str]]:
    if content.startswith(b"\x1f\x8b"):
        page_urls: List[str] = []
        nested_urls: List[str] = []
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(content)) as compressed:
                class LimitedReader:
                    def __init__(self, source):
                        self.source = source
                        self.bytes_read = 0

                    def read(self, size=-1):
                        remaining = _SITEMAP_MAX_UNCOMPRESSED_BYTES - self.bytes_read
                        read_size = remaining + 1 if size < 0 else min(size, remaining + 1)
                        chunk = self.source.read(read_size)
                        self.bytes_read += len(chunk)
                        if self.bytes_read > _SITEMAP_MAX_UNCOMPRESSED_BYTES:
                            raise FetchError("sitemap exceeds uncompressed size limit")
                        return chunk

                stream = LimitedReader(compressed)
                root_tag = ""
                for event, element in ET.iterparse(stream, events=("start", "end")):
                    tag = element.tag.rsplit("}", 1)[-1].lower()
                    if event == "start" and not root_tag:
                        root_tag = tag
                    elif event == "end":
                        if tag == "loc" and element.text:
                            target = nested_urls if root_tag == "sitemapindex" else page_urls
                            target.append(element.text.strip())
                            element.clear()
                            limit = (
                                _MAX_NESTED_SITEMAPS_PER_INDEX
                                if root_tag == "sitemapindex"
                                else _MAX_SITEMAP_URLS
                            )
                            if len(target) >= limit:
                                break
                        elif tag in ("url", "sitemap"):
                            element.clear()
                return ([], nested_urls) if root_tag == "sitemapindex" else (page_urls, [])
        except ET.ParseError:
            return [], []
        except (OSError, EOFError) as exc:
            raise FetchError("invalid gzip sitemap") from exc
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return [], []
    tag = root.tag.rsplit("}", 1)[-1].lower()
    locations = []
    limit = _MAX_NESTED_SITEMAPS_PER_INDEX if tag == "sitemapindex" else _MAX_SITEMAP_URLS
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1].lower() == "loc" and element.text:
            locations.append(element.text.strip())
            if len(locations) >= limit:
                break
    return ([], locations) if tag == "sitemapindex" else (locations, [])


def _path_has(path: str, term: str) -> bool:
    normalized_path = re.sub(r"[^a-z0-9]+", " ", unquote(path).casefold())
    normalized_term = re.sub(r"[^a-z0-9]+", " ", term.casefold()).strip()
    return bool(normalized_term and re.search(rf"\b{re.escape(normalized_term)}\b", normalized_path))


def matches_aspect_terms(value: str, aspect: Optional[str]) -> bool:
    groups = _URL_ASPECT_GROUPS.get(aspect or "")
    return bool(groups) and all(
        any(_path_has(value, term) for term in group) for group in groups
    )


def _path_has_crop(path: str, crop: str) -> bool:
    normalized_path = re.sub(r"[^a-z0-9]+", " ", unquote(path).casefold())
    return bool(_crop_pattern(CROP_SYNONYMS.get(crop, [crop])).search(normalized_path))


def _official_url_matches(url: str, plan: QueryUnderstanding, crops: List[str]) -> bool:
    path = urlparse(url).path
    crop_match = any(_path_has_crop(path, crop) for crop in crops)
    region = plan.conditions.get("region")
    region_match = bool(region and _path_has(path, region))
    groups = _URL_ASPECT_GROUPS.get(plan.primary_aspect or "")
    issue_path_match = matches_aspect_terms(path, plan.primary_aspect)
    general_issue_aspects = {
        "waterlogging", "drainage", "irrigation", "runoff_infiltration", "soil_suitability",
    }
    if (crops and not crop_match
            and not (plan.primary_aspect == "soil_acidity" and region_match)
            and not (plan.primary_aspect in general_issue_aspects and issue_path_match)):
        return False
    if groups:
        if plan.primary_aspect == "soil_acidity" and ((crops and crop_match) or region_match):
            return True
        return issue_path_match
    terms = [word for word in re.findall(r"[a-z0-9]+", plan.normalized_query.casefold())
             if len(word) > 3 and word not in _QUERY_STOP]
    return sum(_path_has(path, term) for term in set(terms)) >= 2


def _site_sitemap_candidates(root_url: str, plan: QueryUnderstanding, crops: List[str],
                             max_results: int, allowed_domains: List[str]) -> List[Candidate]:
    robots_url = urljoin(root_url.rstrip("/") + "/", "robots.txt")
    try:
        robots = fetch(robots_url, allowed_types={"text/plain", "text/html", "application/octet-stream"},
                       max_bytes=256 * 1024,
                       timeout=settings.RESEARCH_SEARCH_TIMEOUT_S, allowed_domains=allowed_domains,
                       accept="text/plain")
        sitemap_urls = [
            line.split(":", 1)[1].strip()
            for line in robots.content.decode("utf-8", errors="replace").splitlines()
            if line.strip().lower().startswith("sitemap:") and ":" in line
        ]
    except FetchError as exc:
        if exc.status not in {404, 410}:
            raise
        sitemap_urls = []
    fallback_sitemaps = not sitemap_urls
    if not sitemap_urls:
        sitemap_urls = [
            urljoin(root_url.rstrip("/") + "/", path)
            for path in ("sitemap.xml", "sitemap_index.xml", "sitemap-index.xml", "wp-sitemap.xml")
        ]
    page_urls: List[str] = []
    for sitemap_url in sitemap_urls[:3]:
        parsed = urlparse(sitemap_url)
        if parsed.scheme not in ("http", "https") or not _in((parsed.hostname or "").lower(), allowed_domains):
            continue
        try:
            response = fetch(sitemap_url, allowed_types=_SITEMAP_TYPES, max_bytes=2 * 1024 * 1024,
                             timeout=settings.RESEARCH_SEARCH_TIMEOUT_S, allowed_domains=allowed_domains,
                             accept="application/xml,text/xml,text/plain;q=0.9")
        except FetchError as exc:
            is_missing_sitemap = exc.status in {404, 410}
            is_non_sitemap_response = (
                fallback_sitemaps and "content type" in str(exc).casefold()
            )
            if not is_missing_sitemap and not is_non_sitemap_response:
                raise
            continue
        urls, nested = _sitemap_locations(response.content)
        page_urls.extend(urls)
        for nested_url in nested[:_MAX_NESTED_SITEMAPS_PER_INDEX]:
            nested_host = (urlparse(nested_url).hostname or "").lower()
            if _in(nested_host, allowed_domains):
                nested_response = fetch(
                    nested_url, allowed_types=_SITEMAP_TYPES, max_bytes=2 * 1024 * 1024,
                    timeout=settings.RESEARCH_SEARCH_TIMEOUT_S, allowed_domains=allowed_domains,
                    accept="application/xml,text/xml,text/plain;q=0.9")
                nested_urls, _ = _sitemap_locations(nested_response.content)
                page_urls.extend(nested_urls)
        if fallback_sitemaps and (urls or nested):
            break
        if len(page_urls) >= _MAX_SITEMAP_URLS:
            break
    candidates = []
    seen = set()
    for url in page_urls:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not _in((parsed.hostname or "").lower(), allowed_domains):
            continue
        if trust_tier(url) not in ("official", "reputable") or not _official_url_matches(url, plan, crops):
            continue
        key = url.split("#", 1)[0].rstrip("/").lower()
        if key in seen:
            continue
        seen.add(key)
        slug = parsed.path.rsplit("/", 1)[-1]
        title = re.sub(r"\.(?:html?|pdf|xml)$", "", slug, flags=re.I)
        title = re.sub(r"[-_]+", " ", title).strip().title() or "Official agricultural resource"
        candidates.append(Candidate(title=title, landing_url=url, provider="official_sitemap"))
        if len(candidates) >= max_results:
            break
    return candidates


class _SearchResultLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: List[Tuple[str, str]] = []
        self._anchor: Optional[Tuple[str, str, List[str]]] = None
        self._skipped_depth = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag in ("script", "style"):
            self._skipped_depth += 1
        if tag == "a" and not self._skipped_depth:
            attributes = dict(attrs)
            self._anchor = (attributes.get("href") or "", attributes.get("title") or "", [])

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._anchor:
            href, title, text = self._anchor
            self.links.append((href, title or " ".join(" ".join(text).split())))
            self._anchor = None
        if tag in ("script", "style") and self._skipped_depth:
            self._skipped_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._anchor and not self._skipped_depth:
            self._anchor[2].append(data)


class _SearchFormParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.forms: List[Tuple[str, str]] = []
        self._form: Optional[Tuple[str, str, List[str]]] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attributes = dict(attrs)
        if tag == "form":
            self._form = (
                attributes.get("action") or "",
                (attributes.get("method") or "get").casefold(),
                [],
            )
        elif tag in {"input", "button"} and self._form:
            field_name = attributes.get("name") or ""
            field_hint = " ".join((
                field_name,
                attributes.get("type") or "",
                attributes.get("placeholder") or "",
                attributes.get("aria-label") or "",
            )).casefold()
            if re.search(r"\b(?:q|s|query|search|keyword|keywords|keys|term)\b", field_hint):
                self._form[2].append(field_name)

    def handle_endtag(self, tag: str) -> None:
        if tag == "form" and self._form:
            action, method, fields = self._form
            if method == "get":
                field_name = next((name for name in fields if name), "")
                if field_name:
                    self.forms.append((action, field_name))
            self._form = None


def _site_search_query(question: str, crops: Optional[List[str]]) -> str:
    plan = understand_question(question, crops=crops)
    if plan.primary_aspect in _SITE_SEARCH_ASPECTS:
        query = _SITE_SEARCH_ASPECTS[plan.primary_aspect]
        if plan.crops:
            query = f"{plan.crops[0]} {query}"
        soil_types = soil_type_names(plan.normalized_query)
        if plan.intent == "cultivation":
            query = f"{query} {' '.join(soil_types)} soil cultural season seed"
        if plan.conditions.get("region"):
            query = f"{query} {plan.conditions['region']}"
        locality = _locality_hint(plan.normalized_query, plan.conditions.get("region"))
        if locality:
            query = f"{query} {locality}"
        return _compact_query(query, 120)
    queries = build_queries(question, crops, max_queries=1)
    return queries[0] if queries else question[:120]


def _check_search_robots(url: str, allowed_domains: List[str]) -> None:
    if not settings.RESPECT_ROBOTS:
        return
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    try:
        response = fetch(
            urljoin(origin + "/", "robots.txt"),
            allowed_types={"text/plain", "text/html", "application/octet-stream"},
            max_bytes=512 * 1024,
            timeout=settings.RESEARCH_SEARCH_TIMEOUT_S,
            allowed_domains=allowed_domains,
            accept="text/plain",
        )
    except FetchError as exc:
        if exc.status and exc.status >= 500:
            raise SearchUnavailable(f"robots.txt unavailable (HTTP {exc.status}); not searching") from exc
        return
    except UnsafeURL as exc:
        raise SearchUnavailable(str(exc)) from exc
    parser = RobotFileParser()
    parser.parse(response.content.decode("utf-8", errors="replace").splitlines())
    if not parser.can_fetch("SAWVIAL-research", url):
        raise SearchUnavailable("search page is disallowed by robots.txt")


def _site_search_candidates(domain: str, endpoint: str, query_param: str, required_path: str,
                            query: str, max_results: int,
                            allowed_domains: List[str]) -> List[Candidate]:
    if not _in(_host(endpoint), (domain,)):
        raise SearchUnavailable(f"search endpoint is outside the configured {domain} domain")
    search_url = f"{endpoint}?{query_param}={quote(query, safe='')}" if query_param else endpoint
    _check_search_robots(search_url, allowed_domains)
    response = fetch(
        search_url,
        allowed_types={"text/html", "application/xhtml+xml"},
        max_bytes=4 * 1024 * 1024,
        timeout=settings.RESEARCH_SEARCH_TIMEOUT_S,
        allowed_domains=allowed_domains,
        accept="text/html",
    )
    parser = _SearchResultLinkParser()
    parser.feed(response.content.decode("utf-8", errors="replace"))
    terms = {
        word.casefold()
        for word in re.findall(r"[a-z0-9]+", query.casefold())
        if len(word) > 2 and word not in _QUERY_STOP
    }
    candidates = []
    seen = set()
    for href, title in parser.links:
        target = urljoin(search_url, href)
        parsed = urlparse(target)
        path = parsed.path.casefold()
        if parsed.scheme not in ("http", "https") or not _in((parsed.hostname or "").lower(), allowed_domains):
            continue
        if not path or path == "/" or (required_path and required_path not in path):
            continue
        suffix = path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
        if suffix and suffix not in {"html", "htm", "pdf"}:
            continue
        if any(part in path for part in ("/author/", "/tag/", "/category/", "/page/")):
            continue
        title = re.sub(r"\s+", " ", title).strip()
        if title.casefold() in {"read more", "0 comments", "home", "about us"}:
            continue
        if domain == "agritech.tnau.ac.in":
            query_crops = [
                crop for crop, forms in CROP_SYNONYMS.items()
                if _crop_pattern(forms).search(query)
            ]
            candidate_text = re.sub(r"[^a-z0-9]+", " ", f"{title} {path}".casefold())
            if query_crops and not any(
                _crop_pattern(CROP_SYNONYMS[crop]).search(candidate_text)
                for crop in query_crops
            ):
                continue
        if domain == "tnau.ac.in" and re.search(
            r"\b(?:ph\.?d|m\.?sc|b\.?sc|bachelor(?:'s)?|masters?|doctoral)\b",
            title,
            flags=re.I,
        ):
            continue
        if not title:
            title = re.sub(r"\.(?:html?|pdf)$", "", path.rsplit("/", 1)[-1], flags=re.I)
            title = re.sub(r"[-_]+", " ", title).strip().title()
        if not title or not any(term in f"{title} {path}".casefold() for term in terms):
            continue
        target = parsed._replace(fragment="").geturl()
        key = target.rstrip("/").casefold()
        if key in seen:
            continue
        seen.add(key)
        provider = "icar_epubs_search" if domain == "epubs.icar.org.in" else "official_site_search"
        candidates.append(Candidate(title=title, landing_url=target, provider=provider))
        if len(candidates) >= max_results * 4:
            break
    soil_profile_query = (
        domain == "agritech.tnau.ac.in"
        and bool(re.search(r"\b(?:soil|texture|p\s*h|drainage|suitability|organic matter)\b", query, re.I))
    )
    candidates.sort(key=lambda candidate: (
        0 if (
            soil_profile_query
            and re.search(
                r"\b(?:season seed|soil|climate|soil requirement)\b",
                re.sub(
                    r"[^a-z0-9]+", " ",
                    " ".join((candidate.title or "", candidate.target or "")).casefold(),
                ),
            )
        ) else 1,
        -_overlap(candidate, terms),
        candidate.title.casefold(),
    ))
    return candidates[:max_results]


def _krishikosh_search_candidates(root_url: str, query: str, max_results: int,
                                  allowed_domains: List[str]) -> List[Candidate]:
    endpoint = urljoin(root_url.rstrip("/") + "/", "server/api/discover/search/objects")
    search_url = f"{endpoint}?query={quote(query, safe='')}&size={max_results}"
    payload = _krishikosh_api_json(search_url, allowed_domains)
    embedded = payload.get("_embedded")
    search_result = embedded.get("searchResult", {}) if isinstance(embedded, dict) else {}
    search_embedded = search_result.get("_embedded") if isinstance(search_result, dict) else {}
    objects = search_embedded.get("objects", []) if isinstance(search_embedded, dict) else []
    if not isinstance(objects, list):
        return []
    candidates = []
    for result in objects:
        if not isinstance(result, dict):
            continue
        result_embedded = result.get("_embedded")
        item = result_embedded.get("indexableObject", {}) if isinstance(result_embedded, dict) else {}
        if not isinstance(item, dict):
            continue
        handle = str(item.get("handle") or "").strip("/")
        title = re.sub(r"\s+", " ", str(item.get("name") or "")).strip()
        if not title or not handle:
            continue
        metadata = item.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}
        abstract_entries = metadata.get("dc.description.abstract", [])
        if not isinstance(abstract_entries, list):
            abstract_entries = []
        abstract = " ".join(
            str(entry.get("value") or "")
            for entry in abstract_entries
            if isinstance(entry, dict)
        )
        highlights = result.get("hitHighlights") or {}
        highlights = " ".join(
            str(value) for values in highlights.values() if isinstance(values, list) for value in values
        )
        snippet = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", f"{abstract} {highlights}")).strip()
        landing_url = urljoin(root_url.rstrip("/") + "/", f"handle/{handle}")
        file_url = _krishikosh_content_url(item, allowed_domains)
        candidates.append(Candidate(
            title=title,
            landing_url=landing_url,
            pdf_url=file_url,
            provider="krishikosh_api",
            snippet=snippet,
        ))
        if len(candidates) >= max_results:
            break
    return candidates


def _krishikosh_api_json(url: str, allowed_domains: List[str]) -> Dict[str, Any]:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not _in((parsed.hostname or "").lower(), allowed_domains):
        raise UnsafeURL("Krishikosh API link is outside the configured source domain")
    _check_search_robots(url, allowed_domains)
    response = fetch(
        url,
        allowed_types={"application/json", "application/hal+json"},
        max_bytes=4 * 1024 * 1024,
        timeout=settings.RESEARCH_SEARCH_TIMEOUT_S,
        allowed_domains=allowed_domains,
        accept="application/hal+json,application/json",
    )
    payload = json.loads(response.content.decode("utf-8", errors="replace"))
    if not isinstance(payload, dict):
        raise SearchUnavailable("Krishikosh API returned an invalid response")
    return payload


def _krishikosh_content_url(item: Dict[str, Any], allowed_domains: List[str]) -> Optional[str]:
    links = item.get("_links")
    bundle_entry = links.get("bundles") if isinstance(links, dict) else None
    bundle_link = bundle_entry.get("href") if isinstance(bundle_entry, dict) else None
    if not isinstance(bundle_link, str):
        return None
    bundles = _krishikosh_api_json(bundle_link, allowed_domains)
    embedded = bundles.get("_embedded")
    bundle_items = embedded.get("bundles", []) if isinstance(embedded, dict) else []
    if not isinstance(bundle_items, list):
        return None
    ordered_bundles = sorted(
        (bundle for bundle in bundle_items if isinstance(bundle, dict)),
        key=lambda bundle: 0 if str(bundle.get("name", "")).upper() == "TEXT" else 1,
    )
    for bundle in ordered_bundles:
        bundle_name = str(bundle.get("name") or "").upper()
        if bundle_name not in {"TEXT", "ORIGINAL"}:
            continue
        links = bundle.get("_links")
        bitstreams_entry = links.get("bitstreams") if isinstance(links, dict) else None
        bitstreams_link = bitstreams_entry.get("href") if isinstance(bitstreams_entry, dict) else None
        if not isinstance(bitstreams_link, str):
            continue
        bitstreams = _krishikosh_api_json(bitstreams_link, allowed_domains)
        embedded = bitstreams.get("_embedded")
        entries = embedded.get("bitstreams", []) if isinstance(embedded, dict) else []
        if not isinstance(entries, list):
            continue
        for bitstream in entries:
            if not isinstance(bitstream, dict):
                continue
            name = str(bitstream.get("name") or "").casefold()
            size = bitstream.get("sizeBytes")
            if isinstance(size, int) and size > settings.FETCH_MAX_BYTES:
                continue
            if bundle_name == "TEXT" and not name.endswith(".txt"):
                continue
            if bundle_name == "ORIGINAL" and not name.endswith(".pdf"):
                continue
            links = bitstream.get("_links")
            content_entry = links.get("content") if isinstance(links, dict) else None
            content_link = content_entry.get("href") if isinstance(content_entry, dict) else None
            if not isinstance(content_link, str):
                continue
            parsed = urlparse(content_link)
            if (parsed.scheme in {"http", "https"}
                    and _in((parsed.hostname or "").lower(), allowed_domains)):
                return content_link
    return None


def _configured_site_search_candidates(domain: str, root_url: str, query: str,
                                       max_results: int, allowed_domains: List[str]
                                       ) -> Tuple[List[Candidate], List[str]]:
    candidates: List[Candidate] = []
    errors = []
    if domain == "krishikosh.egranth.ac.in":
        try:
            return _krishikosh_search_candidates(root_url, query, max_results, allowed_domains), errors
        except (FetchError, UnsafeURL, SearchUnavailable, ValueError) as exc:
            return [], [str(exc)]

    try:
        home_url = root_url.rstrip("/") + "/"
        _check_search_robots(home_url, allowed_domains)
        home = fetch(
            home_url,
            allowed_types={"text/html", "application/xhtml+xml"},
            max_bytes=4 * 1024 * 1024,
            timeout=settings.RESEARCH_SEARCH_TIMEOUT_S,
            allowed_domains=allowed_domains,
            accept="text/html",
        )
        forms = _SearchFormParser()
        forms.feed(home.content.decode("utf-8", errors="replace"))
    except (FetchError, UnsafeURL, SearchUnavailable) as exc:
        errors.append(str(exc))
        forms = _SearchFormParser()

    endpoints = []
    for action, field_name in forms.forms:
        endpoint = urljoin(root_url.rstrip("/") + "/", action or "/")
        if _in(_host(endpoint), (domain,)):
            endpoints.append((endpoint, field_name))
    if not endpoints:
        endpoints = [
            (root_url.rstrip("/") + "/", "s"),
            (root_url.rstrip("/") + "/search", "q"),
            (root_url.rstrip("/") + "/search/node", "keys"),
        ]
    with ThreadPoolExecutor(max_workers=min(3, len(endpoints))) as executor:
        futures = [
            executor.submit(
                _site_search_candidates, domain, endpoint, field_name, "",
                query, max_results, allowed_domains,
            )
            for endpoint, field_name in endpoints[:3]
        ]
        for future in futures:
            try:
                candidates.extend(future.result())
            except (FetchError, UnsafeURL, SearchUnavailable) as exc:
                errors.append(str(exc))
    unique = {candidate.target: candidate for candidate in candidates if candidate.target}
    return list(unique.values())[:max_results], errors


def _search_site_allowed_domains(domain: str, endpoint: str, configured: List[str]) -> List[str]:
    if not configured:
        return [domain]
    host = _host(endpoint)
    matching = [allowed for allowed in configured
                if _in(domain, (allowed,)) or _in(host, (allowed,))]
    if not matching:
        return []
    return [domain] if any(_in(domain, (allowed,)) for allowed in matching) else matching


def _configured_source_sites() -> List[Tuple[str, str, List[str]]]:
    sites = []
    seen = set()
    for configured_site in settings.RESEARCH_SOURCE_SITES:
        value = configured_site if "://" in configured_site else f"https://{configured_site}"
        parsed = urlparse(value)
        host = (parsed.hostname or "").lower().rstrip(".")
        if (parsed.scheme not in {"http", "https"} or not host
                or parsed.username or parsed.password or parsed.port
                or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
            raise SearchUnavailable(f"invalid configured agricultural source: {configured_site!r}")
        if trust_tier(f"https://{host}") not in {"official", "reputable"}:
            raise SearchUnavailable(
                f"configured agricultural source {host!r} is not in the official/reputable domain list"
            )
        if host not in seen:
            seen.add(host)
            allowed_domains = [host]
            if host.startswith("www."):
                allowed_domains.append(host[4:])
            sites.append((host, f"https://{host}", allowed_domains))
    if not sites:
        raise SearchUnavailable("no agricultural source sites are configured")
    return sites


def _discover_official_resources(question: str, crops: Optional[List[str]],
                                 max_results: int, source_sites_only: bool = False
                                 ) -> Tuple[List[Candidate], List[Dict[str, Any]]]:
    """Find official candidates through native search and site-declared sitemaps."""
    plan = understand_question(question, crops=crops)
    effective_crops = plan.crops
    sites = []
    configured = [allowed.lower().lstrip(".") for allowed in settings.RESEARCH_ALLOWED_DOMAINS]
    if source_sites_only:
        sites = _configured_source_sites()
    else:
        for domain, root in OFFICIAL_RESOURCE_SITES:
            if not configured:
                sites.append((domain, root, [domain]))
                continue
            matching = [allowed for allowed in configured
                        if _in(domain, (allowed,)) or _in(_host(root), (allowed,))]
            if not matching:
                continue
            # Keep a narrower configured subdomain narrow instead of widening it to
            # the site's parent domain when fetching robots.txt and its sitemaps.
            allowed_domains = [domain] if any(_in(domain, (allowed,)) for allowed in matching) else matching
            sites.append((domain, root, allowed_domains))
    search_sites = []
    if not source_sites_only:
        for domain, endpoint, query_param, required_path in OFFICIAL_SEARCH_SITES:
            allowed_domains = _search_site_allowed_domains(domain, endpoint, configured)
            if allowed_domains:
                search_sites.append((domain, endpoint, query_param, required_path, allowed_domains))
    if not sites and not search_sites:
        raise SearchUnavailable("no configured official resource domain is allowed by SAWVIAL_RESEARCH_ALLOWED_DOMAINS")
    failures = []
    candidates: List[Candidate] = []
    successful_sites = 0
    site_reports: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(sites))) as executor:
        futures = [
            executor.submit(_site_sitemap_candidates, root, plan, effective_crops,
                            max_results, allowed_domains)
            for _, root, allowed_domains in sites
        ]
        for (domain, _, _), future in zip(sites, futures):
            try:
                found = future.result()
                successful_sites += 1
                candidates.extend(found)
                site_reports.append({"domain": domain, "status": "ok", "results": len(found), "error": None})
            except (FetchError, UnsafeURL) as exc:
                failures.append(f"{domain}: {exc}")
                site_reports.append({"domain": domain, "status": "failed", "results": 0, "error": str(exc)})
    if source_sites_only:
        query = _site_search_query(question, crops)
        with ThreadPoolExecutor(max_workers=max(1, len(sites))) as executor:
            futures = [
                executor.submit(
                    _configured_site_search_candidates,
                    domain, root, query, max_results, allowed_domains,
                )
                for domain, root, allowed_domains in sites
            ]
            for (domain, _, _), future in zip(sites, futures):
                try:
                    found, errors = future.result()
                    candidates.extend(found)
                    site_reports.append({
                        "domain": domain,
                        "method": "native_search",
                        "status": "ok" if found or not errors else "failed",
                        "results": len(found),
                        "error": "; ".join(errors) if errors and not found else None,
                    })
                    if errors and not found:
                        failures.extend(f"{domain} search: {error}" for error in errors)
                except (FetchError, UnsafeURL, SearchUnavailable) as exc:
                    failures.append(f"{domain} search: {exc}")
                    site_reports.append({
                        "domain": domain,
                        "method": "native_search",
                        "status": "failed",
                        "results": 0,
                        "error": str(exc),
                    })
    if search_sites:
        query = _site_search_query(question, crops)
        with ThreadPoolExecutor(max_workers=len(search_sites)) as executor:
            futures = [
                executor.submit(
                    _site_search_candidates, domain, endpoint, query_param, required_path,
                    "soil acidity" if (
                        domain == "epubs.icar.org.in"
                        and plan.primary_aspect == "soil_acidity"
                        and not plan.crops
                        and not plan.conditions.get("region")
                    ) else query,
                    max_results, allowed_domains,
                )
                for domain, endpoint, query_param, required_path, allowed_domains in search_sites
            ]
            for (domain, endpoint, _, _, _), future in zip(search_sites, futures):
                method = "search"
                if domain == "epubs.icar.org.in":
                    journal = urlparse(endpoint).path.strip("/").split("/")[1]
                    method = f"search:{journal}"
                try:
                    found = future.result()
                    successful_sites += 1
                    candidates.extend(found)
                    site_reports.append({
                        "domain": domain,
                        "method": method,
                        "status": "ok",
                        "results": len(found),
                        "error": None,
                    })
                except (FetchError, UnsafeURL, SearchUnavailable) as exc:
                    failures.append(f"{domain} search: {exc}")
                    site_reports.append({
                        "domain": domain,
                        "method": method,
                        "status": "failed",
                        "results": 0,
                        "error": str(exc),
                    })
    if not successful_sites and failures:
        raise SearchUnavailable("; ".join(failures))
    unique = {}
    for candidate in candidates:
        unique.setdefault(candidate.target, candidate)
    terms = _query_terms_without_region(
        [*build_queries(question, crops), _site_search_query(question, crops)],
        plan.conditions.get("region"),
    )
    ranked = list(unique.values())
    region = plan.conditions.get("region")
    ranked.sort(key=lambda candidate: (
        -_overlap(candidate, terms),
        not _candidate_matches_region(candidate, region),
        -_source_preference_rank(candidate.target),
        candidate.title.casefold(),
    ))
    return ranked[:max_results], site_reports


def _clean_doi(doi: Optional[str]) -> Optional[str]:
    m = re.search(r"10\.\d{4,9}/\S+", doi or "")
    return m.group(0).rstrip(".,;)") if m else None


# ---------------------------------------------------------------- scholarly providers
def parse_openalex(payload: Dict[str, Any]) -> List[Candidate]:
    out = []
    for w in payload.get("results", []):
        if not w.get("title"):
            continue
        best, primary = w.get("best_oa_location") or {}, w.get("primary_location") or {}
        landing = best.get("landing_page_url") or primary.get("landing_page_url") \
            or (w.get("open_access") or {}).get("oa_url")
        out.append(Candidate(
            title=w["title"], year=w.get("publication_year"), doi=_clean_doi(w.get("doi")),
            authors=[a["author"]["display_name"] for a in w.get("authorships", [])
                     if a.get("author", {}).get("display_name")],
            venue=((primary.get("source") or {}).get("display_name")),
            landing_url=landing, pdf_url=best.get("pdf_url"), provider="openalex"))
    return out


def parse_crossref(payload: Dict[str, Any]) -> List[Candidate]:
    out = []
    for it in (payload.get("message") or {}).get("items", []):
        title = (it.get("title") or [""])[0]
        if not title:
            continue
        year = ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        pdf = next((l["URL"] for l in it.get("link", [])
                    if l.get("content-type") == "application/pdf" and l.get("URL")), None)
        doi = _clean_doi(it.get("DOI"))
        out.append(Candidate(
            title=title, year=year, doi=doi, venue=(it.get("container-title") or [None])[0],
            authors=[" ".join(filter(None, [a.get("given"), a.get("family")])) for a in it.get("author", [])],
            landing_url=it.get("URL") or (f"https://doi.org/{doi}" if doi else None), pdf_url=pdf,
            provider="crossref"))
    return out


def _get_json(url: str, host_for_policy: str) -> Dict[str, Any]:
    try:
        res = fetch(url, allowed_types={"application/json"}, max_bytes=5 * 1024 * 1024, accept="application/json",
                    allowed_domains=[host_for_policy], timeout=settings.RESEARCH_SEARCH_TIMEOUT_S)
        return json.loads(res.content)
    except (FetchError, UnsafeURL, ValueError) as exc:
        raise SearchUnavailable(f"{_host(url) or url}: {exc}") from exc


# ---------------------------------------------------------------- query generation
_QUERY_STOP = {
    "a", "an", "am", "and", "are", "as", "at", "be", "best", "by", "can", "do", "does", "for", "from", "give", "good",
    "grow", "growing", "grown", "how", "i", "in", "is", "it", "kind", "me", "my", "of", "on", "or", "should",
    "tell", "the", "to", "type", "types", "use", "what", "when", "where", "which", "why", "will", "with", "would", "you",
    "our", "we", "field", "day", "days", "first", "hey", "buddy", "properly", "please", "friend", "hello",
    "one", "two", "region", "predominantly", "predominant",
}
# What a farmer asking about X usually needs evidence on; chosen from the QUESTION's own topic words,
# never from the crop. (These steer the search; they are not answers.)
TOPIC_TERMS = [
    (r"\bsoils?\b|\bmann\b|\bland\b", "soil requirements pH drainage texture organic matter"),
    (r"irrigat|water|moisture|drought|rain|dry soil|retain moisture|conserve moisture", "irrigation water requirement schedule moisture retention mulch"),
    (r"fertili[sz]|nutrient|manure|compost|npk|nitrogen|phosph|potash", "fertilizer nutrient management recommendation"),
    (r"salin|alkal|sodic|acid", "saline sodic acid soil management"),
    (r"erosion|conservation|mulch|tillage|runoff|dry soil|moisture retention", "soil and water conservation practices mulch moisture retention"),
    (r"when|month|season|plant|sow|transplant|calendar", "planting season sowing transplanting time"),
]

_ASPECT_QUERY_TERMS = {
    "water_deficit": "soil moisture retention mulch cover crop evaporation reduction water conservation",
    "waterlogging": (
        "waterlogging drainage ponding salinity electrical conductivity yellow leaves"
    ),
    "drainage": "drainage waterlogging ponding excess water root zone diagnosis field check",
    "soil_acidity": (
        "pH diagnosis soil test exchangeable aluminum buffer pH "
        "crop response confirmatory analysis"
    ),
    "soil_crusting": (
        "crusting causes aggregate stability raindrop impact surface sealing "
        "sodicity compaction organic matter runoff infiltration management"
    ),
    "runoff_infiltration": "surface runoff infiltration soil water entry",
    "nutrient_deficiency": "crop nutrient deficiency nitrogen phosphorus potassium zinc iron",
    "crop_disease": "crop disease symptoms plant health",
    "seed_quality": "seed quality viability germination seed health",
    "cultivation": "crop cultivation planting seedling transplanting nursery field preparation irrigation spacing weeding",
    "irrigation": "irrigation water requirement schedule water management",
    "yield_improvement": "crop yield production productivity improvement",
    "water_yield_management": (
        "irrigation management scheduling soil moisture monitoring crop stage "
        "water use fruit yield production response"
    ),
    "soil_suitability": "soil requirements pH drainage texture organic matter crop suitability",
    "soil_preparation": "soil preparation land preparation tillage soil amendment",
    "planting_time": "planting season sowing transplanting time calendar",
    "plant_spacing": "plant spacing row distance plant-to-plant distance",
    "planting_depth": "planting depth sowing depth",
    "harvest_timing": "harvest timing maturity days to harvest",
}


def _compact_query(text: str, limit: int = 120) -> str:
    """Keep provider queries short enough for OpenAlex/Crossref without degrading aspect selection."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if len(cleaned) <= limit:
        return cleaned
    words = cleaned.split()
    compact = []
    for word in words:
        if len(" ".join(compact + [word])) > limit:
            break
        compact.append(word)
    return " ".join(compact).strip() or cleaned[:limit].strip()


def _locality_hint(question: str, region: Optional[str] = None) -> Optional[str]:
    match = re.search(
        r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)\s+"
        r"(?:region|district|area|city|town)\b",
        question,
    )
    if not match:
        match = re.search(
            r"(?i:\b(?:in|near|around|at|from|within)\b)\s+(?:the\s+)?"
            r"([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,2})\b",
            question,
        )
    if not match:
        return None
    locality = match.group(1).strip()
    if region and locality.casefold() == region.casefold():
        return None
    return locality


def _compact_query_with_region(query: str, region: str,
                               locality: Optional[str] = None) -> str:
    without_region = re.sub(rf"\b{re.escape(region)}\b", " ", query, flags=re.I)
    if locality:
        without_region = re.sub(rf"\b{re.escape(locality)}\b", " ", without_region, flags=re.I)
    suffix = " ".join(x for x in (locality, region) if x)
    budget = max(1, 120 - len(suffix) - 1)
    return f"{_compact_query(without_region, budget)} {suffix}"


def build_queries(question: str, crops: Optional[List[str]] = None, max_queries: int = 3) -> List[str]:
    """Search strings derived from the user's own question (keywords + crop + topic-specific terms)."""
    plan = understand_question(question, crops=crops)
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z-]+", plan.normalized_query)
             if w.lower() not in _QUERY_STOP]
    base = _compact_query(" ".join(dict.fromkeys(w.lower() for w in words)))
    subject = " ".join(plan.crops) if plan.crops else {
        "water_deficit": "soil",
        "waterlogging": "crop",
        "drainage": "crop",
        "soil_acidity": "crop soil",
        "soil_crusting": "soil",
        "runoff_infiltration": "soil",
        "water_yield_management": "fruit crop",
        "irrigation": "crop",
        "cultivation": "crop",
    }.get(plan.primary_aspect or "", "agriculture")
    soil_types = soil_type_names(plan.normalized_query)
    if soil_types:
        subject = f"{subject} {' '.join(soil_types)} soil"
    queries = [_compact_query(base)] if base else []
    aspects = list(dict.fromkeys(
        [plan.primary_aspect] + plan.subdomains if plan.primary_aspect else plan.subdomains
    ))
    matched_aspect = False
    for aspect in aspects:
        terms = _ASPECT_QUERY_TERMS.get(aspect)
        if aspect == "cultivation" and "potato" in plan.crops:
            terms = "crop cultivation seed tuber preparation planting depth earthing up harvest"
        if terms:
            candidate = _compact_query(f"{subject} {terms}".strip())
            queries.append(candidate)
            matched_aspect = True
    if not matched_aspect:
        for pattern, terms in TOPIC_TERMS:
            if re.search(pattern, plan.normalized_query, re.I):
                queries.append(_compact_query(f"{subject} {terms}".strip()))
    if len(queries) < 2 and subject:
        queries.append(_compact_query(f"{subject} cultivation guide agriculture"))
    unique = []
    seen = set()
    for q in queries:
        key = q.lower()
        if key and key not in seen:
            unique.append(q)
            seen.add(key)
    region = plan.conditions.get("region")
    if region:
        locality = _locality_hint(plan.normalized_query, region)
        unique = [_compact_query_with_region(query, region, locality) for query in unique]
    return unique[:max_queries]


def _overlap(c: Candidate, terms: set) -> float:
    text = f"{c.title} {c.snippet}".lower()
    return sum(t in text for t in terms) / max(len(terms), 1)


def _source_preference_rank(url: Optional[str]) -> int:
    host = _host(url)
    return max((rank for domain, rank in PREFERRED_SOURCE_RANK if _in(host, (domain,))), default=0)


def _candidate_matches_region(candidate: Candidate, region: Optional[str]) -> bool:
    if not region:
        return False
    content = " ".join((candidate.title or "", candidate.snippet or "", candidate.target or ""))
    return bool(re.search(rf"\b{re.escape(region)}\b", content, re.I))


def _candidate_topic_rank(candidate: Candidate, crops: List[str],
                          aspect: Optional[str], region: Optional[str]) -> int:
    """Rank candidates mentioning both the requested crop and problem ahead of broad context pages."""
    content = re.sub(
        r"[^a-z0-9]+", " ",
        " ".join((candidate.title or "", candidate.snippet or "")).casefold(),
    )
    crop_match = _candidate_matches_crop(candidate, crops)
    groups = _URL_ASPECT_GROUPS.get(aspect or "", ())
    aspect_match = bool(groups) and all(
        any(re.sub(r"[^a-z0-9]+", " ", term.casefold()) in content for term in group)
        for group in groups
    )
    region_match = _candidate_matches_region(candidate, region)
    if crop_match and aspect_match:
        return 0
    if crop_match and region_match:
        return 1
    if aspect_match and region_match:
        return 2
    if aspect_match:
        return 3
    if crop_match:
        return 4
    if region_match:
        return 5
    return 6


def _query_terms_without_region(queries: List[str], region: Optional[str]) -> set:
    terms = {word.lower() for query in queries for word in query.split() if len(word) > 3}
    region_terms = set(re.findall(r"[a-z0-9]+", (region or "").casefold()))
    return terms - region_terms


def _candidate_matches_crop(candidate: Candidate, crops: List[str]) -> bool:
    if not crops:
        return True
    content = re.sub(
        r"[^a-z0-9]+", " ",
        " ".join((candidate.title or "", candidate.snippet or "", candidate.target or "")).casefold(),
    )
    for crop in crops:
        forms = list(CROP_SYNONYMS.get(crop, [crop]))
        if crop == "chilli":
            forms.extend(("hot pepper", "capsicum annuum"))
        if _crop_pattern(forms).search(content):
            return True
    return False


def _candidate_matches_soil_types(candidate: Candidate, requested: List[str]) -> bool:
    if not requested:
        return True
    content = re.sub(
        r"[^a-z0-9]+", " ",
        " ".join((candidate.title or "", candidate.snippet or "", candidate.target or "")).casefold(),
    )
    found = soil_type_names(content)
    return all(any(soil_type in found_type for found_type in found) for soil_type in requested)


def _cultivation_guidance_rank(candidate: Candidate) -> int:
    content = re.sub(
        r"[^a-z0-9]+", " ",
        " ".join((candidate.title or "", candidate.snippet or "", candidate.target or "")).casefold(),
    )
    if re.search(r"\b(?:cultural|cultivation|cultivate|growing practices|field preparation|package of practices)\b", content):
        return 0
    if re.search(r"\b(?:nursery|transplant\w*|planting|sowing|seed|irrigation|manuring|fertigation)\b", content):
        return 1
    return 2


def _official_soil_guide_rank(candidate: Candidate, question: str, aspect: str) -> int:
    if (aspect != "soil_suitability"
            or not re.search(r"\btnau\b", question, re.I)
            or candidate.provider != "official_site_search"
            or _host(candidate.target) != "agritech.tnau.ac.in"):
        return 1
    content = re.sub(
        r"[^a-z0-9]+", " ",
        " ".join((candidate.title or "", candidate.snippet or "", candidate.target or "")).casefold(),
    )
    return 0 if re.search(r"\b(?:season seed|soil|climate)\b", content) else 2


# ---------------------------------------------------------------- orchestration
def discover(question: str, crops: Optional[List[str]] = None, max_results: int = 12,
             provider: Optional[str] = None) -> Tuple[List[Candidate], List[Dict[str, Any]]]:
    """Run every configured provider for each generated query. Returns (ranked candidates, per-provider report).
    Raises SearchUnavailable only if NO provider produced a usable response."""
    provider = (provider or settings.SEARCH_PROVIDER).lower()
    if provider == "none":
        raise SearchUnavailable("online search is disabled (SAWVIAL_SEARCH_PROVIDER=none)")
    cache_key = (re.sub(r"\s+", " ", question).strip().casefold(),
                 tuple(sorted(crop.casefold() for crop in (crops or []))),
                 max_results, provider)
    with _DISCOVERY_CACHE_LOCK:
        cached = _DISCOVERY_CACHE.get(cache_key)
        if cached and time.monotonic() - cached[0] <= _DISCOVERY_CACHE_TTL_S:
            cands, reports = deepcopy((cached[1], cached[2]))
            for entry in reports:
                entry["cached"] = True
            return cands, reports
        if cached:
            del _DISCOVERY_CACHE[cache_key]

    queries = build_queries(question, crops)
    n = max_results
    jobs: List[Tuple[str, Callable[[], Any]]] = []
    for query_index, q in enumerate(queries):
        qq = quote(q)
        if provider in ("auto", "openalex"):
            search_field = "search" if query_index == 0 else "search.title_and_abstract"
            jobs.append(("openalex", lambda qq=qq, field=search_field: parse_openalex(_get_json(
                f"https://api.openalex.org/works?{field}={qq}&per-page={n}&filter=open_access.is_oa:true",
                "api.openalex.org"))))                                   # open access = full text we may actually read
        if provider in ("auto", "crossref"):
            jobs.append(("crossref", lambda qq=qq: parse_crossref(_get_json(
                f"https://api.crossref.org/works?query={qq}&rows={n}", "api.crossref.org"))))
    if provider in ("auto", "official", "sites"):
        if provider == "sites":
            jobs.append(("official_sitemaps", lambda: _discover_official_resources(
                question, crops, n, source_sites_only=True)))
        else:
            jobs.append(("official_sitemaps", lambda: _discover_official_resources(
                question, crops, n)))
    report: Dict[str, Dict[str, Any]] = {}
    cands: List[Candidate] = []
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as executor:
        futures = [(name, executor.submit(job)) for name, job in jobs]
        for name, future in futures:
            r = report.setdefault(name, {"provider": name, "status": "failed", "results": 0, "error": None})
            try:
                got = future.result()
                if name == "official_sitemaps":
                    got, r["sites"] = got
                r["results"] += len(got)
                r["status"], r["error"] = "ok", None
                cands.extend(got)
            except SearchUnavailable as exc:
                if r["status"] != "ok":
                    r["error"] = str(exc)
    reports = list(report.values())
    if not any(r["status"] == "ok" for r in reports):
        raise SearchUnavailable("; ".join(f"{r['provider']}: {r['error']}" for r in reports) or "no provider configured")

    seen, unique = set(), []
    query_plan = understand_question(question, crops)
    primary_aspect = query_plan.primary_aspect
    region = query_plan.conditions.get("region")
    terms = _query_terms_without_region(
        [*queries, _site_search_query(question, crops)], region)
    requested_soil_types = (
        soil_type_names(query_plan.normalized_query) if query_plan.intent == "cultivation" else []
    )
    for c in cands:
        key = (c.doi or "").lower() or (c.target or "").split("#")[0].rstrip("/").lower() or c.title.lower()
        if key not in seen and c.target:
            seen.add(key); unique.append(c)
    if query_plan.intent == "cultivation" and crops:
        crop_matches = [candidate for candidate in unique if _candidate_matches_crop(candidate, crops)]
        if crop_matches:
            unique = crop_matches
    unique.sort(key=lambda c: (
        _candidate_topic_rank(c, crops or [], primary_aspect, region),
        not _candidate_matches_region(c, region),
        not tier_allowed(c.tier),
        not _candidate_matches_soil_types(c, requested_soil_types),
        _official_soil_guide_rank(c, question, primary_aspect),
        (_cultivation_guidance_rank(c) if query_plan.intent == "cultivation" else 0),
        -(_source_preference_rank(c.target) if primary_aspect == "waterlogging" else 0),
        -_overlap(
            c, {"soil", "acid"}
            if (c.provider == "icar_epubs_search" and primary_aspect == "soil_acidity"
                and not query_plan.crops and not region)
            else terms,
        ),
        -_source_preference_rank(c.target),
        not _candidate_matches_region(c, region),
        -TIER_RANK[c.tier],
        not c.pdf_url,
        -(c.year or 0),
    ))
    result = (unique[:max_results], reports)
    if reports and all(entry["status"] == "ok" for entry in reports):
        with _DISCOVERY_CACHE_LOCK:
            _DISCOVERY_CACHE[cache_key] = (time.monotonic(), deepcopy(result[0]), deepcopy(result[1]))
            while len(_DISCOVERY_CACHE) > _DISCOVERY_CACHE_MAX_ENTRIES:
                oldest = min(_DISCOVERY_CACHE, key=lambda key: _DISCOVERY_CACHE[key][0])
                del _DISCOVERY_CACHE[oldest]
    return result


def search_literature(question: str, provider: Optional[str] = None, max_results: int = 10) -> List[Candidate]:
    """Backward-compatible wrapper used by research_cli.py."""
    from sawvial.index.retriever import detect_crops
    return discover(question, detect_crops(question), max_results, provider)[0]
