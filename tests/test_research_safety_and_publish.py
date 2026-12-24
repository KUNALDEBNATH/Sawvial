import json
import shutil
from pathlib import Path

import pytest

from sawvial import settings
from sawvial.research import safe_http as H
from sawvial.research import search as S
from sawvial.research import workflow as W
from sawvial.research.store import ResearchStore
from tests.conftest import make_text_pdf, make_unit
from tests.netfixture import SEEN, web  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
ARTICLE = ("<html><head><title>Tomato notes</title></head><body><article><h1>Tomato</h1><p>{}</p></article></body></html>")
LONG = ("Tomato grows well in well drained loamy soils that are rich in organic matter and have a balanced soil pH value. "
        "Heavy clay soils with poor drainage reduce root growth and fruit set in tomato crops during the rainy season. ") * 3


@pytest.fixture(scope="module")
def pipe():
    return W.get_pipeline()


# ---------------------------------------------------------------- trust: permission to fetch != trust to answer
@pytest.mark.parametrize("url,tier", [
    ("https://agritech.tnau.ac.in/x", "official"), ("https://www.icar.gov.in/a", "official"), ("https://epubs.icar.org.in/a.pdf", "official"),
    ("https://agris.fao.org/search/en/records/123", "official"),
    ("https://data.gov.in/catalog/soil-data", "official"),
    ("https://api.data.gov.in/resource/123", "official"),
    ("https://vikaspedia.in/p", "reputable"), ("https://www.masujournal.org/article", "reputable"),
    ("https://dept.somecollege.edu/a", "reputable"), ("https://x.ac.in/a", "reputable"),
    ("https://doi.org/10.1000/x", "unknown"), ("https://random-blog.com/p", "unknown"),
    ("https://icar.gov.in.attacker.com/a", "unknown"), ("https://notfao.org/a", "unknown"), ("https://kvkfake.org/a", "unknown")])
def test_trust_tier_is_decided_from_the_host_only(url, tier):
    assert S.trust_tier(url) == tier


def test_min_trust_levels():
    assert S.tier_allowed("official", "official") and not S.tier_allowed("reputable", "official")
    assert S.tier_allowed("reputable", "reputable") and not S.tier_allowed("unknown", "reputable")
    assert S.tier_allowed("unknown", "any")


def test_source_type_classification():
    assert S.classify_source("https://agritech.tnau.ac.in/x", None, "direct_url", "text/html") == "official_guidance"
    assert S.classify_source("https://epubs.icar.org.in/a.pdf", "10.1/x", "openalex", "application/pdf") == "research_paper"
    assert S.classify_source("https://vikaspedia.in/x", None, "direct_url", "text/html") == "informational_article"


def test_recommended_sites_are_in_official_discovery():
    sitemap_domains = {domain for domain, _ in S.OFFICIAL_RESOURCE_SITES}
    search_domains = {domain for domain, *_ in S.OFFICIAL_SEARCH_SITES}
    assert {"tnau.ac.in", "icar.gov.in", "fao.org", "data.gov.in"} <= sitemap_domains
    assert {"agris.fao.org", "tnau.ac.in", "epubs.icar.org.in"} <= search_domains


def test_sites_provider_searches_only_configured_agricultural_domains(monkeypatch):
    configured = ["icar.gov.in", "krishikosh.egranth.ac.in"]
    monkeypatch.setattr(settings, "RESEARCH_SOURCE_SITES", configured)
    monkeypatch.setattr(settings, "RESEARCH_ALLOWED_DOMAINS", [])
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    queried = []

    def sitemap(root, _plan, _crops, _limit, allowed_domains):
        queried.append((S._host(root), allowed_domains))
        return [S.Candidate(
            title="Rice drainage guidance",
            landing_url=f"{root}/rice-drainage",
            provider="official_sitemap",
        )]

    monkeypatch.setattr(S, "_site_sitemap_candidates", sitemap)
    monkeypatch.setattr(S, "_configured_site_search_candidates", lambda *_args: ([], []))

    candidates, providers = S.discover(
        "How should rice drainage be managed?",
        crops=["rice"],
        max_results=4,
        provider="sites",
    )

    assert {host for host, _ in queried} == set(configured)
    assert all(allowed == [host] for host, allowed in queried)
    assert {S._host(candidate.target) for candidate in candidates} == set(configured)
    assert [provider["provider"] for provider in providers] == ["official_sitemaps"]


def test_krishikosh_search_api_returns_same_site_handle_candidates(monkeypatch):
    class Response:
        def __init__(self, payload):
            self.content = json.dumps(payload).encode()

    responses = {
        "/server/api/discover/search/objects?": {
            "_embedded": {
                "searchResult": {
                    "_embedded": {
                        "objects": [{
                            "_embedded": {
                                "indexableObject": {
                                    "name": "Rice drainage study",
                                    "handle": "1/123",
                                    "metadata": {
                                        "dc.description.abstract": [
                                            {"value": "Rice drainage reduced waterlogging."}
                                        ],
                                    },
                                    "_links": {
                                        "bundles": {
                                            "href": "https://krishikosh.egranth.ac.in/server/api/core/items/item/bundles",
                                        },
                                    },
                                },
                            },
                            "hitHighlights": None,
                        }],
                    },
                },
            },
        },
        "/server/api/core/items/item/bundles": {
            "_embedded": {
                "bundles": [{
                    "name": "TEXT",
                    "_links": {
                        "bitstreams": {
                            "href": "https://krishikosh.egranth.ac.in/server/api/core/bundles/text/bitstreams",
                        },
                    },
                }],
            },
        },
        "/server/api/core/bundles/text/bitstreams": {
            "_embedded": {
                "bitstreams": [{
                    "name": "study.pdf.txt",
                    "sizeBytes": 100,
                    "_links": {
                        "content": {
                            "href": "https://krishikosh.egranth.ac.in/server/api/core/bitstreams/text-content/content",
                        },
                    },
                }],
            },
        },
    }

    def fake_fetch(url, **_kwargs):
        matching = next((payload for path, payload in responses.items() if path in url), None)
        if matching is None:
            raise AssertionError(f"Unexpected Krishikosh request: {url}")
        return Response(matching)

    monkeypatch.setattr(S, "_check_search_robots", lambda *_args: None)
    monkeypatch.setattr(S, "fetch", fake_fetch)

    candidates = S._krishikosh_search_candidates(
        "https://krishikosh.egranth.ac.in",
        "rice drainage",
        3,
        ["krishikosh.egranth.ac.in"],
    )

    assert len(candidates) == 1
    assert candidates[0].target == (
        "https://krishikosh.egranth.ac.in/server/api/core/bitstreams/text-content/content"
    )
    assert candidates[0].landing_url == "https://krishikosh.egranth.ac.in/handle/1/123"
    assert candidates[0].title == "Rice drainage study"
    assert "waterlogging" in candidates[0].snippet


# ---------------------------------------------------------------- robots.txt and politeness
def test_robots_disallow_is_respected(web, tmp_path, pipe):
    W._ROBOTS.clear()
    web["/robots.txt"] = (200, {"Content-Type": "text/plain"}, b"User-agent: *\nDisallow: /private/\n")
    web["/private/page.html"] = (200, {"Content-Type": "text/html"}, ARTICLE.format(LONG).encode())
    web["/open/page.html"] = (200, {"Content-Type": "text/html"}, ARTICLE.format(LONG).encode())
    store = ResearchStore(tmp_path)
    blocked = W.ingest_url("http://agritech.tnau.ac.in/private/page.html", store, pipe)
    assert blocked["status"] == "failed" and "robots.txt" in blocked["reason"] and "/private/page.html" not in SEEN
    assert W.ingest_url("http://agritech.tnau.ac.in/open/page.html", store, pipe)["status"] == "ok"


def test_robots_5xx_means_do_not_crawl_but_404_means_allowed(web, tmp_path, pipe):
    W._ROBOTS.clear()
    web["/robots.txt"] = (503, {}, b"down")
    web["/a.html"] = (200, {"Content-Type": "text/html"}, ARTICLE.format(LONG).encode())
    assert "robots.txt unavailable" in W.ingest_url("http://agritech.tnau.ac.in/a.html", ResearchStore(tmp_path), pipe)["reason"]
    W._ROBOTS.clear()
    web.pop("/robots.txt")                                       # 404 -> no rules -> allowed
    assert W.ingest_url("http://agritech.tnau.ac.in/a.html", ResearchStore(tmp_path / "2"), pipe)["status"] == "ok"


def test_robots_timeout_can_be_bounded_for_live_research(monkeypatch):
    seen = {}

    class RobotsResponse:
        content = b"User-agent: *\nAllow: /\n"

    def fake_fetch(_url, **kwargs):
        seen["timeout"] = kwargs["timeout"]
        return RobotsResponse()

    W._ROBOTS.clear()
    monkeypatch.setattr(W.safe_http, "fetch", fake_fetch)

    assert W.robots_allowed("https://bounded-timeout.example/page", timeout_s=2.5) == (True, "")
    assert seen["timeout"] == 2.5


def test_unchanged_documents_are_not_downloaded_twice(web, tmp_path, pipe):
    W._ROBOTS.clear()
    web["/c.html"] = (200, {"Content-Type": "text/html"}, ARTICLE.format(LONG).encode())
    store = ResearchStore(tmp_path)
    assert W.ingest_url("http://agritech.tnau.ac.in/c.html", store, pipe)["status"] == "ok"
    SEEN.clear()
    again = W.ingest_url("http://agritech.tnau.ac.in/c.html", store, pipe)
    assert again["status"] == "cached" and "/c.html" not in SEEN and len(store.sources()) == 1


# ---------------------------------------------------------------- HTML extraction quality
def test_boilerplate_is_removed_and_main_content_kept():
    raw, meta = W.html_to_document((
        "<html><head><title>T</title></head><body><nav><a>Home</a><a>Menu item that is long enough to look like text</a></nav>"
        "<div class='cookie-banner'>We use cookies on this site, please accept all cookies to continue browsing</div>"
        "<div id='sidebar-ads' class='advertisement'>Buy fertilizer now with a huge discount today only for you</div>"
        "<article><h1>Soil</h1><p>" + LONG + "</p></article><footer>Privacy policy and terms of use footer text here</footer></body></html>").encode(), "http://x")
    text = " ".join(b.text for b in raw.pages[0].blocks)
    assert "Tomato grows well" in text and all(w not in text for w in ("cookies", "discount", "Privacy policy", "Menu item"))


def test_encoding_is_decoded_correctly():
    latin = "<html><head><meta charset='iso-8859-1'><title>Café</title></head><body><article><p>Crème soils of São Paulo " + "x" * 5 + "</p></article></body></html>".encode("latin-1").decode("latin-1")
    assert "Café" in W.decode_html(latin.encode("latin-1"), None) and "São Paulo" in W.decode_html(latin.encode("latin-1"), "ISO-8859-1")
    ta = "<html><head><meta charset='utf-8'></head><body>தக்காளி மண்</body></html>".encode("utf-8")
    assert "தக்காளி" in W.decode_html(ta, None)
    assert "தக்காளி" in W.decode_html(ta, "utf-8")


def test_non_english_and_too_short_pages_are_rejected(web, tmp_path, pipe):
    W._ROBOTS.clear()
    web["/ta.html"] = (200, {"Content-Type": "text/html; charset=utf-8"}, ARTICLE.format("தக்காளி நன்கு வடிகால் உள்ள மண்ணில் நன்றாக வளரும். " * 20).encode())
    web["/short.html"] = (200, {"Content-Type": "text/html"}, ARTICLE.format("Tomato likes loam soil.").encode())
    store = ResearchStore(tmp_path)
    assert "not in English" in W.ingest_url("http://agritech.tnau.ac.in/ta.html", store, pipe)["reason"]
    assert "too little readable text" in W.ingest_url("http://agritech.tnau.ac.in/short.html", store, pipe)["reason"]
    assert store.records() == []


def test_html_is_processed_as_html_not_as_pdf(web, tmp_path, pipe):
    W._ROBOTS.clear()
    web["/h.html"] = (200, {"Content-Type": "text/html"}, ARTICLE.format(LONG).encode())
    o = W.ingest_url("http://agritech.tnau.ac.in/h.html", ResearchStore(tmp_path), pipe)
    assert o["status"] == "ok" and o["source_type"] == "official_guidance" and not list((tmp_path / "downloads").glob("*")) if (tmp_path / "downloads").exists() else o["status"] == "ok"


# ---------------------------------------------------------------- query generation + provider orchestration
def test_queries_come_from_the_question_not_from_a_crop_table():
    q = S.build_queries("Which type of soil is good for growing tomatoes?", ["tomato"])
    assert q[0] == "soil tomatoes" and any("pH drainage texture organic matter" in x for x in q)
    w = S.build_queries("How much irrigation does wheat need?", ["wheat"])
    assert any("irrigation water requirement" in x for x in w) and all("tomato" not in x for x in w)
    season = S.build_queries("In which month should I plant tomatoes?", ["tomato"])
    assert any("planting season sowing transplanting time" in x for x in season)
    waterlogging = S.build_queries(
        "Water remains in my field for two days after irrigation.", [])
    assert any("waterlogging drainage ponding salinity" in x for x in waterlogging)
    assert any("root zone" in x and "diagnosis" in x for x in waterlogging)
    assert not any("irrigation water requirement" in x for x in waterlogging)
    acidity = S.build_queries(
        "How can I confirm if soil acidity is affecting my crop?", [])
    assert any("soil test" in x and "exchangeable aluminum" in x and "buffer pH" in x for x in acidity)
    crusting = S.build_queries(
        "Soil crusting stops runoff from infiltrating.", [])
    assert any("aggregate stability" in x and "raindrop impact" in x and "sodicity" in x for x in crusting)
    potato = S.build_queries("Tell me how we can grow potatoes in our field.", ["potato"])
    assert any("seed tuber preparation" in x and "earthing up" in x and "harvest" in x for x in potato)
    fruit = S.build_queries("How can I increase fruit production using better water management?", [])
    assert any("soil moisture monitoring" in x and "fruit yield" in x for x in fruit)
    chilli = S.build_queries("hey buddy how to grow Chilli properly in sandy soil", ["chilli"])
    assert chilli[0] == "chilli sandy soil"
    assert any("transplanting" in x and "irrigation" in x for x in chilli)
    assert not any("seed tuber" in x for x in chilli)
    assert "sandy" in S._site_search_query(
        "hey buddy how to grow Chilli properly in sandy soil", ["chilli"])


def test_query_strings_stay_short_enough_for_openalex_and_crossref():
    for question in [
        "Water remains in my field for two days after irrigation and lower leaves turn yellow.",
        "My soil test shows pH 5.2 and my crop is growing poorly. How can I confirm whether soil acidity is the problem?",
        "My soil becomes hard and crusty when it dries and rainwater runs off instead of infiltrating.",
    ]:
        queries = S.build_queries(question, [])
        assert queries
        assert all(len(q) <= 120 for q in queries)


def test_official_sitemap_discovery_filters_by_question_and_trusts_only_site_host(monkeypatch):
    class Response:
        def __init__(self, content):
            self.content = content

    sitemap = b"""<?xml version="1.0"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://agritech.tnau.ac.in/potatoes-cultivation-guide</loc></url>
      <url><loc>https://agritech.tnau.ac.in/tomato-cultivation-guide</loc></url>
      <url><loc>https://attacker.example/potato-cultivation-guide</loc></url>
      <url><loc>https://docs.tnau.ac.in/potato-cultivation-guide</loc></url>
      <url><loc>https://agritech.tnau.ac.in/potato-drainage-guide</loc></url>
    </urlset>"""
    fetch_policies = []

    def fake_fetch(url, **kwargs):
        fetch_policies.append(kwargs["allowed_domains"])
        if url.endswith("/robots.txt"):
            return Response(b"Sitemap: https://agritech.tnau.ac.in/sitemap.xml\n")
        return Response(sitemap)

    monkeypatch.setattr(S, "OFFICIAL_RESOURCE_SITES",
                        (("tnau.ac.in", "https://agritech.tnau.ac.in"),))
    monkeypatch.setattr(S, "OFFICIAL_SEARCH_SITES", ())
    monkeypatch.setattr(S.settings, "RESEARCH_ALLOWED_DOMAINS", ["agritech.tnau.ac.in"])
    monkeypatch.setattr(S, "fetch", fake_fetch)
    candidates, site_report = S._discover_official_resources("How do I grow potatoes?", None, 10)

    assert [candidate.landing_url for candidate in candidates] == [
        "https://agritech.tnau.ac.in/potatoes-cultivation-guide"
    ]
    assert candidates[0].provider == "official_sitemap" and candidates[0].snippet == ""
    assert site_report == [{"domain": "tnau.ac.in", "status": "ok", "results": 1, "error": None}]
    assert fetch_policies and all(policy == ["agritech.tnau.ac.in"] for policy in fetch_policies)


def test_sitemap_uses_standard_locations_when_robots_has_no_file(monkeypatch):
    class Response:
        def __init__(self, content):
            self.content = content

    sitemap = b"<urlset><url><loc>https://icar-crida.res.in/potato-cultivation-guide</loc></url></urlset>"
    urls = []

    def fake_fetch(url, **_kwargs):
        urls.append(url)
        if url.endswith("/robots.txt") or url.endswith("/sitemap.xml"):
            raise S.FetchError("HTTP 404", status=404)
        if url.endswith("/sitemap_index.xml"):
            return Response(sitemap)
        raise AssertionError(f"unexpected sitemap request: {url}")

    monkeypatch.setattr(S, "fetch", fake_fetch)
    plan = S.understand_question("How do I grow potatoes?")

    candidates = S._site_sitemap_candidates(
        "https://icar-crida.res.in",
        plan,
        plan.crops,
        4,
        ["icar-crida.res.in"],
    )

    assert "https://icar-crida.res.in/sitemap_index.xml" in urls
    assert [candidate.target for candidate in candidates] == [
        "https://icar-crida.res.in/potato-cultivation-guide"
    ]


def test_official_sitemap_reads_gzip_and_more_than_two_nested_sitemaps(monkeypatch):
    import gzip

    class Response:
        def __init__(self, content):
            self.content = content

    nested = [f"https://agritech.tnau.ac.in/sitemap-part-{i}.xml" for i in range(1, 4)]
    index = (
        "<sitemapindex>" +
        "".join(f"<sitemap><loc>{url}</loc></sitemap>" for url in nested) +
        "</sitemapindex>"
    ).encode()
    empty_map = b"<urlset></urlset>"
    potato_map = gzip.compress(
        b"<urlset><url><loc>https://agritech.tnau.ac.in/potatoes-cultivation-guide</loc></url></urlset>"
    )

    def fake_fetch(url, **_kwargs):
        if url.endswith("/robots.txt"):
            return Response(b"Sitemap: https://agritech.tnau.ac.in/sitemap.xml\n")
        if url.endswith("/sitemap.xml"):
            return Response(index)
        if url == nested[2]:
            return Response(potato_map)
        return Response(empty_map)

    monkeypatch.setattr(S, "OFFICIAL_RESOURCE_SITES",
                        (("tnau.ac.in", "https://agritech.tnau.ac.in"),))
    monkeypatch.setattr(S.settings, "RESEARCH_ALLOWED_DOMAINS", [])
    monkeypatch.setattr(S, "fetch", fake_fetch)

    candidates, _ = S._discover_official_resources("How do I grow potatoes?", None, 10)

    assert [candidate.landing_url for candidate in candidates] == [
        "https://agritech.tnau.ac.in/potatoes-cultivation-guide"
    ]


def test_official_native_search_returns_only_relevant_trusted_links(monkeypatch):
    class Response:
        def __init__(self, content):
            self.content = content

    calls = []

    def fake_fetch(url, **_kwargs):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return Response(b"User-agent: SAWVIAL-research\nAllow: /\n")
        return Response(b"""<html><body>
          <nav><a href="/ext-index/">Extension</a></nav>
          <article><a href="https://tnau.ac.in/research-themes-soil-and-water/">Soil and Water</a></article>
          <article><a href="https://tnau.ac.in/ph-d-in-soil-science/">Ph.D. in Soil Science</a></article>
          <article><a href="/author/admin_main/">Soil Science author</a></article>
          <article><a href="https://attacker.example/soil-guide">Soil guide</a></article>
        </body></html>""")

    monkeypatch.setattr(S, "OFFICIAL_RESOURCE_SITES", ())
    monkeypatch.setattr(S, "OFFICIAL_SEARCH_SITES", (
        ("tnau.ac.in", "https://www.tnau.ac.in/", "s", ""),
    ))
    monkeypatch.setattr(S.settings, "RESEARCH_ALLOWED_DOMAINS", [])
    monkeypatch.setattr(S, "fetch", fake_fetch)

    candidates, reports = S._discover_official_resources(
        "My soil test shows a pH of 5.2. How can I confirm soil acidity?", None, 10,
    )

    assert [candidate.landing_url for candidate in candidates] == [
        "https://tnau.ac.in/research-themes-soil-and-water/"
    ]
    assert all(candidate.provider == "official_site_search" for candidate in candidates)
    assert reports == [{
        "domain": "tnau.ac.in", "method": "search", "status": "ok", "results": 1, "error": None,
    }]
    assert any(url.startswith("https://www.tnau.ac.in/?s=soil%20pH") for url in calls)


def test_tnau_horticulture_listing_finds_chilli_guides_and_skips_assets(monkeypatch):
    class Response:
        def __init__(self, content):
            self.content = content

    calls = []

    def fake_fetch(url, **_kwargs):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return Response(b"User-agent: SAWVIAL-research\nAllow: /\n")
        return Response(b"""<html><body>
          <a href="horti_vegetables_chilli_season_seed.html">horti_vegetables_chilli_season_seed.html</a>
          <a href="horti_vegetables_chilli_cultural.html">horti_vegetables_chilli_cultural.html</a>
          <a href="chilli.jpg">Chilli image</a>
          <a href="horti_vegetables_tomato_cultural.html">Tomato cultural practices</a>
        </body></html>""")

    monkeypatch.setattr(S, "OFFICIAL_RESOURCE_SITES", ())
    monkeypatch.setattr(S, "OFFICIAL_SEARCH_SITES", (
        ("agritech.tnau.ac.in", "https://agritech.tnau.ac.in/horticulture/", "", "/horticulture/"),
    ))
    monkeypatch.setattr(S.settings, "RESEARCH_ALLOWED_DOMAINS", [])
    monkeypatch.setattr(S, "fetch", fake_fetch)

    candidates, reports = S._discover_official_resources(
        "How do I grow chilli in sandy soil?", ["chilli"], 10,
    )

    assert [candidate.landing_url for candidate in candidates] == [
        "https://agritech.tnau.ac.in/horticulture/horti_vegetables_chilli_season_seed.html",
        "https://agritech.tnau.ac.in/horticulture/horti_vegetables_chilli_cultural.html",
    ]
    assert all(candidate.provider == "official_site_search" for candidate in candidates)
    assert reports[0]["status"] == "ok" and reports[0]["results"] == 2
    assert calls == [
        "https://agritech.tnau.ac.in/robots.txt",
        "https://agritech.tnau.ac.in/horticulture/",
    ]


def test_tnau_directory_keeps_soil_profile_page_inside_candidate_limit(monkeypatch):
    class Response:
        def __init__(self, content):
            self.content = content

    links = "".join(
        f'<a href="horti_vegetables_chilli_variety_{i}.html">'
        f"horti_vegetables_chilli_variety_{i}.html</a>"
        for i in range(10)
    )
    links += (
        '<a href="horti_vegetables_chilli_season_seed.html">'
        "horti_vegetables_chilli_season_seed.html</a>"
    )

    def fake_fetch(url, **_kwargs):
        if url.endswith("/robots.txt"):
            return Response(b"User-agent: SAWVIAL-research\nAllow: /\n")
        return Response(f"<html><body>{links}</body></html>".encode())

    monkeypatch.setattr(S, "fetch", fake_fetch)

    candidates = S._site_search_candidates(
        "agritech.tnau.ac.in",
        "https://agritech.tnau.ac.in/horticulture/",
        "",
        "/horticulture/",
        "chilli soil type texture drainage crop suitability",
        8,
        ["agritech.tnau.ac.in"],
    )

    assert candidates[0].target.endswith("horti_vegetables_chilli_season_seed.html")
    assert any(candidate.target.endswith("horti_vegetables_chilli_season_seed.html")
               for candidate in candidates)


def test_official_native_search_respects_robots_disallow(monkeypatch):
    calls = []

    class Response:
        content = b"User-agent: SAWVIAL-research\nDisallow: /\n"

    def fake_fetch(url, **_kwargs):
        calls.append(url)
        return Response()

    monkeypatch.setattr(S, "OFFICIAL_RESOURCE_SITES", ())
    monkeypatch.setattr(S, "OFFICIAL_SEARCH_SITES", (
        ("tnau.ac.in", "https://www.tnau.ac.in/", "s", ""),
    ))
    monkeypatch.setattr(S.settings, "RESEARCH_ALLOWED_DOMAINS", [])
    monkeypatch.setattr(S, "fetch", fake_fetch)

    with pytest.raises(S.SearchUnavailable, match="disallowed by robots.txt"):
        S._discover_official_resources("How do I manage soil acidity?", None, 10)

    assert calls == ["https://www.tnau.ac.in/robots.txt"]


def test_icar_epubs_native_search_uses_journal_routes_and_preserves_host_checks(monkeypatch):
    class Response:
        def __init__(self, content):
            self.content = content

    calls = []

    def fake_fetch(url, **_kwargs):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return Response(b"User-agent: SAWVIAL-research\nAllow: /\n")
        return Response(b"""<html><body>
          <a href="/index.php/IndFarm/article/view/114354">
            Soil acidity management in NEH region of India
          </a>
          <a href="https://attacker.example/index.php/IndFarm/article/view/123">
            Soil acidity treatment
          </a>
        </body></html>""")

    monkeypatch.setattr(S, "OFFICIAL_RESOURCE_SITES", ())
    monkeypatch.setattr(S, "OFFICIAL_SEARCH_SITES", (
        ("epubs.icar.org.in", "https://epubs.icar.org.in/index.php/IndFarm/search/search",
         "query", "/article/view/"),
    ))
    monkeypatch.setattr(S.settings, "RESEARCH_ALLOWED_DOMAINS", [])
    monkeypatch.setattr(S, "fetch", fake_fetch)

    candidates, reports = S._discover_official_resources(
        "My soil test shows a pH of 5.2. How can I confirm soil acidity? Potato in Tamil Nadu",
        ["potato"], 10,
    )

    assert [candidate.landing_url for candidate in candidates] == [
        "https://epubs.icar.org.in/index.php/IndFarm/article/view/114354"
    ]
    assert candidates[0].provider == "icar_epubs_search"
    assert reports == [{
        "domain": "epubs.icar.org.in", "method": "search:IndFarm", "status": "ok",
        "results": 1, "error": None,
    }]
    assert any(url.startswith(
        "https://epubs.icar.org.in/index.php/IndFarm/search/search?query=potato%20soil%20pH%20Tamil%20Nadu"
    ) for url in calls)
    assert any(url == "https://epubs.icar.org.in/robots.txt" for url in calls)


def test_discovery_prefers_matching_crop_and_requested_soil(monkeypatch):
    question = "How do I grow chilli in sandy soil?"
    candidates = [
        S.Candidate(
            title="Potato cultivation and planting depth",
            landing_url="https://agritech.tnau.ac.in/horticulture/potato.html",
            provider="official_site_search",
        ),
        S.Candidate(
            title="horti_vegetables_chilli_cultural.html",
            landing_url="https://agritech.tnau.ac.in/horticulture/chilli_cultural.html",
            provider="official_site_search",
        ),
        S.Candidate(
            title="horti_vegetables_chilli_season_seed.html",
            landing_url="https://agritech.tnau.ac.in/horticulture/chilli_season_seed.html",
            provider="official_site_search",
        ),
        S.Candidate(
            title="Irrigation intervals for chilli grown in sandy soil",
            landing_url="https://agritech.tnau.ac.in/horticulture/chilli_sandy_soil.html",
            provider="official_site_search",
        ),
    ]
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_args: (candidates, []))

    ranked, _ = S.discover(question, ["chilli"], max_results=4, provider="official")

    assert [candidate.title for candidate in ranked] == [
        "Irrigation intervals for chilli grown in sandy soil",
        "horti_vegetables_chilli_cultural.html",
        "horti_vegetables_chilli_season_seed.html",
    ]


def test_tnau_soil_question_prioritizes_guide_with_soil_profile(monkeypatch):
    question = "What soil does TNAU recommend for chilli?"
    candidates = [
        S.Candidate(
            title="horti_vegetables_chilli_cultural.html",
            landing_url="https://agritech.tnau.ac.in/horticulture/horti_vegetables_chilli_cultural.html",
            provider="official_site_search",
        ),
        S.Candidate(
            title="agri_seasonandvarieties_chillies.html",
            landing_url="https://agritech.tnau.ac.in/horticulture/agri_seasonandvarieties_chillies.html",
            provider="official_site_search",
        ),
        S.Candidate(
            title="horti_vegetables_chilli_season_seed.html",
            landing_url="https://agritech.tnau.ac.in/horticulture/horti_vegetables_chilli_season_seed.html",
            provider="official_site_search",
        ),
    ]
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_args: (candidates, []))

    ranked, _ = S.discover(question, ["chilli"], max_results=3, provider="official")

    assert ranked[0].target.endswith("horti_vegetables_chilli_season_seed.html")


def test_icar_acidity_results_rank_above_generic_soil_testing(monkeypatch):
    question = (
        "My soil test shows pH 5.2, and my crop is growing poorly. "
        "How can I confirm whether soil acidity is the problem?"
    )
    candidates = [
        S.Candidate(
            title="Soil testing: a valuable tool for crop production",
            landing_url="https://epubs.icar.org.in/index.php/IndFarm/article/view/84552",
            provider="icar_epubs_search",
        ),
        S.Candidate(
            title="Soil acidity management in NEH region of India",
            landing_url="https://epubs.icar.org.in/index.php/IndFarm/article/view/114354",
            provider="icar_epubs_search",
        ),
    ]
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_args: (candidates, []))

    ranked, _ = S.discover(question, max_results=4, provider="official")

    assert ranked[0].target == candidates[1].target


def test_regional_crop_context_reaches_official_search_and_ranks_matching_sources(monkeypatch):
    question = (
        "My soil test shows pH 5.2 and soil acidity may be affecting growth. "
        "Potato in Tamil Nadu"
    )
    candidates = [
        S.Candidate(
            title="Soil acidity management in NEH region of India",
            landing_url="https://epubs.icar.org.in/index.php/IndFarm/article/view/114354",
            provider="icar_epubs_search",
        ),
        S.Candidate(
            title="Potato soil management in Tamil Nadu",
            landing_url="https://agritech.tnau.ac.in/horticulture/potato.html",
            provider="official_site_search",
        ),
        S.Candidate(
            title="Tamil Nadu agro-climatic zones",
            landing_url="https://tnau.ac.in/tamil-nadu-agro-climatic-zones/",
            provider="official_site_search",
        ),
    ]
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_args: (candidates, []))

    queries = S.build_queries(question, ["potato"])
    site_query = S._site_search_query(question, ["potato"])
    plan = S.understand_question(question, ["potato"])
    ranked, _ = S.discover(question, ["potato"], max_results=4, provider="official")

    assert all("Tamil Nadu" in query for query in queries)
    assert site_query == "potato soil pH Tamil Nadu"
    assert S._official_url_matches(candidates[1].target, plan, plan.crops)
    assert ranked[0].target == candidates[1].target
    assert ranked[-1].target == candidates[2].target


def test_regional_waterlogging_search_keeps_locality_salinity_and_ranks_paddy_study(monkeypatch):
    question = (
        "Rice in the Coimbatore region of Tamil Nadu has standing water after irrigation, "
        "yellow leaves, and possible waterlogging, drainage, or soil salinity."
    )
    candidates = [
        S.Candidate(
            title="Tamil Nadu agro-climatic zones",
            landing_url="https://tnau.ac.in/tamil-nadu-agro-climatic-zones/",
            provider="official_site_search",
        ),
        S.Candidate(
            title="Water-wise Rice Production",
            landing_url="https://ageconsearch.umn.edu/record/281822/files/Water-wise.pdf",
            provider="openalex",
        ),
        S.Candidate(
            title="Evaluation of Parallel Pipe Subsurface Drainage System in a Waterlogged Paddy Field",
            landing_url="https://doi.org/10.29321/maj.10.000474",
            provider="crossref",
        ),
    ]
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_args: (candidates, []))

    queries = S.build_queries(question, ["rice"])
    site_query = S._site_search_query(question, ["rice"])
    ranked, _ = S.discover(question, ["rice"], max_results=3, provider="official")

    assert all("Coimbatore" in query and "Tamil Nadu" in query for query in queries)
    assert "salinity" in site_query and "Coimbatore" in site_query and "Tamil Nadu" in site_query
    assert len(site_query) <= 120
    assert ranked[0].target == candidates[2].target


def test_waterlogging_sitemap_accepts_general_drainage_and_water_management_pages():
    question = "Rice in Tamil Nadu has standing water after irrigation and may have waterlogging."
    plan = S.understand_question(question, ["rice"])

    assert S._official_url_matches(
        "https://agritech.tnau.ac.in/agriculture/agri_watermanagement.html", plan, plan.crops)
    assert S._official_url_matches(
        "https://icar.gov.in/agriculture/drainage-guidance", plan, plan.crops)
    assert not S._official_url_matches(
        "https://agritech.tnau.ac.in/rice/varieties.html", plan, plan.crops)


def test_site_search_extracts_locality_from_in_location_questions():
    question = "In Trichy, rice fields stay wet after irrigation. How do I check drainage?"

    assert S._locality_hint(question) == "Trichy"
    assert "Trichy" in S._site_search_query(question, ["rice"])


def test_official_sitemap_report_preserves_partial_site_failures(monkeypatch):
    class Response:
        content = b""

    def fake_fetch(url, **_kwargs):
        if "icar.gov.in" in url:
            raise S.FetchError("HTTP 503")
        return Response()

    monkeypatch.setattr(S, "OFFICIAL_RESOURCE_SITES", (
        ("icar.gov.in", "https://icar.gov.in"),
        ("fao.org", "https://www.fao.org"),
    ))
    monkeypatch.setattr(S.settings, "RESEARCH_ALLOWED_DOMAINS", [])
    monkeypatch.setattr(S, "fetch", fake_fetch)

    candidates, site_report = S._discover_official_resources("How should I improve drainage?", None, 10)

    assert candidates == []
    sitemap_report = [
        site for site in site_report
        if not str(site.get("method", "")).startswith("search")
    ]
    assert {site["domain"]: site["status"] for site in sitemap_report} == {
        "icar.gov.in": "failed", "fao.org": "ok",
    }
    assert next(site for site in sitemap_report if site["domain"] == "icar.gov.in")["error"] == "HTTP 503"


def test_live_research_stops_after_two_relevant_sources(monkeypatch, tmp_path):
    from sawvial.research import live

    store = ResearchStore(tmp_path)
    candidates = [
        S.Candidate(title="Relevant tomato study", landing_url="https://agritech.tnau.ac.in/tomato.html"),
        S.Candidate(title="Second study", landing_url="https://icar.gov.in/second.html"),
        S.Candidate(title="Third study", landing_url="https://tnau.ac.in/third.html"),
    ]
    ingested = []
    monkeypatch.setattr(live.settings, "ONLINE_RESEARCH", True)
    monkeypatch.setattr(live.settings, "RESEARCH_TIME_BUDGET_S", 20)
    monkeypatch.setattr(live.settings, "RESEARCH_MAX_DOCS", 4)
    monkeypatch.setattr(live, "ResearchStore", lambda: store)
    monkeypatch.setattr(live, "discover", lambda *args, **kwargs: (candidates, []))
    monkeypatch.setattr(live.workflow, "get_pipeline", lambda: object())

    def ingest(url, *_args, **_kwargs):
        ingested.append(url)
        return {"status": "cached", "source_url": url}

    monkeypatch.setattr(live.workflow, "ingest_url", ingest)
    monkeypatch.setattr(store, "records_for_urls", lambda urls: [{"url": url} for url in urls])
    monkeypatch.setattr(live, "bundle_from_units", lambda records, *_args, **_kwargs: {"records": records})

    def retrieve(bundle, *_args, **_kwargs):
        return {
            "passages": [{"id": f"SWR_{i}", "score": 0.5, "document_id": row["url"],
                          "text": "Tomato seedlings are planted during the recommended planting season."}
                         for i, row in enumerate(bundle["records"], 1)],
            "crop_missing": False,
        }

    monkeypatch.setattr(live, "retrieve_passages", retrieve)

    result = live.live_research("When should I plant tomatoes?", 4)

    assert ingested == [candidate.target for candidate in candidates[:2]]
    assert result["report"]["status"] == "used"
    assert result["report"]["documents_read"] == 2


def test_live_research_reuses_recent_relevant_cached_records_when_search_has_no_results(
        monkeypatch, tmp_path):
    from datetime import datetime, timezone
    from sawvial.research import live

    url = "https://www.masujournal.org/view_archive_journal.php?id=2652"
    evidence = (
        "A study was conducted at the Soil Salinity Research Centre, Trichy during 1986-1988 "
        "to evaluate subsurface drainage in wetland sodic soil using rice ADT 36."
    )
    record = make_unit(
        "SWR_000001", evidence, crops=["rice"], status="pending_review",
        doc="cached-rice-drainage", title="Rice subsurface drainage study",
        url=url, doi="10.1234/rice-drainage",
    )
    record["source"].update({
        "origin": "online_research", "final_url": url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "trust_tier": "reputable", "source_type": "research_paper",
        "search_provider": "crossref",
    })
    incidental_crop_record = make_unit(
        "SWR_000002",
        "Sunflower drainage response in waterlogged soil; rice was grown as the previous crop.",
        crops=["rice"], status="pending_review", doc="cached-sunflower",
        title="Sunflower drainage response in waterlogged soil",
        url="https://www.masujournal.org/view_archive_journal.php?id=2653",
        doi="10.1234/sunflower-drainage",
    )
    incidental_crop_record["source"].update({
        "origin": "online_research", "final_url": incidental_crop_record["source"]["url"],
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "trust_tier": "reputable", "source_type": "research_paper",
        "search_provider": "crossref",
    })
    multi_crop_record = make_unit(
        "SWR_000003",
        "Rice and wheat cropping systems have different drainage requirements.",
        crops=["rice"], status="pending_review", doc="cached-rice-wheat",
        title="Rice and wheat cropping systems and drainage management",
        url="https://www.masujournal.org/view_archive_journal.php?id=2654",
        doi="10.1234/rice-wheat-drainage",
    )
    multi_crop_record["source"].update({
        "origin": "online_research", "final_url": multi_crop_record["source"]["url"],
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "trust_tier": "reputable", "source_type": "research_paper",
        "search_provider": "crossref",
    })
    store = ResearchStore(tmp_path)
    store.add_records([record, incidental_crop_record, multi_crop_record])
    monkeypatch.setattr(live, "discover", lambda *_args, **_kwargs: ([], []))
    question = (
        "Rice in Tamil Nadu has clayey soil, standing water after irrigation, and yellow lower leaves. "
        "How should I check for waterlogging, drainage, or salinity?"
    )

    result = live.live_research(question, 8, store=store)

    assert result["report"]["status"] == "used"
    assert result["report"]["cache_used"]
    assert result["report"]["cached_documents"] == 1
    assert [passage["id"] for passage in result["passages"]] == ["SWR_000001"]
    assert result["report"]["documents"][0]["status"] == "cached"


def test_live_research_returns_official_soil_mismatch_as_context_only(monkeypatch, tmp_path):
    from sawvial.research import live

    store = ResearchStore(tmp_path)
    candidate = S.Candidate(
        title="Chilli guide",
        landing_url="https://agritech.tnau.ac.in/horticulture/chilli.html",
        provider="official_site_search",
    )
    passage = {
        "id": "SWR_000001",
        "document_id": "web_chilli",
        "score": 0.5,
        "title": "Horticulture :: Vegetables :: Chilli",
        "url": candidate.target,
        "origin": "web",
        "source_type": "official_guidance",
        "trust_tier": "official",
        "text": (
            "Chilli seeds should be sown in a nursery. Well drained loamy soils "
            "rich in organic matter with pH range 6.5-7.5."
        ),
    }
    monkeypatch.setattr(live.settings, "ONLINE_RESEARCH", True)
    monkeypatch.setattr(live.settings, "RESEARCH_TIME_BUDGET_S", 20)
    monkeypatch.setattr(live.settings, "RESEARCH_MAX_DOCS", 2)
    monkeypatch.setattr(live, "ResearchStore", lambda: store)
    monkeypatch.setattr(live, "discover", lambda *args, **kwargs: ([candidate], []))
    monkeypatch.setattr(live.workflow, "get_pipeline", lambda: object())
    monkeypatch.setattr(
        live.workflow, "ingest_url",
        lambda *_args, **_kwargs: {"status": "cached", "source_url": candidate.target},
    )
    monkeypatch.setattr(store, "records_for_urls", lambda _urls: [{"url": candidate.target}])
    monkeypatch.setattr(live, "bundle_from_units", lambda *_args, **_kwargs: {"records": [passage]})
    monkeypatch.setattr(live, "retrieve_passages", lambda *_args, **_kwargs: {
        "passages": [passage], "crop_missing": False,
    })

    result = live.live_research("How do I grow chilli in sandy soil?", 4)

    assert result["report"]["status"] == "context_only"
    assert result["report"]["soil_type_context_only"]
    assert result["passages"] == []
    assert result["context_passages"] == [passage]


def test_live_research_reserves_read_time_after_slow_discovery(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from sawvial.research import live

    store = ResearchStore(tmp_path)
    candidate = S.Candidate(
        title="Tomato cultivation guide",
        landing_url="https://agritech.tnau.ac.in/tomato.html",
    )
    clock = [0.0]
    passage = {
        "id": "SWR_000002",
        "document_id": "web_tomato",
        "score": 0.5,
        "text": "Tomato seedlings should be transplanted into the field.",
    }
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(live.settings, "ONLINE_RESEARCH", True)
    monkeypatch.setattr(live.settings, "RESEARCH_TIME_BUDGET_S", 20)
    monkeypatch.setattr(live.settings, "RESEARCH_MAX_DOCS", 2)
    monkeypatch.setattr(live, "ResearchStore", lambda: store)

    def slow_discover(*_args, **_kwargs):
        clock[0] = 21.0
        return [candidate], []

    monkeypatch.setattr(live, "discover", slow_discover)
    monkeypatch.setattr(live.workflow, "get_pipeline", lambda: object())
    ingested = []
    monkeypatch.setattr(
        live.workflow, "ingest_url",
        lambda url, *_args, **_kwargs: (
            ingested.append(url) or {"status": "cached", "source_url": url}
        ),
    )
    monkeypatch.setattr(store, "records_for_urls", lambda _urls: [{"url": candidate.target}])
    monkeypatch.setattr(live, "bundle_from_units", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(live, "retrieve_passages", lambda *_args, **_kwargs: {
        "passages": [passage], "crop_missing": False,
    })
    monkeypatch.setattr(live.grounding, "assess_question_relevance", lambda *_args, **_kwargs: {
        "relevant_passage_ids": [passage["id"]],
    })

    result = live.live_research("How do I grow tomatoes?", 4)

    assert ingested == [candidate.target]
    assert result["report"]["status"] == "used"
    assert result["report"]["timings_ms"]["search"] == 21000


def test_live_research_retries_landing_page_when_open_access_pdf_is_blocked(monkeypatch, tmp_path):
    from sawvial.research import live

    store = ResearchStore(tmp_path)
    landing = "https://agritech.tnau.ac.in/potato-guide.html"
    pdf = "https://agritech.tnau.ac.in/potato-guide.pdf"
    candidate = S.Candidate(title="Potato cultivation guide", landing_url=landing, pdf_url=pdf)
    attempted = []
    monkeypatch.setattr(live.settings, "ONLINE_RESEARCH", True)
    monkeypatch.setattr(live.settings, "RESEARCH_TIME_BUDGET_S", 20)
    monkeypatch.setattr(live.settings, "RESEARCH_MAX_DOCS", 2)
    monkeypatch.setattr(live, "ResearchStore", lambda: store)
    monkeypatch.setattr(live, "discover", lambda *args, **kwargs: ([candidate], []))
    monkeypatch.setattr(live.workflow, "get_pipeline", lambda: object())

    def ingest(url, *_args, **_kwargs):
        attempted.append(url)
        if url == pdf:
            return {"status": "failed", "reason": "HTTP 403"}
        return {"status": "cached", "source_url": landing, "title": candidate.title}

    monkeypatch.setattr(live.workflow, "ingest_url", ingest)
    monkeypatch.setattr(store, "records_for_urls", lambda urls: [{"url": url} for url in urls])
    monkeypatch.setattr(live, "bundle_from_units", lambda records, *_args, **_kwargs: {"records": records})
    passage = {"id": "SWR_123456", "document_id": "potato-guide", "score": 0.8,
               "text": "Potato seed tubers should be planted in prepared soil."}
    monkeypatch.setattr(live, "retrieve_passages", lambda *_args, **_kwargs: {
        "passages": [passage], "crop_missing": False,
    })
    monkeypatch.setattr(live.grounding, "assess_question_relevance", lambda *_args, **_kwargs: {
        "sufficient": True, "relevant_passage_ids": ["SWR_123456"],
    })

    result = live.live_research("How do I grow potatoes?", 4)

    assert attempted == [pdf, landing]
    assert result["report"]["documents"][0]["reason"] == "HTTP 403"
    assert result["report"]["status"] == "used"
    assert result["passages"] == [passage]


def test_discover_runs_providers_in_parallel_and_caches_success(monkeypatch):
    import threading

    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    barrier = threading.Barrier(2)
    calls = []

    def fake(url, host):
        calls.append(url)
        barrier.wait(timeout=2)
        return {"results": []} if host == "api.openalex.org" else {"message": {"items": []}}

    monkeypatch.setattr(S, "_get_json", fake)
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_a, **_k: ([], []))
    question = "When should tomatoes be planted?"
    _, first_report = S.discover(question, ["tomato"], provider="auto")
    assert len(calls) > 1
    assert all(not entry.get("cached", False) for entry in first_report)
    first_call_count = len(calls)

    _, cached_report = S.discover(question, ["tomato"], provider="auto")
    assert len(calls) == first_call_count
    assert all(entry["cached"] for entry in cached_report)
    S.discover("What soil is best for tomatoes?", ["tomato"], provider="auto")
    assert len(calls) > first_call_count


def test_discover_merges_dedupes_ranks_and_tolerates_a_failing_provider(monkeypatch):
    oa = {"results": [{"title": "TNAU-hosted tomato paper", "publication_year": 2020, "doi": "https://doi.org/10.1/p", "authorships": [],
                       "primary_location": {"landing_page_url": "https://agritech.tnau.ac.in/t.html"}, "best_oa_location": {}},
                      {"title": "Blog post", "publication_year": 2021, "authorships": [], "primary_location": {"landing_page_url": "https://blog.example.com/t"}}]}
    seen = []
    def fake(url, host):
        seen.append(url)
        if "openalex" in url: return oa
        raise S.SearchUnavailable("api.crossref.org: HTTP 503")
    monkeypatch.setattr(S, "_get_json", fake)
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_a, **_k: ([], []))
    cands, report = S.discover(
        "Which type of soil is good for growing tomatoes?", ["tomato"], provider="auto",
    )
    assert cands[0].landing_url == "https://agritech.tnau.ac.in/t.html"                      # official source ranked first
    assert len({c.landing_url for c in cands}) == len(cands)
    assert {r["provider"]: r["status"] for r in report} == {
        "openalex": "ok", "crossref": "failed", "official_sitemaps": "ok"}
    assert all("open_access.is_oa:true" in u for u in seen if "openalex" in u)               # only readable (open-access) works
    assert any("search.title_and_abstract=" in u for u in seen if "openalex" in u)
    assert not any("key" in u.lower() or "token" in u.lower() for u in seen)                  # no credentials anywhere


def test_discover_prioritizes_recommended_official_sources(monkeypatch):
    urls = [
        "https://data.gov.in/catalog/soil-data",
        "https://www.fao.org/faostat/en/#data",
        "https://icar.gov.in/soil-acidity",
        "https://agritech.tnau.ac.in/soil-acidity",
        "https://agris.fao.org/search/en/records/123",
    ]
    candidates = [
        S.Candidate(title="Soil pH and soil acidity guidance", landing_url=url, provider="official_sitemap")
        for url in urls
    ]
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_a, **_k: (candidates, []))

    ranked, _ = S.discover("How can I confirm soil acidity after a soil pH test?", provider="official")

    assert [S._host(candidate.target) for candidate in ranked] == [
        "agris.fao.org",
        "agritech.tnau.ac.in",
        "icar.gov.in",
        "www.fao.org",
        "data.gov.in",
    ]


def test_discover_prioritizes_relevant_icar_over_blocked_publisher(monkeypatch):
    candidates = [
        S.Candidate(
            title="Waterlogging and drainage in canal command areas",
            landing_url="https://epubs.icar.org.in/index.php/IndFarm/article/view/108176",
            provider="icar_epubs_search",
        ),
        S.Candidate(
            title="Beyond Hydrochemical Indices for Irrigation Water Quality",
            landing_url="https://onlinelibrary.wiley.com/doi/pdf/10.1002/ird.70171",
            provider="crossref",
        ),
    ]
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_a, **_k: (candidates, []))

    ranked, _ = S.discover(
        "Water stays in my field after irrigation, and lower leaves turn yellow.",
        [],
        provider="official",
    )

    assert ranked[0].target.startswith("https://epubs.icar.org.in/")


def test_discover_prefers_relevance_before_source_tier(monkeypatch):
    candidates = [
        S.Candidate(
            title="Ph.D. in Soil Science",
            landing_url="https://tnau.ac.in/ph-d-in-soil-science/",
            provider="official_site_search",
        ),
        S.Candidate(
            title="Soil acidity diagnosis using a pH test to confirm crop problems",
            landing_url="https://www.frontiersin.org/articles/soil-acidity-diagnosis",
            provider="openalex",
        ),
        S.Candidate(
            title="Highly relevant soil pH diagnostic test",
            landing_url="https://doi.org/10.1000/example",
            provider="crossref",
        ),
    ]
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_a, **_k: (candidates, []))

    ranked, _ = S.discover("How can I diagnose soil acidity using a pH test?", provider="official")

    assert ranked[0].title.startswith("Soil acidity diagnosis")
    assert ranked[-1].title.startswith("Highly relevant")


def test_official_provider_can_run_without_scholarly_providers(monkeypatch):
    candidate = S.Candidate(
        title="Potato cultivation guide",
        landing_url="https://agritech.tnau.ac.in/potato-cultivation-guide",
        provider="official_sitemap",
    )
    monkeypatch.setattr(S, "_DISCOVERY_CACHE", {})
    monkeypatch.setattr(S, "_discover_official_resources", lambda *_a, **_k: ([candidate], [
        {"domain": "tnau.ac.in", "status": "ok", "results": 1, "error": None},
    ]))
    monkeypatch.setattr(S, "_get_json",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("scholarly search must not run")))

    candidates, report = S.discover("How do I grow potatoes?", provider="official")

    assert candidates == [candidate]
    assert report == [{
        "provider": "official_sitemaps", "status": "ok", "results": 1, "error": None,
        "sites": [{"domain": "tnau.ac.in", "status": "ok", "results": 1, "error": None}],
    }]


def test_discover_raises_when_every_provider_fails(monkeypatch):
    monkeypatch.setattr(S, "_get_json", lambda *a, **k: (_ for _ in ()).throw(S.SearchUnavailable("offline")))
    monkeypatch.setattr(S, "_discover_official_resources",
                        lambda *a, **k: (_ for _ in ()).throw(S.SearchUnavailable("official offline")))
    with pytest.raises(S.SearchUnavailable, match="offline"):
        S.discover("soil for tomato", ["tomato"])


# ---------------------------------------------------------------- Test G: publishing is a transaction
@pytest.fixture()
def publish_env(tmp_path, pipe, web):
    from sawvial.pipeline import run_add_pdfs, run_embed_and_index
    cfg = pipe.cfg; cfg.output_dir, cfg.index_dir = str(tmp_path / "ds"), str(tmp_path / "ix"); (tmp_path / "ds").mkdir()
    seed = tmp_path / "seed.pdf"; make_text_pdf(seed, crop="maize")
    run_add_pdfs(cfg, [seed]); run_embed_and_index(cfg)
    W._ROBOTS.clear()
    pdf = tmp_path / "gn.pdf"; make_text_pdf(pdf, crop="groundnut")
    web["/gn.pdf"] = (200, {"Content-Type": "application/pdf"}, pdf.read_bytes())
    store = ResearchStore(tmp_path / "rs")
    assert W.ingest_url("http://epubs.icar.org.in/gn.pdf", store, pipe)["status"] == "ok"
    from sawvial.eligibility import is_usable_evidence
    ids = [r["id"] for r in store.records() if is_usable_evidence(r["knowledge"]["evidence"], r["source"].get("title"))]
    store.set_status(ids, "verified", "Dr. Reviewer")
    return {"store": store, "ds": tmp_path / "ds", "ix": tmp_path / "ix", "ids": ids}


def snapshot(d: Path):
    return {n: (d / n).read_bytes() for n in ("documents.jsonl", "knowledge_units.jsonl", "qa.jsonl", "dataset_statistics.json")}


def test_G_failed_index_rebuild_rolls_everything_back(publish_env, pipe, monkeypatch):
    import sawvial.pipeline as P
    from sawvial.index.retriever import load_index_bundle
    before, idx_before = snapshot(publish_env["ds"]), (publish_env["ix"] / "index_metadata.json").read_text()
    monkeypatch.setattr(P, "run_embed_and_index", lambda cfg: (_ for _ in ()).throw(RuntimeError("disk full")))
    res = W.publish_verified(publish_env["store"], publish_env["ds"], publish_env["ix"], pipe)
    assert res["published"] == 0 and res["rolled_back"] and "disk full" in res["error"]
    assert snapshot(publish_env["ds"]) == before                                           # dataset restored byte-for-byte
    assert (publish_env["ix"] / "index_metadata.json").read_text() == idx_before          # previous index untouched
    assert not load_index_bundle(publish_env["ix"], publish_env["ds"])["stale"]
    recs = publish_env["store"].records()
    assert all(not r["quality"].get("published_as") for r in recs)                        # NOT marked published
    assert {r["quality"]["validation_status"] for r in recs if r["id"] in publish_env["ids"]} == {"verified"}
    assert list((publish_env["store"].downloads).glob("*.pdf"))                            # downloaded research kept


def test_G_retry_after_failure_succeeds_and_is_searchable(publish_env, pipe):
    from sawvial.index.passages import retrieve_passages
    from sawvial.index.retriever import load_index_bundle
    res = W.publish_verified(publish_env["store"], publish_env["ds"], publish_env["ix"], pipe)
    assert res["published"] >= 1 and res["index_rebuilt"]
    b = load_index_bundle(publish_env["ix"], publish_env["ds"])
    assert not b["stale"]
    r = retrieve_passages(b, "Is drip irrigation recommended for groundnut?", 3)
    assert r["passages"][0]["id"].startswith("SWR_") and r["passages"][0]["status"] == "verified"
    assert all(x["quality"].get("published_as") for x in publish_env["store"].records() if x["id"] in publish_env["ids"])
    assert W.publish_verified(publish_env["store"], publish_env["ds"], publish_env["ix"], pipe)["published"] == 0


def test_G_pending_records_never_enter_the_answerable_index(publish_env, pipe):
    from sawvial.index.retriever import load_index_bundle
    pending_before = [r for r in publish_env["store"].records() if r["quality"]["validation_status"] == "pending_review"]
    W.publish_verified(publish_env["store"], publish_env["ds"], publish_env["ix"], pipe)
    ids = set(load_index_bundle(publish_env["ix"], publish_env["ds"])["ids"])
    assert not ({r["id"] for r in pending_before} & ids)
