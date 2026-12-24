/* =========================================================
   SAWVIAL — chat.js
   Conversational ask page. Depends on script.js for the
   language list, demo questions and demo answers.

   `respond()` calls the SAWVIAL API (js/sawvial-api.js -> api.py).
   `startListening()` still uses the browser's speech recognition.
   ========================================================= */

(function () {
  "use strict";

  /* ---------- element refs ---------- */
  const el = {
    side: document.getElementById("side"),
    scrim: document.getElementById("scrim"),
    menuBtn: document.getElementById("menu-btn"),
    closeSide: document.getElementById("close-side"),
    newChat: document.getElementById("new-chat"),
    search: document.getElementById("history-search"),
    history: document.getElementById("history"),
    title: document.getElementById("chat-title"),
    thread: document.getElementById("thread"),
    composer: document.getElementById("composer"),
    input: document.getElementById("input"),
    mic: document.getElementById("mic-btn"),
    send: document.getElementById("send-btn"),
    recLabel: document.getElementById("rec-label"),
    toast: document.getElementById("toast"),
    cropPicker: document.getElementById("crop-picker"),
    cropSelect: document.getElementById("crop-select"),
    cropEmoji: document.getElementById("crop-picker-emoji"),
  };

  const STORE = "sawvialChats";
  const ACTIVE = "sawvialActiveChat";
  const CROP_KEY = "sawvialSelectedCrop";

  /* ---------- vegetable focus picker ----------
     The home page (index.html) can deep-link here with ?crop=tomato. The choice then persists
     (localStorage) across questions in this browser until the farmer picks "Soil & Water" again,
     so every question in the session - however it's phrased - is scoped to that crop. This both
     narrows the retrieved evidence to the right vegetable AND skips searching the rest of the
     knowledge base, so local retrieval is faster, not just more on-topic. */
  function getSelectedCrop() {
    try { return sessionStorage.getItem(CROP_KEY) || localStorage.getItem(CROP_KEY) || ""; }
    catch (e) { return ""; }
  }
  function setSelectedCrop(value) {
    value = value || "";
    try { sessionStorage.setItem(CROP_KEY, value); localStorage.setItem(CROP_KEY, value); }
    catch (e) { /* ignore (private browsing, storage disabled, ...) */ }
    try {
      const url = new URL(window.location.href);
      if (value) url.searchParams.set("crop", value);
      else url.searchParams.delete("crop");
      window.history.replaceState(null, "", url.pathname + url.search + url.hash);
    } catch (e) { /* URL updates may be unavailable in file-based previews. */ }
    if (el.cropPicker) el.cropPicker.setAttribute("data-crop", value);
    if (el.cropSelect && el.cropSelect.value !== value) el.cropSelect.value = value;
    if (el.cropEmoji) {
      const opt = el.cropSelect && el.cropSelect.querySelector('option[value="' + value + '"]');
      el.cropEmoji.textContent = (opt && opt.getAttribute("data-emoji")) || "💧";
    }
  }
  function switchCrop(value) {
    const previous = getSelectedCrop();
    if (value === previous) {
      const active = current();
      if (active && typeof active.crop === "string" && active.crop !== value) {
        if (busy) stopGeneration();
        setSelectedCrop(value);
        newChat();
        return;
      }
      setSelectedCrop(value);
      return;
    }
    const chat = current();
    if (chat && typeof chat.crop !== "string") chat.crop = previous;
    if (busy) stopGeneration();
    setSelectedCrop(value);
    newChat();
  }
  if (el.cropSelect) {
    el.cropSelect.addEventListener("change", function () {
      switchCrop(el.cropSelect.value);
    });
  }

  const SPEECH_LOCALE = {
    hi: "hi-IN", bn: "bn-IN", ta: "ta-IN", te: "te-IN",
    kn: "kn-IN", mr: "mr-IN", en: "en-IN",
  };
  const SPEECH_LANGUAGE_NAME = {
    hi: "Hindi", bn: "Bengali", ta: "Tamil", te: "Telugu",
    kn: "Kannada", mr: "Marathi", en: "English",
  };

  /* Keywords used ONLY to pick the small topic tag shown above an answer (UI label).
     They never choose or generate an answer - answers come from the API. */
  const TOPIC_HINTS = {
    water: ["water", "irrigat", "पानी", "सिंचाई", "நீர", "பாய்ச்ச", "నీరు", "ನೀರು", "पाणी", "জল", "সেচ"],
    soil: ["soil", "manure", "compost", "fertil", "yellow", "मिट्टी", "खाद", "மண்", "உரம்", "నేల", "ఎరువు", "ಮಣ್ಣು", "माती", "মাটি", "সার"],
    pest: ["pest", "insect", "worm", "disease", "spray", "कीट", "कीड़े", "பூச்சி", "పురుగు", "ಕೀಟ", "किड", "পোকা"],
    crop: ["crop", "rice", "paddy", "sow", "seed", "harvest", "फसल", "धान", "பயிர", "நெல", "పంట", "వరి", "ಬೆಳೆ", "ಭತ್ತ", "पीक", "भात", "ফসল", "ধান"],
  };

  let chats = [];
  let activeId = null;
  let busy = false;
  let recognition = null;
  let activeRequestId = null;
  let activeHolder = null;
  let activeTypewriterStop = null;
  let activeSpeech = null;
  let speechAudio = null;

  /* ---------- storage ---------- */
  function load() {
    try {
      chats = JSON.parse(localStorage.getItem(STORE)) || [];
    } catch (e) {
      chats = [];
    }
    activeId = localStorage.getItem(ACTIVE);
  }

  function save() {
    try {
      localStorage.setItem(STORE, JSON.stringify(chats.slice(0, 60)));
      if (activeId) localStorage.setItem(ACTIVE, activeId);
      else localStorage.removeItem(ACTIVE);
    } catch (e) {
      /* storage full or blocked — chat still works in memory */
    }
  }

  function current() {
    return chats.find((c) => c.id === activeId) || null;
  }

  function newChat() {
    stopSpeech();
    activeId = null;
    save();
    render();
    el.input.focus();
    closeSidebar();
  }

  function ensureChat(firstMessage) {
    if (current()) return current();
    const chat = {
      id: "c" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
      title: firstMessage.length > 46 ? firstMessage.slice(0, 46).trim() + "…" : firstMessage,
      createdAt: Date.now(),
      lang: getSelectedLanguage() || "en",
      crop: getSelectedCrop(),
      messages: [],
    };
    chats.unshift(chat);
    activeId = chat.id;
    return chat;
  }

  /* ---------- helpers ---------- */
  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  /* Minimal, dependency-free Markdown -> safe HTML renderer for model answers.
     Everything that isn't recognised markup is escaped with escapeHtml() first, so the LLM's
     text is always treated as plain data, never as HTML to execute - no innerHTML of raw model
     output anywhere, and no new library/CDN dependency is introduced.
     Supports: #/##/### headings, paragraphs, bold (**x**), inline code (`x`), fenced code blocks
     (```), bullet lists (-/*), numbered lists (1.), and [text](url) links (http/https only). */
  function renderInlineMarkdown(s) {
    let out = escapeHtml(s);
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    // [text](url) - escapeHtml already ran, so quotes/angle-brackets in url/text are already
    // entity-escaped; only allow http(s) links, never javascript:/data:/etc.
    out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    return out;
  }

  function renderMarkdown(text) {
    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
    const blocks = [];
    let para = [];
    let list = null; // {type: 'ul'|'ol', items: []}
    let code = null; // {lines: []}

    function flushPara() {
      if (para.length) {
        blocks.push("<p>" + renderInlineMarkdown(para.join(" ")) + "</p>");
        para = [];
      }
    }
    function flushList() {
      if (list) {
        const tag = list.type;
        blocks.push("<" + tag + ">" + list.items.map(function (i) { return "<li>" + renderInlineMarkdown(i) + "</li>"; }).join("") + "</" + tag + ">");
        list = null;
      }
    }

    lines.forEach(function (raw) {
      const line = raw;
      if (code) {
        if (/^\s*```\s*$/.test(line)) {
          blocks.push("<pre><code>" + escapeHtml(code.lines.join("\n")) + "</code></pre>");
          code = null;
        } else {
          code.lines.push(line);
        }
        return;
      }
      if (/^\s*```/.test(line)) {
        flushPara(); flushList();
        code = { lines: [] };
        return;
      }
      const heading = line.match(/^(#{1,6})\s+(.*)$/);
      if (heading) {
        flushPara(); flushList();
        const level = heading[1].length;
        blocks.push("<h" + level + ">" + renderInlineMarkdown(heading[2]) + "</h" + level + ">");
        return;
      }
      const bullet = line.match(/^\s*[-*]\s+(.*)$/);
      if (bullet) {
        flushPara();
        if (!list || list.type !== "ul") { flushList(); list = { type: "ul", items: [] }; }
        list.items.push(bullet[1]);
        return;
      }
      const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
      if (numbered) {
        flushPara();
        if (!list || list.type !== "ol") { flushList(); list = { type: "ol", items: [] }; }
        list.items.push(numbered[1]);
        return;
      }
      if (!line.trim()) {
        flushPara(); flushList();
        return;
      }
      para.push(line.trim());
    });
    if (code) {
      // Unterminated fence (truncated/streaming text) - still render what we have, safely escaped.
      blocks.push("<pre><code>" + escapeHtml(code.lines.join("\n")) + "</code></pre>");
    }
    flushPara(); flushList();
    return blocks.join("");
  }

  function toast(text) {
    el.toast.textContent = text;
    el.toast.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(function () {
      el.toast.classList.remove("show");
    }, 2200);
  }

  function detectTopic(text) {
    const low = text.toLowerCase();
    const keys = ["pest", "water", "soil", "crop"];
    for (let i = 0; i < keys.length; i++) {
      const hits = TOPIC_HINTS[keys[i]];
      for (let j = 0; j < hits.length; j++) {
        if (low.indexOf(hits[j].toLowerCase()) !== -1) return keys[i];
      }
    }
    return "crop";
  }

  function scrollDown() {
    el.thread.scrollTop = el.thread.scrollHeight;
  }

  /* ---------- sidebar ---------- */
  function openSidebar() {
    el.side.classList.add("open");
    el.scrim.classList.add("show");
  }

  function closeSidebar() {
    el.side.classList.remove("open");
    el.scrim.classList.remove("show");
  }

  function renderHistory() {
    const q = (el.search.value || "").trim().toLowerCase();
    const list = chats.filter(function (c) {
      return !q || c.title.toLowerCase().indexOf(q) !== -1;
    });

    if (!list.length) {
      el.history.innerHTML =
        '<p class="history-empty">' +
        (q ? t("chat.noMatch") : t("chat.historyEmpty")) +
        "</p>";
      return;
    }

    const dayMs = 86400000;
    const today = [];
    const week = [];
    const older = [];
    const now = Date.now();
    list.forEach(function (c) {
      const age = now - c.createdAt;
      if (age < dayMs) today.push(c);
      else if (age < dayMs * 7) week.push(c);
      else older.push(c);
    });

    let html = "";
    [[t("chat.today"), today], [t("chat.week"), week], [t("chat.earlier"), older]].forEach(function (grp) {
      if (!grp[1].length) return;
      html += '<div class="history-group">' + grp[0] + "</div>";
      grp[1].forEach(function (c) {
        html +=
          '<div class="history-item' + (c.id === activeId ? " active" : "") +
          '" role="button" tabindex="0" data-open="' + c.id + '">' +
          '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" style="flex:none;opacity:.55"><path d="M21 12a8 8 0 0 1-11.6 7.1L3 21l1.9-6.4A8 8 0 1 1 21 12Z" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg>' +
          "<span>" + escapeHtml(c.title) + "</span>" +
          '<button class="history-del" data-del="' + c.id + '" aria-label="' + t("chat.delete") + '">' +
          '<svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>' +
          "</button></div>";
      });
    });
    el.history.innerHTML = html;
  }

  /* ---------- sources (from the API) ---------- */
  /* The language to SPEAK is decided by the text itself: Tamil text -> "ta", Latin text -> "en". This stops an English
     answer (e.g. translation was unavailable) being read by a Tamil voice, and an old message being spoken with the
     language of the current chat. Devanagari is shared by Hindi/Marathi, so the message's own language decides there. */
  const SCRIPT_LANG = [[/[\u0B80-\u0BFF]/g, "ta"], [/[\u0C00-\u0C7F]/g, "te"], [/[\u0C80-\u0CFF]/g, "kn"],
                       [/[\u0980-\u09FF]/g, "bn"], [/[\u0900-\u097F]/g, "deva"]];
  function speechLanguageFor(text, msgLang) {
    const latin = (text.match(/[A-Za-z]/g) || []).length;
    let best = ["en", latin];
    SCRIPT_LANG.forEach(function (pair) {
      const n = (text.match(pair[0]) || []).length;
      if (n > best[1]) best = [pair[1], n];
    });
    if (best[0] === "deva") return msgLang === "mr" ? "mr" : "hi";
    return best[0];
  }

  const STAGE_KEYS = { local_search: "chat.stageLocal", online_search: "chat.stageOnline", reading: "chat.stageReading",
                       generating: "chat.stageGenerating", translating_in: "chat.stageTranslatingIn",
                       translating: "chat.stageTranslating" };

  // Only absolute http(s) URLs may become links; DOIs are validated and turned into doi.org links.
  function safeHref(u) {
    try {
      const x = new URL(u);
      return (x.protocol === "https:" || x.protocol === "http:") ? x.href : null;
    } catch (e) { return null; }
  }
  function doiHref(d) {
    return d && /^10\.\d{4,9}\/\S+$/.test(d) ? "https://doi.org/" + encodeURI(d) : null;
  }
  function linkHtml(href, label) {
    return '<a href="' + escapeHtml(href) + '" target="_blank" rel="noopener noreferrer">' + escapeHtml(label) + "</a>";
  }

  function sourcesHtml(sources) {
    if (!sources || !sources.length) return "";
    const items = sources.map(function (s) {
      const authors = (s.authors || []).filter(Boolean);
      const who = authors.length ? authors.slice(0, 3).join(", ") + (authors.length > 3 ? " et al." : "") : "";
      const head = [who, s.year ? "(" + s.year + ")" : ""].filter(Boolean).join(" ");
      const venue = [s.journal, s.page ? "p." + s.page : ""].filter(Boolean).join(", ");
      const doi = doiHref(s.doi), url = safeHref(s.url);
      const links = [];
      if (doi) links.push(linkHtml(doi, "DOI"));
      if (url) links.push(linkHtml(url, t("chat.sourceOpen") === "chat.sourceOpen" ? "Source" : t("chat.sourceOpen")));
      const title = escapeHtml(s.title || "");
      const kind = KIND_KEYS[s.source_type] ? t(KIND_KEYS[s.source_type]) : "";
      const verificationKey = SOURCE_VERIFICATION_KEYS[s.source_verification];
      const verification = verificationKey ? t(verificationKey) : "";
      const badge = (kind || s.origin === "web")
        ? '<span class="src-kind">' + escapeHtml([kind, s.origin === "web" ? t("chat.originWeb") : ""].filter(Boolean).join(" · ")) + "</span> " : "";
      return '<li>' + badge + '<span class="src-id">' + escapeHtml(s.id) + "</span> " +
        (head ? escapeHtml(head) + ". " : "") + (title ? "<em>" + title + "</em>. " : "") +
        (venue ? escapeHtml(venue) + ". " : "") +
        (links.length ? '<span class="src-links">' + links.join(" · ") + "</span>"
                      : '<span class="src-nolink">(' + escapeHtml(t("chat.noLink")) + ")</span>") +
        (verification ? '<div class="src-verification">' + escapeHtml(verification) + "</div>" : "") + "</li>";
    }).join("");
    return (
      '<details class="sources" open><summary>' + escapeHtml(t("chat.sources")) +
      " (" + sources.length + ")</summary><ul>" + items + "</ul></details>"
    );
  }

  const NOTE_KEYS = { single_source: "chat.noteSingle", partially_supported: "chat.notePartial",
                      extractive_fallback: "chat.noteExtractive", web_unreviewed: "chat.noteWeb",
                      evidence_limited_follow_up: "chat.noteEvidenceLimited",
                      regional_evidence_unverified: "chat.noteRegionUnverified" };
  const SOURCE_VERIFICATION_KEYS = {
    trusted_page_fetched_metadata_unverified: "chat.sourceFetchedMetadataUnverified",
    traceable_metadata_unverified: "chat.sourceMetadataUnverified",
    bibliography_metadata_unverified: "chat.sourceBibliographyUnverified",
    unverifiable_metadata: "chat.sourceMetadataIncomplete"
  };
  const BANNER_KEYS = { translation_unavailable: "chat.noteTranslation", translation_failed: "chat.noteTranslation",
                        input_translation_unavailable: "chat.noteInputTranslation" };
  function notesHtml(notes) {
    if (!notes || !notes.length) return "";
    return '<div class="notes">' + notes.filter(function (n) { return NOTE_KEYS[n]; })
      .map(function (n) { return "<span>" + escapeHtml(t(NOTE_KEYS[n])) + "</span>"; }).join(" ") + "</div>";
  }
  // Problems the user must SEE (e.g. the Tamil answer is really English) - not a faint footnote.
  function bannerHtml(notes) {
    const keys = (notes || []).map(function (n) { return BANNER_KEYS[n]; }).filter(Boolean);
    const uniq = keys.filter(function (k, i) { return keys.indexOf(k) === i; });
    return uniq.map(function (k) { return '<div class="banner" role="alert">' + escapeHtml(t(k)) + "</div>"; }).join("");
  }
  function differencesHtml(diffs) {
    if (!diffs || !diffs.length) return "";
    const rows = diffs.slice(0, 3).map(function (d) {
      const vals = d.values.slice(0, 4).map(function (v) {
        return escapeHtml((v.title || "?").slice(0, 40)) + ": " + escapeHtml(v.low + "–" + v.high + (v.unit ? " " + v.unit : ""));
      }).join("; ");
      return "<li><strong>" + escapeHtml(d.quantity) + "</strong> - " + vals + "</li>";
    }).join("");
    return '<div class="notes differing"><span>' + escapeHtml(t("chat.noteDiffering")) + "</span><ul>" + rows + "</ul></div>";
  }
  const KIND_KEYS = { official_guidance: "chat.kindOfficial", research_paper: "chat.kindResearch",
                      informational_article: "chat.kindInfo" };

  function pickSources(list) {
    list = list || [];
    const cited = list.filter(function (s) { return s.cited; });
    return (cited.length ? cited : list).slice(0, 4).map(function (s) {
      return { id: s.id, title: s.title, authors: s.authors, year: s.year, journal: s.journal,
               doi: s.doi, url: s.url, page: s.page, origin: s.origin, source_type: s.source_type,
               trust_tier: s.trust_tier, retrieved_at: s.retrieved_at,
               source_verification: s.source_verification };
    });
  }

  (function injectSourceStyles() {
    const st = document.createElement("style");
    st.textContent =
      ".sources{margin-top:10px;font-size:13px;opacity:.85}" +
      ".sources summary{cursor:pointer;font-weight:600}" +
      ".sources ul{margin:6px 0 0;padding-left:18px}" +
      ".sources li{margin:3px 0;line-height:1.35}" +
      ".src-id{font-family:ui-monospace,Consolas,monospace;font-size:11px;opacity:.7}" +
      ".src-verification{font-size:11px;opacity:.75;margin-top:2px}" +
      ".src-links a{text-decoration:underline}.src-nolink{opacity:.65;font-style:italic}" +
      ".notes{margin-top:8px;font-size:12.5px;opacity:.8;font-style:italic}.notes span+span:before{content:' · '}" +
      ".retry-row{margin-top:10px}.retry{cursor:pointer}" +
      ".banner{margin:0 0 8px;padding:8px 10px;border-radius:8px;border:1px solid #c98a00;background:rgba(201,138,0,.12);font-size:13px}" +
      ".stage{margin-top:6px;font-size:13px;opacity:.8}" +
      ".src-kind{display:inline-block;font-size:11px;padding:1px 6px;margin-right:4px;border-radius:999px;border:1px solid currentColor;opacity:.75}" +
      ".differing ul{margin:4px 0 0 18px;padding:0}";
    document.head.appendChild(st);
  })();

  /* ---------- thread ---------- */
  function botAvatar() {
    return (
      '<span class="avatar" aria-hidden="true">' +
      '<svg viewBox="0 0 24 24" fill="none"><path d="M12 21.5C12 21.5 4.5 16.6 4.5 10.3C4.5 5.9 7.9 2.5 12 2.5C16.1 2.5 19.5 5.9 19.5 10.3C19.5 16.6 12 21.5 12 21.5Z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M12 17.5V7.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>' +
      "</span>"
    );
  }

  function emptyState() {
    const code = getSelectedLanguage() || "en";
    const picks = [
      { topic: "water", icon: "💧" },
      { topic: "soil", icon: "🪨" },
      { topic: "crop", icon: "🌱" },
      { topic: "pest", icon: "🐛" },
    ];
    let cards = "";
    picks.forEach(function (p) {
      const q = (demoSampleQuestions[p.topic] && (demoSampleQuestions[p.topic][code] || demoSampleQuestions[p.topic].en)) || "";
      cards +=
        '<button data-ask="' + escapeHtml(q) + '" data-topic="' + p.topic + '">' +
        '<span class="chip-ico">' + p.icon + "</span>" +
        "<span>" + escapeHtml(q) + "<small>" + t("topic." + p.topic) + "</small></span>" +
        "</button>";
    });

    return (
      '<div class="empty">' +
      '<div class="empty-mark"><svg viewBox="0 0 24 24" fill="none"><path d="M12 21.5C12 21.5 4.5 16.6 4.5 10.3C4.5 5.9 7.9 2.5 12 2.5C16.1 2.5 19.5 5.9 19.5 10.3C19.5 16.6 12 21.5 12 21.5Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M12 17.5V7.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M12 11C12 11 8.8 10.4 8.8 7.6" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/><path d="M12 14.2C12 14.2 15.2 13.6 15.2 10.8" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/></svg></div>' +
      "<h1>" + escapeHtml(t("chat.emptyTitle")) + "</h1>" +
      "<p>" + escapeHtml(t("chat.emptySub")) + "</p>" +
      '<div class="suggest">' + cards + "</div>" +
      "</div>"
    );
  }

  function messageHtml(m, index) {
    if (m.role === "user") {
      return '<div class="msg user"><div class="bubble">' + escapeHtml(m.text) + "</div></div>";
    }
    const meta = topicLabels[m.topic] || topicLabels.crop;
    const label = t("topic." + (topicLabels[m.topic] ? m.topic : "crop"));
    return (
      '<div class="msg bot" data-i="' + index + '">' +
      botAvatar() +
      '<div class="body">' +
      '<div class="meta">SAWVIAL <span class="tag">' + meta.icon + " " + label + "</span></div>" +
      bannerHtml(m.notes) +
      '<div class="text"' + (m.lang ? ' lang="' + escapeHtml(m.lang) + '"' : "") + ">" + renderMarkdown(m.text) + "</div>" +
      notesHtml(m.notes) + differencesHtml(m.differences) +
      sourcesHtml(m.sources) +
      '<div class="actions">' +
      '<button class="act" data-speak="' + index + '"><svg viewBox="0 0 24 24" fill="none"><path d="M11 5 6 9H3v6h3l5 4V5Z" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="M16 9a4 4 0 0 1 0 6M19 6a8 8 0 0 1 0 12" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg><span data-speak-label>' + escapeHtml(t("chat.listen")) + '</span></button>' +
      '<button class="act" data-copy="' + index + '"><svg viewBox="0 0 24 24" fill="none"><rect x="9" y="9" width="11" height="11" rx="2.5" stroke="currentColor" stroke-width="1.7"/><path d="M15 5.5A2.5 2.5 0 0 0 12.5 4h-6A2.5 2.5 0 0 0 4 6.5v6A2.5 2.5 0 0 0 5.5 15" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>' + t("chat.copy") + '</button>' +
      '<button class="act" data-rate="up"><svg viewBox="0 0 24 24" fill="none"><path d="M7 20V10l4.5-7 .8.4a2.5 2.5 0 0 1 1.3 2.8L13 10h4.8a2.2 2.2 0 0 1 2.1 2.8l-1.6 6A2.2 2.2 0 0 1 16.2 20H7Zm0 0H4V10h3" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg></button>' +
      '<button class="act" data-rate="down"><svg viewBox="0 0 24 24" fill="none"><path d="M17 4v10l-4.5 7-.8-.4a2.5 2.5 0 0 1-1.3-2.8L11 14H6.2a2.2 2.2 0 0 1-2.1-2.8l1.6-6A2.2 2.2 0 0 1 7.8 4H17Zm0 0h3v10h-3" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg></button>' +
      "</div></div></div>"
    );
  }

  function render() {
    const chat = current();
    el.title.textContent = chat ? chat.title : t("chat.new");

    if (!chat || !chat.messages.length) {
      el.thread.innerHTML = emptyState();
    } else {
      let html = '<div class="thread-inner">';
      chat.messages.forEach(function (m, i) {
        html += messageHtml(m, i);
      });
      html += "</div>";
      el.thread.innerHTML = html;
      scrollDown();
    }
    renderHistory();
  }

  /* ---------- sending ---------- */
  function ask(text, forcedTopic) {
    text = (text || "").trim();
    if (!text || busy) return;
    stopSpeech();

    if (!getSelectedLanguage()) {
      sessionStorage.setItem("sawvialPending", text);
      window.location.href = "language.html?redirect=ask.html";
      return;
    }

    const chat = ensureChat(text);
    const history = chat.messages.slice(-24).map(function (message) {
      return {
        role: message.role === "bot" ? "assistant" : "user",
        content: message.text,
      };
    });
    chat.messages.push({ role: "user", text: text });
    save();
    render();

    el.input.value = "";
    autosize();
    updateSend();

    respond(text, forcedTopic || detectTopic(text), history);
  }

  /* Calls the SAWVIAL API (api.py). No canned fallback: if the server is
     unreachable we say so instead of showing a made-up answer. */
  function respond(question, topic, history) {
    busy = true;
    activeRequestId = makeRequestId();
    const requestId = activeRequestId;
    updateSend();

    const code = getSelectedLanguage() || "en";
    const chatRef = current();

    // typing indicator
    const inner = el.thread.querySelector(".thread-inner");
    const holder = document.createElement("div");
    holder.className = "msg bot";
    holder.innerHTML =
      botAvatar() +
      '<div class="body"><div class="meta">SAWVIAL</div>' +
      '<div class="dots"><i></i><i></i><i></i></div><div class="stage" role="status" aria-live="polite"></div></div>';
    activeHolder = holder;
    const stageEl = holder.querySelector(".stage");
    const onStage = function (ev) {
      if (requestId !== activeRequestId) return;
      const key = STAGE_KEYS[ev.stage];
      if (key) stageEl.textContent = t(key);
    };
    inner.appendChild(holder);
    scrollDown();

    const call =
      typeof window.sawvialAsk === "function"
        ? window.sawvialAsk(question, code, history, requestId, onStage, getSelectedCrop())
        : Promise.reject(new Error("js/sawvial-api.js is not loaded"));

    call.then(function (res) {
      if (requestId !== activeRequestId) return;
      const answer = ((res && res.answer) || "").trim();
      if (!answer) throw new Error("empty answer");
      const hasCitedSources = (res.sources || []).some(function (source) { return source.cited; });
      const sources = res.grounded || hasCitedSources ? pickSources(res.sources) : [];
      // text_language = language the answer text is REALLY written in (English if translation was unavailable)
      const answerLang = res.text_language || code;
      const notes = ((res.grounding && res.grounding.notes) || []).slice();
      (res.warnings || []).forEach(function (w) { if (BANNER_KEYS[w] && notes.indexOf(w) < 0) notes.push(w); });
      const diffs = ((res.research && res.research.comparison && res.research.comparison.differences) || []).slice(0, 3);

      const meta = topicLabels[topic] || topicLabels.crop;
      holder.querySelector(".meta").innerHTML =
        'SAWVIAL <span class="tag">' + meta.icon + " " + t("topic." + (topicLabels[topic] ? topic : "crop")) + "</span>";
      const textEl = document.createElement("div");
      textEl.className = "text";
      textEl.lang = answerLang;
      holder.querySelector(".dots").replaceWith(textEl);
      stageEl.remove();
      textEl.insertAdjacentHTML("beforebegin", bannerHtml(notes));

      typeOut(textEl, answer, function (displayedText) {
        if (chatRef && displayedText.trim()) {
          chatRef.messages.push({ role: "bot", text: displayedText, topic: topic, sources: sources,
                                  lang: answerLang, notes: notes, differences: diffs });
        }
        save();
        busy = false;
        activeRequestId = null;
        activeHolder = null;
        activeTypewriterStop = null;
        updateSend();
        if (chatRef && chatRef.id === activeId) render();
        else renderHistory();
      });
    }).catch(function (err) {
      if (requestId !== activeRequestId) return;
      activeRequestId = null;
      activeHolder = null;
      console.error("SAWVIAL API error:", err);
      const key = err && err.status === 429 ? "chat.errorBusy"
        : err && err.status === 503 ? "chat.errorStarting" : "chat.error";
      const textEl = document.createElement("div");
      textEl.className = "text";
      textEl.textContent = t(key);
      const retry = document.createElement("div");
      retry.className = "retry-row";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "act retry";
      btn.textContent = t("chat.retry");
      btn.addEventListener("click", function () {
        if (busy) return;
        holder.remove();
        respond(question, topic, history);      // same question + history, no duplicate user bubble
      });
      retry.appendChild(btn);
      const dots = holder.querySelector(".dots");
      if (dots) dots.replaceWith(textEl);
      stageEl.remove();
      textEl.after(retry);
      busy = false;
      updateSend();
      scrollDown();
    });
  }

  function typeOut(node, text, done) {
    // While animating, show plain text via textContent (never innerHTML of the raw, not-yet-fully
    // -seen model output) - safe by construction, no markup rendered yet. Once typing finishes (or
    // is stopped early), the accumulated text is rendered through renderMarkdown(), which escapes
    // everything that isn't recognised Markdown before turning it into HTML, so headings/bold/
    // lists/links/code render correctly without ever trusting raw LLM text as HTML.
    const words = text.split(" ");
    let i = 0;
    node.innerHTML = '<span class="caret"></span>';
    function finish(finalText) {
      node.innerHTML = renderMarkdown(finalText);
      done(finalText);
    }
    function stop() {
      clearInterval(timer);
      activeTypewriterStop = null;
      finish(words.slice(0, i).join(" "));
    }
    activeTypewriterStop = stop;
    const timer = setInterval(function () {
      i += 2;
      node.textContent = words.slice(0, i).join(" ");
      if (i < words.length) {
        node.insertAdjacentHTML("beforeend", ' <span class="caret"></span>');
      }
      scrollDown();
      if (i >= words.length) {
        clearInterval(timer);
        activeTypewriterStop = null;
        finish(text);
      }
    }, 45);
  }

  function makeRequestId() {
    return window.crypto && typeof window.crypto.randomUUID === "function"
      ? window.crypto.randomUUID()
      : "ask-" + Date.now().toString(36) + Math.random().toString(36).slice(2);
  }

  function stopGeneration() {
    if (!busy) return;
    const requestId = activeRequestId;
    activeRequestId = null;
    busy = false;
    updateSend();
    if (requestId && typeof window.sawvialCancel === "function") {
      window.sawvialCancel(requestId).catch(function (err) {
        console.error("Could not cancel SAWVIAL generation:", err);
      });
    }
    if (activeTypewriterStop) {
      activeTypewriterStop();
    } else if (activeHolder) {
      activeHolder.remove();
    }
    activeHolder = null;
    activeTypewriterStop = null;
    scrollDown();
  }

  /* ---------- speech in ----------
     Recognition uses the browser's Web Speech API (Chrome/Edge send audio to the browser vendor's
     online service; there is no local speech-to-text). If it fails we show why and keep the text box
     ready. We NEVER submit a substitute question. */
  function micProblem(key) {
    stopListening();
    toast(t(key));
    el.input.focus();
  }

  function startListening() {
    if (busy) return;
    const code = getSelectedLanguage();
    if (!code) {
      window.location.href = "language.html?redirect=ask.html";
      return;
    }
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      micProblem("chat.micUnsupported");
      return;
    }
    el.composer.classList.add("recording");
    el.mic.classList.add("rec");
    el.recLabel.textContent = t("chat.listening");

    try {
      recognition = new SR();
      recognition.lang = SPEECH_LOCALE[code] || "en-IN";
      recognition.interimResults = true;
      recognition.continuous = false;
    } catch (e) {
      recognition = null;
      micProblem("chat.micError");
      return;
    }
    let finalText = "";
    let failed = false;
    recognition.onresult = function (ev) {
      let interim = "";
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        if (ev.results[i].isFinal) finalText += ev.results[i][0].transcript;
        else interim += ev.results[i][0].transcript;
      }
      el.recLabel.textContent = (finalText + interim) || t("chat.listening");
    };
    recognition.onerror = function (ev) {
      failed = true;
      const e = ev && ev.error;
      micProblem(e === "not-allowed" || e === "service-not-allowed" ? "chat.micDenied"
        : e === "no-speech" ? "chat.micNoSpeech"
        : e === "network" ? "chat.micNetwork"
        : e === "language-not-supported" ? "chat.micLang" : "chat.micError");
    };
    recognition.onend = function () {
      const text = finalText.trim();
      stopListening();
      if (failed) return;
      if (text) ask(text);                       // same pipeline as typed questions
      else micProblem("chat.micNoSpeech");
    };
    try {
      recognition.start();
    } catch (e) {
      recognition = null;
      micProblem("chat.micError");
    }
  }

  function stopListening() {
    el.composer.classList.remove("recording");
    el.mic.classList.remove("rec");
    el.recLabel.textContent = t("chat.listening");
    if (recognition) {
      try { recognition.onend = null; recognition.stop(); } catch (e) {}
      recognition = null;
    }
  }

  /* ---------- speech out ---------- */
  function matchingSpeechVoice(code) {
    const targetLocale = SPEECH_LOCALE[code] || SPEECH_LOCALE.en;
    const targetLanguage = targetLocale.split("-")[0].toLowerCase();
    const voices = window.speechSynthesis.getVoices()
      .filter(function (voice) {
        return voice.lang && voice.lang.replace(/_/g, "-").toLowerCase().split("-")[0] === targetLanguage;
      })
      .map(function (voice) {
        const locale = voice.lang.replace(/_/g, "-").toLowerCase();
        let score = locale === targetLocale.toLowerCase() ? 100 : 50;
        if (/\bnatural\b/i.test(voice.name)) score += 10;
        if (voice.localService) score += 1;
        return { voice: voice, score: score };
      })
      .sort(function (a, b) { return b.score - a.score; });
    return voices.length ? voices[0].voice : null;
  }

  function resolveSpeechVoice(code) {
    const current = matchingSpeechVoice(code);
    if (current) return Promise.resolve(current);

    return new Promise(function (resolve) {
      let settled = false;
      function finish() {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        window.speechSynthesis.removeEventListener("voiceschanged", onVoicesChanged);
        resolve(matchingSpeechVoice(code));
      }
      function onVoicesChanged() {
        if (matchingSpeechVoice(code)) finish();
      }
      const timer = setTimeout(finish, 1200);
      window.speechSynthesis.addEventListener("voiceschanged", onVoicesChanged);
    });
  }

  function speak(text, btn, msgLang) {
    if (activeSpeech && activeSpeech.button === btn) {
      stopSpeech();
      return;
    }
    stopSpeech();
    // speak in the language the answer is actually written in (it may be English if translation failed)
    const code = speechLanguageFor(text, msgLang || getSelectedLanguage() || "en");
    const local = ((window.SAWVIAL_CAPS && window.SAWVIAL_CAPS.speech_local) || []).indexOf(code) !== -1;
    if (local && window.sawvialSpeak) {
      speakWithLocalVoice(text, code, btn);
      return;
    }
    speakWithBrowser(text, btn, code);
  }

  function speakWithBrowser(text, btn, code) {
    if (!("speechSynthesis" in window)) {
      toast(t("chat.noAudio"));
      return;
    }
    const u = new SpeechSynthesisUtterance(text);
    u.lang = SPEECH_LOCALE[code] || "en-IN";
    u.rate = 0.95;
    btn.classList.add("on");
    const label = btn.querySelector("[data-speak-label]");
    if (label) label.textContent = t("chat.stopListening");
    activeSpeech = { utterance: u, button: btn };
    u.onend = u.onerror = function () {
      if (activeSpeech && activeSpeech.utterance === u) stopSpeech();
    };
    resolveSpeechVoice(code).then(function (voice) {
      if (!activeSpeech || activeSpeech.utterance !== u) return;
      if (!voice) {
        stopSpeech();
        toast(t("chat.noLanguageVoice").replace("{language}", SPEECH_LANGUAGE_NAME[code] || "English"));
        return;
      }
      u.voice = voice;
      if (code !== "en") toast(t("chat.browserVoice"));
      window.speechSynthesis.speak(u);
    }).catch(function (err) {
      if (activeSpeech && activeSpeech.utterance === u) stopSpeech();
      console.error("Could not select a speech voice:", err);
    });
  }

  function speakWithLocalVoice(text, code, btn) {
    const requestId = "speech-" + Date.now() + Math.random().toString(36).slice(2);
    const controller = new AbortController();
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) {
      toast(t("chat.noAudio"));
      return;
    }
    let audioContext;
    try {
      audioContext = new AudioContextClass();
      audioContext.resume().catch(function (err) {
        console.error("Could not start audio playback:", err);
      });
    } catch (err) {
      console.error("Could not initialize audio playback:", err);
      toast(t("chat.noAudio"));
      return;
    }
    const status = document.createElement("span");
    status.className = "speech-status";
    status.setAttribute("role", "status");
    status.textContent = t("chat.generatingVoice");
    btn.parentElement.appendChild(status);
    const speech = {
      requestId: requestId,
      controller: controller,
      button: btn,
      status: status,
      audioContext: audioContext,
      nextAudioTime: audioContext.currentTime,
      pendingBytes: new Uint8Array(0),
      receivedAudio: false,
    };
    activeSpeech = speech;
    btn.classList.add("on");
    const label = btn.querySelector("[data-speak-label]");
    if (label) label.textContent = t("chat.stopListening");

    function playChunk(bytes, sampleRate) {
      const combined = new Uint8Array(speech.pendingBytes.length + bytes.length);
      combined.set(speech.pendingBytes);
      combined.set(bytes, speech.pendingBytes.length);
      const alignedLength = combined.length - (combined.length % 4);
      speech.pendingBytes = combined.slice(alignedLength);
      if (!alignedLength) return;

      const samples = new Float32Array(combined.slice(0, alignedLength).buffer);
      const buffer = audioContext.createBuffer(1, samples.length, sampleRate);
      buffer.copyToChannel(samples, 0);
      const source = audioContext.createBufferSource();
      source.buffer = buffer;
      source.connect(audioContext.destination);
      const startAt = Math.max(speech.nextAudioTime, audioContext.currentTime + 0.04);
      source.start(startAt);
      speech.nextAudioTime = startAt + buffer.duration;
      speech.receivedAudio = true;
      speech.status.textContent = t("chat.audioPlaying");
    }

    window.sawvialSpeak(text, code, requestId, controller.signal, playChunk).then(function () {
      speech.controller = null;
      if (activeSpeech !== speech) return;
      if (speech.pendingBytes.length || !speech.receivedAudio) {
        throw new Error("Speech stream ended with incomplete audio");
      }
      speechAudio = speech;
      const playbackDelay = Math.max(0, (speech.nextAudioTime - audioContext.currentTime) * 1000);
      setTimeout(function () {
        if (speechAudio === speech) {
          status.textContent = t("chat.audioReady");
        }
        if (activeSpeech === speech) {
          activeSpeech = null;
          btn.classList.remove("on");
          if (label) label.textContent = t("chat.listen");
        }
      }, playbackDelay);
    }).catch(function (err) {
      if (activeSpeech !== speech || err.name === "AbortError") return;
      stopSpeech();
      console.error("Could not synthesize speech locally:", err);
      speakWithBrowser(text, btn, code);        // local voice failed -> try the browser voice
    });
  }

  function stopSpeech() {
    const speech = activeSpeech || speechAudio;
    activeSpeech = null;
    speechAudio = null;
    if (speech && speech.controller) {
      speech.controller.abort();
      if (window.sawvialCancel) {
        window.sawvialCancel(speech.requestId).catch(function (err) {
          console.error("Could not cancel speech generation:", err);
        });
      }
    }
    if (speech && speech.audioContext) {
      speech.audioContext.close().catch(function (err) {
        console.error("Could not close speech playback:", err);
      });
    }
    if (speech && speech.status) speech.status.remove();
    if (speech && speech.button) {
      speech.button.classList.remove("on");
      const label = speech.button.querySelector("[data-speak-label]");
      if (label) label.textContent = t("chat.listen");
    }
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  }

  /* ---------- composer plumbing ---------- */
  function autosize() {
    el.input.style.height = "auto";
    el.input.style.height = Math.min(el.input.scrollHeight, 168) + "px";
  }

  function updateSend() {
    if (busy) {
      el.send.disabled = false;
      el.send.setAttribute("aria-label", t("chat.stop"));
      el.send.title = t("chat.stop");
      el.send.innerHTML = '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="6.5" y="6.5" width="11" height="11" rx="2" fill="currentColor"/></svg>';
      el.send.classList.add("stop-generating");
      return;
    }
    el.send.disabled = !el.input.value.trim();
    el.send.setAttribute("aria-label", t("chat.send"));
    el.send.title = t("chat.send");
    el.send.innerHTML = '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 19V5M6 11l6-6 6 6" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    el.send.classList.remove("stop-generating");
  }

  /* ---------- events ---------- */
  el.menuBtn.addEventListener("click", openSidebar);
  el.scrim.addEventListener("click", closeSidebar);
  if (el.closeSide) el.closeSide.addEventListener("click", closeSidebar);
  el.newChat.addEventListener("click", newChat);
  el.search.addEventListener("input", renderHistory);

  el.history.addEventListener("click", function (ev) {
    const del = ev.target.closest("[data-del]");
    if (del) {
      ev.stopPropagation();
      const id = del.getAttribute("data-del");
      chats = chats.filter(function (c) { return c.id !== id; });
      if (activeId === id) activeId = null;
      save();
      render();
      return;
    }
    const open = ev.target.closest("[data-open]");
    if (open) {
      stopSpeech();
      activeId = open.getAttribute("data-open");
      const chat = current();
      if (chat && typeof chat.crop === "string") setSelectedCrop(chat.crop);
      save();
      render();
      closeSidebar();
    }
  });

  el.thread.addEventListener("click", function (ev) {
    const sug = ev.target.closest("[data-ask]");
    if (sug) {
      ask(sug.getAttribute("data-ask"), sug.getAttribute("data-topic"));
      return;
    }
    const speakBtn = ev.target.closest("[data-speak]");
    if (speakBtn) {
      const chat = current();
      const m = chat && chat.messages[+speakBtn.getAttribute("data-speak")];
      if (m) speak(m.text, speakBtn, m.lang);
      return;
    }
    const copyBtn = ev.target.closest("[data-copy]");
    if (copyBtn) {
      const chat = current();
      const m = chat && chat.messages[+copyBtn.getAttribute("data-copy")];
      if (m && navigator.clipboard) {
        navigator.clipboard.writeText(m.text).then(function () {
          toast(t("chat.copied"));
        });
      }
      return;
    }
    const rate = ev.target.closest("[data-rate]");
    if (rate) {
      rate.parentElement.querySelectorAll("[data-rate]").forEach(function (b) {
        b.classList.remove("on");
      });
      rate.classList.add("on");
      toast(t("chat.thanks"));
    }
  });

  el.input.addEventListener("input", function () {
    autosize();
    updateSend();
  });

  el.input.addEventListener("keydown", function (ev) {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      ask(el.input.value);
    }
  });

  el.send.addEventListener("click", function () {
    if (busy) stopGeneration();
    else ask(el.input.value);
  });

  el.mic.addEventListener("click", function () {
    if (el.composer.classList.contains("recording")) {
      if (recognition) { try { recognition.stop(); } catch (e) { stopListening(); } }
      else stopListening();
    } else {
      startListening();
    }
  });
  document.addEventListener("visibilitychange", function () {
    if (document.hidden) stopSpeech();
  });

  /* ---------- boot ---------- */
  load();
  if (typeof applyI18n === "function") applyI18n();
  render();

  // Vegetable deep link from the home page (ask.html?crop=tomato) takes priority over a
  // previously-remembered choice; with no ?crop= at all, keep whatever was selected before.
  const cropParam = new URLSearchParams(window.location.search).get("crop");
  switchCrop(cropParam !== null ? cropParam : getSelectedCrop());

  // Topic deep link from the landing page (ask.html?topic=water)
  const topicParam = new URLSearchParams(window.location.search).get("topic");
  const pending = sessionStorage.getItem("sawvialPending");
  if (pending) {
    sessionStorage.removeItem("sawvialPending");
    setTimeout(function () { ask(pending); }, 200);
  } else if (topicParam && demoSampleQuestions[topicParam] && getSelectedLanguage()) {
    const code = getSelectedLanguage();
    el.input.value = demoSampleQuestions[topicParam][code] || demoSampleQuestions[topicParam].en;
    autosize();
    updateSend();
    el.input.focus();
  }

  updateSend();
})();
