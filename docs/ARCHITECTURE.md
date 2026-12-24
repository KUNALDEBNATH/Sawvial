# SAWVIAL system architecture

The architecture figure shows only the implemented SAWVIAL workflows. The
comparison of prior agricultural systems is presented separately in Related
Work.

![SAWVIAL system architecture](./system-architecture.svg)

The full-resolution raster used in the paper is
[system-architecture.png](./system-architecture.png). The editable diagram
sources are [system-architecture.svg](./system-architecture.svg) and
[system-architecture.mmd](./system-architecture.mmd).

## Workflow boundaries

- **Online query processing:** Typed text or browser Web Speech API transcripts
  are sent to FastAPI; raw speech is not sent to the API. Input language is
  detected from script and NLLB translates questions to English and answers
  back to the requested language. Query understanding, local retrieval,
  crop/aspect filtering, evidence sufficiency, grounded generation, and claim
  and citation checks form the answer path. Speech playback is on demand:
  local MMS-TTS is used when available, with browser speech synthesis as fallback.
- **Offline knowledge construction:** Research PDFs are parsed and
  preprocessed into provenance-bearing knowledge units. Validation assigns
  review states before canonical dataset and TF-IDF, FAISS, and typed-graph
  index construction.
- **Scholarly fallback and review:** OpenAlex, Crossref, and official-resource
  sitemap discovery can provide passages for the current request (online
  research is enabled by default). Official discovery uses robots-respecting
  native search for AGRIS, TNAU, and ICAR ePubs' Indian Farming journal, plus
  declared sitemaps for TNAU, ICAR, FAO/FAOSTAT, and Data.gov.in; fetched
  document text still has to pass trust, relevance, and evidence checks.
  Data.gov.in's key-backed structured data API is not ingested. Newly
  discovered records are staged separately as `pending_review`. A named
  reviewer verifies or rejects records through the research CLI before
  verified publication into the canonical dataset. Publication rebuilds the
  index; the running API loads it on startup or restart.
- **Model lifecycle:** The canonical dataset supplies evidence-context SFT
  examples; LoRA training and runtime model loading remain separate from
  corpus construction and query-time retrieval.

## Implementation mapping

- The repository-root `api.py` is the application entry point and imports
  runtime services from the active `sawvial/` package.
- `sawvial/pipeline.py` implements offline document processing and index
  construction.
- `sawvial/research/live.py`, `sawvial/research/store.py`, and
  `sawvial/research/workflow.py` implement discovery, pending-review storage,
  and verified publication.
- `llm/prepare_sft_data.py`, `llm/train_lora.py`, and `llm/rag_chat.py`
  implement SFT preparation, LoRA fine-tuning, and model loading/inference.
