# SAWVIAL

**Soil and Water Management Advisory** is a crop-aware, multilingual agricultural
research assistant. It combines a curated agricultural knowledge base, local
retrieval, optional scholarly research, and evidence-grounded answer generation.

## System architecture

The diagram below shows the implemented SAWVIAL workflows: online query
processing, offline knowledge construction, scholarly research review, and the
separate model lifecycle.

![SAWVIAL system architecture](docs/system-architecture.png)

The main runtime path is:

1. A farmer submits a text or voice question and selects a crop.
2. The backend detects language and resolves crop and question context.
3. Local retrieval combines TF-IDF and dense FAISS rankings with typed-graph
   candidate supplementation, then applies crop and question-aspect checks.
4. When local evidence is insufficient or research is requested, scholarly
   discovery can supply evidence for the current response. Newly collected
   records remain `pending_review` until human verification.
5. The Qwen2.5-1.5B-Instruct model and PEFT LoRA adapter synthesize an answer
   from selected evidence.
6. Grounding and citation checks validate the response; a controlled retry or
   evidence-based fallback is used when required.
7. The result is delivered as text and, when enabled, translated or spoken.

Research papers follow a separate offline pipeline: extraction and parsing,
preprocessing and chunking, knowledge-unit and QA generation, validation and
deduplication, then canonical dataset and index construction. Human-reviewed
research can be published and re-indexed into the permanent knowledge base.

For the implementation mapping and editable diagram sources, see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Use Python 3.10 and run commands from the repository root.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python api.py --mock
```

The mock mode starts the API without loading the language model. For model-backed
inference, install `requirements-llm.txt`; install `requirements-dense.txt` for
optional dense retrieval. Speech dependencies are listed in
`requirements-speech.txt`. Model downloads and hardware requirements depend on
the selected runtime configuration.

## Knowledge-base operations

Add a research PDF and rebuild the index:

```powershell
python build_dataset.py --add_pdf "C:\path\paper.pdf" --build-index
```

Online research records are stored for review rather than automatically made
permanent. The review and publish workflow, record statuses, environment
settings, and other maintenance commands are documented in
[docs/MAINTENANCE.md](docs/MAINTENANCE.md).

## Evaluation and tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
python evaluate_rag.py
```

For end-to-end evaluation, start the API and use the `--api` option described
by `python evaluate_rag.py --help`. The LLM evaluation script is
`evaluate_llm.py`; its report includes answerability, grounding, citation,
retrieval, and latency measures.

## Repository map

- `api.py` — API and application entry point.
- `build_dataset.py` — corpus ingestion and index construction.
- `dataset/` and `index/` — canonical knowledge data and retrieval artifacts.
- `llm/` — model configuration, LoRA adapter, and training utilities.
- `research_store/` — online research records and review state.
- `sawvial/` — browser interface and application modules.
- `docs/` — architecture and maintenance documentation.
