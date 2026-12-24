# Maintenance (none of this is needed to run SAWVIAL)

All commands run from the project folder with `.\.venv\Scripts\python.exe` (works in Command Prompt and PowerShell).

## Add a PDF to the knowledge base
```
.\.venv\Scripts\python.exe build_dataset.py --add_pdf "C:\path\paper.pdf" --build-index
```
Scanned PDFs report `no_text`; install Tesseract and add `--ocr --ocr_language eng` to read them.

## Rebuild and audit the research dataset
```
.\.venv\Scripts\python.exe build_dataset.py --input_dir .\papers --output_dir .\dataset --rebuild
.\.venv\Scripts\python.exe build_dataset.py --output_dir .\dataset --validate
.\.venv\Scripts\python.exe build_dataset.py --output_dir .\dataset --stats
.\.venv\Scripts\python.exe build_dataset.py --output_dir .\dataset --index_dir .\index --skip-build --build-index --dense
```
A rebuild is generated in a sibling temporary directory. It replaces the existing dataset only
after metadata and referential-integrity checks pass; the prior dataset is retained in a
timestamped `dataset.backup-*` directory. Exact PDF duplicates are detected by SHA-256. Metadata
and semantic duplicate candidates are reported for review and are not automatically removed
unless the source bytes or the same document's exact evidence match.
Re-running `--validate` refreshes the after-counts while preserving the original before snapshot.

QA answers are extractive evidence sentences. Unsupported or unrelated pairs go to
`dataset/qa_rejected.jsonl`; accepted pairs carry a stable QA ID, document and knowledge-unit IDs,
source metadata, and a page/section/evidence-hash reference. Review the generated
`dataset_quality_report.json`, `duplicate_*_report.json`, `metadata_validation_report.json`,
`qa_validation_report.json`, and `dataset_integrity_report.json` before relying on the corpus.
QA checks reject cut-off sentences, result questions without an explicit reported finding, and
generic crop labels such as "fruits" or "vegetables". These automated checks improve traceability
but do not replace scientific review by a domain expert.
`--dense` builds the optional local sentence-transformer FAISS component when its model is
available; without it, `--build-index` builds the lexical and graph indexes only.

## Review and publish online research
The chat stores what it reads in `research_store/` as `pending_review`. To make records permanent knowledge, a person must verify them:
```
.\.venv\Scripts\python.exe research_cli.py list --status pending_review
.\.venv\Scripts\python.exe research_cli.py show SWR_000001
.\.venv\Scripts\python.exe research_cli.py verify SWR_000001 --reviewer "Your Name"
.\.venv\Scripts\python.exe research_cli.py reject SWR_000002 --reviewer "Your Name" --note "wrong crop"
.\.venv\Scripts\python.exe research_cli.py publish
```
`publish` is a transaction: dataset snapshot -> merge -> index rebuild -> only then records are marked published. On failure the dataset is restored,
the previous index is kept and the records stay `verified`/unpublished. `research_cli.py search "<question>"` runs the same research as the chat and prints a report.

## Tests and evaluation
```
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe evaluate_rag.py                              # retrieval on held-out documents (no LLM)
.\.venv\Scripts\python.exe evaluate_rag.py --api http://localhost:8000   # end to end, server must be running
.\.venv\Scripts\python.exe evaluate_llm.py --api http://localhost:8000   # LLM pipeline + answerability confusion matrix
```

`evaluate_llm.py` writes a timestamped JSON report to `eval_results/` with the
confusion matrix, accuracy, precision, recall, specificity, F1, MCC, citation
and grounding measures, retrieval metrics, and latency. Start `api.py` in one
terminal before running it in another. The matrix evaluates whether expected-
answerable cases get a grounded answer and expected-unanswerable cases are
refused; it is not a semantic correctness score for generated agricultural
advice. Review answer quality with an agronomist.
The browser-behaviour tests need Node.js and `npm install jsdom`; they are skipped otherwise.

## Settings
Defaults are fine. `.env.example` lists every setting (copy to `.env` to change one). Notable: `SAWVIAL_ONLINE_RESEARCH=0` = local knowledge base only;
`SAWVIAL_SEARCH_PROVIDER=sites` searches only `SAWVIAL_RESEARCH_SOURCE_SITES` using each site's native search and robots.txt/sitemap when available; the default list is in `.env.example`. `auto` adds OpenAlex/Crossref and the broader official-site set, while `official`, `openalex`, `crossref`, and `none` remain available. Discovered documents must still pass safe fetching, trust, and evidence-relevance checks;
`SAWVIAL_RESEARCH_MIN_TRUST` = `official` | `reputable` | `any`; `SAWVIAL_DEVICE=auto|cpu` to allow CPU.

## Record statuses
`validated` (automatic checks, not human-reviewed) and `verified` (human-approved) can support answers; `pending_review` (online, awaiting a person) only supports
the current live answer; `needs_review`, `evidence_only`, `rejected` never do.

## Retraining the adapter (GPU)
```
.\.venv\Scripts\python.exe llm\prepare_sft_data.py
.\.venv\Scripts\python.exe -m pip install bitsandbytes
.\.venv\Scripts\python.exe llm\train_lora.py --4bit
```
Keep the default `--val_pct 5` in both scripts so the held-out evaluation split stays valid.
