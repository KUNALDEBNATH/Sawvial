#!/usr/bin/env python3
"""Evaluate SAWVIAL's live LLM answer pipeline and answerability decisions.

Run the API in one terminal, then run this script in another:

    .\\.venv\\Scripts\\python.exe api.py
    .\\.venv\\Scripts\\python.exe evaluate_llm.py --api http://localhost:8000

The confusion matrix compares cases expected to be answerable (held-out QA,
supported crop/general questions) with cases expected to be refused (unsupported
crops and out-of-scope questions). The prediction is whether the API returned an
answer that passed SAWVIAL's grounding checks.

This evaluates answerability/abstention, retrieval, citations, grounding, and
latency. It does NOT claim semantic correctness of every generated answer:
that requires human-annotated reference answers and domain-expert review.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import evaluate_rag  # noqa: E402
from sawvial import settings  # noqa: E402


ANSWERABLE_TYPES = {"heldout", "crop", "general"}
UNANSWERABLE_TYPES = {"unsupported", "out_of_scope"}


def _ratio(numerator: float, denominator: float):
    return round(numerator / denominator, 4) if denominator else None


def answerability_metrics(rows: list[dict]) -> dict:
    """Measure grounded-answer vs expected-answerability outcomes.

    Matrix layout is [[TN, FP], [FN, TP]], where rows are actual labels
    (unanswerable, answerable) and columns are predicted labels in that order.
    API errors and unrelated case types are excluded and reported separately.
    """
    counts = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    n_errors = 0
    n_ignored = 0
    for row in rows:
        if row.get("error"):
            n_errors += 1
            continue
        case_type = row.get("type")
        if case_type not in ANSWERABLE_TYPES | UNANSWERABLE_TYPES:
            n_ignored += 1
            continue
        actual = case_type in ANSWERABLE_TYPES
        predicted = bool(row.get("grounded"))
        key = ("tp" if actual else "fp") if predicted else ("fn" if actual else "tn")
        counts[key] += 1

    tn, fp, fn, tp = (counts[k] for k in ("tn", "fp", "fn", "tp"))
    total = tn + fp + fn + tp
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    npv = _ratio(tn, tn + fn)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    negative_f1 = _ratio(2 * tn, 2 * tn + fp + fn)
    actual_positive = tp + fn
    actual_negative = tn + fp
    macro_f1 = (
        round((f1 + negative_f1) / 2, 4)
        if f1 is not None and negative_f1 is not None else None
    )
    weighted_f1 = (
        round((f1 * actual_positive + negative_f1 * actual_negative) / total, 4)
        if total and f1 is not None and negative_f1 is not None else None
    )
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = round((tp * tn - fp * fn) / denominator, 4) if denominator else None

    return {
        "definition": {
            "positive": "case expected answerable and API returned a grounded answer",
            "negative": "unsupported/out-of-scope case expected to be refused",
            "prediction": "API response field grounded is true",
            "matrix_labels": ["unanswerable", "answerable"],
            "matrix_layout": "rows=actual, columns=predicted",
            "matrix": [[tn, fp], [fn, tp]],
        },
        "counts": {
            "true_negative": tn, "false_positive": fp,
            "false_negative": fn, "true_positive": tp,
            "evaluated": total, "api_errors_excluded": n_errors,
            "other_case_types_excluded": n_ignored,
        },
        "metrics": {
            "accuracy": _ratio(tp + tn, total),
            "error_rate": _ratio(fp + fn, total),
            "precision": precision,
            "recall_sensitivity": recall,
            "specificity": specificity,
            "negative_predictive_value": npv,
            "f1_answerable": f1,
            "f1_unanswerable": negative_f1,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "balanced_accuracy": (
                round((recall + specificity) / 2, 4)
                if recall is not None and specificity is not None else None
            ),
            "false_positive_rate": _ratio(fp, fp + tn),
            "false_negative_rate": _ratio(fn, fn + tp),
            "matthews_correlation_coefficient": mcc,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--api", required=True, help="Base URL of a running SAWVIAL API")
    parser.add_argument("--dataset_dir", default=str(settings.DATASET_DIR))
    parser.add_argument("--index_dir", default=str(settings.INDEX_DIR))
    parser.add_argument("--limit", type=int, default=300, help="Maximum held-out cases to prepare")
    parser.add_argument("--api_limit", type=int, default=20, help="Held-out cases sent to the LLM")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_pct", type=int, default=5,
                        help="Must match prepare_sft_data.py --val_pct")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--multilingual", action="store_true")
    parser.add_argument("--out_dir", default=str(ROOT / "eval_results"))
    args = parser.parse_args()
    if args.limit < 1 or args.api_limit < 1 or args.top_k < 1 or args.timeout < 1:
        parser.error("--limit, --api_limit, --top_k, and --timeout must be positive")
    if not 1 <= args.val_pct <= 99:
        parser.error("--val_pct must be between 1 and 99")

    cases, pool = evaluate_rag.heldout_cases(
        Path(args.dataset_dir), args.limit, args.seed, args.val_pct
    )
    curated = list(evaluate_rag.load_jsonl(ROOT / "tests" / "eval_cases.jsonl"))
    print(
        f"Checking API, then evaluating up to {min(len(cases), args.api_limit) + len(curated)} cases "
        "(each case calls the model).",
        flush=True,
    )
    progress_rows = []

    def show_progress(event, index, total, case, row):
        if event == "started":
            print(f"[{index}/{total}] Running {case['case_id']} ({case['type']}) ...", flush=True)
            return
        progress_rows.append(row)
        error = row.get("error")
        status = f"ERROR: {error}" if error else f"grounded={row.get('grounded', False)}"
        matrix = answerability_metrics(progress_rows)["definition"]["matrix"]
        print(
            f"[{index}/{total}] {case['case_id']} complete: {status} | "
            f"current matrix [[TN={matrix[0][0]}, FP={matrix[0][1]}], "
            f"[FN={matrix[1][0]}, TP={matrix[1][1]}]]",
            flush=True,
        )

    try:
        pipeline_results = evaluate_rag.eval_api(args, cases, curated, progress=show_progress)
    except (URLError, OSError) as exc:
        sys.exit(f"Could not reach the API at {args.api}: {exc}\nStart it first: python api.py")

    warnings = [
        "The confusion matrix measures grounded-answer vs expected-answerability behavior, not semantic answer correctness.",
        "Curated unsupported-crop cases are evaluated with online research disabled so labels measure local-corpus answerability; online-assisted results are reported separately.",
        "Use evaluate_rag.py retrieval-only results for ranking metrics; API source lists are not raw ranked retrieval.",
        "Reference cases are automatic dataset QA plus a small curated set; expert review is needed for scientific claims.",
    ]
    if len(cases[:args.api_limit]) < 30:
        warnings.append(
            f"Only {len(cases[:args.api_limit])} held-out cases were sent to the LLM; results are indicative."
        )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "api": args.api,
        "split": {
            "val_pct": args.val_pct,
            **pool,
            "note": "held-out documents are excluded from SFT training when the same val_pct was used",
        },
        "warnings": warnings,
        "answerability_confusion_and_metrics": answerability_metrics(pipeline_results["rows"]),
        "pipeline_metrics": {
            key: value for key, value in pipeline_results.items() if key != "rows"
        },
        "cases": pipeline_results["rows"],
    }

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"llm-metrics-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    output_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    answerability = report["answerability_confusion_and_metrics"]
    print("Confusion matrix (rows=actual, columns=predicted)")
    print("                    Predicted no   Predicted yes")
    matrix = answerability["definition"]["matrix"]
    print(f"Actual no           {matrix[0][0]:>12}   {matrix[0][1]:>13}")
    print(f"Actual yes          {matrix[1][0]:>12}   {matrix[1][1]:>13}")
    print("\nAnswerability metrics:")
    print(json.dumps(answerability["metrics"], indent=2))
    print("\nOther pipeline metrics:")
    print(json.dumps(report["pipeline_metrics"], indent=2, ensure_ascii=False))
    for warning in warnings:
        print("WARNING:", warning)
    print(f"\nFull report: {output_file}")


if __name__ == "__main__":
    main()
