from types import SimpleNamespace

import evaluate_rag
from evaluate_llm import answerability_metrics


def test_answerability_metrics_build_confusion_matrix_and_scores():
    rows = [
        {"type": "unsupported", "grounded": False},
        {"type": "out_of_scope", "grounded": True},
        {"type": "crop", "grounded": False},
        {"type": "heldout", "grounded": True},
        {"type": "heldout", "error": "server timeout"},
        {"type": "multilingual", "grounded": True},
    ]

    report = answerability_metrics(rows)

    assert report["definition"]["matrix"] == [[1, 1], [1, 1]]
    assert report["counts"] == {
        "true_negative": 1,
        "false_positive": 1,
        "false_negative": 1,
        "true_positive": 1,
        "evaluated": 4,
        "api_errors_excluded": 1,
        "other_case_types_excluded": 1,
    }
    assert report["metrics"]["accuracy"] == 0.5
    assert report["metrics"]["precision"] == 0.5
    assert report["metrics"]["recall_sensitivity"] == 0.5
    assert report["metrics"]["specificity"] == 0.5
    assert report["metrics"]["f1_answerable"] == 0.5
    assert report["metrics"]["matthews_correlation_coefficient"] == 0.0


def test_answerability_metrics_handles_missing_class_without_division_errors():
    report = answerability_metrics([
        {"type": "crop", "grounded": True},
        {"type": "general", "grounded": False},
    ])

    assert report["definition"]["matrix"] == [[0, 0], [1, 1]]
    assert report["metrics"]["accuracy"] == 0.5
    assert report["metrics"]["precision"] == 1.0
    assert report["metrics"]["specificity"] is None
    assert report["metrics"]["balanced_accuracy"] is None
    assert report["metrics"]["matthews_correlation_coefficient"] is None


def test_api_evaluator_reports_start_and_completion_progress(monkeypatch):
    class HealthResponse:
        def read(self):
            return b'{"translator": true}'

    monkeypatch.setattr(evaluate_rag, "urlopen", lambda *args, **kwargs: HealthResponse())
    payloads = []
    def call_api(_url, payload, _timeout):
        payloads.append(payload)
        return {
            "grounded": True,
            "grounding": {"status": "supported", "claims": 1, "supported_claims": 1,
                          "invalid_citations": ["ZZZ_000001"],
                          "claim_checks": [{"claim": "claim", "supported": True}]},
            "evidence_origin": "local",
            "sources": [{"id": "SWM_000001", "ids": ["SWM_000001"], "cited": True}],
        }, 12.0
    monkeypatch.setattr(evaluate_rag, "call_api", call_api)
    events = []
    args = SimpleNamespace(
        api="http://localhost:8000", top_k=5, api_limit=1,
        multilingual=False, timeout=30,
    )

    report = evaluate_rag.eval_api(
        args, [], [
            {"id": "test-case", "type": "crop", "question": "soil for tomato"},
            {"id": "unsupported-test", "type": "unsupported", "question": "coconut fertilizer"},
        ],
        progress=lambda *event: events.append(event),
    )

    assert [event[0] for event in events] == ["started", "completed", "started", "completed"]
    assert events[-1][-1]["grounded"] is True
    assert report["n_requests"] == 2
    assert [payload["research"] for payload in payloads] == ["auto", "never"]
    assert report["rows"][1]["research_mode"] == "never"
    assert report["rows"][0]["question"] == "soil for tomato"
    assert report["rows"][0]["invalid_citation_ids"] == ["ZZZ_000001"]
    assert report["rows"][0]["retrieved_ids"] == ["SWM_000001"]
    assert report["rows"][0]["cited_ids"] == ["SWM_000001"]
