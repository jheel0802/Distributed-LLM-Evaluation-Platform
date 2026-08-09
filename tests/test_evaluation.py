from dataclasses import dataclass

import pytest

from app.evaluation import aggregate, detect_regression, extract_gsm8k_answer, score_response


@dataclass
class Result:
    metrics: dict
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


def test_gsm8k_answer_extraction():
    assert extract_gsm8k_answer("work... #### 1,024") == "1024"
    assert score_response("The answer is 42", "steps #### 42", "gsm8k")["exact_match"] == 1


def test_exact_match_is_normalized():
    assert score_response("Paris!", "paris", "inline")["exact_match"] == 1


def test_aggregate_metrics():
    metrics = aggregate([
        Result({"exact_match": 1.0}, 100, 10, 2),
        Result({"exact_match": 0.0}, 200, 12, 3),
    ])
    assert metrics == {
        "exact_match": 0.5,
        "count": 2,
        "avg_latency_ms": 150,
        "total_prompt_tokens": 22,
        "total_completion_tokens": 5,
    }


def test_detects_quality_regression():
    report = detect_regression(
        {"exact_match": 0.75, "avg_latency_ms": 120},
        {"exact_match": 0.8, "avg_latency_ms": 100},
        threshold=0.02,
    )
    assert report["regressed"] is True
    assert report["latency_relative_delta"] == pytest.approx(0.2)
