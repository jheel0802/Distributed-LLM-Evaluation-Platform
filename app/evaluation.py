import math
import re
import json
import hashlib
from statistics import mean
from typing import Any


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def extract_gsm8k_answer(text: str) -> str:
    marker = re.findall(r"####\s*([-+]?\d[\d,.]*)", text)
    if marker:
        return marker[-1].replace(",", "")
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return numbers[-1] if numbers else normalize(text)


def score_response(response: str, expected: str | None, dataset_name: str) -> dict[str, float]:
    if expected is None:
        return {}
    if dataset_name in {"gsm8k", "openai/gsm8k"}:
        exact = float(extract_gsm8k_answer(response) == extract_gsm8k_answer(expected))
    else:
        exact = float(normalize(response) == normalize(expected))
    expected_tokens = set(normalize(expected).split())
    response_tokens = set(normalize(response).split())
    overlap = len(expected_tokens & response_tokens)
    precision = overlap / len(response_tokens) if response_tokens else 0.0
    recall = overlap / len(expected_tokens) if expected_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"exact_match": exact, "token_f1": f1}


def aggregate(results: list[Any]) -> dict[str, float | int]:
    if not results:
        return {"count": 0}
    metric_names = {name for result in results for name in result.metrics}
    metrics: dict[str, float | int] = {
        name: mean(result.metrics[name] for result in results if name in result.metrics)
        for name in metric_names
    }
    metrics.update(
        count=len(results),
        avg_latency_ms=mean(result.latency_ms for result in results),
        total_prompt_tokens=sum(result.prompt_tokens for result in results),
        total_completion_tokens=sum(result.completion_tokens for result in results),
    )
    return metrics


def detect_regression(
    current: dict[str, Any], baseline: dict[str, Any], threshold: float = 0.02
) -> dict[str, Any]:
    comparisons = {}
    regressed = False
    for metric in ("exact_match", "token_f1"):
        if metric not in current or metric not in baseline:
            continue
        delta = current[metric] - baseline[metric]
        comparisons[metric] = {"baseline": baseline[metric], "current": current[metric], "delta": delta}
        regressed = regressed or delta < -abs(threshold)
    latency_delta = None
    if baseline.get("avg_latency_ms"):
        latency_delta = current.get("avg_latency_ms", 0) / baseline["avg_latency_ms"] - 1
    return {
        "regressed": regressed,
        "threshold": threshold,
        "metrics": comparisons,
        "latency_relative_delta": latency_delta if latency_delta is None or math.isfinite(latency_delta) else None,
    }


def dataset_fingerprint(name: str, config: dict[str, Any]) -> str:
    payload = json.dumps({"name": name, "config": config}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def score_rag(response: str, expected: str | None, context: str) -> dict[str, float]:
    metrics = score_response(response, expected, "rag")
    context_tokens = set(normalize(context).split())
    response_tokens = set(normalize(response).split())
    expected_tokens = set(normalize(expected or "").split())
    metrics["faithfulness"] = (
        len(response_tokens & context_tokens) / len(response_tokens) if response_tokens else 0.0
    )
    metrics["context_recall"] = (
        len(expected_tokens & context_tokens) / len(expected_tokens) if expected_tokens else 0.0
    )
    return metrics
