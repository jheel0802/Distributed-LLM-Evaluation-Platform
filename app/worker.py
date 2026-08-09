from datetime import datetime
import platform
import re

import httpx
from sqlalchemy import select

from app.database import SessionLocal
from app.datasets import load_cases
from app.config import get_settings
from app.evaluation import aggregate, dataset_fingerprint, detect_regression, score_rag, score_response
from app.models import EvaluationResult, EvaluationRun, RunStatus
from app.providers import get_provider


def execute_run(run_id: str) -> None:
    with SessionLocal() as db:
        run = db.get(EvaluationRun, run_id)
        if run is None:
            raise ValueError(f"Run {run_id} does not exist")
        run.status = RunStatus.running
        run.started_at = datetime.utcnow()
        db.commit()
        try:
            provider = get_provider(run.provider)
            cases = load_cases(run.dataset_name, run.dataset_config)
            run.total_cases = len(cases)
            run.dataset_fingerprint = dataset_fingerprint(run.dataset_name, run.dataset_config)
            run.reproducibility = {
                "python": platform.python_version(),
                "provider": run.provider,
                "model": run.model,
                "prompt_version": run.prompt_version,
                "dataset_fingerprint": run.dataset_fingerprint,
                "seed": run.generation_config.get("seed", 0),
            }
            db.commit()
            for case in cases:
                db.refresh(run)
                if run.cancel_requested:
                    raise RuntimeError("Canceled by user")
                prompt = run.prompt_template.format(**case.inputs)
                completion = provider.complete(run.model, prompt, run.generation_config)
                if run.dataset_name in {"openai/openai_humaneval", "openai_humaneval"}:
                    metrics = score_humaneval(completion.text, case.metadata)
                elif "context" in case.inputs:
                    metrics = score_rag(
                        completion.text, case.expected, str(case.inputs.get("context", ""))
                    )
                else:
                    metrics = score_response(completion.text, case.expected, run.dataset_name)
                result = EvaluationResult(
                    run_id=run.id,
                    case_id=case.id,
                    input=case.inputs,
                    expected_output=case.expected,
                    prompt=prompt,
                    response=completion.text,
                    latency_ms=completion.latency_ms,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                    metrics=metrics,
                    metadata_={**case.metadata, "provider_trace": completion.raw or {}},
                )
                db.add(result)
                run.completed_cases += 1
                db.commit()
            results = list(
                db.scalars(select(EvaluationResult).where(EvaluationResult.run_id == run.id))
            )
            run.aggregate_metrics = aggregate(results)
            if run.baseline_run_id:
                baseline = db.get(EvaluationRun, run.baseline_run_id)
                if baseline and baseline.status == RunStatus.completed:
                    threshold = float(run.dataset_config.get("regression_threshold", 0.02))
                    run.regression = detect_regression(
                        run.aggregate_metrics, baseline.aggregate_metrics, threshold
                    )
            run.status = RunStatus.completed
            run.completed_at = datetime.utcnow()
            db.commit()
        except Exception as exc:
            db.rollback()
            run = db.get(EvaluationRun, run_id)
            if run:
                run.status = RunStatus.failed
                run.error = f"{type(exc).__name__}: {exc}"
                run.completed_at = datetime.utcnow()
                db.commit()
            raise


def score_humaneval(response: str, metadata: dict) -> dict[str, float]:
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", response, re.DOTALL | re.IGNORECASE)
    code = fenced[0] if fenced else response
    payload = {
        "code": code,
        "tests": metadata["test"],
        "entry_point": metadata["entry_point"],
        "timeout_seconds": 5,
    }
    try:
        result = httpx.post(
            f"{get_settings().sandbox_url.rstrip('/')}/execute", json=payload, timeout=10
        )
        result.raise_for_status()
        passed = bool(result.json().get("passed"))
        return {"pass_at_1": float(passed), "exact_match": float(passed)}
    except Exception:
        return {"pass_at_1": 0.0, "exact_match": 0.0}
