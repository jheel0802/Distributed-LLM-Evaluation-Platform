from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.models import RunStatus


class ExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None


class ExperimentRead(ExperimentCreate):
    model_config = ConfigDict(from_attributes=True)
    id: str
    created_at: datetime


class RunCreate(BaseModel):
    provider: str
    model: str
    prompt_template: str = "{question}"
    prompt_version: str = "v1"
    dataset_name: str
    dataset_config: dict[str, Any] = Field(default_factory=dict)
    generation_config: dict[str, Any] = Field(default_factory=dict)
    baseline_run_id: str | None = None


class ResultRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    case_id: str
    input: dict[str, Any]
    expected_output: str | None
    prompt: str
    response: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    metrics: dict[str, Any]


class RunRead(RunCreate):
    model_config = ConfigDict(from_attributes=True)
    id: str
    experiment_id: str
    status: RunStatus
    aggregate_metrics: dict[str, Any]
    regression: dict[str, Any]
    error: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    queue_job_id: str | None
    total_cases: int
    completed_cases: int
    cancel_requested: bool
    dataset_fingerprint: str | None
    reproducibility: dict[str, Any]


class RunDetail(RunRead):
    results: list[ResultRead]
