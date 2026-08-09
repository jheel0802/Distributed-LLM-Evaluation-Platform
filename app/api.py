from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database import Base, engine, get_db
from app.models import EvaluationRun, Experiment, RunStatus
from app.evaluation import dataset_fingerprint
from app.queue import cancel_job, enqueue_run
from app.providers import list_ollama_models
from app.schemas import ExperimentCreate, ExperimentRead, RunCreate, RunDetail, RunRead


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    yield


app = FastAPI(
    title="Distributed LLM Evaluation Platform",
    version="0.1.0",
    lifespan=lifespan,
)

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/providers/ollama/models")
def ollama_models() -> dict:
    try:
        return {"available": True, "models": list_ollama_models()}
    except Exception as exc:
        return {"available": False, "models": [], "error": str(exc)}


@app.post("/v1/experiments", response_model=ExperimentRead, status_code=status.HTTP_201_CREATED)
def create_experiment(payload: ExperimentCreate, db: Session = Depends(get_db)) -> Experiment:
    if db.scalar(select(Experiment).where(Experiment.name == payload.name)):
        raise HTTPException(409, "Experiment name already exists")
    experiment = Experiment(**payload.model_dump())
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    return experiment


@app.get("/v1/experiments", response_model=list[ExperimentRead])
def list_experiments(db: Session = Depends(get_db)) -> list[Experiment]:
    return list(db.scalars(select(Experiment).order_by(Experiment.created_at.desc())))


@app.post(
    "/v1/experiments/{experiment_id}/runs",
    response_model=RunRead,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_run(experiment_id: str, payload: RunCreate, db: Session = Depends(get_db)) -> EvaluationRun:
    if not db.get(Experiment, experiment_id):
        raise HTTPException(404, "Experiment not found")
    if payload.baseline_run_id and not db.get(EvaluationRun, payload.baseline_run_id):
        raise HTTPException(400, "Baseline run not found")
    run = EvaluationRun(experiment_id=experiment_id, **payload.model_dump())
    run.dataset_fingerprint = dataset_fingerprint(payload.dataset_name, payload.dataset_config)
    db.add(run)
    db.commit()
    db.refresh(run)
    try:
        run.queue_job_id = enqueue_run(run.id)
        db.commit()
    except Exception as exc:
        run.error = f"Queue unavailable: {exc}"
        db.commit()
        raise HTTPException(503, "Run created but queue is unavailable") from exc
    return run


@app.post("/v1/runs/{run_id}/retry", response_model=RunRead, status_code=status.HTTP_202_ACCEPTED)
def retry_run(run_id: str, db: Session = Depends(get_db)) -> EvaluationRun:
    original = db.get(EvaluationRun, run_id)
    if not original:
        raise HTTPException(404, "Run not found")
    run = EvaluationRun(
        experiment_id=original.experiment_id,
        provider=original.provider,
        model=original.model,
        prompt_template=original.prompt_template,
        prompt_version=original.prompt_version,
        dataset_name=original.dataset_name,
        dataset_config=original.dataset_config,
        generation_config=original.generation_config,
        baseline_run_id=original.baseline_run_id,
        dataset_fingerprint=original.dataset_fingerprint,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    run.queue_job_id = enqueue_run(run.id)
    db.commit()
    return run


@app.post("/v1/runs/{run_id}/cancel", response_model=RunRead)
def cancel_run(run_id: str, db: Session = Depends(get_db)) -> EvaluationRun:
    run = db.get(EvaluationRun, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    if run.status.value in {"completed", "failed"}:
        raise HTTPException(409, "Run has already finished")
    run.cancel_requested = True
    if run.status.value == "queued" and run.queue_job_id:
        try:
            cancel_job(run.queue_job_id)
            run.status = RunStatus.failed
            run.error = "Canceled by user"
            run.completed_at = datetime.utcnow()
        except Exception:
            pass
    db.commit()
    db.refresh(run)
    return run


@app.get("/v1/experiments/{experiment_id}/runs", response_model=list[RunRead])
def list_runs(
    experiment_id: str,
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[EvaluationRun]:
    return list(
        db.scalars(
            select(EvaluationRun)
            .where(EvaluationRun.experiment_id == experiment_id)
            .order_by(EvaluationRun.created_at.desc())
            .limit(limit)
        )
    )


@app.get("/v1/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str, db: Session = Depends(get_db)) -> EvaluationRun:
    run = db.scalar(
        select(EvaluationRun)
        .options(selectinload(EvaluationRun.results))
        .where(EvaluationRun.id == run_id)
    )
    if not run:
        raise HTTPException(404, "Run not found")
    return run
