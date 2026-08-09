from redis import Redis
from rq import Queue

from app.config import get_settings


def get_queue() -> Queue:
    return Queue("evaluations", connection=Redis.from_url(get_settings().redis_url))


def enqueue_run(run_id: str) -> str:
    job = get_queue().enqueue("app.worker.execute_run", run_id, job_timeout="1h")
    return job.id


def cancel_job(job_id: str) -> None:
    from rq.job import Job

    job = Job.fetch(job_id, connection=get_queue().connection)
    job.cancel()
