import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(title="HumanEval Sandbox")


class ExecutionRequest(BaseModel):
    code: str = Field(max_length=100_000)
    tests: str = Field(max_length=100_000)
    entry_point: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    timeout_seconds: int = Field(default=5, ge=1, le=10)


def limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/execute")
def execute(payload: ExecutionRequest) -> dict:
    source = f"{payload.code}\n\n{payload.tests}\n\ncheck({payload.entry_point})\n"
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        path = Path(directory) / "submission.py"
        path.write_text(source)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(path)],
                capture_output=True,
                text=True,
                timeout=payload.timeout_seconds,
                env=env,
                preexec_fn=limits,
            )
            return {
                "passed": result.returncode == 0,
                "stdout": result.stdout[-2000:],
                "stderr": result.stderr[-2000:],
            }
        except subprocess.TimeoutExpired:
            return {"passed": False, "stdout": "", "stderr": "Execution timed out"}
