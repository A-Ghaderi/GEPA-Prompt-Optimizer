"""
web/app.py
==========
FastAPI backend for the GEPA Prompt Optimizer web UI.

Run:
    cd /path/to/gepa-prompt-optimizer
    python run_web.py
    # or directly:
    python -m uvicorn web.app:app --reload --port 8000

Then open http://localhost:8000
"""
from __future__ import annotations

import os
import pathlib
import sys

_PROJECT_ROOT = pathlib.Path(__file__).parent.parent.resolve()

# Optional: honour a custom CA bundle set via the SSL_CERT_FILE env variable.
# This is useful in enterprise environments with SSL inspection proxies.
import litellm
_ssl_cert = os.environ.get("SSL_CERT_FILE", "")
if _ssl_cert and os.path.isfile(_ssl_cert):
    litellm.ssl_verify = _ssl_cert

# ─── Standard imports ─────────────────────────────────────────────────────────
import asyncio
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(_PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ─── App factory ──────────────────────────────────────────────────────────────
app = FastAPI(title="GEPA Prompt Optimizer", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

_STATIC_DIR = pathlib.Path(__file__).parent / "static"

# ─── In-memory stores ─────────────────────────────────────────────────────────
# upload_id → list of row dicts
_uploads: dict[str, dict[str, Any]] = {}      # {upload_id: {rows: [...], ts: float}}

# job_id → job state dict
_jobs: dict[str, dict[str, Any]] = {}         # thread-safe via CPython GIL + list.append

_executor = ThreadPoolExecutor(max_workers=3)  # max 3 concurrent GEPA jobs

# ─── Helper ───────────────────────────────────────────────────────────────────

def _evict_old_uploads(max_age_s: int = 7200) -> None:
    """Remove uploads older than max_age_s to prevent memory growth."""
    cutoff = time.time() - max_age_s
    stale  = [uid for uid, v in _uploads.items() if v.get("ts", 0) < cutoff]
    for uid in stale:
        _uploads.pop(uid, None)


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root() -> HTMLResponse:
    """Serve the single-page UI."""
    html_path = _STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/sample")
async def download_sample() -> StreamingResponse:
    """Return a sample CSV so users know the expected format."""
    csv_text = (
        "message,category,priority,requires_response\n"
        "Hi, I was charged twice for my last order and need a refund.,billing,high,True\n"
        "The app keeps crashing when I try to open the settings menu.,technical,high,True\n"
        "My package was supposed to arrive yesterday but tracking shows it's still in transit.,shipping,high,True\n"
        "I'd like to change the email address on my account.,account,medium,True\n"
        "Great experience, your support team was very helpful last time!,feedback,low,False\n"
        "What are your business hours for phone support?,general,low,True\n"
        "I received the wrong item in my order — sent a blue jacket instead of red.,returns,high,True\n"
        "Just wanted to say the new product update is fantastic.,feedback,low,False\n"
    )
    return StreamingResponse(
        iter([csv_text]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_gepa.csv"},
    )


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)) -> dict:
    """
    Parse an uploaded CSV or Excel file.

    Returns upload_id, column metadata, a 5-row preview, and total row count.
    The full dataset is stored server-side under upload_id for later job submission.
    """
    _evict_old_uploads()

    fname = file.filename or ""
    ext   = pathlib.Path(fname).suffix.lower()
    if ext not in (".csv", ".xls", ".xlsx"):
        raise HTTPException(400, "Unsupported file type. Please upload a CSV or Excel file.")

    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(413, "File too large. Maximum size is 50 MB.")

    try:
        if ext in (".xls", ".xlsx"):
            df = pd.read_excel(BytesIO(content))
        else:
            df = pd.read_csv(BytesIO(content))
    except Exception as exc:
        raise HTTPException(400, f"Could not parse file: {exc}") from exc

    df = df.dropna(how="all")
    if df.empty or len(df.columns) < 2:
        raise HTTPException(400, "File must have at least 2 columns and at least 1 data row.")

    # Detect column type (text / categorical / boolean)
    col_meta = []
    for col in df.columns:
        vals = df[col].dropna().astype(str).str.strip().str.lower().unique()
        bool_vals = {"true", "false", "yes", "no", "0", "1"}
        if set(vals) <= bool_vals:
            ctype = "boolean"
        elif 2 <= len(vals) <= 20:
            ctype = "categorical"
        else:
            ctype = "text"
        col_meta.append({"name": str(col), "type": ctype, "n_unique": int(min(len(vals), 100))})

    preview = df.head(5).fillna("").astype(str).to_dict(orient="records")
    rows    = df.fillna("").astype(str).to_dict(orient="records")

    upload_id = str(uuid.uuid4())
    _uploads[upload_id] = {"rows": rows, "ts": time.time(), "filename": fname}

    return {
        "upload_id":  upload_id,
        "filename":   fname,
        "row_count":  len(df),
        "columns":    col_meta,
        "preview":    preview,
    }


# ─── Job submission ───────────────────────────────────────────────────────────

class _OutputColDef(BaseModel):
    name:   str
    weight: float = Field(default=1.0, ge=0.01)


class _SplitConfig(BaseModel):
    train: float = Field(default=0.60, ge=0.05, le=0.90)
    val:   float = Field(default=0.20, ge=0.05, le=0.50)
    test:  float = Field(default=0.20, ge=0.05, le=0.50)


class _JobRequest(BaseModel):
    upload_id:        str
    input_col:        str
    output_cols:      list[_OutputColDef]
    seed_prompt:      str
    task_description: str = ""
    splits:           _SplitConfig = _SplitConfig()
    gepa_auto:        str = "light"
    num_threads:      int = Field(default=8, ge=1, le=32)
    random_seed:      int = 42
    use_cache:        bool = False
    llm_config:       dict | None = None      # user-supplied LLM credentials


@app.post("/api/jobs")
async def submit_job(req: _JobRequest) -> dict:
    """Submit a GEPA optimisation job. Returns job_id immediately."""
    if not req.seed_prompt.strip():
        raise HTTPException(400, "seed_prompt cannot be empty.")
    if not req.input_col:
        raise HTTPException(400, "input_col cannot be empty.")
    if not req.output_cols:
        raise HTTPException(400, "At least one output column is required.")

    upload = _uploads.get(req.upload_id)
    if not upload:
        raise HTTPException(
            404,
            "Upload not found or expired. Please re-upload your file.",
        )

    # Reserve DSPy-internal field names
    _reserved = {"input", "output", "_store", "_demos", "_all_fields"}
    bad = [c.name for c in req.output_cols if c.name in _reserved]
    if req.input_col in _reserved or bad:
        raise HTTPException(
            400,
            f"Column name(s) {[req.input_col] + bad} are reserved by DSPy. "
            "Please rename these columns in your CSV.",
        )

    # Validate column names exist in the data
    if upload["rows"]:
        available = set(upload["rows"][0].keys())
        if req.input_col not in available:
            raise HTTPException(400, f"Input column '{req.input_col}' not found in dataset.")
        missing = [c.name for c in req.output_cols if c.name not in available]
        if missing:
            raise HTTPException(400, f"Output columns not found in dataset: {missing}")

    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "status":           "queued",
        "logs":             [],
        "result":           None,
        "error":            None,
        "created_at":       time.time(),
        "cancel_requested": False,
        "progress":         0,
        "progress_msg":     "Queued…",
    }

    # Prepare args for the runner
    weights = {col.name: col.weight for col in req.output_cols}
    output_col_names = [col.name for col in req.output_cols]

    # Submit to thread pool
    loop = asyncio.get_event_loop()
    loop.run_in_executor(
        _executor,
        _run_job,
        job_id,
        upload["rows"],
        req.input_col,
        output_col_names,
        weights,
        req.seed_prompt,
        req.task_description,
        req.splits.train,
        req.splits.val,
        req.splits.test,
        req.gepa_auto,
        req.num_threads,
        req.random_seed,
        req.use_cache,
        req.llm_config,
    )

    logger.info("Job %s queued  [cols=%s  auto=%s]", job_id[:8], output_col_names, req.gepa_auto)
    return {"job_id": job_id, "status": "queued"}


def _run_job(
    job_id: str,
    data: list[dict],
    input_col: str,
    output_cols: list[str],
    weights: dict[str, float],
    seed_prompt: str,
    task_description: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    gepa_auto: str,
    num_threads: int,
    random_seed: int,
    use_cache: bool,
    llm_config: dict | None,
) -> None:
    """Wrapper executed in the thread pool. Updates _jobs[job_id] in place."""
    _jobs[job_id]["status"] = "running"
    try:
        from web.runner import run_gepa_job
        result = run_gepa_job(
            job_id=job_id,
            jobs=_jobs,
            seed_prompt=seed_prompt,
            task_description=task_description,
            input_col=input_col,
            output_cols=output_cols,
            weights=weights,
            data=data,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            gepa_auto=gepa_auto,
            num_threads=num_threads,
            random_seed=random_seed,
            use_cache=use_cache,
            llm_config=llm_config,
        )
        _jobs[job_id]["status"] = "done"
        _jobs[job_id]["result"] = result
    except InterruptedError:
        # Clean cancellation — status already set to "cancelled" in runner
        logger.info("Job %s was cancelled.", job_id[:8])
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"]  = str(exc)
        _jobs[job_id]["logs"].append(f"ERROR: {exc}")
        _jobs[job_id]["logs"].append(tb)
        logger.exception("Job %s failed", job_id[:8])


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict:
    """Request cancellation of a running job."""
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    if job["status"] not in ("queued", "running"):
        return {"job_id": job_id, "status": job["status"], "message": "Job already finished."}
    job["cancel_requested"] = True
    logger.info("Cancellation requested for job %s", job_id[:8])
    return {"job_id": job_id, "status": "cancel_requested"}

# ─── SSE log stream ───────────────────────────────────────────────────────────

@app.get("/api/jobs/{job_id}/stream")
async def stream_logs(job_id: str) -> StreamingResponse:
    """
    Server-Sent Events endpoint.  Streams log lines until the job finishes.
    Sends a heartbeat comment every 15 s to keep the connection alive through
    proxies and load balancers.
    """
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found.")

    async def _generator():
        seen   = 0
        hb_due = time.time() + 15  # next heartbeat timestamp

        # Replay any already-buffered logs (for reconnect)
        buffered = list(_jobs[job_id]["logs"])
        for line in buffered:
            yield f"data: {json.dumps({'type': 'log', 'text': line})}\n\n"
        seen = len(buffered)

        # Check if already done
        if _jobs[job_id]["status"] in ("done", "error"):
            yield f"data: {json.dumps({'type': _jobs[job_id]['status']})}\n\n"
            return

        # Live stream
        last_progress = -1
        while True:
            await asyncio.sleep(0.4)

            job = _jobs.get(job_id)
            if job is None:
                break

            # Emit any new log lines
            new_lines = job["logs"][seen:]
            for line in new_lines:
                yield f"data: {json.dumps({'type': 'log', 'text': line})}\n\n"
            seen += len(new_lines)

            # Emit progress update if changed
            prog = job.get("progress", 0)
            if prog != last_progress:
                yield f"data: {json.dumps({'type': 'progress', 'pct': prog, 'msg': job.get('progress_msg', '')})}\n\n"
                last_progress = prog

            # Heartbeat (keeps connection alive)
            if time.time() >= hb_due:
                yield ": heartbeat\n\n"
                hb_due = time.time() + 15

            status = job["status"]
            if status == "done":
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break
            if status == "cancelled":
                yield f"data: {json.dumps({'type': 'cancelled'})}\n\n"
                break
            if status == "error":
                yield f"data: {json.dumps({'type': 'error', 'message': job.get('error', 'Unknown error')})}\n\n"
                break

    return StreamingResponse(
        _generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict:
    """Return the current state + result of a job."""
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return {
        "job_id": job_id,
        "status": job["status"],
        "result": job.get("result"),
        "error":  job.get("error"),
    }


# ─── Static files (must come last — catch-all) ────────────────────────────────
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")
