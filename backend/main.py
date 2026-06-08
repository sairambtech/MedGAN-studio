"""
MedGAN Studio – FastAPI Backend
Run: uvicorn main:app --reload --port 8000
"""
import uuid
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from pipeline.data_check import check_zip  # type: ignore
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, Response
from pipeline.orchestrator import run_pipeline
from pipeline.config import SUBDIRS, log_device_info

app = FastAPI(title="MedGAN Studio", version="1.0.0")

# Log device info on startup
print(f"🚀 {log_device_info()}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

JOB_FILE = Path(__file__).resolve().parent / "jobs.json"

def load_jobs():
    if JOB_FILE.exists():
        try:
            return json.loads(JOB_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def save_jobs():
    JOB_FILE.write_text(json.dumps(jobs, indent=2, ensure_ascii=False), encoding="utf-8")

jobs: dict = load_jobs()
# Track cancel flags for running jobs
cancel_flags: dict = {}

@app.get("/")
def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "MedGAN Studio API — visit /docs for Swagger UI."}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/run")
async def start_pipeline(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    epochs: int = Form(20),
    batch_size: int = Form(16),
    latent_dim: int = Form(128),
    synthetic_count: int = Form(200),
    modality_name: str = Form("chest_xray"),
    use_demo: bool = Form(False),
):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "logs": [],
        "result": None,
        "created_at": datetime.utcnow().isoformat(),
    }
    save_jobs()

    zip_path = None
    if file and file.filename:
        upload_dir = SUBDIRS["raw"] / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        zip_path = str(upload_dir / file.filename)
        content = await file.read()
        with open(zip_path, "wb") as f:
            f.write(content)

    def _run():
        def cb(msg):
            jobs[job_id]["logs"].append(msg)
            save_jobs()

        # Create a cancel flag for this job
        cancel_flags[job_id] = {"stop": False}

        jobs[job_id]["status"] = "running"
        save_jobs()

        result = run_pipeline(
            zip_path=zip_path,
            epochs=epochs,
            batch_size=batch_size,
            latent_dim=latent_dim,
            synthetic_count=synthetic_count,
            modality_name=modality_name,
            use_demo=use_demo or not zip_path,
            log_callback=cb,
            cancel_flag=cancel_flags[job_id],
        )

        jobs[job_id]["result"] = {
            "metrics": result["metrics_dict"],
            "export_zip": result["export_zip"],
            "gallery_real": result["gallery_real"],
            "gallery_synth": result["gallery_synth"],
            "balance_chart": result["balance_chart"],
            "real_preview": result["real_preview"],
            "synth_preview": result["synth_preview"],
        }
        jobs[job_id]["status"] = "error" if result["metrics_dict"].get("error") else "done"
        save_jobs()

        # Clean up the cancel flag
        if job_id in cancel_flags:
            del cancel_flags[job_id]

    background_tasks.add_task(_run)
    return {"job_id": job_id}

@app.get("/api/status/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return {
        "status": job["status"],
        "logs": job["logs"][-100:],
        "result": job["result"],
    }

@app.post("/api/stop/{job_id}")
def stop_job(job_id: str):
    """Stop a running job by setting its cancel flag."""
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    
    if job.get("status") != "running":
        return JSONResponse(
            {"error": f"Cannot stop job with status '{job.get('status')}'", "status": job.get("status")},
            status_code=400
        )
    
    # Set the cancel flag
    if job_id in cancel_flags:
        cancel_flags[job_id]["stop"] = True
        return {
            "success": True,
            "message": "Stop signal sent. Training will stop after current epoch.",
            "job_id": job_id
        }
    else:
        return JSONResponse(
            {"error": "Job is not running or cancel flag not found"},
            status_code=400
        )

@app.get("/api/jobs/pending")
def pending_jobs():
    pending = {
        jid: job for jid, job in jobs.items()
        if job.get("status") == "queued"
    }
    return {"jobs": pending}

@app.post("/api/jobs/claim/{job_id}")
def claim_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    if job.get("status") != "queued":
        return JSONResponse({"error": "Job already claimed"}, status_code=400)

    job["status"] = "claimed"
    job["claimed_at"] = datetime.utcnow().isoformat()
    save_jobs()
    return {"job_id": job_id, "status": "claimed"}

@app.get("/api/download/{job_id}")
def download_zip(job_id: str):
    job = jobs.get(job_id)
    if not job or not job.get("result"):
        return JSONResponse({"error": "Job not ready"}, status_code=404)
    zip_path = job["result"].get("export_zip")
    if not zip_path or not Path(zip_path).exists():
        return JSONResponse({"error": "Export file not found"}, status_code=404)
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=Path(zip_path).name,
    )

@app.get("/api/image")
def serve_image(path: str):
    p = Path(path)
    if not p.exists():
        return JSONResponse({"error": "Image not found"}, status_code=404)
    return FileResponse(str(p), media_type="image/png")

@app.post("/api/check")
async def check_dataset(file: UploadFile = File(...)):
    import tempfile, os
    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = check_zip(tmp_path)
    finally:
        os.unlink(tmp_path)
    return JSONResponse(content=result)

@app.post("/api/convert")
async def convert_dataset(file: UploadFile = File(...)):
    from pipeline.converter import detect_and_convert  # type: ignore
    raw = await file.read()
    try:
        converted, fmt, count = detect_and_convert(raw)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    stem = Path(file.filename or "dataset").stem
    out_name = f"{stem}_medgan_ready.zip"

    return Response(
        content=converted,
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename={out_name}",
            "X-Format": fmt,
            "X-Count": str(count),
        },
    )