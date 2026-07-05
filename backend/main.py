import os
import json
import torch
import asyncio
import zipfile
from io import BytesIO
from typing import List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from backend.jobs import JobManager
from backend.logger import get_logger

log = get_logger("api")

# Configure path resolutions relative to project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "backend", "inputs")
OUTPUT_DIR = os.path.join(BASE_DIR, "backend", "outputs")
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")

app = FastAPI(title="PixelBoost — AI Upscaler Backend")

@app.on_event("startup")
async def startup():
    log.info("Application starting up")
    job_manager.start_worker()
    log.info("Startup complete")

@app.on_event("shutdown")
async def shutdown():
    log.info("Application shutting down")

# Enable CORS for local cross-origin connections (e.g. if frontend runs on a separate port/domain)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instantiate singleton JobManager
job_manager = JobManager(
    upload_dir=UPLOAD_DIR,
    output_dir=OUTPUT_DIR,
    models_dir=MODELS_DIR
)

@app.get("/api/health")
async def health_check():
    """Checks hardware device capabilities and API status."""
    device_info = "CPU"
    if torch.backends.mps.is_available():
        device_info = "Apple Silicon MPS (GPU)"
    elif torch.cuda.is_available():
        device_info = f"NVIDIA CUDA GPU ({torch.cuda.get_device_name(0)})"
    
    log.debug("Health check -> %s", device_info)
    return {
        "status": "healthy",
        "device": device_info,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available()
    }

@app.post("/api/jobs")
async def create_upscale_jobs(
    files: List[UploadFile] = File(...),
    scale: int = Form(4),
    face_enhance: bool = Form(False),
    face_strength: float = Form(0.15),
    conservative: bool = Form(False),
    benchmark: bool = Form(False),
    face_enhancer_type: str = Form("codeformer"),
    output_format: str = Form("png")
):
    """
    Accepts one or more image uploads and creates async upscaling tasks.
    Returns the list of job metadata.
    """
    if scale not in (2, 4, 8):
        log.warning("Invalid scale requested: %s", scale)
        raise HTTPException(status_code=400, detail="Invalid scale factor. Supported: 2, 4, 8")

    format_clean = output_format.lower()
    if format_clean not in ("png", "jpeg", "jpg", "webp"):
        log.warning("Invalid output format requested: %s", output_format)
        raise HTTPException(status_code=400, detail="Unsupported output format. Use 'png', 'jpeg', or 'webp'")

    log.info("Creating %d job(s) | scale=%s | face=%s | format=%s",
             len(files), scale, face_enhance, format_clean)

    jobs_created = []
    for upload_file in files:
        # Read contents into memory
        content = await upload_file.read()
        
        job_id = await job_manager.create_job(
            input_filename=upload_file.filename,
            file_content=content,
            scale=scale,
            face_enhance=face_enhance,
            face_strength=face_strength,
            conservative=conservative,
            benchmark=benchmark,
            face_enhancer_type=face_enhancer_type,
            output_format=format_clean
        )
        
        jobs_created.append(job_manager.get_job(job_id))
        
    return {"jobs": jobs_created}

@app.get("/api/jobs")
async def list_jobs():
    """Returns all known jobs (persisted across restarts)."""
    jobs = job_manager.list_jobs()
    log.debug("Listed %d job(s)", len(jobs))
    return {"jobs": jobs}

@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Retrieves status for a single job."""
    job = job_manager.get_job(job_id)
    if not job:
        log.warning("Job %s not found (GET /api/jobs/%s)", job_id, job_id)
        raise HTTPException(status_code=404, detail="Job not found")
    log.debug("Job %s status: %s", job_id, job["status"])
    return job

@app.post("/api/jobs/{job_id}/restart")
async def restart_job(job_id: str):
    """Re-queues a completed or failed job with the same parameters."""
    job = await job_manager.restart_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or input file missing")
    log.info("Job %s restarted → %s", job_id, job["id"])
    return job

@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Cancels a currently processing or queued job."""
    job = job_manager.cancel_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    log.info("Job %s cancelled by user via API", job_id)
    return job

@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """Deletes a completed or failed job and its output file."""
    if not job_manager.delete_job(job_id):
        log.warning("Delete failed — job %s not found", job_id)
        raise HTTPException(status_code=404, detail="Job not found")
    log.info("Job %s deleted by user", job_id)
    return {"status": "deleted"}

@app.get("/api/jobs/stream/progress")
async def stream_job_progress():
    """
    Server-Sent Events (SSE) stream endpoint.
    Keeps browser updated with active job progress changes in real-time.
    """
    async def sse_event_generator():
        # Setup thread-safe queue to store state updates for this connection
        queue = asyncio.Queue()
        
        # Async callback called when any job update is generated
        async def on_job_update(job_id, job_info):
            await queue.put({
                "job_id": job_id,
                "status": job_info["status"],
                "percent": job_info["percent"],
                "message": job_info["message"],
                "filename": job_info["filename"]
            })
            
        job_manager.add_listener(on_job_update)
        
        try:
            while True:
                # Retrieve from local client queue and yield SSE event
                try:
                    update_data = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"event: job_update\ndata: {json.dumps(update_data)}\n\n"
                    queue.task_done()
                except asyncio.TimeoutError:
                    # Send ping comment to keep SSE connection alive
                    yield ": ping\n\n"
        except asyncio.CancelledError:
            # Client disconnected
            pass
        finally:
            job_manager.remove_listener(on_job_update)

    return StreamingResponse(sse_event_generator(), media_type="text/event-stream")

@app.get("/api/download/{job_id}")
async def download_upscaled_image(job_id: str):
    """Downloads a single completed upscaled image."""
    job = job_manager.get_job(job_id)
    if not job:
        log.warning("Download failed — job %s not found", job_id)
        raise HTTPException(status_code=404, detail="Job not found")

    if job["status"] != "completed" or not job["output_path"]:
        log.warning("Download failed — job %s not completed (%s)", job_id, job["status"])
        raise HTTPException(status_code=400, detail="Job is not completed yet")

    if not os.path.exists(job["output_path"]):
        log.error("Download failed — output file missing for job %s: %s", job_id, job["output_path"])
        raise HTTPException(status_code=404, detail="Output file does not exist on disk")

    log.info("Downloading job %s output: %s", job_id, os.path.basename(job["output_path"]))
    return FileResponse(
        path=job["output_path"],
        media_type=f"image/{job['output_format']}",
        filename=os.path.basename(job["output_path"])
    )

@app.post("/api/download/zip")
async def download_batch_zip(job_ids: List[str]):
    """
    Accepts a list of completed job IDs.
    Returns a zip archive stream containing all files.
    """
    if not job_ids:
        log.warning("ZIP download requested with empty job list")
        raise HTTPException(status_code=400, detail="No job IDs specified")

    log.info("ZIP download requested for %d job(s): %s", len(job_ids), job_ids)
    in_memory_zip = BytesIO()
    
    with zipfile.ZipFile(in_memory_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        added_files = 0
        for job_id in job_ids:
            job = job_manager.get_job(job_id)
            if job and job["status"] == "completed" and job["output_path"]:
                if os.path.exists(job["output_path"]):
                    filename = os.path.basename(job["output_path"])
                    # Strip the job UUID from the saved filename prefix for cleaner zip extracts
                    clean_filename = filename.replace(f"{job_id}_", "")
                    zf.write(job["output_path"], arcname=clean_filename)
                    added_files += 1
                    
        if added_files == 0:
            raise HTTPException(status_code=404, detail="No completed upscaled images found for zip packing")
            
    in_memory_zip.seek(0)
    
    return StreamingResponse(
        in_memory_zip,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=pixelboost_upscaled.zip"}
    )
