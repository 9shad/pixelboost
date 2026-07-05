import asyncio
import json
import uuid
import os
import shutil
import traceback
from datetime import datetime
from backend.upscaler import ImageUpscaler, JobCancelledError
from backend.logger import get_logger, get_job_logger

log = get_logger("jobs")

class JobManager:
    def __init__(self, upload_dir="inputs", output_dir="outputs", models_dir="models"):
        self.upload_dir = os.path.abspath(upload_dir)
        self.output_dir = os.path.abspath(output_dir)
        self.models_dir = os.path.abspath(models_dir)

        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

        self.upscaler = None
        self.queue = asyncio.Queue()
        self.listeners = []
        self.worker_task = None
        self.cancelled = set()

        db_dir = os.path.dirname(os.path.abspath(__file__))
        self.db_path = os.path.join(db_dir, "jobs_db.json")
        self.jobs = self._load_db()

        log.info("JobManager initialized (upload=%s, output=%s, models=%s, jobs=%d restored)",
                 self.upload_dir, self.output_dir, self.models_dir, len(self.jobs))

    def _save_db(self):
        """Persist all job metadata to a JSON file."""
        try:
            with open(self.db_path, "w") as f:
                json.dump(self.jobs, f, indent=2)
        except Exception as e:
            log.error("Failed to save job DB: %s", e)

    def _load_db(self):
        """Load job metadata from JSON file on startup."""
        if not os.path.exists(self.db_path):
            return {}
        try:
            with open(self.db_path) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return {}
            # Recover jobs stuck in "processing" from a previous crash
            recovered = 0
            for jid, job in data.items():
                if job.get("status") == "processing":
                    job["status"] = "failed"
                    job["message"] = "Server restarted — job did not complete"
                    recovered += 1
            if recovered:
                log.warning("Recovered %d stuck job(s) (status='processing' → 'failed')", recovered)
                with open(self.db_path, "w") as f:
                    json.dump(data, f, indent=2)
            return data
        except Exception as e:
            log.warning("Could not load job DB (%s), starting fresh", e)
            return {}

    def _update_job(self, job_id, **kwargs):
        """Update job fields and persist immediately."""
        job = self.jobs.get(job_id)
        if job is None:
            return None
        job.update(kwargs)
        self._save_db()
        return job

    def start_worker(self):
        if self.worker_task is None:
            loop = asyncio.get_running_loop()
            self.worker_task = loop.create_task(self._worker_loop())
            log.info("Worker loop task created")

    def add_listener(self, callback):
        self.listeners.append(callback)
        log.debug("SSE listener added (%d total)", len(self.listeners))

    def remove_listener(self, callback):
        if callback in self.listeners:
            self.listeners.remove(callback)
            log.debug("SSE listener removed (%d remaining)", len(self.listeners))

    async def _notify_listeners(self, job_id, job_info):
        for listener in self.listeners:
            try:
                await listener(job_id, job_info)
            except Exception:
                pass

    async def create_job(self, input_filename, file_content, scale, face_enhance, output_format,
                         face_strength=0.15, conservative=False, benchmark=False, face_enhancer_type='codeformer'):
        job_id = str(uuid.uuid4())
        jlog = get_job_logger(job_id)

        input_path = os.path.join(self.upload_dir, f"{job_id}_{input_filename}")
        with open(input_path, "wb") as f:
            f.write(file_content)

        job_info = {
            "id": job_id,
            "status": "queued",
            "percent": 0,
            "message": "Queued in processing line...",
            "filename": input_filename,
            "input_path": input_path,
            "output_path": None,
            "scale": scale,
            "face_enhance": face_enhance,
            "face_strength": face_strength,
            "conservative": conservative,
            "benchmark": benchmark,
            "face_enhancer_type": face_enhancer_type,
            "output_format": output_format,
            "created_at": datetime.now().isoformat()
        }

        self.jobs[job_id] = job_info
        self._save_db()
        await self.queue.put((job_id, input_path))
        await self._notify_listeners(job_id, job_info)

        jlog.info("Job created | file=%s | scale=%sx | face=%s | strength=%s | enhancer=%s | format=%s | conservative=%s | benchmark=%s | input=%s",
                  input_filename, scale, face_enhance, face_strength, face_enhancer_type, output_format, conservative, benchmark, input_path)
        log.info("Job %s created — %s (%sx, face=%s, strength=%s, enhancer=%s, cons=%s, bench=%s)",
                 job_id, input_filename, scale, face_enhance, face_strength, face_enhancer_type, conservative, benchmark)
        return job_id

    def get_job(self, job_id):
        return self.jobs.get(job_id)

    def list_jobs(self):
        """Return all jobs, newest first."""
        return sorted(self.jobs.values(), key=lambda j: j.get("created_at", ""), reverse=True)

    async def restart_job(self, job_id):
        """Re-queues a completed or failed job in-place (same ID)."""
        old = self.jobs.get(job_id)
        if not old:
            return None
        input_path = old.get("input_path")
        if not input_path or not os.path.exists(input_path):
            log.warning("Restart failed — input file missing for job %s", job_id)
            return None

        # Remove old output file if exists
        old_output = old.get("output_path")
        if old_output and os.path.exists(old_output):
            os.remove(old_output)

        # Reset the existing job entry in place
        old["status"] = "queued"
        old["percent"] = 0
        old["message"] = "Queued in processing line..."
        old["output_path"] = None
        self._save_db()

        # Put it back on the processing queue
        await self.queue.put((job_id, input_path))
        await self._notify_listeners(job_id, old)

        jlog = get_job_logger(job_id)
        jlog.info("Job restarted in-place")

        log.info("Job %s restarted (in-place)", job_id)
        return old

    def cancel_job(self, job_id):
        """Signals a currently processing job to stop."""
        job = self.jobs.get(job_id)
        if not job:
            return None
        self.cancelled.add(job_id)
        # Mark immediately so SSE reflects the change
        job["status"] = "cancelled"
        job["percent"] = 0
        job["message"] = "Cancelling..."
        self._save_db()
        log.info("Job %s cancel requested", job_id)
        return job

    def delete_job(self, job_id):
        job = self.jobs.pop(job_id, None)
        self.cancelled.discard(job_id)
        self._save_db()
        if job and job.get("output_path") and os.path.exists(job["output_path"]):
            os.remove(job["output_path"])
            log.info("Job %s deleted — removed output file", job_id)
        else:
            log.info("Job %s deleted (no output file)", job_id)
        # Remove per-job log
        job_log_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "logs", "jobs", f"{job_id}.log"
        )
        if os.path.exists(job_log_path):
            os.remove(job_log_path)
        return job is not None

    async def _worker_loop(self):
        log.info("Worker loop started")
        while True:
            try:
                job_id, input_path = await self.queue.get()
                log.info("Worker picked up job %s", job_id)

                # If job was cancelled while queued, skip it
                if job_id in self.cancelled:
                    self.cancelled.discard(job_id)
                    self._update_job(job_id, status="cancelled", percent=0, message="Cancelled by user")
                    log.info("Job %s cancelled while still in queue", job_id)
                    self.queue.task_done()
                    continue

                if job_id not in self.jobs:
                    log.warning("Job %s not found in store, skipping", job_id)
                    self.queue.task_done()
                    continue

                job_info = self.jobs[job_id]
                jlog = get_job_logger(job_id)

                job_info = self._update_job(job_id, status="processing", percent=5, message="Initializing models...")
                await self._notify_listeners(job_id, job_info)
                jlog.info("Job processing started")

                # Initialize upscaler if not done already
                if self.upscaler is None:
                    try:
                        jlog.info("Initializing ImageUpscaler…")
                        self.upscaler = ImageUpscaler(models_dir=self.models_dir, job_logger=jlog)
                        log.info("ImageUpscaler initialized")
                    except Exception as e:
                        jlog.error("Failed to initialize AI Engine: %s", e)
                        job_info = self._update_job(job_id, status="failed", message=f"Failed to initialize AI Engine: {str(e)}")
                        await self._notify_listeners(job_id, job_info)
                        self.queue.task_done()
                        continue

                # Prepare output filename and path
                base_name = os.path.splitext(job_info["filename"])[0]
                out_ext = job_info["output_format"].lower()
                output_filename = f"{job_id}_{base_name}_upscaled.{out_ext}"
                output_path = os.path.join(self.output_dir, output_filename)
                jlog.debug("Output path: %s", output_path)

                main_loop = asyncio.get_running_loop()

                def update_progress(percent, msg):
                    self._update_job(job_id, percent=percent, message=msg)
                    asyncio.run_coroutine_threadsafe(
                        self._notify_listeners(job_id, self.jobs[job_id]), main_loop
                    )

                # Cancel check function passed into the upscaler
                def cancel_check():
                    return job_id in self.cancelled

                try:
                    jlog.info("Calling upscaler.enhance…")
                    final_path = await main_loop.run_in_executor(
                        None,
                        self.upscaler.enhance,
                        input_path,
                        output_path,
                        job_info["scale"],
                        job_info["face_enhance"],
                        job_info["output_format"],
                        update_progress,
                        job_info.get("face_strength", 0.15),
                        job_info.get("conservative", False),
                        job_info.get("benchmark", False),
                        job_info.get("face_enhancer_type", "codeformer"),
                        cancel_check
                    )

                    job_info = self._update_job(job_id, status="completed", percent=100, message="Upscaling completed!", output_path=final_path)
                    jlog.info("Job completed successfully → %s", final_path)
                    log.info("Job %s completed", job_id)

                except JobCancelledError:
                    self.cancelled.discard(job_id)
                    job_info = self._update_job(job_id, status="cancelled", percent=0, message="Cancelled by user")
                    jlog.info("Job cancelled by user")
                    log.info("Job %s cancelled by user", job_id)

                except Exception as ex:
                    jlog.error("Enhance failed: %s", ex, exc_info=True)
                    log.error("Job %s failed: %s", job_id, ex)
                    job_info = self._update_job(job_id, status="failed", percent=0, message=f"Error during processing: {str(ex)}")

                await self._notify_listeners(job_id, job_info)
                self.queue.task_done()

            except asyncio.CancelledError:
                log.info("Worker loop cancelled")
                break
            except Exception as outer_ex:
                log.critical("Fatal error in worker loop: %s", outer_ex, exc_info=True)
                if 'job_id' in dir() and job_id in self.jobs:
                    failed = self._update_job(job_id, status="failed", message=f"Worker error: {outer_ex}")
                    await self._notify_listeners(job_id, failed)
                self.queue.task_done()
                await asyncio.sleep(1)
