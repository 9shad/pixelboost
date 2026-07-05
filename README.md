# PixelBoost

**Self-hosted, AI-powered image upscaling for macOS.** PixelBoost runs entirely offline on your Mac, leveraging hardware acceleration via Apple Silicon (MPS) or Intel GPUs (Vulkan) to deliver fast, high-quality super-resolution and face restoration.

---

## Features

- **Upscaling modes** — 2×, 4×, and 8× (chained double-pass) using Real-ESRGAN
- **Face restoration** — optional post-processing via GFPGAN v1.4 or CodeFormer with feathered paste-back
- **Asynchronous job queue** — upload multiple images; each is processed in the background with real-time SSE progress updates
- **Interactive compare slider** — side-by-side comparison of original and upscaled results
- **Batch download** — individual downloads or a single ZIP archive of all completed jobs
- **Cross-architecture** — automatically detects Apple Silicon (MPS) or Intel Macs (Vulkan binary fallback)

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.12, FastAPI, Uvicorn |
| AI/ML | PyTorch, Real-ESRGAN, GFPGAN, CodeFormer, OpenCV |
| Frontend | Vanilla HTML5, CSS3 (glassmorphism dark theme), JavaScript (ES6+) |
| Real-time | Server-Sent Events (SSE) |
| Queue | Python `asyncio.Queue` (no Redis/Celery) |
| Persistence | JSON file (`jobs_db.json`) |
| GPU | Apple MPS (Metal), Vulkan (Intel), CUDA (NVIDIA) |

---

## Structure

```
pixelboost/
├── backend/
│   ├── main.py                     # FastAPI server & API routes
│   ├── upscaler.py                 # AI inference engine
│   ├── jobs.py                     # Async job manager
│   ├── logger.py                   # Logging configuration
│   ├── codeformer_enhancer.py      # CodeFormer wrapper
│   ├── patch_basicsr.py            # Import patches for upstream libs
│   ├── requirements.txt
│   ├── archs/                      # Custom PyTorch architectures (CodeFormer, VQGAN)
│   ├── patches/                    # Patched upstream files (basicsr)
│   ├── models/                     # Downloaded model weights (gitignored)
│   ├── inputs/                     # Uploaded images (gitignored)
│   ├── outputs/                    # Processed results (gitignored)
│   └── bin/                        # Vulkan binary (gitignored, Intel Macs only)
├── frontend/
│   ├── index.html                  # Dashboard UI
│   ├── style.css                   # Dark theme styles
│   └── app.js                      # Client logic
├── gfpgan/weights/                 # Face detection weights (gitignored)
├── setup.sh                        # Environment & model setup
├── start.sh                        # Launch servers
└── .gitignore
```

---

## Quick Start

### Requirements

- macOS (Apple Silicon or Intel)
- Python 3.10 – 3.12
- Homebrew (for installing Python if needed)

### Setup

```bash
# Install Python (if needed)
brew install python@3.12

# Run the setup script — creates venv, installs deps, downloads models (~466 MB)
bash setup.sh
```

### Run

```bash
bash start.sh
```

This starts the backend on `http://127.0.0.1:8000` and the frontend on `http://127.0.0.1:8080`, then opens your browser.

Press `Ctrl+C` to stop both servers.

---

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Hardware & device info |
| POST | `/api/jobs` | Upload and enqueue an image for upscaling |
| GET | `/api/jobs` | List all jobs |
| GET | `/api/jobs/{id}` | Single job status |
| POST | `/api/jobs/{id}/restart` | Re-queue a job |
| POST | `/api/jobs/{id}/cancel` | Cancel a queued job |
| DELETE | `/api/jobs/{id}` | Delete a job |
| GET | `/api/jobs/stream/progress` | SSE progress stream |
| GET | `/api/download/{id}` | Download a single result |
| POST | `/api/download/zip` | Download completed jobs as ZIP |

---

## Troubleshooting

- **Backend shows offline**: Run `bash setup.sh` first, then check `backend/server.log`
- **Build errors**: Run `xcode-select --install` for Xcode command line tools
- **Python 3.13+ not supported**: PyTorch does not support Python 3.13 yet; use 3.10–3.12

---

## License

MIT
