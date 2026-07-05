# PixelBoost — Detailed AI Image Upscaler Blueprint & Implementation Plan

This document provides a complete, self-contained specification to build **PixelBoost**, a local, GPU-accelerated (Apple Silicon MPS) image upscaling web application. It is designed to be easily understood and executed by any AI coding assistant.

---

## 1. Project Requirements & Capabilities

* **Core Models**:
  * **Real-ESRGAN** (Super-Resolution for general features and textures)
  * **GFPGAN v1.4** (Blind Face Restoration to sharpen and restore faces in portraits)
* **Upscaling Scales**:
  * **2×**: Fast, cleans artifacts, uses `RealESRGAN_x2plus.pth`
  * **4×**: High detail, uses `RealESRGAN_x4plus.pth`
  * **8×**: Ultra resolution, implemented as a double-pass (either 4× followed by 2×, or two 4× runs)
* **Face Restoration Toggle**: Optional post-processing pass using GFPGAN v1.4 (restores faces, overlays them back on the upscaled background).
* **Format Output**: Allows choosing between **PNG** and **JPEG**.
* **Async Batch Uploads**:
  * Multi-file selection/drag-and-drop.
  * Upload initiates an asynchronous backend task queue.
  * Real-time progress updates via Server-Sent Events (SSE).
  * Option to download individual results or download all as a ZIP archive.
* **Aesthetic Premium UI**: Modern dark-mode dashboard with micro-animations, progress trackers for each batch item, and a side-by-side comparative comparison slider.

---

## 2. Directory Structure

```
pixelboost/
├── backend/
│   ├── main.py            # FastAPI entrypoint, HTTP endpoints, SSE logic
│   ├── upscaler.py        # Real-ESRGAN & GFPGAN inference wrapper
│   ├── jobs.py            # In-memory Async Job Manager
│   ├── requirements.txt   # Python package dependencies
│   ├── models/            # Place for model weights (.pth files)
│   ├── inputs/            # Temporary storage for uploaded raw files
│   └── outputs/           # Temporary storage for upscaled images
├── frontend/
│   ├── index.html         # Rich HTML5 structure
│   ├── style.css          # Premium Dark Mode / Glassmorphism styles
│   └── app.js             # Client UI controls, SSE connection, Batch handlers
├── setup.sh               # Python Virtual Environment + weights downloader script
└── start.sh               # Server startup utility
```

---

## 3. Backend Specifications

### Python Dependencies (`backend/requirements.txt`)
```text
fastapi>=0.100.0
uvicorn[standard]>=0.22.0
python-multipart>=0.0.6
opencv-python-headless>=4.8.0.74
Pillow>=10.0.0
torch>=2.0.0
torchvision>=0.15.0
realesrgan>=0.3.0
gfpgan>=1.3.8
basicsr>=1.4.2
facexlib>=0.3.0
numpy>=1.24.0
```

### Model Weights to Download
1. **Real-ESRGAN x4+**: [RealESRGAN_x4plus.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) (~67MB)
2. **Real-ESRGAN x2+**: [RealESRGAN_x2plus.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.3.0/RealESRGAN_x2plus.pth) (~67MB)
3. **GFPGAN v1.4**: [GFPGANv1.4.pth](https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth) (~332MB)

---

### Upscaler Engine Logic (`backend/upscaler.py`)
```python
import os
import cv2
import torch
from PIL import Image
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from gfpgan import GFPGANer

class ImageUpscaler:
    def __init__(self, models_dir="models"):
        # Auto-detect Apple Silicon Metal (mps) or Nvidia (cuda), fallback to cpu
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
            
        self.models_dir = models_dir
        self.upsampler_x4 = None
        self.upsampler_x2 = None
        self.face_enhancer = None

    def _init_upsampler(self, scale=4):
        if scale == 4 and not self.upsampler_x4:
            model_path = os.path.join(self.models_dir, "RealESRGAN_x4plus.pth")
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            self.upsampler_x4 = RealESRGANer(
                scale=4, model_path=model_path, model=model, tile=400, tile_pad=10, pre_pad=0, half=True, device=self.device
            )
        elif scale == 2 and not self.upsampler_x2:
            model_path = os.path.join(self.models_dir, "RealESRGAN_x2plus.pth")
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
            self.upsampler_x2 = RealESRGANer(
                scale=2, model_path=model_path, model=model, tile=400, tile_pad=10, pre_pad=0, half=True, device=self.device
            )

    def _init_face_enhancer(self):
        if not self.face_enhancer:
            model_path = os.path.join(self.models_dir, "GFPGANv1.4.pth")
            # Uses GFPGAN for faces and references our background upsampler for the rest
            self.face_enhancer = GFPGANer(
                model_path=model_path, upscale=1, arch='clean', channel_multiplier=2, device=self.device
            )

    def enhance(self, input_path, output_path, scale=4, face_enhance=False, output_format="png", progress_callback=None):
        """
        Runs the core enhancement.
        - Chaining: If scale is 8, run x4 upsampler, then x2 upsampler.
        - Face Enhance: Run GFPGAN on the final or intermediate image.
        """
        img = cv2.imread(input_path)
        if img is None:
            raise ValueError("Invalid image file")

        # Step 1: Base Upscaling
        if scale in (2, 4):
            self._init_upsampler(scale)
            upsampler = self.upsampler_x4 if scale == 4 else self.upsampler_x2
            # Perform enhancement
            if progress_callback: progress_callback(20, "Upscaling base textures...")
            out_img, _ = upsampler.enhance(img, outscale=scale)
        elif scale == 8:
            # Chain 4x then 2x
            self._init_upsampler(4)
            if progress_callback: progress_callback(10, "Upscaling 4x (Pass 1)...")
            out_img, _ = self.upsampler_x4.enhance(img, outscale=4)
            
            self._init_upsampler(2)
            if progress_callback: progress_callback(40, "Upscaling 2x (Pass 2)...")
            out_img, _ = self.upsampler_x2.enhance(out_img, outscale=2)
        else:
            out_img = img

        # Step 2: Face Enhancement
        if face_enhance:
            if progress_callback: progress_callback(70, "Restoring facial details...")
            self._init_face_enhancer()
            # GFPGAN works with RGB. Conversion necessary
            out_img_rgb = cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB)
            _, _, restored_img = self.face_enhancer.enhance(
                out_img_rgb, has_aligned=False, only_keep_half_face=False, paste_back=True
            )
            out_img = cv2.cvtColor(restored_img, cv2.COLOR_RGB2BGR)

        # Step 3: Save Output
        if progress_callback: progress_callback(90, "Saving enhanced image...")
        
        # Enforce output extension format
        ext = f".{output_format.lower()}"
        if not output_path.endswith(ext):
            output_path = os.path.splitext(output_path)[0] + ext
            
        cv2.imwrite(output_path, out_img)
        if progress_callback: progress_callback(100, "Processing complete!")
        return output_path
```

---

### In-Memory Async Job Queue (`backend/jobs.py`)
To handle batch uploads asynchronously without heavy Redis/Celery setups, implement a lightweight background worker loop using `asyncio.Queue` and local status dicts:
* **Job States**: `queued`, `processing`, `completed`, `failed`
* **Progress Tracking**: Dictionary mapping `job_id` -> `{ status, percent, message, filename, output_filename }`
* **Worker Loop**: A background thread/coroutine that polls the queue, calls the `ImageUpscaler`, and updates the progress dict.

---

### FastAPI API Routing (`backend/main.py`)
Provide endpoints:
1. `GET /api/health`: Return device configuration (e.g. CPU vs. MPS GPU).
2. `POST /api/jobs`: Accept multiple file uploads, add them to the queue, and return a list of generated `job_ids`.
3. `GET /api/jobs/{job_id}/status`: Standard JSON response for single job query.
4. `GET /api/jobs/stream`: SSE (`text/event-stream`) client connection. Streams realtime progress updates for a batch of jobs.
5. `GET /api/download/{job_id}`: Stream file response for the finished image.
6. `POST /api/download/zip`: Take a list of completed job IDs, package them into an in-memory zip file, and return the zip file.

---

## 4. Frontend Specifications

### Premium Design Layout (`frontend/index.html` & `frontend/style.css`)
* **Visual Theme**: Deep charcoal `#0e111a` background, electric violet glassmorphic panels, glowing progress bars.
* **Control Center**:
  * Toggle Switch for "Face Restoration (GFPGAN)" (styled in gold).
  * Radio options for Scale (2×, 4×, 8×).
  * Format selector (PNG, JPEG).
* **Upload Section**:
  * HTML5 Drag & Drop box. Animated border pulses when active. Supports file selection array.
* **Batch Progress Grid**:
  * Dynamic rows showing: Thumbnail, File Name, Progress Bar with text status, Action Button (Download/View Comparison).
* **Before/After Split Slider Dialog**:
  * An overlay screen displaying the original and processed image on top of each other.
  * A vertical dividing line that follows the cursor (pointer events) using CSS `clip-path` for instantaneous, GPU-accelerated splitting.

### Client-Side App Logic (`frontend/app.js`)
* Manages `File` arrays.
* Triggers multipart requests to `POST /api/jobs`.
* Opens an `EventSource` connection to monitor state changes.
* Connects the pointer/touch move handler for the sliding comparisons.
* Packs individual asset requests or delegates to the zip creator endpoint.

---

## 5. Automation Scripts

### `setup.sh` (Mac / Linux Setup)
```bash
#!/bin/bash
set -e

echo "=== Initializing Virtual Environment ==="
python3 -m venv venv
source venv/bin/activate

echo "=== Installing Python Packages ==="
pip install --upgrade pip
pip install -r backend/requirements.txt

echo "=== Downloading AI Model Weights ==="
mkdir -p backend/models

# Download Real-ESRGAN x4+
if [ ! -f backend/models/RealESRGAN_x4plus.pth ]; then
  curl -L -o backend/models/RealESRGAN_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
fi

# Download Real-ESRGAN x2+
if [ ! -f backend/models/RealESRGAN_x2plus.pth ]; then
  curl -L -o backend/models/RealESRGAN_x2plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.3.0/RealESRGAN_x2plus.pth
fi

# Download GFPGAN v1.4
if [ ! -f backend/models/GFPGANv1.4.pth ]; then
  curl -L -o backend/models/GFPGANv1.4.pth https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth
fi

echo "=== Setup complete! Run bash start.sh to launch the application. ==="
```

### `start.sh` (Application Launch)
```bash
#!/bin/bash
source venv/bin/activate

# Start backend in background on port 8000
echo "Starting FastAPI backend server..."
cd backend
uvicorn main:app --port 8000 --host 127.0.0.1 &
BACKEND_PID=$!

# Let backend spin up
sleep 2

# Start a simple web server for the frontend
echo "Launching static frontend server..."
cd ../frontend
python3 -m http.server 8080 --bind 127.0.0.1 &
FRONTEND_PID=$!

# Open the page
open http://localhost:8080

# Handle cleanup
cleanup() {
    echo "Shutting down servers..."
    kill $BACKEND_PID
    kill $FRONTEND_PID
}
trap cleanup EXIT

wait
```
