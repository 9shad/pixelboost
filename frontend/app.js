const API_BASE = "http://127.0.0.1:8000";

// --- CLIENT STATE STORE ---
const state = {
    jobs: {},          // job_id -> job Object { id, filename, scale, face_enhance, percent, status, message, objectUrl (original preview) }
    activeBatchIds: [], // array of job_ids currently in processing batch
    eventSource: null,  // EventSource instance
    isDragging: false   // drag-state for slider
};

// --- DOM ELEMENTS REFERENCE ---
const el = {
    gpuBadge: document.getElementById("gpu-badge"),
    gpuText: document.getElementById("gpu-text"),
    dropZone: document.getElementById("drop-zone"),
    fileInput: document.getElementById("file-input"),
    scaleRadios: document.getElementsByName("scale"),
    faceToggle: document.getElementById("face-enhance-toggle"),
    faceControls: document.getElementById("face-controls"),
    faceStrength: document.getElementById("face-strength"),
    faceStrengthVal: document.getElementById("face-strength-val"),
    conservativeToggle: document.getElementById("conservative-toggle"),
    benchmarkToggle: document.getElementById("benchmark-toggle"),
    formatSelect: document.getElementById("output-format"),
    queueEmpty: document.getElementById("queue-empty"),
    jobsList: document.getElementById("jobs-list"),
    zipBtn: document.getElementById("download-zip-btn"),
    
    // Modal controls
    modal: document.getElementById("comparison-modal"),
    modalTitle: document.getElementById("modal-title"),
    closeModalBtn: document.getElementById("close-modal-btn"),
    imgBefore: document.getElementById("image-before"),
    imgAfter: document.getElementById("image-after"),
    sliderContainer: document.getElementById("slider-container"),
    afterWrapper: document.getElementById("after-wrapper"),
    sliderHandle: document.getElementById("slider-handle")
};

// --- CORE APP INITS ---
document.addEventListener("DOMContentLoaded", () => {
    checkBackendHealth();
    loadExistingJobs();
    setupEventListeners();
    setupSseConnection();
});

// --- API COMMUNICATIONS & CONTROLLERS ---

async function loadExistingJobs() {
    try {
        const resp = await fetch(`${API_BASE}/api/jobs`);
        const data = await resp.json();
        if (data.jobs && data.jobs.length > 0) {
            state.jobs = {};
            data.jobs.forEach(job => {
                state.jobs[job.id] = {
                    id: job.id,
                    filename: job.filename,
                    scale: job.scale,
                    face_enhance: job.face_enhance,
                    percent: job.percent,
                    status: job.status,
                    message: job.message,
                    output_path: job.output_path,
                    face_strength: job.face_strength,
                    face_enhancer_type: job.face_enhancer_type,
                    conservative: job.conservative,
                    benchmark: job.benchmark,
                    output_format: job.output_format,
                    objectUrl: null
                };
            });
            Object.keys(state.jobs).forEach(jobId => renderJobRow(jobId));
            el.jobsList.classList.remove("hidden");
            updateZipButtonVisibility();
        }
    } catch (err) {
        console.warn("Could not load existing jobs:", err);
    }
}

async function checkBackendHealth() {
    try {
        const response = await fetch(`${API_BASE}/api/health`);
        const data = await response.json();
        
        // Update GPU/CPU badge indicator
        el.gpuBadge.className = "gpu-badge";
        if (data.mps_available || data.cuda_available) {
            el.gpuBadge.classList.add("GPU");
            el.gpuText.textContent = `Hardware Acceleration: ${data.device}`;
        } else {
            el.gpuBadge.classList.add("CPU");
            el.gpuText.textContent = "Running on CPU (Slow)";
        }
    } catch (err) {
        console.error("Backend health check failed:", err);
        el.gpuBadge.className = "gpu-badge CPU";
        el.gpuText.textContent = "Offline (Check backend logs)";
    }
}

function setupSseConnection() {
    if (state.eventSource) {
        state.eventSource.close();
    }
    
    state.eventSource = new EventSource(`${API_BASE}/api/jobs/stream/progress`);
    
    state.eventSource.addEventListener("job_update", (event) => {
        try {
            const data = JSON.parse(event.data);
            handleJobProgressUpdate(data);
        } catch (e) {
            console.error("Failed to parse SSE event data:", e);
        }
    });
    
    state.eventSource.onerror = (err) => {
        console.warn("SSE Connection lost. Reconnecting in 3 seconds...", err);
        state.eventSource.close();
        setTimeout(setupSseConnection, 3000);
    };
}

// --- FILE DRAG & DROP CONTROLLERS ---

function setupEventListeners() {
    // Drop zone drag styling toggles
    ["dragenter", "dragover"].forEach(eventName => {
        el.dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            el.dropZone.classList.add("dragover");
        }, false);
    });
    
    ["dragleave", "drop"].forEach(eventName => {
        el.dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            el.dropZone.classList.remove("dragover");
        }, false);
    });
    
    // File inputs detection
    el.dropZone.addEventListener("drop", (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            uploadFilesBatch(files);
        }
    });
    
    el.fileInput.addEventListener("change", (e) => {
        const files = e.target.files;
        if (files.length > 0) {
            uploadFilesBatch(files);
        }
    });

    // Close comparison modal controls
    el.closeModalBtn.addEventListener("click", hideComparisonModal);
    el.modal.addEventListener("click", (e) => {
        if (e.target === el.modal) hideComparisonModal();
    });

    // Download zip button triggers zip request
    el.zipBtn.addEventListener("click", downloadBatchAsZip);

    // Face restoration toggle → show/hide controls
    el.faceToggle.addEventListener("change", () => {
        el.faceControls.classList.toggle("hidden", !el.faceToggle.checked);
    });

    // Face strength slider → update label
    el.faceStrength.addEventListener("input", () => {
        el.faceStrengthVal.textContent = parseFloat(el.faceStrength.value).toFixed(1);
    });
}

// --- UPLOAD MULTI-PART FILES ---

async function uploadFilesBatch(files) {
    // Collect settings
    let selectedScale = 4;
    for (const r of el.scaleRadios) {
        if (r.checked) selectedScale = parseInt(r.value);
    }
    const faceEnhance = el.faceToggle.checked;
    const faceStrength = faceEnhance ? parseFloat(el.faceStrength.value) : 0.15;
    const conservative = el.conservativeToggle.checked;
    const benchmark = el.benchmarkToggle.checked;
    const outputFormat = el.formatSelect.value;
    
    const formData = new FormData();
    formData.append("scale", selectedScale);
    formData.append("face_enhance", faceEnhance);
    formData.append("face_strength", faceStrength);
    formData.append("conservative", conservative);
    formData.append("benchmark", benchmark);
    formData.append("face_enhancer_type", "codeformer");
    formData.append("output_format", outputFormat);
    
    // Validate and build local preview URLs
    const validFiles = [];
    for (const file of files) {
        if (!file.type.startsWith("image/")) {
            alert(`File "${file.name}" is not an image and will be skipped.`);
            continue;
        }
        formData.append("files", file);
        validFiles.push(file);
    }
    
    if (validFiles.length === 0) return;

    // Show processing queue list, hide empty state
    el.queueEmpty.classList.add("hidden");
    el.jobsList.classList.remove("hidden");

    try {
        const response = await fetch(`${API_BASE}/api/jobs`, {
            method: "POST",
            body: formData
        });
        
        if (!response.ok) {
            throw new Error(`Upload server error: ${response.statusText}`);
        }
        
        const data = await response.json();
        
        // Loop returned jobs and save metadata state
        data.jobs.forEach((job, index) => {
            const file = validFiles[index];
            const objectUrl = URL.createObjectURL(file);
            
            state.jobs[job.id] = {
                ...job,
                objectUrl: objectUrl,
                percent: 0,
                status: "queued",
                message: "Uploading files..."
            };
            
            state.activeBatchIds.push(job.id);
            renderJobRow(job.id);
        });
        
        // Clear input form
        el.fileInput.value = "";
        
    } catch (err) {
        console.error("Batch upload failed:", err);
        alert(`Failed to upload files: ${err.message}`);
    }
}

// --- RENDER PROCESSING QUEUE VIEWS ---

function renderJobRow(jobId) {
    const job = state.jobs[jobId];
    if (!job) return;
    
    let existingRow = document.getElementById(`job-row-${jobId}`);
    
    const scaleText = `${job.scale}×`;
    const faceBadge = job.face_enhance ? `<span class="job-badge-scale face"><i class="fa-solid fa-face-smile"></i> Face</span>` : '';
    
    const thumbSrc = job.objectUrl || 'data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" width="80" height="80" viewBox="0 0 80 80"%3E%3Crect fill="%23333" width="80" height="80"/%3E%3Ctext x="40" y="46" text-anchor="middle" fill="%23666" font-size="14" font-family="sans-serif"%3Eimg%3C/text%3E%3C/svg%3E';

    // Row skeleton template
    const rowHtml = `
        <div class="job-thumb-wrapper">
            <img src="${thumbSrc}" alt="preview" class="job-thumb">
        </div>
        <div class="job-details">
            <div class="job-info-row">
                <span class="job-name" title="${job.filename}">${job.filename}</span>
                <div>
                    <span class="job-badge-scale">${scaleText}</span>
                    ${faceBadge}
                </div>
            </div>
            <div class="progress-bar-rail">
                <div id="progress-fill-${jobId}" class="progress-bar-fill" style="width: ${job.percent}%"></div>
            </div>
            <div class="job-info-row">
                <span id="progress-msg-${jobId}" class="job-status-msg">${job.message}</span>
                <span id="progress-percent-${jobId}" class="job-percentage">${job.percent}%</span>
            </div>
        </div>
        <div id="job-actions-${jobId}" class="job-actions hidden">
            <!-- Buttons dynamically inserted based on job status -->
        </div>
    `;
    
    if (existingRow) {
        // Keep row references, update inner components only if needed
        return;
    }
    
    // Create new element
    const newRow = document.createElement("div");
    newRow.id = `job-row-${jobId}`;
    newRow.className = "job-card";
    newRow.innerHTML = rowHtml;
    
    el.jobsList.appendChild(newRow);

    // Populate action buttons for restored jobs in a terminal state
    const actions = document.getElementById(`job-actions-${jobId}`);
    const fill = document.getElementById(`progress-fill-${jobId}`);
    if (job.status === "completed") {
        fill?.classList.add("completed");
        populateActionsCompleted(jobId, actions);
    } else if (job.status === "failed") {
        fill?.classList.add("failed");
        populateActionsFailed(jobId, actions);
    }
}

function populateActionsCompleted(jobId, actions) {
    if (!actions) return;
    actions.classList.remove("hidden");
    const job = state.jobs[jobId];
    const hasLocalPreview = !!job?.objectUrl;
    const compareBtnHtml = hasLocalPreview
        ? `<button onclick="showComparisonModal('${jobId}')" class="btn-icon compare-btn" title="Compare Before/After"><i class="fa-solid fa-left-right"></i></button>`
        : '';
    actions.innerHTML = `
        ${compareBtnHtml}
        <a href="${API_BASE}/api/download/${jobId}" class="btn-icon download-btn" download title="Download"><i class="fa-solid fa-download"></i></a>
        <button onclick="restartJob('${jobId}')" class="btn-icon restart-btn" title="Reprocess"><i class="fa-solid fa-rotate"></i></button>
        <button onclick="deleteJob('${jobId}')" class="btn-icon delete-btn" title="Delete"><i class="fa-solid fa-trash-can"></i></button>
    `;
}

function populateActionsFailed(jobId, actions) {
    if (!actions) return;
    actions.classList.remove("hidden");
    actions.innerHTML = `
        <button class="btn-icon" style="color:var(--danger); border-color:var(--danger);" title="Job Failed"><i class="fa-solid fa-triangle-exclamation"></i></button>
        <button onclick="restartJob('${jobId}')" class="btn-icon restart-btn" title="Retry"><i class="fa-solid fa-rotate"></i></button>
        <button onclick="deleteJob('${jobId}')" class="btn-icon delete-btn" title="Delete"><i class="fa-solid fa-trash-can"></i></button>
    `;
}

function populateActionsProcessing(jobId, actions) {
    if (!actions) return;
    actions.classList.remove("hidden");
    actions.innerHTML = `
        <button onclick="cancelJob('${jobId}')" class="btn-icon stop-btn" title="Stop Processing"><i class="fa-solid fa-stop"></i></button>
    `;
}

function populateActionsCancelled(jobId, actions) {
    if (!actions) return;
    actions.classList.remove("hidden");
    actions.innerHTML = `
        <button class="btn-icon" style="color:var(--warning); border-color:var(--warning);" title="Cancelled"><i class="fa-solid fa-ban"></i></button>
        <button onclick="restartJob('${jobId}')" class="btn-icon restart-btn" title="Retry"><i class="fa-solid fa-rotate"></i></button>
        <button onclick="deleteJob('${jobId}')" class="btn-icon delete-btn" title="Delete"><i class="fa-solid fa-trash-can"></i></button>
    `;
}

function handleJobProgressUpdate(update) {
    const jobId = update.job_id;
    let job = state.jobs[jobId];
    
    // In case user refreshes page, re-fetch original data placeholder if missing
    if (!job) {
        job = {
            id: jobId,
            filename: update.filename,
            percent: update.percent,
            status: update.status,
            message: update.message,
            scale: 4,
            face_enhance: false,
            objectUrl: "" // No local file object preview available in new refresh session
        };
        state.jobs[jobId] = job;
        el.queueEmpty.classList.add("hidden");
        el.jobsList.classList.remove("hidden");
        renderJobRow(jobId);
    }
    
    // Update local state values
    job.percent = update.percent;
    job.status = update.status;
    job.message = update.message;
    
    // Update progress elements on-screen
    const fill = document.getElementById(`progress-fill-${jobId}`);
    const msg = document.getElementById(`progress-msg-${jobId}`);
    const pct = document.getElementById(`progress-percent-${jobId}`);
    const actions = document.getElementById(`job-actions-${jobId}`);
    
    if (fill) {
        fill.style.width = `${job.percent}%`;
        if (job.status === "completed") {
            fill.className = "progress-bar-fill completed";
        } else if (job.status === "failed") {
            fill.className = "progress-bar-fill failed";
        } else if (job.status === "cancelled") {
            fill.className = "progress-bar-fill cancelled";
        }
    }
    
    if (msg) msg.textContent = job.message;
    
    if (pct) {
        pct.textContent = `${job.percent}%`;
        if (job.status === "completed") {
            pct.className = "job-percentage completed";
        } else if (job.status === "failed") {
            pct.className = "job-percentage failed";
        } else if (job.status === "cancelled") {
            pct.className = "job-percentage cancelled";
        }
    }
    
    if (actions && job.status === "completed") {
        populateActionsCompleted(jobId, actions);
        updateZipButtonVisibility();
    } else if (actions && job.status === "failed") {
        populateActionsFailed(jobId, actions);
    } else if (actions && job.status === "processing") {
        populateActionsProcessing(jobId, actions);
    } else if (actions && (job.status === "cancelled")) {
        populateActionsCancelled(jobId, actions);
    }
}

function updateZipButtonVisibility() {
    // Check if there is at least one completed job in our list
    const completedJobs = Object.values(state.jobs).filter(j => j.status === "completed");
    if (completedJobs.length >= 1) {
        el.zipBtn.classList.remove("hidden");
    } else {
        el.zipBtn.classList.add("hidden");
    }
}

// --- BATCH ZIP DOWNLOADING ---

async function downloadBatchAsZip() {
    const completedJobIds = Object.values(state.jobs)
        .filter(j => j.status === "completed")
        .map(j => j.id);
        
    if (completedJobIds.length === 0) return;
    
    try {
        const response = await fetch(`${API_BASE}/api/download/zip`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(completedJobIds)
        });
        
        if (!response.ok) throw new Error("Failed to compile ZIP file");
        
        const blob = await response.blob();
        const downloadUrl = window.URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = downloadUrl;
        a.download = "pixelboost_upscaled.zip";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.URL.revokeObjectURL(downloadUrl);
        
    } catch (err) {
        console.error("ZIP download failed:", err);
        alert(`Zip compilation error: ${err.message}`);
    }
}

// --- CANCEL JOB ---

async function cancelJob(jobId) {
    try {
        const resp = await fetch(`${API_BASE}/api/jobs/${jobId}/cancel`, { method: "POST" });
        if (!resp.ok) throw new Error("Cancel failed");
    } catch (err) {
        console.error("Cancel job failed:", err);
    }
}

// --- RESTART / REPROCESS JOB ---

async function restartJob(jobId) {
    try {
        const resp = await fetch(`${API_BASE}/api/jobs/${jobId}/restart`, { method: "POST" });
        if (!resp.ok) throw new Error("Restart failed");
        const job = await resp.json();

        // Update existing state entry in-place (same job ID)
        const existing = state.jobs[jobId];
        state.jobs[jobId] = {
            ...(existing || {}),
            id: job.id,
            filename: job.filename,
            scale: job.scale,
            face_enhance: job.face_enhance,
            percent: 0,
            status: "queued",
            message: "Queued for reprocessing...",
            output_path: null,
            face_strength: job.face_strength,
            face_enhancer_type: job.face_enhancer_type,
            conservative: job.conservative,
            benchmark: job.benchmark,
            output_format: job.output_format,
            objectUrl: existing?.objectUrl || null
        };

        // Reset the existing row's UI immediately
        const fill = document.getElementById(`progress-fill-${jobId}`);
        if (fill) {
            fill.style.width = "0%";
            fill.className = "progress-bar-fill";
        }
        const msg = document.getElementById(`progress-msg-${jobId}`);
        if (msg) msg.textContent = "Queued for reprocessing...";
        const pct = document.getElementById(`progress-percent-${jobId}`);
        if (pct) {
            pct.textContent = "0%";
            pct.className = "job-percentage";
        }
        const actions = document.getElementById(`job-actions-${jobId}`);
        if (actions) {
            actions.classList.add("hidden");
            actions.innerHTML = "";
        }

        state.activeBatchIds.push(jobId);
        el.queueEmpty.classList.add("hidden");
        el.jobsList.classList.remove("hidden");
    } catch (err) {
        console.error("Restart job failed:", err);
        alert(`Failed to restart job: ${err.message}`);
    }
}

// --- DELETE JOB ---

async function deleteJob(jobId) {
    try {
        const resp = await fetch(`${API_BASE}/api/jobs/${jobId}`, { method: "DELETE" });
        if (!resp.ok) throw new Error("Delete failed");
        const row = document.getElementById(`job-row-${jobId}`);
        if (row) row.remove();
        delete state.jobs[jobId];
        state.activeBatchIds = state.activeBatchIds.filter(id => id !== jobId);
        updateZipButtonVisibility();
        if (Object.keys(state.jobs).length === 0) {
            el.queueEmpty.classList.remove("hidden");
            el.jobsList.classList.add("hidden");
        }
    } catch (err) {
        console.error("Delete job failed:", err);
    }
}

// --- COMPARISON SLIDER VIEW LOGIC ---

let _sliderAnimFrame = null;

function showComparisonModal(jobId) {
    const job = state.jobs[jobId];
    if (!job || job.status !== "completed") return;

    el.modalTitle.textContent = `Comparing: ${job.filename}`;

    // Store current jobId on container for zoom events
    el.sliderContainer.dataset.jobId = jobId;

    // Reset zoom and pan state
    el.sliderContainer.dataset.zoom = "1";
    el.sliderContainer.dataset.zoomX = "50";
    el.sliderContainer.dataset.zoomY = "50";
    el.sliderContainer.style.cursor = "ew-resize";
    el.imgBefore.style.transform = "";
    el.imgAfter.style.transform = "";
    el.imgBefore.style.transformOrigin = "";
    el.imgAfter.style.transformOrigin = "";
    el.imgBefore.classList.remove("zoomed");
    el.imgAfter.classList.remove("zoomed");

    // Set source paths
    el.imgBefore.src = job.objectUrl;
    el.imgAfter.src = `${API_BASE}/api/download/${jobId}`;

    el.imgBefore.onload = () => {
        // Initialize default split boundary at 50% after images load
        updateSliderSplit(50);
        setupSliderInteraction();
    };

    el.modal.classList.remove("hidden");
}

function hideComparisonModal() {
    el.modal.classList.add("hidden");
    el.imgBefore.src = "";
    el.imgAfter.src = "";
    el.imgBefore.onload = null;
    el.imgBefore.style.transform = "";
    el.imgAfter.style.transform = "";
    el.imgBefore.style.transformOrigin = "";
    el.imgAfter.style.transformOrigin = "";
    el.imgBefore.classList.remove("zoomed");
    el.imgAfter.classList.remove("zoomed");
    removeSliderInteraction();
    state.isDragging = false;
}

function updateSliderSplit(percentage) {
    if (_sliderAnimFrame) cancelAnimationFrame(_sliderAnimFrame);
    _sliderAnimFrame = requestAnimationFrame(() => {
        const clampedPct = Math.max(0, Math.min(100, percentage));
        el.afterWrapper.style.clipPath = `polygon(0 0, ${clampedPct}% 0, ${clampedPct}% 100%, 0 100%)`;
        el.sliderHandle.style.left = `${clampedPct}%`;
        _sliderAnimFrame = null;
    });
}

function setupSliderInteraction() {
    const container = el.sliderContainer;
    let panStartX = 0, panStartY = 0, panOffsetX = 0, panOffsetY = 0;
    let isPanning = false;

    const isZoomed = () => parseFloat(container.dataset.zoom || "1") > 1;

    const getZoom = () => parseFloat(container.dataset.zoom || "1");

    const handleSliderMove = (clientX) => {
        const rect = container.getBoundingClientRect();
        const x = clientX - rect.left;
        const percentage = (x / rect.width) * 100;
        updateSliderSplit(percentage);
    };

    const applyTransform = () => {
        const z = getZoom();
        const tx = panOffsetX, ty = panOffsetY;
        const t = z === 1 && tx === 0 && ty === 0
            ? ""
            : `translate(${tx}px, ${ty}px) scale(${z})`;
        el.imgBefore.style.transform = t;
        el.imgAfter.style.transform = t;
        container.style.cursor = isZoomed() ? "grab" : "ew-resize";
        el.imgBefore.classList.toggle("zoomed", isZoomed());
        el.imgAfter.classList.toggle("zoomed", isZoomed());
    };

    // --- Mouse events ---
    container.addEventListener("mousedown", (e) => {
        if (isZoomed()) {
            isPanning = true;
            state.isDragging = false;
            panStartX = e.clientX - panOffsetX;
            panStartY = e.clientY - panOffsetY;
            container.style.cursor = "grabbing";
            return;
        }
        state.isDragging = true;
        isPanning = false;
        handleSliderMove(e.clientX);
    });

    window.addEventListener("mousemove", (e) => {
        if (isPanning) {
            panOffsetX = e.clientX - panStartX;
            panOffsetY = e.clientY - panStartY;
            applyTransform();
            return;
        }
        if (!state.isDragging) return;
        handleSliderMove(e.clientX);
    });

    window.addEventListener("mouseup", () => {
        state.isDragging = false;
        isPanning = false;
        if (isZoomed()) container.style.cursor = "grab";
    });

    // --- Touch events ---
    container.addEventListener("touchstart", (e) => {
        if (isZoomed() && e.touches.length === 1) {
            isPanning = true;
            state.isDragging = false;
            panStartX = e.touches[0].clientX - panOffsetX;
            panStartY = e.touches[0].clientY - panOffsetY;
            return;
        }
        state.isDragging = true;
        isPanning = false;
        if (e.touches.length > 0) handleSliderMove(e.touches[0].clientX);
    });

    window.addEventListener("touchmove", (e) => {
        if (isPanning && e.touches.length === 1) {
            panOffsetX = e.touches[0].clientX - panStartX;
            panOffsetY = e.touches[0].clientY - panStartY;
            applyTransform();
            return;
        }
        if (!state.isDragging) return;
        if (e.touches.length > 0) handleSliderMove(e.touches[0].clientX);
    });

    window.addEventListener("touchend", () => {
        state.isDragging = false;
        isPanning = false;
    });

    // --- Zoom: scroll to zoom in/out ---
    container.addEventListener("wheel", (e) => {
        e.preventDefault();
        const rect = container.getBoundingClientRect();
        const mx = ((e.clientX - rect.left) / rect.width) * 100;
        const my = ((e.clientY - rect.top) / rect.height) * 100;
        let zoom = getZoom();
        zoom += e.deltaY > 0 ? -0.25 : 0.25;
        zoom = Math.max(1, Math.min(5, Math.round(zoom * 4) / 4));
        container.dataset.zoom = String(zoom);
        container.dataset.zoomX = String(mx);
        container.dataset.zoomY = String(my);

        if (zoom === 1) {
            panOffsetX = 0;
            panOffsetY = 0;
        }
        el.imgBefore.style.transformOrigin = `${mx}% ${my}%`;
        el.imgAfter.style.transformOrigin = `${mx}% ${my}%`;
        applyTransform();
    });

    // --- Zoom: double-click to reset ---
    container.addEventListener("dblclick", () => {
        container.dataset.zoom = "1";
        panOffsetX = 0;
        panOffsetY = 0;
        applyTransform();
    });
}

function removeSliderInteraction() {
    state.isDragging = false;
}
