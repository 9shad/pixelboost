#!/bin/bash
set -e

# Resolve script directory to enable calling from any CWD path
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

echo "============================================="
echo "  PixelBoost — AI Upscaler Local Setup       "
echo "============================================="

# ------------------------------------------------------------------
# 0. Find a compatible Python (3.10 – 3.12)
# ------------------------------------------------------------------
PYTHON=""
for candidate in python3.12 python3.11 python3.10; do
  if command -v "$candidate" &>/dev/null; then
    PYTHON=$(command -v "$candidate")
    break
  fi
done

if [ -z "$PYTHON" ]; then
  # Fallback: check if default python3 is in range
  if command -v python3 &>/dev/null; then
    ver=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null)
    case "$ver" in
      3.10|3.11|3.12) PYTHON=$(command -v python3) ;;
    esac
  fi
fi

if [ -z "$PYTHON" ]; then
  echo "Error: Python 3.10, 3.11, or 3.12 is required."
  echo "       Install it with:  brew install python@3.12"
  exit 1
fi

echo "  Using Python: $($PYTHON --version)"

# ------------------------------------------------------------------
# 1. Create Virtual Environment
# ------------------------------------------------------------------
echo "--> Creating Python Virtual Environment (venv)..."
if [ ! -d "venv" ]; then
  $PYTHON -m venv venv
  echo "    Virtual environment created."
else
  echo "    Virtual environment already exists."
fi

# Activate virtual environment
source venv/bin/activate

# ------------------------------------------------------------------
# 2. Install Dependencies
# ------------------------------------------------------------------
echo "--> Installing backend dependencies from requirements.txt..."
pip install --upgrade pip -q
pip install -r backend/requirements.txt

# Remove the GUI opencv-python if it got pulled in transitively (conflicts with headless)
pip uninstall -y opencv-python 2>/dev/null || true

# Remove the PyPI 'codeformer' package if installed (conflicts with basicsr; we define the arch in upscaler.py)
pip uninstall -y codeformer 2>/dev/null || true

# Run comprehensive patch script (fixes basicsr + gfpgan auto-scanning, copies missing files, fixes functional_tensor)
python3 backend/patch_basicsr.py

# ------------------------------------------------------------------
# 3. Download Model Weights
# ------------------------------------------------------------------
echo "--> Downloading AI Model weights..."
mkdir -p backend/models

download_model() {
  local name=$1 url=$2
  local path="backend/models/$name"
  if [ -f "$path" ] && [ "$(stat -f%z "$path" 2>/dev/null || stat -c%s "$path" 2>/dev/null)" -gt 65536 ]; then
    echo "    $name already downloaded."
    return 0
  fi
  echo "    Downloading $name..."
  curl -fsSL -o "$path" "$url" || { echo "    Failed to download $name"; exit 1; }
  # Validate size
  local size
  size=$(stat -f%z "$path" 2>/dev/null || stat -c%s "$path" 2>/dev/null)
  if [ "$size" -lt 65536 ]; then
    echo "    Downloaded $name is too small ($size bytes) — the URL may be stale."
    rm -f "$path"
    exit 1
  fi
}

download_model "RealESRGAN_x4plus.pth"          "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
download_model "RealESRGAN_x2plus.pth"          "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
download_model "realesr-general-x4v3.pth"       "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
download_model "GFPGANv1.4.pth"                 "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
download_model "codeformer.pth"                 "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth"


# ------------------------------------------------------------------
# 4. Vulkan Binary (Intel Macs only)
# ------------------------------------------------------------------
ARCH=$(uname -m)
OS=$(uname -s)

if [ "$OS" = "Darwin" ] && [ "$ARCH" = "x86_64" ]; then
  echo "--> Intel Mac detected. Setting up Vulkan GPU acceleration..."
  mkdir -p backend/bin
  VULKAN_BIN="backend/bin/realesrgan-ncnn-vulkan"

  if [ ! -f "$VULKAN_BIN" ]; then
    echo "    Downloading Vulkan macOS binary..."
    curl -fsSL -o backend/bin/realesrgan-vulkan.zip \
      "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip"

    # Validate zip (must start with PK)
    if [ "$(head -c 2 backend/bin/realesrgan-vulkan.zip)" != "PK" ]; then
      echo "    Vulkan download is not a valid zip file. Skipping."
      rm -f backend/bin/realesrgan-vulkan.zip
    else
      unzip -q -o backend/bin/realesrgan-vulkan.zip -d backend/bin/
      rm backend/bin/realesrgan-vulkan.zip
      chmod +x "$VULKAN_BIN"
      echo "    Vulkan GPU acceleration configured."
    fi
  else
    echo "    Vulkan binary already installed."
  fi
fi

echo "============================================="
echo "  Setup complete! Run 'bash start.sh' to start."
echo "============================================="
