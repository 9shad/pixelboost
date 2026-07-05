#!/bin/bash

# Resolve script directory to enable calling from any CWD path
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

echo "============================================="
echo "  PixelBoost — AI Upscaler Launcher          "
echo "============================================="

# Check virtual environment exists
if [ ! -d "venv" ]; then
  echo "Error: Virtual environment (venv) not found. Run 'bash setup.sh' first."
  exit 1
fi

source venv/bin/activate

# Use the venv's own Python (not system python3)
PYTHON="$(dirname "$(command -v activate)")/python"
if [ ! -x "$PYTHON" ]; then
  PYTHON="venv/bin/python"
fi

BACKEND_LOG="backend/server.log"

# 1. Start FastAPI backend (port 8000)
echo "--> Starting FastAPI backend on port 8000..."
$PYTHON -m uvicorn backend.main:app --port 8000 --host 127.0.0.1 > "$BACKEND_LOG" 2>&1 &
BACKEND_PID=$!

# Wait for backend to be ready (initial model load can take a while)
echo "    Loading AI models (may take 10-30s on first run)..."
for i in $(seq 1 30); do
  if kill -0 $BACKEND_PID 2>/dev/null; then
    if curl -sf http://127.0.0.1:8000/api/health > /dev/null 2>&1; then
      echo "    Backend ready."
      break
    fi
  else
    echo "Error: FastAPI backend failed to start."
    echo "       Check $BACKEND_LOG for details."
    tail -20 "$BACKEND_LOG"
    exit 1
  fi
  sleep 1
done

# If we exhausted the loop without the backend being ready
if ! kill -0 $BACKEND_PID 2>/dev/null; then
  echo "Error: Backend process died. Check $BACKEND_LOG"
  tail -20 "$BACKEND_LOG"
  exit 1
fi

# 2. Start Frontend static web server (port 8080)
echo "--> Starting Frontend server on port 8080..."
cd frontend
$PYTHON -m http.server 8080 --bind 127.0.0.1 &
FRONTEND_PID=$!
cd ..

sleep 1
if ! kill -0 $FRONTEND_PID 2>/dev/null; then
  echo "Error: Frontend server failed to start. Port 8080 might be in use."
  kill $BACKEND_PID 2>/dev/null
  exit 1
fi

# 3. Open browser
echo "--> Launching http://localhost:8080 in default browser..."
open http://localhost:8080

echo "============================================="
echo "  PixelBoost is running!                     "
echo "  Press Ctrl+C in this terminal to shut down."
echo "============================================="

# Graceful cleanup wrapper on SIGINT / SIGTERM / EXIT
cleanup() {
    echo ""
    echo "--> Stopping servers..."
    kill $BACKEND_PID 2>/dev/null
    kill $FRONTEND_PID 2>/dev/null
    echo "    Goodbye!"
}

trap cleanup SIGINT SIGTERM EXIT

# Keep script running to maintain child processes
wait
