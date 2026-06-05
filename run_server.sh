#!/usr/bin/env bash
# ==============================================================================
# run_server.sh — Build Docker image, start container, start Cloudflare Tunnel
#
# Usage:
#   chmod +x run_server.sh
#   ./run_server.sh              # Build image + start everything
#   ./run_server.sh --no-build   # Skip Docker build (use existing image)
# ==============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="face-recognition"
CONTAINER_NAME="face-recognition-app"
HOST_PORT=7860
TUNNEL_NAME="your-tunnel-name"   # <-- Replace with your cloudflared tunnel name
LOG_DIR="$PROJECT_DIR/logs"
LOG_FILE="$LOG_DIR/server_startup.log"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; CYAN='\033[0;36m'; NC='\033[0m'

log_info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
log_success() { echo -e "${GREEN}[OK]${NC}    $*"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $*"; }
log_step()    { echo -e "\n${CYAN}══════════════════════════════════════════${NC}"; echo -e "${CYAN}  $*${NC}"; echo -e "${CYAN}══════════════════════════════════════════${NC}"; }
log_file()    { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG_FILE"; }

NO_BUILD=false
for arg in "$@"; do
  case $arg in
    --no-build) NO_BUILD=true ;;
    *) log_warn "Unknown argument: $arg" ;;
  esac
done

mkdir -p "$LOG_DIR"
log_file "=== STARTING FACE RECOGNITION SERVER ==="

# ── Prerequisites ─────────────────────────────────────────────────────────────
log_step "Checking prerequisites"

if ! command -v docker &>/dev/null; then
  log_error "Docker not found. Install Docker Desktop."
  exit 1
fi
log_success "Docker: $(docker --version)"

if ! command -v cloudflared &>/dev/null; then
  log_warn "cloudflared not found — Cloudflare Tunnel will be skipped."
  SKIP_TUNNEL=true
else
  SKIP_TUNNEL=false
  log_success "cloudflared: $(cloudflared --version 2>&1 | head -1)"
fi

# ── Embeddings check ──────────────────────────────────────────────────────────
log_step "Checking face databases"
if [ ! -f "$PROJECT_DIR/embeddings/hog_svm.pkl" ]; then
  log_warn "Embeddings missing — building databases inside Docker (this takes a while)..."
  docker run --rm \
    -v "$PROJECT_DIR/embeddings:/app/embeddings" \
    -v "$PROJECT_DIR/data:/app/data" \
    "$IMAGE_NAME" python scripts/build_database.py
  log_success "Databases built."
else
  log_success "Embeddings found."
fi

# ── Build ─────────────────────────────────────────────────────────────────────
if [ "$NO_BUILD" = false ]; then
  log_step "Building Docker image: $IMAGE_NAME"
  docker build -t "$IMAGE_NAME" "$PROJECT_DIR" 2>&1 | tee -a "$LOG_FILE"
  log_success "Image built."
else
  log_warn "Skipping build (--no-build)"
fi

# ── Stop existing container ───────────────────────────────────────────────────
if docker ps -q --filter "name=$CONTAINER_NAME" | grep -q .; then
  log_warn "Stopping existing container '$CONTAINER_NAME'..."
  docker stop "$CONTAINER_NAME" && docker rm "$CONTAINER_NAME"
fi

# ── Start container ───────────────────────────────────────────────────────────
log_step "Starting Docker container"
docker run -d \
  --name "$CONTAINER_NAME" \
  -p "${HOST_PORT}:7860" \
  -v "$PROJECT_DIR/embeddings:/app/embeddings" \
  -v "$PROJECT_DIR/data:/app/data" \
  --restart unless-stopped \
  "$IMAGE_NAME"

log_success "Container started: $CONTAINER_NAME"
log_file "Container started."

# ── Health check ──────────────────────────────────────────────────────────────
log_step "Waiting for app to be ready (max 120s)"
MAX_WAIT=120; ELAPSED=0; INTERVAL=5

while [ $ELAPSED -lt $MAX_WAIT ]; do
  if curl -sf "http://localhost:${HOST_PORT}" > /dev/null 2>&1; then
    log_success "App is healthy! (${ELAPSED}s elapsed)"
    log_file "App healthy."
    break
  fi
  echo -n "."
  sleep $INTERVAL
  ELAPSED=$((ELAPSED + INTERVAL))
done

if [ $ELAPSED -ge $MAX_WAIT ]; then
  log_error "App did not become healthy within ${MAX_WAIT}s."
  log_error "Check logs: docker logs $CONTAINER_NAME"
  exit 1
fi

# ── Cloudflare Tunnel ─────────────────────────────────────────────────────────
if [ "$SKIP_TUNNEL" = false ]; then
  log_step "Starting Cloudflare Tunnel: $TUNNEL_NAME"
  cloudflared tunnel run "$TUNNEL_NAME" >> "$LOG_DIR/tunnel.log" 2>&1 &
  sleep 5
  log_success "Cloudflare Tunnel started in background."
  log_file "Tunnel started."
else
  log_warn "Cloudflare Tunnel skipped — app accessible locally only."
fi

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║     Face Recognition Demo — Running          ║${NC}"
echo -e "${GREEN}╠══════════════════════════════════════════════╣${NC}"
echo -e "${GREEN}║  App:    http://localhost:${HOST_PORT}              ║${NC}"
echo -e "${GREEN}║  Public: https://<your-tunnel-url>           ║${NC}"
echo -e "${GREEN}╠══════════════════════════════════════════════╣${NC}"
echo -e "${GREEN}║  Stop:   ./stop_server.sh                    ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════╝${NC}"
echo ""

log_file "=== SERVER STARTUP COMPLETE ==="
