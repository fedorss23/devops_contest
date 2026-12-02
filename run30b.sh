#!/usr/bin/env bash
set -uo pipefail

T0=$(date +%s)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${LOGS:-/kaggle/working/logs}"
DRY_RUN="${DRY_RUN:-0}"
[ "$DRY_RUN" = "1" ] || mkdir -p "$LOGS"

CFG_FILE="${CONFIG:-$ROOT/config_30b.env}"
if [ -f "$CFG_FILE" ]; then
  while IFS='=' read -r k v; do
    k="${k//[[:space:]]/}"
    case "$k" in ""|\#*) continue ;; esac
    [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    v="${v%%#*}"; v="${v%"${v##*[![:space:]]}"}"; v="${v#"${v%%[![:space:]]*}"}"; v="${v%\"}"; v="${v#\"}"
    [ -z "${!k+x}" ] && export "$k=$v"
  done < "$CFG_FILE"
fi

MODEL_LOCAL="${MODEL_LOCAL:-/kaggle/input/qwen3-30b-a3b-gptq-int4}"
if [ -d "$MODEL_LOCAL" ]; then MODEL="$MODEL_LOCAL"; else MODEL="${MODEL:-Qwen/Qwen3-30B-A3B-GPTQ-Int4}"; fi
WHEELS="${WHEELS:-/kaggle/input/vllm-wheels}"
VLLM_VERSION="${VLLM_VERSION:-}"
PARALLEL="${PARALLEL:-pp}"
ATTN="${ATTN:-TRITON_ATTN}"
MAX_LEN="${MAX_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_BATCHED="${MAX_BATCHED:-4096}"
GPU_UTIL="${GPU_UTIL:-0.90}"
KV_DTYPE="${KV_DTYPE:-auto}"
QUANT="${QUANT:-}"
ASYNC_SCHED="${ASYNC_SCHED:-0}"
CG_SIZES="${CG_SIZES:-}"
DISABLE_CUSTOM_AR="${DISABLE_CUSTOM_AR:-0}"
USE_ROUTER="${USE_ROUTER:-1}"
WAIT_SECONDS="${WAIT_SECONDS:-900}"
SERVED_NAMES="${SERVED_NAMES:-qwen3-30b-a3b qwen3-8b}"
export MAX_INFLIGHT="${MAX_INFLIGHT:-256}"
export MODEL_NAME="${MODEL_NAME:-qwen3-30b-a3b}"
export MODEL_ALIASES="${MODEL_ALIASES:-qwen3-8b}"

case "$PARALLEL" in
  pp) PAR_ARGS=(--pipeline-parallel-size 2) ;;
  tp) PAR_ARGS=(--tensor-parallel-size 2) ;;
  ep) PAR_ARGS=(--tensor-parallel-size 2 --enable-expert-parallel) ;;
  *)  echo "[run30] Unknown PARALLEL=$PARALLEL (expected pp, tp, or ep)"; exit 2 ;;
esac

if [ "$DRY_RUN" != "1" ]; then
  if ! python3 -c "import vllm" 2>/dev/null; then
    echo "[run30] Installing vLLM..."
    PKG="vllm${VLLM_VERSION:+==$VLLM_VERSION}"
    if [ -d "$WHEELS" ]; then
      pip install -q --no-index --find-links "$WHEELS" "$PKG" || pip install -q "$PKG"
    else
      pip install -q "$PKG"
    fi
  fi
  python3 -c "import fastapi, uvicorn, httpx" 2>/dev/null || pip install -q fastapi uvicorn httpx
  echo "[run30] Installation completed in $(( $(date +%s) - T0 )) s"
fi

NAMES=($SERVED_NAMES)
VLLM_PORT=8001
[ "$USE_ROUTER" = "1" ] || VLLM_PORT=8000

ARGS=(serve "$MODEL" --served-model-name "${NAMES[@]}" --dtype half
      "${PAR_ARGS[@]}" --distributed-executor-backend mp
      --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL"
      --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED"
      --enable-prefix-caching --host 127.0.0.1 --port "$VLLM_PORT")
[ -n "$ATTN" ]                  && ARGS+=(--attention-backend "$ATTN")
[ -n "$QUANT" ]                 && ARGS+=(--quantization "$QUANT")
[ "$KV_DTYPE" != "auto" ]       && ARGS+=(--kv-cache-dtype "$KV_DTYPE")
[ "$ASYNC_SCHED" = "1" ]        && ARGS+=(--async-scheduling)
[ "$DISABLE_CUSTOM_AR" = "1" ]  && ARGS+=(--disable-custom-all-reduce)
[ -n "$CG_SIZES" ]              && ARGS+=(--compilation-config "{\"cudagraph_capture_sizes\":[$CG_SIZES]}")

if [ "$DRY_RUN" = "1" ]; then
  echo "vllm ${ARGS[*]}"
  [ "$USE_ROUTER" = "1" ] && echo "BACKENDS=http://127.0.0.1:8001 SPEC_BACKEND=-1 MAX_INFLIGHT=$MAX_INFLIGHT MODEL_NAME=$MODEL_NAME python3 $ROOT/router.py"
  exit 0
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn
setsid nohup vllm "${ARGS[@]}" > "$LOGS/vllm_30b.log" 2>&1 &
PIDV=$!

PIDR=""
if [ "$USE_ROUTER" = "1" ]; then
  BACKENDS="http://127.0.0.1:8001" SPEC_BACKEND=-1 PORT=8000 \
    setsid nohup python3 "$ROOT/router.py" > "$LOGS/router.log" 2>&1 &
  PIDR=$!
fi

echo "[run30] PARALLEL=$PARALLEL, waiting for the server to become ready (up to $WAIT_SECONDS s). Logs: $LOGS"
while true; do
  ELAPSED=$(( $(date +%s) - T0 ))
  if curl -sf -o /dev/null http://127.0.0.1:8000/health; then
    echo "[run30] READY in ${ELAPSED} s. Server: http://127.0.0.1:8000"
    exit 0
  fi
  for p in "$PIDV" $PIDR; do
    if ! kill -0 "$p" 2>/dev/null; then
      echo "[run30] ERROR: Process $p has crashed. Last log lines:"
      tail -n 40 "$LOGS"/*.log
      exit 1
    fi
  done
  if [ "$ELAPSED" -gt "$WAIT_SECONDS" ]; then
    echo "[run30] ERROR: Server failed to start within ${WAIT_SECONDS} s. Last log lines:"
    tail -n 40 "$LOGS"/*.log
    exit 1
  fi
  sleep 5
done