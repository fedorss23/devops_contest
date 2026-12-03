set -uo pipefail

T0=$(date +%s)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${LOGS:-/kaggle/working/logs}"

if [ "${MODEL_SIZE:-8b}" = "30b" ]; then
  exec bash "$ROOT/run30b.sh"
fi
mkdir -p "$LOGS"

CFG_FILE="${CONFIG:-$ROOT/.8b.env}"
if [ -f "$CFG_FILE" ]; then
   while IFS='=' read -r k v; do
    k="${k//[[:space:]]/}"
    case "$k" in ""|\#*) continue ;; esac
    [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    v="${v%%#*}"
    v="${v%"${v##*[![:space:]]}"}"
    v="${v#"${v%%[![:space:]]*}"}"
    v="${v%\"}"
    v="${v#\"}"

    if [[ ! -v $k ]]; then
      export "$k=$v"
    fi
  done < "$CFG_FILE"
fi


MODEL_LOCAL="${MODEL_LOCAL:-/kaggle/input/qwen3-8b-awq}"
if [ -d "$MODEL_LOCAL" ]; then MODEL="$MODEL_LOCAL"; else MODEL="${MODEL:-Qwen/Qwen3-8B-AWQ}"; fi

WHEELS="${WHEELS:-/kaggle/input/vllm-wheels}"
VLLM_VERSION="${VLLM_VERSION:-}"      
ATTN="${ATTN:-TRITON_ATTN}"                     
MAX_LEN="${MAX_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"
MAX_BATCHED="${MAX_BATCHED:-4096}"
GPU_UTIL="${GPU_UTIL:-0.90}"
KV_DTYPE="${KV_DTYPE:-auto}"                    
WAIT_SECONDS="${WAIT_SECONDS:-900}"           
SPEC_BACKENDS="${SPEC_BACKENDS:-1}"
LOW_LOAD="${LOW_LOAD:-2}"
SPEC_MODEL="${SPEC_MODEL:-Qwen/Qwen3-0.6B}"
SPEC_TOKENS="${SPEC_TOKENS:-4}"
SPEC_GPU_UTIL="${SPEC_GPU_UTIL:-0.85}"

export SPEC_BACKENDS
export LOW_LOAD
export MAX_INFLIGHT="${MAX_INFLIGHT:-256}"

if ! python3 -c "import vllm" 2>/dev/null; then
  echo "[run] Installing vLLM..."
  PKG="vllm${VLLM_VERSION:+==$VLLM_VERSION}"
  if [ -d "$WHEELS" ]; then
    pip install -q --no-index --find-links "$WHEELS" "$PKG" || pip install -q "$PKG"
  else
    pip install -q "$PKG"
  fi
fi
python3 -c "import fastapi, uvicorn, httpx" 2>/dev/null || pip install -q fastapi uvicorn httpx
echo "[run] Installation completed in $(( $(date +%s) - T0 )) s"

COMMON=(
  --served-model-name qwen3-8b
  --dtype half
  --quantization awq
  --max-model-len "$MAX_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_BATCHED"
  --enable-prefix-caching
  --host 127.0.0.1
)

[ -n "$ATTN" ] && COMMON+=(--attention-backend "$ATTN")

[ "$KV_DTYPE" != "auto" ] && \
  COMMON+=(--kv-cache-dtype "$KV_DTYPE")

CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve "$MODEL" \
  "${COMMON[@]}" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --port 8001 \
  > "$LOGS/vllm_gpu0.log" 2>&1 &

PID0=$!

SPEC_CONFIG="{\"method\":\"draft_model\",\"model\":\"$SPEC_MODEL\",\"num_speculative_tokens\":$SPEC_TOKENS}"

CUDA_VISIBLE_DEVICES=1 setsid nohup vllm serve "$MODEL" \
  "${COMMON[@]}" \
  --gpu-memory-utilization "$SPEC_GPU_UTIL" \
  --speculative-config "$SPEC_CONFIG" \
  --port 8002 \
  > "$LOGS/vllm_gpu1.log" 2>&1 &

PID1=$!

PORT=8000 setsid nohup python3 "$ROOT/router.py" \
  > "$LOGS/router.log" 2>&1 &
PIDR=$!

echo "[run] Waiting for the server to become ready (up to $WAIT_SECONDS s). Logs: $LOGS"
while true; do
  ELAPSED=$(( $(date +%s) - T0 ))
  if curl -sf -o /dev/null http://127.0.0.1:8000/health; then
    echo "[run] READY in ${ELAPSED} s. Server: http://127.0.0.1:8000"
    exit 0
  fi
  for p in "$PID0" "$PID1" "$PIDR"; do
    if ! kill -0 "$p" 2>/dev/null; then
      echo "[run] ERROR: Process $p has crashed. Last log lines:"
      tail -n 30 "$LOGS"/*.log
      exit 1
    fi
  done
  if [ "$ELAPSED" -gt "$WAIT_SECONDS" ]; then
    echo "[run] ERROR: Server failed to start within ${WAIT_SECONDS} s. Last log lines:"
    tail -n 30 "$LOGS"/*.log
    exit 1
  fi
  sleep 5
done