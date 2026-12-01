set -uo pipefail

T0=$(date +%s)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${LOGS:-/kaggle/working/logs}"
mkdir -p "$LOGS"

MODEL_LOCAL="${MODEL_LOCAL:-/kaggle/input/qwen-8b-awq}"
DRAFT_LOCAL="${DRAFT_LOCAL:-/kaggle/input/qwen3-0-6b}"
if [ -d "$MODEL_LOCAL" ]; then MODEL="$MODEL_LOCAL"; else
MODEL="${MODEL:-Qwen/Qwen3-8B-AWQ}"; fi
if [ -d "$DRAFT_LOCAL" ]; then DRAFT="$DRAFT_LOCAL"; else 
DRAFT="${DRAFT:-Qwen/Qwen3-0.6B}"; fi

WHEELS="${WHEELS:-/kaggle/input/vllm-wheels}"
VLLM_VERSION="${VLLM_VERSION:-}"
USE_SPEC="${USE_SPEC:-1}"

SPEC_TOKENS="${SPEC_TOKENS:-4}"
ATTN="${ATTN:-TRITON_ATTN}"
MAX_LEN="${MAX_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"
MAX_BATCHED="${MAX_BATCH:-4096}"
GPU_URIL="${GPU_UTIL:-0.9}"
KV_DTYPE="${KV_DTYPE:-auto}"

WAIT_SECONDS="${WAIT_SECONDS:-900}"
export MAX_INFLIGHT="${MAX_INFLIGHT:-256}"

if ! python3 -c "import vllm" 2>/dev/null; then
    echo "[run] installing vLLM..."
    PKG="vllm${VLLM_VERSION:+==$VLLM_VERSION}"
    if [ -d "$WHEELS" ]; then
        pip install -q --no-index --find-links "$WHEELS" "$PKG" || pip install -q "$PKG"
    else
        pip install -q "$PKG"
    fi
fi
python3 -c "import fastapi, uvicorn, httpx" 2>/dev/null || pip install -q fastapi uvicorn httpx
echo "[run] application have installed for $(( $(date +%s) - T0 )) c"

COMMON=(
    --served-model-name qwen3-8b --dtype half --quantization awq
    --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL"
    --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED" 
    --enable-prefix-caching --host 127.0.0.1)
[ -n "$ATTN" ] && COMMON+=(--attention-backend "$ATTN")
[ "$KV_DTYPE" != "auto" ] && COMMON+=(--kv-cache-dtype "$KV_DTYPE")

CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve "$MODEL" "${COMMON[@]}" --port 8001 \
    > "$LOGS/vllm_gpu0.log" 2>&1 &
PID0=$!

SPEC_ARGS=()
SPEC_IDX=-1
if [ "$USE_SPEC" = "1" ]; then
    SPEC_ARGS=(--speculative-config "{\"method\":\"draft_model\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$SPEC_TOKENS}")
    SPEC_IDX=1
fi

CUDA_VISIBLE_DEVICES=1 setsid nohup vllm serve "$MODEL" "${COMMON[@]}" "${SPEC_ARGS[@]}" --port 8002 \
  > "$LOGS/vllm_gpu1.log" 2>&1 &
PID1=$!

SPEC_BACKEND="$SPEC_IDX" PORT=8000 setsid nohup python3
"$ROOT/router.py" > "$LOGS/router.log" 2>&1 &
PIDR=$!

echo "[run] жду готовности (до $WAIT_SECONDS c). Логи: $LOGS"
while true; do
  ELAPSED=$(( $(date +%s) - T0 ))
  if curl -sf -o /dev/null http://127.0.0.1:8000/health; then
    echo "[run] ГОТОВО за ${ELAPSED} c. Сервер: http://127.0.0.1:8000"
    exit 0
  fi
  for p in "$PID0" "$PID1" "$PIDR"; do
    if ! kill -0 "$p" 2>/dev/null; then
      echo "[run] ОШИБКА: процесс $p упал. Последние строки логов:"
      tail -n 30 "$LOGS"/*.log
      exit 1
    fi
  done
  if [ "$ELAPSED" -gt "$WAIT_SECONDS" ]; then
    echo "[run] ОШИБКА: за ${WAIT_SECONDS} c сервер не поднялся. Последние строки логов:"
    tail -n 30 "$LOGS"/*.log
    exit 1
  fi
  sleep 5
done