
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
# Жёсткий пин: все замеры сделаны на 0.34.0
VLLM_VERSION="${VLLM_VERSION:-0.34.0}"
ATTN="${ATTN:-TRITON_ATTN}"
MAX_LEN="${MAX_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_BATCHED="${MAX_BATCHED:-2048}"
GPU_UTIL="${GPU_UTIL:-0.90}"
KV_DTYPE="${KV_DTYPE:-auto}"
WAIT_SECONDS="${WAIT_SECONDS:-900}"
export MAX_INFLIGHT="${MAX_INFLIGHT:-256}"
 
installed_vllm() {
  python3 -c 'from importlib.metadata import version; print(version("vllm"))' 2>/dev/null || echo none
}
 
# ---- Установка строго vllm==$VLLM_VERSION ----
CUR="$(installed_vllm)"
if [ "$CUR" != "$VLLM_VERSION" ]; then
  echo "[run] vLLM is '$CUR', need '$VLLM_VERSION'. Installing..."
  PKG="vllm==${VLLM_VERSION}"
  if [ -d "$WHEELS" ]; then
    pip install -q --no-index --find-links "$WHEELS" "$PKG" || pip install -q "$PKG"
  else
    pip install -q "$PKG"
  fi
  CUR="$(installed_vllm)"
  if [ "$CUR" != "$VLLM_VERSION" ]; then
    echo "[run] ERROR: expected vllm $VLLM_VERSION, got '$CUR'"
    exit 1
  fi
fi
echo "[run] vLLM version: $CUR"
python3 -c "import fastapi, uvicorn, httpx" 2>/dev/null || pip install -q fastapi uvicorn httpx
echo "[run] Installation completed in $(( $(date +%s) - T0 )) s"
 
# ---- Спекулятивное декодирование: ТОЛЬКО на GPU0 (порт 8001) ----
# SPEC_MODE: ngram | draft | off
SPEC_MODE="${SPEC_MODE:-ngram}"
SPEC_K="${SPEC_K:-4}"
SPEC_ARGS=()
case "$SPEC_MODE" in
  ngram)
    SPEC_ARGS=(--speculative-config
      "{\"method\":\"ngram\",\"num_speculative_tokens\":${SPEC_K},\"prompt_lookup_max\":${SPEC_LOOKUP_MAX:-4},\"prompt_lookup_min\":${SPEC_LOOKUP_MIN:-2}${SPEC_DISABLE_BATCH:+,\"disable_by_batch_size\":${SPEC_DISABLE_BATCH}}}")
    ;;
  draft)
    DRAFT_LOCAL="${DRAFT_LOCAL:-/kaggle/input/qwen3-0-6b}"
    if [ -d "$DRAFT_LOCAL" ]; then DRAFT="$DRAFT_LOCAL"; else DRAFT="${DRAFT:-Qwen/Qwen3-0.6B}"; fi
    SPEC_ARGS=(--speculative-config
      "{\"model\":\"${DRAFT}\",\"num_speculative_tokens\":${SPEC_K}}")
    ;;
  *)
    SPEC_MODE=off
    ;;
esac
if [ "$SPEC_MODE" != "off" ]; then export SPEC_BACKENDS=0; else export SPEC_BACKENDS=""; fi
export LOW_LOAD="${LOW_LOAD:-2}"
echo "[run] SPEC_MODE=$SPEC_MODE SPEC_BACKENDS=$SPEC_BACKENDS LOW_LOAD=$LOW_LOAD MAX_BATCHED=$MAX_BATCHED"
 
COMMON=(--served-model-name qwen3-8b --dtype half --quantization awq
        --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL"
        --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED"
        --enable-prefix-caching --host 127.0.0.1)
[ -n "$ATTN" ] && COMMON+=(--attention-backend "$ATTN")
[ "$KV_DTYPE" != "auto" ] && COMMON+=(--kv-cache-dtype "$KV_DTYPE")
 
PID0=""
start_gpu0() {   # аргументы: доп. флаги (например, spec)
  CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve "$MODEL" \
    "${COMMON[@]}" "$@" --port 8001 \
    > "$LOGS/vllm_gpu0.log" 2>&1 &
  PID0=$!
}
PIDR=""
start_router() {
  PORT=8000 setsid nohup python3 "$ROOT/router.py" > "$LOGS/router.log" 2>&1 &
  PIDR=$!
}
 
# GPU0: со spec (если включён)
start_gpu0 ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"}
 
# GPU1: обычный
CUDA_VISIBLE_DEVICES=1 setsid nohup vllm serve "$MODEL" \
  "${COMMON[@]}" \
  --port 8002 \
  > "$LOGS/vllm_gpu1.log" 2>&1 &
PID1=$!
 
start_router
 
SPEC_FALLBACK_DONE=0
echo "[run] Waiting for the server to become ready (up to $WAIT_SECONDS s). Logs: $LOGS"
while true; do
  ELAPSED=$(( $(date +%s) - T0 ))
  if curl -sf -o /dev/null http://127.0.0.1:8000/health; then
    if [ "${WARMUP:-1}" = "1" ] && [ -f "$ROOT/warmup.py" ]; then
      echo "[run] Warmup..."
      timeout "${WARMUP_SECONDS:-150}" python3 "$ROOT/warmup.py" \
        >> "$LOGS/warmup.log" 2>&1 || echo "[run] warmup incomplete (non-fatal)"
    fi
    echo "[run] READY in $(( $(date +%s) - T0 )) s. Server: http://127.0.0.1:8000"
    exit 0
  fi
 
  # GPU0 со spec упал на старте -> один раз перезапускаем без spec
  if [ "$SPEC_MODE" != "off" ] && [ "$SPEC_FALLBACK_DONE" = "0" ] \
     && ! kill -0 "$PID0" 2>/dev/null; then
    echo "[run] WARNING: GPU0 with spec failed to start; restarting WITHOUT spec."
    tail -n 30 "$LOGS/vllm_gpu0.log"
    cp "$LOGS/vllm_gpu0.log" "$LOGS/vllm_gpu0.spec_failed.log"
    SPEC_FALLBACK_DONE=1
    SPEC_MODE=off
    export SPEC_BACKENDS=""
    kill "$PIDR" 2>/dev/null; sleep 1
    start_router
    start_gpu0
    sleep 5
    continue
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