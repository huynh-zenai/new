#!/bin/bash
set -e

export PATH=/opt/conda/bin:$PATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_CONFIG="$(cd "$SCRIPT_DIR/.." && pwd)/configuration.yaml"

if [ -n "${CONFIG_FILE:-}" ]; then
    CONFIG="$CONFIG_FILE"
elif [ -f "$REPO_CONFIG" ]; then
    CONFIG="$REPO_CONFIG"
else
    CONFIG="/workspace/configuration.yaml"
fi
export CONFIG_FILE="$CONFIG"

read_cfg() {
    python3 -c "
import yaml, sys
cfg = yaml.safe_load(open('$CONFIG'))
s = cfg.get('sglang', {})
print(s.get('$1', '$2'))
"
}

is_enabled() {
    case "$1" in
        true|1|yes|on) return 0 ;;
        *) return 1 ;;
    esac
}

MODEL=$(read_cfg model_path "Qwen/Qwen3.5-397B-A17B-FP8")
TP=$(read_cfg tp 4)
PORT=$(read_cfg port 30000)
HOST=$(read_cfg host "0.0.0.0")
CONFIGURED_CACHE_ROOT=$(read_cfg cache_root "")
MEM_FRAC=$(read_cfg mem_fraction_static 0.80)
MAX_REQ=$(read_cfg max_running_requests 1)
CTX_LEN=$(read_cfg context_len 8192)
CUDA_GRAPH_MAX_BS=$(read_cfg cuda_graph_max_bs 1)

ENABLE_TORCH_COMPILE=$(read_cfg enable_torch_compile false | tr '[:upper:]' '[:lower:]')
NCCL_P2P_DISABLE_CFG=$(read_cfg nccl_p2p_disable false | tr '[:upper:]' '[:lower:]')
NCCL_P2P_LEVEL_CFG=$(read_cfg nccl_p2p_level NVL)
DISABLE_CUDA_GRAPH=$(read_cfg disable_cuda_graph false | tr '[:upper:]' '[:lower:]')
DEEPGEMM_MIN_DIM=$(read_cfg deepgemm_min_dim 2048)
DISABLE_JIT_DEEPGEMM=$(read_cfg disable_jit_deepgemm false | tr '[:upper:]' '[:lower:]')
DISABLE_BATCH_INVARIANT_MM_DEEPGEMM=$(read_cfg disable_batch_invariant_mm_deepgemm false | tr '[:upper:]' '[:lower:]')
ENABLE_BATCH_INVARIANT_MM_FALLBACK_VARIANT=$(read_cfg enable_batch_invariant_mm_fallback_variant false | tr '[:upper:]' '[:lower:]')
DISABLE_CUSTOM_ALL_REDUCE=$(read_cfg disable_custom_all_reduce true | tr '[:upper:]' '[:lower:]')

# GPU benchmark thresholds for a single 4-GPU H200 SXM SGLang worker.
export BENCHMARK_GPU_COUNT=${BENCHMARK_GPU_COUNT:-$TP}
export BENCHMARK_MIN_VRAM_GB=134
export BENCHMARK_MIN_TFLOPS=40

if [ -n "$CONFIGURED_CACHE_ROOT" ]; then
    CACHE_ROOT="$CONFIGURED_CACHE_ROOT"
elif [ -d /ephemeral ] && [ -w /ephemeral ]; then
    CACHE_ROOT="/ephemeral/404-gen-cache"
else
    CACHE_ROOT="/tmp/404-gen-cache"
fi

HF_HOME_DIR="$CACHE_ROOT/huggingface"
HF_HUB_CACHE_DIR="$HF_HOME_DIR/hub"
HF_XET_CACHE_DIR="$HF_HOME_DIR/xet"
TRANSFORMERS_CACHE_DIR="$CACHE_ROOT/transformers"
XDG_CACHE_HOME_DIR="$CACHE_ROOT/xdg"
TMP_DIR="$CACHE_ROOT/tmp"

mkdir -p "$HF_HOME_DIR" "$HF_HUB_CACHE_DIR" "$HF_XET_CACHE_DIR" \
    "$TRANSFORMERS_CACHE_DIR" "$XDG_CACHE_HOME_DIR" "$TMP_DIR"

export HF_HOME="$HF_HOME_DIR"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE_DIR"
export HF_HUB_CACHE="$HF_HUB_CACHE_DIR"
export HF_XET_CACHE="$HF_XET_CACHE_DIR"
export TRANSFORMERS_CACHE="$TRANSFORMERS_CACHE_DIR"
export XDG_CACHE_HOME="$XDG_CACHE_HOME_DIR"
export TMPDIR="$TMP_DIR"

CUDA_GRAPH_FLAG=""
TORCH_COMPILE_FLAG=""
CUSTOM_ALL_REDUCE_FLAG=""

if is_enabled "$DISABLE_CUDA_GRAPH"; then
    CUDA_GRAPH_FLAG="--disable-cuda-graph"
    echo "CUDA graph disabled for compatibility"
fi

if is_enabled "$ENABLE_TORCH_COMPILE"; then
    TORCH_COMPILE_FLAG="--enable-torch-compile"
    echo "Torch compile enabled"
fi

if is_enabled "$DISABLE_CUSTOM_ALL_REDUCE"; then
    CUSTOM_ALL_REDUCE_FLAG="--disable-custom-all-reduce"
    echo "Custom all-reduce disabled; using NCCL fallback"
fi

if is_enabled "$NCCL_P2P_DISABLE_CFG"; then
    export NCCL_P2P_DISABLE=1
    echo "NCCL P2P disabled by configuration"
else
    unset NCCL_P2P_DISABLE
    export NCCL_P2P_LEVEL="$NCCL_P2P_LEVEL_CFG"
    echo "NCCL P2P enabled (level=$NCCL_P2P_LEVEL)"
fi
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

if is_enabled "$DISABLE_JIT_DEEPGEMM"; then
    export SGLANG_ENABLE_JIT_DEEPGEMM=0
    export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
    echo "DeepGEMM JIT disabled"
else
    export SGLANG_ENABLE_JIT_DEEPGEMM=1
fi

if is_enabled "$DISABLE_BATCH_INVARIANT_MM_DEEPGEMM"; then
    export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0
    echo "Batch-invariant MM DeepGEMM disabled"
else
    export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=1
fi

if is_enabled "$ENABLE_BATCH_INVARIANT_MM_FALLBACK_VARIANT"; then
    export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT=1
    echo "Batch-invariant MM fallback-variant path enabled"
else
    export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT=0
fi
export SGL_USE_DEEPGEMM_BMM=0
export SGLANG_USE_DEEPGEMM_BMM=0
export SGLANG_DEEPGEMM_MIN_DIM="$DEEPGEMM_MIN_DIM"

echo "=== Starting SGLang server for 397B on 4 GPUs ==="
echo "config=$CONFIG"
echo "model=$MODEL"
echo "tp=$TP"
echo "port=$PORT"
echo "cache_root=$CACHE_ROOT"
echo "benchmark_gpu_count=$BENCHMARK_GPU_COUNT"
echo "SGLANG_DEEPGEMM_MIN_DIM=$SGLANG_DEEPGEMM_MIN_DIM"
echo "SGLANG_ENABLE_JIT_DEEPGEMM=$SGLANG_ENABLE_JIT_DEEPGEMM"
echo "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=$SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"
echo "disable_custom_all_reduce=$DISABLE_CUSTOM_ALL_REDUCE"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
SGLANG_DISABLE_CUDNN_CHECK=1 \
SGLANG_ENABLE_JIT_DEEPGEMM="$SGLANG_ENABLE_JIT_DEEPGEMM" \
SGLANG_JIT_DEEPGEMM_PRECOMPILE="${SGLANG_JIT_DEEPGEMM_PRECOMPILE:-0}" \
SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM="$SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM" \
SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT="$SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT" \
SGLANG_DEEPGEMM_MIN_DIM="$SGLANG_DEEPGEMM_MIN_DIM" \
SGL_USE_DEEPGEMM_BMM="$SGL_USE_DEEPGEMM_BMM" \
SGLANG_USE_DEEPGEMM_BMM="$SGLANG_USE_DEEPGEMM_BMM" \
python -m sglang.launch_server \
    --model-path "$MODEL" \
    --port "$PORT" \
    --host "$HOST" \
    --tp "$TP" \
    --mem-fraction-static "$MEM_FRAC" \
    --max-running-requests "$MAX_REQ" \
    --context-length "$CTX_LEN" \
    --schedule-policy fcfs \
    --chunked-prefill-size 4096 \
    --cuda-graph-max-bs "$CUDA_GRAPH_MAX_BS" \
    $CUDA_GRAPH_FLAG \
    $TORCH_COMPILE_FLAG \
    $CUSTOM_ALL_REDUCE_FLAG &
    
SGLANG_PID=$!

echo "Waiting for SGLang to be ready..."
until curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; do
    if ! kill -0 $SGLANG_PID 2>/dev/null; then
        echo "ERROR: SGLang process died unexpectedly"
        exit 1
    fi
    sleep 5
done

echo "=== SGLang ready ==="
echo "=== Starting 404-GEN pipeline service ==="

exec python serve.py
