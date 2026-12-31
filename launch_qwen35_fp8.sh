#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="0"
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_dir="${MODEL_DIR:?请设置 MODEL_DIR 指向本地 Qwen3.5 FP8 模型目录}"
python_bin="${PYTHON_BIN:-python3}"
port="${PORT:-30000}"

fail() { printf '错误：%s\n' "$*" >&2; exit 1; }

command -v -- "$python_bin" >/dev/null || \
    fail "找不到 Python：$python_bin。请用 PYTHON_BIN 指定匹配的 Python 环境。"
[[ -r "$repo_dir/python/sglang/launch_server.py" ]] || fail "找不到本地 SGLang 源码：$repo_dir"
for name in config.json tokenizer.json model.safetensors.index.json; do
    [[ -r "$model_dir/$name" ]] || fail "无法读取 $model_dir/$name"
done

export PYTHONPATH="$repo_dir/python"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

cuda_dir=$("$python_bin" -B -P - "$repo_dir" <<'PY'
import importlib.util
from pathlib import Path
import sys
import sysconfig

expected = (Path(sys.argv[1]) / "python/sglang/launch_server.py").resolve()
spec = importlib.util.find_spec("sglang.launch_server")
if spec is None or spec.origin is None or Path(spec.origin).resolve() != expected:
    raise SystemExit(f"SGLang 入口未指向 {expected}：{spec}")
if importlib.util.find_spec("meteorjson") is None:
    raise SystemExit("缺少 meteorjson")
print(Path(sysconfig.get_path("purelib")) / "nvidia/cu13")
PY
) || fail "请检查本地仓库路径，或用 PYTHON_BIN 指定匹配的环境。"
if [[ -x "$cuda_dir/bin/nvcc" ]]; then
    export CUDA_HOME="$cuda_dir"
    export PATH="$cuda_dir/bin:$PATH"
    export LIBRARY_PATH="$cuda_dir/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$cuda_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export TRTLLM_DG_NVCC_COMPILER="${TRTLLM_DG_NVCC_COMPILER:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}"

printf 'SGLang: %s | Python: %s | CUDA_VISIBLE_DEVICES=%s | http://127.0.0.1:%s\n' \
    "$repo_dir" "$python_bin" "$CUDA_VISIBLE_DEVICES" "$port"
exec "$python_bin" -B -P -m sglang.launch_server \
    --model-path "$model_dir" \
    --load-format safetensors \
    --served-model-name ime-qwen35-fp8 \
    --quantization fp8 \
    --fp8-gemm-backend flashinfer_deepgemm \
    --attention-backend fa3 \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --mamba-radix-cache-strategy extra_buffer \
    --page-size 64 \
    --enable-int8-mamba-checkpoint \
    --int8-mamba-ckpt-size 1024 \
    --cuda-graph-backend-decode full \
    --cuda-graph-max-bs-decode 128 \
    --cuda-graph-backend-prefill breakable \
    --cuda-graph-max-bs-prefill 32 \
    --schedule-policy lpm \
    --chunked-prefill-size 8192 \
    --max-prefill-tokens 16384 \
    --enable-metrics \
    --enable-cache-report \
    --trust-remote-code \
    --tp-size 1 \
    --host 127.0.0.1 --port "$port" \
    --context-length 2048 \
    --mem-fraction-static 0.75 \
    --moe-runner-backend hpc_ops \
    --max-running-requests 16 \
    --watchdog-timeout 1200 \
    --disable-multimodal \
    --speculative-algorithm HISTORY \
    "$@"