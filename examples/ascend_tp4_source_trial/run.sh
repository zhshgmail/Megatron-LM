#!/usr/bin/env bash
set -Eeuo pipefail

if (( $# != 3 )); then
    echo "Usage: bash run.sh DATA_DIR WHEEL_DIR NEW_OUTPUT_DIR" >&2
    exit 2
fi

kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data=$(realpath -e -- "$1")
wheels=$(realpath -e -- "$2")
output=$(realpath -m -- "$3")
: "${PYTHON:=/usr/local/python3.12.13/bin/python3}"
if [[ ${PORT_PREFLIGHT_ONLY:-0} != 1 ]]; then
    : "${MASTER_PORT:?Provide the parent-assigned rendezvous port}"
    : "${ASCEND_RT_VISIBLE_DEVICES:?Provide the four assigned devices}"
    export MASTER_PORT ASCEND_RT_VISIBLE_DEVICES
fi
vendor_pythonpath=${CANN_VENDOR_PYTHONPATH:-}
for required in indexed/{train,validation,test}_text_document.{bin,idx} tokenizer/{vocab.json,merges.txt}; do
    test -s "$data/$required" || { echo "Missing data file $data/$required" >&2; exit 2; }
done
mkdir -p -- "$output"
if [[ -n $(find "$output" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    echo "Output directory must be empty: $output" >&2
    exit 2
fi
exec > >(tee "$output/run.log") 2>&1

export PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache"
export ASCEND_PROCESS_LOG_PATH="$output/ascend-logs"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export NCCL_ALGO=Ring HCCL_DETERMINISTIC=true NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN
export PYTHONPATH="$vendor_pythonpath"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$ASCEND_PROCESS_LOG_PATH"
(cd "$data" && sha256sum indexed/{train,validation,test}_text_document.{bin,idx} \
    tokenizer/{vocab.json,merges.txt}) > "$output/data.sha256"
export PORT_GPT2_DIR="$output/gpt2-tokenizer"
mkdir "$PORT_GPT2_DIR"
ln -s "$data/tokenizer/vocab.json" "$PORT_GPT2_DIR/vocab.json"
ln -s "$data/tokenizer/merges.txt" "$PORT_GPT2_DIR/merges.txt"
printf '%s\n' '{"model_type":"gpt2"}' > "$PORT_GPT2_DIR/config.json"
(cd "$kit/inputs" && sha256sum -c SHA256SUMS)
for component in mcore te adaptor; do
    mkdir -p "$output/source/$component"
    tar -xf "$kit/inputs/$component.tar.gz" -C "$output/source/$component"
done
"$PYTHON" "$kit/prepare.py" "$output/source/mcore" "$output/source/adaptor"

pip_options=(--only-binary=:all: --find-links "$wheels" --report "$output/pip-report.json")
vision_requirement='torchvision==0.25.0+cpu'
if [[ -n ${PORT_PREVIOUS_VENV:-} ]]; then
    python_subdir=$("$PYTHON" -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')
    previous_site=$(realpath -e -- "$PORT_PREVIOUS_VENV/lib/$python_subdir/site-packages")
    "$PYTHON" -m venv --system-site-packages --without-pip "$output/venv"
else
    "$PYTHON" -m venv --system-site-packages "$output/venv"
fi
export PATH="$output/venv/bin:$PATH"
venv_python="$output/venv/bin/python"
if [[ -n ${previous_site:-} ]]; then
    export PYTHONPATH="$previous_site${vendor_pythonpath:+:$vendor_pythonpath}"
    "$venv_python" -m pip install "${pip_options[@]}" --no-deps \
        --target "$output/wheel-overlay" "$vision_requirement"
    export PYTHONPATH="$output/wheel-overlay:$PYTHONPATH"
else
    "$venv_python" -m pip install "${pip_options[@]}" \
        "${PORT_TORCH_REQUIREMENT:-torch==2.10.0+cpu}" \
        "${PORT_TORCH_NPU_REQUIREMENT:-torch-npu==2.10.0.post6}" \
        numpy 'packaging>=24.2' pydantic importlib-metadata pybind11 tensorboard PyYAML einops transformers \
        "$vision_requirement"
fi
export PYTHONPATH="$kit:$output/source/mcore:$output/source/te:$output/source/adaptor${PYTHONPATH:+:$PYTHONPATH}"
printf '%s\n' "$PYTHONPATH" > "$output/pythonpath.txt"
"$venv_python" -m pip list --format=json > "$output/installed.json"
(cd "$output/source/mcore/megatron/core/datasets" && make)
"$venv_python" "$kit/preflight.py" "$output/source/mcore/pretrain_gpt.py" \
    "$output/preflight.json" 2>&1 | tee "$output/preflight.log"
if [[ ${PORT_PREFLIGHT_ONLY:-0} == 1 ]]; then
    exit 0
fi
"$venv_python" "$kit/launch.py" "$data" "$output"
"$venv_python" "$kit/read_results.py" "$output"
