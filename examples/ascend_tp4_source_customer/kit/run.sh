#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# != 3 ]]; then
    echo 'Usage: run.sh DATA_DIR WHEEL_DIR OUTPUT_DIR' >&2
    exit 2
fi
kit_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
data_dir=$(cd -- "$1" && pwd -P)
wheel_dir=$(cd -- "$2" && pwd -P)
output_dir=$(realpath -m -- "$3")
case "$output_dir/" in
    "$data_dir/"*|"$wheel_dir/"*|"$kit_dir/"*)
        echo 'Choose an output directory outside the input and kit directories.' >&2
        exit 2 ;;
esac
base_python=${PYTHON:-/usr/local/python3.12.13/bin/python3}
export MASTER_PORT=${MASTER_PORT:-29517}
: "${ASCEND_RT_VISIBLE_DEVICES:?Assign the four admitted device IDs}"
if [[ -d "$output_dir" ]]; then
    if [[ -n $(find "$output_dir" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
        echo "Output directory must be empty: $output_dir" >&2
        exit 2
    fi
fi
mkdir -p -- "$output_dir"
# Atomically claim the output before creating any run files.
mkdir -- "$output_dir/.run"
started=$SECONDS
phase=provision
trap 'rc=$?; printf "{\"exit_code\": %d, \"wall_seconds\": %d, \"phase\": \"%s\"}\n" "$rc" "$((SECONDS-started))" "$phase" > "$output_dir/run-exit.json"' EXIT
mkdir -- "$output_dir"/{tmp,cache,ascend-log,dataset-cache}
export TMPDIR="$output_dir/tmp" TMP="$output_dir/tmp" TEMP="$output_dir/tmp"
export XDG_CACHE_HOME="$output_dir/cache" TORCH_HOME="$output_dir/cache/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$output_dir/cache/huggingface" TRITON_CACHE_DIR="$output_dir/cache/triton"
export TORCH_EXTENSIONS_DIR="$output_dir/cache/torch-extensions"
export ASCEND_PROCESS_LOG_PATH="$output_dir/ascend-log"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null
export HCCL_DETERMINISTIC=true
export CUDA_DEVICE_MAX_CONNECTIONS=1
unset PYTHONHOME PYTHONPATH NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN
cd -- "$output_dir"

(
    "$base_python" -c 'import platform, sys; assert sys.version_info[:3] == (3,12,13), sys.version; assert platform.machine() == "aarch64", platform.machine()'
    (cd "$kit_dir" && sha256sum -c sources.sha256)
    "$base_python" "$kit_dir/prepare.py" "$output_dir" "$data_dir"
    export KIT_SOURCE_DIR="$output_dir/source"
    patch --batch --forward -d "$KIT_SOURCE_DIR/mcore" -p1 < "$kit_dir/patches/megatron-ascend.patch"
    "$base_python" -m venv "$output_dir/venv"
    export PATH="$output_dir/venv/bin:$PATH"
    export PYTHON="$output_dir/venv/bin/python"
    "$PYTHON" -m pip --isolated install --disable-pip-version-check --no-index --no-cache-dir \
        --only-binary=:all: --find-links "$wheel_dir" \
        "${TORCH_REQUIREMENT:-torch==2.10.0}" "${TORCH_NPU_REQUIREMENT:-torch-npu==2.10.0.post6}" \
        setuptools numpy packaging pybind11 einops pydantic importlib-metadata \
        'transformers<5' pyyaml tensorboard psutil regex tqdm typing-extensions
    "$PYTHON" -m pip --isolated list --format json > "$output_dir/packages.json"
    # Make the env's interpreter and headers authoritative for the original C++ dataset helper.
    make -C "$KIT_SOURCE_DIR/mcore/megatron/core/datasets"
) 2>&1 | tee "$output_dir/provision.log"

phase=train
export KIT_SOURCE_DIR="$output_dir/source"
export PATH="$output_dir/venv/bin:$PATH"
export PYTHON="$output_dir/venv/bin/python"
venv_site=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export PYTHONPATH="$KIT_SOURCE_DIR/mcore:$KIT_SOURCE_DIR/te:$KIT_SOURCE_DIR/adaptor:$venv_site${CANN_VENDOR_PYTHONPATH:+:$CANN_VENDOR_PYTHONPATH}"
"$PYTHON" "$kit_dir/launch.py" "$output_dir"

phase=compare
"$PYTHON" "$kit_dir/compare.py" "$output_dir"
phase=complete
