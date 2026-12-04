# Megatron-LM GPT on Ascend 950DT

Run on the admitted aarch64 Ascend 950DT environment with CANN 9.1.0, GNU make, a C++17 compiler, Python development headers and an offline wheel directory. Keep the supplied CANN and driver library paths in `LD_LIBRARY_PATH`. Supply the vendor Python search paths through `CANN_VENDOR_PYTHONPATH` and the four admitted IDs through `ASCEND_RT_VISIBLE_DEVICES`.

```bash
PYTHON=/usr/local/python3.12.13/bin/python3 MASTER_PORT=29517 \
  ./kit/run.sh /inputs/data /inputs/wheels /path/to/private/output
```

Use the deployment's mounted wheel path and a new or empty private output directory. The kit defaults to `torch==2.10.0` and `torch-npu==2.10.0.post6`. The deployment can bind its verified compatible wheel versions with `TORCH_REQUIREMENT` and `TORCH_NPU_REQUIREMENT`. The installer records the resolved distributions in `packages.json`. See `provision.log` for offline resolver and helper build diagnostics.

The kit seals the original Megatron-LM `9539a12e`, TransformerEngineNPU `47d60449`, MegatronAdaptor `f707a3b6`, and workload archives with SHA-256. Python's standard library verifies the manifest, extracts the pinned archives into the output directory, and applies the included diff at exact source offsets. This stage requires neither GNU patch nor sha256sum. Every worker runs NVIDIA's original `pretrain_gpt.py` after importing the public adaptor and records module origins, versions, rank, device name and optimizer class.

- The Ascend backend uses HCCL with deterministic mode enabled. The launch sets `CUDA_DEVICE_MAX_CONNECTIONS=1` for the original TP validation under the public adaptor's architecture report.
- This TE revision's attention module selects flash attention unconditionally. The dense GPT spec uses Megatron's unfused dot-product attention for the requested backend and keeps TE projections, normalization and the optimizer.
- The effective launch adds Megatron's `--no-masked-softmax-fusion` because the installed Ascend operator rejected the adaptor's fixed triangular mask on all four ranks. Megatron's unfused softmax applies the original causal mask and still computes softmax in FP32 before returning BF16 probabilities.
- The GPT-2 tokenizer loads the local vocabulary and merges through `GPT2TokenizerFast`. The original C++ dataset helper builds using the venv's Python ABI.
- The two launches use MCore's `torch_dist` checkpoint support with the MCore strategy so checkpoint loading can resolve the recorded strategy offline.

The uninterrupted job writes `fresh/` and evaluates the supplied validation and test splits at step 100. A second four-process launch loads step 50 from `fresh/checkpoints/` via `--ckpt-step 50` and writes its own checkpoints and evaluations under `resume/`. Both use the original 100-step schedule, including the original warmup and LR decay parameters. Checkpoint 50 remains at `fresh/checkpoints/iter_0000050` for independent loading. Each job records its full command, training log, TensorBoard events, wall time and exit code. The top-level `run-exit.json` covers provisioning through comparison.

`comparison.json` reports all training steps, the per-step TensorBoard loss differences over steps 51–100, and the validation and test loss/PPL differences. Both runs use the existing Megatron TensorBoard scalar names. The report takes distinct held-out results from the original console logs because Megatron reuses the validation scalar names for test evaluation. Any numerical difference is reported at the available precision.
