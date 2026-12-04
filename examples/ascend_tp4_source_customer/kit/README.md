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
- The two launches use MCore's `torch_dist` checkpoint support with the MCore strategy so checkpoint loading can resolve the recorded strategy offline. For this BF16 TP4 run, the checkpoint keeps the canonical model keys on TP0 and adds keys for model tensors that MCore marks as replicas on the other TP ranks. A content metadata field selects these keys on same-TP restore. Older checkpoints load their stored canonical values. Exact rank-local replay requires a step 50 written with this kit.

For the fixed WikiText inputs, the cold process seeds its data workers with a separate CPU generator. Creating the three iterators then preserves the training RNG restored from the checkpoint. Random transforms running inside workers would require a separate replay check.

The uninterrupted job writes `fresh/` and evaluates the supplied validation and test splits at step 100. A second four-process launch loads step 50 from `fresh/checkpoints/` via `--ckpt-step 50` and writes its own checkpoints and evaluations under `resume/`. Both use the original 100-step schedule, including the original warmup and LR decay parameters. Checkpoint 50 remains at `fresh/checkpoints/iter_0000050` for independent loading. Each job records its full command, training log, TensorBoard events, wall time and exit code. The top-level `run-exit.json` covers provisioning through comparison.

`comparison.json` reports all training steps, the per-step TensorBoard loss differences over steps 51–100, and the validation and test loss/PPL differences. Both runs use the existing Megatron TensorBoard scalar names. The report takes distinct held-out results from the original console logs because Megatron reuses the validation scalar names for test evaluation. Any numerical difference is reported at the available precision.

## Targeted cold replay pass

Use the invocation above with the target6 data and wheels. The kit runs fresh 1–100, then starts four new workers at its own checkpoint 50 and runs updates 51–100. It uses the same effective training arguments as target6. Read `comparison.json` for exact comparisons of the seven TensorBoard training tags and the separately printed validation and test loss and PPL. A metric mismatch exits in the comparison phase after both training exit receipts have been written.

Retain `checkpoint50.json`, both `replay/` directories, both commands, logs, TensorBoard events and exit receipts, and `comparison.json`. The checkpoint manifest identifies the directory, each file's byte count and SHA-256, and every storage key's file, offset and length. It records value hashes for the serialized tensor chunks and the decoded RNG fields on the CPU. Each cold rank independently records its load descriptor digest. Tensor hashes cover logical contiguous bytes and retain dtype and shape. The receipts contain hashes of the batches and tensors.

Read the per-rank difference paths in this order.

1. Compare `save_to_load` for live model parameters, FP32 master shards, Adam moments and group steps, scheduler, default NPU generator and named tracker states. For optimizer and RNG differences, `save_to_disk` and `disk_to_load` identify the side of the file boundary. Each named optimizer shard includes its logical DCP key prefix and bucket element range. For a differing model parameter, compare the four fresh rank hashes with the restored hash and the corresponding on-disk model chunk. The DCP layer dimension can add a leading singleton to the stored shape.
2. Compare `fresh_save_to_step`, `cold_load_to_step` and `step_entry` to see what changed between checkpoint handling and the next forward. The worker records both the CUDA compatibility RNG accessor used by MCore and the native NPU accessor. A CPU RNG change during iterator setup needs a corresponding batch or forward difference to implicate it.
3. In `forward51`, locate the first differing microbatch, then compare tokens, labels, masks, positions and RNG at model entry. The first microbatch also records the input and output of embedding dropout and layer 0 attention dropout. Each microbatch records the GPT per-token losses before backward. `grad51` records each named accumulated main gradient after forward/backward finalization and before clipping and Adam. `after51` records the returned model and optimizer state before the outer loop advances its sample counter to 1632.

The seven-tag grade covers 350 scalar pairs. Held-out comparisons use console precision. The rank probes copy values to the host and can affect scheduling at the observed boundaries. Compare any apparent match under instrumentation with the original target6 result when judging reproducibility.
