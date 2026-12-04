# Megatron-LM on four Ascend 950DT cards

Run from the kit directory inside the parent-supplied CANN 9.1.0 openEuler aarch64 image.

```bash
bash run.sh /inputs/data /inputs/wheels /run/port
```

The kit needs Bash, make, a C++17 compiler, Python 3.12 headers and the image's Python 3.12.13 at `/usr/local/python3.12.13/bin/python3`. The parent supplies `PYTHON`, `MASTER_PORT`, `CANN_VENDOR_PYTHONPATH`, `LD_LIBRARY_PATH`, and `ASCEND_RT_VISIBLE_DEVICES` for the four admitted cards. Mount the kit and both input directories read-only. Use a new or empty writable `/run/port` for each attempt. The wheel cache must support the image's PyTorch/torch_npu pair and the Python dependencies listed in `run.sh`. The installer uses the image packages plus offline wheels. The optional `PORT_TORCH_REQUIREMENT` and `PORT_TORCH_NPU_REQUIREMENT` accept PEP 508 version constraints when the parent needs to select a specific compatible pair from that cache.

The runner launches three separate four-rank `torch.distributed.run` invocations of NVIDIA's `pretrain_gpt.py` on the supplied GPT2-indexed WikiText103 splits.

| Stage | Expected work |
| --- | --- |
| `baseline` | Ten batches each of validation and test at step zero. The random model weights must match the start of `train` rank by rank. |
| `train` | Steps 1–100 from random initial weights, native `torch_dist` saves at 50 and 100, final validation and test. |
| `replay` | Steps 51–100 in a fresh process group. Loads the `train` stage's own step-50 model, optimizer, scheduler and RNG via Megatron's checkpoint loader. Writes its own step 100 and evaluates validation and test. |

Effective TP/PP/DP is 4/1/1. The experiment uses BF16, 12 layers of width 512, sequence length 1024, microbatch 4 and global batch 32. The common arguments come from `inputs/workload.json`. These arguments retain the original scheduler horizon of 320,000 updates while the actual run ends at update 100. No timer cuts short the experiment.

On replay the launcher supplies the producer's per-rank model digests from the directory containing its checkpoint tree. In the tested TP4/PP1/DP1 BF16 HCCL run, the distributed optimizer independently saved each rank's FP32 main weights. When a loaded model differs from its producer digest, the trial considers only trainable BF16 replicas described by the sharded model. It checks the reconstructed whole-model digest before copying any replacement. An unsupported layout or failed proof stops the opted-in run. The launcher leaves the normal Megatron checkpoint reader in use outside this option.

## Reading a run

- `run.log` records preparation and combined output. Each stage's `command.json` records its native argv, UTC start/end, elapsed seconds and exit code. `native.log` is the corresponding torchrun output.
- Each stage's `rank-*.json` records actual Torch, torch_npu, TE, adaptor and MCore import paths and versions, mapped library paths, NPU type, HCCL backend, loaded iteration and attention and optimizer classes. The output also contains the pip install report, installed distribution list and eight data file digests.
- Each stage's `tensorboard/` contains native events. The train and replay checkpoints are in their own `checkpoints/` trees. `results.json` contains held-out loss and perplexity, early and late training loss, replay-vs-train loss deltas for 51–100 and bitwise final model agreement. It records the measured deltas so that an exact replay and a numerically divergent replay can be distinguished.
- A successful reader checks contiguous finite updates with zero skipped and NaN iterations, valid held-out records, TensorBoard correspondence, matching initial model weights and matching loaded step-50 weights. A failure before the report is written can be located using `run.log` and the stage receipts.

Re-read an existing result without launching training.

```bash
/run/port/venv/bin/python read_results.py /run/port --result /tmp/replay-audit.json
/run/port/venv/bin/python -m tensorboard.main --logdir /run/port --host 127.0.0.1
```

Run the local check or render the effective argv without importing any ML packages.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 test_local.py
python3 launch.py /inputs/data /run/port --plan
```

## Provenance and decisions

The three original compressed archives and the frozen workload are hard links to intake. The runner verifies the archive SHA-256 list and extracts each archive into the writable run tree. The parent recorded archive acquisition start at 2026-12-04 05:07:45.623375100 UTC. The experiment clock stays with the parent through submission, replay and readback.

| Archive | Supplied upstream revision | Source used |
| --- | --- | --- |
| `inputs/mcore.tar.gz` | NVIDIA Megatron-LM `9539a12e` | GPT entry, model spec, parser/config, original unfused attention, training/eval and tokenizer paths, optimizer and checkpoint caller, dataset helper build |
| `inputs/te.tar.gz` | Ascend TransformerEngineNPU `47d60449` | README, setup, dense TE modules, attention backend implementation, FusedAdam and multi-tensor operations |
| `inputs/adaptor.tar.gz` | Ascend MegatronAdaptor `f707a3b6` | README, feature registration, public torch_npu transfer, original dataset helper, RNG and TE adaptations |

The generic input and verification guidance came from the installed Autoport `autoport-native-port` and `autoport-knowledge-query` skill documents, plus MindSpeed-Agent domain checkout `3918525e`, `plugins/model-migration/skills/validate-mindspeed-training-scenarios/SKILL.md` and the relevant training flow and scenario contract sections. The engineering evidence came from the supplied upstream source. The new instance did not apply an earlier case patch. It read required project memory containing earlier findings and measurements, so the exercise does not establish blind adoption.

The edits are declared by exact source anchors in `prepare.py`.

- Import the vendor adaptor immediately after Torch, per the public adaptor README. Permit and explicitly request HCCL in Megatron's backend parser. The unchanged deterministic-mode assertions still require a recognized `NCCL_ALGO` value, so the launcher supplies `Ring` and sets HCCL deterministic mode separately.
- Keep the requested TE transformer spec, including QKV/projection and MLP modules. Substitute the original MCore dot-product core for the requested unfused attention because the public TE-NPU attention path instantiates fused NPU attention. Disable masked-softmax fusion specifically so softmax executes in FP32. The original mask, attention dropout, hidden dropout, grad clipping, optimizer and loss checks still run.
- Reduce the two startup timestamps as integer microseconds on HCCL and convert back to seconds for timing. The adaptor's generic FP64 all-reduce wrapper otherwise casts epoch timestamps to FP32 and does not write the result into the caller's original tensor.
- Resolve `GPT2BPETokenizer` through a local GPT2 model directory with links to the supplied vocab and merges. In this snapshot the stock GPT2 route points AutoTokenizer at a remote model name even when a local vocab is supplied, and the second local path is taken from the vocab operand. Keep Megatron's tokenizer wrapper and normal vocabulary padding.
- Compile the original C++ dataset index helper with the venv's Python ABI suffix. Put dataset cache files in the writable run directory.
- Extend the existing TensorBoard writer to include step-zero evaluation, distinguish test from validation, and flush before normal exit. Read the original Megatron stdout loss and validation lines alongside the events.
- Record per-rank model hashes after setup or load and at native checkpoint save. The hashes check the evaluation baseline and the cold load, and measure whether the two step-100 models match.

**Local verdict:** The archive, source preparation, launch contract, result parser and native exit propagation checks passed. The four-card image, wheel resolution, training, held-out metrics and cold replay require execution on the parent-assigned Ascend host.

## Rerun after the first startup failure

With the identical trial-one venv mounted read-only at `/previous-venv`, run:

```bash
PORT_PREVIOUS_VENV=/previous-venv bash run.sh /inputs/data /inputs/wheels /run/port
```

The runner creates a small venv with the current image interpreter and uses the previous venv's Python 3.12 site-packages by path. It installs only `torchvision==0.25.0+cpu` in a fresh `wheel-overlay`, ahead of the previous packages, and records the effective `PYTHONPATH` in `pythonpath.txt`. The prior install receipt already includes Pillow, NumPy, Torch 2.10.0+cpu and torch_npu 2.10.0.post6. Source preparation starts again from the verified archives. If the mount is omitted, the fresh offline install includes the matched Torch, torch_npu and torchvision wheels. For reuse, prefix post-run reader commands with `PYTHONPATH="$(cat /run/port/pythonpath.txt)"`.

The first trial failed before device initialization. The full rank-zero traceback in `trial1/baseline.log` runs from `pretrain_gpt.py` through MegatronAdaptor's pre-patches and `Patch.apply_patch` to the Transformers lazy Aria image processor and its import of `torchvision.transforms.v2.functional`. The adaptor edit limits alias propagation to names already in the dictionaries of loaded modules. That preserves patching existing aliases without loading unrelated lazy exports. The matching CPU torchvision wheel is also supplied for startup imports through Transformers. The wheel name comes from `wheelhouse-names.txt` and the prior installed providers come from `trial1/native/tp4/original.tar.gz` member `output/port/installed.json`.

The runner now performs a single-process startup check before torchrun. It imports the real prepared GPT entry, TE optimizer, indexed-dataset extension, TensorBoard writer, and the torchvision v2 sibling, and exercises the supplied local GPT2 tokenizer. It writes `preflight.log` and, on success, `preflight.json`. The parent can run just this check in the supplied image without allocating training cards, using a separate empty writable directory.

```bash
PORT_PREFLIGHT_ONLY=1 PORT_PREVIOUS_VENV=/previous-venv \
    bash run.sh /inputs/data /inputs/wheels /run/port-preflight
```

The local rerun check passed the pristine archive and patch tests, including propagation to an existing alias while a lazy module rejects attribute lookups. A separate CPU check used the local x86_64 Torch 2.8, torchvision 0.23 and Transformers 4.57 environment to import the actual patched entry, verify the TE optimizer and native dataset helper, tokenize through the local GPT2 wrapper, and run torchvision resize on a CPU tensor. The local TensorBoard writer import also passed. An offline fixture wheel exercised a relocated prior venv and verified overlay precedence and identical prior file hashes. The exact aarch64 wheel pair and previous-run mount remain for target preflight.

## Trial 2 offline result and repeatability

All three native commands in trial 2 returned zero. The original post-reader incorrectly compared stdout's cumulative second log row with a single TensorBoard scalar. In the supplied Megatron source, `training_log` accumulates FP32 loss values and retains the accumulator after the first update. With `--log-interval 1`, stdout steps 2 and 52 average steps 1–2 and 51–52 respectively. All other stdout loss rows represent one update. The reader verifies each stdout window against its reconstructed mean and uses TensorBoard's original per-step values for training and replay comparisons. Held-out stdout and event metrics still must agree at their printed precision.

The offline result reports 100 training updates and 50 replay updates. Training validation and test loss dropped from 10.90252 and 10.90483 to 9.460871 and 9.480340. All four baseline-start model digests matched training start. Two of four replay-loaded model digests differed from the training save at step 50 (ranks 2 and 3). All four final saved model digests differed, and 49 of 50 paired TensorBoard loss scalars differed. The maximum absolute per-step loss delta was 0.00007343292236. The archive contains runtime rank digests and checkpoint metadata, with zero captured `.distcp` shards. The report gives per-rank digest evidence and metadata file digests. Tensor-level counts, checkpoint shard byte comparisons, and the cause of the load mismatch remain unverified.

From the customer workspace, use the exact trial-2 capture and write the result to a new file. The test verifies all 46 captured files byte for byte against their `output/port/` archive members before and after running the reader.

```bash
reader_python="$HOME/miniconda3/envs/verl/bin/python"
custody=../trial2/native/tp4/original.tar.gz
printf '%s  %s\n' 46ef9f10572c4efdc3de1c694372d1154bc9e8608ed3d6e2b57552338753953d "$custody" | sha256sum -c -
"$reader_python" -B kit/test_trial2_reader.py ../trial2/grade "$custody"
"$reader_python" -B kit/read_results.py ../trial2/grade --result trial2-independent-results.json
```

The standalone reader writes the complete report and returns 1 for this capture because the step-50 model identity check fails. The regression test expects that return and verifies that the original logging error is gone. The delivered `trial2-results.json` in the customer workspace has SHA-256 `7c0990eef50808ad75019621a7367481728c783e2db79fc663a7f1d2402a6c67`. A repeat against the same bytes should produce the same report digest.
