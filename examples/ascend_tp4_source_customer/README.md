# Rebuild the four-card source trial

This candidate targets NVIDIA Megatron-LM, the public Ascend Transformer Engine and MegatronAdaptor, and the WikiText-103 100-step workload. On four Ascend 950DT devices, the original WikiText-103 entry completed 100 training steps. A new process loaded its own step-50 checkpoint and completed steps 51–100. All seven recorded training scalars matched at each of those 50 steps, and the final validation and test losses matched. This run reused the prepared runtime environment.

At step 100 the two distributed checkpoints agreed byte for byte in all 592 BF16 model chunks, all 1,776 FP32 optimizer chunks (master weights and both Adam moments), and 60 auxiliary records. The scheduler and consumed-sample counter also agreed at 3,200 samples. The four device RNG states matched. Rank 0's PyTorch CPU RNG differed by three int64 draws in a separate CPU replay. A CPU replay with the original three data loaders reproduced these draws. The cold launcher now supplies a separate worker generator for the fixed WikiText inputs. A follow-up on the same four devices installed a fresh pinned Python environment and ran both original commands in 275 seconds. All 350 training values and all four decoded endpoint RNG states matched, including rank 0’s CPU state. All 2,432 serialized endpoint segments matched. Steps 2–100 reached 99.32% of the earlier same-device supplier throughput. [Cold-install evidence](https://github.com/EdisonAILab/agent-team-wiki/blob/7fbc4ee1dd561ee4cfa6cdd34aa32a9b2ec8754d/agents/codex03/handover-current/archive/validation/mcore-source-customer-0649/cold-install-replay/README.md)

From this directory, set MCORE, TE and ADAPTOR to Git checkouts of the three public repositories containing the commits below. The launcher applies the included patch to a clean source extraction in its output directory. The same patch is present in this branch for review.

```bash
set -euo pipefail
mkdir -p kit/sources
git -C "$MCORE" archive --format=tar 9539a12e1b04a68423f57b3eb41d6125161dca24 | gzip -n -1 > kit/sources/mcore.tar.gz
git -C "$TE" archive --format=tar 47d604491f2fb6f284fa470352b127ca20e5eaea | gzip -n -1 > kit/sources/te.tar.gz
git -C "$ADAPTOR" archive --format=tar f707a3b6eb9981532c3419c08ea40a8bb5962af5 | gzip -n -1 > kit/sources/adaptor.tar.gz
(cd kit && sha256sum -c sources.sha256)
```

For the input layout, required environment and actual training command, see the [launcher instructions](kit/README.md).
