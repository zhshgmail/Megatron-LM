# Reconstruct the public source inputs

Run these commands in this example directory. Set MCORE, TE and ADAPTOR to local Git checkouts containing the listed commits of NVIDIA/Megatron-LM, Ascend/TransformerEngineNPU and Ascend/MegatronAdaptor. These inputs are the original source trees. The kit applies its changes to fresh extractions at runtime.

~~~bash
set -euo pipefail
git -C "$MCORE" archive --format=tar 9539a12e1b04a68423f57b3eb41d6125161dca24 | gzip -n -1 > inputs/mcore.tar.gz
git -C "$TE" archive --format=tar 47d604491f2fb6f284fa470352b127ca20e5eaea | gzip -n -1 > inputs/te.tar.gz
git -C "$ADAPTOR" archive --format=tar f707a3b6eb9981532c3419c08ea40a8bb5962af5 | gzip -n -1 > inputs/adaptor.tar.gz
(cd inputs && sha256sum -c SHA256SUMS)
~~~

The [runtime and scientific instructions](README.md) describe the CANN image, Python environment, dataset layout and four-card command. The original two trial archives, provider IDs, input hashes and independent outcomes are in the [team handover](https://github.com/EdisonAILab/agent-team-wiki/tree/59ebfb1b8a4b3617231a4408ef04cae046a738c9/agents/codex03/handover-current/archive/validation/mcore-pristine-0507).
