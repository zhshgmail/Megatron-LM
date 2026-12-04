# Rebuild the four-card source trial

This candidate targets NVIDIA Megatron-LM, the public Ascend Transformer Engine and MegatronAdaptor, and the WikiText-103 100-step workload. Local source and launcher checks passed. The original four-device run and checkpoint comparison are pending.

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
