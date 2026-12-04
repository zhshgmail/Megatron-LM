"""Initialize the public adaptor and run NVIDIA's original Python entry point."""
import json
import os
from pathlib import Path
import runpy
import sys

source = Path(os.environ["KIT_SOURCE_DIR"])
entrypoint = source / "mcore" / "pretrain_gpt.py"
sys.argv[0] = str(entrypoint)
sys.path.insert(0, str(entrypoint.parent))

import torch
import torch_npu
import megatron_adaptor
import megatron.core
import transformer_engine
from megatron.core.extensions import transformer_engine as mcore_te
from megatron.core.optimizer import Adam

modules = {
    "megatron.core": (megatron.core, source / "mcore"),
    "transformer_engine": (transformer_engine, source / "te"),
    "megatron_adaptor": (megatron_adaptor, source / "adaptor"),
    "torch": (torch, Path(sys.prefix)),
    "torch_npu": (torch_npu, Path(sys.prefix)),
}
for name, (module, root) in modules.items():
    if not Path(module.__file__).resolve().is_relative_to(root.resolve()):
        raise RuntimeError(f"unexpected {name} provider: {module.__file__}")

if not mcore_te.HAVE_TE or not Adam.__module__.startswith("transformer_engine."):
    raise RuntimeError(f"expected Ascend TE model and optimizer providers, got {Adam.__module__}")

rank = int(os.environ["LOCAL_RANK"])
if torch.npu.device_count() != 4:
    raise RuntimeError("configure exactly four admitted NPUs in ASCEND_RT_VISIBLE_DEVICES")
torch.npu.set_device(rank)

identity = {
    "entrypoint": str(entrypoint),
    "python": sys.executable,
    "rank": rank,
    "global_rank": int(os.environ["RANK"]),
    "logical_device": torch.npu.current_device(),
    "visible_devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
    "device": torch.npu.get_device_name(rank),
    "optimizer": Adam.__module__ + "." + Adam.__name__,
    "modules": {
        name: {"file": module.__file__, "version": getattr(module, "__version__", None)}
        for name, (module, _) in modules.items()
    },
}
os.write(1, ("KIT_IDENTITY " + json.dumps(identity) + "\n").encode())

from replay_probe import install

install()
runpy.run_path(str(entrypoint), run_name="__main__")
