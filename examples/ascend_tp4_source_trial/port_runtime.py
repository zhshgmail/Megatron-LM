"""Record the providers and effective model after Megatron has loaded state."""
import inspect
import hashlib
import json
import os
from pathlib import Path
import sys


def identity(cls):
    return {"class": f"{cls.__module__}.{cls.__qualname__}", "file": inspect.getfile(cls)}


def model_sha256(model):
    import torch

    digest = hashlib.sha256()
    for name, tensor in model.named_parameters():
        cpu = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{tuple(cpu.shape)}:{cpu.dtype}\n".encode())
        digest.update(memoryview(cpu.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def record_checkpoint(model, iteration):
    import torch

    rank = torch.distributed.get_rank()
    folder = Path(os.environ["PORT_EVIDENCE"])
    (folder / f"model-{iteration}-rank-{rank}.sha256").write_text(model_sha256(model[0]) + "\n")


def record_worker(args, model, optimizer):
    import torch
    import torch_npu
    import transformer_engine as te
    import megatron_adaptor
    import megatron.core
    from megatron.core.optimizer import Adam
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.transformer.dot_product_attention import DotProductAttention

    layers = model[0]
    while hasattr(layers, "module"):
        layers = layers.module
    attention = layers.decoder.layers[0].self_attention
    assert len(layers.decoder.layers) == args.num_layers
    assert torch.distributed.get_backend() == "hccl"
    assert torch.npu.device_count() == 4
    assert next(layers.parameters()).device.type == "npu"
    assert isinstance(attention.core_attention, DotProductAttention)
    assert attention.core_attention.scale_mask_softmax.softmax_in_fp32
    assert attention.linear_qkv.__class__.__module__ == "megatron.core.extensions.transformer_engine"
    assert isinstance(attention.linear_qkv, te.pytorch.LayerNormLinear)
    assert Adam is te.pytorch.optimizers.FusedAdam
    optimizers = getattr(optimizer, "chained_optimizers", [optimizer])
    if not args.skip_train:
        assert any(isinstance(item, DistributedOptimizer) for item in optimizers)
        for item in optimizers:
            assert isinstance(item.optimizer, Adam)
    expected_iteration = 50 if os.environ["PORT_STAGE"] == "replay" else 0
    assert args.iteration == expected_iteration, (args.iteration, expected_iteration)
    modules = {mod.__name__: {"file": mod.__file__, "version": getattr(mod, "__version__", None)}
               for mod in (torch, torch_npu, te, megatron_adaptor, megatron.core)}
    maps = Path("/proc/self/maps").read_text().splitlines()
    libraries = sorted({row.split()[-1] for row in maps
                        if "/" in row and any(name in row for name in (
                            "libascend", "libhccl", "libtorch", "libopapi", "libacl", "libge_"))})
    receipt = {
        "pid": os.getpid(), "python": sys.executable, "rank": torch.distributed.get_rank(),
        "argv": sys.argv, "backend": torch.distributed.get_backend(),
        "device": str(next(layers.parameters()).device),
        "device_name": torch.npu.get_device_name(),
        "visible_devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "iteration": args.iteration, "consumed_train_samples": args.consumed_train_samples,
        "model_sha256": model_sha256(layers),
        "modules": modules, "libraries": libraries, "optimizer": identity(Adam),
        "optimizer_wrappers": [identity(type(item)) for item in optimizers if item is not None],
        "qkv": identity(type(attention.linear_qkv)), "attention": identity(type(attention.core_attention)),
    }
    folder = Path(os.environ["PORT_EVIDENCE"])
    (folder / f"rank-{receipt['rank']}.json").write_text(json.dumps(receipt, indent=2) + "\n")
