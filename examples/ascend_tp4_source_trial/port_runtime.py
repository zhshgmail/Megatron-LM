"""Record the providers and effective model after Megatron has loaded state."""
import inspect
import hashlib
import json
import os
from pathlib import Path
import sys


def identity(cls):
    return {"class": f"{cls.__module__}.{cls.__qualname__}", "file": inspect.getfile(cls)}


def model_sha256(model, replacements=None):
    import torch

    digest = hashlib.sha256()
    for name, tensor in model.named_parameters():
        if replacements is not None:
            tensor = replacements.get(id(tensor), tensor)
        cpu = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{tuple(cpu.shape)}:{cpu.dtype}\n".encode())
        digest.update(memoryview(cpu.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def restore_tp_replicas(model, optimizer, args, checkpoint, expected_dir, iteration):
    """Recover this kit's BF16 replicas only when the producer hash proves every model byte."""
    import torch
    from megatron.core import parallel_state as mpu
    from megatron.core.dist_checkpointing.optimizer import get_param_id_to_sharded_param_map
    from megatron.core.optimizer import DistributedOptimizer

    saved = checkpoint["args"]
    layout = checkpoint["optimizer"]
    topology = ("world_size", "tensor_model_parallel_size", "pipeline_model_parallel_size",
                "context_parallel_size")
    for config in (saved, args):
        if tuple(getattr(config, key, None) for key in topology) != (4, 4, 1, 1):
            raise ValueError("Replica recovery requires the producer's TP4/PP1/DP1 topology")
    group, = getattr(optimizer, "chained_optimizers", [optimizer])
    if (not isinstance(group, DistributedOptimizer) or not args.bf16
            or args.fp8 or args.use_precision_aware_optimizer or args.use_megatron_fsdp
            or args.num_experts or torch.distributed.get_backend() != "hccl"
            or torch.distributed.get_world_size(group.data_parallel_group) != 1
            or layout.get("param_state_sharding_type") != "dp_reshardable"
            or "param_state" not in layout):
        raise ValueError("Unsupported optimizer or checkpoint for TP4 replica recovery")
    rank = torch.distributed.get_rank()
    expected = (Path(expected_dir) / f"model-{iteration}-rank-{rank}.sha256").read_text().strip()
    if model_sha256(model) == expected:
        return
    tp_rank = mpu.get_tensor_model_parallel_rank()
    if tp_rank == 0:
        raise ValueError("The canonical TP replica differs from its producer digest")
    params = list(model.parameters())
    metadata = {"dp_cp_group": mpu.get_data_parallel_group(with_context_parallel=True)}
    descriptors = get_param_id_to_sharded_param_map(model.sharded_state_dict(metadata=metadata), params)
    replacements = {}
    for index, param in enumerate(params):
        desc = descriptors.get(index)
        if desc is None or desc.replica_id != (0, tp_rank, 0):
            continue
        if not param.requires_grad or param.dtype != torch.bfloat16 or param not in group.model_param_gbuf_map:
            continue
        master = group._get_main_param_and_optimizer_states(param)["param"]
        if master.dtype != torch.float32 or master.numel() != param.numel():
            raise ValueError("Missing complete FP32 master for a replicated BF16 parameter")
        replacements[id(param)] = master.detach().reshape_as(param).to(param.dtype)
    if model_sha256(model, replacements) != expected:
        raise ValueError("Rank-local optimizer replicas do not reproduce the producer model")
    with torch.no_grad():
        for param in params:
            if id(param) in replacements:
                param.copy_(replacements[id(param)])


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
