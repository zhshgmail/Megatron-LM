"""Local contract test for the pinned sources and the rank receipt hooks. Requires NumPy."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import checkpoint_receipt
import prepare
import replay_compare


def source_node(root, path, name, cls=None):
    nodes = ast.parse((root / path).read_text()).body
    if cls:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in nodes if getattr(n, "name", None) == name)


def function(node, env):
    mod = ast.parse("from __future__ import annotations")
    mod.body.append(node)
    exec(compile(mod, "<pinned source>", "exec"), env)
    return env[node.name]


class Tensor:
    def __init__(self, value):
        self.arr = np.asarray(value)
        self.dtype = self.arr.dtype
        self.shape = self.arr.shape

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return Tensor(np.ascontiguousarray(self.arr).reshape(self.shape))

    def reshape(self, shape):
        return Tensor(self.arr.reshape(shape))

    def view(self, dtype):
        return Tensor(self.arr.view(dtype))

    def numpy(self):
        return self.arr

    def copy_(self, other):
        np.copyto(self.arr, other.arr)


class Module:
    def __init__(self):
        self.pre = []
        self.post = []

    def register_forward_pre_hook(self, fn, *, with_kwargs):
        assert with_kwargs
        self.pre.append(fn)
        return NS(remove=lambda: self.pre.remove(fn))

    def register_forward_hook(self, fn):
        self.post.append(fn)
        return NS(remove=lambda: self.post.remove(fn))


def verify(root, output):
    training_file = "megatron/training/training.py"
    ckpt_file = "megatron/training/checkpointing.py"
    opt_file = "megatron/core/optimizer/distrib_optimizer.py"
    sampler = function(source_node(root, "megatron/training/datasets/data_samplers.py",
                                   "MegatronPretrainingSampler"), {})
    uninterrupted = list(sampler(3200, 0, 4, 0, 1))
    resumed = list(sampler(3200, 1600, 4, 0, 1))
    assert uninterrupted[400:] == resumed and np.array_equal(np.ravel(resumed[:8]), np.arange(1600, 1632))
    print("Pinned sampler: same 400 remaining microbatches, update 51 covers indices 1600..1631")

    torch = NS(Tensor=Tensor, uint8=np.uint8, get_rng_state=lambda: token)
    group = NS(get_rank=lambda: rank)
    torch.distributed = group
    group.is_initialized = lambda: True
    torch.cuda = torch.npu = NS(get_rng_state=lambda: token)
    tracker = NS(get_states=lambda: {"model-parallel-rng": Tensor([rank + 41])})
    tp = NS(get_cuda_rng_tracker=lambda: tracker)
    ps = NS(get_tensor_model_parallel_rank=lambda: rank, get_data_parallel_rank=lambda **kw: 0,
            get_pipeline_model_parallel_rank=lambda: 0)
    args = NS(consumed_train_samples=1600, data_parallel_random_init=False)
    training = NS(get_args=lambda: args)
    with patch.dict(sys.modules, {"torch": torch, "megatron.core": NS(parallel_state=ps, tensor_parallel=tp),
                                  "megatron.core.utils": NS(unwrap_model=lambda m: m),
                                  "megatron.training": NS(training=training)}):
        import replay_probe as probe

    import random
    get_rng = function(source_node(root, ckpt_file, "get_rng_state"),
                       dict(torch=torch, tensor_parallel=tp, mpu=ps, get_args=lambda: args,
                            np=np, random=random, get_pg_size=lambda g: g[1], get_pg_rank=lambda g: g[0],
                            ShardedObject=lambda key, data, shape, offset, replica_id: NS(**locals())))
    token = Tensor(np.arange(16, dtype=np.uint8))
    for rank in range(4):
        packet = get_rng("torch_dist", (rank, 4), (0, 1))
        assert packet.offset == (0, rank) and packet.shape == (1, 4) and packet.replica_id == 0
        assert probe.tensor(packet.data[0]["rng_tracker_states"]["model-parallel-rng"]) == probe.rng()["tracker"]["model-parallel-rng"]
    print("Pinned get_rng_state creates four identifiable (PP,TP) packets with their tracker contents")

    # Source assigns one logical shard to the replicated TP parameter.
    sharded = NS(from_rank_offsets=lambda key, value, *offsets, replica_id, **kw: (key, offsets, replica_id, value))
    replica = function(source_node(root, "megatron/core/utils.py", "make_sharded_tensor_for_checkpoint"),
                       {"HAVE_DTENSOR": False, "get_pg_rank": lambda g: g[0],
                        "get_pg_size": lambda g: g[1], "ShardedTensor": sharded})
    main = function(source_node(root, "megatron/core/dist_checkpointing/mapping.py", "is_main_replica"), {})
    replicas = [replica(10 + r, "position.weight", tp_group=(r, 4), dp_cp_group=(0, 1)) for r in range(4)]
    assert len({(key, offsets) for key, offsets, _, _ in replicas}) == 1
    assert [value for _, _, replica_id, value in replicas if main(replica_id)] == [10]
    print("Pinned replica mapping: four deliberately unequal local values share one checkpoint coordinate")
    body = source_node(root, training_file, "train_step")
    calls = {ast.unparse(n.func): n.lineno for n in ast.walk(body) if isinstance(n, ast.Call)}
    assert calls["forward_backward_func"] < calls["optimizer.step"]
    param = Tensor(np.array([1, 2], dtype=np.uint16))
    param.main_grad = Tensor(np.array([0, 0.5], dtype=np.float32))
    master = Tensor(np.array([1, 2], dtype=np.float32))
    torch_group = {"params": [master], "step": 50, "lr": 0.0001, "weight_decay": 0.01, "betas": (0.9, 0.99), "eps": 1e-8}
    moment = Tensor(np.array([5, 6], dtype=np.float32))
    variance = Tensor(np.array([3, 4], dtype=np.float32))
    param_map = {param: {"gbuf_local": NS(start=0, end=2)}}
    opt = NS(model_param_group_index_map={param: (0, 0)}, data_parallel_group_idx=0,
             model_param_gbuf_map={param: (0, "dtype", 0)}, gbuf_ranges=[{"dtype": [{"param_map": param_map}]}],
             config=NS(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False),
             optimizer=NS(param_groups=[torch_group], state={master: {"exp_avg": moment, "exp_avg_sq": variance}}))
    for name in ("_get_main_param_and_optimizer_states", "_set_main_param_and_optimizer_states",
                 "_get_model_param_range_map", "load_parameter_state_from_dp_reshardable"):
        fn = function(source_node(root, opt_file, name, "DistributedOptimizer"), {"torch": torch})
        setattr(opt, name, fn.__get__(opt))
    original = {k: Tensor(v.arr.copy()) for k, v in opt._get_main_param_and_optimizer_states(param).items()}
    variance.arr[:] = -7
    opt.load_parameter_state_from_dp_reshardable({0: {"dtype": [[{"padding": True}, {"padding": False, **original}]]}})
    assert np.array_equal(variance.arr, [3, 4])
    gpt = Module()
    gpt.named_parameters = lambda: [("weight", param)]
    embed = Module()
    attention = Module()
    gpt.embedding = NS(embedding_dropout=embed)
    gpt.decoder = NS(layers=[NS(self_attention=NS(core_attention=NS(attention_dropout=attention)))])
    model, optimizer, scheduler = [gpt], NS(chained_optimizers=[opt]), NS(state_dict=lambda: {"num_steps": 1600})
    print("Pinned DP-reshardable load restores the perturbed second moment from the fixture bucket")

    def forward_backward(*a, **kw):
        for _ in range(8):
            for fn in gpt.pre:
                fn(gpt, (token, token, token), {"labels": token, "loss_mask": token})
            for module in (embed, attention, gpt):
                for fn in module.post:
                    fn(module, (token,), token)
        return 13

    train_args = (None, None, model, optimizer, scheduler, None, forward_backward)
    training.save_checkpoint = lambda *a, **kw: 42
    training.load_checkpoint = lambda *a, **kw: (50, 100.)
    training.train_step = lambda fwd, it, mdl, opt, sched, cfg, fb, iteration: fb()
    probe.install()
    # Bind the same positional and keyword operands to the original source signatures.
    for path, name, operands, kwargs in [
        (training_file, "train_step", train_args, {"iteration": 50}),
        (ckpt_file, "save_checkpoint", (50, model, optimizer, scheduler, 1.), {}),
        (ckpt_file, "load_checkpoint", (model, optimizer, scheduler), {}),
    ]:
        node = source_node(root, path, name)
        node.body = [ast.Pass(lineno=node.lineno, col_offset=4)]
        inspect.signature(function(node, {})).bind(*operands, **kwargs)
    args.load = output / "fresh/checkpoints"
    args.ckpt_step = 50
    local_metadata = args.load / "iter_0000050/.metadata"
    local_metadata.parent.mkdir(parents=True)
    local_metadata.write_bytes(b"metadata")
    manifest = {"storage": [], "rng_values": {},
                "files": {".metadata": {"sha256": hashlib.sha256(b"metadata").hexdigest()}}}
    for rank in range(4):
        opt.data_parallel_group_idx = rank
        for phase in ("fresh", "resume"):
            args.save = str(output / phase / "checkpoints")
            Path(args.save).parent.mkdir(exist_ok=True)
            if phase == "fresh":
                assert training.save_checkpoint(50, model, optimizer, scheduler, 1.) == 42
            else:
                assert training.load_checkpoint(model, optimizer, scheduler) == (50, 100.)
            assert training.train_step(*train_args, iteration=50) == 13
            assert not gpt.pre and not gpt.post and not embed.post and not attention.post
        snapshot = probe.state(model, optimizer, scheduler)
        manifest["rng_values"][f"rng_state/shard_0.{rank}_1.4"] = replay_compare.persisted_fields(snapshot)["rng"]
        shard = snapshot["optimizer"]["weight"]
        for field in ("param", "exp_avg", "exp_avg_sq"):
            manifest["storage"].append({"key": shard["dcp_key_prefix"] + "." + field,
                                        "tensor_offset": [0], "value": shard[field]})
    (output / "checkpoint50.json").write_text(json.dumps(manifest))
    comparison = replay_compare.rank_differences(output)
    assert not any(paths for pairs in comparison.values() for paths in pairs.values())
    path = output / "resume/replay/rank2.load50.json"
    receipt = json.loads(path.read_text())
    receipt["data"]["optimizer"]["weight"]["exp_avg"]["sha256"] = "a" * 64
    path.write_text(json.dumps(receipt))
    assert replay_compare.rank_differences(output)[2]["save_to_load"] == ["/optimizer/weight/exp_avg"]
    assert replay_compare.rank_differences(output)[2]["disk_to_load"] == ["/optimizer/weight/exp_avg"]
    print("TP4 wrapper fixtures: four save/load pairs, eight batches per phase, two dropout hooks, gradients and post-update state")
    print("Negative control: one changed rank-2 moment localized at save/load; hooks removed and caller results preserved")

    directory = output / "iter_0000050"
    directory.mkdir()
    (directory / "common.pt").write_bytes(b"fixture")
    class Index:
        def __init__(self, rank):
            self.fqn = f"rng_state/shard_0.{rank}_1.4"
            self.offset = None
    positions = {}
    for rank in range(4):
        file = f"__{rank}_0.distcp"
        (directory / file).write_bytes(b"before" + bytes([rank]) + b"after")
        positions[Index(rank)] = NS(relative_path=file, offset=6, length=1)
    metadata = NS(storage_data=positions)
    manifest = checkpoint_receipt.manifest(directory, metadata)
    assert manifest["rng_record_sha256"][Index(3).fqn] == hashlib.sha256(bytes([3])).hexdigest()
    metadata.state_dict_metadata = {index.fqn: NS() for index in positions}
    tensor_file = directory / "tensor_fixture"
    tensor_file.write_bytes(b"abc")
    index = Index(0)
    index.fqn, index.offset = "test_weight", [0]
    positions[index] = NS(relative_path=tensor_file.name, offset=0, length=3)
    metadata.state_dict_metadata[index.fqn] = NS(chunks=[1])
    def fixture_load(payload, *, weights_only, map_location):
        assert map_location == "cpu"
        if weights_only:
            assert payload.read() == b"abc"
            return param
        tp_rank, = payload.read()
        packet = get_rng("torch_dist", (tp_rank, 4), (0, 1))
        return [packet.data]
    torch.load = fixture_load
    reader = NS(FileSystemReader=lambda path: NS(read_metadata=lambda: metadata))
    with patch.dict(sys.modules, {"torch": torch, "torch.distributed.checkpoint": reader}):
        checkpoint_receipt.record(directory, output)
    receipt = json.loads((output / "checkpoint50.json").read_text())
    assert len(receipt["rng_values"]) == 4
    assert next(r["value"] for r in receipt["storage"] if r["key"] == "test_weight") == probe.tensor(param)
    next(iter(positions.values())).offset = 99
    try:
        checkpoint_receipt.manifest(directory, metadata)
    except ValueError:
        print("Checkpoint manifest binds RNG logical key to file, byte range and digest; rejects out-of-bounds extent")
    else:
        raise AssertionError("invalid extent was accepted")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as directory:
        scratch = Path(directory)
        prepare.verify_sources()
        prepare.stage(scratch)
        root = scratch / "source/mcore"
        import tarfile
        with tarfile.open(KIT / "sources/mcore.tar.gz") as archive:
            assert (root / "pretrain_gpt.py").read_bytes() == archive.extractfile("pretrain_gpt.py").read()
        verify(root, scratch)
