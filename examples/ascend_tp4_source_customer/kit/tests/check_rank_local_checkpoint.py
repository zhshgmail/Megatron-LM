"""Four CPU TP ranks, a real torch_dist checkpoint, and a new interpreter for load."""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

KIT = Path(__file__).resolve().parents[1]
TP = 4


def exercise(directory, phase):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.testing._internal.distributed import multi_threaded_pg as threaded

    from megatron.core import dist_checkpointing as checkpoint
    from megatron.core.dist_checkpointing.strategies import torch as strategy
    from megatron.core.dist_checkpointing.utils import _clean_metadata_for_serialization
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, Range
    from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint
    from megatron.training import checkpointing as training

    class CPUWriter(strategy.TorchDistSaveShardedStrategy):
        # Use MCore's replica filter, conversion and planner with a synchronous
        # CPU filesystem writer. The target's async writer synchronizes a device.
        def save(self, state, path):
            shards, _, _ = strategy._replace_state_dict_keys_with_sharded_keys(
                state, keep_only_main_replica=True
            )
            planner = strategy.MCoreSavePlanner(flatten_state_dict=False,
                                                flatten_sharded_tensors=False)
            dcp.save_state_dict(strategy.mcore_to_pyt_state_dict(shards),
                                dcp.FileSystemWriter(path), planner=planner)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name in ('norm0', 'norm1', 'position_embeddings', 'opaque', 'projection'):
                self.register_parameter(name, torch.nn.Parameter(torch.empty(4, dtype=torch.bfloat16)))

        def sharded_state_dict(self, metadata):
            params = self.state_dict(keep_vars=True)
            groups = dict(tp_group=dist.group.WORLD, dp_cp_group=metadata['dp_cp_group'])
            norms = [params.pop('norm0'), params.pop('norm1')]
            shards = make_sharded_tensors_for_checkpoint(params, '', {'projection': 0}, **groups)
            for i, norm in enumerate(norms):
                stacked = make_sharded_tensors_for_checkpoint(
                    {'layer_norm_bias': norm}, 'layers.', sharded_offsets=((0, i, 2),), **groups
                )
                shards[f'norm{i}'] = stacked['layers.layer_norm_bias']
            return shards

    class Bucket(DistributedOptimizer):
        """One DP1 bucket, using the pinned optimizer's packing and restoration."""
        def __init__(self, model, rank, dp):
            self.is_stub_optimizer = False
            self.config = NS(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False)
            self.data_parallel_group_idx = rank
            self.data_parallel_group = dp
            self.distributed_optimizer_instance_id = 0
            masters = [torch.empty(p.numel()) for p in model.parameters()]
            self.optimizer = NS(param_groups=[{'params': masters}], state={
                m: {key: torch.empty_like(m) for key in ('exp_avg', 'exp_avg_sq')} for m in masters
            })
            self.model_param_group_index_map = {p: (0, i) for i, p in enumerate(model.parameters())}
            ranges = {}
            offset = 0
            for p in model.parameters():
                ranges[p] = {'gbuf_local': Range(offset, offset + p.numel())}
                offset += p.numel()
            dtype = (torch.bfloat16, torch.float32)
            self.gbuf_ranges = [{dtype: [{'param_map': ranges}]}]
            self.per_bucket_numel = self.per_bucket_numel_unpadded = [[offset]]
            self.buffers = [NS(buckets=[NS(numel_unpadded=offset, grad_data=torch.empty(offset))])]

        sharded_state_dict = DistributedOptimizer.sharded_param_state_dp_reshardable

    args = NS(ckpt_format='torch_dist', world_size=TP, tensor_model_parallel_size=TP,
              use_distributed_optimizer=True, distributed_backend='hccl', bf16=True,
              dist_ckpt_optim_fully_reshardable=False, no_save_optim=False,
              no_save_rng=True, async_strategy='mcore')
    dp = NS(rank=lambda: 0, size=lambda: 1)
    store = dist.HashStore()
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    threaded._install_threaded_pg()

    def rank_work(rank):
        try:
            dist.init_process_group('cpu:threaded', store=store, rank=rank, world_size=TP)
            formats = ['fixed', 'legacy'] if phase == 'save' else ['fixed', 'legacy', 'canonical']
            for fmt in formats:
                path = str(directory / ('fixed' if fmt == 'canonical' else fmt))
                model = Model()
                optimizer = Bucket(model, rank, dp)
                values = dict(model.named_parameters())
                for name, p in model.named_parameters():
                    for field, v in optimizer._get_main_param_and_optimizer_states(p).items():
                        values[f'{name}/{field}'] = v

                def expected(index, owner):
                    # FP32 masters deliberately would cast to different BF16 bytes.
                    return torch.arange(4) + 8 * index + 2 * owner + 1

                with torch.no_grad():
                    for i, value in enumerate(values.values()):
                        if phase == 'save':
                            value.copy_(expected(i, rank))
                        else:
                            value.fill_(-123)

                if phase == 'save':
                    metadata = training._build_sharded_state_dict_metadata(
                        args, dp, ckpt_type=training.CheckpointType.GLOBAL
                    )
                    if fmt == 'legacy':
                        del metadata['rank_local_model_tp_size']
                else:
                    metadata = checkpoint.load_content_metadata(path)
                    if fmt == 'canonical':
                        del metadata['rank_local_model_tp_size']  # Reader using the original schema.
                    metadata['dp_cp_group'] = dp
                state = training.generate_state_dict(
                    args, [model], optimizer, None, None,
                    model_sd_kwargs={'metadata': metadata},
                    optim_sd_kwargs={'metadata': metadata, 'is_loading': phase == 'load'},
                )
                if phase == 'save':
                    writer = training.FullyParallelSaveStrategyWrapper(CPUWriter(), dp)
                    checkpoint.save(state, path, writer,
                                    content_metadata=_clean_metadata_for_serialization(metadata))
                    continue

                restored = checkpoint.load(state, path, strict='log_all' if fmt == 'canonical' else 'raise_all')
                model.load_state_dict(restored['model'], strict=True)
                optimizer.load_parameter_state_from_dp_reshardable(restored['optimizer'])
                for i, (name, value) in enumerate(values.items()):
                    canonical = fmt != 'fixed' and name in ('norm0', 'norm1', 'position_embeddings', 'opaque')
                    want = expected(i, 0 if canonical else rank).to(value.dtype)
                    assert torch.equal(value.detach().view(torch.uint8), want.view(torch.uint8)), (rank, fmt, name)
        except BaseException as exc:
            threaded.ProcessLocalGroup.exception_handle(exc)
            raise

    # The pinned stacked-layer converter labels placements as /cuda. Translate
    # only the device label for CPU tensors, retaining every rank, size and offset.
    shard_metadata = strategy.ShardMetadata
    def cpu_placement(offset, size, placement):
        return shard_metadata(offset, size, placement.replace('/cuda', '/cpu'))

    with patch.object(strategy, 'ShardMetadata', cpu_placement), ThreadPoolExecutor(TP) as executor:
        list(executor.map(rank_work, range(TP)))
    threaded._uninstall_threaded_pg()
    torch._C._distributed_c10d._set_thread_isolation_mode(False)
    print(f'{phase} passed for all {TP} CPU ranks', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        exercise(Path(sys.argv[1]), sys.argv[2])
    else:
        sys.path.insert(0, str(KIT))
        import prepare

        with tempfile.TemporaryDirectory(dir=sys.argv[1]) as tmp:
            scratch = Path(tmp)
            for name in ('fixed', 'legacy'):
                (scratch / name).mkdir()
            prepare.verify_sources()
            prepare.stage(scratch)
            env = dict(os.environ, PYTHONPATH=str(scratch / 'source/mcore'),
                       TMPDIR=tmp, XDG_CACHE_HOME=tmp, CUDA_VISIBLE_DEVICES='',
                       TORCH_DEVICE_BACKEND_AUTOLOAD='0', PYTHONDONTWRITEBYTECODE='1')
            for phase in ('save', 'load'):
                subprocess.run([sys.executable, __file__, tmp, phase], env=env, check=True, timeout=90)
            print('Cold BF16 replica, TP shard, FP32 master and Adam moment byte comparisons passed.')
