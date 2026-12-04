"""Rank-local observations for the original TP4 checkpoint and update 51."""
import hashlib
import json
import random
from contextlib import ExitStack
from functools import wraps
from pathlib import Path

import numpy as np
import torch
from megatron.core import parallel_state as ps, tensor_parallel
from megatron.core.utils import unwrap_model
from megatron.training import training

from replay_values import rng_fields, tensor


def rng():
    snapshot = rng_fields({
        "random_rng_state": random.getstate(), "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state(),
        "rng_tracker_states": tensor_parallel.get_cuda_rng_tracker().get_states(),
    })
    snapshot["default_npu"] = tensor(torch.npu.get_rng_state())
    return snapshot


def write(event, data):
    args = training.get_args()
    directory = Path(args.save).parent / "replay"
    directory.mkdir(exist_ok=True)
    rank = torch.distributed.get_rank()
    receipt = {"event": event, "rank": rank, "tp": ps.get_tensor_model_parallel_rank(),
               "dp": ps.get_data_parallel_rank(), "pp": ps.get_pipeline_model_parallel_rank(),
               "consumed_train_samples": args.consumed_train_samples, "data": data}
    if event == "load50":
        path = Path(args.load) / f"iter_{args.ckpt_step:07d}" / ".metadata"
        receipt["checkpoint"] = {"file": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path = directory / f"rank{rank}.{event}.json"
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(receipt, sort_keys=True) + "\n")
    scratch.replace(path)


def state(model, optimizer, scheduler):
    gpt, = unwrap_model(model)
    names = {param: name for name, param in gpt.named_parameters()}
    groups = []
    shards = {}
    for opt in getattr(optimizer, "chained_optimizers", [optimizer]):
        for group in opt.optimizer.param_groups:
            groups.append({k: group.get(k) for k in ("step", "lr", "weight_decay", "betas", "eps")})
        for param in opt.model_param_group_index_map:
            values = opt._get_main_param_and_optimizer_states(param)
            buffer, dtype, bucket = opt.model_param_gbuf_map[param]
            span = opt._get_model_param_range_map(param)["gbuf_local"]
            shards[names[param]] = {
                "dcp_key_prefix": (f"optimizer.distributed.dp_group_idx_{opt.data_parallel_group_idx}"
                                   f".gbuf_idx_{buffer}.dtype_{dtype}.bucket_idx_{bucket}"),
                "bucket_range": [span.start, span.end],
                **{key: tensor(values[key]) for key in ("param", "exp_avg", "exp_avg_sq")},
            }
    return {"rng": rng(), "model": {name: tensor(p) for p, name in names.items()},
            "optimizer": shards, "groups": groups, "scheduler": scheduler.state_dict()}


def observe_step(original, forward_step_func, data_iterator, model, optimizer, scheduler,
                 config, forward_backward_func, iteration):
    gpt, = unwrap_model(model)
    write("before51", state(model, optimizer, scheduler))
    batches = []
    dropouts = {}

    def inputs(module, args, kwargs):
        tokens, positions, mask = args
        batches.append({"tokens": tensor(tokens), "position_ids": tensor(positions),
                        "attention_mask": tensor(mask), "labels": tensor(kwargs["labels"]),
                        "loss_mask": tensor(kwargs["loss_mask"]), "rng_before": rng()})

    def output(module, args, value):
        batches[-1]["token_losses"] = tensor(value)

    def dropout(name):
        def capture(module, args, value):
            if len(batches) == 1:
                dropouts[name] = {"input": tensor(args[0]), "output": tensor(value)}
        return capture

    def observed_forward_backward(*args, **kwargs):
        result = forward_backward_func(*args, **kwargs)
        write("forward51", {"microbatches": batches, "first_dropout": dropouts})
        write("grad51", {n: tensor(getattr(p, "main_grad", None)) for n, p in gpt.named_parameters()})
        return result

    with ExitStack() as hooks:
        hooks.callback(gpt.register_forward_pre_hook(inputs, with_kwargs=True).remove)
        hooks.callback(gpt.register_forward_hook(output).remove)
        for name, module in [
            ("embedding", gpt.embedding.embedding_dropout),
            ("attention", gpt.decoder.layers[0].self_attention.core_attention.attention_dropout),
        ]:
            hooks.callback(module.register_forward_hook(dropout(name)).remove)
        result = original(forward_step_func, data_iterator, model, optimizer, scheduler, config,
                          observed_forward_backward, iteration=iteration)
    write("after51", state(model, optimizer, scheduler))
    return result


def install():
    save = training.save_checkpoint
    load = training.load_checkpoint
    step = training.train_step

    @wraps(save)
    def save_observed(iteration, model, optimizer, opt_param_scheduler, *args, **kwargs):
        if iteration == 50:
            write("save50", state(model, optimizer, opt_param_scheduler))
        return save(iteration, model, optimizer, opt_param_scheduler, *args, **kwargs)

    @wraps(load)
    def load_observed(model, optimizer, opt_param_scheduler, *args, **kwargs):
        result = load(model, optimizer, opt_param_scheduler, *args, **kwargs)
        if result[0] == 50:
            write("load50", state(model, optimizer, opt_param_scheduler))
        return result

    @wraps(step)
    def step_observed(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler,
                      config, forward_backward_func, iteration=None):
        args = (forward_step_func, data_iterator, model, optimizer, opt_param_scheduler,
                config, forward_backward_func)
        if iteration == 50:
            return observe_step(step, *args, iteration=iteration)
        return step(*args, iteration=iteration)

    training.save_checkpoint = save_observed
    training.load_checkpoint = load_observed
    training.train_step = step_observed
