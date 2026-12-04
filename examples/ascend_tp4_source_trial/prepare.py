"""Apply the source changes to newly extracted, digest-verified archives."""
import ast
from pathlib import Path
import sys


def edit(root, name, changes):
    path = root / name
    source = path.read_text()
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"{name}: expected one match for {old!r}")
        source = source.replace(old, new, 1)
    if path.suffix == ".py":
        ast.parse(source, filename=name)
    path.write_text(source)


def prepare_adaptor(root):
    edit(root, "megatron_adaptor/patches/patch_manager.py", [
        ("""        for _, value in sys.modules.copy().items():
            if self.orig_func_name is not None and hasattr(value, self.orig_func_name) \\
                    and id(getattr(value, self.orig_func_name)) == id(current_func):
                setattr(value, self.orig_func_name, final_patch_func)
""",
         """        if self.orig_func_name is not None:
            # Alias propagation only needs bindings already present in loaded modules.
            for module in sys.modules.copy().values():
                if not isinstance(module, types.ModuleType):
                    continue
                namespace = vars(module)
                if self.orig_func_name in namespace and namespace[self.orig_func_name] is current_func:
                    namespace[self.orig_func_name] = final_patch_func
"""),
    ])


def prepare(root):
    edit(root, "megatron/core/datasets/Makefile", [
        ("$(shell python3-config --extension-suffix)",
         "$(shell python3 -c 'import sysconfig; print(sysconfig.get_config_var(\"EXT_SUFFIX\"))')"),
    ])
    edit(root, "pretrain_gpt.py", [
        ("import torch\n", "import torch\nimport megatron_adaptor\n"),
    ])
    edit(root, "megatron/training/config/common_config.py", [
        ('distributed_backend: Literal["nccl", "gloo"]',
         'distributed_backend: Literal["nccl", "gloo", "hccl"]'),
    ])
    edit(root, "megatron/core/tokenizers/text/libraries/megatron_hf_tokenizer.py", [
        ("        vocab_file = self._get_vocab_file(tokenizer_name, vocab_file)\n",
         """        if tokenizer_name == "GPT2BPETokenizer" and vocab_file and merges_file:
            super().__init__(os.environ["PORT_GPT2_DIR"], **kwargs)
            return
        vocab_file = self._get_vocab_file(tokenizer_name, vocab_file)
"""),
    ])
    edit(root, "gpt_builders.py", [
        ("        return get_gpt_layer_with_transformer_engine_spec(\n",
         "        spec = get_gpt_layer_with_transformer_engine_spec(\n"),
        ('            mla_down_proj_fusion=getattr(config, "mla_down_proj_fusion", False),\n        )\n',
         '''            mla_down_proj_fusion=getattr(config, "mla_down_proj_fusion", False),
        )
        from megatron.core.transformer.enums import AttnBackend
        if config.attention_backend == AttnBackend.unfused:
            from megatron.core.transformer.dot_product_attention import DotProductAttention
            spec.submodules.self_attention.submodules.core_attention = DotProductAttention
        return spec
'''),
    ])
    edit(root, "megatron/training/checkpointing.py", [
        ("                optimizer.load_state_dict(state_dict['optimizer'])\n",
         """                optimizer.load_state_dict(state_dict['optimizer'])
                if ckpt_format == "torch_dist" and os.environ.get("PORT_REPLICA_PROOFS"):
                    from port_runtime import restore_tp_replicas
                    restore_tp_replicas(model[0], optimizer, args, state_dict,
                                        os.environ["PORT_REPLICA_PROOFS"], iteration)
"""),
        ("    model = unwrap_model(model)\n\n    # Handle non_persistent_ckpt flag.",
         "    model = unwrap_model(model)\n"
         "    if os.environ.get('PORT_EVIDENCE'):\n"
         "        from port_runtime import record_checkpoint\n"
         "        record_checkpoint(model, iteration)\n\n    # Handle non_persistent_ckpt flag."),
    ])
    edit(root, "megatron/training/training.py", [
        ("    # Initialize program_start_global with a fallback value",
         "    # HCCL timing reductions use integer microseconds instead of device float64.\n"
         "    # Initialize program_start_global with a fallback value"),
        ("torch.tensor([_STARTUP_TIMESTAMPS['program_start']], dtype=torch.double, device='cuda')",
         "torch.tensor([round(_STARTUP_TIMESTAMPS['program_start'] * 1e6)], dtype=torch.int64, device='cuda')"),
        ("program_start_global = program_start_global.item()",
         "program_start_global = program_start_global.item() / 1e6"),
        ("torch.tensor([_LEGACY_TRAIN_START_TIME], dtype=torch.double, device='cuda')",
         "torch.tensor([round(_LEGACY_TRAIN_START_TIME * 1e6)], dtype=torch.int64, device='cuda')"),
        ("_LEGACY_TRAIN_START_TIME = start_time_tensor.item()",
         "_LEGACY_TRAIN_START_TIME = start_time_tensor.item() / 1e6"),
        ("    timers('model-and-optimizer-setup').stop()",
         "    if os.environ.get('PORT_EVIDENCE'):\n"
         "        from port_runtime import record_worker\n"
         "        record_worker(args, model, optimizer)\n"
         "    timers('model-and-optimizer-setup').stop()"),
        ("verbose=True, write_to_tensorboard=not args.skip_train,\n                non_loss_data_func=non_loss_data_func",
         "verbose=True, write_to_tensorboard=True,\n                non_loss_data_func=non_loss_data_func"),
        ("            write_to_tensorboard=not args.skip_train,\n            non_loss_data_func=non_loss_data_func",
         "            write_to_tensorboard=True,\n            non_loss_data_func=non_loss_data_func"),
        ("    wandb_writer = get_wandb_writer()\n    if wandb_writer:\n        wandb_writer.finish()",
         "    writer = get_tensorboard_writer()\n"
         "    if writer is not None:\n"
         "        writer.flush()\n\n"
         "    wandb_writer = get_wandb_writer()\n    if wandb_writer:\n        wandb_writer.finish()"),
        ('        string = f\' validation{suffix} loss at {prefix} | \'',
         '        split = "test" if prefix.endswith("on test set") else "validation"\n'
         '        string = f\' validation{suffix} loss at {prefix} | \''),
    ] + [
        ("'{} validation" + tail, "'{} {}" + new_tail)
        for tail, new_tail in [
            ("{}'.format(key, suffix), total_loss_dict[key].item(), iteration)",
             "{}'.format(key, split, suffix), total_loss_dict[key].item(), iteration)"),
            ("{} vs samples'.format(key, suffix),", "{} vs samples'.format(key, split, suffix),"),
            ("{} ppl'.format(key, suffix), ppl, iteration)", "{} ppl'.format(key, split, suffix), ppl, iteration)"),
            ("{} ppl vs samples'.format(key, suffix),", "{} ppl vs samples'.format(key, split, suffix),"),
        ]
    ])


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
    prepare_adaptor(Path(sys.argv[2]))
