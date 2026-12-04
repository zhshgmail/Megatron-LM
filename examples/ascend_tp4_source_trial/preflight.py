"""Exercise the real startup imports in one process before launching any ranks."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import sys


def main(entry, receipt):
    runpy.run_path(entry, run_name="port_preflight")
    import einops
    import numpy
    import PIL
    import pybind11
    import tensorboard
    import torch
    import torch_npu
    import torchvision
    import transformers
    import transformer_engine
    from megatron.core.datasets import helpers
    from megatron.core.optimizer import Adam
    from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
    from torch.utils.tensorboard import SummaryWriter
    from torchvision.transforms.v2 import functional

    assert Adam is transformer_engine.pytorch.optimizers.FusedAdam
    assert callable(functional.resize) and callable(SummaryWriter)
    assert callable(helpers.build_sample_idx_int32)

    tokenizer_dir = Path(os.environ["PORT_GPT2_DIR"])
    args = SimpleNamespace(
        tokenizer_type="GPT2BPETokenizer", vocab_file=str(tokenizer_dir / "vocab.json"),
        merge_file=str(tokenizer_dir / "merges.txt"), tokenizer_special_tokens=None,
        tokenizer_hf_no_use_fast=False, trust_remote_code=False,
        tokenizer_hf_no_include_special_tokens=False, tokenizer_metadata=None,
        rank=0, make_vocab_size_divisible_by=128, tensor_model_parallel_size=4,
    )
    tokenizer = build_tokenizer(args)
    tokens = tokenizer.tokenize("Megatron GPT pretraining")
    assert tokens and all(0 <= token < tokenizer.vocab_size for token in tokens)
    assert 0 <= tokenizer.eod < tokenizer.vocab_size
    result = {
        "providers": {mod.__name__: mod.__file__ for mod in (
            torch, torch_npu, torchvision, transformers, PIL, numpy, einops, pybind11,
            tensorboard, transformer_engine, helpers,
        )},
        "versions": {name: version(name) for name in (
            "torch", "torch-npu", "torchvision", "transformers", "pillow",
        )},
        "tokenizer": {"vocab_size": tokenizer.vocab_size, "padded_vocab_size": args.padded_vocab_size,
                      "eod": tokenizer.eod, "tokens": tokens},
    }
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Startup imports and local GPT2 tokenization passed. Receipt: {receipt}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
