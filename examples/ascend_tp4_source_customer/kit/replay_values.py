"""Stable value fingerprints shared by live workers and the CPU checkpoint reader."""
import hashlib
import pickle

import torch


def tensor(value):
    if value is None:
        return None
    # Reinterpret on CPU to preserve BF16 bytes without requiring a NumPy BF16 dtype.
    host = value.detach().cpu().contiguous()
    raw = host.reshape(-1).view(torch.uint8).numpy()
    return {"dtype": str(host.dtype), "shape": list(host.shape),
            "sha256": hashlib.sha256(raw).hexdigest()}


def rng_fields(state):
    return {
        "python": hashlib.sha256(pickle.dumps(state["random_rng_state"], protocol=4)).hexdigest(),
        "numpy": hashlib.sha256(pickle.dumps(state["np_rng_state"], protocol=4)).hexdigest(),
        "torch_cpu": tensor(state["torch_rng_state"]),
        "cuda_facade": tensor(state["cuda_rng_state"]),
        "tracker": {k: tensor(v) for k, v in state["rng_tracker_states"].items()},
    }
