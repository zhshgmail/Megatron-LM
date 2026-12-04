"""Bind the cold launch to the contents of the completed fresh checkpoint."""
import hashlib
import io
import json
from pathlib import Path


def manifest(root, metadata):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files[str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": digest}
    records = []
    rng = {}
    for index, storage in metadata.storage_data.items():
        name = str(storage.relative_path)
        if storage.offset < 0 or storage.length <= 0 or storage.offset + storage.length > files[name]["bytes"]:
            raise ValueError(f"invalid checkpoint extent for {index.fqn} in {name}")
        record = {"key": index.fqn, "tensor_offset": list(index.offset) if index.offset is not None else None,
                  "file": name, "byte_offset": storage.offset, "bytes": storage.length}
        records.append(record)
        if index.fqn.startswith("rng_state/"):
            with (root / name).open("rb") as stream:
                stream.seek(storage.offset)
                rng[index.fqn] = hashlib.sha256(stream.read(storage.length)).hexdigest()
    if set(rng) != {f"rng_state/shard_0.{tp}_1.4" for tp in range(4)} or "common.pt" not in files:
        raise ValueError(f"incomplete TP4 checkpoint at {root}")
    return {"directory": str(root.resolve()), "iteration": 50, "files": files,
            "rng_record_sha256": rng, "storage": sorted(records, key=lambda r: (r["file"], r["byte_offset"]))}


def record(root, output):
    from torch.distributed.checkpoint import FileSystemReader

    metadata = FileSystemReader(root).read_metadata()
    result = manifest(root, metadata)
    import torch
    from replay_values import rng_fields, tensor

    # The pinned MCore writer uses TORCH_SAVE for tensor extents and writes its
    # own torch.save([sharded_object.data]) bytes directly for RNG objects.
    result["rng_values"] = {}
    for row in result["storage"]:
        key = row["key"]
        is_rng = key in result["rng_record_sha256"]
        if not is_rng and not hasattr(metadata.state_dict_metadata[key], "chunks"):
            continue
        with (root / row["file"]).open("rb") as stream:
            stream.seek(row["byte_offset"])
            payload = io.BytesIO(stream.read(row["bytes"]))
        if is_rng:
            # Only our just-completed fresh run supplies these Python/NumPy RNG objects.
            (dp_states,) = torch.load(payload, map_location="cpu", weights_only=False)
            (local,) = dp_states
            result["rng_values"][key] = rng_fields(local)
        else:
            value = torch.load(payload, map_location="cpu", weights_only=True)
            row["value"] = tensor(value)
    (output / "checkpoint50.json").write_text(json.dumps(result, indent=2) + "\n")
