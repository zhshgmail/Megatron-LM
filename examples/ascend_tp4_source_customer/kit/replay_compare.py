"""Exact scalar comparisons and rank-local boundary differences."""
import json
import math

TAGS = ("lm loss", "learning-rate", "batch-size", "loss-scale", "grad-norm", "num-zeros", "params-norm")


def scalar_series(accumulator, steps):
    result = {}
    for tag in TAGS:
        events = accumulator.Scalars(tag)
        values = {event.step: event.value for event in events}
        if len(events) != len(values) or values.keys() != steps.keys() or not all(map(math.isfinite, values.values())):
            raise ValueError(f"incomplete, duplicate or nonfinite series {tag}")
        result[tag] = values
    return result


def grade(fresh, resume):
    result = {}
    for tag in TAGS:
        deltas = {i: resume[tag][i] - fresh[tag][i] for i in range(51, 101)}
        different = [i for i, v in deltas.items() if v]
        result[tag] = {"unequal": len(different), "firstUnequal": next(iter(different), None),
                       "maxAbs": max(map(abs, deltas.values()))}
    return result


def differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict) and "sha256" not in a:
        for k in sorted(a.keys() | b.keys()):
            key = f"{path}/{k}"
            if k not in a or k not in b:
                yield key
            else:
                yield from differences(a[k], b[k], key)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for idx, (left, right) in enumerate(zip(a, b)):
            yield from differences(left, right, f"{path}/{idx}")
    elif a != b:
        yield path


def read(root, rank, event, checkpoint=None):
    receipt = json.loads((root / "replay" / f"rank{rank}.{event}.json").read_text())
    if (receipt["event"], receipt["rank"], receipt["tp"], receipt["dp"], receipt["pp"],
        receipt["consumed_train_samples"]) != (event, rank, rank, 0, 0, 1600):
        raise ValueError(f"wrong rank or sample boundary in {root} {rank} {event}")
    if checkpoint is not None and receipt["checkpoint"] != checkpoint:
        raise ValueError(f"TP {rank} loaded a different checkpoint descriptor")
    data = receipt["data"]
    if event == "forward51":
        if len(data["microbatches"]) != 8 or set(data["first_dropout"]) != {"embedding", "attention"}:
            raise ValueError(f"incomplete forward capture in {root} rank {rank}")
    return data


def disk_state(manifest, extents, tp, saved):
    key = f"rng_state/shard_0.{tp}_1.4"
    disk = {"rng": manifest["rng_values"][key], "optimizer": {}}
    for name, shard in saved["optimizer"].items():
        start, stop = shard["bucket_range"]
        values = {}
        for field in ("param", "exp_avg", "exp_avg_sq"):
            logical_key = shard["dcp_key_prefix"] + "." + field
            values[field] = extents.get((logical_key, (start,)), {"missing_extent": [logical_key, start, stop]})
        disk["optimizer"][name] = values
    return disk


def persisted_fields(snapshot):
    return {"rng": {k: v for k, v in snapshot["rng"].items() if k != "default_npu"},
            "optimizer": {n: {k: s[k] for k in ("param", "exp_avg", "exp_avg_sq")}
                          for n, s in snapshot["optimizer"].items()}}


def rank_differences(output):
    result = {}
    manifest = json.loads((output / "checkpoint50.json").read_text())
    checkpoint = {"file": str(output.resolve() / "fresh/checkpoints/iter_0000050/.metadata"),
                  "sha256": manifest["files"][".metadata"]["sha256"]}
    extents = {(r["key"], tuple(r["tensor_offset"])): r["value"]
               for r in manifest["storage"] if "value" in r}
    for rank in range(4):
        fresh = output / "fresh"
        resume = output / "resume"
        saved = read(fresh, rank, "save50")
        loaded = read(resume, rank, "load50", checkpoint)
        warm_entry = read(fresh, rank, "before51")
        cold_entry = read(resume, rank, "before51")
        pairs = {"save_to_load": (saved, loaded), "fresh_save_to_step": (saved, warm_entry),
                 "cold_load_to_step": (loaded, cold_entry), "step_entry": (warm_entry, cold_entry)}
        disk = disk_state(manifest, extents, rank, saved)
        pairs["save_to_disk"] = (persisted_fields(saved), disk)
        pairs["disk_to_load"] = (disk, persisted_fields(loaded))
        for event in ("forward51", "grad51", "after51"):
            pairs[event] = (read(fresh, rank, event), read(resume, rank, event))
        result[rank] = {name: list(differences(a, b)) for name, (a, b) in pairs.items()}
    return result
