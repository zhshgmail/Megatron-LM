"""Read the simple_value TensorBoard events in the supplied target6 receipts offline."""
import argparse
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_compare import TAGS, grade


def varint(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("invalid protobuf varint")


def fields(data):
    pos = 0
    while pos < len(data):
        key, pos = varint(data, pos)
        wire = key & 7
        if wire == 0:
            value, pos = varint(data, pos)
        else:
            if wire == 2:
                length, pos = varint(data, pos)
            else:
                length = {1: 8, 5: 4}[wire]
            value = data[pos:pos + length]
            if len(value) != length:
                raise ValueError("truncated protobuf field")
            pos += length
        yield key >> 3, value


def event_reader(directory, **kwargs):
    directory = Path(directory)
    path, = directory.glob("events.out.tfevents.*")
    events = {tag: [] for tag in TAGS}
    with path.open("rb") as f:
        while header := f.read(12):
            length, = struct.unpack("<Q", header[:8])
            record = dict(fields(f.read(length)))
            assert len(f.read(4)) == 4
            for number, submessage in fields(record.get(5, b"")):
                if number == 1:
                    value = dict(fields(submessage))
                    name = value.get(1, b"").decode()
                    if name in events:
                        score, = struct.unpack("<f", value[2])
                        events[name].append(SimpleNamespace(step=record[2], value=score))
    acc = SimpleNamespace(Scalars=events.__getitem__)
    acc.Reload = lambda: acc
    return acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    receipt = args.inputs / "target6"
    import compare
    readers = SimpleNamespace(EventAccumulator=event_reader)
    with patch.dict(sys.modules, {"tensorboard.backend.event_processing.event_accumulator": readers}):
        # The previous kit produced no per-rank probes. Exercise its real logs, metadata and scalars.
        report = compare.compare(receipt)
    assert report["matched_cold_replay"] is False and report["exactMatches"] == 198
    fresh, cold = report["fresh"]["scalars"], report["resume"]["scalars"]
    scores = grade(fresh, cold)
    root_grade = json.loads((args.inputs / "target6-grade.json").read_text())
    assert scores == root_grade["perTagResumeSteps51to100"]
    assert sum(50 - v["unequal"] for v in scores.values()) == 198
    assert all(not v["unequal"] for v in grade(fresh, fresh).values())
    for k in TAGS:
        print(k, fresh[k][51], cold[k][51], scores[k])
