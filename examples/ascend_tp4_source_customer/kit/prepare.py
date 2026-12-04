"""Stage the pinned source and the narrowly scoped Ascend changes."""
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

KIT = Path(__file__).resolve().parent
PATCH = KIT / "patches" / "megatron-ascend.patch"
HUNK = re.compile(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[^\n]*\n")
DATA_OPTIONS = {
    "--train-data-path": ("indexed/train_text_document", (".bin", ".idx")),
    "--valid-data-path": ("indexed/validation_text_document", (".bin", ".idx")),
    "--test-data-path": ("indexed/test_text_document", (".bin", ".idx")),
    "--vocab-file": ("tokenizer/vocab.json", ("",)),
    "--merge-file": ("tokenizer/merges.txt", ("",)),
}


def workload(data):
    args = json.loads((KIT / "workload.json").read_text())
    for flag, (relative, suffixes) in DATA_OPTIONS.items():
        operand = data / relative
        for suffix in suffixes:
            file = Path(str(operand) + suffix)
            if not file.is_file() or file.stat().st_size == 0:
                raise ValueError(f"missing or empty input: {file}")
            if suffix == ".idx":
                with file.open("rb") as stream:
                    if stream.read(9) != b"MMIDIDX\x00\x00":
                        raise ValueError(f"invalid Megatron indexed dataset header: {file}")
        args[args.index(flag) + 1] = str(operand)
    args[args.index("--distributed-backend") + 1] = "hccl"
    # On 950DT the adaptor's fused causal path requests an unsupported fixed mask.
    args.append("--no-masked-softmax-fusion")
    return args


def verify_sources():
    for entry in (KIT / "sources.sha256").read_text().splitlines():
        expected, name = entry.split("  ", 1)
        with (KIT / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        print(f"{name}: OK", flush=True)


def apply_patch(root):
    """Apply the bundled text diff at exact offsets, without fuzz or path changes."""
    edits = {}
    sections = re.split(rb"(?m)(?=^--- a/)", PATCH.read_bytes())
    if sections[0] or len(sections) < 2:
        raise ValueError(f"invalid unified patch: {PATCH.name}")
    for section in sections[1:]:
        name, new_header, body = section.removeprefix(b"--- a/").split(b"\n", 2)
        relative = Path(name.decode("utf-8"))
        if new_header != b"+++ b/" + name or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"invalid patch path: {relative}")
        target = root / relative
        if target in edits or not target.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"invalid patch target: {relative}")
        original = target.read_bytes().splitlines(keepends=True)
        updated = []
        cursor = 0
        chunks = re.split(rb"(?m)(?=^@@ )", body)
        if chunks[0] or len(chunks) < 2:
            raise ValueError(f"missing patch hunks: {relative}")
        for chunk in chunks[1:]:
            match = HUNK.match(chunk)
            if match is None:
                raise ValueError(f"invalid patch hunk: {relative}")
            old_line, old_count, new_line, new_count = (
                int(value or 1) for value in match.groups()
            )
            lines = chunk[match.end():].splitlines(keepends=True)
            old = [line[1:] for line in lines if line.startswith((b" ", b"-"))]
            new = [line[1:] for line in lines if line.startswith((b" ", b"+"))]
            start = old_line - 1
            if (
                any(not line.startswith((b" ", b"-", b"+")) for line in lines)
                or len(old) != old_count or len(new) != new_count
                or start < cursor or len(updated) + start - cursor != new_line - 1
                or original[start:start + old_count] != old
            ):
                raise ValueError(f"patch does not match {relative}:{old_line}")
            updated.extend(original[cursor:start])
            updated.extend(new)
            cursor = start + old_count
        edits[target] = b"".join(updated + original[cursor:])
    for target, contents in edits.items():
        target.write_bytes(contents)
        print(f"patched {target.relative_to(root)}", flush=True)


def stage(output):
    for name in ("mcore", "te", "adaptor"):
        destination = output / "source" / name
        destination.mkdir(parents=True)
        with tarfile.open(KIT / "sources" / f"{name}.tar.gz") as source:
            source.extractall(destination, filter="data")
    apply_patch(output / "source" / "mcore")


if __name__ == "__main__":
    output, data = map(Path, sys.argv[1:])
    verify_sources()
    args = workload(data)
    (output / "effective-workload.json").write_text(json.dumps(args, indent=2) + "\n")
    input_files = []
    for relative, suffixes in DATA_OPTIONS.values():
        for suffix in suffixes:
            file = data / (relative + suffix)
            input_files.append({"path": str(file), "bytes": file.stat().st_size})
    (output / "data-inputs.json").write_text(json.dumps(input_files, indent=2) + "\n")
    stage(output)
