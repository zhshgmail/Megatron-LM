"""Stage the pinned source and the narrowly scoped Ascend changes."""
import json
import sys
import tarfile
from pathlib import Path

KIT = Path(__file__).resolve().parent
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
    return args


def stage(output):
    for name in ("mcore", "te", "adaptor"):
        destination = output / "source" / name
        destination.mkdir(parents=True)
        with tarfile.open(KIT / "sources" / f"{name}.tar.gz") as source:
            source.extractall(destination, filter="data")


if __name__ == "__main__":
    output, data = map(Path, sys.argv[1:])
    args = workload(data)
    (output / "effective-workload.json").write_text(json.dumps(args, indent=2) + "\n")
    input_files = []
    for relative, suffixes in DATA_OPTIONS.values():
        for suffix in suffixes:
            file = data / (relative + suffix)
            input_files.append({"path": str(file), "bytes": file.stat().st_size})
    (output / "data-inputs.json").write_text(json.dumps(input_files, indent=2) + "\n")
    stage(output)
