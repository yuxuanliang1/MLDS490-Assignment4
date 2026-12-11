"""Atomic result files and run provenance."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import sys
from tempfile import NamedTemporaryFile


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def execution():
    return {
        "command": shlex.join([sys.executable, "-m", "part1", *sys.argv[1:]]),
        "hostname": socket.gethostname(),
        "allocation": os.getenv("NOMAD_ALLOC_ID"),
        "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "nvidia_visible_devices": os.getenv("NVIDIA_VISIBLE_DEVICES"),
    }
