"""Explicit local build: python -m examples.build_heun. No external dependencies."""

import os
import subprocess
import sys
from pathlib import Path
import tempfile

from src.heun_native import SOURCE, library_path


def build():
    if sys.platform not in ("darwin", "linux"):
        raise RuntimeError("The optional native Heun build supports macOS and Linux")
    target = library_path()
    target.parent.mkdir(exist_ok=True)
    shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        subprocess.run(["cc", "-std=c11", "-O3", "-fPIC", shared,
                        "-fno-fast-math", "-ffp-contract=off", str(SOURCE), "-o", str(staged)],
                       check=True)
        os.replace(staged, target)
    return target


if __name__ == "__main__":
    print(f"Built {build()}")
    print("Set BRAIN_NATIVE_HEUN=1 before starting Python to enable the float32 CPU kernel.")
