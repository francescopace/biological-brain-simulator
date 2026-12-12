"""Explicit local build of the optional conductance-LIF v2 CPU kernel."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

from examples.lif_native import SOURCE, library_path


def build():
    if sys.platform not in ("darwin", "linux"):
        raise RuntimeError("The optional native LIF build supports macOS and Linux")
    target = library_path()
    target.parent.mkdir(exist_ok=True)
    shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        subprocess.run(["cc", "-std=c11", "-O3", "-fPIC", shared,
                        "-fno-fast-math", "-ffp-contract=off", str(SOURCE),
                        "-lm", "-o", str(staged)], check=True)
        os.replace(staged, target)
    return target


if __name__ == "__main__":
    print(f"Built {build()}")
    print("Set BRAIN_NATIVE_LIF=1 to enable the float64 CPU kernel for LIF v2.")
