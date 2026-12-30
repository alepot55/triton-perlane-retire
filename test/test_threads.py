"""bench/threads.cu against the references of bench/kernels.py, on the CPU.

The benchmark compares Triton with this file, so the two must compute the same
thing. Needs g++ or another C++ compiler in CXX.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))

import numpy as np  # noqa: E402
from kernels import KERNELS  # noqa: E402

N = 1000


def main() -> int:
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        lib = pathlib.Path(tmp) / "threads.so"
        subprocess.run([os.environ.get("CXX", "g++"), "-O1", "-shared", "-fPIC", "-x", "c++",
                        str(HERE.parent / "bench" / "threads.cu"), "-o", str(lib)], check=True)
        dll = ctypes.CDLL(str(lib))
        for name, case in KERNELS.items():
            args = case.make(N, np.random.default_rng(1))
            c = [ctypes.c_void_p(a.ctypes.data) if isinstance(a, np.ndarray) else ctypes.c_int(a)
                 for a in args]
            for i in range(N):
                getattr(dll, name)(*c, ctypes.c_int(i))
            if case.reference is None:
                ok, note = args[case.out].min() >= 1, "ran, no reference"
            else:
                ok, note = np.array_equal(args[case.out], case.reference(args)), "equal to the reference"
            print(f"{name:<12}{note if ok else 'DIFFERS'}")
            failed += not ok
    print("FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
