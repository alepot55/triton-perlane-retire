"""The kernels of bench/kernels.py, with and without the pass, on the CPU.

Each one is compiled to PTX for sm_89 with and without the pass, for any
pointers and for aligned ones as in most launches, and both are run by ptx_warp.py on
the same input. The pass must fire, the results must be the same bit for bit,
in both orders of the lanes, and equal to the reference.

  PERLANE_RETIRE_LIB=<build>/libPerLaneLoopRetirement.so \\
  PYTHONPATH=<this repo>/python python test/test_kernels.py
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="perlane-cache-")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench"), str(HERE.parent / "python")]

import numpy as np  # noqa: E402

PROGRAMS = 2


def check(job):
    name, block, aligned = job
    import kernels
    import perlane_retire
    import ptx_warp

    case = kernels.KERNELS[name]
    const = {**case.constexprs, "BLOCK": block}
    base = kernels.compile_ptx(case.fn, case.signature, const, aligned=aligned)
    perlane_retire.enable()
    ours = kernels.compile_ptx(case.fn, case.signature, const, aligned=aligned)
    perlane_retire.disable()

    # The last lanes have nothing to do.
    n = PROGRAMS * block - (16 if aligned else 5)
    args = case.make(n, np.random.default_rng(block))

    def run(ptx, order):
        copy = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
        issued, _ = ptx_warp.launch(ptx, copy, PROGRAMS, order)
        return copy[case.out], sum(issued.values())

    expected, before = run(base, "converged")
    result, after = run(ours, "converged")
    shuffled, _ = run(ours, "random")
    errors = []
    if case.reference is not None and not np.array_equal(expected, case.reference(args)):
        errors.append("Triton differs from the reference")
    if result.tobytes() != expected.tobytes() or shuffled.tobytes() != expected.tobytes():
        errors.append("the pass changes the result")
    if "redux.sync" not in base or "redux.sync" in ours or ours.count("bar.warp.sync") != 1:
        errors.append("the pass did not fire")
    return name, block, aligned, before, after, errors


def main() -> int:
    import kernels

    jobs = [(k, b, a) for k in kernels.KERNELS for b in (32, 64) for a in (False, True)]
    failed = 0
    print(f"{'kernel':<12}{'tile':>5}{'aligned':>9}{'issued':>9}{'with the pass':>15}")
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for name, block, aligned, before, after, errors in pool.map(check, jobs):
            print(f"{name:<12}{block:>5}{'yes' if aligned else 'no':>9}{before:>9}{after:>15}  {', '.join(errors) or 'ok'}")
            failed += bool(errors)
    print("FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
