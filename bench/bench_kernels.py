"""All the kernels of kernels.py on a GPU: Triton, Triton with the pass, CUDA.

For each kernel it launches

  * the Triton kernel as it is, with tiles of 32, 64 and 128 on one warp and of
    128 on four, the default of Triton;
  * the same with the pass, on one warp;
  * the CUDA kernel of threads.cu, one thread per element (needs cupy).

It checks that the pass leaves every bit of the result as it was, and that the
result is the reference. The time is that of many launches in a row between
two CUDA events, divided by their number, so the launch from Python is hidden
behind the work of the GPU. The versions take turns, so a change of the clock
falls on all of them.

  PERLANE_RETIRE_LIB=<build>/libPerLaneLoopRetirement.so PYTHONPATH=python \\
    python bench/bench_kernels.py --json results.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import statistics
import sys

import numpy as np
import torch
import triton

import perlane_retire
from kernels import KERNELS

TILES = [(32, 1), (64, 1), (128, 1), (128, 4)]


def load_cuda():
    try:
        import cupy
    except ImportError:
        print("no cupy: without the CUDA kernels", file=sys.stderr)
        return None
    source = (pathlib.Path(__file__).parent / "threads.cu").read_text()
    # `restrict` and one thread per element, as in the Triton kernels.
    return cupy.RawModule(code=source, options=("-std=c++17",))


def launches_of(name, case, args, n, module):
    """{(version, tile, warps): (function that launches once, PTX or None)}"""
    out = {}
    for version in ("triton", "pass"):
        for block, warps in TILES:
            if version == "pass" and warps != 1:
                continue
            grid = (triton.cdiv(n, block),)

            def launch(grid=grid, block=block, warps=warps):
                return case.fn[grid](*args, **case.constexprs, BLOCK=block, num_warps=warps)

            out[version, block, warps] = launch
    if module is not None:
        kernel = module.get_function(name)
        raw = tuple(np.uint64(a.data_ptr()) if torch.is_tensor(a) else np.int32(a) for a in args)
        threads = triton.cdiv(n, 256) * 256
        out["cuda", 256, 8] = lambda: kernel((threads,), (256,), raw)
    return out


def switch(version):
    perlane_retire.enable() if version == "pass" else perlane_retire.disable()


def timed(launch, repeat):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeat):
        launch()
    end.record()
    torch.cuda.synchronize()
    return begin.elapsed_time(end) * 1e3 / repeat


def measure(name, n, rounds, module):
    case = KERNELS[name]
    host = case.make(n, np.random.default_rng(0))
    expected = case.reference(host) if case.reference else None
    args = [torch.as_tensor(a, device="cuda") if isinstance(a, np.ndarray) else a for a in host]
    result = args[case.out]
    launches = launches_of(name, case, args, n, module)

    rows, repeats = {}, {}
    for key, launch in launches.items():
        version = key[0]
        switch(version)
        result.fill_(-7)
        handle = launch()
        torch.cuda.synchronize()
        got = result.cpu().numpy()
        if expected is None and version == "triton":
            expected = got
        wrong = int((got.view(np.int32) != expected.view(np.int32)).sum())
        # A multiply and an add fused in another place change the last bit.
        may_differ = version == "cuda" and case.reference is None
        if wrong and not may_differ:
            raise SystemExit(f"{name} {key}: {wrong} results of {n} are wrong")
        row = dict(kernel=name, version=version, tile=key[1], warps=key[2], different=wrong)
        if version != "cuda":
            row["redux"] = handle.asm["ptx"].count("redux.sync")
            if version == "pass" and row["redux"]:
                print(f"{name}, tile {key[1]}: the pass leaves the loop as it is", file=sys.stderr)
                continue
        rows[key] = row
        timed(launch, 3)
        repeats[key] = int(np.clip(5000 / timed(launch, 5), 5, 200))  # about 5 ms

    if not any(version == "pass" for version, *_ in rows):
        raise SystemExit(f"{name}: the pass did not fire with any tile")
    launches = {key: launches[key] for key in rows}
    times = {key: [] for key in launches}
    for _ in range(rounds):
        for key, launch in launches.items():
            switch(key[0])
            launch()
            times[key].append(timed(launch, repeats[key]))
    switch("triton")
    for key, t in times.items():
        rows[key].update(us=statistics.median(t), low=min(t), high=max(t), rounds=rounds, repeat=repeats[key])
    return list(rows.values())


def best(rows, version):
    mine = [r for r in rows if r["version"] == version]
    return min(mine, key=lambda r: r["us"]) if mine else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernels", nargs="+", default=list(KERNELS), choices=list(KERNELS))
    ap.add_argument("--n", type=int, default=1 << 20)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--json")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("no CUDA device: test/test_kernels.py runs these kernels on the CPU")
        return 0
    gpu = torch.cuda.get_device_properties(0)
    if torch.cuda.get_device_capability()[0] < 8:
        print("redux.sync needs sm_80: on this GPU Triton writes another loop, and the pass has nothing to do")
        return 0
    module = load_cuda()
    print(f"{gpu.name}, Triton {triton.__version__}, PyTorch {torch.__version__}, {a.n} elements, "
          f"median of {a.rounds}, microseconds. Best tile of each version.")
    print(f"{'kernel':<12}{'Triton':>10}{'pass':>10}{'CUDA':>10}{'times faster':>14}{'of CUDA':>9}")
    everything = []
    for name in a.kernels:
        rows = measure(name, a.n, a.rounds, module)
        everything += rows
        base, ours, cuda = (best(rows, v) for v in ("triton", "pass", "cuda"))
        c = f"{cuda['us']:>10.1f}" if cuda else f"{'':>10}"
        share = f"{ours['us'] / cuda['us']:>8.2f}x" if cuda else ""
        print(f"{name:<12}{base['us']:>10.1f}{ours['us']:>10.1f}{c}{base['us'] / ours['us']:>13.2f}x{share}", flush=True)
    if a.json:
        about = dict(gpu=gpu.name, triton=triton.__version__, torch=torch.__version__,
                     python=platform.python_version(), n=a.n)
        pathlib.Path(a.json).write_text(json.dumps(dict(about=about, rows=everything), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
