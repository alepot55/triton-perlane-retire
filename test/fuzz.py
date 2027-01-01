"""Random loops, compiled with and without the pass, must give the same result.

Every case is a Triton kernel with a random `while` loop: conditions of one to
three comparisons, updates that are masked, half masked or not masked at all,
counters that go up and down, signed and unsigned, masked loads, flags, floats
and nested loops. Most of these loops must not be rewritten, and the test is
that the pass knows which ones. The PTX is run by ptx_warp.py in two orders of
the lanes.

  python test/fuzz.py --cases 200 --seed 0

Prints how many loops were rewritten and exits with 1 if one of them gives
another result. Cases that do not end are left out.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import os
import pathlib
import random
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench"), str(HERE.parent / "python")]
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import numpy as np  # noqa: E402

DATA = 64  # elements of the array the loops read, a power of two
PROGRAMS = 2


class Loop:
    """Writes one kernel."""

    def __init__(self, seed):
        self.r = random.Random(seed)
        self.unsigned = self.r.random() < 0.3
        self.dtype = "tl.uint32" if self.unsigned else "tl.int32"
        self.ints = ["a", "b", "c", "t"][: self.r.randint(2, 4)]
        self.has_flag = self.r.random() < 0.5
        self.has_float = self.r.random() < 0.5
        self.block = self.r.choice([32, 32, 32, 64])
        # Most loops are close to correct: what is read after the loop is masked
        # with the lane condition, except for `wild`, which can be anything.
        # A loop with an error in one place shows if the pass checks that place.
        self.close = self.r.random() < 0.8
        self.wild = self.r.choice([None, *self.ints, "flag", "f"])
        self.moving = self.r.choice([v for v in self.ints])

    def const(self):
        return str(self.r.choice([0, 0, 1, 2, 3, 7, 16, 30]))

    def value(self):
        r = self.r
        return r.choice([
            lambda: r.choice(self.ints), lambda: r.choice(self.ints), lambda: "lim", self.const,
            lambda: f"({r.choice(self.ints)} + {r.choice(['1', '2', 'lim'])})",
            lambda: f"({r.choice(self.ints)} & {r.choice([1, 3, 15])})",
        ])()

    def compare(self):
        r = self.r
        if self.has_flag and r.random() < 0.3:
            return r.choice(["flag", "(~flag)"])
        if self.has_float and r.random() < 0.15:
            return f"(f {r.choice(['<', '<=', '>'])} {r.choice(['4.0', '100.0'])})"
        left = r.choice(self.ints)
        right = r.choice(["lim", self.const(), r.choice(self.ints)])
        return f"({left} {r.choice(['<', '<', '<=', '>', '>=', '!=', '!=', '=='])} {right})"

    def condition(self):
        self.parts = parts = [self.compare() for _ in range(self.r.choice([1, 1, 2, 2, 3]))]
        out = parts[0]
        for p in parts[1:]:
            out = f"({out} {self.r.choice(['&', '&', '|'])} {p})"
        return out

    def mask(self):
        """Usually the lane condition, sometimes with more, sometimes not it."""
        r = self.r
        return r.choices(
            ["active", f"(active & {self.compare()})", f"(active | {self.compare()})",
             self.compare(), r.choice(self.parts)], [10, 4, 1, 1, 4])[0]

    def load(self, mask):
        index = f"({self.r.choice(self.ints)} & {DATA - 1})"
        return f"tl.load(data + {index}, mask={mask}, other={self.r.choice([0, 0, 1])})" \
               f".to({self.dtype})"

    def update(self, v):
        r, m = self.r, self.mask()
        if self.close and v == self.moving and v != self.wild:
            # A counter, not masked. It is not read after the loop.
            return r.choice([f"{v} + 1", f"{v} + 1", f"{v} + 2", f"{v} - 1", f"{v} - 1",
                             f"{v} >> 1", f"{v} & ({v} - 1)", f"{v} + tl.where({m}, 1, 2)"])
        if self.close and v != self.wild:
            m = r.choice(["active"] * 6 + [f"(active & {self.compare()})"] * 3
                         + [r.choice(self.parts)])
            return r.choice([
                f"tl.where({m}, {self.value()}, {v})", f"tl.where({m}, {v} + 1, {v})",
                f"tl.where(~{m}, {v}, {self.value()})", f"{v} + tl.where({m}, {self.value()}, 0)",
                f"{v} | tl.where({m}, {self.value()}, 0)", f"{v} + {m}.to({self.dtype})",
                f"tl.where({m}, {self.load(m)}, {v})", f"{v} + {self.load(m)}",
                f"{v} ^ tl.where({m}, {self.value()}, 0)", f"{v} - tl.where({m}, 1, 0)"])
        return r.choices([
            f"tl.where({m}, {self.value()}, {v})",
            f"tl.where({m}, {v} + {r.choice([1, 1, 2])}, {v})",
            f"tl.where(~{m}, {v}, {self.value()})",
            f"{v} + tl.where({m}, {self.value()}, 0)",
            f"{v} + 1", f"{v} - 1", f"{v} + {self.const()}",
            f"{v} >> 1", f"{v} & ({v} - 1)",
            f"{v} | tl.where({m}, {self.value()}, 0)",
            f"tl.where({m}, {self.load(m)}, {v})",
            f"{v} + {self.load(m)}",
            f"{v} + {m}.to({self.dtype})",
            f"tl.where({self.compare()}, tl.where({m}, {self.value()}, {v}), {v})",
            self.load(m), self.value(), v,
        ], [6, 6, 2, 6, 5, 3, 1, 1, 2, 2, 5, 4, 3, 2, 1, 1, 1])[0]

    def source(self, name):
        r, out = self.r, []
        w = out.append
        w("@triton.jit")
        w(f"def {name}(data, out, n, BLOCK: tl.constexpr):")
        w("    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
        w(f"    lim = tl.load(data + (i & {DATA - 1})).to({self.dtype})")
        for v in self.ints:
            init = r.choice(["zero", "zero", "zero", f"zero + {self.const()}", "lim",
                             f"tl.load(data + ((i * 7 + 3) & {DATA - 1})).to({self.dtype})"])
            w(f"    {v} = " + init.replace("zero", f"tl.zeros((BLOCK,), {self.dtype})"))
        if self.has_flag:
            w(f"    flag = {self.compare().replace('(~flag)', '(lim > 3)').replace('flag', '(lim > 3)').replace('(f ', '(lim.to(tl.float32) ')}")
        if self.has_float:
            w("    f = tl.zeros((BLOCK,), tl.float32)" + r.choice(["", "", " + 1.5", " * -1.0"]))
        cond = self.condition()
        if self.close and self.moving not in cond and r.random() < 0.8:
            step = r.choice(["< lim", "> 0", "!= 0", "<= 9", "!= lim", ">= 2"])
            cond = r.choice([f"({self.moving} {step})", f"({cond} & ({self.moving} {step}))"])
        w(f"    while tl.max({cond}.to(tl.int32)) > 0:")
        w(f"        active = {cond}")
        body = [f"{v} = {self.update(v)}" for v in self.ints if r.random() < 0.9]
        if self.has_flag:
            m = "active" if self.close and self.wild != "flag" else self.mask()
            body.append("flag = " + r.choice([
                f"flag | ({m} & {self.compare()})", f"flag & {self.compare()}",
                f"tl.where({m}, {self.compare()}, flag)", self.compare()]))
        if self.has_float:
            m = "active" if self.close and self.wild != "f" else self.mask()
            body.append("f = " + r.choice([
                f"f + tl.where({m}, {r.choice(self.ints)}.to(tl.float32), 0.0)",
                f"tl.where({m}, f * 0.5 + 1.0, f)", f"f + tl.where({m}, 1.5, 0.0)",
                f"f + 1.0", f"f - tl.where({m}, 0.25, 0.0)"]))
        r.shuffle(body)
        for line in body:
            w("        " + line)
        if r.random() < 0.4:  # a nested loop
            v = r.choice(self.ints)
            start = r.choice(["active", "active", self.compare()])
            w(f"        k = tl.zeros((BLOCK,), {self.dtype})")
            w(f"        end = tl.where({start}, lim & 7, {r.choice([0, 0, 0, 1])})")
            w(f"        part = tl.zeros((BLOCK,), {self.dtype})")
            w("        while tl.max((k < end).to(tl.int32)) > 0:")
            w("            inner = k < end")
            w(f"            part += {r.choice(['tl.where(inner, k + 1, 0)', 'k'])}")
            if r.random() < 0.4:
                w(f"            {v} += tl.where({r.choice(['inner', 'inner & active'])}, 1, 0)")
            if r.random() < 0.4:  # and one inside it
                w(f"            q = tl.zeros((BLOCK,), {self.dtype})")
                w(f"            stop = tl.where({r.choice(['inner', 'inner', 'active'])}, k & 3, 0)")
                w("            while tl.max((q < stop).to(tl.int32)) > 0:")
                w(f"                part += {r.choice(['tl.where(q < stop, q + 1, 0)', 'q', '1'])}")
                w("                q += 1")
            w(f"            k = {r.choice(['k + 1', 'tl.where(inner, k + 1, k)'])}")
            w(f"        {v} += tl.where({r.choice(['active', 'active', self.compare()])}, part, 0)")
        readable = [v for v in self.ints if not (self.close and v == self.moving)] or self.ints
        live = r.sample(readable, r.randint(1, len(readable)))
        for k, v in enumerate(live):
            w(f"    tl.store(out + i + {k} * n, {v}.to(tl.int32))")
        if self.has_float:
            w("    tl.store((out + i + 4 * n).to(tl.pointer_type(tl.float32)), f)")
        if self.has_flag and r.random() < 0.4:
            w("    tl.store(out + i + 5 * n, flag.to(tl.int32))")
        return "\n".join(out) + "\n\n\n"


def run_chunk(job):
    seeds, directory, max_steps = job
    os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(dir=directory)
    import warnings
    warnings.simplefilter("ignore")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    import kernels
    import perlane_retire
    import ptx_warp

    path = pathlib.Path(directory) / f"loops_{seeds[0]}.py"
    path.write_text("import triton\nimport triton.language as tl\n\n\n"
                    + "".join(Loop(s).source(f"loop_{s}") for s in seeds))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)

    results = []
    for seed in seeds:
        block, aligned = Loop(seed).block, seed % 2 == 1
        fn, sig = getattr(module, f"loop_{seed}"), dict(data="*i32", out="*i32", n="i32")
        n = block * PROGRAMS
        data = np.random.default_rng(seed).integers(0, 24, size=DATA).astype(np.int32)

        def run(ptx, order, steps):
            out = np.zeros(6 * n, np.int32)
            ptx_warp.launch(ptx, [data, out, n], PROGRAMS, order, seed, steps)
            return out

        try:
            base = kernels.compile_ptx(fn, sig, dict(BLOCK=block), aligned=aligned)
        except Exception as e:
            results.append((seed, f"not compiled: {type(e).__name__}"))
            continue
        perlane_retire.enable()
        try:
            ours = kernels.compile_ptx(fn, sig, dict(BLOCK=block), aligned=aligned)
        except Exception as e:
            results.append((seed, f"WRONG the pass breaks the compilation: {e}"))
            continue
        finally:
            perlane_retire.disable()
        fired = base.count("redux.sync") - ours.count("redux.sync")
        if "redux.sync" not in base:
            results.append((seed, "no loop left"))
            continue
        if not fired:
            results.append((seed, "refused"))
            continue
        try:
            expected = run(base, "converged", max_steps)
        except NotImplementedError as e:
            results.append((seed, f"not run: {e}"))
            continue
        except ptx_warp.PtxError as e:
            results.append((seed, "does not end" if "end" in str(e) else f"ERROR {e}"))
            continue
        try:
            same = all(np.array_equal(expected, run(ours, o, s)) for o, s in
                       (("converged", 4 * max_steps), ("random", 200 * max_steps)))
            results.append((seed, "rewritten" if same else "WRONG"))
        except NotImplementedError as e:
            results.append((seed, f"not run: {e}"))
        except ptx_warp.PtxError as e:
            results.append((seed, f"WRONG {e}"))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--show", type=int, help="print the kernel of this seed")
    args = ap.parse_args()
    if args.show is not None:
        print(Loop(args.show).source(f"loop_{args.show}"))
        return 0
    seeds = list(range(args.seed, args.seed + args.cases))
    count, wrong = collections.Counter(), []
    with tempfile.TemporaryDirectory(prefix="perlane-fuzz-") as tmp:
        jobs = [(seeds[i:i + 10], tmp, args.max_steps) for i in range(0, len(seeds), 10)]
        with ProcessPoolExecutor(os.cpu_count()) as pool:
            for chunk in pool.map(run_chunk, jobs):
                for seed, what in chunk:
                    count[what.split()[0] if what[:5] in ("WRONG", "ERROR") else what] += 1
                    if what[:5] in ("WRONG", "ERROR"):
                        wrong.append((seed, what))
    for what, k in count.most_common():
        print(f"{k:>6}  {what}")
    for seed, what in wrong[:20]:
        print(f"seed {seed}: {what}")
    print("FAIL" if wrong else "PASS")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
