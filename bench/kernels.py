"""Triton kernels in which each lane has its own trip count.

One place for the tests, which compile them and run their PTX on the CPU, and
for the benchmark, which launches them on a GPU. Each entry of KERNELS has the
kernel, its signature, a function that makes the input, and a NumPy or Python
reference for the result.

Every kernel is written as a Triton user would write it: a mask `active` for
the lanes that still have work, and `while tl.max(active.to(tl.int32)) > 0`.
"""

from __future__ import annotations

import dataclasses
from typing import Callable

import numpy as np
import triton
import triton.language as tl


# ---- integer sum: the benchmark of the first version ------------------------


@triton.jit
def sum_kernel(inp, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    trip = tl.load(inp + i, mask=valid, other=0)
    acc = tl.zeros((BLOCK,), tl.int32)
    j = tl.zeros((BLOCK,), tl.int32)
    while tl.max((j < trip).to(tl.int32)) > 0:
        active = j < trip
        acc = acc + tl.where(active, j, 0)
        j = j + 1
    tl.store(out + i, acc, mask=valid)


# ---- greatest common divisor: a loop that no formula replaces ---------------


@triton.jit
def gcd_kernel(a, b, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    x = tl.load(a + i, mask=valid, other=0)
    y = tl.load(b + i, mask=valid, other=0)
    while tl.max((y != 0).to(tl.int32)) > 0:
        active = y != 0
        r = x % tl.where(active, y, 1)
        x = tl.where(active, y, x)
        y = tl.where(active, r, 0)
    tl.store(out + i, x, mask=valid)


# ---- Collatz: number of steps to reach 1 ------------------------------------


@triton.jit
def collatz_kernel(inp, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    x = tl.load(inp + i, mask=valid, other=1).to(tl.int64)
    steps = tl.zeros((BLOCK,), tl.int32)
    while tl.max((x > 1).to(tl.int32)) > 0:
        active = x > 1
        odd = (x & 1) == 1
        x = tl.where(active, tl.where(odd, 3 * x + 1, x >> 1), x)
        steps += tl.where(active, 1, 0)
    tl.store(out + i, steps, mask=valid)


# ---- Mandelbrot: a condition on floats joined to a bound --------------------


@triton.jit
def mandelbrot_kernel(cr, ci, out, n, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    x0 = tl.load(cr + i, mask=valid, other=0.0)
    y0 = tl.load(ci + i, mask=valid, other=0.0)
    x = tl.zeros((BLOCK,), tl.float32)
    y = tl.zeros((BLOCK,), tl.float32)
    it = tl.zeros((BLOCK,), tl.int32)
    active = valid
    while tl.max(active.to(tl.int32)) > 0:
        xt = x * x - y * y + x0
        yt = 2.0 * x * y + y0
        x = tl.where(active, xt, x)
        y = tl.where(active, yt, y)
        it += tl.where(active, 1, 0)
        active = active & (x * x + y * y <= 4.0) & (it < LIMIT)
    tl.store(out + i, it, mask=valid)


# ---- sparse matrix times vector, CSR, one row per lane ----------------------


@triton.jit
def spmv_kernel(indptr, indices, vals, x, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    k = tl.load(indptr + i, mask=valid, other=0)
    end = tl.load(indptr + i + 1, mask=valid, other=0)
    acc = tl.zeros((BLOCK,), tl.float32)
    while tl.max((k < end).to(tl.int32)) > 0:
        active = k < end
        col = tl.load(indices + k, mask=active, other=0)
        v = tl.load(vals + k, mask=active, other=0.0)
        acc += v * tl.load(x + col, mask=active, other=0.0)
        k += 1
    tl.store(out + i, acc, mask=valid)


# ---- lookup in a hash table with linear probing -----------------------------


@triton.jit
def probe_kernel(table, keys, out, n, MASK: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    key = tl.load(keys + i, mask=valid, other=0)
    slot = (key * 40503) & MASK
    cur = tl.load(table + slot, mask=valid, other=-1)
    while tl.max(((cur != key) & (cur != -1)).to(tl.int32)) > 0:
        active = (cur != key) & (cur != -1)
        slot = tl.where(active, (slot + 1) & MASK, slot)
        cur = tl.where(active, tl.load(table + slot, mask=active, other=-1), cur)
    tl.store(out + i, tl.where(cur == key, slot, -1), mask=valid)


# ---- walk of a finite automaton, one text per lane --------------------------


@triton.jit
def dfa_kernel(trans, accept, text, offsets, out, n, start, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    lo = tl.load(offsets + i, mask=valid, other=0)
    hi = tl.load(offsets + i + 1, mask=valid, other=0)
    pos = lo
    state = tl.zeros((BLOCK,), tl.int32) + start
    done = tl.load(accept + state) != 0
    while tl.max(((pos < hi) & ~done).to(tl.int32)) > 0:
        active = (pos < hi) & ~done
        sym = tl.load(text + pos, mask=active, other=0)
        nxt = tl.load(trans + state * 256 + sym, mask=active, other=0)
        state = tl.where(active, nxt, state)
        done = done | (active & (tl.load(accept + state, mask=active, other=0) != 0))
        pos = tl.where(active, pos + 1, pos)
    tl.store(out + i, tl.where(done, pos - lo, -1), mask=valid)


# ---- sum over the bits of a word, times a row of a table: a nested loop -----


@triton.jit
def bits_kernel(words, indptr, vals, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    bits = tl.load(words + i, mask=valid, other=0)
    base = tl.zeros((BLOCK,), tl.int32)
    acc = tl.zeros((BLOCK,), tl.int32)
    while tl.max((bits != 0).to(tl.int32)) > 0:
        active = bits != 0
        take = active & ((bits & 1) != 0)
        k = tl.load(indptr + base, mask=take, other=0)
        end = tl.load(indptr + base + 1, mask=take, other=0)
        part = tl.zeros((BLOCK,), tl.int32)
        while tl.max((k < end).to(tl.int32)) > 0:
            inner = k < end
            part += tl.load(vals + k, mask=inner, other=0)
            k += 1
        acc += tl.where(active, part, 0)
        base = tl.where(active, base + 1, base)
        bits = tl.where(active, (bits >> 1) & 0x7FFFFFFF, bits)
    tl.store(out + i, acc, mask=valid)


# ---- inputs and references --------------------------------------------------


@dataclasses.dataclass
class Case:
    """A kernel with what is needed to compile it, feed it and check it."""

    fn: Callable
    signature: dict
    make: Callable  # (n, rng) -> arguments in order, arrays or integers
    out: int  # which argument is the output
    reference: Callable | None = None  # arguments -> expected output
    constexprs: dict = dataclasses.field(default_factory=dict)


def _trips(n, rng, mean, high):
    return np.clip(rng.geometric(1 / mean, size=n), 1, high).astype(np.int32)


def _csr(n, rng, mean, high):
    rows = _trips(n, rng, mean, high) - 1  # some rows are empty
    return np.concatenate([[0], np.cumsum(rows)]).astype(np.int32)


def _make_sum(n, rng):
    return [_trips(n, rng, 16, 256), np.zeros(n, np.int32), n]


def _ref_sum(a):
    return (a[0].astype(np.int64) * (a[0].astype(np.int64) - 1) // 2).astype(np.int32)


def _make_gcd(n, rng):
    a, b = rng.integers(0, 2**31 - 1, size=(2, n)).astype(np.int32)
    return [a, b, np.zeros(n, np.int32), n]


def _make_collatz(n, rng):
    return [rng.integers(1, 1 << 20, size=n).astype(np.int32), np.zeros(n, np.int32), n]


def _ref_collatz(a):
    x, steps = a[0].astype(np.int64).copy(), np.zeros(len(a[0]), np.int32)
    while (x > 1).any():
        act = x > 1
        x = np.where(act, np.where(x & 1, 3 * x + 1, x >> 1), x)
        steps += act
    return steps


def _make_mandelbrot(n, rng):
    side = int(np.ceil(np.sqrt(n)))
    x, y = np.meshgrid(np.linspace(-2.0, 0.6, side), np.linspace(-1.2, 1.2, side))
    return [x.reshape(-1)[:n].astype(np.float32).copy(),
            y.reshape(-1)[:n].astype(np.float32).copy(), np.zeros(n, np.int32), n]


def _make_spmv(n, rng):
    indptr = _csr(n, rng, 16, 512)
    nnz = max(int(indptr[-1]), 1)
    # Small integers, so that every order of the additions gives the same sum.
    return [indptr, rng.integers(0, n, size=nnz).astype(np.int32),
            rng.integers(-8, 9, size=nnz).astype(np.float32),
            rng.integers(-8, 9, size=n).astype(np.float32), np.zeros(n, np.float32), n]


def _ref_spmv(a):
    indptr, indices, vals, x = a[:4]
    products = (vals * x[indices]).astype(np.float64)
    total = np.concatenate([[0.0], np.cumsum(products)])
    rows = total[indptr[1:]] - total[indptr[:-1]]
    return rows.astype(np.float32)


TABLE = 1 << 12


def _make_probe(n, rng):
    table = np.full(TABLE, -1, np.int32)
    present = rng.choice(1 << 20, size=TABLE * 3 // 4, replace=False).astype(np.int32)
    for key in present:
        s = (int(key) * 40503) & (TABLE - 1)
        while table[s] != -1:
            s = (s + 1) & (TABLE - 1)
        table[s] = key
    keys = np.where(rng.random(n) < 0.5, rng.choice(present, size=n),
                    rng.integers(0, 1 << 20, size=n)).astype(np.int32)
    return [table, keys, np.zeros(n, np.int32), n]


def _ref_probe(a):
    where = {int(k): i for i, k in enumerate(a[0]) if k != -1}
    return np.array([where.get(int(k), -1) for k in a[1]], np.int32)


def _make_dfa(n, rng):
    states = 256
    trans = rng.integers(0, states, size=states * 256).astype(np.int32)
    accept = (rng.random(states) < 0.02).astype(np.int32)
    accept[0] = 0
    lengths = rng.integers(0, 257, size=n)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    text = rng.integers(0, 256, size=max(int(offsets[-1]), 1)).astype(np.int32)
    return [trans, accept, text, offsets, np.zeros(n, np.int32), n, 0]


def _ref_dfa(a):
    trans, accept, text, offsets, _, n, start = a
    pos, state = offsets[:-1].copy(), np.full(n, start, np.int32)
    done = accept[state] != 0
    while (act := (pos < offsets[1:]) & ~done).any():
        i = np.flatnonzero(act)
        state[i] = trans[state[i] * 256 + text[pos[i]]]
        done[i] = accept[state[i]] != 0
        pos[i] += 1
    return np.where(done, pos - offsets[:-1], -1).astype(np.int32)


def _make_bits(n, rng):
    indptr = _csr(32, rng, 6, 64)
    return [rng.integers(0, 1 << 32, size=n, dtype=np.uint64).astype(np.uint32).view(np.int32)
            & rng.integers(0, 1 << 31, size=n).astype(np.int32),
            indptr, rng.integers(-99, 99, size=max(int(indptr[-1]), 1)).astype(np.int32),
            np.zeros(n, np.int32), n]


def _ref_bits(a):
    words, indptr, vals = a[:3]
    total = np.concatenate([[0], np.cumsum(vals)])
    rows = total[indptr[1:]] - total[indptr[:-1]]
    on = (words.view(np.uint32)[:, None] >> np.arange(32, dtype=np.uint32)) & 1
    return (on @ rows).astype(np.int32)


KERNELS = {
    "sum": Case(sum_kernel, dict(inp="*i32", out="*i32", n="i32"), _make_sum, 1, _ref_sum),
    "gcd": Case(gcd_kernel, dict(a="*i32", b="*i32", out="*i32", n="i32"), _make_gcd, 2,
                lambda a: np.gcd(a[0], a[1])),
    "collatz": Case(collatz_kernel, dict(inp="*i32", out="*i32", n="i32"), _make_collatz, 1,
                    _ref_collatz),
    # No reference: the last bit depends on where the compiler fuses a multiply
    # and an add. The kernel without the pass is the reference.
    "mandelbrot": Case(mandelbrot_kernel, dict(cr="*fp32", ci="*fp32", out="*i32", n="i32"),
                       _make_mandelbrot, 2, None, dict(LIMIT=256)),
    "spmv": Case(spmv_kernel, dict(indptr="*i32", indices="*i32", vals="*fp32", x="*fp32",
                                   out="*fp32", n="i32"), _make_spmv, 4, _ref_spmv),
    "probe": Case(probe_kernel, dict(table="*i32", keys="*i32", out="*i32", n="i32"),
                  _make_probe, 2, _ref_probe, dict(MASK=TABLE - 1)),
    "dfa": Case(dfa_kernel, dict(trans="*i32", accept="*i32", text="*i32", offsets="*i32",
                                 out="*i32", n="i32", start="i32"), _make_dfa, 4, _ref_dfa),
    "bits": Case(bits_kernel, dict(words="*i32", indptr="*i32", vals="*i32", out="*i32", n="i32"),
                 _make_bits, 3, _ref_bits),
}


def compile_ptx(fn, signature, constexprs, sm=89, aligned=False):
    """PTX for an NVIDIA GPU that need not be there, with one warp per program.

    `aligned` is what a launch gives for tensors and sizes divisible by 16: with
    it Triton loads and stores several elements at once.
    """
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    src = ASTSource(fn=fn, signature={**signature, **{k: "constexpr" for k in constexprs}},
                    constexprs=constexprs,
                    attrs={(i,): [("tt.divisibility", 16)] for i in range(len(signature))} if aligned else None)
    return triton.compile(src, target=GPUTarget("cuda", sm, 32), options={"num_warps": 1}).asm["ptx"]
