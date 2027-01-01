"""Run the PTX of a Triton kernel on the CPU, one warp at a time.

The 32 lanes have their own program counters. `redux.sync`, `shfl.sync` and
`bar.warp.sync` make a lane wait for the lanes in its mask, as the PTX manual says. Everything
else a lane does alone, so the result must not depend on which lanes run first.
Two orders are available:

  "converged"  the lanes that are furthest behind in the control flow run, all
               together, so they meet again as soon as they can. This is close
               to what a GPU does, and `issued` counts it
  "random"     a random subset of the lanes runs at every step

An instruction, a type or a special register that is not implemented raises
NotImplementedError. A read or a write outside the arrays, a warp that can no
longer advance and a loop that does not end raise PtxError.

This is a test tool: one warp per program, global memory only, and the
instructions that the kernels of this repository need.
"""

from __future__ import annotations

import collections
import re

import numpy as np

LANES = 32
U64 = np.uint64


class PtxError(Exception):
    pass


_INT = {8: (np.uint8, np.int8), 16: (np.uint16, np.int16),
        32: (np.uint32, np.int32), 64: (np.uint64, np.int64)}
_FLOAT = {32: np.float32, 64: np.float64}
_TYPE = re.compile(r"^([usbf])(8|16|32|64)$")


def _view(x, t):
    """The 64-bit register contents `x` as an array of PTX type `t`."""
    kind, bits = t[0], int(t[1:])
    raw = x.astype(_INT[bits][0])
    if kind == "s":
        return raw.view(_INT[bits][1])
    if kind == "f":
        return raw.view(_FLOAT[bits])
    return raw


def _raw(x, bits=None):
    """An array back as 64-bit register contents, zero-extended."""
    if x.dtype == bool:
        return x.astype(U64)
    if x.dtype.kind == "f":
        x = np.where(np.isnan(x), np.array(np.nan, x.dtype), x)
    return x.view(_INT[x.dtype.itemsize * 8][0]).astype(U64)


class Program:
    """A parsed kernel."""

    def __init__(self, ptx: str):
        entry = ptx[ptx.index(".entry"):]
        head, body = entry.split("{", 1)
        self.params = re.findall(r"\.param\s+\.(\w+)[^,()]*?\s(\w+)\s*(?:,|\n\s*\)|\))", head)
        depth, end = 1, 0
        for end, ch in enumerate(body):
            depth += (ch == "{") - (ch == "}")
            if depth == 0:
                break
        body = re.sub(r"//[^\n]*", "", body[:end])
        self.labels: dict[str, int] = {}
        self.code: list[tuple] = []
        for line in body.split("\n"):
            line = line.strip()
            while (m := re.match(r"^(\$\w+):\s*", line)):
                self.labels[m.group(1)] = len(self.code)
                line = line[m.end():]
            for stmt in line.split(";"):
                stmt = stmt.strip()
                if not stmt or stmt.startswith("."):
                    continue
                self.code.append(self._parse(stmt))
        self.code.append((None, "ret", [], []))
        self.rank = self._rank()

    def _rank(self):
        """Position of every instruction in the control flow: a block comes
        before what it leads to, and a loop before what follows it."""
        code = self.code
        succ = []
        for pc, (guard, op, p, a) in enumerate(code):
            nxt = []
            if p and p[0] == "bra":
                nxt.append(self.labels[a[0]])
            if pc + 1 < len(code) and (guard or op not in ("ret",) and p[0] != "bra"):
                nxt.append(pc + 1)
            succ.append(nxt)

        def reaches(start):
            seen, stack = set(), list(succ[start])
            while stack:
                pc = stack.pop()
                if pc not in seen:
                    seen.add(pc)
                    stack.extend(succ[pc])
            return seen

        order, seen = [], {0}
        def ordered(pc):
            if len(succ[pc]) < 2:
                return iter(succ[pc])
            # Visited first is ranked last: the way out of a loop.
            return iter(sorted(succ[pc], key=lambda t: pc in reaches(t) or t == pc))
        stack = [(0, ordered(0))]
        while stack:
            pc, it = stack[-1]
            for t in it:
                if t not in seen:
                    seen.add(t)
                    stack.append((t, ordered(t)))
                    break
            else:
                order.append(pc)
                stack.pop()
        rank = np.full(len(code), len(code))
        for i, pc in enumerate(reversed(order)):
            rank[pc] = i
        return rank

    @staticmethod
    def _parse(stmt):
        guard = None
        m = re.match(r"^@(!?)(%\w+)\s+", stmt)
        if m:
            guard = (m.group(2), bool(m.group(1)))
            stmt = stmt[m.end():]
        op, _, rest = stmt.partition(" ")
        op = op.split("\t")[0]
        rest = stmt[len(op):].strip()
        args = [a.strip() for a in re.findall(r"\{[^}]*\}|\[[^\]]*\]|[^,\s{\[][^,]*", rest)]
        return guard, op, op.split("."), args


class Memory:
    """Global memory: named NumPy arrays at addresses far from each other."""

    def __init__(self):
        self.arrays = []

    def add(self, array):
        base = (len(self.arrays) + 1) << 32
        flat = array.reshape(-1).view(np.uint8)
        self.arrays.append(flat)
        return base

    def _find(self, addr, n):
        k, off = (addr >> 32) - 1, addr & 0xFFFFFFFF
        if not 0 <= k < len(self.arrays) or off + n > len(self.arrays[k]):
            raise PtxError(f"access outside the arrays: {addr:#x}")
        return self.arrays[k], off

    def load(self, addr, n):
        a, off = self._find(int(addr), n)
        return int.from_bytes(a[off:off + n].tobytes(), "little")

    def store(self, addr, n, value):
        a, off = self._find(int(addr), n)
        a[off:off + n] = np.frombuffer((int(value) & ((1 << 8 * n) - 1)).to_bytes(n, "little"),
                                       np.uint8)


class Warp:
    def __init__(self, prog: Program, args, program_id: int, memory: Memory,
                 order="converged", rng=None, max_steps=2_000_000):
        self.prog, self.mem, self.order, self.rng = prog, memory, order, rng
        self.args = dict(zip([name for _, name in prog.params], args))
        self.pid, self.max_steps = program_id, max_steps
        self.regs = collections.defaultdict(lambda: np.zeros(LANES, U64))
        self.pc = np.zeros(LANES, np.int64)
        self.done = np.zeros(LANES, bool)
        self.issued = collections.Counter()
        self.lane_instructions = 0

    # -- operands

    def _param(self, name):
        if name not in self.args:
            raise PtxError(f"parameter without an argument: {name}")
        return self.args[name]

    def get(self, a, t="b64"):
        if a.startswith("%tid."):
            return np.arange(LANES, dtype=U64) if a[-1] == "x" else np.zeros(LANES, U64)
        if a.startswith("%ctaid."):
            return np.full(LANES, self.pid if a[-1] == "x" else 0, U64)
        if a.startswith("%"):
            if "." in a or a in ("%laneid", "%warpid"):
                raise NotImplementedError(a)
            return self.regs[a]
        if a.startswith("0f"):
            return np.full(LANES, int(a[2:], 16), U64)
        if a.startswith("0d"):
            return np.full(LANES, int(a[2:], 16), U64)
        return np.full(LANES, int(a.rstrip("U"), 0) & 0xFFFFFFFFFFFFFFFF, U64)

    def val(self, a, t):
        return _view(self.get(a), t)

    def set(self, reg, value, lanes):
        if not reg.startswith("%"):
            raise NotImplementedError(f"write to {reg}")
        new = self.regs[reg].copy()
        new[lanes] = value[lanes]
        self.regs[reg] = new

    # -- scheduling

    def run(self):
        code = self.prog.code
        for _ in range(self.max_steps):
            live = ~self.done
            if not live.any():
                return self
            waiting = np.array([live[i] and code[self.pc[i]][1].startswith(
                ("redux.sync", "shfl.sync", "bar.warp.sync", "activemask")) for i in range(LANES)])
            ready = live & ~waiting
            if not ready.any():
                self._synchronise(live)
                continue
            if self.order == "random":
                chosen = ready & (self.rng.random(LANES) < 0.5)
                if not chosen.any():
                    continue
                pc = self.rng.choice(self.pc[chosen])
                lanes = chosen & (self.pc == pc)
            else:
                there = self.pc[ready]
                pc = there[self.prog.rank[there].argmin()]
                lanes = ready & (self.pc == pc)
            self._step(int(pc), lanes)
        raise PtxError("the kernel does not end")

    def _count(self, op, lanes):
        self.issued[op] += 1
        self.lane_instructions += int(lanes.sum())

    def _synchronise(self, live):
        """Every live lane waits. Release a group that is complete."""
        for pc in np.unique(self.pc[live]):
            _, op, parts, args = self.prog.code[pc]
            here = live & (self.pc == pc)
            if op.startswith("activemask"):
                bits = sum(1 << int(i) for i in np.flatnonzero(here))
                self.set(args[0], np.full(LANES, bits, U64), here)
            else:
                mask = self.get(args[-1]).astype(np.uint32)
                m = int(mask[np.flatnonzero(here)[0]])
                want = np.array([(m >> i) & 1 for i in range(LANES)], bool)
                if not (here == want).all() or len(set(mask[here].tolist())) != 1:
                    continue
                if op.startswith("redux.sync"):
                    kind, t = parts[2], parts[3]
                    v = self.val(args[1], t)[here]
                    r = {"max": np.max, "min": np.min, "add": lambda x: np.add.reduce(x, dtype=x.dtype),
                         "or": np.bitwise_or.reduce, "and": np.bitwise_and.reduce,
                         "xor": np.bitwise_xor.reduce}[kind](v)
                    self.set(args[0], _raw(np.full(LANES, r, v.dtype)), here)
                if op.startswith("shfl.sync"):
                    if parts[2] != "idx" or "|" in args[0] or args[3] != "31":
                        raise NotImplementedError(op)
                    lanes = self.val(args[2], "u32") & 31
                    if not here[lanes[here]].all():
                        raise PtxError("shfl.sync reads a lane that is not in its mask")
                    self.set(args[0], _raw(self.val(args[1], "u32")[lanes]), here)
            self._count(op, here)
            self.pc[here] += 1
            return
        raise PtxError("deadlock: lanes wait for lanes that will not come")

    # -- instructions

    def _step(self, pc, lanes):
        guard, op, p, a = self.prog.code[pc]
        self._count(op, lanes)
        on = lanes
        if guard:
            g = self.get(guard[0]) != 0
            on = lanes & (~g if guard[1] else g)
        self.pc[lanes] += 1
        if op == "ret":
            self.done |= on
        elif p[0] == "bra":
            self.pc[on] = self.prog.labels[a[0]]
        elif on.any():
            with np.errstate(all="ignore"):
                self._execute(op, p, a, on)

    def _execute(self, op, p, a, on):
        name, t = p[0], p[-1]
        if name == "ld" and p[1] == "param":
            m = re.match(r"\[\s*(\w+)\s*\]", a[1])
            self.set(a[0], np.full(LANES, self._param(m.group(1)) & 0xFFFFFFFFFFFFFFFF, U64), on)
            return
        if name in ("ld", "st"):
            if p[1] != "global" or not all(re.match(r"^([usbf]\d+|global|v2|v4|ld|st)$", x) for x in p):
                raise NotImplementedError(op)
            ref, regs = (a[1], a[0]) if name == "ld" else (a[0], a[1])
            regs = [r.strip() for r in regs.strip("{} ").split(",")]
            m = re.match(r"\[\s*(%\w+)\s*(?:\+\s*(-?\w+))?\s*\]", ref)
            addr, off = self.get(m.group(1)), int(m.group(2) or "0", 0)
            size = int(t[1:]) // 8
            for k, r in enumerate(regs):
                if name == "ld":
                    out = np.zeros(LANES, U64)
                    for i in np.flatnonzero(on):
                        out[i] = self.mem.load(int(addr[i]) + off + k * size, size)
                    if t[0] == "s":
                        out = _raw(_view(out, t).astype(np.int64))
                    self.set(r, out, on)
                else:
                    v = self.get(r)
                    for i in np.flatnonzero(on):
                        self.mem.store(int(addr[i]) + off + k * size, size, v[i])
            return
        if name == "mov":
            if "{" in a[0] + a[1]:  # a register of 64 bits as two halves
                if t != "b64":
                    raise NotImplementedError(op)
                if "{" in a[1]:
                    low, high = (self.get(r.strip()) & U64(0xFFFFFFFF) for r in a[1].strip("{} ").split(","))
                    self.set(a[0], low | high << U64(32), on)
                else:
                    v = self.get(a[1])
                    for reg, half in zip(a[0].strip("{} ").split(","), (v & U64(0xFFFFFFFF), v >> U64(32))):
                        if reg.strip() != "_":
                            self.set(reg.strip(), half, on)
                return
            v = self.get(a[1])
            self.set(a[0], (v != 0).astype(U64) if t == "pred" else _raw(_view(v, t)), on)
            return
        if t == "pred":
            x = self.get(a[1]) != 0
            if name == "not":
                r = ~x
            else:
                y = self.get(a[2]) != 0
                r = {"and": x & y, "or": x | y, "xor": x ^ y}[name]
            self.set(a[0], _raw(r), on)
            return
        if name == "cvt":
            dst, src = p[-2], p[-1]
            v = self.val(a[1], src)
            if op.startswith("cvt.rn.f") and src[0] != "f":
                self.set(a[0], _raw(v.astype(_FLOAT[int(dst[1:])])), on)
                return
            if dst[0] == "f" or src[0] == "f":
                raise NotImplementedError(op)
            self.set(a[0], _raw(v.astype(np.int64 if src[0] == "s" else U64)
                                .astype(_INT[int(dst[1:])][dst[0] == "s"])), on)
            return
        if not _TYPE.match(t):
            raise NotImplementedError(op)
        if name == "selp":
            c = self.get(a[3]) != 0
            self.set(a[0], np.where(c, _raw(self.val(a[1], t)), _raw(self.val(a[2], t))), on)
            return
        if name == "setp":
            x, y, rel = self.val(a[1], t), self.val(a[2], t), p[1]
            unordered = np.isnan(x) | np.isnan(y) if t[0] == "f" else np.zeros(LANES, bool)
            base = rel[:2] if len(rel) == 3 and rel[2] == "u" else rel
            r = {"eq": x == y, "ne": (x != y) & ~unordered, "lt": x < y, "le": x <= y,
                 "gt": x > y, "ge": x >= y, "num": ~unordered, "nan": unordered}[base]
            if base != rel:
                r = r | unordered
            self.set(a[0], _raw(r), on)
            return
        if t[0] == "f":
            if any(x in p for x in ("ftz", "sat", "rz", "rm", "rp")):
                raise NotImplementedError(op)
            v = [self.val(x, t) for x in a[1:]]
            if name == "fma":  # one rounding: exact in double for single operands
                if t != "f32":
                    raise NotImplementedError(op)
                r = _fma32(*v)
            else:
                f = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y,
                     "mul": lambda x, y: x * y, "neg": lambda x: -x, "abs": np.abs,
                     "div": lambda x, y: x / y}.get(name)
                if f is None:
                    raise NotImplementedError(op)
                r = f(*v)
            self.set(a[0], _raw(r), on)
            return
        self.set(a[0], self._integer(op, name, p, t, a), on)

    def _integer(self, op, name, p, t, a):
        bits = int(t[1:])
        signed = t[0] == "s"
        wide = _INT[bits * 2][signed] if bits < 64 else None
        if name in ("mul", "mad"):
            x, y = self.val(a[1], t), self.val(a[2], t)
            if p[1] == "wide":
                r = x.astype(wide) * y.astype(wide)
                if name == "mad":
                    r = r + _view(self.get(a[3]), t[0] + str(bits * 2))
            elif p[1] == "lo":
                r = x * y
                if name == "mad":
                    r = r + self.val(a[3], t)
            elif p[1] == "hi" and wide and name == "mul":
                r = ((x.astype(wide) * y.astype(wide)) >> wide(bits)).astype(x.dtype)
            else:
                raise NotImplementedError(op)
            return _raw(r)
        if name in ("shl", "shr"):
            x, n = self.val(a[1], t), self.get(a[2]).astype(np.uint32)
            big = n >= bits
            n = np.minimum(n, bits - 1).astype(x.dtype)
            if name == "shl":
                return _raw(np.where(big, x.dtype.type(0), x << n))
            return _raw(np.where(big & (not signed), x.dtype.type(0), x >> n))
        if name in ("rem", "div"):
            x, y = self.val(a[1], t), self.val(a[2], t)
            r = np.zeros(LANES, x.dtype)
            for i in range(LANES):
                xi, yi = int(x[i]), int(y[i])
                if yi:
                    q = abs(xi) // abs(yi)
                    q = -q if (xi < 0) != (yi < 0) else q
                    v = xi - q * yi if name == "rem" else q
                    r[i] = np.array([v & ((1 << bits) - 1)], U64).astype(_INT[bits][0]).view(x.dtype)[0]
            return _raw(r)
        if name == "bfe" and not signed:
            x, pos, n = self.val(a[1], t), self.get(a[2]), self.get(a[3])
            keep = (U64(1) << np.minimum(n & U64(255), U64(63))) - U64(1)
            return (x.astype(U64) >> np.minimum(pos & U64(255), U64(63))) & keep
        v = [self.val(x, t) for x in a[1:]]
        if name == "bfind" and p[1] == "shiftamt" or name in ("clz", "popc", "brev"):
            n = [int(x) & ((1 << bits) - 1) for x in v[0]]
            f = {"clz": lambda x: bits - x.bit_length(), "popc": lambda x: bin(x).count("1"),
                 "brev": lambda x: int(format(x, f"0{bits}b")[::-1], 2),
                 "bfind": lambda x: bits - x.bit_length() if x else 0xFFFFFFFF}[name]
            return np.array([f(x) for x in n], U64)
        f = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "and": lambda x, y: x & y,
             "or": lambda x, y: x | y, "xor": lambda x, y: x ^ y, "max": np.maximum,
             "min": np.minimum, "neg": lambda x: np.zeros_like(x) - x, "not": lambda x: ~x,
             "abs": np.abs}.get(name)
        if f is None or len(p) != 2:
            raise NotImplementedError(op)
        return _raw(f(*v))


def _fma32(x, y, z):
    """x * y + z rounded once, for single precision.

    The product is exact in double. The sum is rounded to odd in double, and
    then to single, which gives the same as rounding once."""
    prod = x.astype(np.float64) * y.astype(np.float64)
    z = z.astype(np.float64)
    s = prod + z
    t = s - prod
    err = (prod - (s - t)) + (z - t)
    raw = s.view(np.int64)
    fix = np.isfinite(s) & (err != 0) & ((raw & 1) == 0)
    toward = np.where((err > 0) == (s > 0), 1, -1)
    return np.where(fix, (raw + toward).view(np.float64), s).astype(np.float32)


def launch(ptx, args, grid, order="converged", seed=0, max_steps=2_000_000):
    """Run `grid` programs of one warp. Arrays in `args` are changed in place.

    Returns the instructions issued, by opcode, and the lane instructions."""
    prog = ptx if isinstance(ptx, Program) else Program(ptx)
    mem = Memory()
    values = [mem.add(a) if isinstance(a, np.ndarray) else int(a) for a in args]
    # Triton adds two parameters of its own, which these kernels do not read.
    if len(values) not in (len(prog.params), len(prog.params) - 2):
        raise PtxError(f"{len(prog.params)} parameters, {len(values)} arguments")
    rng = np.random.default_rng(seed)
    issued, lane = collections.Counter(), 0
    for pid in range(grid):
        w = Warp(prog, values, pid, mem, order, rng, max_steps).run()
        issued.update(w.issued)
        lane += w.lane_instructions
    return issued, lane
