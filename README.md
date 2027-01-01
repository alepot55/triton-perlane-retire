# triton-perlane-retire

A compiler pass for [Triton](https://github.com/triton-lang/triton), loaded as a plugin, that gives each of the 32 lanes of a warp its own exit from a `while` loop.

<p><picture>
  <source media="(min-width: 768px) and (prefers-color-scheme: dark)" srcset=".github/readme/lanes-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/lanes-narrow-dark.svg">
  <source media="(min-width: 768px)" srcset=".github/readme/lanes-wide-light.svg">
  <img src=".github/readme/lanes-narrow-light.svg" width="100%" alt="32 rows, one per lane, and 94 columns, one per iteration. The lanes need 589 iterations and run 2,419 more until the slowest one, lane 9, is done.">
</picture></p>

One row is one lane, one step to the right is one iteration: the first 32 trip counts of the [benchmark](bench/bench_perlane_retire.py). Triton gives the warp one exit, so a lane also runs the green part. With the pass it stops where the green begins.

## Try it without a GPU

This builds the plugin against the published Triton 3.9.0 wheel, with no build of Triton itself. It needs Linux on x86-64, Python 3.11 or later, CMake, Ninja, a C++20 compiler and the LLVM that Triton 3.9.0 pins, a download of about 400 MB.

```bash
git clone https://github.com/alepot55/triton-perlane-retire
cd triton-perlane-retire
pip install triton==3.9.0
curl -L https://oaitriton.blob.core.windows.net/public/llvm-builds/llvm-b010a18d-ubuntu-x64-1.tar.gz | tar xz

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTRITON_WHEEL_DIR=$(python -c "import triton, os; print(os.path.dirname(triton.__file__))") \
  -DTRITON_LLVM_DIR=$PWD/llvm-b010a18d-ubuntu-x64-1
ninja -C build
```

Then compile the kernels for an RTX 40 card with and without the pass, and run what comes out on the CPU:

```bash
export PERLANE_RETIRE_LIB=$PWD/build/libPerLaneLoopRetirement.so
export PYTHONPATH=$PWD/python
python test/test_kernels.py
python test/fuzz.py --cases 200
python test/run_tests.py $PERLANE_RETIRE_LIB
```

The first one takes the 8 kernels of [`bench/kernels.py`](bench/kernels.py), executes the PTX of one warp instruction by instruction, and compares the results bit for bit.

In your own program:

```python
import perlane_retire
perlane_retire.enable("build/libPerLaneLoopRetirement.so")
# then define and launch Triton kernels as usual
```

## What it does

```python
while tl.max((j < trip).to(tl.int32)) > 0:
    active = j < trip
    acc += tl.where(active, j, 0)
    j += 1
```

Triton turns the condition of this loop into one bit for the whole warp: `nvvm.redux.sync max` in every iteration, then a branch that all lanes take together. From sm_70 on the hardware schedules lanes independently, so this is a choice of the code generator, not a limit of the GPU.

`nv-per-lane-loop-retirement` is a module pass over the LLVM dialect. For each loop it can check, it

1. branches on the lane's own condition,
2. deletes the reduction,
3. captures `activemask` in the preheader and puts `bar.warp.sync` on that mask at the exit, so the lanes that entered go on together.

The warp still leaves with its slowest lane. What goes away is the reduction in every iteration, and the condition shared by 32 lanes. LLVM then has an ordinary loop to optimise. In this kernel it replaces the whole loop with `trip * (trip - 1) / 2`.

<details>
<summary>PTX of this loop, before and after</summary>

Triton 3.8.0, sm_89, without the lines that did not change.

```
$L__BB0_1:
  setp.lt.s32 %p2, %r14, %r2
  selp.b32 %r8, 1, 0, %p2
  mov.b32 %r9, -1
  redux.sync.max.s32 %r10, %r8, %r9
  setp.lt.s32 %p3, %r10, 1
  @%p3 bra $L__BB0_3
  selp.b32 %r12, %r14, 0, %p2
  add.s32 %r13, %r12, %r13
  add.s32 %r14, %r14, 1
  bra.uni $L__BB0_1
$L__BB0_3:
```

```
  activemask.b32 %r3
  setp.lt.s32 %p2, %r2, 1
  mov.b32 %r13, 0
  @%p2 bra $L__BB0_2
  add.s32 %r9, %r2, -1
  add.s32 %r10, %r2, -2
  mul.wide.u32 %rd5, %r9, %r10
  shr.u64 %rd6, %rd5, 1
  cvt.u32.u64 %r11, %rd6
  add.s32 %r13, %r9, %r11
$L__BB0_2:
  bar.warp.sync %r3
```

</details>

## Which loops it rewrites

| Kernel | Condition of the loop | Version 0.1 | Now |
| --- | --- | --- | --- |
| Sum up to a trip count | `j < trip` | rewritten | rewritten |
| Greatest common divisor | `y != 0` | left alone | rewritten |
| Collatz steps | `x > 1` | rewritten | rewritten |
| Mandelbrot | `valid & (x * x + y * y <= 4) & (it < 256)` | left alone | rewritten |
| Sparse matrix (CSR) times vector, one row per lane | `k < end`, a sum of floats | left alone | rewritten |
| Lookup in a hash table | `(cur != key) & (cur != -1)` | left alone | rewritten |
| Finite automaton, one text per lane | `(pos < end) & ~done` | left alone | rewritten |
| Sum over the bits of a word, times a row of a table | two nested loops | left alone | both rewritten |

Loops can be nested deeper: an automaton with several active states, in [abstraction-regret](https://github.com/alepot55/abstraction-regret), has four levels.

With tiles of 32, 64 and 128 elements, on one warp. In a tile of 64 a lane has two elements, and leaves when both are done. The exception is the sum with a tile of 128 and aligned pointers: there Triton moves the counter through shared memory in every iteration, and the loop stays as it is.

These stay as they are:

| In the kernel | Instead |
| --- | --- |
| The loop counter used after the loop, `j` moving in every lane | `j = tl.where(active, j + 1, j)` |
| A sum of floats that starts from a loaded value | `tl.where(active, acc + x, acc)` |
| A value masked with only a part of the condition | mask it with the whole condition |
| A store or an atomic in the loop | store after the loop |
| More than one warp in a program | `num_warps=1` |

With `MLIR_ENABLE_DIAGNOSTICS=remarks` Triton prints the source line of each loop, and for the ones left alone the reason.

The pass is for NVIDIA, sm_80 or later, where Triton has `redux.sync`. It does not check the architecture itself.

## What the verifier checks

A loop is rewritten only if all five hold. L is the condition of the lane, what `tl.max` is taken of.

1. **The latch asks "is any lane active".** A `redux.sync` over the full warp mask and a comparison with a constant that together mean "L holds in some lane": `max`, `or` or `add` above 0, or `min` or `and` for a loop that runs until all are done.
2. **The body needs no other lane and has no effect to lose.** Pure operations and loads only. No store, atomic, barrier or collective, except the latch of a nested loop that is rewritten too. A `shfl.sync` of a value that all lanes share, such as a counter that starts at 0 and goes up by 1, is removed first: it gives each lane what it has.
3. **One way in, one way out.** The latch is the only exit, and every lane in the `activemask` reaches the `bar.warp.sync`.
4. **What is used after the loop is frozen.** In an iteration where L is false, every value read after the loop keeps its bits.
5. **The condition is stable.** Once L is false it stays false.

Conditions 4 and 5 are one proof by induction. The pass writes L as a list of alternatives, each a list of comparisons, and evaluates the body of the loop under the assumption that L is false:

- `tl.where(c, new, old)` is `old` if c implies L. This is what makes joined conditions and two elements per lane work.
- A masked load whose mask is off gives its `other`.
- A lane that finds the condition of a nested loop false on arrival does not enter it, so nothing in there changes.
- `acc + 0.0` is `acc` only if `acc` cannot be -0.0, so a sum has to start from a constant that is not.
- A comparison stays false if its two sides do not move, or move apart by constant steps, or are known.

Condition 4 does not give condition 5. Take a loop that counts until it reads a zero:

```python
while tl.max((c != 0).to(tl.int32)) > 0:
    count += tl.where(c != 0, 1, 0)
    j += 1
    c = tl.load(text + j)
```

| Iteration | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Lane A reads | 5 | 0 | 7 | 0 |
| Lane B reads | 1 | 2 | 3 | 0 |

`count` is frozen. But lane B keeps the loop running, `j` moves in lane A too, and A becomes active again at the 7: Triton counts 2. A lane that has left for good counts 1. The verifier refuses this loop. In the tests, `keep_nonmonotone_pred` is the refusal of `j < k` with both sides moving.

It also refuses a loop whose counter is used after it, such as `tl.store(out + i, j)` in the example above: Triton stores the largest trip count of the warp in every lane, and a lane that left early would store its own. The first version of this repository missed that case and changed the result. `keep_header_liveout` is the test.

The check assumes that a signed counter does not wrap around, which takes about 2<sup>31</sup> iterations with a step of 1. An unsigned counter that goes down passes zero much sooner, so it is refused.

### How the verifier is tested

A proof written in C++ can be wrong too, so the result is checked from outside, without a GPU.

- [`test/ptx_warp.py`](test/ptx_warp.py) executes the PTX of a warp, with lanes that go together or in random order. `redux.sync` waits for all of them, as on the GPU.
- [`test/test_kernels.py`](test/test_kernels.py) runs the 8 kernels before and after the pass, with aligned pointers and without, and compares them with a reference.
- [`test/fuzz.py`](test/fuzz.py) writes random loops, most of which must not be rewritten: half-masked updates, counters that go both ways, flags, floats, loops nested up to three levels.
- [`test/nv_per_lane_loop_retirement.mlir`](test/nv_per_lane_loop_retirement.mlir) has 28 loops in MLIR, 12 to rewrite and 16 to leave, one for each rule.

This found three errors in version 0.1. It rewrote a loop with an unsigned counter going down, and one whose counter leaves the loop as a block argument, and could give another result. On 8 of 1,500 random loops it stopped the compilation. The three are fixed in 0.2. The first run on a GPU found a loop that 0.2.0 left alone: a launch tells Triton that the pointers are aligned, and the tests did not. Since 0.2.1 they do.

## Measured

### The 8 kernels, next to CUDA

Microseconds for about a million elements, the best tile of each version. CUDA is [the same work](bench/threads.cu) with one thread per element.

| Kernel | L4: Triton | With the pass | CUDA | Times faster | A100: Triton | With the pass | CUDA | Times faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sum | 65.3 | 23.9 | 16.8 | 2.73 | 69.7 | 35.2 | 14.8 | 1.98 |
| gcd | 90.4 | 88.3 | 77.7 | 1.02 | 62.3 | 57.3 | 55.9 | 1.09 |
| collatz | 468 | 313 | 387 | 1.50 | 360 | 250 | 309 | 1.44 |
| mandelbrot | 162 | 101 | 88.4 | 1.61 | 132 | 90.8 | 83.3 | 1.45 |
| spmv | 915 | 766 | 773 | 1.19 | 426 | 266 | 264 | 1.60 |
| probe | 75.7 | 53.2 | 43.7 | 1.42 | 60.7 | 35.9 | 34.6 | 1.69 |
| dfa | 2,400 | 2,275 | 2,319 | 1.05 | 1,011 | 1,152 | 991 | 0.88 |
| bits | 247 | 195 | 161 | 1.26 | 165 | 118 | 97.7 | 1.40 |

- **Where it helps:** 1.4 to 2.7 times on sum, Collatz, Mandelbrot and the hash table, 1.2 to 1.6 on the sparse matrix and the two nested loops.
- **Where it does not:** gcd gains 2 to 9 percent. The automaton gains 5 percent on the L4 and **loses 14 percent on the A100**, where Triton without the pass is fastest with tiles of 64.
- **Next to CUDA:** apart from sum, a kernel with the pass takes 0.8 to 1.2 times what CUDA takes.
- Use tiles of 32. With 64 a lane has two elements and leaves later, and the pass often gains little or loses.

Every result agrees bit for bit with Triton without the pass, and with the reference where there is one. Triton 3.9.0, PyTorch 2.16.0, 1 January 2027, rented cards, median of 15. All the tiles, with the ranges: [`l4.json`](bench/results/l4.json), [`a100.json`](bench/results/a100.json). To repeat it: `python bench/bench_kernels.py`, with PyTorch and cupy.

### The sum, on an RTX 4070

The [benchmark](bench/bench_perlane_retire.py) of the first version, on an RTX 4070 with Triton 3.9.0, median microseconds:

| | Triton | With the pass | |
| --- | --- | --- | --- |
| The kernel alone | 76.3 | 20.6 | 3.7 times faster |
| With its launch, on a performance core | 93.0 | 31.7 | 2.9 times |
| With its launch, on an efficiency core | 109.5 | 49.2 | 2.3 times |

The launch from Python costs 16 to 18 microseconds more on an efficiency core of this processor, an i7-12700, so the ratio depends on where the process runs. Every run agrees with the CPU reference bit for bit.

**This is a best case**, because LLVM replaces the loop with a formula. Nsight counts 36.1 million issued instructions before and 0.92 million after, 39 times fewer: that is 28 per warp, with no loop left. This table was made with version 0.1, which writes the same PTX for this kernel.

To repeat it, install PyTorch with CUDA and run `python bench/bench_perlane_retire.py` in the same shell. It fails if the results differ or the pass did not run.

<details>
<summary>All the runs, on Triton 3.8.0 and 3.9.0</summary>

Median, and the range in brackets. An unpinned run lands on either kind of core.

| Triton | Runs | Without, microseconds | With, microseconds | Times faster |
| --- | --- | --- | --- | --- |
| 3.9.0 | 9, unpinned | 92.2 to 110.6 | 31.7 to 50.0 | 2.84 (2.19 to 3.48) |
| 3.9.0 | 5, performance core | 93.0 (92.2 to 93.2) | 31.7 (31.7 to 32.4) | 2.91 (2.84 to 2.94) |
| 3.9.0 | 5, efficiency core | 109.5 (108.8 to 118.5) | 49.2 (48.1 to 50.9) | 2.27 (2.19 to 2.36) |
| 3.9.0 | kernel alone, CUDA graph | 76.3 | 20.6 | 3.70 to 3.71 |
| 3.8.0 | 9, unpinned | 91.9 to 108.5 | 31.5 to 49.0 | 2.26 (2.20 to 2.92) |
| 3.8.0 | 5, performance core | 92.2 (91.2 to 92.2) | 31.6 (30.7 to 31.7) | 2.91 (2.90 to 2.97) |
| 3.8.0 | 5, efficiency core | 108.6 (107.5 to 109.6) | 48.1 (47.9 to 58.4) | 2.26 (1.87 to 2.28) |
| 3.8.0 | kernel alone, CUDA graph | 76.3 | 20.6 | 3.70 |

15 November 2026, driver 580.196.07, PyTorch 2.15.0 and 2.14.0, nothing else on the GPU. The time runs from one CUDA event to the next, around a launch from Python. The kernel alone is `triton.testing.do_bench_cudagraph`, which keeps the GPU at a higher clock. The first version of this README said 2.5 to 4.2 times, from a build of Triton's main branch.

</details>

## Reference

<details>
<summary>Triton versions: 3.9.0, 3.8.0 and main</summary>

The plugin has to be built for the Triton that loads it. Triton refuses a plugin whose version differs from its own.

Version 0.2 is tested on 3.9.0. The other two rows are how version 0.1 was built and loaded.

| Triton | How it is built | How it is loaded |
| --- | --- | --- |
| 3.9.0 | against the wheel, as above | `enable(library)`, or `PERLANE_RETIRE_LIB` |
| 3.8.0 | the wheel has no headers: clone the tag `v3.8.0`, write `triton/Version.h`, use LLVM `5f07f818` and `-DTRITON_LIB=<wheel>/_C/libtriton.so` | `TRITON_PLUGIN_PATHS`, set before `import triton` |
| main, from `81a46fa` | against a build with `TRITON_EXT_ENABLED=1`, with `-DTRITON_SRC_DIR` | as 3.9.0 or as 3.8.0, by the age of the commit |

Triton 3.9.0 no longer reads `TRITON_PLUGIN_PATHS` from Python. `enable()` still looks there for the library.

</details>

<details>
<summary>CMake options</summary>

| Option | |
| --- | --- |
| `TRITON_LLVM_DIR` | The LLVM and MLIR build that Triton was built with, required |
| `TRITON_WHEEL_DIR` | The installed `triton` package, 3.9.0 or later |
| `TRITON_SRC_DIR` | A Triton source tree, when there is no such wheel |
| `TRITON_BUILD_DIR` | Its build tree, for the generated `triton/Version.h`. Default: `TRITON_SRC_DIR` |
| `TRITON_LIB` | `libtriton.so`, built with `TRITON_EXT_ENABLED=1` as the wheels are. Default: the one of the wheel or of the build tree |

</details>

<details>
<summary>What <code>perlane_retire.enable()</code> changes</summary>

It sets `triton.knobs.runtime.add_stages_inspection_hook`, for every kernel the process compiles from then on. The hook wraps `make_llir` and puts the pass right before `add_warp_specialize_to_llvm`, the first point where the latch exists and before NVVM ops are lowered. A hook that was already there runs first. The bytes of the library are part of the cache key, so a new build compiles cached kernels again.

- If the library is not found or the pass is not registered, `enable()` raises an error.
- If a later Triton renames that anchor, the first compilation raises an error.
- `perlane_retire.disable()` takes the pass out again, and leaves the hook that was there before.

</details>

<details>
<summary>Instructions issued by the 8 kernels, counted on the CPU</summary>

Two warps, from `test/test_kernels.py`. An instruction counts once for each group of lanes that runs it together. This is not a time: on a GPU a load weighs more than an addition.

| Kernel | Tile of 32 | With the pass | Tile of 64 | With the pass |
| --- | --- | --- | --- | --- |
| sum | 1,294 | 60 | 1,962 | 1,460 |
| gcd | 610 | 306 | 1,000 | 843 |
| collatz | 6,928 | 3,980 | 11,790 | 12,286 |
| mandelbrot | 10,816 | 7,744 | 19,550 | 20,062 |
| spmv | 2,504 | 1,900 | 4,306 | 3,688 |
| probe | 1,414 | 906 | 4,885 | 3,998 |
| dfa | 11,582 | 8,826 | 22,068 | 20,160 |
| bits | 4,970 | 3,562 | 9,286 | 7,386 |

With tiles of 64, Collatz and Mandelbrot issue a few more instructions than before. A lane has two elements there, so it leaves later, and combining their conditions costs what the reduction did.

</details>

<details>
<summary>Running the MLIR cases</summary>

The `RUN` line in the file needs `triton-opt`, which the wheel does not have. `test/run_tests.py` does the same with the wheel's own `FileCheck`, and also compares the remarks.

</details>

<details>
<summary>The cost of a shared exit, on an RTX 4070</summary>

Without the pass, the time of the benchmark kernel follows the slowest lane. Over 6 distributions of trip counts it is 50.3 + 1.08 m microseconds, where m is the largest trip count of a warp, averaged over the warps (R<sup>2</sup> 0.998). The same line predicts 4 other distributions within 8 percent.

</details>

## Related work

The cost of divergent loops is old, and most of the work on it is in compilers for CUDA or in hardware.

- [DARM](https://arxiv.org/abs/2107.05681) melds the two sides of a divergent branch, in LLVM.
- [Control Flow Management in Modern GPUs](https://arxiv.org/abs/2407.02944) proposes how the Turing hardware splits and joins lanes, from experiments.
- [Characterizing Warp Divergence from Pascal to Blackwell](https://arxiv.org/abs/2607.23402) measures it on Pascal, Ampere, Hopper and Blackwell.
- [triton-ext](https://github.com/triton-lang/triton-ext) is where other Triton plugins live.

Those start from code where each thread already has its own exit. Triton removes that exit when it lowers the loop, and this pass puts it back.

## Origin and licence

Proposed to Triton on 1 July 2026, in [RFC 10773](https://github.com/triton-lang/triton/issues/10773) and [pull request 10774](https://github.com/triton-lang/triton/pull/10774). A reviewer preferred an extension outside the tree. The pull request is closed, and this repository is that extension.

MIT, see [LICENSE](LICENSE). Alessandro Potenza, 2026.
