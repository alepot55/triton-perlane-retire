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

Then compile a kernel for an RTX 40 card with and without the pass, and run the tests of the verifier:

```bash
export PERLANE_RETIRE_LIB=$PWD/build/libPerLaneLoopRetirement.so
export PYTHONPATH=$PWD/python
python test/test_compile_ptx.py
python test/run_tests.py $PERLANE_RETIRE_LIB
```

The first one prints how many `redux.sync` and `bar.warp.sync` the PTX has: 1 and 0 without the pass, 0 and 1 with it.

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

| In the kernel | |
| --- | --- |
| A tile of 32 elements, one per lane | rewritten |
| A tile of 64 or 128 elements | left alone |
| `acc + tl.where(active, x, 0)` on integers | rewritten |
| The same on floats | left alone: write `tl.where(active, acc + x, acc)` |
| A mask that is not the loop condition itself, such as `valid & (j < n)` | left alone: load `n` as 0 where `valid` is false, and drop `valid` |
| Two conditions joined, `(j < n) & (found == 0)` | left alone |
| The loop counter used after the loop | left alone |
| A store or an atomic in the loop | left alone |

Every row was compiled on Triton 3.8.0 and 3.9.0. The pass is for NVIDIA, sm_70 or later, and does not check the architecture itself. The RFC also names sparse matrix products and expert routing: the kernels measured there join two masks, and this version leaves them alone.

## What the verifier checks

A loop is rewritten only if all five hold.

1. **The latch asks "is any lane active".** An `icmp sgt` or `ne` against 0 of a `redux.sync` `max`, `umax`, `or` or `add`, over the full warp mask. Its input is one `icmp` per lane, extended from `i1` or written as `select(pred, c, 0)` with `c` above 0.
2. **The body needs no other lane and has no effect to lose.** No NVVM op (collective, barrier, nested reduction), no call, atomic, fence or plain `llvm.store`, no inline assembly that stores or synchronises. A masked `tl.load` is allowed: a lane whose mask is off reads nothing in either version. The loop header may hold no NVVM op but the reduction.
3. **One way in, one way out.** The latch is the only exit, and the only preheader branches unconditionally, so every lane in the `activemask` reaches the `bar.warp.sync`.
4. **What is used after the loop is frozen.** Where the lane's condition is false, a carried value does not change: `select(pred, x, old)`, or on integers `old + select(pred, x, 0)`, also with `or` and `xor`. The check follows values through the structs Triton packs them in, and covers what the code after the loop reads from the loop header.
5. **The condition is monotone.** Once false it stays false. Each side of the comparison is invariant, frozen, or moves by a constant step away from making it true again. `eq` and `ne` need both sides invariant or frozen.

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

The check assumes that a counter does not wrap around, which takes about 2<sup>31</sup> iterations with a step of 1.

## Measured

The [benchmark](bench/bench_perlane_retire.py) on an RTX 4070 with Triton 3.9.0, median microseconds:

| | Triton | With the pass | |
| --- | --- | --- | --- |
| The kernel alone | 76.3 | 20.6 | 3.7 times faster |
| With its launch, on a performance core | 93.0 | 31.7 | 2.9 times |
| With its launch, on an efficiency core | 109.5 | 49.2 | 2.3 times |

The launch from Python costs 16 to 18 microseconds more on an efficiency core of this processor, an i7-12700, so the ratio depends on where the process runs. Every run agrees with the CPU reference bit for bit.

**This is a best case**, because LLVM replaces the loop with a formula. Nsight counts 36.1 million issued instructions before and 0.92 million after, 39 times fewer: that is 28 per warp, with no loop left. There is no published timing yet for a loop that stays a loop.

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

It sets `triton.knobs.runtime.add_stages_inspection_hook`, for every kernel the process compiles from then on. The hook wraps `make_llir` and puts the pass right before `add_warp_specialize_to_llvm`, the first point where the latch exists and before NVVM ops are lowered. It replaces a hook that was already there. The bytes of the library are part of the cache key, so a new build compiles cached kernels again.

- If the library is not found or the pass is not registered, `enable()` raises an error.
- If a later Triton renames that anchor, the first compilation raises an error.
- To switch the pass off, set the hook back to `None`.
- With `MLIR_ENABLE_DIAGNOSTICS=remarks` Triton prints the source line of each loop the pass rewrites.

</details>

<details>
<summary>Tests: 11 cases in MLIR, 3 rewritten and 8 refused</summary>

[`test/nv_per_lane_loop_retirement.mlir`](test/nv_per_lane_loop_retirement.mlir) covers the plain latch, the latch with `add`, and the structs of Triton's own lowering. The refusals: a collective in the body, a live-out that is not frozen, two moving sides, a `min` reduction, a partial mask, a second exit, a moving counter read from the header after the loop, a collective in the header.

The `RUN` line in the file needs `triton-opt`, which the wheel does not have. `test/run_tests.py` does the same with the wheel's own `FileCheck`, and also compares the remarks.

</details>

<details>
<summary>The cost of a shared exit, on an RTX 4070</summary>

Without the pass, the time of the benchmark kernel follows the slowest lane. Over 6 distributions of trip counts it is 50.3 + 1.08 m microseconds, where m is the largest trip count of a warp, averaged over the warps (R<sup>2</sup> 0.998). The same line predicts 4 other distributions within 8 percent.

</details>

## Origin and licence

I proposed the pass to Triton on 1 July 2026, in [RFC 10773](https://github.com/triton-lang/triton/issues/10773) and [pull request 10774](https://github.com/triton-lang/triton/pull/10774). A reviewer preferred an extension outside the tree. The pull request is closed, and this repository is that extension.

MIT, see [LICENSE](LICENSE). Alessandro Potenza, 2026.
