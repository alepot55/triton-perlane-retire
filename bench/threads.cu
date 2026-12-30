// The kernels of kernels.py in CUDA, one thread per element: what a person
// writes when each thread can leave a loop on its own. The benchmark compiles
// this file with NVRTC. The tests compile it for the CPU.

#ifdef __CUDACC__
#define KERNEL extern "C" __global__ void
#define ELEMENT int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
#else
#define KERNEL extern "C" void
#define ELEMENT
#define __restrict__ __restrict
#endif

// On the CPU the index is the last parameter, and the caller loops on it.
#ifdef __CUDACC__
#define ARGS(...) (__VA_ARGS__)
#else
#define ARGS(...) (__VA_ARGS__, int i)
#endif

KERNEL sum ARGS(const int *__restrict__ inp, int *__restrict__ out, int n) {
  ELEMENT
  int trip = inp[i], acc = 0;
  for (int j = 0; j < trip; ++j)
    acc += j;
  out[i] = acc;
}

KERNEL gcd ARGS(const int *__restrict__ a, const int *__restrict__ b, int *__restrict__ out, int n) {
  ELEMENT
  int x = a[i], y = b[i];
  while (y != 0) {
    int r = x % y;
    x = y;
    y = r;
  }
  out[i] = x;
}

KERNEL collatz ARGS(const int *__restrict__ inp, int *__restrict__ out, int n) {
  ELEMENT
  long long x = inp[i];
  int steps = 0;
  while (x > 1) {
    x = (x & 1) ? 3 * x + 1 : x >> 1;
    ++steps;
  }
  out[i] = steps;
}

KERNEL mandelbrot ARGS(const float *__restrict__ cr, const float *__restrict__ ci, int *__restrict__ out, int n) {
  ELEMENT
  float x0 = cr[i], y0 = ci[i], x = 0, y = 0;
  int it = 0;
  do {
    float xt = x * x - y * y + x0;
    y = 2.0f * x * y + y0;
    x = xt;
    ++it;
  } while (x * x + y * y <= 4.0f && it < 256);
  out[i] = it;
}

KERNEL spmv ARGS(const int *__restrict__ indptr, const int *__restrict__ indices, const float *__restrict__ vals,
                 const float *__restrict__ x, float *__restrict__ out, int n) {
  ELEMENT
  float acc = 0;
  for (int k = indptr[i], end = indptr[i + 1]; k < end; ++k)
    acc += vals[k] * x[indices[k]];
  out[i] = acc;
}

KERNEL probe ARGS(const int *__restrict__ table, const int *__restrict__ keys, int *__restrict__ out, int n) {
  ELEMENT
  const int mask = (1 << 12) - 1;
  int key = keys[i];
  int slot = (int)((unsigned)key * 40503u) & mask;
  int cur = table[slot];
  while (cur != key && cur != -1) {
    slot = (slot + 1) & mask;
    cur = table[slot];
  }
  out[i] = cur == key ? slot : -1;
}

KERNEL dfa ARGS(const int *__restrict__ trans, const int *__restrict__ accept, const int *__restrict__ text,
                const int *__restrict__ offsets, int *__restrict__ out, int n, int start) {
  ELEMENT
  int lo = offsets[i], hi = offsets[i + 1], pos = lo, state = start;
  bool done = accept[state] != 0;
  while (pos < hi && !done) {
    state = trans[state * 256 + text[pos++]];
    done = accept[state] != 0;
  }
  out[i] = done ? pos - lo : -1;
}

KERNEL bits ARGS(const int *__restrict__ words, const int *__restrict__ indptr, const int *__restrict__ vals,
                 int *__restrict__ out, int n) {
  ELEMENT
  int acc = 0, base = 0;
  for (unsigned w = words[i]; w != 0; w >>= 1, ++base)
    if (w & 1)
      for (int k = indptr[base], end = indptr[base + 1]; k < end; ++k)
        acc += vals[k];
  out[i] = acc;
}
