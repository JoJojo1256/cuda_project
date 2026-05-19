# CUDA Kernels: Matrix Multiplication & Parallel Reduction

A hands-on exploration of GPU programming in CUDA C++, covering the CUDA thread hierarchy, global vs. shared memory, tiling, and warp-level primitives. Each topic is implemented in progressive versions so you can see exactly what each optimization buys.

---

## Contents

| File | Description |
|------|-------------|
| [hello.cu](hello.cu) | CUDA "hello world" — threads print their own IDs |
| [matmul_v1.cu](matmul_v1.cu) | Naive matrix multiplication (global memory only) |
| [matmul_v2.cu](matmul_v2.cu) | Tiled matrix multiplication (shared memory) |
| [matmul_profile.cu](matmul_profile.cu) | Profiling/debug harness for the naive kernel |
| [reduction_v1.cu](reduction_v1.cu) | Naive parallel reduction (global memory) |
| [reduction_v2.cu](reduction_v2.cu) | Shared memory reduction |
| [reduction_v3.cu](reduction_v3.cu) | Warp shuffle reduction (`__shfl_down_sync`) |
| [benchmark.cu](benchmark.cu) | Head-to-head benchmark of all three reduction kernels |

---

## Prerequisites

- NVIDIA GPU (Compute Capability 6.0+ recommended for warp shuffle support)
- [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (tested with CUDA 11+)
- `nvcc` compiler on your `PATH`

---

## Building & Running

Each file is a self-contained program. Compile with `nvcc` and run the output binary.

```bash
# Hello world
nvcc hello.cu -o hello && ./hello

# Matrix multiplication
nvcc matmul_v1.cu -o matmul_v1 && ./matmul_v1
nvcc matmul_v2.cu -o matmul_v2 && ./matmul_v2
nvcc matmul_profile.cu -o matmul_profile && ./matmul_profile

# Parallel reduction
nvcc reduction_v1.cu -o reduction_v1 && ./reduction_v1
nvcc reduction_v2.cu -o reduction_v2 && ./reduction_v2
nvcc reduction_v3.cu -o reduction_v3 && ./reduction_v3

# Benchmark all three reduction kernels
nvcc benchmark.cu -o benchmark && ./benchmark
```

---

## Programs

### `hello.cu` — CUDA Thread Hierarchy

The entry point to CUDA. Launches a kernel with **4 blocks × 8 threads = 32 threads** in total. Each thread prints its global ID, block ID, and in-block thread ID.

**Key concepts:** `__global__` functions, the `<<<blocks, threads>>>` launch syntax, `blockIdx`, `threadIdx`, `blockDim`, `cudaDeviceSynchronize`.

---

### Matrix Multiplication

Both versions multiply two **1024 × 1024** float matrices and verify correctness against a CPU reference (top-left 4×4 corner check). Timing uses CUDA events.

#### `matmul_v1.cu` — Naive (Global Memory)

Each thread computes one output element `C[i][j]` by iterating over the full inner dimension `k = 0..1023`. Every read hits global memory (high-latency HBM/GDDR).

- **Launch config:** 2D grid of 16×16 thread blocks → 64×64 block grid
- **Memory access:** `2 × N` global reads per thread per output element
- **Bottleneck:** Global memory bandwidth

#### `matmul_v2.cu` — Tiled (Shared Memory)

Threads in the same block cooperate to load **16×16 tiles** of A and B into on-chip shared memory, then compute from there. Global memory is only touched once per tile load.

- **Tile size:** 16×16 (matching the block size)
- **Reduction in global reads:** from `2N` reads/thread down to `2N/TILE` reads/thread
- **Key primitives:** `__shared__`, `__syncthreads()`
- **Observed speedup:** ~3–5× over the naive version (hardware-dependent)

```
Tiled loop structure:
  for each tile t along k:
    1. Thread (ty,tx) loads A[row][t·TILE + tx] → As[ty][tx]
    2. Thread (ty,tx) loads B[t·TILE + ty][col] → Bs[ty][tx]
    3. __syncthreads()
    4. Accumulate: sum += As[ty][k] * Bs[k][tx]  for k in 0..TILE-1
    5. __syncthreads()
```

#### `matmul_profile.cu` — Debug Harness

A stripped-down version of the naive kernel with verbose error reporting (`cudaGetErrorString`) to help catch launch failures. Useful as a starting point when porting to a new machine or debugging configuration issues.

---

### Parallel Reduction

All three versions sum an integer array down to a single value using a parallel tree reduction. The benchmark uses **1,048,576 elements (1M)**, 256 threads/block, averaged over 100 runs.

#### `reduction_v1.cu` — Naive (Global Memory)

Classic interleaved reduction: each round, active threads read two elements from **global memory**, add them, and write back. The input array is modified in-place.

```
Round 1 (stride=1):  thread 0 adds [0]+[1],   thread 2 adds [2]+[3], ...
Round 2 (stride=2):  thread 0 adds [0]+[2],   thread 4 adds [4]+[6], ...
Round 3 (stride=4):  thread 0 adds [0]+[4],   thread 8 adds [8]+[12], ...
...
```

- **Problem:** every read and write hits global memory — `O(log N)` round-trips to DRAM per block

#### `reduction_v2.cu` — Shared Memory

Loads the entire block's data into `__shared__` memory once, then performs all reduction rounds there. Global memory is only accessed once for the initial load and once for the final write.

- **Speedup over V1:** significant (shared memory latency is ~100× lower than global)
- **Same divergence pattern** as V1 (threads go idle as stride grows)

#### `reduction_v3.cu` — Warp Shuffle

Reduces shared memory rounds down to warp size (32), then finishes the last 5 steps using `__shfl_down_sync` — a warp-level instruction that exchanges values between threads in a warp **without any memory at all**.

```c
__device__ int warpReduce(int val) {
    val += __shfl_down_sync(0xffffffff, val, 16);
    val += __shfl_down_sync(0xffffffff, val, 8);
    val += __shfl_down_sync(0xffffffff, val, 4);
    val += __shfl_down_sync(0xffffffff, val, 2);
    val += __shfl_down_sync(0xffffffff, val, 1);
    return val;
}
```

- **Eliminates** the final 5 `__syncthreads()` barriers
- **No shared memory reads/writes** for the last stage — values travel through registers

#### `benchmark.cu` — Head-to-Head Comparison

Runs all three kernels on 1M elements, 100 times each, and prints a summary table:

```
Array size: 1048576 elements
Threads per block: 256
Blocks: 4096
Averaged over 100 runs

Version       Time(ms)    Speedup   Correct?
-------       --------    -------   --------
V1 Naive        x.xxxx      1.00x        YES
V2 Shared       x.xxxx      x.xxx        YES
V3 Warp         x.xxxx      x.xxx        YES
```

---

## Key CUDA Concepts Covered

| Concept | Where |
|---------|-------|
| Thread/block/grid indexing | `hello.cu`, all kernels |
| CUDA event timing | `matmul_v1.cu`, `matmul_v2.cu`, `benchmark.cu` |
| 2D grid / 2D block launch | `matmul_v1.cu`, `matmul_v2.cu` |
| Shared memory (`__shared__`) | `matmul_v2.cu`, `reduction_v2.cu`, `reduction_v3.cu` |
| `__syncthreads()` barriers | `matmul_v2.cu`, `reduction_v2.cu`, `reduction_v3.cu` |
| Warp shuffle (`__shfl_down_sync`) | `reduction_v3.cu`, `benchmark.cu` |
| In-place global memory reduction | `reduction_v1.cu` |
| CUDA error checking macro | all files |

---

## Further Reading

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- NVIDIA Blog: [Optimizing Parallel Reduction in CUDA](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf) (Mark Harris)
