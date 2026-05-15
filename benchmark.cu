#include <stdio.h>
#include <cuda_runtime.h>

// ============================================================
// ALL THREE KERNELS
// ============================================================

// --- V1: Naive global memory ---
__global__ void reduceNaive(int *input, int *output, int n) {
    int tid       = blockIdx.x * blockDim.x + threadIdx.x;
    int local_tid = threadIdx.x;

    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (local_tid % (2 * stride) == 0) {
            input[tid] += input[tid + stride];
        }
        __syncthreads();
    }
    if (local_tid == 0) output[blockIdx.x] = input[tid];
}

// --- V2: Shared memory ---
__global__ void reduceShared(int *input, int *output, int n) {
    __shared__ int sdata[256];
    int tid       = blockIdx.x * blockDim.x + threadIdx.x;
    int local_tid = threadIdx.x;

    sdata[local_tid] = input[tid];
    __syncthreads();

    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (local_tid % (2 * stride) == 0) {
            sdata[local_tid] += sdata[local_tid + stride];
        }
        __syncthreads();
    }
    if (local_tid == 0) output[blockIdx.x] = sdata[0];
}

// --- V3: Warp shuffle ---
__device__ int warpReduce(int val) {
    val += __shfl_down_sync(0xffffffff, val, 16);
    val += __shfl_down_sync(0xffffffff, val, 8);
    val += __shfl_down_sync(0xffffffff, val, 4);
    val += __shfl_down_sync(0xffffffff, val, 2);
    val += __shfl_down_sync(0xffffffff, val, 1);
    return val;
}

__global__ void reduceWarp(int *input, int *output, int n) {
    __shared__ int sdata[256];
    int tid       = blockIdx.x * blockDim.x + threadIdx.x;
    int local_tid = threadIdx.x;

    sdata[local_tid] = input[tid];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
        if (local_tid < stride) {
            sdata[local_tid] += sdata[local_tid + stride];
        }
        __syncthreads();
    }

    if (local_tid < 32) {
        int val = sdata[local_tid];
        val = warpReduce(val);
        if (local_tid == 0) output[blockIdx.x] = val;
    }
}

// ============================================================
// HELPERS
// ============================================================
#define CHECK(call) \
    if ((call) != cudaSuccess) { \
        printf("CUDA error at line %d\n", __LINE__); \
        exit(1); \
    }

// Resets input array on GPU since V1 modifies it in place
void resetInput(int *d_input, int *h_input, int n) {
    CHECK(cudaMemcpy(d_input, h_input, n * sizeof(int), cudaMemcpyHostToDevice));
}

// Times a kernel over many runs and returns average milliseconds
float timeKernel(int version, int *d_input, int *d_output, 
                 int *h_input, int n, int threads, int blocks, int runs) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    float total_ms = 0;

    for (int i = 0; i < runs; i++) {
        resetInput(d_input, h_input, n);

        CHECK(cudaEventRecord(start));

        if      (version == 1) reduceNaive <<<blocks, threads>>>(d_input, d_output, n);
        else if (version == 2) reduceShared<<<blocks, threads>>>(d_input, d_output, n);
        else if (version == 3) reduceWarp  <<<blocks, threads>>>(d_input, d_output, n);

        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_ms += ms;
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    return total_ms / runs;
}

// ============================================================
// MAIN
// ============================================================
int main() {
    const int N       = 1 << 20;  // 1,048,576 elements (1M)
    const int THREADS = 256;
    const int BLOCKS  = N / THREADS;
    const int RUNS    = 100;      // average over 100 runs for accuracy

    // --- CPU setup ---
    int *h_input  = new int[N];
    int *h_output = new int[BLOCKS];

    for (int i = 0; i < N; i++) h_input[i] = 1;
    int expected = N;

    // --- GPU setup ---
    int *d_input, *d_output;
    CHECK(cudaMalloc(&d_input,  N      * sizeof(int)));
    CHECK(cudaMalloc(&d_output, BLOCKS * sizeof(int)));

    printf("Array size: %d elements\n", N);
    printf("Threads per block: %d\n", THREADS);
    printf("Blocks: %d\n", BLOCKS);
    printf("Averaged over %d runs\n\n", RUNS);

    // --- Time each version ---
    float t1 = timeKernel(1, d_input, d_output, h_input, N, THREADS, BLOCKS, RUNS);
    float t2 = timeKernel(2, d_input, d_output, h_input, N, THREADS, BLOCKS, RUNS);
    float t3 = timeKernel(3, d_input, d_output, h_input, N, THREADS, BLOCKS, RUNS);

    // --- Verify correctness of each ---
    int results[3];
    int versions[3] = {1, 2, 3};
    float times[3]  = {t1, t2, t3};
    const char* names[3] = {"V1 Naive", "V2 Shared", "V3 Warp"};

    for (int v = 0; v < 3; v++) {
        resetInput(d_input, h_input, N);
        if      (v == 0) reduceNaive <<<BLOCKS, THREADS>>>(d_input, d_output, N);
        else if (v == 1) reduceShared<<<BLOCKS, THREADS>>>(d_input, d_output, N);
        else if (v == 2) reduceWarp  <<<BLOCKS, THREADS>>>(d_input, d_output, N);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(h_output, d_output, BLOCKS * sizeof(int), cudaMemcpyDeviceToHost));
        results[v] = 0;
        for (int i = 0; i < BLOCKS; i++) results[v] += h_output[i];
    }

    // --- Print results table ---
    printf("%-12s %10s %10s %10s\n", "Version", "Time(ms)", "Speedup", "Correct?");
    printf("%-12s %10s %10s %10s\n", "-------", "--------", "-------", "--------");
    for (int v = 0; v < 3; v++) {
        printf("%-12s %10.4f %10.2fx %10s\n",
               names[v],
               times[v],
               t1 / times[v],
               results[v] == expected ? "YES" : "NO");
    }

    // --- Cleanup ---
    delete[] h_input;
    delete[] h_output;
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}