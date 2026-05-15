#include <stdio.h>
#include <cuda_runtime.h>

// ============================================================
// V2 KERNEL - Shared Memory Reduction
// Key difference: load into shared memory ONCE, do all rounds there
// ============================================================
__global__ void reduceShared(int *input, int *output, int n) {
    // Declare shared memory array - lives in fast on-chip memory
    // __shared__ means ALL threads in this block share this array
    // It's only 256 ints = 1KB, but lives ~100x closer than global memory
    __shared__ int sdata[256];
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int local_tid = threadIdx.x;  // thread's index within its block (0-255)
    
    // --- Step 1: Load from global memory into shared memory ---
    // Each thread loads exactly ONE element
    // This is the ONLY time we touch slow global memory (for reading)
    sdata[local_tid] = input[tid];
    
    // BARRIER: wait for ALL threads to finish loading before anyone starts adding
    // Without this, some threads might start computing before others finish loading
    __syncthreads();
    
    // --- Step 2: Do all reduction rounds in shared memory ---
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (local_tid % (2 * stride) == 0) {
            // Reading and writing to SHARED memory now - much faster!
            sdata[local_tid] += sdata[local_tid + stride];
        }
        // Barrier after each round - ensure all adds finish before next round
        __syncthreads();
    }
    
    // --- Step 3: Write result once to global memory ---
    // Only thread 0 of each block writes the block's final sum
    if (local_tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

#define CHECK(call) \
    if ((call) != cudaSuccess) { \
        printf("CUDA error at line %d\n", __LINE__); \
        exit(1); \
    }

int main() {
    const int N       = 1024;
    const int THREADS = 256;
    const int BLOCKS  = N / THREADS;
    
    // --- CPU setup ---
    int *h_input  = new int[N];
    int *h_output = new int[BLOCKS];
    
    int expected = 0;
    for (int i = 0; i < N; i++) {
        h_input[i] = 1;
        expected += h_input[i];
    }
    
    // --- GPU setup ---
    int *d_input, *d_output;
    CHECK(cudaMalloc(&d_input,  N      * sizeof(int)));
    CHECK(cudaMalloc(&d_output, BLOCKS * sizeof(int)));
    CHECK(cudaMemcpy(d_input, h_input, N * sizeof(int), cudaMemcpyHostToDevice));
    
    // --- Launch ---
    reduceShared<<<BLOCKS, THREADS>>>(d_input, d_output, N);
    CHECK(cudaDeviceSynchronize());
    
    // --- Copy back and final sum ---
    CHECK(cudaMemcpy(h_output, d_output, BLOCKS * sizeof(int), cudaMemcpyDeviceToHost));
    
    int result = 0;
    for (int i = 0; i < BLOCKS; i++) result += h_output[i];
    
    printf("Expected sum: %d\n", expected);
    printf("GPU sum:      %d\n", result);
    printf("%s\n", result == expected ? "✓ CORRECT" : "✗ WRONG");
    
    // --- Cleanup ---
    delete[] h_input;
    delete[] h_output;
    cudaFree(d_input);
    cudaFree(d_output);
    
    return 0;
}