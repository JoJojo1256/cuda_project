#include <stdio.h>
#include <cuda_runtime.h>

// ============================================================
// THE KERNEL - runs on GPU
// Each thread helps sum a portion of the array
// This is the NAIVE version - reads/writes global memory every step
// ============================================================
__global__ void reduceNaive(int *input, int *output, int n) {
    // Each thread gets a unique index into the array
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 'stride' controls which pairs of elements we're adding each round
    // Round 1: stride=1  → thread 0 adds [0]+[1], thread 2 adds [2]+[3]...
    // Round 2: stride=2  → thread 0 adds [0]+[2], thread 4 adds [4]+[6]...
    // Round 3: stride=4  → thread 0 adds [0]+[4], thread 8 adds [8]+[12]...
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        
        // Only certain threads do work each round
        if (threadIdx.x % (2 * stride) == 0) {
            input[tid] += input[tid + stride];  // READ and WRITE to global memory!
        }
        
        // All threads in the block must reach here before next round starts
        __syncthreads();
    }
    
    // Thread 0 of each block writes that block's result to output
    if (threadIdx.x == 0) {
        output[blockIdx.x] = input[tid];
    }
}

// ============================================================
// HELPER - check for CUDA errors
// ============================================================
#define CHECK(call) \
    if ((call) != cudaSuccess) { \
        printf("CUDA error at line %d\n", __LINE__); \
        exit(1); \
    }

// ============================================================
// MAIN - runs on CPU
// ============================================================
int main() {
    const int N = 1024;          // array size
    const int THREADS = 256;     // threads per block
    const int BLOCKS = N / THREADS; // = 4 blocks
    
    // --- Allocate and fill array on CPU ---
    int *h_input  = new int[N];
    int *h_output = new int[BLOCKS];
    
    int expected = 0;
    for (int i = 0; i < N; i++) {
        h_input[i] = 1;   // fill with 1s so expected sum = N = 1024
        expected += h_input[i];
    }
    
    // --- Allocate memory on GPU ---
    int *d_input, *d_output;
    CHECK(cudaMalloc(&d_input,  N      * sizeof(int)));
    CHECK(cudaMalloc(&d_output, BLOCKS * sizeof(int)));
    
    // --- Copy data from CPU to GPU ---
    CHECK(cudaMemcpy(d_input, h_input, N * sizeof(int), cudaMemcpyHostToDevice));
    
    // --- Launch kernel ---
    // <<<BLOCKS, THREADS>>> = <<<4, 256>>>
    // 4 blocks each summing 256 elements → 4 partial sums
    reduceNaive<<<BLOCKS, THREADS>>>(d_input, d_output, N);
    CHECK(cudaDeviceSynchronize());
    
    // --- Copy results back to CPU ---
    CHECK(cudaMemcpy(h_output, d_output, BLOCKS * sizeof(int), cudaMemcpyDeviceToHost));
    
    // --- Final sum: add the 4 partial block results on CPU ---
    int result = 0;
    for (int i = 0; i < BLOCKS; i++) {
        result += h_output[i];
    }
    
    // --- Print results ---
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