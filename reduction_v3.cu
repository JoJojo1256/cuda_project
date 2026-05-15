#include <stdio.h>
#include <cuda_runtime.h>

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
    
    // Step 1: load into shared memory
    sdata[local_tid] = input[tid];
    __syncthreads();
    
    // Step 2: shared memory rounds all the way down to 32 active threads
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
        if (local_tid < stride) {
            sdata[local_tid] += sdata[local_tid + stride];
        }
        __syncthreads();
    }
    
    // Step 3: first warp finishes with shuffle
    // sdata[0..31] now holds 32 partial sums
    if (local_tid < 32) {
        int val = sdata[local_tid];
        val = warpReduce(val);
        
        if (local_tid == 0) {
            output[blockIdx.x] = val;
        }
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
    
    int *h_input  = new int[N];
    int *h_output = new int[BLOCKS];
    
    int expected = 0;
    for (int i = 0; i < N; i++) {
        h_input[i] = 1;
        expected  += h_input[i];
    }
    
    int *d_input, *d_output;
    CHECK(cudaMalloc(&d_input,  N      * sizeof(int)));
    CHECK(cudaMalloc(&d_output, BLOCKS * sizeof(int)));
    CHECK(cudaMemcpy(d_input, h_input, N * sizeof(int), cudaMemcpyHostToDevice));
    
    reduceWarp<<<BLOCKS, THREADS>>>(d_input, d_output, N);
    CHECK(cudaDeviceSynchronize());
    
    CHECK(cudaMemcpy(h_output, d_output, BLOCKS * sizeof(int), cudaMemcpyDeviceToHost));
    
    int result = 0;
    for (int i = 0; i < BLOCKS; i++) result += h_output[i];
    
    printf("Expected sum: %d\n", expected);
    printf("GPU sum:      %d\n", result);
    printf("%s\n", result == expected ? "✓ CORRECT" : "✗ WRONG");
    
    delete[] h_input;
    delete[] h_output;
    cudaFree(d_input);
    cudaFree(d_output);
    
    return 0;
}