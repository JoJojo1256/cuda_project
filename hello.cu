#include <stdio.h>

// This is a KERNEL - runs on the GPU
// __global__ means "callable from CPU, runs on GPU"
__global__ void helloKernel() {
    // Each thread prints its own ID
    int threadId = blockIdx.x * blockDim.x + threadIdx.x;
    printf("Hello from thread %d (block %d, thread %d)\n", 
           threadId, blockIdx.x, threadIdx.x);
}

int main() {
    // Launch kernel with 2 blocks of 4 threads each = 8 threads total
    helloKernel<<<4, 8>>>();
    
    // Wait for GPU to finish before exiting
    cudaDeviceSynchronize();
    
    printf("Done!\n");
    return 0;
}