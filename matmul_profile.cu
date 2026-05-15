#include <stdio.h>
#include <cuda_runtime.h>

#define N 1024

__global__ void matmulNaive(float *A, float *B, float *C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; k++) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

#define CHECK(call) \
    { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            printf("CUDA error at line %d: %s\n", __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    }

int main() {
    size_t size = (size_t)N * N * sizeof(float);
    printf("size = %zu bytes\n", size);

    float *d_A, *d_B, *d_C;
    CHECK(cudaMalloc(&d_A, size));
    CHECK(cudaMalloc(&d_B, size));
    CHECK(cudaMalloc(&d_C, size));
    CHECK(cudaMemset(d_A, 0, size));
    CHECK(cudaMemset(d_B, 0, size));
    CHECK(cudaMemset(d_C, 0, size));

    dim3 threads(16, 16);
    dim3 blocks(N/16, N/16);
    printf("launching: blocks(%d,%d) threads(%d,%d)\n",
           blocks.x, blocks.y, threads.x, threads.y);

    matmulNaive<<<blocks, threads>>>(d_A, d_B, d_C);
    
    cudaError_t err = cudaGetLastError();
    printf("after launch: %s\n", cudaGetErrorString(err));
    
    err = cudaDeviceSynchronize();
    printf("after sync: %s\n", cudaGetErrorString(err));

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    printf("done\n");
    return 0;
}