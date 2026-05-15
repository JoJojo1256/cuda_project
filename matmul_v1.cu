#include <stdio.h>
#include <cuda_runtime.h>

#define N 1024  // matrix size NxN

// ============================================================
// NAIVE KERNEL
// One thread per output element C[i][j]
// Each thread independently reads its full row and column
// ============================================================
__global__ void matmulNaive(float *A, float *B, float *C) {
    // Which output element does this thread compute?
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // j
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // i

    // Make sure we don't go out of bounds
    if (row < N && col < N) {
        float sum = 0.0f;

        // Dot product of row i of A with col j of B
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k]   // A[i][k]
                 * B[k   * N + col]; // B[k][j]
        }

        C[row * N + col] = sum;  // write result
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

// Fill matrix with random floats
void randomMatrix(float *M, int size) {
    for (int i = 0; i < size; i++) {
        M[i] = (float)(rand() % 10);
    }
}

// Verify result against CPU computation (checks small corner)
bool verify(float *A, float *B, float *C) {
    // Just check top-left 4x4 corner to save time
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[i * N + k] * B[k * N + j];
            }
            if (fabs(sum - C[i * N + j]) > 0.5f) {
                printf("Mismatch at C[%d][%d]: expected %.1f got %.1f\n",
                       i, j, sum, C[i * N + j]);
                return false;
            }
        }
    }
    return true;
}

// ============================================================
// MAIN
// ============================================================
int main() {
    int size = N * N * sizeof(float);

    // --- CPU memory ---
    float *h_A = new float[N * N];
    float *h_B = new float[N * N];
    float *h_C = new float[N * N];

    randomMatrix(h_A, N * N);
    randomMatrix(h_B, N * N);

    // --- GPU memory ---
    float *d_A, *d_B, *d_C;
    CHECK(cudaMalloc(&d_A, size));
    CHECK(cudaMalloc(&d_B, size));
    CHECK(cudaMalloc(&d_C, size));

    CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));

    // --- Launch config ---
    // 2D grid of 2D blocks
    // Each block is 16x16 = 256 threads
    // Grid covers the entire NxN output matrix
    dim3 threads(16, 16);           // 16x16 block
    dim3 blocks(N/16, N/16);        // 64x64 grid of blocks

    // --- Time it ---
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    matmulNaive<<<blocks, threads>>>(d_A, d_B, d_C);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    // --- Copy back and verify ---
    CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));

    printf("Matrix size: %dx%d\n", N, N);
    printf("Block size:  16x16\n");
    printf("Grid size:   %dx%d\n", N/16, N/16);
    printf("Time:        %.4f ms\n", ms);
    printf("Correct:     %s\n", verify(h_A, h_B, h_C) ? "YES" : "NO");

    // --- Cleanup ---
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}