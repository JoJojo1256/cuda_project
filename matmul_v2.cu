#include <stdio.h>
#include <cuda_runtime.h>

#define N    1024  // matrix size
#define TILE 16    // tile size - must match block size

// ============================================================
// TILED KERNEL
// Threads cooperate to load tiles into shared memory
// Then compute using fast shared memory instead of global
// ============================================================
__global__ void matmulTiled(float *A, float *B, float *C) {
    // Shared memory tiles - live on chip, super fast
    // Each block has its OWN copy of these
    __shared__ float As[TILE][TILE];  // tile of A
    __shared__ float Bs[TILE][TILE];  // tile of B

    // This thread's position in the OUTPUT matrix
    int col = blockIdx.x * TILE + threadIdx.x;  // global col
    int row = blockIdx.y * TILE + threadIdx.y;  // global row

    // This thread's position WITHIN its tile
    int tx = threadIdx.x;  // local col (0-15)
    int ty = threadIdx.y;  // local row (0-15)

    float sum = 0.0f;  // accumulate result here (lives in register)

    // --- Loop over tiles along the k dimension ---
    // Each iteration loads one 16x16 tile of A and one of B
    int numTiles = N / TILE;  // = 64 tiles for N=1024
    for (int t = 0; t < numTiles; t++) {

        // --- Step 1: Cooperatively load tile of A into shared memory ---
        // Each thread loads exactly ONE element of the tile
        // Thread (ty, tx) loads A[row][t*TILE + tx]
        As[ty][tx] = A[row * N + (t * TILE + tx)];

        // --- Step 2: Cooperatively load tile of B into shared memory ---
        // Thread (ty, tx) loads B[t*TILE + ty][col]
        Bs[ty][tx] = B[(t * TILE + ty) * N + col];

        // --- Step 3: Wait for ALL threads to finish loading ---
        __syncthreads();

        // --- Step 4: Compute partial dot product using this tile ---
        // Each thread accumulates 16 multiply-adds from shared memory
        for (int k = 0; k < TILE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }

        // --- Step 5: Wait before loading next tile ---
        // Prevents fast threads from overwriting shared memory
        // before slow threads finish reading it
        __syncthreads();
    }

    // --- Write final result ---
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

// ============================================================
// HELPERS (same as V1)
// ============================================================
#define CHECK(call) \
    if ((call) != cudaSuccess) { \
        printf("CUDA error at line %d\n", __LINE__); \
        exit(1); \
    }

void randomMatrix(float *M, int size) {
    for (int i = 0; i < size; i++) {
        M[i] = (float)(rand() % 10);
    }
}

bool verify(float *A, float *B, float *C) {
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
    dim3 threads(TILE, TILE);
    dim3 blocks(N/TILE, N/TILE);

    // --- Time it ---
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    matmulTiled<<<blocks, threads>>>(d_A, d_B, d_C);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    // --- Copy back and verify ---
    CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));

    printf("Matrix size:  %dx%d\n", N, N);
    printf("Tile size:    %dx%d\n", TILE, TILE);
    printf("V1 Naive:     35.0504 ms\n");
    printf("V2 Tiled:     %.4f ms\n", ms);
    printf("Speedup:      %.2fx\n", 35.0504f / ms);
    printf("Correct:      %s\n", verify(h_A, h_B, h_C) ? "YES" : "NO");

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}