#include <cuda_runtime.h>

__global__ void matrix_add(const float* A, const float* B, float* C, int N) {
    int row = ((blockIdx.x * blockDim.x) + threadIdx.x) / N;
    int col = ((blockIdx.x * blockDim.x) + threadIdx.x) % N;
    if (row < N) {
        C[(row * N) + col] = A[(row * N + col)] + B[(row * N + col)];
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N * N + threadsPerBlock - 1) / threadsPerBlock;

    matrix_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
