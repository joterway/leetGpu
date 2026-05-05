#include <cuda_runtime.h>

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int colIn = (blockIdx.x * blockDim.x) + threadIdx.x;
    int rowIn = (blockIdx.y * blockDim.y) + threadIdx.y;

    if ((rowIn < rows) && (colIn < cols)) {
        int inIdx = (rowIn * cols) + colIn; // cache-friendly
        int outIdx = (colIn * rows) + rowIn; // cache-unfriendly

        output[outIdx] = input[inIdx];
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
