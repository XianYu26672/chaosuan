#include <cuda_runtime.h>

// 定义线程块大小 (16x16 = 256 线程，是 GPU 上常用的优化尺寸)
#define BLOCK_SIZE 16

/**
 * GPU 核函数：执行矩阵乘法 C = A * B
 * 每个线程计算 C 中的一个元素
 */
__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    // 1. 计算当前线程对应的全局行索引和列索引
    // blockIdx.x * blockDim.x + threadIdx.x -> 对应列 (col)
    // blockIdx.y * blockDim.y + threadIdx.y -> 对应行 (row)
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // 2. 边界检查：防止访问越界
    // 结果矩阵 C 的维度是 M x K
    if (row < M && col < K) {
        float sum = 0.0f;

        // 3. 执行点积运算: C[row][col] = sum(A[row][k] * B[k][col])
        // k 从 0 遍历到 N-1
        for (int k = 0; k < N; ++k) {
            // A 是 M x N 矩阵，行主序索引: row * N + k
            // B 是 N x K 矩阵，行主序索引: k * K + col
            sum += A[row * N + k] * B[k * K + col];
        }

        // 4. 将结果写入全局显存 C
        // C 是 M x K 矩阵，行主序索引: row * K + col
        C[row * K + col] = sum;
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    // 定义线程块维度 (16x16)
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);

    // 定义网格维度
    // X 方向覆盖 K (列数)，Y 方向覆盖 M (行数)
    // 使用 (dim + block - 1) / block 进行向上取整，确保所有元素都被处理
    dim3 blocksPerGrid(
        (K + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (M + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    // 启动核函数
    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);

    // 同步等待 GPU 完成计算
    cudaDeviceSynchronize();
}