#include <stdio.h>
#include <cuda_runtime.h>

#define N 100
#define BLOCK_SIZE 128  // >= N，一个block即可覆盖全部100个元素

// ============================================================
// 优化的归约核函数
// ============================================================
__global__ void reduceSum(const int* __restrict__ arr, 
                          int* __restrict__ result, 
                          const int n) 
{
    // ---------- 1. 共享内存声明 ----------
    __shared__ int sdata[BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int i   = tid;

    // ---------- 2. 加载到共享内存（边界检查）----------
    sdata[tid] = (i < n) ? arr[i] : 0;
    __syncthreads();

    // ---------- 3. 树形归约（共享内存阶段）----------
    // 从 BLOCK_SIZE/2 开始，每次减半
    // 对于100个元素，BLOCK_SIZE=128，只需7轮
    for (unsigned int s = BLOCK_SIZE / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // ---------- 4. Warp级归约（最后32线程，无需同步）----------
    // 使用 shuffle 指令，比共享内存快且无bank conflict
    if (tid < 32) {
        // volatile 防止编译器优化掉对共享内存的读取
        volatile int* vsdata = sdata;
        
        // 先手动处理 s=32 这一步（因为上面循环在s>32时停止）
        vsdata[tid] += vsdata[tid + 32];
        
        // warp内shuffle归约
        int val = vsdata[tid];
        val += __shfl_down_sync(0xFFFFFFFF, val, 16);
        val += __shfl_down_sync(0xFFFFFFFF, val, 8);
        val += __shfl_down_sync(0xFFFFFFFF, val, 4);
        val += __shfl_down_sync(0xFFFFFFFF, val, 2);
        val += __shfl_down_sync(0xFFFFFFFF, val, 1);
        
        // thread 0 持有最终块内结果
        if (tid == 0) {
            atomicAdd(result, val);
        }
    }
}

// ============================================================
// 主机端调用
// ============================================================
int main() 
{
    // --- 初始化数组 ---
    int h_arr[N];
    for (int i = 0; i < N; i++) h_arr[i] = i + 1;

    // --- 设备内存分配与拷贝 ---
    int *d_arr, *d_result;
    cudaMalloc(&d_arr, N * sizeof(int));
    cudaMalloc(&d_result, sizeof(int));
    cudaMemcpy(d_arr, h_arr, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_result, 0, sizeof(int));  // 必须初始化为0！

    // --- 启动核函数（1个block足够处理100个元素）---
    reduceSum<<<1, BLOCK_SIZE>>>(d_arr, d_result, N);

    // --- 拷回结果 ---
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    printf("GPU sum = %d\n", h_result);
    printf("Expected = %d\n", N * (N + 1) / 2);  // 5050

    // --- 清理 ---
    cudaFree(d_arr);
    cudaFree(d_result);
    return 0;
}