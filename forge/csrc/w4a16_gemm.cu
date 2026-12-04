#include "dtype_utils.cuh"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>

namespace forge {
namespace {

// 4bit 权重按 uint8 打包，低半字节存偶数下标，数值是有符号 int4（[-8, 7]）。
__device__ __forceinline__ float unpack_int4(const uint8_t* row, int k, float* scale_row, int group_size)
{
    const uint8_t byte = __ldg(row + (k >> 1));
    const int nibble = (k & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
    const int value = nibble >= 8 ? nibble - 16 : nibble;
    const int group = group_size > 0 ? (k / group_size) : 0;
    return static_cast<float>(value) * scale_row[group];
}

template <typename T>
__global__ void w4a16_gemv_kernel(
    const T* __restrict__ A,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale,
    T* __restrict__ out,
    int N,
    int K,
    int num_groups,
    int group_size)
{
    const int col = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (col >= N)
        return;

    const uint8_t* w_row = W + static_cast<int64_t>(col) * (K >> 1);
    const float* scale_row = scale + static_cast<int64_t>(col) * num_groups;
    const T* a_row = A;

    float sum = 0.f;
    for (int k = lane * 2; k < K; k += 64)
    {
        sum = fmaf(to_float(a_row[k]), unpack_int4(w_row, k, scale_row, group_size), sum);
        if (k + 1 < K)
        {
            sum = fmaf(
                to_float(a_row[k + 1]),
                unpack_int4(w_row, k + 1, scale_row, group_size),
                sum);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0)
        out[col] = from_float<T>(sum);
}

// 小 batch 走分块 GEMM：16x16 输出块，K 方向 32 一段，权重在装入共享内存时反量化。
// 这是正确性优先的实现，不是 4090 上的最优路径。
template <typename T>
__global__ void w4a16_tiled_gemm_kernel(
    const T* __restrict__ A,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale,
    T* __restrict__ out,
    int M,
    int N,
    int K,
    int num_groups,
    int group_size)
{
    constexpr int kTile = 16;
    constexpr int kTileK = 32;
    __shared__ float a_tile[kTile][kTileK];
    __shared__ float w_tile[kTile][kTileK];

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.y;
    const int out_col = blockIdx.x * kTile + threadIdx.x;
    const int packed_k = K >> 1;
    const uint8_t* w_row = W + static_cast<int64_t>(col) * packed_k;
    const float* scale_row = scale + static_cast<int64_t>(col) * num_groups;
    float acc = 0.f;

    for (int k0 = 0; k0 < K; k0 += kTileK)
    {
#pragma unroll
        for (int part = 0; part < 2; ++part)
        {
            const int offset = threadIdx.x + part * kTile;
            const int k = k0 + offset;
            a_tile[threadIdx.y][offset] =
                row < M && k < K ? to_float(A[static_cast<int64_t>(row) * K + k]) : 0.f;
            w_tile[threadIdx.y][offset] =
                col < N && k < K ? unpack_int4(w_row, k, scale_row, group_size) : 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < kTileK; ++k)
        {
            acc += a_tile[threadIdx.y][k] * w_tile[threadIdx.x][k];
        }
        __syncthreads();
    }

    if (row < M && out_col < N)
    {
        out[static_cast<int64_t>(row) * N + out_col] = from_float<T>(acc);
    }
}

}

torch::Tensor w4a16_gemm(torch::Tensor A, torch::Tensor W, torch::Tensor scale, int64_t group_size)
{
    TORCH_CHECK(A.is_cuda() && W.is_cuda() && scale.is_cuda(), "w4a16_gemm needs CUDA");
    TORCH_CHECK(W.scalar_type() == at::kByte, "W must be packed uint8");
    TORCH_CHECK(scale.scalar_type() == torch::kFloat, "scale must be float32");
    TORCH_CHECK(W.dim() == 2, "W must be [N, K/2]");
    A = A.contiguous();
    W = W.contiguous();
    scale = scale.contiguous();

    auto a_sizes = A.sizes().vec();
    TORCH_CHECK(!a_sizes.empty(), "bad A");
    const int K = static_cast<int>(a_sizes.back());
    const int N = static_cast<int>(W.size(0));
    TORCH_CHECK(K % 2 == 0, "K must be even for int4 packing");
    TORCH_CHECK(static_cast<int>(W.size(1)) * 2 == K, "W shape must be [N, K/2]");
    TORCH_CHECK(group_size <= 0 || K % group_size == 0, "group_size must divide K");

    const int num_groups = group_size > 0 ? static_cast<int>(K / group_size) : 1;
    TORCH_CHECK(scale.numel() == static_cast<int64_t>(N) * num_groups, "scale shape mismatch");

    const int M = static_cast<int>(A.numel() / K);
    auto flat_a = A.view({M, K});
    auto out_flat = torch::empty({M, N}, A.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, A.scalar_type(), "w4a16_gemm",
        [&]
        {
            if (M == 1)
            {
                dim3 grid((N + 3) / 4);
                w4a16_gemv_kernel<scalar_t><<<grid, 128, 0, stream>>>(
                    flat_a.data_ptr<scalar_t>(),
                    W.data_ptr<uint8_t>(),
                    scale.data_ptr<float>(),
                    out_flat.data_ptr<scalar_t>(),
                    N,
                    K,
                    num_groups,
                    static_cast<int>(group_size));
            }
            else
            {
                dim3 block(16, 16);
                dim3 grid((N + 15) / 16, (M + 15) / 16);
                w4a16_tiled_gemm_kernel<scalar_t><<<grid, block, 0, stream>>>(
                    flat_a.data_ptr<scalar_t>(),
                    W.data_ptr<uint8_t>(),
                    scale.data_ptr<float>(),
                    out_flat.data_ptr<scalar_t>(),
                    M,
                    N,
                    K,
                    num_groups,
                    static_cast<int>(group_size));
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });

    a_sizes.back() = N;
    return out_flat.view(a_sizes);
}

}
