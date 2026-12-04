#include "dtype_utils.cuh"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace forge {
namespace {

template <typename T>
__global__ void w8a16_gemv_kernel(
    const T* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ scale,
    T* __restrict__ out,
    int N,
    int K)
{

    const int col = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (col >= N)
        return;

    const T* a_row = A;
    const int8_t* w_row = W + static_cast<int64_t>(col) * K;
    float sum = 0.f;
    if ((K & 7) == 0)
    {
        const int vectors = K / 8;
        const int4* a_vec = reinterpret_cast<const int4*>(a_row);
        const int2* w_vec = reinterpret_cast<const int2*>(w_row);
        for (int i = lane; i < vectors; i += 32)
        {
            const int4 a_data = __ldg(a_vec + i);
            const int2 w_data = __ldg(w_vec + i);
            const T* a_values = reinterpret_cast<const T*>(&a_data);
            const int8_t* w_values = reinterpret_cast<const int8_t*>(&w_data);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sum = fmaf(to_float(a_values[j]), static_cast<float>(w_values[j]), sum);
        }
    }
    else
    {
        for (int k = lane; k < K; k += 32)
            sum = fmaf(to_float(a_row[k]), static_cast<float>(w_row[k]), sum);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0)
        out[col] = from_float<T>(sum * scale[col]);
}

template <typename T>
__global__ void quantize_activation_kernel(
    const T* __restrict__ A,
    int8_t* __restrict__ qA,
    float* __restrict__ scales,
    int K)
{
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const T* input = A + static_cast<int64_t>(row) * K;
    int8_t* output = qA + static_cast<int64_t>(row) * K;
    float maximum = 0.f;
    for (int k = lane; k < K; k += 32)
        maximum = fmaxf(maximum, fabsf(to_float(input[k])));
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    const float scale = fmaxf(maximum, 1e-8f) / 127.f;
    if (lane == 0)
        scales[row] = scale;
    const float inv_scale = 1.f / scale;
    for (int k = lane; k < K; k += 32)
        output[k] = static_cast<int8_t>(fmaxf(-127.f, fminf(127.f,
            nearbyintf(to_float(input[k]) * inv_scale))));
}

__global__ void w8a8_gemv_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    float* __restrict__ out,
    int N,
    int K)
{
    const int col = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (col >= N)
        return;
    const int8_t* a_row = A + static_cast<int64_t>(row) * K;
    const int8_t* w_row = W + static_cast<int64_t>(col) * K;
    int sum = 0;
    for (int k = lane * 4; k < K; k += 128)
    {
        const int a4 = *reinterpret_cast<const int*>(a_row + k);
        const int w4 = *reinterpret_cast<const int*>(w_row + k);
#if __CUDA_ARCH__ >= 610
        sum = __dp4a(a4, w4, sum);
#else
        const int8_t* av = reinterpret_cast<const int8_t*>(&a4);
        const int8_t* wv = reinterpret_cast<const int8_t*>(&w4);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            sum += static_cast<int>(av[j]) * static_cast<int>(wv[j]);
#endif
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0)
        out[static_cast<int64_t>(row) * N + col] =
            static_cast<float>(sum) * a_scale[row] * w_scale[col];
}

template <typename T>
__global__ void w8a16_tiled_gemm_kernel(
    const T* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ scale,
    T* __restrict__ out,
    int M,
    int N,
    int K)
{
    constexpr int kTile = 16;
    constexpr int kTileK = 32;
    __shared__ float a_tile[kTile][kTileK];
    __shared__ float w_tile[kTile][kTileK];

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    float acc = 0.f;

    for (int k0 = 0; k0 < K; k0 += kTileK)
    {
#pragma unroll
        for (int part = 0; part < 2; ++part)
        {
            const int k_offset = threadIdx.x + part * kTile;
            const int k = k0 + k_offset;
            a_tile[threadIdx.y][k_offset] =
                row < M && k < K ? to_float(A[static_cast<int64_t>(row) * K + k]) : 0.f;
            const int w_row = blockIdx.x * kTile + threadIdx.y;
            w_tile[threadIdx.y][k_offset] =
                w_row < N && k < K
                    ? static_cast<float>(W[static_cast<int64_t>(w_row) * K + k])
                    : 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < kTileK; ++k)
        {
            acc += a_tile[threadIdx.y][k] * w_tile[threadIdx.x][k];
        }
        __syncthreads();
    }

    if (row < M && col < N)
    {
        out[static_cast<int64_t>(row) * N + col] = from_float<T>(acc * scale[col]);
    }
}

}

torch::Tensor w8a8_gemm(torch::Tensor A, torch::Tensor W, torch::Tensor weight_scale)
{
    TORCH_CHECK(A.is_cuda() && W.is_cuda() && weight_scale.is_cuda(), "w8a8_gemm needs CUDA");
    TORCH_CHECK(W.scalar_type() == at::kChar, "W must be int8");
    A = A.contiguous();
    W = W.contiguous();
    weight_scale = weight_scale.contiguous();
    const int K = A.size(-1);
    const int N = W.size(0);
    const int M = A.numel() / K;
    TORCH_CHECK(W.size(1) == K && K % 4 == 0, "W must be [N,K], K divisible by 4");

    auto qA = torch::empty({M, K}, A.options().dtype(at::kChar));
    auto a_scale = torch::empty({M}, A.options().dtype(at::kFloat));
    auto out = torch::empty({M, N}, A.options().dtype(at::kFloat));
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, A.scalar_type(), "w8a8_gemm",
        [&]
        {
            quantize_activation_kernel<scalar_t><<<M, 32, 0, stream>>>(
                A.data_ptr<scalar_t>(), qA.data_ptr<int8_t>(), a_scale.data_ptr<float>(), K);
            dim3 grid((N + 3) / 4, M);
            w8a8_gemv_kernel<<<grid, 128, 0, stream>>>(
                qA.data_ptr<int8_t>(), W.data_ptr<int8_t>(),
                a_scale.data_ptr<float>(), weight_scale.data_ptr<float>(),
                out.data_ptr<float>(), N, K);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    auto sizes = A.sizes().vec();
    sizes.back() = N;
    return out.view(sizes).to(A.scalar_type());
}

torch::Tensor w8a16_gemm(torch::Tensor A, torch::Tensor W, torch::Tensor scale)
{
    TORCH_CHECK(A.is_cuda() && W.is_cuda() && scale.is_cuda(), "w8a16_gemm needs CUDA");
    TORCH_CHECK(W.scalar_type() == at::kChar, "W must be int8");
    A = A.contiguous();
    W = W.contiguous();
    scale = scale.contiguous();

    auto a_sizes = A.sizes().vec();
    TORCH_CHECK(!a_sizes.empty(), "bad A");
    const int K = a_sizes.back();
    const int N = W.size(0);
    TORCH_CHECK(W.size(1) == K, "W shape must be [N,K]");
    TORCH_CHECK(scale.numel() == N, "scale must be [N]");
    TORCH_CHECK(scale.scalar_type() == torch::kFloat, "scale must be float32");

    const int M = A.numel() / K;
    auto flat_a = A.view({M, K});
    auto out_flat = torch::empty({M, N}, A.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, A.scalar_type(), "w8a16_gemm",
        [&]
        {
            if (M == 1)
            {
                dim3 grid((N + 3) / 4);
                w8a16_gemv_kernel<scalar_t><<<grid, 128, 0, stream>>>(
                    flat_a.data_ptr<scalar_t>(),
                    W.data_ptr<int8_t>(),
                    scale.data_ptr<float>(),
                    out_flat.data_ptr<scalar_t>(),
                    N,
                    K);
            }
            else
            {
                dim3 block(16, 16);
                dim3 grid((N + 15) / 16, (M + 15) / 16);
                w8a16_tiled_gemm_kernel<scalar_t><<<grid, block, 0, stream>>>(
                    flat_a.data_ptr<scalar_t>(),
                    W.data_ptr<int8_t>(),
                    scale.data_ptr<float>(),
                    out_flat.data_ptr<scalar_t>(),
                    M,
                    N,
                    K);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });

    a_sizes.back() = N;
    return out_flat.view(a_sizes);
}

}
