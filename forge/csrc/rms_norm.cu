#include "dtype_utils.cuh"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace forge {
namespace {

template <typename T>
__global__ void rms_norm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int hidden,
    float eps)
{
    extern __shared__ float smem[];
    const int tid = threadIdx.x;
    const T* row = x + static_cast<int64_t>(blockIdx.x) * hidden;
    T* out_row = out + static_cast<int64_t>(blockIdx.x) * hidden;

    float sum_sq = 0.f;
    for (int i = tid; i < hidden; i += blockDim.x)
    {
        const float v = to_float(row[i]);
        sum_sq += v * v;
    }
    smem[tid] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
        {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    const float inv_rms = rsqrtf(smem[0] / hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x)
    {
        const float v = to_float(row[i]) * inv_rms * to_float(weight[i]);
        out_row[i] = from_float<T>(v);
    }
}

template <typename T>
__global__ void add_rms_norm_kernel(
    const T* __restrict__ x,
    const T* __restrict__ residual,
    const T* __restrict__ weight,
    T* __restrict__ out,
    T* __restrict__ summed,
    int hidden,
    float eps)
{
    extern __shared__ float smem[];
    const int tid = threadIdx.x;
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * hidden;
    float sum_sq = 0.f;
    for (int i = tid; i < hidden; i += blockDim.x)
    {
        const float v = to_float(x[offset + i]) + to_float(residual[offset + i]);
        summed[offset + i] = from_float<T>(v);
        const float rounded = to_float(summed[offset + i]);
        sum_sq += rounded * rounded;
    }
    smem[tid] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
        {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    const float inv_rms = rsqrtf(smem[0] / hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x)
    {
        const float v = to_float(summed[offset + i]);
        out[offset + i] = from_float<T>(v * inv_rms * to_float(weight[i]));
    }
}

}

torch::Tensor rms_norm(torch::Tensor x, torch::Tensor weight, double eps)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "rms_norm expects CUDA tensors");
    x = x.contiguous();
    weight = weight.contiguous();
    auto out = torch::empty_like(x);
    const int hidden = x.size(-1);
    const int rows = x.numel() / hidden;
    constexpr int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "rms_norm",
        [&]
        {
            rms_norm_kernel<scalar_t><<<rows, threads, threads * sizeof(float), stream>>>(
                x.data_ptr<scalar_t>(),
                weight.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(),
                hidden,
                static_cast<float>(eps));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> add_rms_norm(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps)
{
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda());
    TORCH_CHECK(x.sizes() == residual.sizes(), "residual shape mismatch");
    x = x.contiguous();
    residual = residual.contiguous();
    weight = weight.contiguous();
    auto out = torch::empty_like(x);
    auto summed = torch::empty_like(x);
    const int hidden = x.size(-1);
    const int rows = x.numel() / hidden;
    constexpr int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "add_rms_norm",
        [&]
        {
            add_rms_norm_kernel<scalar_t><<<rows, threads, threads * sizeof(float), stream>>>(
                x.data_ptr<scalar_t>(),
                residual.data_ptr<scalar_t>(),
                weight.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(),
                summed.data_ptr<scalar_t>(),
                hidden,
                static_cast<float>(eps));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    return std::make_tuple(out, summed);
}

}
