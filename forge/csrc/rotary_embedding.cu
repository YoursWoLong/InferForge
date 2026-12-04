#include "dtype_utils.cuh"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace forge {
namespace {

template <typename T>
__global__ void rotary_embedding_kernel(
    const int64_t* __restrict__ positions,
    T* __restrict__ query,
    T* __restrict__ key,
    const float* __restrict__ cos_sin_cache,
    int num_heads_q,
    int num_heads_k,
    int head_size,
    int rot_dim,
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t k_stride_t,
    int64_t k_stride_h)
{
    const int token = blockIdx.x;
    const int head = blockIdx.y;
    const int half = rot_dim / 2;
    const float* cache = cos_sin_cache + positions[token] * rot_dim;

    T* values;
    if (head < num_heads_q)
    {
        values = query + token * q_stride_t + head * q_stride_h;
    }
    else
    {
        const int kv_head = head - num_heads_q;
        if (kv_head >= num_heads_k)
        {
            return;
        }
        values = key + token * k_stride_t + kv_head * k_stride_h;
    }

    for (int i = threadIdx.x; i < half; i += blockDim.x)
    {
        const float cos_v = cache[i];
        const float sin_v = cache[i + half];
        const float x = to_float(values[i]);
        const float y = to_float(values[i + half]);
        values[i] = from_float<T>(x * cos_v - y * sin_v);
        values[i + half] = from_float<T>(y * cos_v + x * sin_v);
    }
}

}

void rotary_embedding(
    torch::Tensor positions,
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor cos_sin_cache,
    bool is_neox)
{
    TORCH_CHECK(is_neox, "forge only implements neox-style RoPE");
    TORCH_CHECK(positions.is_cuda() && query.is_cuda() && key.is_cuda(), "need CUDA");
    TORCH_CHECK(query.stride(-1) == 1 && key.stride(-1) == 1, "last dim must be dense");
    positions = positions.contiguous();
    cos_sin_cache = cos_sin_cache.contiguous();

    const int num_tokens = positions.size(0);
    const int num_heads_q = query.size(1);
    const int num_heads_k = key.size(1);
    const int head_size = query.size(2);
    const int rot_dim = cos_sin_cache.size(1);
    TORCH_CHECK(rot_dim <= head_size, "rotary dim larger than head size");
    const int threads = min(128, rot_dim / 2);
    dim3 grid(num_tokens, num_heads_q + num_heads_k);
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, query.scalar_type(), "rotary",
        [&]
        {
            rotary_embedding_kernel<scalar_t><<<grid, threads, 0, stream>>>(
                positions.data_ptr<int64_t>(),
                query.data_ptr<scalar_t>(),
                key.data_ptr<scalar_t>(),
                cos_sin_cache.data_ptr<float>(),
                num_heads_q,
                num_heads_k,
                head_size,
                rot_dim,
                query.stride(0),
                query.stride(1),
                key.stride(0),
                key.stride(1));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
}

}
