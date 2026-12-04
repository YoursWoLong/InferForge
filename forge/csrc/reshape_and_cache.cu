#include "dtype_utils.cuh"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>

namespace forge {
namespace {

template <typename T>
__global__ void reshape_and_cache_kernel(
    const T* __restrict__ key,
    const T* __restrict__ value,
    T* __restrict__ key_cache,
    T* __restrict__ value_cache,
    const int32_t* __restrict__ slot_mapping,
    int num_kv_heads,
    int head_size,
    int block_size)
{
    int token = blockIdx.x;
    int slot = slot_mapping[token];
    if (slot < 0)
    {
        return;
    }
    int block_id = slot / block_size;
    int block_off = slot % block_size;
    int elems = num_kv_heads * head_size;

    const T* k_src = key + token * elems;
    const T* v_src = value + token * elems;
    T* k_dst = key_cache + ((block_id * block_size + block_off) * elems);
    T* v_dst = value_cache + ((block_id * block_size + block_off) * elems);

    for (int i = threadIdx.x; i < elems; i += blockDim.x)
    {
        k_dst[i] = k_src[i];
        v_dst[i] = v_src[i];
    }
}

}

void reshape_and_cache(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor slot_mapping)
{
    TORCH_CHECK(key.is_cuda(), "reshape_and_cache expects CUDA");
    key = key.contiguous();
    value = value.contiguous();
    slot_mapping = slot_mapping.contiguous();

    int num_tokens = key.size(0);
    int num_kv_heads = key.size(1);
    int head_size = key.size(2);
    int block_size = key_cache.size(1);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, key.scalar_type(), "reshape_and_cache",
        [&]
        {
            reshape_and_cache_kernel<scalar_t>
                <<<num_tokens, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
                    key.data_ptr<scalar_t>(),
                    value.data_ptr<scalar_t>(),
                    key_cache.data_ptr<scalar_t>(),
                    value_cache.data_ptr<scalar_t>(),
                    slot_mapping.data_ptr<int32_t>(),
                    num_kv_heads,
                    head_size,
                    block_size);
        });
}

}
