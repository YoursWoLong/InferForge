#include "dtype_utils.cuh"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>

namespace forge {
namespace {

template <typename T>
__global__ void silu_and_mul_kernel(const T* __restrict__ x, T* __restrict__ out, int d, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d)
    {
        return;
    }
    int row = idx / d;
    int col = idx % d;
    const T* row_ptr = x + row * (2 * d);
    float gate = to_float(row_ptr[col]);
    float up = to_float(row_ptr[col + d]);
    float silu = gate / (1.f + expf(-gate));
    out[idx] = from_float<T>(silu * up);
}

}

torch::Tensor silu_and_mul(torch::Tensor x)
{
    TORCH_CHECK(x.is_cuda(), "silu_and_mul expects CUDA tensor");
    x = x.contiguous();
    auto sizes = x.sizes().vec();
    TORCH_CHECK(sizes.back() % 2 == 0, "last dim must be even");
    int d = sizes.back() / 2;
    sizes.back() = d;
    auto out = torch::empty(sizes, x.options());
    int n = out.numel() / d;
    int threads = 256;
    int blocks = (n * d + threads - 1) / threads;

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "silu_and_mul",
        [&]
        {
            silu_and_mul_kernel<scalar_t>
                <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                    x.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), d, n);
        });
    return out;
}

}
