#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

namespace forge {

template <typename T>
__device__ inline float to_float(T v)
{
    return static_cast<float>(v);
}

template <>
__device__ inline float to_float(at::Half v)
{
    return __half2float(*reinterpret_cast<const __half*>(&v));
}

template <>
__device__ inline float to_float(at::BFloat16 v)
{
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
}

template <typename T>
__device__ inline T from_float(float v)
{
    return static_cast<T>(v);
}

template <>
__device__ inline at::Half from_float(float v)
{
    __half h = __float2half(v);
    return *reinterpret_cast<at::Half*>(&h);
}

template <>
__device__ inline at::BFloat16 from_float(float v)
{
    __nv_bfloat16 h = __float2bfloat16(v);
    return *reinterpret_cast<at::BFloat16*>(&h);
}

}
