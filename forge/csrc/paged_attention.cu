#include "dtype_utils.cuh"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace forge {
namespace {

constexpr int kContextChunk = 128;
constexpr int kMaxHeadSize = 256;
constexpr int kValuesPerLane = kMaxHeadSize / 32;

template <typename T>
__global__ void paged_attention_partial_kernel(
    const T* __restrict__ query,
    const T* __restrict__ key_cache,
    const T* __restrict__ value_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_size,
    int block_size,
    int max_num_blocks,
    int num_chunks,
    int chunk_stride,
    float scale)
{
    const int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int total_warps = num_seqs * num_heads * num_chunks;
    if (warp >= total_warps)
    {
        return;
    }

    const int chunk = warp % num_chunks;
    const int head = (warp / num_chunks) % num_heads;
    const int seq = warp / (num_chunks * num_heads);
    const int kv_head = head / (num_heads / num_kv_heads);
    const int context_len = context_lens[seq];
    const int chunk_begin = chunk * kContextChunk;
    const int chunk_end = min(context_len, chunk_begin + kContextChunk);
    // chunk_stride 是缓冲实际分配的 chunk 数，可能大于本次需要写入的 num_chunks，
    // 复用同一块缓冲时索引必须按 stride 走，否则会写到别的序列上。
    const int partial_index = (seq * num_heads + head) * chunk_stride + chunk;

    float q[kValuesPerLane];
    float acc[kValuesPerLane];
    int count = 0;
    for (int d = lane; d < head_size; d += 32)
    {
        q[count] = to_float(query[(seq * num_heads + head) * head_size + d]);
        acc[count] = 0.f;
        ++count;
    }

    if (chunk_begin < context_len)
    {
        float running_max = -INFINITY;
        float running_sum = 0.f;
        for (int t = chunk_begin; t < chunk_end; ++t)
        {
            const int physical = block_tables[seq * max_num_blocks + t / block_size];
            const int64_t cache_offset =
                ((static_cast<int64_t>(physical) * block_size + t % block_size) *
                     num_kv_heads +
                 kv_head) *
                head_size;
            const T* k = key_cache + cache_offset;
            const T* v = value_cache + cache_offset;

            float dot = 0.f;
            count = 0;
            for (int d = lane; d < head_size; d += 32)
            {
                dot += q[count] * to_float(k[d]);
                ++count;
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2)
            {
                dot += __shfl_xor_sync(0xffffffff, dot, offset);
            }

            const float score = dot * scale;
            const float new_max = fmaxf(running_max, score);
            const float correction = expf(running_max - new_max);
            const float weight = expf(score - new_max);
            running_sum = running_sum * correction + weight;
            count = 0;
            for (int d = lane; d < head_size; d += 32)
            {
                acc[count] = acc[count] * correction + weight * to_float(v[d]);
                ++count;
            }
            running_max = new_max;
        }

        if (lane == 0)
        {
            partial_m[partial_index] = running_max;
            partial_l[partial_index] = running_sum;
        }
        float* out = partial_out + static_cast<int64_t>(partial_index) * head_size;
        count = 0;
        for (int d = lane; d < head_size; d += 32)
        {
            out[d] = acc[count];
            ++count;
        }
    }
}

template <typename T>
__global__ void paged_attention_reduce_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const int32_t* __restrict__ context_lens,
    T* __restrict__ out,
    int num_heads,
    int head_size,
    int num_chunks,
    int chunk_stride)
{
    const int seq_head = blockIdx.x;
    const int seq = seq_head / num_heads;
    const int head = seq_head % num_heads;
    const int context_len = context_lens[seq];
    const int valid_chunks = (context_len + kContextChunk - 1) / kContextChunk;
    const int base = seq_head * chunk_stride;

    for (int d = threadIdx.x; d < head_size; d += blockDim.x)
    {
        if (valid_chunks == 0)
        {
            out[seq_head * head_size + d] = from_float<T>(0.f);
            continue;
        }

        float global_max = -INFINITY;
        for (int c = 0; c < valid_chunks; ++c)
        {
            global_max = fmaxf(global_max, partial_m[base + c]);
        }
        float denominator = 0.f;
        for (int c = 0; c < valid_chunks; ++c)
        {
            denominator += partial_l[base + c] * expf(partial_m[base + c] - global_max);
        }

        float value = 0.f;
        for (int c = 0; c < valid_chunks; ++c)
        {
            const float weight = expf(partial_m[base + c] - global_max);
            value += weight * partial_out[static_cast<int64_t>(base + c) * head_size + d];
        }
        out[seq_head * head_size + d] = from_float<T>(value / denominator);
    }
}

bool workspace_ok(
    const torch::Tensor& buffer,
    int num_seqs,
    int num_heads,
    int num_chunks,
    int head_size,
    int trailing_dims)
{
    if (buffer.numel() == 0)
        return false;
    if (!buffer.is_cuda() || !buffer.is_contiguous())
        return false;
    if (buffer.scalar_type() != torch::kFloat)
        return false;
    if (trailing_dims == 2)
    {
        return buffer.dim() == 4 && buffer.size(0) >= num_seqs &&
               buffer.size(1) >= num_heads && buffer.size(2) >= num_chunks &&
               buffer.size(3) == head_size;
    }
    return buffer.dim() == 3 && buffer.size(0) >= num_seqs &&
           buffer.size(1) >= num_heads && buffer.size(2) >= num_chunks;
}

}

torch::Tensor paged_attention(
    torch::Tensor query,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor block_tables,
    torch::Tensor context_lens,
    int block_size,
    double scale,
    int64_t max_context_len,
    torch::Tensor partial_out,
    torch::Tensor partial_m,
    torch::Tensor partial_l)
{
    TORCH_CHECK(query.is_cuda(), "paged_attention expects CUDA");
    TORCH_CHECK(query.scalar_type() == key_cache.scalar_type());
    TORCH_CHECK(key_cache.scalar_type() == value_cache.scalar_type());
    query = query.contiguous();
    block_tables = block_tables.contiguous();
    context_lens = context_lens.contiguous();

    const int num_seqs = query.size(0);
    const int num_heads = query.size(1);
    const int head_size = query.size(2);
    const int num_kv_heads = key_cache.size(2);
    const int max_num_blocks = block_tables.size(1);
    const int max_ctx = static_cast<int>(max_context_len);
    TORCH_CHECK(max_ctx > 0, "context length must be > 0");
    TORCH_CHECK(head_size > 0 && head_size <= kMaxHeadSize, "unsupported head size");
    TORCH_CHECK(num_heads % num_kv_heads == 0, "invalid GQA head counts");

    auto out = torch::empty_like(query);
    const int num_chunks = (max_ctx + kContextChunk - 1) / kContextChunk;
    auto float_options = query.options().dtype(torch::kFloat);

    // 三个缓冲必须成套复用，任何一个形状不符就整体重新分配，避免 stride 混用
    const bool reuse =
        workspace_ok(partial_out, num_seqs, num_heads, num_chunks, head_size, 2) &&
        workspace_ok(partial_m, num_seqs, num_heads, num_chunks, head_size, 1) &&
        workspace_ok(partial_l, num_seqs, num_heads, num_chunks, head_size, 1);
    if (!reuse)
    {
        partial_out = torch::empty({num_seqs, num_heads, num_chunks, head_size}, float_options);
        partial_m = torch::empty({num_seqs, num_heads, num_chunks}, float_options);
        partial_l = torch::empty({num_seqs, num_heads, num_chunks}, float_options);
    }
    const int chunk_stride = static_cast<int>(partial_out.size(2));

    const int total_warps = num_seqs * num_heads * num_chunks;
    const int threads = 128;
    const int blocks = (total_warps + threads / 32 - 1) / (threads / 32);
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, query.scalar_type(), "paged_attention",
        [&]
        {
            paged_attention_partial_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
                query.data_ptr<scalar_t>(),
                key_cache.data_ptr<scalar_t>(),
                value_cache.data_ptr<scalar_t>(),
                block_tables.data_ptr<int32_t>(),
                context_lens.data_ptr<int32_t>(),
                partial_out.data_ptr<float>(),
                partial_m.data_ptr<float>(),
                partial_l.data_ptr<float>(),
                num_seqs,
                num_heads,
                num_kv_heads,
                head_size,
                block_size,
                max_num_blocks,
                num_chunks,
                chunk_stride,
                static_cast<float>(scale));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            paged_attention_reduce_kernel<scalar_t><<<num_seqs * num_heads, 128, 0, stream>>>(
                partial_out.data_ptr<float>(),
                partial_m.data_ptr<float>(),
                partial_l.data_ptr<float>(),
                context_lens.data_ptr<int32_t>(),
                out.data_ptr<scalar_t>(),
                num_heads,
                head_size,
                num_chunks,
                chunk_stride);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    return out;
}

}
