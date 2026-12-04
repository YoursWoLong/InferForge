#pragma once

#include <torch/extension.h>

namespace forge {

torch::Tensor rms_norm(torch::Tensor x, torch::Tensor weight, double eps);

std::tuple<torch::Tensor, torch::Tensor> add_rms_norm(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps);

torch::Tensor silu_and_mul(torch::Tensor x);

void rotary_embedding(
    torch::Tensor positions,
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor cos_sin_cache,
    bool is_neox);

void reshape_and_cache(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor slot_mapping);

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
    torch::Tensor partial_l);

torch::Tensor w8a16_gemm(torch::Tensor A, torch::Tensor W, torch::Tensor scale);
torch::Tensor w8a8_gemm(torch::Tensor A, torch::Tensor W, torch::Tensor weight_scale);
torch::Tensor w4a16_gemm(
    torch::Tensor A,
    torch::Tensor W,
    torch::Tensor scale,
    int64_t group_size);

}
