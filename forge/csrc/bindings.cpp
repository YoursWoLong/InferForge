#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "forge CUDA ops";

    m.def("rms_norm", &forge::rms_norm, "RMSNorm");
    m.def("add_rms_norm", &forge::add_rms_norm, "Residual add + RMSNorm");
    m.def("silu_and_mul", &forge::silu_and_mul, "SiLU(gate) * up");
    m.def("rotary_embedding", &forge::rotary_embedding, "Apply RoPE in-place");
    m.def("reshape_and_cache", &forge::reshape_and_cache, "Write KV into paged cache");
    m.def("paged_attention", &forge::paged_attention, "PagedAttention decode/prefill");
    m.def("w8a16_gemm", &forge::w8a16_gemm, "W8A16 weight-only GEMM");
    m.def("w8a8_gemm", &forge::w8a8_gemm, "Dynamic W8A8 GEMM with DP4A");
    m.def("w4a16_gemm", &forge::w4a16_gemm, "W4A16 weight-only GEMM (packed int4)");
}
