// Exercise the exact two routed matrix layouts through dynamically loaded GGML CUDA.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

static bool test(ggml_backend_t device, int experts, int cols, int rows, int channels) {
    auto * ctx = ggml_init({ggml_graph_overhead() + 16 * ggml_tensor_overhead(), nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_0, cols, rows, experts);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, channels, 1);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 10, 1);
    auto * y = ggml_mul_mat_id(ctx, w, x, ids);
    if (!ggml_backend_supports_op(device, y)) throw std::runtime_error("unsupported routed op");
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, device);
    if (!buf) throw std::runtime_error("allocation failed");

    std::vector<uint8_t> raw(ggml_nbytes(w));
    std::vector<float> in(cols * channels), got(rows * 10);
    std::mt19937 gen(3060);
    for (size_t off = 0; off < raw.size(); off += 18) {
        auto scale = ggml_fp32_to_fp16((gen() & 1) ? 0.015625f : -0.015625f);
        std::memcpy(raw.data() + off, &scale, 2);
        for (int j = 2; j < 18; ++j) raw[off+j] = uint8_t(gen());
    }
    for (auto & v : in) v = (gen() & 1) ? 1.f : -1.f;
    int32_t pick[10];
    for (int i = 0; i < 10; ++i) pick[i] = (i*17 + 5) % experts;
    ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, pick, 0, sizeof(pick));
    auto compute = [&] {
        if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("GPU computation failed");
    };
    for (int i = 0; i < 5; ++i) compute();
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) compute();
    ggml_backend_synchronize(device);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-begin).count()/100;
    ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));

    double sq = 0, signal = 0;
    for (int e = 0; e < 10; ++e) {
        for (int row = 0; row < rows; ++row) {
            float want = 0;
            auto * p = raw.data() + size_t(pick[e]*rows+row)*(cols/64)*18;
            for (int col = 0; col < cols; col += 64, p += 18) {
                ggml_fp16_t scale;
                std::memcpy(&scale, p, 2);
                float s = ggml_fp16_to_fp32(scale);
                for (int j = 0; j < 64; ++j) {
                    int q = ((p[2+j/4] >> (2*(j%4))) & 3) - 1;
                    want += s*q*in[(e%channels)*cols+col+j];
                }
            }
            double diff = want - got[e*rows+row];
            sq += diff*diff;
            signal += want*want;
        }
    }
    double rel = std::sqrt(sq/signal);
    std::printf("{\"experts\":%d,\"cols\":%d,\"rows\":%d,\"mean_us\":%.3f,\"relative_l2\":%.9g}\n",
                experts, cols, rows, us, rel);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return std::isfinite(rel) && rel < 0.005;
}

int main() {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) return 2;
    std::fprintf(stderr, "Device: %s\n", ggml_backend_name(backend));
    bool ok = true;
    for (int experts : {112,224}) {
        ok &= test(backend, experts, 768, 4096, 1);
        ok &= test(backend, experts, 4096, 768, 10);
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
