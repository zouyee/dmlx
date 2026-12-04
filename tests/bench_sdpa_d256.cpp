// Qwen3.8 prefill attention shapes: MLX default path vs the fused kernel (force_fused).
// Build: clang++ -std=c++20 -O2 -I/opt/homebrew/include -L/opt/homebrew/lib -lmlx tests/bench_sdpa_d256.cpp
#include <chrono>
#include <cstdio>
#include <mlx/mlx.h>

namespace mx = mlx::core;

static double time_ms(const mx::array &q, const mx::array &k, const mx::array &v, bool fused) {
    const float scale = 1.0f / 16.0f;
    for (int i = 0; i < 3; ++i) mx::eval(mx::fast::scaled_dot_product_attention(q, k, v, scale, "causal", {}, {}, fused));
    const int n = 10;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) mx::eval(mx::fast::scaled_dot_product_attention(q, k, v, scale, "causal", {}, {}, fused));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n;
}

int main() {
    const int H = 24, HKV = 4, D = 256;
    for (int q_len : {1072, 2144}) {
        for (int k_len : {1072, 2144, 4288, 6432, 8576}) {
            if (k_len < q_len) continue;
            auto q = mx::astype(mx::random::normal({1, H, q_len, D}), mx::bfloat16);
            auto k = mx::astype(mx::random::normal({1, HKV, k_len, D}), mx::bfloat16);
            auto v = mx::astype(mx::random::normal({1, HKV, k_len, D}), mx::bfloat16);
            mx::eval(q, k, v);
            const double base = time_ms(q, k, v, false), fused = time_ms(q, k, v, true);
            auto a = mx::astype(mx::fast::scaled_dot_product_attention(q, k, v, 1.0f / 16.0f, "causal", {}, {}, false), mx::float32);
            auto b = mx::astype(mx::fast::scaled_dot_product_attention(q, k, v, 1.0f / 16.0f, "causal", {}, {}, true), mx::float32);
            auto rel = mx::sqrt(mx::sum(mx::square(a - b)) / mx::sum(mx::square(a)));
            mx::eval(rel);
            std::printf("q=%d k=%d default=%.2f ms fused=%.2f ms rel_diff=%.2e\n", q_len, k_len, base, fused, rel.item<float>());
        }
    }
    return 0;
}
