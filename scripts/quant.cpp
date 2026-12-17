// MXFP4 to standard GGML Q2_0 with signed scale search. Compile on x86 with F16C.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

static constexpr float fp4[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};

static inline float code(float x, float inv) {
    return std::max(-1.f, std::min(2.f, std::nearbyint(x*inv)));
}

static inline void block(const uint8_t* src, const float* w, uint8_t* dst) {
    float x[64];
    for (int h = 0; h < 2; ++h, src += 17) {
        const float scale = std::ldexp(1.f, int(src[0])-128);
        for (int j = 0; j < 16; ++j) {
            x[32*h+j] = fp4[src[1+j] & 15] * scale;
            x[32*h+16+j] = fp4[src[1+j] >> 4] * scale;
        }
    }
    float ss = 0.f;
    for (float v : x) ss += v*v;
    const float rms = std::sqrt(ss / 64.f);
    float best = 0.f, gain = 0.f;
    for (float a : {1.0f, -1.0f, 1.7f, -1.7f}) {
        float d = a*rms;
        for (int step = 0; step < 3 && std::abs(d) > 1e-15f; ++step) {
            float dot = 0.f, norm = 0.f;
            const float inv = 1.f/d;
            #pragma omp simd reduction(+:dot,norm)
            for (int i = 0; i < 64; ++i) {
                const float q = code(x[i], inv);
                dot += w[i]*q*x[i];
                norm += w[i]*q*q;
            }
            if (norm <= 0.f) break;
            d = dot/norm;
            if (dot*d > gain) { gain = dot*d; best = d; }
        }
    }
    const uint16_t bits = _cvtss_sh(best, 0);
    std::memcpy(dst, &bits, 2);
    const float rounded = _cvtsh_ss(bits);
    const float inv = rounded != 0.f ? 1.f/rounded : 0.f;
    for (int i = 0; i < 16; ++i) {
        int v = 0;
        for (int j = 0; j < 4; ++j) v |= (int(code(x[4*i+j], inv))+1) << (2*j);
        dst[i+2] = uint8_t(v);
    }
}

extern "C" void quant(const uint8_t* src, const float* weights, uint8_t* out,
                      int experts, int rows, int cols) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < experts*rows; ++i) {
        for (int j = 0; j < cols; j += 64) {
            const int64_t b = (int64_t(i)*cols + j) / 64;
            block(src + 34*b, weights + (i/rows)*cols + j, out + 18*b);
        }
    }
}
