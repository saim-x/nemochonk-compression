// Byte rearrangement only. Each 32-value GGML block begins with the E8M0 scale.
#include <cstddef>
#include <cstdint>

extern "C" void repack(const uint8_t* p, const uint8_t* s, uint8_t* dst, size_t blocks) {
    for (size_t i = 0; i < blocks; ++i, p += 16, dst += 17) {
        dst[0] = s[i];
        for (int j = 0; j < 8; ++j) {
            dst[1 + j*2] = (p[j] & 15) | (p[j+8] << 4);
            dst[2 + j*2] = (p[j] >> 4) | (p[j+8] & 240);
        }
    }
}
