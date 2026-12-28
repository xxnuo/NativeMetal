// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#if defined(__APPLE__)
#import <Metal/Metal.h>
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#else
#include <mutex>
#endif

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <string_view>

#if defined(__APPLE__)
// WindowServer can request BGRA10_XR even when extended XR formats are
// not advertised. FP16 is a private rendering convention, not the memory
// representation of a generic XR10 texture or an Apple compression codec.
namespace nm_v2_xr10 {

constexpr bool windowServer(const char *program) {
#if TARGET_OS_OSX
    return program && std::string_view(program) == "WindowServer";
#else
    (void)program;
    return false;
#endif
}

inline bool currentProcess() {
    static const bool enabled = windowServer(getprogname());
    return enabled;
}

constexpr bool usesFP16(MTLPixelFormat format, bool compositor = currentProcess()) {
    return compositor && format == MTLPixelFormatBGRA10_XR;
}

constexpr bool private2D(MTLStorageMode storage, MTLTextureType type) {
    return storage == MTLStorageModePrivate && type == MTLTextureType2D;
}

// A display driver may opt in to the same private representation for an
// exact scanout layout. Never infer it from the FourCC or row pitch alone.
using PanelLayout = bool (*)(uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

constexpr bool scanout(PanelLayout accepts, uint32_t fourCC, uint64_t planes, uint64_t plane,
                       uint64_t width, uint64_t height, uint64_t planeHeight, uint64_t offset,
                       uint64_t pitch, uint64_t allocation, uint64_t available) {
    if (!accepts || planes != 1 || plane != 0 || offset != 0 || !width || !height || !pitch ||
        planeHeight != height || pitch / 8 < width || allocation / pitch < height ||
        available < (height - 1) * pitch + width * 8) return false;
    return accepts(fourCC, 1, width, height, offset, pitch, allocation);
}

} // namespace nm_v2_xr10
#endif // __APPLE__

// ============================================================================
// Extended-range XR10 (552..555) bit-exact 0-ULP FP16 conversion LUTs & helpers
// ============================================================================
// Apple Metal Spec Section 7.7 definitions:
//   - BGR10_XR      (554) / BGR10_XR_sRGB  (555) -> FourCC 'w30r', 32-bit LE uint32:
//       B10 = [9:0], G10 = [19:10], R10 = [29:20], top2 = 3 (alpha implicitly 1.0)
//   - BGRA10_XR     (552) / BGRA10_XR_sRGB (553) -> FourCC 'w40a', 64-bit LE uint16[4]:
//       [B10<<6, G10<<6, R10<<6, A10<<6] (10 bits in MSBs [15:6], LSBs [5:0] = 0)
//   - Linear mapping: float = (raw10 - 384.0f) / 510.0f  (range [-0.752941, +1.25098])
//   - _sRGB variants: odd-symmetric extended sRGB EOTF/OETF on RGB; Alpha stays linear.
static constexpr uint16_t kNnvMtlFmtBGRA10_XR      = 552U;
static constexpr uint16_t kNnvMtlFmtBGRA10_XR_sRGB = 553U;
static constexpr uint16_t kNnvMtlFmtBGR10_XR       = 554U;
static constexpr uint16_t kNnvMtlFmtBGR10_XR_sRGB  = 555U;

static inline bool nnv_is_xr10_mtl_format_u16(uint16_t mtlFmt) {
    return mtlFmt >= kNnvMtlFmtBGRA10_XR && mtlFmt <= kNnvMtlFmtBGR10_XR_sRGB;
}

#if defined(__APPLE__)
static inline bool nnv_is_xr10_mtl_format(MTLPixelFormat fmt) {
    const NSUInteger v = static_cast<NSUInteger>(fmt);
    return v >= kNnvMtlFmtBGRA10_XR && v <= kNnvMtlFmtBGR10_XR_sRGB;
}
#endif

static inline bool nnv_xr10_is_srgb(uint16_t mtlFmt) {
    return mtlFmt == kNnvMtlFmtBGRA10_XR_sRGB || mtlFmt == kNnvMtlFmtBGR10_XR_sRGB;
}

static inline bool nnv_xr10_has_alpha(uint16_t mtlFmt) {
    return mtlFmt == kNnvMtlFmtBGRA10_XR || mtlFmt == kNnvMtlFmtBGRA10_XR_sRGB;
}

static inline uint32_t nnv_xr10_bytes_per_pixel(uint16_t mtlFmt) {
    return nnv_xr10_has_alpha(mtlFmt) ? 8U : 4U;
}

struct NnvXr10Luts {
    uint16_t xr10LinToFp16[1024];
    uint16_t xr10SrgbToFp16[1024];
    uint16_t fp16ToXr10Lin[65536];
    uint16_t fp16ToXr10Srgb[65536];
};

static inline float nnv_xr10_ext_srgb_to_linear(float c) {
    const float a = fabsf(c);
    const float lin = (a <= 0.04045f)
        ? (a / 12.92f)
        : powf((a + 0.055f) / 1.055f, 2.4f);
    return copysignf(lin, c);
}

static inline float nnv_xr10_linear_to_ext_srgb(float c) {
    const float a = fabsf(c);
    const float s = (a <= 0.0031308f)
        ? (a * 12.92f)
        : (1.055f * powf(a, 1.0f / 2.4f) - 0.055f);
    return copysignf(s, c);
}

static inline uint16_t nnv_xr10_float_to_raw10(float v) {
    if (isnan(v)) return 384U;
    const float scaled = v * 510.0f + 384.0f;
    if (scaled <= 0.0f) return 0U;
    if (scaled >= 1023.0f) return 1023U;
    return static_cast<uint16_t>(scaled + 0.5f);
}

static inline uint16_t nnv_xr10_f32_to_fp16_bits(float v) {
#if defined(__ARM_FP16_FORMAT_IEEE) || (defined(__APPLE__) && defined(__aarch64__))
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0U;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
#elif defined(__FLT16_MANT_DIG__)
    _Float16 h = static_cast<_Float16>(v);
    uint16_t bits = 0U;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t x = 0U;
    memcpy(&x, &v, sizeof(x));
    const uint32_t sign = (x >> 16U) & 0x8000U;
    const uint32_t expBits = (x >> 23U) & 0xFFU;
    uint32_t mant = x & 0x007FFFFFU;
    if (expBits == 0xFFU) {
        return static_cast<uint16_t>(sign | 0x7C00U | (mant ? (0x0200U | (mant >> 13U)) : 0U));
    }
    int32_t exp = static_cast<int32_t>(expBits) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000U;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half = 1U << (shift - 1U);
        const uint32_t roundBit = (mant >> shift) & 1U;
        return static_cast<uint16_t>(sign | ((mant + half - 1U + roundBit) >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    const uint32_t roundUp = ((mant >> 13U) & 1U) + 0x0FFFU;
    uint32_t res = (static_cast<uint32_t>(exp) << 10U) + ((mant + roundUp) >> 13U);
    return static_cast<uint16_t>(sign | res);
#endif
}

static inline float nnv_xr10_fp16_bits_to_f32(uint16_t bits) {
#if defined(__ARM_FP16_FORMAT_IEEE) || (defined(__APPLE__) && defined(__aarch64__))
    __fp16 h;
    memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
#elif defined(__FLT16_MANT_DIG__)
    _Float16 h;
    memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
#else
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16U;
    const uint32_t exp = (bits >> 10U) & 0x1FU;
    const uint32_t mant = bits & 0x03FFU;
    uint32_t out = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400U) == 0U) {
                m <<= 1U;
                --e;
            }
            m &= 0x03FFU;
            out = sign | (static_cast<uint32_t>(e + 127) << 23U) | (m << 13U);
        }
    } else if (exp == 31U) {
        out = sign | 0x7F800000U | (mant << 13U);
    } else {
        out = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

static inline void nnv_xr10_init_luts(NnvXr10Luts &luts) {
    for (uint32_t i = 0U; i < 1024U; ++i) {
        const float lin = (static_cast<float>(i) - 384.0f) / 510.0f;
        luts.xr10LinToFp16[i] = nnv_xr10_f32_to_fp16_bits(lin);
        luts.xr10SrgbToFp16[i] = nnv_xr10_f32_to_fp16_bits(nnv_xr10_ext_srgb_to_linear(lin));
    }
    for (uint32_t h = 0U; h < 65536U; ++h) {
        const float f = nnv_xr10_fp16_bits_to_f32(static_cast<uint16_t>(h));
        luts.fp16ToXr10Lin[h] = nnv_xr10_float_to_raw10(f);
        luts.fp16ToXr10Srgb[h] = isnan(f) ? 384U
            : nnv_xr10_float_to_raw10(nnv_xr10_linear_to_ext_srgb(f));
    }
}

static inline const NnvXr10Luts &nnv_xr10_luts(void) {
    static NnvXr10Luts sLuts;
#if defined(__APPLE__)
    static dispatch_once_t sOnce;
    dispatch_once(&sOnce, ^{
        nnv_xr10_init_luts(sLuts);
    });
#else
    static std::once_flag sOnce;
    std::call_once(sOnce, []() {
        nnv_xr10_init_luts(sLuts);
    });
#endif
    return sLuts;
}

static inline void nnv_xr10_unpack_row(uint16_t *dstFp16,
                                       const uint8_t *srcXr10,
                                       size_t width,
                                       uint16_t xr10Fmt) {
    const NnvXr10Luts &luts = nnv_xr10_luts();
    const uint16_t *rgbLut = nnv_xr10_is_srgb(xr10Fmt) ? luts.xr10SrgbToFp16 : luts.xr10LinToFp16;
    if (nnv_xr10_has_alpha(xr10Fmt)) {
        const uint16_t *aLut = luts.xr10LinToFp16;
        for (size_t x = 0; x < width; ++x) {
            uint16_t s[4];
            memcpy(s, srcXr10 + x * 8U, sizeof(s));
            dstFp16[x * 4U + 0U] = rgbLut[s[2] >> 6U];
            dstFp16[x * 4U + 1U] = rgbLut[s[1] >> 6U];
            dstFp16[x * 4U + 2U] = rgbLut[s[0] >> 6U];
            dstFp16[x * 4U + 3U] = aLut[s[3] >> 6U];
        }
    } else {
        for (size_t x = 0; x < width; ++x) {
            uint32_t px = 0U;
            memcpy(&px, srcXr10 + x * 4U, sizeof(px));
            dstFp16[x * 4U + 0U] = rgbLut[(px >> 20U) & 0x3FFU];
            dstFp16[x * 4U + 1U] = rgbLut[(px >> 10U) & 0x3FFU];
            dstFp16[x * 4U + 2U] = rgbLut[px & 0x3FFU];
            dstFp16[x * 4U + 3U] = 0x3C00U; // 1.0h
        }
    }
}

static inline void nnv_xr10_pack_row(uint8_t *dstXr10,
                                     const uint16_t *srcFp16,
                                     size_t width,
                                     uint16_t xr10Fmt) {
    const NnvXr10Luts &luts = nnv_xr10_luts();
    const uint16_t *rgbLut = nnv_xr10_is_srgb(xr10Fmt) ? luts.fp16ToXr10Srgb : luts.fp16ToXr10Lin;
    if (nnv_xr10_has_alpha(xr10Fmt)) {
        const uint16_t *aLut = luts.fp16ToXr10Lin;
        for (size_t x = 0; x < width; ++x) {
            const uint16_t r = rgbLut[srcFp16[x * 4U + 0U]];
            const uint16_t g = rgbLut[srcFp16[x * 4U + 1U]];
            const uint16_t b = rgbLut[srcFp16[x * 4U + 2U]];
            const uint16_t a = aLut[srcFp16[x * 4U + 3U]];
            const uint16_t out[4] = {
                static_cast<uint16_t>(b << 6U),
                static_cast<uint16_t>(g << 6U),
                static_cast<uint16_t>(r << 6U),
                static_cast<uint16_t>(a << 6U),
            };
            memcpy(dstXr10 + x * 8U, out, sizeof(out));
        }
    } else {
        for (size_t x = 0; x < width; ++x) {
            const uint32_t r = rgbLut[srcFp16[x * 4U + 0U]];
            const uint32_t g = rgbLut[srcFp16[x * 4U + 1U]];
            const uint32_t b = rgbLut[srcFp16[x * 4U + 2U]];
            const uint32_t px = 0xC0000000U | (r << 20U) | (g << 10U) | b;
            memcpy(dstXr10 + x * 4U, &px, sizeof(px));
        }
    }
}

static inline void nnv_xr10_upload_plane(uint8_t *dstFp16,
                                         size_t dstBpr,
                                         size_t width,
                                         size_t height,
                                         const uint8_t *srcXr10,
                                         size_t srcBpr,
                                         uint16_t xr10Fmt) {
    if (!dstFp16 || !srcXr10 || width == 0 || height == 0) return;
    const size_t dstRowBytes = width * 8U;
    for (size_t y = 0; y < height; ++y) {
        uint8_t *dstRow = dstFp16 + y * dstBpr;
        nnv_xr10_unpack_row(reinterpret_cast<uint16_t *>(dstRow), srcXr10 + y * srcBpr, width, xr10Fmt);
        if (dstBpr > dstRowBytes) {
            memset(dstRow + dstRowBytes, 0, dstBpr - dstRowBytes);
        }
    }
}

static inline void nnv_xr10_writeback_plane(uint8_t *dstXr10,
                                            size_t dstBpr,
                                            size_t width,
                                            size_t height,
                                            const uint8_t *srcFp16,
                                            size_t srcBpr,
                                            uint16_t xr10Fmt) {
    if (!dstXr10 || !srcFp16 || width == 0 || height == 0) return;
    for (size_t y = 0; y < height; ++y) {
        nnv_xr10_pack_row(dstXr10 + y * dstBpr,
                          reinterpret_cast<const uint16_t *>(srcFp16 + y * srcBpr),
                          width,
                          xr10Fmt);
    }
}
