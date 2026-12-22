// SPDX-License-Identifier: BSD-2-Clause-Patent
// macOS 27.3 arm64e NativeNvidiaMetal.bundle — Bare-Metal GA10B/GB10B Metal Runtime.
// Zero libLLVM, zero libdrm, zero libelf, zero zstd, zero Vulkan/Turnip, zero metal2vulkan.
// Release hygiene: zero @synchronized, zero C++/ObjC exceptions, zero _objc_msgSend$ stubs.

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <mach/mach.h>
#include <math.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <os/lock.h>
#include <os/log.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/nak_pipeline_cabi.h"
#include "native_nvidia_metal_ffi.h"

static constexpr uint32_t kNnvOpenTypeMetal   = 0x4E56U; // 'NV'
static constexpr uint32_t kNnvClassGpfifo     = 0xC76FU;
static constexpr uint32_t kNnvClass3d         = 0xC797U;
static constexpr uint32_t kNnvClassCompute    = 0xC7C0U;
static constexpr uint32_t kNnvClassCopy       = 0xC7B5U;
static constexpr uint32_t kNnvMemCoherent     = (1U << 0) | (1U << 5); // COHERENT | USER_VISIBLE
static constexpr uint32_t kNnvMemVolatile     = (1U << 0) | (1U << 3) | (1U << 5);
static constexpr uint32_t kNnvPageSize4k      = 4096U;
static constexpr uint32_t kNnvPageSize16k     = 16384U;

static constexpr uint32_t kNnvHwFmtBgra8      = 0xCFU; // A8R8G8B8
static constexpr uint32_t kNnvHwFmtRgba8      = 0xD5U; // A8B8G8R8
static constexpr uint32_t kNnvHwFmtRgba16f    = 0xCAU; // RF16_GF16_BF16_AF16

static os_log_t nnv_log(void) {
    static os_log_t sLog = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        sLog = os_log_create("org.unixnu.NativeNvidiaMetal", "runtime");
    });
    return sLog;
}

static inline uint64_t nnv_next_trace_id(void) {
    static std::atomic<uint64_t> sId{1};
    return sId.fetch_add(1, std::memory_order_relaxed);
}

static inline uint64_t nnv_align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline uint32_t nnv_bytes_per_pixel(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatA8Unorm:
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Unorm_sRGB:
        case MTLPixelFormatR8Snorm:
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR8Sint:
            return 1U;
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatR16Snorm:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatR16Sint:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG8Unorm_sRGB:
        case MTLPixelFormatRG8Snorm:
        case MTLPixelFormatRG8Uint:
        case MTLPixelFormatRG8Sint:
        case MTLPixelFormatB5G6R5Unorm:
        case MTLPixelFormatA1BGR5Unorm:
        case MTLPixelFormatABGR4Unorm:
        case MTLPixelFormatBGR5A1Unorm:
            return 2U;
        case MTLPixelFormatRGBA16Unorm:
        case MTLPixelFormatRGBA16Snorm:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatRGBA16Sint:
        case MTLPixelFormatRGBA16Float:
        case MTLPixelFormatRG32Uint:
        case MTLPixelFormatRG32Sint:
        case MTLPixelFormatRG32Float:
            return 8U;
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
        case MTLPixelFormatRGBA32Float:
            return 16U;
        default:
            return 4U;
    }
}

static inline uint32_t nnv_tex_fmt_code(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
            return 1U;
        case MTLPixelFormatRGBA16Float:
        case (MTLPixelFormat)552: // MTLPixelFormatBGRA10_XR
        case (MTLPixelFormat)553: // MTLPixelFormatBGRA10_XR_sRGB
            return 2U;
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Unorm_sRGB:
            return 3U;
        case MTLPixelFormatA8Unorm:
            return 4U;
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG8Unorm_sRGB:
            return 5U;
        case MTLPixelFormatBGR10A2Unorm:
        case (MTLPixelFormat)550: // MTLPixelFormatRGB10A8_2P_XR10
        case (MTLPixelFormat)551: // MTLPixelFormatRGB10A8_2P_XR10_sRGB
        case (MTLPixelFormat)554: // MTLPixelFormatBGR10_XR
        case (MTLPixelFormat)555: // MTLPixelFormatBGR10_XR_sRGB
            return 6U;
        case MTLPixelFormatRGBA32Float:
            return 7U;
        default:
            return 0U; // BGRA8Unorm
    }
}

static inline uint32_t nnv_topology_from_mtl(MTLPrimitiveType p) {
    // NV9097_BEGIN_OP_* (cl9097.h): POINTS=0, LINES=1, LINE_STRIP=3, TRIANGLES=4, TRIANGLE_STRIP=5
    switch (p) {
        case MTLPrimitiveTypePoint:         return 0U;
        case MTLPrimitiveTypeLine:          return 1U;
        case MTLPrimitiveTypeLineStrip:     return 3U;
        case MTLPrimitiveTypeTriangle:      return 4U;
        case MTLPrimitiveTypeTriangleStrip: return 5U;
        default:                            return 4U;
    }
}

static inline uint32_t nnv_blend_factor_from_mtl(MTLBlendFactor f) {
    // NVC797_SET_BLEND_*_COEFF_V_OGL_* (clc797.h)
    switch (f) {
        case MTLBlendFactorZero:                     return 0x4000U;
        case MTLBlendFactorOne:                      return 0x4001U;
        case MTLBlendFactorSourceColor:              return 0x4300U;
        case MTLBlendFactorOneMinusSourceColor:      return 0x4301U;
        case MTLBlendFactorSourceAlpha:              return 0x4302U;
        case MTLBlendFactorOneMinusSourceAlpha:      return 0x4303U;
        case MTLBlendFactorDestinationAlpha:         return 0x4304U;
        case MTLBlendFactorOneMinusDestinationAlpha: return 0x4305U;
        case MTLBlendFactorDestinationColor:         return 0x4306U;
        case MTLBlendFactorOneMinusDestinationColor: return 0x4307U;
        case MTLBlendFactorSourceAlphaSaturated:     return 0x4308U;
        case MTLBlendFactorBlendColor:               return 0xC001U;
        case MTLBlendFactorOneMinusBlendColor:       return 0xC002U;
        case MTLBlendFactorBlendAlpha:               return 0xC003U;
        case MTLBlendFactorOneMinusBlendAlpha:       return 0xC004U;
        case MTLBlendFactorSource1Color:             return 0xC900U;
        case MTLBlendFactorOneMinusSource1Color:     return 0xC901U;
        case MTLBlendFactorSource1Alpha:             return 0xC902U;
        case MTLBlendFactorOneMinusSource1Alpha:     return 0xC903U;
        default:                                     return 0x4001U;
    }
}

static inline uint32_t nnv_blend_op_from_mtl(MTLBlendOperation op) {
    switch (op) {
        case MTLBlendOperationAdd:             return 0x8006U;
        case MTLBlendOperationSubtract:        return 0x800AU;
        case MTLBlendOperationReverseSubtract: return 0x800BU;
        case MTLBlendOperationMin:             return 0x8007U;
        case MTLBlendOperationMax:             return 0x8008U;
        default:                               return 0x8006U;
    }
}

static inline uint32_t nnv_pack_vertex_attrib(MTLVertexFormat fmt, uint32_t stream, uint32_t offsetBytes) {
    // NV9097_SET_VERTEX_ATTRIBUTE_A (cl9097.h):
    //   [4:0]=stream, [6]=SOURCE(0=ACTIVE,1=INACTIVE), [20:7]=offset,
    //   [26:21]=COMPONENT_BIT_WIDTHS, [29:27]=NUMERICAL_TYPE (1=SNORM,2=UNORM,3=SINT,4=UINT,7=FLOAT),
    //   [31]=SWAP_R_AND_B.
    uint32_t sz = 0x01U; // R32_G32_B32_A32
    uint32_t ty = 0x07U; // NUM_FLOAT
    uint32_t swapRb = 0U;
    switch (fmt) {
        case MTLVertexFormatFloat:                sz = 0x12U; ty = 7U; break;
        case MTLVertexFormatFloat2:               sz = 0x04U; ty = 7U; break;
        case MTLVertexFormatFloat3:               sz = 0x02U; ty = 7U; break;
        case MTLVertexFormatFloat4:               sz = 0x01U; ty = 7U; break;
        case MTLVertexFormatHalf:                 sz = 0x1BU; ty = 7U; break;
        case MTLVertexFormatHalf2:                sz = 0x0FU; ty = 7U; break;
        case MTLVertexFormatHalf3:                sz = 0x05U; ty = 7U; break;
        case MTLVertexFormatHalf4:                sz = 0x03U; ty = 7U; break;
        case MTLVertexFormatUChar:                sz = 0x1DU; ty = 4U; break;
        case MTLVertexFormatUChar2:               sz = 0x18U; ty = 4U; break;
        case MTLVertexFormatUChar3:               sz = 0x13U; ty = 4U; break;
        case MTLVertexFormatUChar4:               sz = 0x0AU; ty = 4U; break;
        case MTLVertexFormatChar:                 sz = 0x1DU; ty = 3U; break;
        case MTLVertexFormatChar2:                sz = 0x18U; ty = 3U; break;
        case MTLVertexFormatChar3:                sz = 0x13U; ty = 3U; break;
        case MTLVertexFormatChar4:                sz = 0x0AU; ty = 3U; break;
        case MTLVertexFormatUCharNormalized:      sz = 0x1DU; ty = 2U; break;
        case MTLVertexFormatUChar2Normalized:     sz = 0x18U; ty = 2U; break;
        case MTLVertexFormatUChar3Normalized:     sz = 0x13U; ty = 2U; break;
        case MTLVertexFormatUChar4Normalized:     sz = 0x0AU; ty = 2U; break;
        case MTLVertexFormatUChar4Normalized_BGRA: sz = 0x0AU; ty = 2U; swapRb = (1U << 31U); break;
        case MTLVertexFormatCharNormalized:       sz = 0x1DU; ty = 1U; break;
        case MTLVertexFormatChar2Normalized:      sz = 0x18U; ty = 1U; break;
        case MTLVertexFormatChar3Normalized:      sz = 0x13U; ty = 1U; break;
        case MTLVertexFormatChar4Normalized:      sz = 0x0AU; ty = 1U; break;
        case MTLVertexFormatUShort:               sz = 0x1BU; ty = 4U; break;
        case MTLVertexFormatUShort2:              sz = 0x0FU; ty = 4U; break;
        case MTLVertexFormatUShort3:              sz = 0x05U; ty = 4U; break;
        case MTLVertexFormatUShort4:              sz = 0x03U; ty = 4U; break;
        case MTLVertexFormatShort:                sz = 0x1BU; ty = 3U; break;
        case MTLVertexFormatShort2:               sz = 0x0FU; ty = 3U; break;
        case MTLVertexFormatShort3:               sz = 0x05U; ty = 3U; break;
        case MTLVertexFormatShort4:               sz = 0x03U; ty = 3U; break;
        case MTLVertexFormatUShortNormalized:     sz = 0x1BU; ty = 2U; break;
        case MTLVertexFormatUShort2Normalized:    sz = 0x0FU; ty = 2U; break;
        case MTLVertexFormatUShort3Normalized:    sz = 0x05U; ty = 2U; break;
        case MTLVertexFormatUShort4Normalized:    sz = 0x03U; ty = 2U; break;
        case MTLVertexFormatShortNormalized:      sz = 0x1BU; ty = 1U; break;
        case MTLVertexFormatShort2Normalized:     sz = 0x0FU; ty = 1U; break;
        case MTLVertexFormatShort3Normalized:     sz = 0x05U; ty = 1U; break;
        case MTLVertexFormatShort4Normalized:     sz = 0x03U; ty = 1U; break;
        case MTLVertexFormatUInt:                 sz = 0x12U; ty = 4U; break;
        case MTLVertexFormatUInt2:                sz = 0x04U; ty = 4U; break;
        case MTLVertexFormatUInt3:                sz = 0x02U; ty = 4U; break;
        case MTLVertexFormatUInt4:                sz = 0x01U; ty = 4U; break;
        case MTLVertexFormatInt:                  sz = 0x12U; ty = 3U; break;
        case MTLVertexFormatInt2:                 sz = 0x04U; ty = 3U; break;
        case MTLVertexFormatInt3:                 sz = 0x02U; ty = 3U; break;
        case MTLVertexFormatInt4:                 sz = 0x01U; ty = 3U; break;
        default:                                  sz = 0x01U; ty = 7U; break;
    }
    return (stream & 0x1FU) | ((offsetBytes & 0x3FFFU) << 7U) | ((sz & 0x3FU) << 21U) | ((ty & 0x7U) << 27U) | swapRb;
}

static inline uint8_t nnv_clamp_u8(double v) {
    if (v <= 0.0) return 0U;
    if (v >= 1.0) return 255U;
    return static_cast<uint8_t>(v * 255.0 + 0.5);
}

static inline double nnv_linear_to_srgb(double c) {
    if (c <= 0.0) return 0.0;
    if (c >= 1.0) return 1.0;
    if (c <= 0.0031308) return c * 12.92;
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

static inline uint32_t nnv_clamp_u10(double v) {
    if (v <= 0.0) return 0U;
    if (v >= 1.0) return 1023U;
    return static_cast<uint32_t>(v * 1023.0 + 0.5);
}

static inline uint32_t nnv_clamp_u2(double v) {
    if (v <= 0.0) return 0U;
    if (v >= 1.0) return 3U;
    return static_cast<uint32_t>(v * 3.0 + 0.5);
}

static inline uint16_t nnv_f32_to_f16(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000U;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1U << (shift - 1U))) >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U | (mant ? 0x0200U : 0U));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x0FFFU) >> 13));
}

static inline bool nnv_pack_clear_pixel(
    MTLPixelFormat fmt,
    MTLClearColor cc,
    uint32_t *outBpp,
    uint32_t *outConstA,
    uint32_t *outConstB) {
    if (!outBpp || !outConstA || !outConstB) return false;
    *outConstA = 0U;
    *outConstB = 0U;
    switch (fmt) {
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB: {
            bool srgb = (fmt == MTLPixelFormatBGRA8Unorm_sRGB);
            uint32_t b = nnv_clamp_u8(srgb ? nnv_linear_to_srgb(cc.blue) : cc.blue);
            uint32_t g = nnv_clamp_u8(srgb ? nnv_linear_to_srgb(cc.green) : cc.green);
            uint32_t r = nnv_clamp_u8(srgb ? nnv_linear_to_srgb(cc.red) : cc.red);
            uint32_t a = nnv_clamp_u8(cc.alpha);
            *outBpp = 4U;
            *outConstA = b | (g << 8) | (r << 16) | (a << 24);
            return true;
        }
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB: {
            bool srgb = (fmt == MTLPixelFormatRGBA8Unorm_sRGB);
            uint32_t r = nnv_clamp_u8(srgb ? nnv_linear_to_srgb(cc.red) : cc.red);
            uint32_t g = nnv_clamp_u8(srgb ? nnv_linear_to_srgb(cc.green) : cc.green);
            uint32_t b = nnv_clamp_u8(srgb ? nnv_linear_to_srgb(cc.blue) : cc.blue);
            uint32_t a = nnv_clamp_u8(cc.alpha);
            *outBpp = 4U;
            *outConstA = r | (g << 8) | (b << 16) | (a << 24);
            return true;
        }
        case MTLPixelFormatBGR10A2Unorm:
        case (MTLPixelFormat)550: // MTLPixelFormatBGR10A2Unorm_sRGB / 'b3a8'
        case (MTLPixelFormat)551:
        case (MTLPixelFormat)554:
        case (MTLPixelFormat)555: {
            bool srgb = (fmt == (MTLPixelFormat)550 || fmt == (MTLPixelFormat)551);
            uint32_t b = nnv_clamp_u10(srgb ? nnv_linear_to_srgb(cc.blue) : cc.blue);
            uint32_t g = nnv_clamp_u10(srgb ? nnv_linear_to_srgb(cc.green) : cc.green);
            uint32_t r = nnv_clamp_u10(srgb ? nnv_linear_to_srgb(cc.red) : cc.red);
            uint32_t a = nnv_clamp_u2(cc.alpha);
            *outBpp = 4U;
            *outConstA = b | (g << 10) | (r << 20) | (a << 30);
            return true;
        }
        case MTLPixelFormatRGB10A2Unorm: {
            uint32_t r = nnv_clamp_u10(cc.red);
            uint32_t g = nnv_clamp_u10(cc.green);
            uint32_t b = nnv_clamp_u10(cc.blue);
            uint32_t a = nnv_clamp_u2(cc.alpha);
            *outBpp = 4U;
            *outConstA = r | (g << 10) | (b << 20) | (a << 30);
            return true;
        }
        case MTLPixelFormatRGBA16Float:
        case (MTLPixelFormat)552:
        case (MTLPixelFormat)553: {
            uint16_t hr = nnv_f32_to_f16(static_cast<float>(cc.red));
            uint16_t hg = nnv_f32_to_f16(static_cast<float>(cc.green));
            uint16_t hb = nnv_f32_to_f16(static_cast<float>(cc.blue));
            uint16_t ha = nnv_f32_to_f16(static_cast<float>(cc.alpha));
            *outBpp = 8U;
            *outConstA = static_cast<uint32_t>(hr) | (static_cast<uint32_t>(hg) << 16);
            *outConstB = static_cast<uint32_t>(hb) | (static_cast<uint32_t>(ha) << 16);
            return true;
        }
        case MTLPixelFormatRG16Float: {
            uint16_t hr = nnv_f32_to_f16(static_cast<float>(cc.red));
            uint16_t hg = nnv_f32_to_f16(static_cast<float>(cc.green));
            *outBpp = 4U;
            *outConstA = static_cast<uint32_t>(hr) | (static_cast<uint32_t>(hg) << 16);
            return true;
        }
        case MTLPixelFormatRG16Unorm: {
            uint32_t r = static_cast<uint32_t>(std::max(0.0, std::min(1.0, cc.red)) * 65535.0 + 0.5);
            uint32_t g = static_cast<uint32_t>(std::max(0.0, std::min(1.0, cc.green)) * 65535.0 + 0.5);
            *outBpp = 4U;
            *outConstA = r | (g << 16);
            return true;
        }
        case MTLPixelFormatR16Float: {
            *outBpp = 2U;
            *outConstA = nnv_f32_to_f16(static_cast<float>(cc.red));
            return true;
        }
        case MTLPixelFormatR16Unorm: {
            *outBpp = 2U;
            *outConstA = static_cast<uint32_t>(std::max(0.0, std::min(1.0, cc.red)) * 65535.0 + 0.5);
            return true;
        }
        case MTLPixelFormatR32Float: {
            float rf = static_cast<float>(cc.red);
            uint32_t bits = 0;
            memcpy(&bits, &rf, 4);
            *outBpp = 4U;
            *outConstA = bits;
            return true;
        }
        case MTLPixelFormatR32Uint: {
            *outBpp = 4U;
            *outConstA = static_cast<uint32_t>(std::max(0.0, cc.red));
            return true;
        }
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG8Unorm_sRGB: {
            bool srgb = (fmt == MTLPixelFormatRG8Unorm_sRGB);
            uint32_t r = nnv_clamp_u8(srgb ? nnv_linear_to_srgb(cc.red) : cc.red);
            uint32_t g = nnv_clamp_u8(srgb ? nnv_linear_to_srgb(cc.green) : cc.green);
            *outBpp = 2U;
            *outConstA = r | (g << 8);
            return true;
        }
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Unorm_sRGB: {
            bool srgb = (fmt == MTLPixelFormatR8Unorm_sRGB);
            *outBpp = 1U;
            *outConstA = nnv_clamp_u8(srgb ? nnv_linear_to_srgb(cc.red) : cc.red);
            return true;
        }
        case MTLPixelFormatA8Unorm: {
            *outBpp = 1U;
            *outConstA = nnv_clamp_u8(cc.alpha);
            return true;
        }
        default: {
            uint32_t bpp = nnv_bytes_per_pixel(fmt);
            if (bpp == 1U || bpp == 2U || bpp == 4U || bpp == 8U) {
                uint32_t b = nnv_clamp_u8(cc.blue);
                uint32_t g = nnv_clamp_u8(cc.green);
                uint32_t r = nnv_clamp_u8(cc.red);
                uint32_t a = nnv_clamp_u8(cc.alpha);
                *outBpp = bpp;
                *outConstA = (bpp == 1U) ? r : ((bpp == 2U) ? (r | (g << 8)) : (b | (g << 8) | (r << 16) | (a << 24)));
                *outConstB = 0U;
                return true;
            }
            return false;
        }
    }
}

static inline uint32_t nnv_hw_color_fmt(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
            return kNnvHwFmtRgba8;
        case MTLPixelFormatRGBA16Float:
        case (MTLPixelFormat)552:
        case (MTLPixelFormat)553:
            return kNnvHwFmtRgba16f;
        case MTLPixelFormatBGR10A2Unorm:
        case (MTLPixelFormat)550:
        case (MTLPixelFormat)551:
        case (MTLPixelFormat)554:
        case (MTLPixelFormat)555:
            return 0xDFU; // NVC797_SET_COLOR_TARGET_FORMAT_V_A2R10G10B10
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Unorm_sRGB:
        case MTLPixelFormatA8Unorm:
            return 0xF7U; // NVC797_SET_COLOR_TARGET_FORMAT_V_A8
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG8Unorm_sRGB:
            return 0x43U; // NVC797_SET_COLOR_TARGET_FORMAT_V_A8R8
        default:
            return kNnvHwFmtBgra8;
    }
}

static bool nnv_marker_present(const char *markerName) {
    Dl_info info = {};
    if (!dladdr(reinterpret_cast<const void *>(&nnv_marker_present), &info) || !info.dli_fname) {
        return false;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s", info.dli_fname);
    char *bundle = strstr(path, "/NativeNvidiaMetal.bundle/");
    if (!bundle) {
        return false;
    }
    snprintf(bundle + 1, sizeof(path) - static_cast<size_t>(bundle + 1 - path), "%s", markerName);
    return access(path, R_OK) == 0;
}

static void nnv_resolve_cache_dir(char *buf, size_t cap) {
    const char *env = getenv("NATIVE_NV_CACHE_DIR");
    if (env && env[0]) {
        snprintf(buf, cap, "%s", env);
        return;
    }
    const char *tmp = getenv("TMPDIR");
    if (tmp && tmp[0]) {
        snprintf(buf, cap, "%s/NativeNvidiaMetal.nmnak-cache", tmp);
        return;
    }
    snprintf(buf, cap, "/Library/Caches/NativeNvidiaMetal");
}

static io_connect_t nnv_open_optional_gop_connect(void) {
    // Only connect when fb-gpu=1 publishes NativeGOPPresenter; never open NativeLegacyDisplay directly.
    io_service_t svc = IOServiceGetMatchingService(
        kIOMainPortDefault, IOServiceMatching("NativeGOPPresenter"));
    if (svc == IO_OBJECT_NULL) {
        return IO_OBJECT_NULL;
    }
    io_connect_t conn = IO_OBJECT_NULL;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
    IOObjectRelease(svc);
    return (kr == KERN_SUCCESS) ? conn : IO_OBJECT_NULL;
}

// ============================================================================
// ARM64e ABI-Safe SPI Fallback Resolver (matches NativeAdrenoMetalV2 #179.4)
// ============================================================================
static uint64_t nnv_zero_stub(id, SEL) { return 0; }
static float nnv_float_zero_stub(id, SEL) { return 0.0f; }
static double nnv_double_zero_stub(id, SEL) { return 0.0; }

static os_unfair_lock gSpiLogLock = OS_UNFAIR_LOCK_INIT;
static uint32_t gSpiStubCount = 0;
static std::atomic<NnvDeviceHandle *> gActiveKlogHw{nullptr};
static std::atomic<uint32_t> gKlogCount{0};

static void nnv_klog(const char *fmt, ...) {
    char buf[240];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    os_log(nnv_log(), "NativeNvidiaMetal: %{public}s", buf);
    NnvDeviceHandle *hw = gActiveKlogHw.load(std::memory_order_acquire);
    if (hw && gKlogCount.fetch_add(1, std::memory_order_relaxed) < 200U) {
        nnv_ffi_debug_log(hw, buf);
    }
}

static void nnv_klog_raw(const char *msg) {
    if (!msg) return;
    NnvDeviceHandle *hw = gActiveKlogHw.load(std::memory_order_acquire);
    if (hw) {
        nnv_ffi_debug_log(hw, msg);
    }
}

static void nnv_uncaught_exception_handler(NSException *ex) {
    const char *nm = ex.name ? ex.name.UTF8String : "<nil>";
    const char *rs = ex.reason ? ex.reason.UTF8String : "<nil>";
    nnv_klog("NSException: %s: %.160s", nm, rs);
}

static void nnv_fmt_sym(uintptr_t addr, char *out, size_t outSz) {
    Dl_info info = {};
    uintptr_t raw = addr;
    if ((!dladdr(reinterpret_cast<void *>(addr), &info) || !info.dli_fname)) {
#if defined(__aarch64__)
        addr &= 0x00007FFFFFFFFFFFULL;
        dladdr(reinterpret_cast<void *>(addr), &info);
#endif
    }
    if (info.dli_fname) {
        const char *base = strrchr(info.dli_fname, '/');
        base = base ? base + 1 : info.dli_fname;
        uintptr_t off = info.dli_saddr
            ? (addr - reinterpret_cast<uintptr_t>(info.dli_saddr))
            : (addr - reinterpret_cast<uintptr_t>(info.dli_fbase));
        snprintf(out, outSz, "%s:%s+0x%lx", base, info.dli_sname ? info.dli_sname : "?", static_cast<unsigned long>(off));
    } else {
        snprintf(out, outSz, "0x%llx", static_cast<unsigned long long>(raw));
    }
}

static __thread const char *gTlsCompilingFn = nullptr;

static void nnv_crash_signal_handler(int sig, siginfo_t *si, void *uctx) {
    char hdr[280];
    void *faultAddr = si ? si->si_addr : nullptr;
    int code = si ? si->si_code : 0;
    const char *fn = gTlsCompilingFn ? gTlsCompilingFn : "-";
#if defined(__aarch64__) && defined(__APPLE__)
    uintptr_t pc = 0, lr = 0;
    if (uctx) {
        auto *mc = static_cast<ucontext_t *>(uctx)->uc_mcontext;
        if (mc) {
            pc = static_cast<uintptr_t>(__darwin_arm_thread_state64_get_pc(mc->__ss));
            lr = static_cast<uintptr_t>(__darwin_arm_thread_state64_get_lr(mc->__ss));
        }
    }
    char pcBuf[96], lrBuf[96];
    nnv_fmt_sym(pc, pcBuf, sizeof(pcBuf));
    nnv_fmt_sym(lr, lrBuf, sizeof(lrBuf));
    snprintf(hdr, sizeof(hdr), "CRASH sig=%d code=%d fn=%s addr=%p pc=0x%llx(%s) lr=0x%llx(%s)",
             sig, code, fn, faultAddr,
             static_cast<unsigned long long>(pc), pcBuf,
             static_cast<unsigned long long>(lr), lrBuf);
#else
    (void)uctx;
    snprintf(hdr, sizeof(hdr), "CRASH sig=%d code=%d fn=%s addr=%p", sig, code, fn, faultAddr);
#endif
    nnv_klog_raw(hdr);
    void *frames[12];
    int count = backtrace(frames, 12);
    for (int i = 0; i < count && i < 10; ++i) {
        char sym[180], line[220];
        nnv_fmt_sym(reinterpret_cast<uintptr_t>(frames[i]), sym, sizeof(sym));
        snprintf(line, sizeof(line), "  #%d %s", i, sym);
        nnv_klog_raw(line);
    }
    _exit(128 + sig);
}

static void nnv_install_crash_loggers(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSSetUncaughtExceptionHandler(nnv_uncaught_exception_handler);
        struct sigaction sa = {};
        sa.sa_sigaction = nnv_crash_signal_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
        const int sigs[] = {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP};
        for (int s : sigs) {
            sigaction(s, &sa, nullptr);
        }
    });
}

static NSData *nnv_extract_air_mtlb_data(NSData *data) {
    if (!data || data.length < 4u) return nil;
    const uint8_t *bytes = static_cast<const uint8_t *>(data.bytes);
    const size_t len = data.length;
    if (len >= 8u) {
        const uint32_t magicBe = ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
                                 ((uint32_t)bytes[2] << 8) | (uint32_t)bytes[3];
        if (magicBe == 0xcafebabeu) {
            const uint32_t nfat = ((uint32_t)bytes[4] << 24) | ((uint32_t)bytes[5] << 16) |
                                  ((uint32_t)bytes[6] << 8) | (uint32_t)bytes[7];
            if (nfat > 0u && nfat <= 64u && 8u + (size_t)nfat * 20u <= len) {
                bool found = false;
                uint64_t bestVer = 0ULL;
                size_t bestOff = 0u, bestSz = 0u;
                for (uint32_t i = 0; i < nfat; ++i) {
                    const uint8_t *arch = bytes + 8u + (size_t)i * 20u;
                    const uint32_t off = ((uint32_t)arch[8] << 24) | ((uint32_t)arch[9] << 16) |
                                         ((uint32_t)arch[10] << 8) | (uint32_t)arch[11];
                    const uint32_t sz = ((uint32_t)arch[12] << 24) | ((uint32_t)arch[13] << 16) |
                                        ((uint32_t)arch[14] << 8) | (uint32_t)arch[15];
                    if (sz < 88u || (size_t)off > len || (size_t)sz > len - (size_t)off) continue;
                    const uint8_t *s = bytes + off;
                    const uint32_t smagic = (uint32_t)s[0] | ((uint32_t)s[1] << 8) |
                                            ((uint32_t)s[2] << 16) | ((uint32_t)s[3] << 24);
                    if (smagic != 0x424c544du) continue; // "MTLB"
                    const uint16_t vmaj = (uint16_t)s[6] | ((uint16_t)s[7] << 8);
                    const uint16_t vmin = (uint16_t)s[8] | ((uint16_t)s[9] << 8);
                    const uint16_t omaj = (uint16_t)s[12] | ((uint16_t)s[13] << 8);
                    const uint16_t omin = (uint16_t)s[14] | ((uint16_t)s[15] << 8);
                    const uint64_t ver = ((uint64_t)vmaj << 48) | ((uint64_t)vmin << 32) |
                                         ((uint64_t)omaj << 16) | (uint64_t)omin;
                    if (!found || ver > bestVer) {
                        found = true;
                        bestVer = ver;
                        bestOff = off;
                        bestSz = sz;
                    }
                }
                if (found && bestSz < len) {
                    return [NSData dataWithBytes:(bytes + bestOff) length:bestSz];
                }
            }
        }
    }
    if (len >= 88u && memcmp(bytes, "MTLB", 4) != 0) {
        const size_t scanLimit = (len > 4096u) ? 4096u : (len - 88u);
        for (size_t off = 4u; off <= scanLimit; ++off) {
            if (memcmp(bytes + off, "MTLB", 4) == 0) {
                uint64_t declSz = 0;
                memcpy(&declSz, bytes + off + 16, sizeof(declSz));
                if (declSz >= 88ULL && declSz <= (uint64_t)(len - off)) {
                    return [NSData dataWithBytes:(bytes + off) length:(NSUInteger)declSz];
                }
            }
        }
    }
    return data;
}

static const char *nnv_proto_encoding_in(Protocol *proto, SEL selector, unsigned depth) {
    if (!proto || depth > 8U) return nullptr;
    struct objc_method_description md = protocol_getMethodDescription(proto, selector, YES, YES);
    if (md.name && md.types && md.types[0] != '\0') return md.types;
    md = protocol_getMethodDescription(proto, selector, NO, YES);
    if (md.name && md.types && md.types[0] != '\0') return md.types;
    unsigned count = 0;
    Protocol *__unsafe_unretained *parents = protocol_copyProtocolList(proto, &count);
    const char *found = nullptr;
    for (unsigned i = 0; parents && i < count && !found; ++i) {
        found = nnv_proto_encoding_in(parents[i], selector, depth + 1U);
    }
    free(parents);
    return found;
}

static const char *nnv_proto_encoding(Class cls, SEL selector) {
    for (Class cur = cls; cur != Nil; cur = class_getSuperclass(cur)) {
        unsigned count = 0;
        Protocol *__unsafe_unretained *protos = class_copyProtocolList(cur, &count);
        const char *found = nullptr;
        for (unsigned i = 0; protos && i < count && !found; ++i) {
            found = nnv_proto_encoding_in(protos[i], selector, 0U);
        }
        free(protos);
        if (found) return found;
    }
    return nullptr;
}

struct NnvU64Pair { uint64_t a; uint64_t b; };
static NnvU64Pair nnv_u64_pair_zero_stub(id, SEL) { return {0ULL, 0ULL}; }
static bool nnv_is_u64_pair_struct_encoding(const char *ret) {
    if (!ret || *ret != '{') return false;
    const char *eq = strchr(ret, '=');
    return eq && eq[1] == 'Q' && eq[2] == 'Q' && eq[3] == '}';
}

static bool nnv_is_u64_struct_encoding(const char *ret) {
    if (!ret || *ret != '{') return false;
    if (strncmp(ret, "{MTLResourceID=Q}", 17) == 0) return true;
    const char *eq = strchr(ret, '=');
    if (!eq || eq[1] != 'Q' || eq[2] != '}') return false;
    return true;
}

static BOOL nnv_resolve_ref_instance_method_dual(Class cls, SEL selector,
                                                 const char *primaryRef,
                                                 const char *secondaryRef) {
    if (!cls || !selector) return NO;
    const char *sname = sel_getName(selector);
    if (!sname || sname[0] == '\0') return NO;
    if (strcmp(sname, "targetDeviceInfo") == 0 ||
        strcmp(sname, "dealloc") == 0 ||
        strcmp(sname, "doesNotRecognizeSelector:") == 0 ||
        strncmp(sname, "init", 4) == 0 ||
        strncmp(sname, "alloc", 5) == 0) {
        return NO;
    }
    const char *refUsed = nullptr;
    const char *enc = nullptr;
    const char *refs[2] = {primaryRef, secondaryRef};
    for (const char *rc : refs) {
        if (!rc || rc[0] == '\0') continue;
        Class ref = objc_getClass(rc);
        Method m = ref ? class_getInstanceMethod(ref, selector) : nullptr;
        const char *me = m ? method_getTypeEncoding(m) : nullptr;
        if (me && me[0] != '\0') {
            refUsed = rc;
            enc = me;
            break;
        }
    }
    if (!enc) {
        enc = nnv_proto_encoding(cls, selector);
        if (!enc || enc[0] == '\0') return NO;
        refUsed = "protocol";
    }
    const char *ret = enc;
    while (*ret == 'r' || *ret == 'n' || *ret == 'N' || *ret == 'o' ||
           *ret == 'O' || *ret == 'R' || *ret == 'V' || *ret == 'A') {
        ++ret;
    }
    IMP stub = nullptr;
    switch (*ret) {
        case 'v': case 'c': case 'i': case 's': case 'l': case 'q':
        case 'C': case 'I': case 'S': case 'L': case 'Q': case 'B':
        case '@': case '#': case ':': case '^': case '*':
            stub = (IMP)nnv_zero_stub;
            break;
        case 'f':
            stub = (IMP)nnv_float_zero_stub;
            break;
        case 'd':
            stub = (IMP)nnv_double_zero_stub;
            break;
        case '{':
            if (nnv_is_u64_struct_encoding(ret)) {
                stub = (IMP)nnv_zero_stub;
                break;
            }
            if (nnv_is_u64_pair_struct_encoding(ret)) {
                stub = (IMP)nnv_u64_pair_zero_stub;
                break;
            }
            return NO;
        default:
            return NO;
    }
    const BOOL added = class_addMethod(cls, selector, stub, enc);
    if (added) {
        os_unfair_lock_lock(&gSpiLogLock);
        uint32_t n = ++gSpiStubCount;
        os_unfair_lock_unlock(&gSpiLogLock);
        if (n <= 64U) {
            nnv_klog("SPI-STUB -[%s %s] (ref=%s enc=%s)",
                     class_getName(cls), sname, refUsed, enc);
        }
    }
    return added;
}

static BOOL nnv_resolve_ref_instance_method(Class cls, SEL selector, const char *refClassName) {
    return nnv_resolve_ref_instance_method_dual(cls, selector, refClassName, nullptr);
}

// ============================================================================
// GPU Allocation Wrapper (BO + optional CPU mapping + optional imported range)
// ============================================================================
struct NnvBoAlloc {
    uint32_t handle = 0;
    uint64_t gpuVa = 0;
    uint64_t bytes = 0;
    uint64_t cpuAddr = 0;
    uint64_t cpuSize = 0;
    bool imported = false;
    bool cpuMapped = false;
};

@class NNVDeviceState;

static char kNNVDeviceStateKey;

@interface NNVObject : NSObject {
@public
    uint64_t _globalTraceObjectID;
    NSString *_label;
}
+ (const char *)nnvRefClass;
+ (const char *)nnvSecondaryRefClass;
@end

@implementation NNVObject
- (instancetype)init {
    self = [super init];
    if (self) {
        _globalTraceObjectID = nnv_next_trace_id();
    }
    return self;
}
- (uint64_t)globalTraceObjectID { return _globalTraceObjectID; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (void)doesNotRecognizeSelector:(SEL)aSelector {
    nnv_klog("UNRECOGNIZED -[%s %s]", class_getName(object_getClass(self)), sel_getName(aSelector));
    [super doesNotRecognizeSelector:aSelector];
}
+ (const char *)nnvRefClass { return "IOGPUObject"; }
+ (const char *)nnvSecondaryRefClass { return nullptr; }
+ (BOOL)resolveInstanceMethod:(SEL)sel {
    if (nnv_resolve_ref_instance_method_dual(self, sel, [self nnvRefClass], [self nnvSecondaryRefClass])) return YES;
    return [super resolveInstanceMethod:sel];
}
@end

// ============================================================================
// Device State (holds live NativeNvidiaABI handle, GR0/LCE2 channels, NAK compiler)
// ============================================================================
@interface NNVDeviceState : NSObject {
@public
    os_unfair_lock _lock;
    id _device;
    id _acceleratorService;
    __weak id _deviceWrapper;
    unsigned _accelPort;
    uint64_t _registryID;
    NnvDeviceHandle *_hw;
    NmNakCompiler *_compiler;
    NnvCaps _caps;
    char _cacheDir[512];
    NnvChannel _grCh;
    NnvChannel _ceCh;
    bool _hasGrCh;
    bool _hasCeCh;
    NnvBoAlloc _semBo;
    NnvBoAlloc _pbBo;
    NnvBoAlloc _scratchZeroBo;
    NnvBoAlloc _uploadBo;
    NnvBoAlloc _slmBo;
    uint32_t _slmBytesPerWarp;
    uint64_t _pbCursor;
    uint64_t _uploadCursor;
    uint64_t _nextGrFence;
    uint64_t _completedGrFence;
    uint64_t _nextCeFence;
    uint64_t _completedCeFence;
    uint64_t _submitCount;
    uint64_t _compileCount;
    uint64_t _compileFallbackCount;
    NSMutableDictionary<NSString *, NSData *> *_compiledCache;
}
- (instancetype)initWithAcceleratorPort:(unsigned)port;
- (bool)allocAndMapBo:(uint64_t)bytes flags:(uint32_t)flags needCpu:(bool)needCpu out:(NnvBoAlloc *)outBo;
- (bool)importRange:(uint64_t)userAddr bytes:(uint64_t)bytes out:(NnvBoAlloc *)outBo;
- (void)releaseBo:(NnvBoAlloc *)bo;
- (void)syncBo:(const NnvBoAlloc *)bo flags:(uint32_t)flags;
- (bool)submitPushbufWords:(const uint32_t *)words count:(uint32_t)count useGr:(bool)useGr waitSem:(uint64_t)semVal timeoutMs:(uint32_t)timeoutMs;
- (void)allocFenceForGrLocked:(bool)useGr outVal:(uint64_t *)outVal outVa:(uint64_t *)outVa;
- (uint64_t)readSemLocked;
- (bool)writePbLocked:(const uint32_t *)words count:(uint32_t)count outVa:(uint64_t *)outVa;
- (bool)allocUploadLocked:(uint64_t)bytes align:(uint64_t)align outVa:(uint64_t *)outVa outCpu:(void **)outCpu;
- (uint32_t)ensureSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytes:(uint32_t)crsBytes;
@end

static constexpr uint64_t kNnvPbRingBytes     = 2ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNnvUploadRingBytes = 8ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNnvRingGuardBytes  = 65536ULL;

@implementation NNVDeviceState

- (instancetype)initWithAcceleratorPort:(unsigned)port {
    self = [super init];
    if (!self) return nil;
    _lock = OS_UNFAIR_LOCK_INIT;
    _accelPort = port;
    _nextGrFence = 1ULL;
    _completedGrFence = 0ULL;
    _nextCeFence = 1ULL;
    _completedCeFence = 0ULL;
    _compiledCache = [[NSMutableDictionary alloc] init];
    nnv_resolve_cache_dir(_cacheDir, sizeof(_cacheDir));

    if (port != IO_OBJECT_NULL) {
        IORegistryEntryGetRegistryEntryID(port, &_registryID);
        io_connect_t accelConn = IO_OBJECT_NULL;
        kern_return_t kr = IOServiceOpen(port, mach_task_self(), kNnvOpenTypeMetal, &accelConn);
        if (kr == KERN_SUCCESS && accelConn != IO_OBJECT_NULL) {
            io_connect_t gopConn = nnv_open_optional_gop_connect();
            _hw = nnv_ffi_open(accelConn, gopConn, &_caps);
            if (!_hw) {
                os_log_error(nnv_log(), "NativeNvidiaMetal: nnv_ffi_open failed");
                if (gopConn != IO_OBJECT_NULL) IOServiceClose(gopConn);
                IOServiceClose(accelConn);
            }
        } else {
            os_log_error(nnv_log(), "NativeNvidiaMetal: IOServiceOpen(type=0x%x) failed kr=0x%x",
                         kNnvOpenTypeMetal, (unsigned)kr);
        }
    }

    uint32_t chipId = _caps.chip_id ? _caps.chip_id : NM_AIR_CHIP_NVIDIA_GA10B;
    NmAirStatus st = nm_nak_compiler_create(chipId, &_compiler);
    if (st != NM_AIR_OK || !_compiler) {
        os_log_error(nnv_log(), "NativeNvidiaMetal: nm_nak_compiler_create(0x%x) failed %d", chipId, (int)st);
        if (_hw) {
            nnv_ffi_close(_hw);
            _hw = nullptr;
        }
        return nil;
    }

    if (_hw) {
        uint32_t cls3d = _caps.class_3d ? _caps.class_3d : kNnvClass3d;
        uint32_t clsCe = _caps.class_copy ? _caps.class_copy : kNnvClassCopy;
        if (nnv_ffi_create_channel(_hw, cls3d, 256U, 0U, &_grCh) == 0) {
            _hasGrCh = true;
        }
        if (nnv_ffi_create_channel(_hw, clsCe, 256U, 1U, &_ceCh) == 0) {
            _hasCeCh = true;
        }
        (void)[self allocAndMapBo:4096U flags:kNnvMemVolatile needCpu:true out:&_semBo];
        (void)[self allocAndMapBo:(kNnvPbRingBytes + kNnvRingGuardBytes) flags:kNnvMemVolatile needCpu:true out:&_pbBo];
        (void)[self allocAndMapBo:262144U flags:kNnvMemCoherent needCpu:true out:&_scratchZeroBo];
        (void)[self allocAndMapBo:(kNnvUploadRingBytes + kNnvRingGuardBytes) flags:kNnvMemVolatile needCpu:true out:&_uploadBo];
        (void)[self allocAndMapBo:(3U * 1024U * 1024U) flags:kNnvMemCoherent needCpu:false out:&_slmBo];
        _slmBytesPerWarp = _slmBo.gpuVa ? 0x1000U : 0U;
        if (_semBo.cpuMapped && _semBo.cpuAddr) {
            memset(reinterpret_cast<void *>(_semBo.cpuAddr), 0, 4096U);
        }
        if (_pbBo.cpuMapped && _pbBo.cpuAddr) {
            memset(reinterpret_cast<void *>(_pbBo.cpuAddr), 0, static_cast<size_t>(_pbBo.bytes));
        }
        if (_uploadBo.cpuMapped && _uploadBo.cpuAddr) {
            memset(reinterpret_cast<void *>(_uploadBo.cpuAddr), 0, static_cast<size_t>(_uploadBo.bytes));
        }
        if (_scratchZeroBo.cpuMapped && _scratchZeroBo.cpuAddr) {
            memset(reinterpret_cast<void *>(_scratchZeroBo.cpuAddr), 0, 262144U);
            __asm__ volatile("dsb sy" ::: "memory");
            [self syncBo:&_scratchZeroBo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
    }

    os_log(nnv_log(),
           "NativeNvidiaMetal: device ready chip=0x%x sm=%u hw=%d gr=%d ce=%d sem=0x%llx pb=0x%llx cache=%{public}s",
           chipId, _caps.sm_version, _hw ? 1 : 0, _hasGrCh ? 1 : 0, _hasCeCh ? 1 : 0,
           (unsigned long long)_semBo.gpuVa, (unsigned long long)_pbBo.gpuVa, _cacheDir);
    if (_hw) {
        gActiveKlogHw.store(_hw, std::memory_order_release);
        nnv_install_crash_loggers();
        nnv_klog("state ready chip=0x%x sm=%u gr=%d ce=%d sem=0x%llx pb=0x%llx zero=0x%llx up=0x%llx",
                 chipId, _caps.sm_version, _hasGrCh ? 1 : 0, _hasCeCh ? 1 : 0,
                 (unsigned long long)_semBo.gpuVa, (unsigned long long)_pbBo.gpuVa,
                 (unsigned long long)_scratchZeroBo.gpuVa, (unsigned long long)_uploadBo.gpuVa);
    }
    return self;
}

- (void)dealloc {
    if (_hw) {
        NnvDeviceHandle *expected = _hw;
        gActiveKlogHw.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
        [self releaseBo:&_slmBo];
        [self releaseBo:&_uploadBo];
        [self releaseBo:&_scratchZeroBo];
        [self releaseBo:&_pbBo];
        [self releaseBo:&_semBo];
        if (_hasCeCh) nnv_ffi_destroy_channel(_hw, _ceCh.channel_handle);
        if (_hasGrCh) nnv_ffi_destroy_channel(_hw, _grCh.channel_handle);
        nnv_ffi_close(_hw);
        _hw = nullptr;
    }
    if (_compiler) {
        nm_nak_compiler_destroy(_compiler);
        _compiler = nullptr;
    }
}

- (bool)allocAndMapBo:(uint64_t)bytes flags:(uint32_t)flags needCpu:(bool)needCpu out:(NnvBoAlloc *)outBo {
    if (!_hw || !outBo || bytes == 0) return false;
    memset(outBo, 0, sizeof(*outBo));
    uint64_t alignBytes = nnv_align_up(bytes, kNnvPageSize4k);
    uint32_t handle = 0;
    uint64_t gotBytes = 0, physHint = 0;
    int32_t rc = nnv_ffi_alloc_bo(_hw, alignBytes, flags, kNnvPageSize4k, &handle, &gotBytes, &physHint);
    if (rc != 0 || handle == 0) return false;

    NnvMappedBo mapped = {};
    rc = nnv_ffi_map_bo(_hw, handle, kNnvPageSize4k, 0, gotBytes, flags, &mapped);
    if (rc != 0 || mapped.gpu_va == 0) {
        nnv_ffi_free_bo(_hw, handle);
        return false;
    }
    outBo->handle = handle;
    outBo->gpuVa = mapped.gpu_va;
    outBo->bytes = mapped.bytes;
    outBo->imported = false;

    if (needCpu) {
        uint64_t cpuAddr = 0, cpuSize = 0;
        if (nnv_ffi_map_bo_cpu(_hw, handle, &cpuAddr, &cpuSize) == 0 && cpuAddr != 0) {
            outBo->cpuAddr = cpuAddr;
            outBo->cpuSize = cpuSize;
            outBo->cpuMapped = true;
        }
    }
    return true;
}

- (bool)importRange:(uint64_t)userAddr bytes:(uint64_t)bytes out:(NnvBoAlloc *)outBo {
    if (!_hw || !outBo || userAddr == 0 || bytes == 0) return false;
    memset(outBo, 0, sizeof(*outBo));
    NnvMappedBo mapped = {};
    int32_t rc = nnv_ffi_import_user_range(
        _hw, userAddr, bytes, kNnvMemCoherent, kNnvPageSize4k, &mapped);
    if (rc != 0 || mapped.bo_handle == 0 || mapped.gpu_va == 0) {
        return false;
    }
    outBo->handle = mapped.bo_handle;
    outBo->gpuVa = mapped.gpu_va;
    outBo->bytes = mapped.bytes;
    outBo->cpuAddr = userAddr;
    outBo->cpuSize = bytes;
    outBo->imported = true;
    outBo->cpuMapped = false;
    return true;
}

- (void)releaseBo:(NnvBoAlloc *)bo {
    if (!_hw || !bo || bo->handle == 0) return;
    if (bo->cpuMapped && bo->cpuAddr != 0) {
        nnv_ffi_unmap_bo_cpu(_hw, bo->handle, bo->cpuAddr);
    }
    if (!bo->imported && bo->gpuVa != 0) {
        nnv_ffi_unmap_bo(_hw, bo->gpuVa, bo->bytes);
    }
    nnv_ffi_free_bo(_hw, bo->handle);
    memset(bo, 0, sizeof(*bo));
}

- (void)syncBo:(const NnvBoAlloc *)bo flags:(uint32_t)flags {
    if (!_hw || !bo || bo->handle == 0) return;
    nnv_ffi_sync_bo(_hw, bo->handle, flags, 0, bo->bytes);
}

- (void)allocFenceForGrLocked:(bool)useGr outVal:(uint64_t *)outVal outVa:(uint64_t *)outVa {
    if (useGr) {
        if (outVal) *outVal = _nextGrFence++;
        if (outVa) *outVa = _semBo.gpuVa;
    } else {
        if (outVal) *outVal = _nextCeFence++;
        if (outVa) *outVa = _semBo.gpuVa ? (_semBo.gpuVa + 64ULL) : 0ULL;
    }
}

- (uint64_t)readSemLocked {
    if (!_semBo.cpuMapped || !_semBo.cpuAddr) return _completedGrFence;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    auto *p = reinterpret_cast<volatile uint64_t *>(_semBo.cpuAddr);
    return *p;
}

- (bool)writePbLocked:(const uint32_t *)words count:(uint32_t)count outVa:(uint64_t *)outVa {
    if (!_pbBo.cpuMapped || !_pbBo.cpuAddr || count == 0) return false;
    uint64_t bytes = static_cast<uint64_t>(count) * 4ULL;
    uint64_t aligned = nnv_align_up(bytes, 256ULL);
    uint64_t limit = (_pbBo.bytes > kNnvRingGuardBytes) ? (_pbBo.bytes - kNnvRingGuardBytes) : _pbBo.bytes;
    if (aligned > limit) return false;
    if (_pbCursor + aligned > limit) {
        _pbCursor = 0;
    }
    uint64_t off = _pbCursor;
    _pbCursor += aligned;
    memcpy(reinterpret_cast<uint8_t *>(_pbBo.cpuAddr) + off, words, static_cast<size_t>(bytes));
    __asm__ volatile("dsb sy" ::: "memory");
    nnv_ffi_sync_bo(_hw, _pbBo.handle, NNV_SYNC_FLAG_FOR_GPU, off, aligned);
    *outVa = _pbBo.gpuVa + off;
    return true;
}

- (bool)allocUploadLocked:(uint64_t)bytes align:(uint64_t)align outVa:(uint64_t *)outVa outCpu:(void **)outCpu {
    if (!_uploadBo.cpuMapped || !_uploadBo.cpuAddr || bytes == 0) return false;
    uint64_t a = std::max<uint64_t>(16ULL, align);
    uint64_t cur = nnv_align_up(_uploadCursor, a);
    uint64_t sz = nnv_align_up(bytes, 16ULL);
    uint64_t limit = (_uploadBo.bytes > kNnvRingGuardBytes) ? (_uploadBo.bytes - kNnvRingGuardBytes) : _uploadBo.bytes;
    if (sz > limit) return false;
    if (cur + sz > limit) {
        cur = 0;
    }
    _uploadCursor = cur + sz;
    if (outVa) *outVa = _uploadBo.gpuVa + cur;
    if (outCpu) *outCpu = reinterpret_cast<uint8_t *>(_uploadBo.cpuAddr) + cur;
    return true;
}

- (uint32_t)ensureSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytes:(uint32_t)crsBytes {
    os_unfair_lock_lock(&_lock);
    uint64_t perWarp = static_cast<uint64_t>(slmBytesPerLane) * 32ULL + static_cast<uint64_t>(crsBytes);
    if (perWarp < 0x1000ULL) perWarp = 0x1000ULL;
    perWarp = nnv_align_up(perWarp, 0x200ULL);
    if (_slmBo.gpuVa != 0 && perWarp <= _slmBytesPerWarp) {
        uint32_t cur = _slmBytesPerWarp;
        os_unfair_lock_unlock(&_lock);
        return cur;
    }
    // GA10B: up to 48 warps/SM, 8 TPCs -> match Mesa nvk_slm_area_ensure alignments (0x8000/TPC, 0x20000 total).
    uint64_t perTpc = nnv_align_up(perWarp * 48ULL, 0x8000ULL);
    uint64_t total = nnv_align_up(perTpc * 8ULL, 0x20000ULL);
    if (total > _slmBo.bytes) {
        NnvBoAlloc grown = {};
        if ([self allocAndMapBo:total flags:kNnvMemCoherent needCpu:false out:&grown]) {
            [self releaseBo:&_slmBo];
            _slmBo = grown;
            _slmBytesPerWarp = static_cast<uint32_t>(perWarp);
        }
    } else if (_slmBo.gpuVa != 0) {
        _slmBytesPerWarp = static_cast<uint32_t>(perWarp);
    }
    uint32_t ret = _slmBo.gpuVa ? _slmBytesPerWarp : 0U;
    os_unfair_lock_unlock(&_lock);
    return ret;
}

- (bool)submitPushbufWords:(const uint32_t *)words
                     count:(uint32_t)count
                     useGr:(bool)useGr
                   waitSem:(uint64_t)semVal
                 timeoutMs:(uint32_t)timeoutMs {
    os_unfair_lock_lock(&_lock);
    bool hasCh = useGr ? _hasGrCh : _hasCeCh;
    if (!_hw || !hasCh || count == 0) {
        os_unfair_lock_unlock(&_lock);
        return false;
    }
    uint64_t pbVa = 0;
    if (![self writePbLocked:words count:count outVa:&pbVa]) {
        os_unfair_lock_unlock(&_lock);
        return false;
    }
    if (_uploadBo.handle != 0) {
        nnv_ffi_sync_bo(_hw, _uploadBo.handle, NNV_SYNC_FLAG_FOR_GPU, 0, _uploadBo.bytes);
    }
    if (_semBo.handle != 0) {
        nnv_ffi_sync_bo(_hw, _semBo.handle, NNV_SYNC_FLAG_FOR_GPU, 0, 4096U);
    }
    NnvGpfifoEntry entry = {};
    nnv_ffi_encode_gpfifo_entry(pbVa, count, 0, &entry);
    uint32_t chHandle = useGr ? _grCh.channel_handle : _ceCh.channel_handle;
    uint32_t gpPut = 0;
    int32_t rc = nnv_ffi_submit_gpfifo(_hw, chHandle, &entry, 1U, semVal, &gpPut);
    if (rc != 0) {
        nnv_klog("submit_gpfifo FAIL rc=%d useGr=%d count=%u", rc, useGr ? 1 : 0, count);
        os_unfair_lock_unlock(&_lock);
        return false;
    }
    uint64_t submits = ++_submitCount;
    bool ok = true;
    uint64_t gotSem = 0;
    if (semVal > 0 && _semBo.cpuMapped && timeoutMs > 0) {
        auto *semPtr = reinterpret_cast<volatile uint64_t *>(_semBo.cpuAddr + (useGr ? 0ULL : 64ULL));
        uint64_t spins = static_cast<uint64_t>(timeoutMs) * 200ULL;
        ok = false;
        for (uint64_t i = 0; i < spins; ++i) {
            if ((i & 0x3FU) == 0U) {
                nnv_ffi_sync_bo(_hw, _semBo.handle, NNV_SYNC_FLAG_FOR_CPU, 0, 4096U);
            }
            gotSem = *semPtr;
            if (gotSem >= semVal) {
                if (useGr) _completedGrFence = gotSem;
                else _completedCeFence = gotSem;
                ok = true;
                break;
            }
            if ((i & 0xFFU) == 0xFFU) usleep(50);
        }
        if (!ok) {
            nnv_klog("sem TIMEOUT want=%llu got=%llu useGr=%d",
                     (unsigned long long)semVal, (unsigned long long)gotSem, useGr ? 1 : 0);
        }
    }
    if (submits <= 8U || (submits % 60U) == 0U) {
        nnv_klog("submit #%llu useGr=%d words=%u sem=%llu ok=%d got=%llu gpPut=%u",
                 (unsigned long long)submits, useGr ? 1 : 0, count,
                 (unsigned long long)semVal, ok ? 1 : 0, (unsigned long long)gotSem, gpPut);
    }
    os_unfair_lock_unlock(&_lock);
    return ok;
}

@end

static inline NNVDeviceState *nnv_state(id dev) {
    return dev ? (NNVDeviceState *)objc_getAssociatedObject(dev, &kNNVDeviceStateKey) : nil;
}

// ============================================================================
// Buffer
// ============================================================================
@class NNVTexture;

@interface NNVBuffer : NNVObject {
@public
    __weak id _device;
    __weak id<MTLHeap> _heap;
    NNVDeviceState *_state;
    NnvBoAlloc _bo;
    NSUInteger _length;
    MTLResourceOptions _options;
    void *_hostFallback;
    bool _ownsFallback;
}
- (instancetype)initWithState:(NNVDeviceState *)state length:(NSUInteger)length options:(MTLResourceOptions)options initialBytes:(const void *)bytes;
- (instancetype)initWithState:(NNVDeviceState *)state bytesNoCopy:(void *)ptr length:(NSUInteger)length options:(MTLResourceOptions)options;
- (instancetype)initWithState:(NNVDeviceState *)state iosurface:(IOSurfaceRef)surface;
@end

@implementation NNVBuffer
+ (const char *)nnvRefClass { return "IOGPUMetalBuffer"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLBuffer"; }

- (instancetype)initWithState:(NNVDeviceState *)state length:(NSUInteger)length options:(MTLResourceOptions)options initialBytes:(const void *)bytes {
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _length = length;
    _options = options;
    NSUInteger allocLen = length ? length : 16U;
    os_unfair_lock_lock(&state->_lock);
    bool hwOk = [state allocAndMapBo:allocLen flags:kNnvMemCoherent needCpu:true out:&_bo];
    os_unfair_lock_unlock(&state->_lock);
    if (!hwOk || !_bo.cpuMapped) {
        _hostFallback = calloc(1, allocLen);
        _ownsFallback = (_hostFallback != nullptr);
    }
    void *dst = [self contents];
    if (dst && bytes && length > 0) {
        memcpy(dst, bytes, length);
        if (_state && _bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            nnv_ffi_sync_bo(_state->_hw, _bo.handle, NNV_SYNC_FLAG_FOR_GPU, 0, _bo.bytes);
        }
    }
    return self;
}

- (instancetype)initWithState:(NNVDeviceState *)state bytesNoCopy:(void *)ptr length:(NSUInteger)length options:(MTLResourceOptions)options {
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _length = length;
    _options = options;
    _hostFallback = ptr;
    _ownsFallback = false;
    bool imported = false;
    if (state && ptr && length > 0) {
        os_unfair_lock_lock(&state->_lock);
        imported = [state importRange:reinterpret_cast<uint64_t>(ptr) bytes:length out:&_bo];
        os_unfair_lock_unlock(&state->_lock);
    }
    if (state && (!imported || _bo.gpuVa == 0)) {
        NSUInteger allocLen = length ? length : 16U;
        os_unfair_lock_lock(&state->_lock);
        bool hwOk = [state allocAndMapBo:allocLen flags:kNnvMemCoherent needCpu:true out:&_bo];
        os_unfair_lock_unlock(&state->_lock);
        if (hwOk && _bo.cpuMapped && _bo.cpuAddr && ptr && length > 0) {
            memcpy(reinterpret_cast<void *>(_bo.cpuAddr), ptr, length);
            __asm__ volatile("dsb sy" ::: "memory");
            nnv_ffi_sync_bo(state->_hw, _bo.handle, NNV_SYNC_FLAG_FOR_GPU, 0, _bo.bytes);
        }
    }
    return self;
}

- (instancetype)initWithState:(NNVDeviceState *)state iosurface:(IOSurfaceRef)surface {
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _options = MTLResourceStorageModeShared;
    if (surface) {
        IOSurfaceLock(surface, 0, nullptr);
        void *base = IOSurfaceGetBaseAddress(surface);
        size_t sz = IOSurfaceGetAllocSize(surface);
        IOSurfaceUnlock(surface, 0, nullptr);
        _length = sz;
        _hostFallback = base;
        if (state && base && sz > 0) {
            os_unfair_lock_lock(&state->_lock);
            (void)[state importRange:reinterpret_cast<uint64_t>(base) bytes:sz out:&_bo];
            os_unfair_lock_unlock(&state->_lock);
        }
    }
    return self;
}

- (void)dealloc {
    if (_state && _bo.handle != 0) {
        os_unfair_lock_lock(&_state->_lock);
        [_state releaseBo:&_bo];
        os_unfair_lock_unlock(&_state->_lock);
    }
    if (_ownsFallback && _hostFallback) {
        free(_hostFallback);
    }
}

- (id<MTLDevice>)device { return _device; }
- (NSUInteger)length { return _length; }
- (NSUInteger)allocatedSize { return _bo.bytes ? _bo.bytes : _length; }
- (void *)contents { return _bo.cpuMapped ? reinterpret_cast<void *>(_bo.cpuAddr) : _hostFallback; }
- (uint64_t)gpuAddress { return _bo.gpuVa; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (void)didModifyRange:(NSRange)range {
    if (_state && _bo.handle != 0) {
        __asm__ volatile("dsb sy" ::: "memory");
        nnv_ffi_sync_bo(_state->_hw, _bo.handle, NNV_SYNC_FLAG_FOR_GPU, range.location, range.length);
    }
}
- (NSUInteger)protectionOptions { return 0; }
- (void)setProtectionOptions:(NSUInteger)opts {}
- (void)setResponsibleProcess:(int)pid {}
- (int)responsibleProcess { return 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (MTLResourceID)gpuResourceID { MTLResourceID r = { _bo.gpuVa ? _bo.gpuVa : _globalTraceObjectID }; return r; }
- (uint64_t)uniqueIdentifier { return _bo.gpuVa ? _bo.gpuVa : _globalTraceObjectID; }
- (id<MTLResource>)rootResource { return (id<MTLResource>)self; }
- (id<MTLHeap>)heap { return _heap; }
- (NSUInteger)heapOffset { return 0; }
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (BOOL)isShareable { return NO; }
@end

// Metal SPI: shared texture handle around IOSurface (matches IOGPUMetalTexture).
@interface MTLSharedTextureHandle (NNVSharedTextureHandleSPI)
- (instancetype)initWithIOSurface:(IOSurfaceRef)ioSurface label:(NSString *)label;
- (IOSurfaceRef)ioSurface;
@end

// ============================================================================
// Texture (owned pitch BO, zero-copy IOSurface import, texture views)
// ============================================================================
@interface NNVTexture : NNVObject {
@public
    __weak id _device;
    __weak id<MTLHeap> _heap;
    NNVDeviceState *_state;
    MTLTextureType _textureType;
    MTLPixelFormat _pixelFormat;
    NSUInteger _width;
    NSUInteger _height;
    NSUInteger _depth;
    NSUInteger _mipmapLevelCount;
    NSUInteger _sampleCount;
    NSUInteger _arrayLength;
    MTLTextureUsage _usage;
    NSUInteger _bytesPerRow;
    NSUInteger _boOffset;
    NnvBoAlloc _bo;
    bool _ownsBo;
    void *_cpuBase;
    bool _ownsCpu;
    IOSurfaceRef _iosurface;
    NSUInteger _iosurfacePlane;
    NNVTexture *_parentTexture;
    NNVBuffer *_parentBuffer;
    NnvBoAlloc _rtShadowBo;
    NSUInteger _rtShadowPitch;
    bool _hasRtShadow;
}
- (instancetype)initWithState:(NNVDeviceState *)state descriptor:(MTLTextureDescriptor *)desc;
- (instancetype)initWithState:(NNVDeviceState *)state descriptor:(MTLTextureDescriptor *)desc iosurface:(IOSurfaceRef)surface plane:(NSUInteger)plane;
- (instancetype)initViewFromTexture:(NNVTexture *)parent pixelFormat:(MTLPixelFormat)fmt type:(MTLTextureType)type;
- (instancetype)initViewFromBuffer:(NNVBuffer *)buf descriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow;
- (uint64_t)effectiveGpuVa;
- (bool)needsRenderTargetShadow;
- (bool)ensureRenderTargetShadow;
@end

@implementation NNVTexture
+ (const char *)nnvRefClass { return "IOGPUMetalTexture"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLTexture"; }

- (instancetype)initWithState:(NNVDeviceState *)state descriptor:(MTLTextureDescriptor *)desc {
    self = [super init];
    if (!self || !desc) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _textureType = desc.textureType;
    _pixelFormat = desc.pixelFormat;
    _width = std::max<NSUInteger>(1, desc.width);
    _height = std::max<NSUInteger>(1, desc.height);
    _depth = std::max<NSUInteger>(1, desc.depth);
    _mipmapLevelCount = std::max<NSUInteger>(1, desc.mipmapLevelCount);
    _sampleCount = std::max<NSUInteger>(1, desc.sampleCount);
    _arrayLength = std::max<NSUInteger>(1, desc.arrayLength);
    _usage = desc.usage;
    uint32_t bpp = nnv_bytes_per_pixel(_pixelFormat);
    _bytesPerRow = static_cast<NSUInteger>(nnv_align_up(_width * bpp, 128ULL));
    uint64_t total = static_cast<uint64_t>(_bytesPerRow) * _height * _depth * _arrayLength;
    os_unfair_lock_lock(&state->_lock);
    bool ok = [state allocAndMapBo:total flags:kNnvMemCoherent needCpu:true out:&_bo];
    os_unfair_lock_unlock(&state->_lock);
    if (ok) {
        _ownsBo = true;
        _cpuBase = _bo.cpuMapped ? reinterpret_cast<void *>(_bo.cpuAddr) : nullptr;
    } else {
        _cpuBase = calloc(1, static_cast<size_t>(total));
        _ownsCpu = (_cpuBase != nullptr);
    }
    return self;
}

- (instancetype)initWithState:(NNVDeviceState *)state descriptor:(MTLTextureDescriptor *)desc iosurface:(IOSurfaceRef)surface plane:(NSUInteger)plane {
    self = [super init];
    if (!self || !desc || !surface) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _textureType = desc.textureType;
    _pixelFormat = desc.pixelFormat;
    _width = std::max<NSUInteger>(1, desc.width);
    _height = std::max<NSUInteger>(1, desc.height);
    _depth = std::max<NSUInteger>(1, desc.depth);
    _mipmapLevelCount = std::max<NSUInteger>(1, desc.mipmapLevelCount);
    _sampleCount = std::max<NSUInteger>(1, desc.sampleCount);
    _arrayLength = std::max<NSUInteger>(1, desc.arrayLength);
    _usage = desc.usage;
    _iosurface = surface;
    CFRetain(_iosurface);
    _iosurfacePlane = plane;

    const IOReturn lockRc = IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nullptr);
    size_t planeCount = IOSurfaceGetPlaneCount(surface);
    OSType fourcc = IOSurfaceGetPixelFormat(surface);
    void *surfBase = IOSurfaceGetBaseAddress(surface);
    void *base = (planeCount > 0 && plane < planeCount)
        ? IOSurfaceGetBaseAddressOfPlane(surface, plane)
        : surfBase;
    size_t stride = (planeCount > 0 && plane < planeCount)
        ? IOSurfaceGetBytesPerRowOfPlane(surface, plane)
        : IOSurfaceGetBytesPerRow(surface);
    size_t allocSz = (planeCount > 0 && plane < planeCount)
        ? (stride * IOSurfaceGetHeightOfPlane(surface, plane))
        : IOSurfaceGetAllocSize(surface);
    const size_t fullAlloc = IOSurfaceGetAllocSize(surface);
    // 'b3a8' (RGB10A8_2P_XR10) reports bpr==0 per plane on macOS 27; compute linear 64B-aligned plane layout.
    if (stride == 0 && surfBase && fourcc == 0x62336138u && planeCount == 2 && plane < 2) {
        const size_t sw = IOSurfaceGetWidth(surface);
        const size_t sh = IOSurfaceGetHeight(surface);
        const size_t row0 = (sw * 4u + 63u) & ~(size_t)63u;
        const size_t row1 = (sw + 63u) & ~(size_t)63u;
        if (sw > 0 && sh > 0 && row0 * sh + row1 * sh <= fullAlloc) {
            base = static_cast<uint8_t *>(surfBase) + ((plane == 0) ? 0u : (row0 * sh));
            stride = (plane == 0) ? row0 : row1;
            allocSz = stride * sh;
        }
    }
    if (lockRc == kIOReturnSuccess) {
        IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nullptr);
    }
    if (stride == 0) {
        stride = _width * nnv_bytes_per_pixel(_pixelFormat);
    }
    if (allocSz == 0) {
        allocSz = stride * _height;
    }
    _bytesPerRow = stride;
    _cpuBase = base;

    if (state && base && allocSz > 0) {
        // Align base down and end up to 4096B pages for NNV_SEL_IMPORT_USER_RANGE (multi-plane / odd-height IOSurfaces).
        uint64_t rawAddr = reinterpret_cast<uint64_t>(base);
        uint64_t alignedAddr = rawAddr & ~0xFFFULL;
        uint64_t pageDelta = rawAddr - alignedAddr;
        uint64_t alignedSz = nnv_align_up(allocSz + pageDelta, kNnvPageSize4k);
        os_unfair_lock_lock(&state->_lock);
        bool ok = [state importRange:alignedAddr bytes:alignedSz out:&_bo];
        os_unfair_lock_unlock(&state->_lock);
        if (ok) {
            _boOffset = static_cast<NSUInteger>(pageDelta);
        }
        _ownsBo = ok;
        static std::atomic<uint32_t> sImpLog{0};
        if (sImpLog.fetch_add(1, std::memory_order_relaxed) < 8U) {
            nnv_klog("import IOSurface %lux%lu stride=%lu sz=%lu aligned=%lu off=%lu ok=%d bo=%u va=0x%llx",
                     (unsigned long)_width, (unsigned long)_height, (unsigned long)_bytesPerRow,
                     (unsigned long)allocSz, (unsigned long)alignedSz, (unsigned long)pageDelta,
                     ok ? 1 : 0, _bo.handle, (unsigned long long)_bo.gpuVa);
        }
    }
    return self;
}

- (instancetype)initViewFromTexture:(NNVTexture *)parent pixelFormat:(MTLPixelFormat)fmt type:(MTLTextureType)type {
    self = [super init];
    if (!self || !parent) return nil;
    _state = parent->_state;
    _device = parent->_device;
    _parentTexture = parent;
    _textureType = type;
    _pixelFormat = fmt;
    _width = parent->_width;
    _height = parent->_height;
    _depth = parent->_depth;
    _mipmapLevelCount = parent->_mipmapLevelCount;
    _sampleCount = parent->_sampleCount;
    _arrayLength = parent->_arrayLength;
    _usage = parent->_usage;
    _bytesPerRow = parent->_bytesPerRow;
    _boOffset = parent->_boOffset;
    _bo = parent->_bo;
    _ownsBo = false;
    _cpuBase = parent->_cpuBase;
    _iosurface = parent->_iosurface;
    if (_iosurface) CFRetain(_iosurface);
    _iosurfacePlane = parent->_iosurfacePlane;
    return self;
}

- (instancetype)initViewFromBuffer:(NNVBuffer *)buf descriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow {
    self = [super init];
    if (!self || !buf || !desc) return nil;
    _state = buf->_state;
    _device = buf->_device;
    _parentBuffer = buf;
    _textureType = desc.textureType;
    _pixelFormat = desc.pixelFormat;
    _width = std::max<NSUInteger>(1, desc.width);
    _height = std::max<NSUInteger>(1, desc.height);
    _depth = std::max<NSUInteger>(1, desc.depth);
    _mipmapLevelCount = std::max<NSUInteger>(1, desc.mipmapLevelCount);
    _sampleCount = std::max<NSUInteger>(1, desc.sampleCount);
    _arrayLength = std::max<NSUInteger>(1, desc.arrayLength);
    _usage = desc.usage;
    _bytesPerRow = bytesPerRow;
    _boOffset = offset;
    _bo = buf->_bo;
    _ownsBo = false;
    uint8_t *base = static_cast<uint8_t *>([buf contents]);
    _cpuBase = base ? (base + offset) : nullptr;
    return self;
}

- (void)dealloc {
    if (_hasRtShadow && _state && _rtShadowBo.handle != 0) {
        os_unfair_lock_lock(&_state->_lock);
        [_state releaseBo:&_rtShadowBo];
        os_unfair_lock_unlock(&_state->_lock);
        _hasRtShadow = false;
    }
    if (_ownsBo && _state && _bo.handle != 0) {
        os_unfair_lock_lock(&_state->_lock);
        [_state releaseBo:&_bo];
        os_unfair_lock_unlock(&_state->_lock);
    }
    if (_ownsCpu && _cpuBase) {
        free(_cpuBase);
    }
    if (_iosurface) {
        CFRelease(_iosurface);
        _iosurface = nullptr;
    }
}

- (uint64_t)effectiveGpuVa { return _bo.gpuVa ? (_bo.gpuVa + _boOffset) : 0ULL; }
- (bool)needsRenderTargetShadow {
    uint64_t va = [self effectiveGpuVa];
    return ((va & 127ULL) != 0ULL) || ((_bytesPerRow & 127ULL) != 0ULL);
}
- (bool)ensureRenderTargetShadow {
    if (_hasRtShadow) return true;
    if (!_state || ![self needsRenderTargetShadow]) return false;
    NSUInteger pitch = static_cast<NSUInteger>(nnv_align_up(_bytesPerRow, 128ULL));
    uint64_t total = static_cast<uint64_t>(pitch) * _height;
    if (total == 0) return false;
    os_unfair_lock_lock(&_state->_lock);
    bool ok = [_state allocAndMapBo:total flags:kNnvMemCoherent needCpu:true out:&_rtShadowBo];
    os_unfair_lock_unlock(&_state->_lock);
    if (ok) {
        _rtShadowPitch = pitch;
        _hasRtShadow = true;
    }
    return ok;
}
- (id<MTLDevice>)device { return _device; }
- (MTLTextureType)textureType { return _textureType; }
- (MTLPixelFormat)pixelFormat { return _pixelFormat; }
- (NSUInteger)width { return _width; }
- (NSUInteger)height { return _height; }
- (NSUInteger)depth { return _depth; }
- (NSUInteger)mipmapLevelCount { return _mipmapLevelCount; }
- (NSUInteger)sampleCount { return _sampleCount; }
- (NSUInteger)arrayLength { return _arrayLength; }
- (MTLTextureUsage)usage { return _usage; }
- (IOSurfaceRef)iosurface { return _iosurface; }
- (NSUInteger)iosurfacePlane { return _iosurfacePlane; }
- (id<MTLTexture>)parentTexture { return _parentTexture; }
- (id<MTLBuffer>)buffer { return _parentBuffer; }
- (NSUInteger)bufferOffset { return _boOffset; }
- (NSUInteger)bufferBytesPerRow { return _bytesPerRow; }
- (BOOL)isFramebufferOnly { return NO; }
- (NSUInteger)protectionOptions { return 0; }
- (void)setProtectionOptions:(NSUInteger)opts {}
- (void)setResponsibleProcess:(int)pid {}
- (int)responsibleProcess { return 0; }
- (void)setPurgeableState:(MTLPurgeableState)state {}
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (NSUInteger)allocatedSize { return _bo.bytes ? _bo.bytes : (_bytesPerRow * _height); }

- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage {
    if (!_cpuBase || !pixelBytes) return;
    uint32_t bpp = nnv_bytes_per_pixel(_pixelFormat);
    uint8_t *dst = static_cast<uint8_t *>(_cpuBase);
    const uint8_t *src = static_cast<const uint8_t *>(pixelBytes);
    size_t copyW = std::min<size_t>(region.size.width * bpp, _bytesPerRow);
    for (NSUInteger y = 0; y < region.size.height; ++y) {
        if (region.origin.y + y >= _height) break;
        memcpy(dst + (region.origin.y + y) * _bytesPerRow + region.origin.x * bpp,
               src + y * bytesPerRow, copyW);
    }
    if (_state && _bo.handle != 0) {
        __asm__ volatile("dsb sy" ::: "memory");
        uint64_t rowStartOff = _boOffset + region.origin.y * _bytesPerRow;
        uint64_t rowBytesTotal = static_cast<uint64_t>(region.size.height) * _bytesPerRow;
        if (rowStartOff < _bo.bytes) {
            uint64_t len = std::min<uint64_t>(rowBytesTotal, _bo.bytes - rowStartOff);
            nnv_ffi_sync_bo(_state->_hw, _bo.handle, NNV_SYNC_FLAG_FOR_GPU, rowStartOff, len);
        }
    }
}

- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level withBytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow {
    [self replaceRegion:region mipmapLevel:level slice:0 withBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0];
}

- (void)getBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice {
    if (!_cpuBase || !pixelBytes) return;
    if (_state && _bo.handle != 0) {
        os_unfair_lock_lock(&_state->_lock);
        [_state syncBo:&_bo flags:NNV_SYNC_FLAG_FOR_CPU];
        os_unfair_lock_unlock(&_state->_lock);
    }
    uint32_t bpp = nnv_bytes_per_pixel(_pixelFormat);
    const uint8_t *src = static_cast<const uint8_t *>(_cpuBase);
    uint8_t *dst = static_cast<uint8_t *>(pixelBytes);
    size_t copyW = std::min<size_t>(region.size.width * bpp, bytesPerRow);
    for (NSUInteger y = 0; y < region.size.height; ++y) {
        if (region.origin.y + y >= _height) break;
        memcpy(dst + y * bytesPerRow,
               src + (region.origin.y + y) * _bytesPerRow + region.origin.x * bpp, copyW);
    }
}

- (void)getBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level {
    [self getBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0 fromRegion:region mipmapLevel:level slice:0];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat {
    return [[NNVTexture alloc] initViewFromTexture:self pixelFormat:pixelFormat type:_textureType];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat textureType:(MTLTextureType)textureType levels:(NSRange)levelRange slices:(NSRange)sliceRange {
    return [[NNVTexture alloc] initViewFromTexture:self pixelFormat:pixelFormat type:textureType];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat textureType:(MTLTextureType)textureType levels:(NSRange)levelRange slices:(NSRange)sliceRange swizzle:(MTLTextureSwizzleChannels)swizzle {
    return [[NNVTexture alloc] initViewFromTexture:self pixelFormat:pixelFormat type:textureType];
}
- (MTLResourceID)gpuResourceID { MTLResourceID r = { [self effectiveGpuVa] ? [self effectiveGpuVa] : _globalTraceObjectID }; return r; }
- (uint64_t)uniqueIdentifier { return [self effectiveGpuVa] ? [self effectiveGpuVa] : _globalTraceObjectID; }
- (id<MTLResource>)rootResource {
    NNVTexture *cur = self;
    while (cur->_parentTexture) cur = cur->_parentTexture;
    if (cur->_parentBuffer) return (id<MTLResource>)cur->_parentBuffer;
    return (id<MTLResource>)cur;
}
- (NSUInteger)parentRelativeLevel { return 0; }
- (NSUInteger)parentRelativeSlice { return 0; }
- (id<MTLHeap>)heap { return _heap; }
- (NSUInteger)heapOffset { return 0; }
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (BOOL)isShareable { return _iosurface != nullptr; }
- (MTLSharedTextureHandle *)newSharedTextureHandle {
    if (!_iosurface || _iosurfacePlane != 0 || _parentTexture || _parentBuffer) return nil;
    return [[MTLSharedTextureHandle alloc] initWithIOSurface:_iosurface label:self.label];
}
@end



@implementation NNVBuffer (TextureView)
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow {
    return [[NNVTexture alloc] initViewFromBuffer:self descriptor:desc offset:offset bytesPerRow:bytesPerRow];
}
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage {
    (void)bytesPerImage;
    return [self newTextureWithDescriptor:desc offset:offset bytesPerRow:bytesPerRow];
}
- (id<MTLTexture>)newTiledTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow {
    return [self newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
}
@end

// ============================================================================
// Function / Library (MTLB parser + MTLFunctionConstantValues + NAK compiler)
// ============================================================================
static BOOL nnv_map_mtl_fc_type(MTLDataType dt, uint32_t *outType, uint32_t *outSize) {
    if (!outType || !outSize) return NO;
    switch (dt) {
        case MTLDataTypeBool:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BOOL, 1);   *outSize = 1;  return YES;
        case MTLDataTypeBool2:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BOOL, 2);   *outSize = 2;  return YES;
        case MTLDataTypeBool3:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BOOL, 3);   *outSize = 3;  return YES;
        case MTLDataTypeBool4:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BOOL, 4);   *outSize = 4;  return YES;
        case MTLDataTypeChar:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT8, 1);   *outSize = 1;  return YES;
        case MTLDataTypeChar2:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT8, 2);   *outSize = 2;  return YES;
        case MTLDataTypeChar3:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT8, 3);   *outSize = 3;  return YES;
        case MTLDataTypeChar4:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT8, 4);   *outSize = 4;  return YES;
        case MTLDataTypeUChar:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT8, 1);  *outSize = 1;  return YES;
        case MTLDataTypeUChar2:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT8, 2);  *outSize = 2;  return YES;
        case MTLDataTypeUChar3:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT8, 3);  *outSize = 3;  return YES;
        case MTLDataTypeUChar4:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT8, 4);  *outSize = 4;  return YES;
        case MTLDataTypeShort:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT16, 1);  *outSize = 2;  return YES;
        case MTLDataTypeShort2:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT16, 2);  *outSize = 4;  return YES;
        case MTLDataTypeShort3:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT16, 3);  *outSize = 6;  return YES;
        case MTLDataTypeShort4:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT16, 4);  *outSize = 8;  return YES;
        case MTLDataTypeUShort:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT16, 1); *outSize = 2;  return YES;
        case MTLDataTypeUShort2: *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT16, 2); *outSize = 4;  return YES;
        case MTLDataTypeUShort3: *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT16, 3); *outSize = 6;  return YES;
        case MTLDataTypeUShort4: *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT16, 4); *outSize = 8;  return YES;
        case MTLDataTypeInt:     *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT32, 1);  *outSize = 4;  return YES;
        case MTLDataTypeInt2:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT32, 2);  *outSize = 8;  return YES;
        case MTLDataTypeInt3:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT32, 3);  *outSize = 12; return YES;
        case MTLDataTypeInt4:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT32, 4);  *outSize = 16; return YES;
        case MTLDataTypeUInt:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 1); *outSize = 4;  return YES;
        case MTLDataTypeUInt2:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 2); *outSize = 8;  return YES;
        case MTLDataTypeUInt3:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 3); *outSize = 12; return YES;
        case MTLDataTypeUInt4:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 4); *outSize = 16; return YES;
        case MTLDataTypeHalf:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_HALF, 1);   *outSize = 2;  return YES;
        case MTLDataTypeHalf2:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_HALF, 2);   *outSize = 4;  return YES;
        case MTLDataTypeHalf3:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_HALF, 3);   *outSize = 6;  return YES;
        case MTLDataTypeHalf4:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_HALF, 4);   *outSize = 8;  return YES;
        case MTLDataTypeFloat:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_FLOAT, 1);  *outSize = 4;  return YES;
        case MTLDataTypeFloat2:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_FLOAT, 2);  *outSize = 8;  return YES;
        case MTLDataTypeFloat3:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_FLOAT, 3);  *outSize = 12; return YES;
        case MTLDataTypeFloat4:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_FLOAT, 4);  *outSize = 16; return YES;
        case MTLDataTypeLong:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT64, 1);  *outSize = 8;  return YES;
        case MTLDataTypeLong2:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT64, 2);  *outSize = 16; return YES;
        case MTLDataTypeLong3:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT64, 3);  *outSize = 24; return YES;
        case MTLDataTypeLong4:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT64, 4);  *outSize = 32; return YES;
        case MTLDataTypeULong:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT64, 1); *outSize = 8;  return YES;
        case MTLDataTypeULong2:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT64, 2); *outSize = 16; return YES;
        case MTLDataTypeULong3:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT64, 3); *outSize = 24; return YES;
        case MTLDataTypeULong4:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT64, 4); *outSize = 32; return YES;
        case MTLDataTypeBFloat:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BFLOAT, 1); *outSize = 2;  return YES;
        case MTLDataTypeBFloat2: *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BFLOAT, 2); *outSize = 4;  return YES;
        case MTLDataTypeBFloat3: *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BFLOAT, 3); *outSize = 6;  return YES;
        case MTLDataTypeBFloat4: *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BFLOAT, 4); *outSize = 8;  return YES;
        default:                 return NO;
    }
}

static MTLDataType nnv_unmap_air_fc_type(uint32_t airType) {
    const uint32_t base = NM_AIR_FC_TYPE_BASE(airType);
    const uint32_t comps = NM_AIR_FC_TYPE_COMPONENTS(airType);
    switch (base) {
        case NM_AIR_FC_BOOL:
            return comps == 1 ? MTLDataTypeBool : comps == 2 ? MTLDataTypeBool2 : comps == 3 ? MTLDataTypeBool3 : MTLDataTypeBool4;
        case NM_AIR_FC_INT8:
            return comps == 1 ? MTLDataTypeChar : comps == 2 ? MTLDataTypeChar2 : comps == 3 ? MTLDataTypeChar3 : MTLDataTypeChar4;
        case NM_AIR_FC_UINT8:
            return comps == 1 ? MTLDataTypeUChar : comps == 2 ? MTLDataTypeUChar2 : comps == 3 ? MTLDataTypeUChar3 : MTLDataTypeUChar4;
        case NM_AIR_FC_INT16:
            return comps == 1 ? MTLDataTypeShort : comps == 2 ? MTLDataTypeShort2 : comps == 3 ? MTLDataTypeShort3 : MTLDataTypeShort4;
        case NM_AIR_FC_UINT16:
            return comps == 1 ? MTLDataTypeUShort : comps == 2 ? MTLDataTypeUShort2 : comps == 3 ? MTLDataTypeUShort3 : MTLDataTypeUShort4;
        case NM_AIR_FC_INT32:
            return comps == 1 ? MTLDataTypeInt : comps == 2 ? MTLDataTypeInt2 : comps == 3 ? MTLDataTypeInt3 : MTLDataTypeInt4;
        case NM_AIR_FC_UINT32:
            return comps == 1 ? MTLDataTypeUInt : comps == 2 ? MTLDataTypeUInt2 : comps == 3 ? MTLDataTypeUInt3 : MTLDataTypeUInt4;
        case NM_AIR_FC_HALF:
            return comps == 1 ? MTLDataTypeHalf : comps == 2 ? MTLDataTypeHalf2 : comps == 3 ? MTLDataTypeHalf3 : MTLDataTypeHalf4;
        case NM_AIR_FC_FLOAT:
            return comps == 1 ? MTLDataTypeFloat : comps == 2 ? MTLDataTypeFloat2 : comps == 3 ? MTLDataTypeFloat3 : MTLDataTypeFloat4;
        case NM_AIR_FC_INT64:
            return comps == 1 ? MTLDataTypeLong : comps == 2 ? MTLDataTypeLong2 : comps == 3 ? MTLDataTypeLong3 : MTLDataTypeLong4;
        case NM_AIR_FC_UINT64:
            return comps == 1 ? MTLDataTypeULong : comps == 2 ? MTLDataTypeULong2 : comps == 3 ? MTLDataTypeULong3 : MTLDataTypeULong4;
        case NM_AIR_FC_BFLOAT:
            return comps == 1 ? MTLDataTypeBFloat : comps == 2 ? MTLDataTypeBFloat2 : comps == 3 ? MTLDataTypeBFloat3 : MTLDataTypeBFloat4;
        default:
            return MTLDataTypeNone;
    }
}

@interface NNVFunctionConstant : MTLFunctionConstant {
@public
    NSString *_name;
    MTLDataType _type;
    NSUInteger _index;
    BOOL _required;
}
@end

@implementation NNVFunctionConstant
- (NSString *)name { return _name ?: @""; }
- (MTLDataType)type { return _type; }
- (NSUInteger)index { return _index; }
- (BOOL)required { return _required; }
@end

@interface NNVFunction : NNVObject {
@public
    __weak id _device;
    NNVDeviceState *_state;
    NSString *_name;
    NSString *_specializedName;
    MTLFunctionType _functionType;
    MTLFunctionOptions _options;
    NSData *_metallibData;
    MTLFunctionConstantValues *_constantValues;
    NSArray<MTLAttribute *> *_vertexAttributes;
    os_unfair_lock _fcLock;
    BOOL _hasFcMeta;
    NSDictionary<NSString *, MTLFunctionConstant *> *_functionConstantsDictionary;
    NSSet<NSNumber *> *_declaredFcIndices;
}
- (void)_ensureFunctionConstantMetadata;
- (NNVFunction *)cloneWithConstants:(MTLFunctionConstantValues *)constants
                            options:(MTLFunctionOptions)options
                    specializedName:(NSString *)specializedName;
@end

@implementation NNVFunction
+ (const char *)nnvRefClass { return "_MTLFunction"; }
- (instancetype)init {
    self = [super init];
    if (self) {
        _fcLock = OS_UNFAIR_LOCK_INIT;
    }
    return self;
}
- (void)_ensureFunctionConstantMetadata {
    os_unfair_lock_lock(&_fcLock);
    if (_hasFcMeta) {
        os_unfair_lock_unlock(&_fcLock);
        return;
    }
    if (!_metallibData || _metallibData.length == 0 || !_name || _name.length == 0) {
        _functionConstantsDictionary = @{};
        _declaredFcIndices = [NSSet set];
        _hasFcMeta = YES;
        os_unfair_lock_unlock(&_fcLock);
        return;
    }
    os_unfair_lock_unlock(&_fcLock);

    NmAirFuncConstInfo *fcs = nullptr;
    uint32_t count = 0;
    NmAirStatus st = nm_nak_metallib_list_function_constants(
        static_cast<const uint8_t *>(_metallibData.bytes), _metallibData.length,
        _name.UTF8String, &fcs, &count);
    os_unfair_lock_lock(&_fcLock);
    if (!_hasFcMeta) {
        if (st == NM_AIR_OK) {
            NSMutableDictionary<NSString *, MTLFunctionConstant *> *dict =
                [[NSMutableDictionary alloc] initWithCapacity:count];
            NSMutableSet<NSNumber *> *indices = [[NSMutableSet alloc] initWithCapacity:count];
            for (uint32_t i = 0; i < count && fcs != nullptr; ++i) {
                [indices addObject:@(fcs[i].index)];
                NSString *fcName = (fcs[i].name[0] != '\0') ? [NSString stringWithUTF8String:fcs[i].name] : @"";
                NNVFunctionConstant *fc = [[NNVFunctionConstant alloc] init];
                fc->_name = fcName;
                fc->_type = nnv_unmap_air_fc_type(fcs[i].type);
                fc->_index = fcs[i].index;
                fc->_required = (fcs[i].required != 0);
                if (fcName.length > 0) dict[fcName] = fc;
            }
            _functionConstantsDictionary = [dict copy];
            _declaredFcIndices = [indices copy];
            _hasFcMeta = YES;
        } else {
            _functionConstantsDictionary = @{};
            _declaredFcIndices = nil;
        }
    }
    os_unfair_lock_unlock(&_fcLock);
    if (fcs) nm_nak_metallib_free_function_constants(fcs);
}
- (NNVFunction *)cloneWithConstants:(MTLFunctionConstantValues *)constants
                            options:(MTLFunctionOptions)options
                    specializedName:(NSString *)specializedName {
    NNVFunction *fn = [[NNVFunction alloc] init];
    fn->_device = _device;
    fn->_state = _state;
    fn->_name = [_name copy];
    fn->_specializedName = specializedName ? [specializedName copy] : nil;
    fn->_functionType = _functionType;
    fn->_options = options;
    fn->_metallibData = _metallibData;
    fn->_constantValues = constants ? [constants copy] : nil;
    fn->_vertexAttributes = _vertexAttributes;
    os_unfair_lock_lock(&_fcLock);
    fn->_hasFcMeta = _hasFcMeta;
    fn->_functionConstantsDictionary = _functionConstantsDictionary;
    fn->_declaredFcIndices = _declaredFcIndices;
    os_unfair_lock_unlock(&_fcLock);
    return fn;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)name { return (_specializedName && _specializedName.length > 0) ? _specializedName : _name; }
- (MTLFunctionType)functionType { return _functionType; }
- (NSArray<MTLAttribute *> *)vertexAttributes { return _vertexAttributes ?: @[]; }
- (NSArray<MTLAttribute *> *)stageInputAttributes { return _vertexAttributes ?: @[]; }
- (NSDictionary<NSString *, MTLFunctionConstant *> *)functionConstantsDictionary {
    [self _ensureFunctionConstantMetadata];
    os_unfair_lock_lock(&_fcLock);
    NSDictionary *d = _functionConstantsDictionary ?: @{};
    os_unfair_lock_unlock(&_fcLock);
    return d;
}
- (void)reflectionWithOptions:(MTLPipelineOption)options completionHandler:(void (^)(id))completionHandler {
    if (completionHandler) completionHandler(nil);
}
- (MTLFunctionOptions)options { return _options; }
- (NSArray<MTLAttribute *> *)arguments { return @[]; }
- (NSUInteger)patchType { return MTLPatchTypeNone; }
- (NSArray<MTLAttribute *> *)patchControlPointAttributes { return @[]; }
- (NSArray<MTLAttribute *> *)returnType { return nil; }
- (id)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex { return nil; }
- (id)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex reflection:(id *)reflection {
    if (reflection) *reflection = nil;
    return nil;
}
- (id)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex pipelineLibrary:(id)pipelineLibrary { return nil; }
- (id)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex reflection:(id *)reflection pipelineLibrary:(id)pipelineLibrary {
    if (reflection) *reflection = nil;
    return nil;
}
- (const char *)unpackedFilePath { return nullptr; }
- (NSData *)bitCodeHash { return nil; }
- (NSString *)filePath { return nil; }
- (NSInteger)lineNumber { return 0; }
- (NSString *)unpackedFilePathString { return nil; }
@end

static BOOL nnv_extract_fc_values(NNVFunction *fn, std::vector<NmAirFuncConstValue> &outFcBuf) {
    outFcBuf.clear();
    MTLFunctionConstantValues *cv = fn ? fn->_constantValues : nil;
    if (!cv || !fn) return YES;

    [fn _ensureFunctionConstantMetadata];
    os_unfair_lock_lock(&fn->_fcLock);
    NSDictionary<NSString *, MTLFunctionConstant *> *fcDict = fn->_functionConstantsDictionary;
    NSSet<NSNumber *> *declIndices = fn->_declaredFcIndices;
    os_unfair_lock_unlock(&fn->_fcLock);

    std::map<uint32_t, NmAirFuncConstValue> fcByIndex;
    SEL sIdx = NSSelectorFromString(@"index");
    SEL sName = NSSelectorFromString(@"name");
    SEL sType = NSSelectorFromString(@"dataType");
    SEL sData = NSSelectorFromString(@"data");

    auto recordEntry = [&](uint32_t idx, MTLDataType dt, const void *ptr) {
        uint32_t airType = 0, airSize = 0;
        if (!ptr || !nnv_map_mtl_fc_type(dt, &airType, &airSize) || airSize == 0 ||
            airSize > sizeof(((NmAirFuncConstValue *)nullptr)->data)) {
            return;
        }
        NmAirFuncConstValue entry{};
        entry.index = idx;
        entry.type = airType;
        entry.size = airSize;
        memcpy(entry.data, ptr, airSize);
        fcByIndex[idx] = entry;
    };

    // Named constants first, indexed constants override at the same index (Metal spec).
    SEL namSel = NSSelectorFromString(@"newNamedConstantArray");
    if ([cv respondsToSelector:namSel]) {
        NSArray *arr = CFBridgingRelease(((void *(*)(id, SEL))objc_msgSend)(cv, namSel));
        for (id item in arr) {
            if (![item respondsToSelector:sName] || ![item respondsToSelector:sType] || ![item respondsToSelector:sData]) continue;
            NSString *nm = ((NSString *(*)(id, SEL))objc_msgSend)(item, sName);
            MTLFunctionConstant *decl = (nm && fcDict) ? fcDict[nm] : nil;
            if (!decl) continue;
            MTLDataType dt = ((MTLDataType (*)(id, SEL))objc_msgSend)(item, sType);
            const void *ptr = ((const void *(*)(id, SEL))objc_msgSend)(item, sData);
            recordEntry(static_cast<uint32_t>(decl.index), dt, ptr);
        }
    }

    SEL idxSel = NSSelectorFromString(@"newIndexedConstantArray");
    if ([cv respondsToSelector:idxSel]) {
        NSArray *arr = CFBridgingRelease(((void *(*)(id, SEL))objc_msgSend)(cv, idxSel));
        for (id item in arr) {
            if (![item respondsToSelector:sIdx] || ![item respondsToSelector:sType] || ![item respondsToSelector:sData]) continue;
            NSUInteger idx = ((NSUInteger (*)(id, SEL))objc_msgSend)(item, sIdx);
            if (declIndices && ![declIndices containsObject:@(idx)]) continue;
            MTLDataType dt = ((MTLDataType (*)(id, SEL))objc_msgSend)(item, sType);
            const void *ptr = ((const void *(*)(id, SEL))objc_msgSend)(item, sData);
            recordEntry(static_cast<uint32_t>(idx), dt, ptr);
        }
    }

    outFcBuf.reserve(fcByIndex.size());
    for (const auto &kv : fcByIndex) {
        outFcBuf.push_back(kv.second);
    }
    return YES;
}

@interface NNVLibrary : NNVObject {
@public
    __weak id _device;
    NNVDeviceState *_state;
    NSData *_data;
    NSMutableDictionary<NSString *, NNVFunction *> *_functions;
}
- (instancetype)initWithState:(NNVDeviceState *)state data:(NSData *)data;
@end

@implementation NNVLibrary
+ (const char *)nnvRefClass { return "_MTLLibrary"; }
- (instancetype)initWithState:(NNVDeviceState *)state data:(NSData *)data {
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _data = nnv_extract_air_mtlb_data(data);
    _functions = [[NSMutableDictionary alloc] init];
    if (_data && _data.length > 0) {
        NmAirFunctionDesc *funcs = nullptr;
        uint32_t count = 0;
        NmAirStatus st = nm_nak_metallib_list_functions(
            static_cast<const uint8_t *>(_data.bytes), _data.length, 0, &funcs, &count);
        if (st == NM_AIR_OK && funcs) {
            for (uint32_t i = 0; i < count; ++i) {
                if (!funcs[i].name) continue;
                NNVFunction *fn = [[NNVFunction alloc] init];
                fn->_device = _device;
                fn->_state = _state;
                fn->_name = [NSString stringWithUTF8String:funcs[i].name];
                fn->_metallibData = _data;
                switch (funcs[i].stage) {
                    case NM_AIR_STAGE_VERTEX:   fn->_functionType = MTLFunctionTypeVertex; break;
                    case NM_AIR_STAGE_FRAGMENT: fn->_functionType = MTLFunctionTypeFragment; break;
                    case NM_AIR_STAGE_COMPUTE:  fn->_functionType = MTLFunctionTypeKernel; break;
                    default:                    fn->_functionType = MTLFunctionTypeVertex; break;
                }
                if (fn->_name) _functions[fn->_name] = fn;
            }
            nm_nak_metallib_free_functions(funcs);
        }
    }
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSArray<NSString *> *)functionNames { return _functions.allKeys ?: @[]; }
- (id<MTLFunction>)newFunctionWithName:(NSString *)functionName {
    if (!functionName) return nil;
    static std::atomic<uint32_t> sFnLog{0};
    if (sFnLog.fetch_add(1, std::memory_order_relaxed) == 0U) {
        nnv_klog("first newFunction %s", functionName.UTF8String ?: "<nil>");
    }
    NNVFunction *proto = _functions[functionName];
    if (!proto && _data) {
        proto = [[NNVFunction alloc] init];
        proto->_device = _device;
        proto->_state = _state;
        proto->_name = [functionName copy];
        proto->_functionType = MTLFunctionTypeFragment;
        proto->_metallibData = _data;
        _functions[functionName] = proto;
    }
    return proto ? [proto cloneWithConstants:nil options:MTLFunctionOptionNone specializedName:nil] : nil;
}
- (void)setFunctionConstantsDictionary:(id)d {}
- (id)newSpecializedFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor error:(NSError **)error {
    return [self newFunctionWithDescriptor:descriptor error:error];
}
- (void)newSpecializedFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler {
    [self newFunctionWithDescriptor:descriptor completionHandler:completionHandler];
}
- (NSData *)libraryDataContents { return _data; }
- (id<MTLFunction>)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)constantValues error:(NSError **)error {
    if (!name) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorFunctionNotFound userInfo:@{NSLocalizedDescriptionKey: @"functionName is nil"}];
        return nil;
    }
    static std::atomic<uint32_t> sFnSpecLog{0};
    if (sFnSpecLog.fetch_add(1, std::memory_order_relaxed) == 0U) {
        nnv_klog("first newFunctionWithCV %s cv=%d", name.UTF8String ?: "<nil>", constantValues ? 1 : 0);
    }
    NNVFunction *proto = _functions[name];
    if (!proto && _data) {
        proto = [[NNVFunction alloc] init];
        proto->_device = _device;
        proto->_state = _state;
        proto->_name = [name copy];
        proto->_functionType = MTLFunctionTypeFragment;
        proto->_metallibData = _data;
        _functions[name] = proto;
    }
    if (!proto) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorFunctionNotFound userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"function '%@' not found", name]}];
        return nil;
    }
    return [proto cloneWithConstants:constantValues options:MTLFunctionOptionNone specializedName:nil];
}
- (void)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)constantValues completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler {
    NSError *err = nil;
    id<MTLFunction> fn = [self newFunctionWithName:name constantValues:constantValues error:&err];
    if (completionHandler) completionHandler(fn, err);
}
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor error:(NSError **)error {
    if (!descriptor || !descriptor.name) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorFunctionNotFound userInfo:@{NSLocalizedDescriptionKey: @"MTLFunctionDescriptor missing name"}];
        return nil;
    }
    static std::atomic<uint32_t> sFnDescLog{0};
    if (sFnDescLog.fetch_add(1, std::memory_order_relaxed) == 0U) {
        nnv_klog("first newFunctionWithDescriptor %s cv=%d", descriptor.name.UTF8String ?: "<nil>", descriptor.constantValues ? 1 : 0);
    }
    id<MTLFunction> fn = [self newFunctionWithName:descriptor.name constantValues:descriptor.constantValues error:error];
    if (fn && [fn isKindOfClass:[NNVFunction class]]) {
        NNVFunction *nvFn = (NNVFunction *)fn;
        nvFn->_options = descriptor.options;
        if (descriptor.specializedName && descriptor.specializedName.length > 0) {
            nvFn->_specializedName = [descriptor.specializedName copy];
        }
    }
    return fn;
}
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler {
    NSError *err = nil;
    id<MTLFunction> fn = [self newFunctionWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(fn, err);
}
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor destinationArchive:(id)archive error:(NSError **)error {
    (void)archive;
    return [self newFunctionWithDescriptor:descriptor error:error];
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)constantValues pipelineLibrary:(id)pipelineLibrary error:(NSError **)error {
    (void)pipelineLibrary;
    return [self newFunctionWithName:name constantValues:constantValues error:error];
}
- (void)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)constantValues pipelineLibrary:(id)pipelineLibrary completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler {
    (void)pipelineLibrary;
    NSError *err = nil;
    id<MTLFunction> fn = [self newFunctionWithName:name constantValues:constantValues error:&err];
    if (completionHandler) completionHandler(fn, err);
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)constantValues functionCache:(id)functionCache error:(NSError **)error {
    (void)functionCache;
    return [self newFunctionWithName:name constantValues:constantValues error:error];
}
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {
    if (!url || !_data) {
        if (error) *error = [NSError errorWithDomain:@"NativeNvidiaMetal" code:-1 userInfo:@{NSLocalizedDescriptionKey: @"serializeToURL missing data"}];
        return NO;
    }
    return [_data writeToURL:url options:NSDataWritingAtomic error:error];
}
- (id<MTLFunction>)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor *)descriptor error:(NSError **)error {
    if (error) *error = [NSError errorWithDomain:@"NativeNvidiaMetal" code:-8 userInfo:@{NSLocalizedDescriptionKey: @"unsupported"}];
    return nil;
}
- (void)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor *)descriptor completionHandler:(void (^)(id<MTLFunction>, NSError *))completionHandler {
    if (completionHandler) completionHandler(nil, nil);
}
- (NSString *)installName { return _label; }
- (MTLLibraryType)type { return MTLLibraryTypeExecutable; }
- (NSArray<NSString *> *)externFunctionNames { return @[]; }
@end

// ============================================================================
// Compiled Shader Artifact (SPH + SASS / QMD in GPU BO)
// ============================================================================
struct NnvCompiledStage {
    bool valid = false;
    bool fallback = false;
    NnvBoAlloc codeBo;
    uint32_t codeBytes = 0;
    uint32_t numGprs = 16;
    uint32_t inputCount = 0;
    uint32_t qmdWords[96]{};
    uint32_t qmdSizeB = 0;
    uint32_t smemSizeB = 0;
    uint32_t slmSize = 0;
    uint32_t crsSize = 0;
    uint32_t maxWarpsPerSm = 0;
    uint32_t imageblockSampleBytes = 0;
    uint32_t localSize[3]{1, 1, 1};
    NmNakVaryingLink outVaryings[NM_NAK_MAX_VARYING_LINKS]{};
    uint32_t outVaryingCount = 0;
};

static bool nnv_compile_function_stage(NNVDeviceState *state,
                                       NNVFunction *fn,
                                       const NmNakVaryingLink *vsVaryings,
                                       uint32_t vsVaryingCount,
                                       MTLLinkedFunctions *linkedFns,
                                       NnvCompiledStage *out) {
    memset(out, 0, sizeof(*out));
    if (!state || !state->_compiler || !fn || !fn->_metallibData || fn->_metallibData.length == 0) {
        out->fallback = true;
        return false;
    }
    std::vector<NmAirFuncConstValue> fcBuf;
    (void)nnv_extract_fc_values(fn, fcBuf);

    std::vector<NmAirLinkedFunction> linkedBuf;
    std::vector<std::vector<NmAirFuncConstValue>> linkedFcStorage;
    if (linkedFns) {
        NSArray<id<MTLFunction>> *lists[3] = {
            linkedFns.functions,
            linkedFns.privateFunctions,
            linkedFns.binaryFunctions,
        };
        for (NSArray<id<MTLFunction>> *arr : lists) {
            if (!arr) continue;
            for (id<MTLFunction> lfObj in arr) {
                if (![lfObj isKindOfClass:[NNVFunction class]]) continue;
                NNVFunction *lfn = (NNVFunction *)lfObj;
                if (!lfn->_metallibData || lfn->_metallibData.length == 0 || !lfn->_name) continue;
                linkedFcStorage.emplace_back();
                (void)nnv_extract_fc_values(lfn, linkedFcStorage.back());
                NmAirLinkedFunction entry = {};
                NSString *symName = (lfn->_specializedName && lfn->_specializedName.length > 0) ? lfn->_specializedName : lfn->_name;
                entry.symbol_name = symName.UTF8String;
                entry.entry_name = lfn->_name.UTF8String;
                entry.metallib_bytes = static_cast<const uint8_t *>(lfn->_metallibData.bytes);
                entry.metallib_size = lfn->_metallibData.length;
                if (!linkedFcStorage.back().empty()) {
                    entry.func_constants = linkedFcStorage.back().data();
                    entry.func_constant_count = static_cast<uint32_t>(linkedFcStorage.back().size());
                }
                linkedBuf.push_back(entry);
            }
        }
    }

    NmAirCompileRequest req = {};
    req.metallib_bytes = static_cast<const uint8_t *>(fn->_metallibData.bytes);
    req.metallib_size = fn->_metallibData.length;
    req.function_name = fn->_name ? fn->_name.UTF8String : nullptr;
    req.flags = NM_AIR_FLAG_SINGLE_SAMPLE;
    if (!fcBuf.empty()) {
        req.func_constants = fcBuf.data();
        req.func_constant_count = static_cast<uint32_t>(fcBuf.size());
    }
    if (!linkedBuf.empty()) {
        req.linked_functions = linkedBuf.data();
        req.linked_function_count = static_cast<uint32_t>(linkedBuf.size());
    }

    NmNakCompiledShader compiled = {};
    int cacheHit = 0;
    os_unfair_lock_lock(&state->_lock);
    gTlsCompilingFn = req.function_name;
    NmAirStatus st = nm_nak_compile_cached_linked(
        state->_compiler, state->_cacheDir, &req, vsVaryings, vsVaryingCount, &compiled, &cacheHit);
    gTlsCompilingFn = nullptr;
    uint64_t compIdx = ++state->_compileCount;
    if (st != NM_AIR_OK || !compiled.sass_bytes || compiled.sass_byte_count == 0) {
        uint64_t fb = ++state->_compileFallbackCount;
        os_unfair_lock_unlock(&state->_lock);
        if (fb <= 24U) {
            nnv_klog("AIR->NAK fallback #%llu fn=%s fcs=%zu st=%d err=%s",
                     (unsigned long long)fb, req.function_name ?: "<null>", fcBuf.size(), (int)st,
                     compiled.error_detail_utf8 ?: "");
        }
        nm_nak_shader_free(&compiled);
        out->fallback = true;
        return false;
    }

    size_t sphSize = compiled.meta.sph_size_b;
    size_t rawCodeBytes = sphSize + compiled.sass_byte_count;
    // NVIDIA shader I-cache prefetcher reads up to 2 KiB past shader end (Mesa nvk_device.c:330);
    // overallocate by +8 KiB zeroed guard bytes while reporting rawCodeBytes to PREFETCH.
    size_t totalBytes = nnv_align_up(rawCodeBytes + 8192ULL, kNnvPageSize4k);
    bool boOk = [state allocAndMapBo:totalBytes flags:kNnvMemCoherent needCpu:true out:&out->codeBo];
    if (boOk && out->codeBo.cpuMapped && out->codeBo.cpuAddr) {
        uint8_t *dst = reinterpret_cast<uint8_t *>(out->codeBo.cpuAddr);
        memset(dst, 0, totalBytes);
        if (sphSize > 0) {
            memcpy(dst, compiled.meta.sph_hdr, sphSize);
        }
        memcpy(dst + sphSize, compiled.sass_bytes, compiled.sass_byte_count);
        __asm__ volatile("dsb sy" ::: "memory");
        nnv_ffi_sync_bo(state->_hw, out->codeBo.handle, NNV_SYNC_FLAG_FOR_GPU, 0, totalBytes);
        out->valid = true;
        out->codeBytes = static_cast<uint32_t>(rawCodeBytes);
        out->numGprs = compiled.meta.num_gprs ? compiled.meta.num_gprs : 16U;
        out->inputCount = compiled.input_count;
        out->qmdSizeB = compiled.meta.qmd_size_b;
        out->smemSizeB = compiled.meta.smem_size;
        out->slmSize = compiled.meta.slm_size;
        out->crsSize = compiled.meta.crs_size;
        out->maxWarpsPerSm = compiled.meta.max_warps_per_sm;
        for (uint32_t bi = 0U; bi < compiled.binding_count && compiled.bindings; ++bi) {
            const NmAirBinding &b = compiled.bindings[bi];
            if (b.metal_index == 31U && b.buffer_size == 400U && b.type_size > 0U) {
                out->imageblockSampleBytes = b.type_size;
                break;
            }
        }
        memcpy(out->qmdWords, compiled.meta.qmd_template, sizeof(out->qmdWords));
        out->localSize[0] = compiled.meta.local_size[0] ? compiled.meta.local_size[0] : 1U;
        out->localSize[1] = compiled.meta.local_size[1] ? compiled.meta.local_size[1] : 1U;
        out->localSize[2] = compiled.meta.local_size[2] ? compiled.meta.local_size[2] : 1U;
        if (compiled.meta.stage == NM_AIR_STAGE_VERTEX && compiled.outputs) {
            uint32_t vc = 0U;
            for (uint32_t i = 0U; i < compiled.output_count && vc < NM_NAK_MAX_VARYING_LINKS; ++i) {
                if (compiled.outputs[i].name[0] != '\0' && compiled.outputs[i].location < 32U) {
                    out->outVaryings[vc].location = compiled.outputs[i].location;
                    memcpy(out->outVaryings[vc].tag, compiled.outputs[i].name, 64U);
                    out->outVaryings[vc].tag[63] = '\0';
                    ++vc;
                }
            }
            out->outVaryingCount = vc;
        }
    } else {
        out->fallback = true;
    }
    os_unfair_lock_unlock(&state->_lock);
    if (compIdx <= 24U) {
        nnv_klog("compiled #%llu fn=%s fcs=%zu hit=%d sass=%zuB gprs=%u in=%u vout=%u va=0x%llx",
                 (unsigned long long)compIdx, req.function_name ?: "<null>", fcBuf.size(), cacheHit,
                 compiled.sass_byte_count, out->numGprs, out->inputCount, out->outVaryingCount,
                 (unsigned long long)out->codeBo.gpuVa);
    }
    nm_nak_shader_free(&compiled);
    return out->valid;
}

// ============================================================================
// Pipeline / Sampler / DepthStencil / Fence / SharedEvent / Heap
// ============================================================================
@interface NNVRenderPipelineState : NNVObject {
@public
    __weak id _device;
    NNVDeviceState *_state;
    NnvCompiledStage _vs;
    NnvCompiledStage _fs;
    bool _blendEnable;
    uint32_t _blendColorOp;
    uint32_t _blendSrcRgb;
    uint32_t _blendDstRgb;
    uint32_t _blendAlphaOp;
    uint32_t _blendSrcA;
    uint32_t _blendDstA;
    uint32_t _colorWriteMask;
    uint32_t _streamStrides[32];
    uint32_t _streamDivisors[32];
    bool _streamValid[32];
    uint32_t _attribCount;
    NnvVertexAttribDesc _attribs[16];
}
- (instancetype)initWithState:(NNVDeviceState *)state descriptor:(MTLRenderPipelineDescriptor *)desc;
@end

@implementation NNVRenderPipelineState
+ (const char *)nnvRefClass { return "_MTLRenderPipelineState"; }
+ (const char *)nnvSecondaryRefClass { return "IOGPUMetalRenderPipelineState"; }
- (instancetype)initWithState:(NNVDeviceState *)state descriptor:(MTLRenderPipelineDescriptor *)desc {
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _colorWriteMask = 0xFU;
    if (desc) {
        _label = [desc.label copy];
        if ([desc.vertexFunction isKindOfClass:[NNVFunction class]]) {
            (void)nnv_compile_function_stage(state, (NNVFunction *)desc.vertexFunction,
                                             nullptr, 0U, desc.vertexLinkedFunctions, &_vs);
        }
        if ([desc.fragmentFunction isKindOfClass:[NNVFunction class]]) {
            (void)nnv_compile_function_stage(state, (NNVFunction *)desc.fragmentFunction,
                                             _vs.valid ? _vs.outVaryings : nullptr,
                                             _vs.valid ? _vs.outVaryingCount : 0U,
                                             desc.fragmentLinkedFunctions, &_fs);
        }
        MTLRenderPipelineColorAttachmentDescriptor *ca0 = desc.colorAttachments[0];
        if (ca0) {
            _blendEnable = ca0.blendingEnabled;
            _blendColorOp = nnv_blend_op_from_mtl(ca0.rgbBlendOperation);
            _blendSrcRgb = nnv_blend_factor_from_mtl(ca0.sourceRGBBlendFactor);
            _blendDstRgb = nnv_blend_factor_from_mtl(ca0.destinationRGBBlendFactor);
            _blendAlphaOp = nnv_blend_op_from_mtl(ca0.alphaBlendOperation);
            _blendSrcA = nnv_blend_factor_from_mtl(ca0.sourceAlphaBlendFactor);
            _blendDstA = nnv_blend_factor_from_mtl(ca0.destinationAlphaBlendFactor);
            uint32_t wm = 0U;
            if (ca0.writeMask & MTLColorWriteMaskRed) wm |= 0x1U;
            if (ca0.writeMask & MTLColorWriteMaskGreen) wm |= 0x2U;
            if (ca0.writeMask & MTLColorWriteMaskBlue) wm |= 0x4U;
            if (ca0.writeMask & MTLColorWriteMaskAlpha) wm |= 0x8U;
            _colorWriteMask = wm ? wm : 0xFU;
        }
        MTLVertexDescriptor *vd = desc.vertexDescriptor;
        if (vd) {
            for (NSUInteger i = 0; i < 31; ++i) {
                MTLVertexBufferLayoutDescriptor *lay = vd.layouts[i];
                if (lay && lay.stride > 0) {
                    _streamValid[i] = true;
                    _streamStrides[i] = static_cast<uint32_t>(lay.stride);
                    _streamDivisors[i] = (lay.stepFunction == MTLVertexStepFunctionPerInstance)
                        ? static_cast<uint32_t>(std::max<NSUInteger>(1, lay.stepRate))
                        : 0U;
                }
            }
            uint32_t ac = 0;
            for (NSUInteger i = 0; i < 16; ++i) {
                MTLVertexAttributeDescriptor *ad = vd.attributes[i];
                if (ad && ad.format != MTLVertexFormatInvalid && ad.bufferIndex < 31) {
                    _attribs[ac].location = static_cast<uint32_t>(i);
                    _attribs[ac].packed_format = nnv_pack_vertex_attrib(
                        ad.format, static_cast<uint32_t>(ad.bufferIndex), static_cast<uint32_t>(ad.offset));
                    ac++;
                }
            }
            _attribCount = ac;
        }
    }
    return self;
}
- (void)dealloc {
    if (_state) {
        os_unfair_lock_lock(&_state->_lock);
        [_state releaseBo:&_vs.codeBo];
        [_state releaseBo:&_fs.codeBo];
        os_unfair_lock_unlock(&_state->_lock);
    }
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024U; }
- (NSUInteger)threadExecutionWidth { return 32U; }
- (MTLResourceID)gpuResourceID { MTLResourceID r = { _globalTraceObjectID }; return r; }
- (uint64_t)uniqueIdentifier { return _globalTraceObjectID; }
- (NSUInteger)allocatedSize { return _vs.codeBo.bytes + _fs.codeBo.bytes; }
@end

@interface NNVComputePipelineState : NNVObject {
@public
    __weak id _device;
    NNVDeviceState *_state;
    NnvCompiledStage _cs;
}
- (instancetype)initWithState:(NNVDeviceState *)state function:(id<MTLFunction>)fn;
@end

@implementation NNVComputePipelineState
+ (const char *)nnvRefClass { return "_MTLComputePipelineState"; }
+ (const char *)nnvSecondaryRefClass { return "IOGPUMetalComputePipelineState"; }
- (instancetype)initWithState:(NNVDeviceState *)state function:(id<MTLFunction>)fn {
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    if ([fn isKindOfClass:[NNVFunction class]]) {
        (void)nnv_compile_function_stage(state, (NNVFunction *)fn, nullptr, 0U, nil, &_cs);
    }
    return self;
}
- (void)dealloc {
    if (_state) {
        os_unfair_lock_lock(&_state->_lock);
        [_state releaseBo:&_cs.codeBo];
        os_unfair_lock_unlock(&_state->_lock);
    }
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024U; }
- (NSUInteger)threadExecutionWidth { return 32U; }
- (NSUInteger)staticThreadgroupMemoryLength { return _cs.smemSizeB; }
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)dims {
    if (!_cs.imageblockSampleBytes || !dims.width || !dims.height || dims.depth > 1) return 0;
    uint64_t total = static_cast<uint64_t>(dims.width) * dims.height * _cs.imageblockSampleBytes;
    return static_cast<NSUInteger>((total + 15ULL) & ~15ULL);
}
- (MTLResourceID)gpuResourceID { MTLResourceID r = { _globalTraceObjectID }; return r; }
- (uint64_t)uniqueIdentifier { return _globalTraceObjectID; }
- (NSUInteger)allocatedSize { return _cs.codeBo.bytes; }
@end

@interface NNVSamplerState : NNVObject {
@public
    __weak id _device;
    bool _normalizedCoords;
    bool _linearFilter;
}
@end
@implementation NNVSamplerState
+ (const char *)nnvRefClass { return "_MTLSamplerState"; }
+ (const char *)nnvSecondaryRefClass { return "IOGPUMetalSamplerState"; }
- (id<MTLDevice>)device { return _device; }
- (MTLResourceID)gpuResourceID { MTLResourceID r = { _globalTraceObjectID }; return r; }
- (uint64_t)uniqueIdentifier { return _globalTraceObjectID; }
@end

@interface NNVDepthStencilState : NNVObject {
@public
    __weak id _device;
}
@end
@implementation NNVDepthStencilState
+ (const char *)nnvRefClass { return "_MTLDepthStencilState"; }
+ (const char *)nnvSecondaryRefClass { return "IOGPUMetalDepthStencilState"; }
- (id<MTLDevice>)device { return _device; }
- (MTLResourceID)gpuResourceID { MTLResourceID r = { _globalTraceObjectID }; return r; }
- (uint64_t)uniqueIdentifier { return _globalTraceObjectID; }
@end

@interface NNVFence : NNVObject {
@public
    __weak id _device;
}
@end
@implementation NNVFence
+ (const char *)nnvRefClass { return "IOGPUMetalFence"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLFence"; }
- (id<MTLDevice>)device { return _device; }
@end

@protocol NNVIOSurfaceSharedEventProtocol <NSObject>
- (instancetype)initWithOptions:(uint64_t)options;
- (instancetype)initWithMachPort:(mach_port_t)machPort;
- (mach_port_t)eventPort;
- (uint64_t)signaledValue;
- (void)setSignaledValue:(uint64_t)value;
- (uint64_t)globalTraceObjectID;
@end

@interface MTLSharedEventHandle (NNVSharedEventHandleSPI)
- (instancetype)initWithSharedEvent:(id)event;
- (mach_port_t)eventPort;
@end

@interface NNVSharedEventListenerEntry : NSObject {
@public
    uint64_t _targetValue;
    dispatch_queue_t _queue;
    MTLSharedEventNotificationBlock _block;
}
@end
@implementation NNVSharedEventListenerEntry
@end

@interface NNVSharedEvent : NNVObject {
@public
    __weak id _device;
    os_unfair_lock _lock;
    uint64_t _signaledValue;
    NSMutableArray<NNVSharedEventListenerEntry *> *_listeners;
    id _ioSurfaceSharedEvent;
}
- (instancetype)initWithIOSurfaceSharedEvent:(id)iosEv;
- (mach_port_t)eventPort;
- (uint64_t)labelTraceID;
- (MTLSharedEventHandle *)newSharedEventHandle;
@end
@implementation NNVSharedEvent
+ (const char *)nnvRefClass { return "IOGPUMetalSharedEvent"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLSharedEvent"; }
- (instancetype)initWithIOSurfaceSharedEvent:(id)iosEv {
    self = [super init];
    if (!self) return nil;
    _lock = OS_UNFAIR_LOCK_INIT;
    _listeners = [[NSMutableArray alloc] init];
    if (iosEv) {
        _ioSurfaceSharedEvent = iosEv;
    } else {
        Class cls = NSClassFromString(@"IOSurfaceSharedEvent");
        if (cls) {
            _ioSurfaceSharedEvent = [[cls alloc] init];
        }
    }
    if (_ioSurfaceSharedEvent && [_ioSurfaceSharedEvent respondsToSelector:@selector(signaledValue)]) {
        _signaledValue = [(id<NNVIOSurfaceSharedEventProtocol>)_ioSurfaceSharedEvent signaledValue];
    }
    return self;
}
- (instancetype)init {
    return [self initWithIOSurfaceSharedEvent:nil];
}
- (id<MTLDevice>)device { return _device; }
- (mach_port_t)eventPort {
    if (_ioSurfaceSharedEvent && [_ioSurfaceSharedEvent respondsToSelector:@selector(eventPort)]) {
        return [(id<NNVIOSurfaceSharedEventProtocol>)_ioSurfaceSharedEvent eventPort];
    }
    return MACH_PORT_NULL;
}
- (uint64_t)labelTraceID {
    if (_ioSurfaceSharedEvent && [_ioSurfaceSharedEvent respondsToSelector:@selector(globalTraceObjectID)]) {
        return [(id<NNVIOSurfaceSharedEventProtocol>)_ioSurfaceSharedEvent globalTraceObjectID];
    }
    return _globalTraceObjectID;
}
- (id)IOSurfaceSharedEvent { return _ioSurfaceSharedEvent; }
- (BOOL)supportsRollback { return NO; }
- (MTLSharedEventHandle *)newSharedEventHandle {
    if ([self eventPort] == MACH_PORT_NULL) return nil;
    Class cls = NSClassFromString(@"MTLSharedEventHandle");
    if (!cls || ![cls instancesRespondToSelector:@selector(initWithSharedEvent:)]) return nil;
    return [[cls alloc] initWithSharedEvent:self];
}
- (uint64_t)signaledValue {
    uint64_t iosVal = 0ULL;
    if (_ioSurfaceSharedEvent && [_ioSurfaceSharedEvent respondsToSelector:@selector(signaledValue)]) {
        iosVal = [(id<NNVIOSurfaceSharedEventProtocol>)_ioSurfaceSharedEvent signaledValue];
    }
    os_unfair_lock_lock(&_lock);
    if (iosVal > _signaledValue) _signaledValue = iosVal;
    uint64_t v = _signaledValue;
    os_unfair_lock_unlock(&_lock);
    return v;
}
- (void)setSignaledValue:(uint64_t)v {
    NSMutableArray<NNVSharedEventListenerEntry *> *toFire = nil;
    os_unfair_lock_lock(&_lock);
    if (v > _signaledValue) _signaledValue = v;
    uint64_t firedVal = _signaledValue;
    if (_listeners.count > 0) {
        toFire = [[NSMutableArray alloc] init];
        NSMutableArray<NNVSharedEventListenerEntry *> *remaining = [[NSMutableArray alloc] init];
        for (NNVSharedEventListenerEntry *entry in _listeners) {
            if (firedVal >= entry->_targetValue) {
                [toFire addObject:entry];
            } else {
                [remaining addObject:entry];
            }
        }
        _listeners = remaining;
    }
    os_unfair_lock_unlock(&_lock);

    if (_ioSurfaceSharedEvent && [_ioSurfaceSharedEvent respondsToSelector:@selector(setSignaledValue:)]) {
        id<NNVIOSurfaceSharedEventProtocol> iosEv = (id<NNVIOSurfaceSharedEventProtocol>)_ioSurfaceSharedEvent;
        if (firedVal > [iosEv signaledValue]) {
            [iosEv setSignaledValue:firedVal];
        }
    }
    for (NNVSharedEventListenerEntry *entry in toFire) {
        dispatch_queue_t q = entry->_queue ?: dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
        MTLSharedEventNotificationBlock blk = entry->_block;
        if (blk) {
            dispatch_async(q, ^{ blk((id<MTLSharedEvent>)self, firedVal); });
        }
    }
}
- (void)notifyListener:(MTLSharedEventListener *)listener atValue:(uint64_t)value block:(MTLSharedEventNotificationBlock)block {
    if (!block) return;
    dispatch_queue_t q = (listener && listener.dispatchQueue)
        ? listener.dispatchQueue
        : dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    uint64_t cur = [self signaledValue];
    if (cur >= value) {
        MTLSharedEventNotificationBlock copy = [block copy];
        dispatch_async(q, ^{ copy((id<MTLSharedEvent>)self, cur); });
        return;
    }
    NNVSharedEventListenerEntry *entry = [[NNVSharedEventListenerEntry alloc] init];
    entry->_targetValue = value;
    entry->_queue = q;
    entry->_block = [block copy];
    os_unfair_lock_lock(&_lock);
    [_listeners addObject:entry];
    os_unfair_lock_unlock(&_lock);
}
@end

@interface NNVArchitecture : NNVObject
- (NSString *)name;
- (int32_t)cpuType;
- (int32_t)cpuSubtype;
- (int32_t)subType;
- (int32_t)type;
- (NSString *)revision;
- (uint32_t)version;
- (id)copyWithZone:(NSZone *)zone;
@end

@implementation NNVArchitecture
- (NSString *)name { return @"nvidia_ga10b"; }
- (int32_t)cpuType { return 0x0100000c; }
- (int32_t)cpuSubtype { return 0; }
- (int32_t)subType { return 0; }
- (int32_t)type { return 0x0100000c; }
- (NSString *)revision { return @"sm_87"; }
- (uint32_t)version { return 87; }
- (id)copyWithZone:(NSZone *)zone { return self; }
+ (const char *)nnvRefClass { return "MTLArchitecture"; }
@end

@interface NNVHeap : NNVObject {
@public
    __weak id _device;
    NNVDeviceState *_state;
    NSUInteger _size;
    MTLStorageMode _storageMode;
    MTLCPUCacheMode _cpuCacheMode;
    MTLHazardTrackingMode _hazardTrackingMode;
    MTLResourceOptions _resourceOptions;
    MTLHeapType _type;
}
@end
@implementation NNVHeap
+ (const char *)nnvRefClass { return "IOGPUMetalHeap"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLHeap"; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)size { return _size; }
- (NSUInteger)allocatedSize { return _size; }
- (NSUInteger)usedSize { return 0; }
- (NSUInteger)currentAllocatedSize { return _size; }
- (uint64_t)gpuAddress { return 0ULL; }
- (MTLStorageMode)storageMode { return _storageMode; }
- (MTLCPUCacheMode)cpuCacheMode { return _cpuCacheMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _resourceOptions; }
- (MTLResourceOptions)unfilteredResourceOptions { return _resourceOptions; }
- (MTLHeapType)type { return _type; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (NSUInteger)protectionOptions { return 0; }
- (void)setProtectionOptions:(NSUInteger)opts {}
- (void)setResponsibleProcess:(int)pid {}
- (int)responsibleProcess { return 0; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment { return _size; }
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    NNVBuffer *b = [[NNVBuffer alloc] initWithState:_state length:length options:options initialBytes:nullptr];
    if (b) b->_heap = (id<MTLHeap>)self;
    return b;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(NSUInteger)offset {
    (void)offset;
    return [self newBufferWithLength:length options:options];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options atOffset:(NSUInteger)offset {
    return [self newBufferWithLength:length options:options offset:offset];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc {
    NNVTexture *t = [[NNVTexture alloc] initWithState:_state descriptor:desc];
    if (t) t->_heap = (id<MTLHeap>)self;
    return t;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset {
    (void)offset;
    return [self newTextureWithDescriptor:desc];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc atOffset:(NSUInteger)offset {
    return [self newTextureWithDescriptor:desc offset:offset];
}
@end

@interface NNVResidencySet : NNVObject {
@public
    __weak id _device;
    NSMutableOrderedSet *_pending;
    NSArray *_committed;
}
@end
@implementation NNVResidencySet
+ (const char *)nnvRefClass { return "IOGPUMetalResidencySet"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLResidencySet"; }
- (instancetype)init {
    self = [super init];
    if (self) {
        _pending = [[NSMutableOrderedSet alloc] init];
        _committed = @[];
    }
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (uint64_t)allocatedSize { return 0; }
- (NSUInteger)allocationCount { return _committed.count; }
- (NSArray<id<MTLAllocation>> *)allAllocations { return _committed ?: @[]; }
- (void)addAllocation:(id<MTLAllocation>)allocation {
    if (allocation) [_pending addObject:allocation];
}
- (void)addAllocations:(const id<MTLAllocation> *)allocations count:(NSUInteger)count {
    if (!allocations) return;
    for (NSUInteger i = 0; i < count; ++i) {
        if (allocations[i]) [_pending addObject:allocations[i]];
    }
}
- (void)removeAllocation:(id<MTLAllocation>)allocation {
    if (allocation) [_pending removeObject:allocation];
}
- (void)removeAllocations:(const id<MTLAllocation> *)allocations count:(NSUInteger)count {
    if (!allocations) return;
    for (NSUInteger i = 0; i < count; ++i) {
        if (allocations[i]) [_pending removeObject:allocations[i]];
    }
}
- (void)removeAllAllocations { [_pending removeAllObjects]; }
- (BOOL)containsAllocation:(id<MTLAllocation>)allocation {
    return allocation ? [_pending containsObject:allocation] : NO;
}
- (void)requestResidency {}
- (void)endResidency {}
- (void)commit { _committed = _pending.array ?: @[]; }
@end

// ============================================================================
// Command Buffer & Encoders (real NVC797 / NVC7C0 / NVC7B5 GPU submission)
// ============================================================================
@class NNVCommandQueue;
@class NNVCommandBuffer;

@interface NNVRenderCommandEncoder : NNVObject {
@public
    __weak NNVCommandBuffer *_cmdBuf;
    NNVDeviceState *_state;
    NNVTexture *_colorTarget;
    bool _doClear;
    MTLClearColor _clearColor;
    NNVRenderPipelineState *_pipeline;
    NNVBuffer *_vsBuffers[32];
    NSUInteger _vsOffsets[32];
    uint64_t _vsInlineVa[32];
    uint32_t _vsInlineLen[32];
    NNVBuffer *_fsBuffers[32];
    NSUInteger _fsOffsets[32];
    uint64_t _fsInlineVa[32];
    uint32_t _fsInlineLen[32];
    NNVTexture *_vsTextures[NM_NAK_CB0_MAX_TEX_SLOTS];
    NNVTexture *_fsTextures[NM_NAK_CB0_MAX_TEX_SLOTS];
    NNVSamplerState *_vsSamplers[16];
    NNVSamplerState *_fsSamplers[16];
    bool _hasViewport;
    MTLViewport _viewport;
    bool _hasScissor;
    MTLScissorRect _scissor;
    uint32_t _drawCount;
    bool _usingRtShadow;
    bool _rtShadowLoaded;
    bool _clearEmitted;
    bool _ended;
}
- (instancetype)initWithCommandBuffer:(NNVCommandBuffer *)cb descriptor:(MTLRenderPassDescriptor *)desc;
@end

@interface NNVComputeCommandEncoder : NNVObject {
@public
    __weak NNVCommandBuffer *_cmdBuf;
    NNVDeviceState *_state;
    NNVComputePipelineState *_pipeline;
    NNVBuffer *_buffers[32];
    NSUInteger _offsets[32];
    uint64_t _inlineVa[32];
    uint32_t _inlineLen[32];
    NNVTexture *_textures[NM_NAK_CB0_MAX_TEX_SLOTS];
    NNVSamplerState *_samplers[16];
    NSUInteger _imageblockWidth;
    NSUInteger _imageblockHeight;
    NSUInteger _tgMemLengths[32];
    bool _ended;
}
- (instancetype)initWithCommandBuffer:(NNVCommandBuffer *)cb;
@end

@interface NNVBlitCommandEncoder : NNVObject {
@public
    __weak NNVCommandBuffer *_cmdBuf;
    NNVDeviceState *_state;
    bool _ended;
}
- (instancetype)initWithCommandBuffer:(NNVCommandBuffer *)cb;
@end

@interface NNVCommandBuffer : NNVObject {
@public
    NNVCommandQueue *_queue;
    NNVDeviceState *_state;
    MTLCommandBufferStatus _status;
    NSMutableArray<void (^)(id<MTLCommandBuffer>)> *_scheduledHandlers;
    NSMutableArray<void (^)(id<MTLCommandBuffer>)> *_completedHandlers;
    NSMutableArray<id<MTLDrawable>> *_drawables;
    std::vector<NnvBoAlloc> _touchedImports;
    NSMutableArray<NSDictionary *> *_pendingSignals;
    NSMutableDictionary *_userDict;
    bool _anyGpuWork;
    bool _lastWaitOk;
    uint64_t _lastSemValue;
}
- (instancetype)initWithQueue:(NNVCommandQueue *)queue;
- (void)recordImportedBo:(const NnvBoAlloc &)bo;
- (void)submitWords:(const uint32_t *)words count:(uint32_t)count useGr:(bool)useGr semVal:(uint64_t)semVal;
@end

@implementation NNVRenderCommandEncoder
+ (const char *)nnvRefClass { return "IOGPUMetalRenderCommandEncoder"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLRenderCommandEncoder"; }
- (instancetype)initWithCommandBuffer:(NNVCommandBuffer *)cb descriptor:(MTLRenderPassDescriptor *)desc {
    self = [super init];
    if (!self) return nil;
    _cmdBuf = cb;
    _state = cb ? cb->_state : nil;
    if (desc && desc.colorAttachments[0]) {
        MTLRenderPassColorAttachmentDescriptor *ca = desc.colorAttachments[0];
        if ([ca.texture isKindOfClass:[NNVTexture class]]) {
            _colorTarget = (NNVTexture *)ca.texture;
        }
        _doClear = (ca.loadAction == MTLLoadActionClear);
        _clearColor = ca.clearColor;
    }
    return self;
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if ([pipelineState isKindOfClass:[NNVRenderPipelineState class]]) {
        _pipeline = (NNVRenderPipelineState *)pipelineState;
    }
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        _vsBuffers[index] = [buffer isKindOfClass:[NNVBuffer class]] ? (NNVBuffer *)buffer : nil;
        _vsOffsets[index] = offset;
        _vsInlineVa[index] = 0;
        _vsInlineLen[index] = 0;
    }
}
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) _vsOffsets[index] = offset;
}
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!_state || !bytes || length == 0 || index >= 32) return;
    uint64_t va = 0;
    void *cpu = nullptr;
    os_unfair_lock_lock(&_state->_lock);
    bool ok = [_state allocUploadLocked:length align:16 outVa:&va outCpu:&cpu];
    os_unfair_lock_unlock(&_state->_lock);
    if (ok && cpu) {
        memcpy(cpu, bytes, length);
        __asm__ volatile("dsb sy" ::: "memory");
        _vsBuffers[index] = nil;
        _vsOffsets[index] = 0;
        _vsInlineVa[index] = va;
        _vsInlineLen[index] = static_cast<uint32_t>(length);
    }
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        _fsBuffers[index] = [buffer isKindOfClass:[NNVBuffer class]] ? (NNVBuffer *)buffer : nil;
        _fsOffsets[index] = offset;
        _fsInlineVa[index] = 0;
        _fsInlineLen[index] = 0;
    }
}
- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) _fsOffsets[index] = offset;
}
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!_state || !bytes || length == 0 || index >= 32) return;
    uint64_t va = 0;
    void *cpu = nullptr;
    os_unfair_lock_lock(&_state->_lock);
    bool ok = [_state allocUploadLocked:length align:16 outVa:&va outCpu:&cpu];
    os_unfair_lock_unlock(&_state->_lock);
    if (ok && cpu) {
        memcpy(cpu, bytes, length);
        __asm__ volatile("dsb sy" ::: "memory");
        _fsBuffers[index] = nil;
        _fsOffsets[index] = 0;
        _fsInlineVa[index] = va;
        _fsInlineLen[index] = static_cast<uint32_t>(length);
    }
}
- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < NM_NAK_CB0_MAX_TEX_SLOTS) _vsTextures[index] = [texture isKindOfClass:[NNVTexture class]] ? (NNVTexture *)texture : nil;
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < NM_NAK_CB0_MAX_TEX_SLOTS) _fsTextures[index] = [texture isKindOfClass:[NNVTexture class]] ? (NNVTexture *)texture : nil;
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < 16) _vsSamplers[index] = [sampler isKindOfClass:[NNVSamplerState class]] ? (NNVSamplerState *)sampler : nil;
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp;
    [self setVertexSamplerState:sampler atIndex:index];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < 16) _fsSamplers[index] = [sampler isKindOfClass:[NNVSamplerState class]] ? (NNVSamplerState *)sampler : nil;
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp;
    [self setFragmentSamplerState:sampler atIndex:index];
}
- (void)setViewport:(MTLViewport)viewport {
    _hasViewport = true;
    _viewport = viewport;
}
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    if (viewports && count > 0) [self setViewport:viewports[0]];
}
- (void)setScissorRect:(MTLScissorRect)rect {
    _hasScissor = true;
    _scissor = rect;
}
- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    if (scissorRects && count > 0) [self setScissorRect:scissorRects[0]];
}
- (void)setVertexBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexBuffer:(buffers ? buffers[i] : nil) offset:(offsets ? offsets[i] : 0) atIndex:(range.location + i)];
    }
}
- (void)setFragmentBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentBuffer:(buffers ? buffers[i] : nil) offset:(offsets ? offsets[i] : 0) atIndex:(range.location + i)];
    }
}
- (void)setVertexTextures:(const id<MTLTexture> *)textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexTexture:(textures ? textures[i] : nil) atIndex:(range.location + i)];
    }
}
- (void)setFragmentTextures:(const id<MTLTexture> *)textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentTexture:(textures ? textures[i] : nil) atIndex:(range.location + i)];
    }
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> *)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexSamplerState:(samplers ? samplers[i] : nil) atIndex:(range.location + i)];
    }
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> *)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentSamplerState:(samplers ? samplers[i] : nil) atIndex:(range.location + i)];
    }
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range {
    [self setVertexSamplerStates:samplers withRange:range];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range {
    [self setFragmentSamplerStates:samplers withRange:range];
}
- (void)fillCb0:(uint32_t *)cb0
        buffers:(NNVBuffer *const *)bufs
        offsets:(const NSUInteger *)offs
       inlineVa:(const uint64_t *)inVas
      inlineLen:(const uint32_t *)inLens
       textures:(NNVTexture *const *)texs
       samplers:(NNVSamplerState *const *)samps {
    uint64_t zeroVa = _state->_scratchZeroBo.gpuVa;
    memset(cb0, 0, NM_NAK_CB0_ROOT_SIZE_BYTES);
    for (uint32_t i = 0; i < NM_NAK_CB0_MAX_BUF_SLOTS; ++i) {
        uint64_t va = zeroVa;
        uint32_t sz = 262144U;
        if (inVas[i] != 0) {
            va = inVas[i];
            sz = std::max<uint32_t>(inLens[i], 16U);
        } else if (bufs[i] && bufs[i]->_bo.gpuVa != 0 && offs[i] < bufs[i]->_bo.bytes) {
            if (bufs[i]->_bo.handle != 0 && _state) {
                [_state syncBo:&bufs[i]->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            va = bufs[i]->_bo.gpuVa + offs[i];
            sz = static_cast<uint32_t>(std::min<uint64_t>(bufs[i]->_bo.bytes - offs[i], 0xFFFFFFFFULL));
        }
        cb0[i * 4 + 0] = static_cast<uint32_t>(va);
        cb0[i * 4 + 1] = static_cast<uint32_t>(va >> 32);
        cb0[i * 4 + 2] = sz;
        cb0[i * 4 + 3] = 0U;
    }
    // Texture descriptors at NM_NAK_CB0_TEX_OFFSET (528, dword 132), 16 bytes each (slots 0..127).
    for (uint32_t i = 0; i < NM_NAK_CB0_MAX_TEX_SLOTS; ++i) {
        NNVTexture *t = texs[i];
        if (!t) continue;
        uint64_t va = [t effectiveGpuVa];
        if (va == 0) continue;
        if (t->_bo.handle != 0 && _state) {
            if (_cmdBuf) [_cmdBuf recordImportedBo:t->_bo];
            [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint32_t flags = 0U;
        if (i < 16U && samps[i]) {
            if (!samps[i]->_normalizedCoords) flags |= 1U;
            if (samps[i]->_linearFilter) flags |= 2U;
        }
        uint32_t fmt = nnv_tex_fmt_code(t->_pixelFormat);
        uint32_t d = (NM_NAK_CB0_TEX_OFFSET / 4U) + i * 4U;
        cb0[d + 0] = static_cast<uint32_t>(va);
        cb0[d + 1] = static_cast<uint32_t>(va >> 32);
        cb0[d + 2] = (static_cast<uint32_t>(t->_width) & 0xFFFFU) |
                     ((static_cast<uint32_t>(t->_height) & 0xFFFFU) << 16U);
        cb0[d + 3] = (static_cast<uint32_t>(t->_bytesPerRow) & 0xFFFFFU) |
                     ((fmt & 0x3FU) << 20U) |
                     ((flags & 0x3FU) << 26U);
    }
    // Sampler flags at NM_NAK_CB0_SAMPLER_OFFSET (2720, dword 680..695, bit31=valid).
    const uint32_t smpBase = NM_NAK_CB0_SAMPLER_OFFSET / 4U;
    for (uint32_t s = 0; s < 16U; ++s) {
        if (samps[s]) {
            cb0[smpBase + s] = (1U << 31U) |
                               (!samps[s]->_normalizedCoords ? 1U : 0U) |
                               (samps[s]->_linearFilter ? 2U : 0U);
        }
    }
}
- (void)emitCeCopy2dSrc:(uint64_t)srcVa
               srcPitch:(uint32_t)srcPitch
                    dst:(uint64_t)dstVa
               dstPitch:(uint32_t)dstPitch
               rowBytes:(uint32_t)rowBytes
                   rows:(uint32_t)rows {
    if (!_state || !_state->_hasCeCh || !_cmdBuf || srcVa == 0 || dstVa == 0 || rowBytes == 0 || rows == 0) {
        return;
    }
    uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
    os_unfair_lock_lock(&_state->_lock);
    uint64_t semVal = 0, semVa = 0;
    [_state allocFenceForGrLocked:false outVal:&semVal outVa:&semVa];
    os_unfair_lock_unlock(&_state->_lock);
    uint32_t words[64];
    uint32_t wordCount = 0;
    if (nnv_ffi_encode_ce_copy_2d_and_sem64(
            words, 64, clsCe, srcVa, srcPitch, dstVa, dstPitch,
            rowBytes, rows, semVa, semVal, &wordCount) == 0 && wordCount > 0) {
        [_cmdBuf submitWords:words count:wordCount useGr:false semVal:semVal];
    }
}
- (void)emitCeClearTarget:(NNVTexture *)tex va:(uint64_t)va pitch:(uint32_t)pitch {
    if (!_state || !tex || va == 0 || pitch == 0 || tex->_width == 0 || tex->_height == 0) {
        return;
    }
    uint32_t bpp = 0U, constA = 0U, constB = 0U;
    if (nnv_pack_clear_pixel(tex->_pixelFormat, _clearColor, &bpp, &constA, &constB) &&
        _state->_hasCeCh && _cmdBuf) {
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        os_unfair_lock_lock(&_state->_lock);
        uint64_t semVal = 0, semVa = 0;
        [_state allocFenceForGrLocked:false outVal:&semVal outVa:&semVa];
        os_unfair_lock_unlock(&_state->_lock);
        uint32_t words[64];
        uint32_t wordCount = 0;
        if (nnv_ffi_encode_ce_fill_2d_and_sem64(
                words, 64, clsCe, va, pitch,
                static_cast<uint32_t>(tex->_width), static_cast<uint32_t>(tex->_height),
                bpp, constA, constB, semVa, semVal, &wordCount) == 0 && wordCount > 0) {
            [_cmdBuf submitWords:words count:wordCount useGr:false semVal:semVal];
            return;
        }
    }
    // Fallback for 16-byte RGBA32Float (or if CE channel unavailable): CPU row fill + GPU sync.
    if (tex->_cpuBase && tex->_pixelFormat == MTLPixelFormatRGBA32Float) {
        float px[4] = {
            static_cast<float>(_clearColor.red),
            static_cast<float>(_clearColor.green),
            static_cast<float>(_clearColor.blue),
            static_cast<float>(_clearColor.alpha),
        };
        uint8_t *base = static_cast<uint8_t *>(tex->_cpuBase) + tex->_boOffset;
        for (NSUInteger y = 0; y < tex->_height; ++y) {
            float *row = reinterpret_cast<float *>(base + y * tex->_bytesPerRow);
            for (NSUInteger x = 0; x < tex->_width; ++x) {
                memcpy(row + x * 4U, px, sizeof(px));
            }
        }
        if (tex->_bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            [_state syncBo:&tex->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
    }
}
- (void)encodeDraw:(MTLPrimitiveType)primitiveType
         isIndexed:(bool)isIndexed
           ibVa:(uint64_t)ibVa
           ibSize:(uint32_t)ibSize
           ibFmt:(uint32_t)ibFmt
         firstElem:(uint32_t)firstElem
         elemCount:(uint32_t)elemCount
     instanceCount:(uint32_t)instanceCount
        baseVertex:(int32_t)baseVertex
      baseInstance:(uint32_t)baseInstance {
    if (!_state || !_colorTarget || _ended) return;
    _drawCount++;
    uint64_t origRtVa = [_colorTarget effectiveGpuVa];
    if (origRtVa == 0 || !_state->_hasGrCh) return;

    if (_colorTarget->_bo.imported && _cmdBuf) {
        [_cmdBuf recordImportedBo:_colorTarget->_bo];
        if (_drawCount == 1U) {
            [_state syncBo:&_colorTarget->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
    }
    if (_drawCount == 1U) {
        for (uint32_t ti = 0; ti < NM_NAK_CB0_MAX_TEX_SLOTS; ++ti) {
            if (_vsTextures[ti] && _vsTextures[ti]->_bo.imported) {
                if (_cmdBuf) [_cmdBuf recordImportedBo:_vsTextures[ti]->_bo];
                [_state syncBo:&_vsTextures[ti]->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            if (_fsTextures[ti] && _fsTextures[ti]->_bo.imported) {
                if (_cmdBuf) [_cmdBuf recordImportedBo:_fsTextures[ti]->_bo];
                [_state syncBo:&_fsTextures[ti]->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
        }
    }
    if (_drawCount == 1U && [_colorTarget needsRenderTargetShadow] && [_colorTarget ensureRenderTargetShadow]) {
        _usingRtShadow = true;
    }
    if (_usingRtShadow && !_doClear && !_rtShadowLoaded) {
        [self emitCeCopy2dSrc:origRtVa
                     srcPitch:static_cast<uint32_t>(_colorTarget->_bytesPerRow)
                          dst:_colorTarget->_rtShadowBo.gpuVa
                     dstPitch:static_cast<uint32_t>(_colorTarget->_rtShadowPitch)
                     rowBytes:static_cast<uint32_t>(_colorTarget->_bytesPerRow)
                         rows:static_cast<uint32_t>(_colorTarget->_height)];
        _rtShadowLoaded = true;
    }
    uint64_t rtVa = _usingRtShadow ? _colorTarget->_rtShadowBo.gpuVa : origRtVa;
    uint32_t rtPitch = _usingRtShadow ? static_cast<uint32_t>(_colorTarget->_rtShadowPitch)
                                      : static_cast<uint32_t>(_colorTarget->_bytesPerRow);
    // Avoid 3D CLEAR_SURFACE (0x19d0) on pitch-linear surfaces; clear via CE NVC7B5 2D remap fill.
    if (_doClear && !_clearEmitted) {
        [self emitCeClearTarget:_colorTarget va:rtVa pitch:rtPitch];
        _clearEmitted = true;
    }

    uint64_t vsVa = (_pipeline && _pipeline->_vs.valid) ? _pipeline->_vs.codeBo.gpuVa : 0ULL;
    uint64_t fsVa = (_pipeline && _pipeline->_fs.valid) ? _pipeline->_fs.codeBo.gpuVa : 0ULL;
    static std::atomic<uint32_t> sDrawLog{0};
    uint32_t dIdx = sDrawLog.fetch_add(1, std::memory_order_relaxed);
    if (!vsVa || !fsVa || elemCount == 0U || instanceCount == 0U) {
        if (dIdx < 24U) {
            nnv_klog("draw #%u SKIP rt=%ux%u vs=0x%llx fs=0x%llx cnt=%u inst=%u idx=%d",
                     dIdx + 1U, static_cast<unsigned>(_colorTarget->_width),
                     static_cast<unsigned>(_colorTarget->_height),
                     (unsigned long long)vsVa, (unsigned long long)fsVa,
                     elemCount, instanceCount, isIndexed ? 1 : 0);
        }
        return;
    }

    uint64_t vsCb0Va = 0, fsCb0Va = 0;
    void *vsCb0Cpu = nullptr, *fsCb0Cpu = nullptr;
    os_unfair_lock_lock(&_state->_lock);
    bool upOk = [_state allocUploadLocked:NM_NAK_CB0_ROOT_SIZE_BYTES align:256 outVa:&vsCb0Va outCpu:&vsCb0Cpu] &&
                [_state allocUploadLocked:NM_NAK_CB0_ROOT_SIZE_BYTES align:256 outVa:&fsCb0Va outCpu:&fsCb0Cpu];
    uint64_t semVal = 0, semVa = 0;
    [_state allocFenceForGrLocked:true outVal:&semVal outVa:&semVa];
    os_unfair_lock_unlock(&_state->_lock);

    if (upOk && vsCb0Cpu && fsCb0Cpu) {
        [self fillCb0:static_cast<uint32_t *>(vsCb0Cpu)
              buffers:_vsBuffers offsets:_vsOffsets inlineVa:_vsInlineVa inlineLen:_vsInlineLen
             textures:_vsTextures samplers:_vsSamplers];
        uint32_t *fsCb0Words = static_cast<uint32_t *>(fsCb0Cpu);
        [self fillCb0:fsCb0Words
              buffers:_fsBuffers offsets:_fsOffsets inlineVa:_fsInlineVa inlineLen:_fsInlineLen
             textures:_fsTextures samplers:_fsSamplers];
        // Populate [[color(0)]] framebuffer-fetch descriptor at NM_NAK_CB0_FB_FETCH_OFFSET.
        uint32_t fbd = NM_NAK_CB0_FB_FETCH_OFFSET / 4U;
        uint32_t fbFmt = nnv_tex_fmt_code(_colorTarget->_pixelFormat);
        fsCb0Words[fbd + 0] = static_cast<uint32_t>(rtVa);
        fsCb0Words[fbd + 1] = static_cast<uint32_t>(rtVa >> 32);
        fsCb0Words[fbd + 2] = (static_cast<uint32_t>(_colorTarget->_width) & 0xFFFFU) |
                              ((static_cast<uint32_t>(_colorTarget->_height) & 0xFFFFU) << 16U);
        fsCb0Words[fbd + 3] = (rtPitch & 0xFFFFFU) | ((fbFmt & 0x3FU) << 20U);
        __asm__ volatile("dsb sy" ::: "memory");
    }

    NnvDraw3dParams p = {};
    p.class_3d = _state->_caps.class_3d ? _state->_caps.class_3d : kNnvClass3d;
    p.hw_fmt = nnv_hw_color_fmt(_colorTarget->_pixelFormat);
    p.rt_va = rtVa;
    p.pitch_bytes = rtPitch;
    p.width = static_cast<uint32_t>(_colorTarget->_width);
    p.height = static_cast<uint32_t>(_colorTarget->_height);
    p.color_write_mask = _pipeline ? _pipeline->_colorWriteMask : 0xFU;
    if (_hasViewport) {
        p.vp_x = static_cast<float>(_viewport.originX);
        p.vp_y = static_cast<float>(_viewport.originY);
        p.vp_w = static_cast<float>(_viewport.width);
        p.vp_h = static_cast<float>(_viewport.height);
        p.vp_znear = static_cast<float>(_viewport.znear);
        p.vp_zfar = static_cast<float>(_viewport.zfar);
    }
    if (_hasScissor) {
        p.sc_x = static_cast<uint32_t>(_scissor.x);
        p.sc_y = static_cast<uint32_t>(_scissor.y);
        p.sc_w = static_cast<uint32_t>(_scissor.width);
        p.sc_h = static_cast<uint32_t>(_scissor.height);
    }
    p.do_clear = 0;
    p.clear_rgba[0] = static_cast<float>(_clearColor.red);
    p.clear_rgba[1] = static_cast<float>(_clearColor.green);
    p.clear_rgba[2] = static_cast<float>(_clearColor.blue);
    p.clear_rgba[3] = static_cast<float>(_clearColor.alpha);
    if (_pipeline && _pipeline->_blendEnable) {
        p.blend_enable = 1;
        p.blend_color_op = _pipeline->_blendColorOp;
        p.blend_src_rgb = _pipeline->_blendSrcRgb;
        p.blend_dst_rgb = _pipeline->_blendDstRgb;
        p.blend_alpha_op = _pipeline->_blendAlphaOp;
        p.blend_src_a = _pipeline->_blendSrcA;
        p.blend_dst_a = _pipeline->_blendDstA;
    }
    p.vs_sph_va = vsVa;
    p.vs_gprs = _pipeline ? _pipeline->_vs.numGprs : 16U;
    p.vs_cb0_va = upOk ? vsCb0Va : 0ULL;
    p.vs_cb0_size = upOk ? NM_NAK_CB0_ROOT_SIZE_BYTES : 0U;
    p.fs_sph_va = fsVa;
    p.fs_gprs = _pipeline ? _pipeline->_fs.numGprs : 16U;
    p.fs_cb0_va = upOk ? fsCb0Va : 0ULL;
    p.fs_cb0_size = upOk ? NM_NAK_CB0_ROOT_SIZE_BYTES : 0U;

    uint32_t sc = 0;
    for (uint32_t i = 0; i < 32U; ++i) {
        if (_vsBuffers[i] && _vsBuffers[i]->_bo.handle != 0) {
            [_state syncBo:&_vsBuffers[i]->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint64_t sva = _vsInlineVa[i] ? _vsInlineVa[i] : (_vsBuffers[i] ? _vsBuffers[i]->_bo.gpuVa + _vsOffsets[i] : 0ULL);
        uint64_t ssz = _vsInlineVa[i]
            ? _vsInlineLen[i]
            : ((_vsBuffers[i] && _vsOffsets[i] < _vsBuffers[i]->_bo.bytes) ? (_vsBuffers[i]->_bo.bytes - _vsOffsets[i]) : 0ULL);
        if (sva != 0 && ssz > 0) {
            uint32_t stride = (_pipeline && _pipeline->_streamValid[i]) ? _pipeline->_streamStrides[i] : 16U;
            p.streams[i].va = sva;
            p.streams[i].size_bytes = ssz;
            p.streams[i].stride = stride;
            p.streams[i].divisor = (_pipeline && _pipeline->_streamValid[i]) ? _pipeline->_streamDivisors[i] : 0U;
            sc = i + 1U;
        }
    }
    p.stream_count = sc;
    p.attrib_count = 0;
    if (_pipeline && _pipeline->_attribCount > 0) {
        p.attrib_count = _pipeline->_attribCount;
        memcpy(p.attribs, _pipeline->_attribs, _pipeline->_attribCount * sizeof(NnvVertexAttribDesc));
    } else if (_pipeline && _pipeline->_vs.inputCount > 0 && (_vsBuffers[0] || _vsInlineVa[0])) {
        p.attrib_count = 1;
        p.attribs[0].location = 0;
        p.attribs[0].packed_format = nnv_pack_vertex_attrib(MTLVertexFormatFloat4, 0, 0);
    }
    p.topology = nnv_topology_from_mtl(primitiveType);
    p.is_indexed = isIndexed ? 1 : 0;
    p.ib_va = ibVa;
    p.ib_size = ibSize;
    p.index_format = ibFmt;
    p.first_elem = firstElem;
    p.elem_count = elemCount;
    p.sem_va = semVa;
    p.sem_value = semVal;
    p.zero_va = _state->_scratchZeroBo.gpuVa;
    p.vs_code_bytes = (_pipeline && _pipeline->_vs.codeBytes) ? _pipeline->_vs.codeBytes : 256U;
    p.fs_code_bytes = (_pipeline && _pipeline->_fs.codeBytes) ? _pipeline->_fs.codeBytes : 256U;
    uint32_t reqSlm = _pipeline ? std::max(_pipeline->_vs.slmSize, _pipeline->_fs.slmSize) : 0U;
    uint32_t reqCrs = _pipeline ? std::max(_pipeline->_vs.crsSize, _pipeline->_fs.crsSize) : 0U;
    p.slm_bytes_per_warp = [_state ensureSlmForBytesPerLane:reqSlm crsBytes:reqCrs];
    p.slm_va = _state->_slmBo.gpuVa;
    p.slm_total_bytes = static_cast<uint32_t>(_state->_slmBo.bytes);
    p.instance_count = instanceCount;
    p.base_vertex = baseVertex;
    p.base_instance = baseInstance;

    if (dIdx < 24U) {
        nnv_klog("draw #%u rt=%ux%u pitch=%u va=0x%llx sh=%d fmt=%lu->0x%x clr=%d bl=%d vs=0x%llx(%uB) fs=0x%llx(%uB) sc=%u ac=%u prim=%lu cnt=%u idx=%d fe=%u bv=%d inst=%u bi=%u",
                 dIdx + 1U, p.width, p.height, p.pitch_bytes, (unsigned long long)p.rt_va,
                 _usingRtShadow ? 1 : 0, (unsigned long)_colorTarget->_pixelFormat, p.hw_fmt,
                 p.do_clear, p.blend_enable, (unsigned long long)vsVa, p.vs_code_bytes,
                 (unsigned long long)fsVa, p.fs_code_bytes, p.stream_count, p.attrib_count,
                 (unsigned long)primitiveType, elemCount, isIndexed ? 1 : 0,
                 firstElem, baseVertex, instanceCount, baseInstance);
    }

    uint32_t words[1024];
    uint32_t wordCount = 0;
    if (nnv_ffi_encode_3d_draw_ex_and_sem64(words, 1024, &p, &wordCount) == 0 && wordCount > 0 && _cmdBuf) {
        [_cmdBuf submitWords:words count:wordCount useGr:true semVal:semVal];
    }
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:1 baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:instanceCount baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance {
    [self encodeDraw:primitiveType isIndexed:false ibVa:0 ibSize:0 ibFmt:0
           firstElem:static_cast<uint32_t>(vertexStart) elemCount:static_cast<uint32_t>(vertexCount)
       instanceCount:static_cast<uint32_t>(instanceCount) baseVertex:0 baseInstance:static_cast<uint32_t>(baseInstance)];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset {
    [self drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset instanceCount:1 baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount {
    [self drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset instanceCount:instanceCount baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance {
    uint64_t ibVa = 0;
    uint32_t ibSz = 0;
    uint32_t ibFmt = (indexType == MTLIndexTypeUInt32) ? 2U : 1U;
    if ([indexBuffer isKindOfClass:[NNVBuffer class]]) {
        NNVBuffer *ib = (NNVBuffer *)indexBuffer;
        if (ib->_bo.handle != 0 && _state) {
            if (_cmdBuf) [_cmdBuf recordImportedBo:ib->_bo];
            [_state syncBo:&ib->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        if (ib->_bo.gpuVa && indexBufferOffset < ib->_bo.bytes) {
            ibVa = ib->_bo.gpuVa + indexBufferOffset;
            ibSz = static_cast<uint32_t>(ib->_bo.bytes - indexBufferOffset);
        }
    }
    [self encodeDraw:primitiveType isIndexed:(ibVa != 0) ibVa:ibVa ibSize:ibSz ibFmt:ibFmt
           firstElem:0 elemCount:static_cast<uint32_t>(indexCount)
       instanceCount:static_cast<uint32_t>(instanceCount) baseVertex:static_cast<int32_t>(baseVertex) baseInstance:static_cast<uint32_t>(baseInstance)];
}
- (void)endEncoding {
    if (_ended) return;
    _ended = true;
    if (_doClear && !_clearEmitted && _drawCount == 0U && _state && _colorTarget) {
        uint64_t origRtVa = [_colorTarget effectiveGpuVa];
        if (origRtVa != 0) {
            if (_colorTarget->_bo.imported && _cmdBuf) {
                [_cmdBuf recordImportedBo:_colorTarget->_bo];
                [_state syncBo:&_colorTarget->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            [self emitCeClearTarget:_colorTarget va:origRtVa pitch:static_cast<uint32_t>(_colorTarget->_bytesPerRow)];
            _clearEmitted = true;
        }
        return;
    }
    if (_usingRtShadow && _colorTarget && (_drawCount > 0U || _doClear)) {
        [self emitCeCopy2dSrc:_colorTarget->_rtShadowBo.gpuVa
                     srcPitch:static_cast<uint32_t>(_colorTarget->_rtShadowPitch)
                          dst:[_colorTarget effectiveGpuVa]
                     dstPitch:static_cast<uint32_t>(_colorTarget->_bytesPerRow)
                     rowBytes:static_cast<uint32_t>(_colorTarget->_bytesPerRow)
                         rows:static_cast<uint32_t>(_colorTarget->_height)];
    }
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {}
- (void)setCullMode:(MTLCullMode)cullMode {}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {}
- (void)setStencilReferenceValue:(uint32_t)referenceValue {}
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue {}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction {}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction {}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string {}
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages {}
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages {}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {}
- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {}
- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {}
- (void)useHeap:(id<MTLHeap>)heap {}
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages {}
- (void)useHeaps:(const id<MTLHeap> *)heaps count:(NSUInteger)count {}
- (void)useHeaps:(const id<MTLHeap> *)heaps count:(NSUInteger)count stages:(MTLRenderStages)stages {}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {}
- (void)memoryBarrierWithResources:(const id<MTLResource> *)resources count:(NSUInteger)count afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {}
- (void)textureBarrier {}
@end

@implementation NNVComputeCommandEncoder
+ (const char *)nnvRefClass { return "IOGPUMetalComputeCommandEncoder"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLComputeCommandEncoder"; }
- (instancetype)initWithCommandBuffer:(NNVCommandBuffer *)cb {
    self = [super init];
    if (self) {
        _cmdBuf = cb;
        _state = cb ? cb->_state : nil;
    }
    return self;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if ([state isKindOfClass:[NNVComputePipelineState class]]) {
        _pipeline = (NNVComputePipelineState *)state;
    }
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        _buffers[index] = [buffer isKindOfClass:[NNVBuffer class]] ? (NNVBuffer *)buffer : nil;
        _offsets[index] = offset;
        _inlineVa[index] = 0;
        _inlineLen[index] = 0;
    }
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) _offsets[index] = offset;
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!_state || !bytes || length == 0 || index >= 32) return;
    uint64_t va = 0;
    void *cpu = nullptr;
    os_unfair_lock_lock(&_state->_lock);
    bool ok = [_state allocUploadLocked:length align:16 outVa:&va outCpu:&cpu];
    os_unfair_lock_unlock(&_state->_lock);
    if (ok && cpu) {
        memcpy(cpu, bytes, length);
        __asm__ volatile("dsb sy" ::: "memory");
        _buffers[index] = nil;
        _offsets[index] = 0;
        _inlineVa[index] = va;
        _inlineLen[index] = static_cast<uint32_t>(length);
    }
}
- (void)setBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setBuffer:(buffers ? buffers[i] : nil) offset:(offsets ? offsets[i] : 0) atIndex:(range.location + i)];
    }
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < NM_NAK_CB0_MAX_TEX_SLOTS) _textures[index] = [texture isKindOfClass:[NNVTexture class]] ? (NNVTexture *)texture : nil;
}
- (void)setTextures:(const id<MTLTexture> *)textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setTexture:(textures ? textures[i] : nil) atIndex:(range.location + i)];
    }
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < 16) _samplers[index] = [sampler isKindOfClass:[NNVSamplerState class]] ? (NNVSamplerState *)sampler : nil;
}
- (void)setSamplerStates:(const id<MTLSamplerState> *)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setSamplerState:(samplers ? samplers[i] : nil) atIndex:(range.location + i)];
    }
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp;
    [self setSamplerState:sampler atIndex:index];
}
- (void)setSamplerStates:(const id<MTLSamplerState> *)samplers lodMinClamps:(const float *)lodMinClamps lodMaxClamps:(const float *)lodMaxClamps withRange:(NSRange)range {
    (void)lodMinClamps; (void)lodMaxClamps;
    [self setSamplerStates:samplers withRange:range];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index < 32) _tgMemLengths[index] = length;
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    _imageblockWidth = width;
    _imageblockHeight = height;
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_state || !_pipeline || !_pipeline->_cs.valid || !_state->_hasGrCh || _ended) return;
    uint64_t qmdVa = 0, cb0Va = 0;
    void *qmdCpu = nullptr, *cb0Cpu = nullptr;
    os_unfair_lock_lock(&_state->_lock);
    bool ok = [_state allocUploadLocked:256U align:256U outVa:&qmdVa outCpu:&qmdCpu] &&
              [_state allocUploadLocked:NM_NAK_CB0_ROOT_SIZE_BYTES align:256U outVa:&cb0Va outCpu:&cb0Cpu];
    uint64_t semVal = 0, semVa = 0;
    [_state allocFenceForGrLocked:true outVal:&semVal outVa:&semVa];
    uint64_t zeroVa = _state->_scratchZeroBo.gpuVa;
    os_unfair_lock_unlock(&_state->_lock);
    if (!ok || !qmdCpu || !cb0Cpu) {
        return;
    }
    uint32_t *cb0Words = static_cast<uint32_t *>(cb0Cpu);
    memset(cb0Words, 0, NM_NAK_CB0_ROOT_SIZE_BYTES);
    for (uint32_t i = 0; i < NM_NAK_CB0_MAX_BUF_SLOTS; ++i) {
        uint64_t va = zeroVa;
        uint32_t sz = 262144U;
        if (_inlineVa[i] != 0) {
            va = _inlineVa[i];
            sz = std::max<uint32_t>(_inlineLen[i], 16U);
        } else if (_buffers[i] && _buffers[i]->_bo.gpuVa != 0 && _offsets[i] < _buffers[i]->_bo.bytes) {
            if (_buffers[i]->_bo.handle != 0) {
                if (_cmdBuf) [_cmdBuf recordImportedBo:_buffers[i]->_bo];
                [_state syncBo:&_buffers[i]->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            va = _buffers[i]->_bo.gpuVa + _offsets[i];
            sz = static_cast<uint32_t>(std::min<uint64_t>(_buffers[i]->_bo.bytes - _offsets[i], 0xFFFFFFFFULL));
        }
        cb0Words[i * 4 + 0] = static_cast<uint32_t>(va);
        cb0Words[i * 4 + 1] = static_cast<uint32_t>(va >> 32);
        cb0Words[i * 4 + 2] = sz;
        cb0Words[i * 4 + 3] = 0U;
    }
    // num_workgroups at NM_NAK_CB0_NUM_WG_OFFSET (512, dword 128).
    const uint32_t nwgBase = NM_NAK_CB0_NUM_WG_OFFSET / 4U;
    cb0Words[nwgBase + 0] = static_cast<uint32_t>(threadgroupsPerGrid.width);
    cb0Words[nwgBase + 1] = static_cast<uint32_t>(threadgroupsPerGrid.height);
    cb0Words[nwgBase + 2] = static_cast<uint32_t>(threadgroupsPerGrid.depth);
    cb0Words[nwgBase + 3] = 0U;
    // Texture descriptors at NM_NAK_CB0_TEX_OFFSET (528, dword 132, slots 0..127).
    for (uint32_t i = 0; i < NM_NAK_CB0_MAX_TEX_SLOTS; ++i) {
        NNVTexture *t = _textures[i];
        if (!t) continue;
        uint64_t va = [t effectiveGpuVa];
        if (va == 0) continue;
        if (t->_bo.handle != 0) {
            if (_cmdBuf) [_cmdBuf recordImportedBo:t->_bo];
            [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint32_t flags = 0U;
        if (i < 16U && _samplers[i]) {
            if (!_samplers[i]->_normalizedCoords) flags |= 1U;
            if (_samplers[i]->_linearFilter) flags |= 2U;
        }
        uint32_t fmt = nnv_tex_fmt_code(t->_pixelFormat);
        uint32_t d = (NM_NAK_CB0_TEX_OFFSET / 4U) + i * 4U;
        cb0Words[d + 0] = static_cast<uint32_t>(va);
        cb0Words[d + 1] = static_cast<uint32_t>(va >> 32);
        cb0Words[d + 2] = (static_cast<uint32_t>(t->_width) & 0xFFFFU) |
                          ((static_cast<uint32_t>(t->_height) & 0xFFFFU) << 16U);
        cb0Words[d + 3] = (static_cast<uint32_t>(t->_bytesPerRow) & 0xFFFFFU) |
                          ((fmt & 0x3FU) << 20U) |
                          ((flags & 0x3FU) << 26U);
    }
    // workgroup_size at NM_NAK_CB0_WG_SIZE_OFFSET (2704, dword 676).
    const uint32_t lx = static_cast<uint32_t>(std::max<NSUInteger>(1, threadsPerThreadgroup.width));
    const uint32_t ly = static_cast<uint32_t>(std::max<NSUInteger>(1, threadsPerThreadgroup.height));
    const uint32_t lz = static_cast<uint32_t>(std::max<NSUInteger>(1, threadsPerThreadgroup.depth));
    const uint32_t wgsBase = NM_NAK_CB0_WG_SIZE_OFFSET / 4U;
    cb0Words[wgsBase + 0] = lx;
    cb0Words[wgsBase + 1] = ly;
    cb0Words[wgsBase + 2] = lz;
    cb0Words[wgsBase + 3] = 0U;
    // Sampler flags at NM_NAK_CB0_SAMPLER_OFFSET (2720, dword 680..695, bit31=valid).
    const uint32_t csSmpBase = NM_NAK_CB0_SAMPLER_OFFSET / 4U;
    for (uint32_t s = 0; s < 16U; ++s) {
        if (_samplers[s]) {
            cb0Words[csSmpBase + s] = (1U << 31U) |
                                      (!_samplers[s]->_normalizedCoords ? 1U : 0U) |
                                      (_samplers[s]->_linearFilter ? 2U : 0U);
        }
    }
    uint32_t totalSmem = _pipeline->_cs.smemSizeB;
    if (_pipeline->_cs.imageblockSampleBytes > 0U) {
        uint32_t ibW = static_cast<uint32_t>(_imageblockWidth ? _imageblockWidth : lx);
        uint32_t ibH = static_cast<uint32_t>(_imageblockHeight ? _imageblockHeight : ly);
        uint32_t dynBase = (totalSmem + 15U) & ~15U;
        uint64_t ibBytes = static_cast<uint64_t>(ibW) * ibH * _pipeline->_cs.imageblockSampleBytes;
        if (dynBase + ibBytes > 49152ULL) {
            return;
        }
        totalSmem = static_cast<uint32_t>(dynBase + ibBytes);
        // Imageblock metadata at NM_NAK_CB0_IMAGEBLOCK_OFFSET (2784, dword 696..698).
        const uint32_t ibBase = NM_NAK_CB0_IMAGEBLOCK_OFFSET / 4U;
        cb0Words[ibBase + 0] = ibW;
        cb0Words[ibBase + 1] = ibH;
        cb0Words[ibBase + 2] = dynBase;
        cb0Words[ibBase + 3] = 0U;
    }
    uint32_t qmd[64];
    memcpy(qmd, _pipeline->_cs.qmdWords, sizeof(qmd));
    // QMD v03.00 CTA_THREAD_DIMENSION0..2 (clc6c0qmd.h: MW(607:592), MW(623:608), MW(639:624)).
    qmd[18] = (qmd[18] & 0x0000FFFFU) | ((lx & 0xFFFFU) << 16U);
    qmd[19] = (ly & 0xFFFFU) | ((lz & 0xFFFFU) << 16U);
    if (totalSmem > _pipeline->_cs.smemSizeB) {
        static constexpr uint32_t kGa10bSmemKb[] = {0U, 8U, 16U, 32U, 64U, 100U, 132U, 164U};
        uint32_t smemAligned = (totalSmem + 0xFFU) & ~0xFFU;
        uint32_t threads = lx * ly * lz;
        uint32_t warps = (threads + 31U) / 32U;
        uint32_t maxWarps = _pipeline->_cs.maxWarpsPerSm ? _pipeline->_cs.maxWarpsPerSm : 48U;
        uint32_t wgPerSm = warps ? (maxWarps / warps) : 1U;
        if (wgPerSm == 0U) wgPerSm = 1U;
        auto pickSmemKb = [&](uint32_t wg) -> uint32_t {
            uint32_t hi = 164U;
            uint32_t capped = smemAligned ? std::min<uint32_t>(wg, (hi * 1024U) / smemAligned) : wg;
            if (capped == 0U) capped = 1U;
            uint32_t need = smemAligned * capped;
            for (uint32_t kb : kGa10bSmemKb) {
                if (kb * 1024U >= need) return kb;
            }
            return hi;
        };
        uint32_t minHw = (pickSmemKb(1U) / 4U) + 1U;
        uint32_t maxHw = (164U / 4U) + 1U;
        uint32_t tgtHw = (pickSmemKb(wgPerSm) / 4U) + 1U;
        // clc7c0qmd.h: SHARED_MEMORY_SIZE MW(561:544), MIN MW(567:562), MAX MW(574:569), TARGET MW(662:657)
        qmd[17] = (qmd[17] & ~(0x0003FFFFU | (0x3FU << 18U) | (0x3FU << 25U))) |
                  (smemAligned & 0x0003FFFFU) | ((minHw & 0x3FU) << 18U) | ((maxHw & 0x3FU) << 25U);
        qmd[20] = (qmd[20] & ~(0x3FU << 17U)) | ((tgtHw & 0x3FU) << 17U);
    }
    uint32_t words[64];
    uint32_t wordCount = 0;
    uint32_t clsComp = _state->_caps.class_compute ? _state->_caps.class_compute : kNnvClassCompute;
    int32_t rc = nnv_ffi_patch_and_encode_compute_qmd3(
        qmd, _pipeline->_cs.codeBo.gpuVa,
        static_cast<uint32_t>(threadgroupsPerGrid.width),
        static_cast<uint32_t>(threadgroupsPerGrid.height),
        static_cast<uint32_t>(threadgroupsPerGrid.depth),
        cb0Va, NM_NAK_CB0_ROOT_SIZE_BYTES, qmdVa, clsComp,
        _state->_slmBo.gpuVa, _state->_slmBo.gpuVa ? 0x60000U : 0U,
        semVa, semVal,
        words, 64, &wordCount);
    if (rc == 0 && wordCount > 0 && _cmdBuf) {
        memcpy(qmdCpu, qmd, sizeof(qmd));
        __asm__ volatile("dsb sy" ::: "memory");
        [_cmdBuf submitWords:words count:wordCount useGr:true semVal:semVal];
    }
}
- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    MTLSize tg = {
        (threadsPerGrid.width + std::max<NSUInteger>(1, threadsPerThreadgroup.width) - 1) / std::max<NSUInteger>(1, threadsPerThreadgroup.width),
        (threadsPerGrid.height + std::max<NSUInteger>(1, threadsPerThreadgroup.height) - 1) / std::max<NSUInteger>(1, threadsPerThreadgroup.height),
        (threadsPerGrid.depth + std::max<NSUInteger>(1, threadsPerThreadgroup.depth) - 1) / std::max<NSUInteger>(1, threadsPerThreadgroup.depth),
    };
    [self dispatchThreadgroups:tg threadsPerThreadgroup:threadsPerThreadgroup];
}
- (void)updateFence:(id<MTLFence>)fence {}
- (void)waitForFence:(id<MTLFence>)fence {}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {}
- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {}
- (void)useHeap:(id<MTLHeap>)heap {}
- (void)useHeaps:(const id<MTLHeap> *)heaps count:(NSUInteger)count {}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {}
- (void)memoryBarrierWithResources:(const id<MTLResource> *)resources count:(NSUInteger)count {}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string {}
- (void)endEncoding { _ended = true; }
@end

@implementation NNVBlitCommandEncoder
+ (const char *)nnvRefClass { return "IOGPUMetalBlitCommandEncoder"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLBlitCommandEncoder"; }
- (instancetype)initWithCommandBuffer:(NNVCommandBuffer *)cb {
    self = [super init];
    if (self) {
        _cmdBuf = cb;
        _state = cb ? cb->_state : nil;
    }
    return self;
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset size:(NSUInteger)size {
    if (![sourceBuffer isKindOfClass:[NNVBuffer class]] || ![destinationBuffer isKindOfClass:[NNVBuffer class]] || size == 0) return;
    NNVBuffer *src = (NNVBuffer *)sourceBuffer;
    NNVBuffer *dst = (NNVBuffer *)destinationBuffer;
    if (_state && _state->_hasCeCh && src->_bo.gpuVa && dst->_bo.gpuVa) {
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        os_unfair_lock_lock(&_state->_lock);
        uint64_t semVal = 0, semVa = 0;
        [_state allocFenceForGrLocked:false outVal:&semVal outVa:&semVa];
        os_unfair_lock_unlock(&_state->_lock);
        uint32_t words[64];
        uint32_t wordCount = 0;
        if (nnv_ffi_encode_ce_obj_copy_and_sem64(
                words, 64, clsCe, src->_bo.gpuVa + sourceOffset, dst->_bo.gpuVa + destinationOffset,
                static_cast<uint32_t>(size), semVa, semVal, &wordCount) == 0 && _cmdBuf) {
            [_cmdBuf submitWords:words count:wordCount useGr:false semVal:semVal];
            return;
        }
    }
    void *s = [src contents];
    void *d = [dst contents];
    if (s && d) {
        memcpy(static_cast<uint8_t *>(d) + destinationOffset, static_cast<const uint8_t *>(s) + sourceOffset, size);
    }
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    if (![buffer isKindOfClass:[NNVBuffer class]] || range.length == 0) return;
    NNVBuffer *dst = (NNVBuffer *)buffer;
    if (_state && _state->_hasCeCh && dst->_bo.gpuVa && (range.length & 3U) == 0 && (range.location & 3U) == 0) {
        uint32_t pat = static_cast<uint32_t>(value) * 0x01010101U;
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        os_unfair_lock_lock(&_state->_lock);
        uint64_t semVal = 0, semVa = 0;
        [_state allocFenceForGrLocked:false outVal:&semVal outVa:&semVa];
        os_unfair_lock_unlock(&_state->_lock);
        uint32_t words[64];
        uint32_t wordCount = 0;
        if (nnv_ffi_encode_ce_obj_fill_and_sem64(
                words, 64, clsCe, dst->_bo.gpuVa + range.location,
                static_cast<uint32_t>(range.length), pat, semVa, semVal, &wordCount) == 0 && _cmdBuf) {
            [_cmdBuf submitWords:words count:wordCount useGr:false semVal:semVal];
            return;
        }
    }
    void *d = [dst contents];
    if (d) {
        memset(static_cast<uint8_t *>(d) + range.location, value, range.length);
    }
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture {
    if (![sourceTexture isKindOfClass:[NNVTexture class]] || ![destinationTexture isKindOfClass:[NNVTexture class]]) return;
    NNVTexture *s = (NNVTexture *)sourceTexture;
    NNVTexture *d = (NNVTexture *)destinationTexture;
    [self copyFromTexture:sourceTexture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(std::min(s->_width, d->_width), std::min(s->_height, d->_height), 1)
                toTexture:destinationTexture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin {
    if (![sourceTexture isKindOfClass:[NNVTexture class]] || ![destinationTexture isKindOfClass:[NNVTexture class]]) return;
    NNVTexture *src = (NNVTexture *)sourceTexture;
    NNVTexture *dst = (NNVTexture *)destinationTexture;
    uint32_t bpp = nnv_bytes_per_pixel(src->_pixelFormat);
    uint32_t rowBytes = static_cast<uint32_t>(sourceSize.width * bpp);
    uint32_t rows = static_cast<uint32_t>(sourceSize.height);
    if (rowBytes == 0 || rows == 0) return;

    uint64_t srcVa = [src effectiveGpuVa];
    uint64_t dstVa = [dst effectiveGpuVa];
    if (_state && _state->_hasCeCh && srcVa != 0 && dstVa != 0) {
        if (src->_bo.imported && _cmdBuf) {
            [_cmdBuf recordImportedBo:src->_bo];
            [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        if (dst->_bo.imported && _cmdBuf) {
            [_cmdBuf recordImportedBo:dst->_bo];
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint64_t sOff = sourceOrigin.y * src->_bytesPerRow + sourceOrigin.x * bpp;
        uint64_t dOff = destinationOrigin.y * dst->_bytesPerRow + destinationOrigin.x * bpp;
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        os_unfair_lock_lock(&_state->_lock);
        uint64_t semVal = 0, semVa = 0;
        [_state allocFenceForGrLocked:false outVal:&semVal outVa:&semVa];
        os_unfair_lock_unlock(&_state->_lock);
        uint32_t words[64];
        uint32_t wordCount = 0;
        if (nnv_ffi_encode_ce_copy_2d_and_sem64(
                words, 64, clsCe,
                srcVa + sOff, static_cast<uint32_t>(src->_bytesPerRow),
                dstVa + dOff, static_cast<uint32_t>(dst->_bytesPerRow),
                rowBytes, rows, semVa, semVal, &wordCount) == 0 && _cmdBuf) {
            [_cmdBuf submitWords:words count:wordCount useGr:false semVal:semVal];
            return;
        }
    }
    if (src->_cpuBase && dst->_cpuBase) {
        const uint8_t *sp = static_cast<const uint8_t *>(src->_cpuBase);
        uint8_t *dp = static_cast<uint8_t *>(dst->_cpuBase);
        for (uint32_t y = 0; y < rows; ++y) {
            memcpy(dp + (destinationOrigin.y + y) * dst->_bytesPerRow + destinationOrigin.x * bpp,
                   sp + (sourceOrigin.y + y) * src->_bytesPerRow + sourceOrigin.x * bpp,
                   rowBytes);
        }
    }
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin {
    if (![sourceBuffer isKindOfClass:[NNVBuffer class]] || ![destinationTexture isKindOfClass:[NNVTexture class]]) return;
    NNVBuffer *src = (NNVBuffer *)sourceBuffer;
    NNVTexture *dst = (NNVTexture *)destinationTexture;
    uint32_t bpp = nnv_bytes_per_pixel(dst->_pixelFormat);
    uint32_t rowBytes = static_cast<uint32_t>(sourceSize.width * bpp);
    uint32_t rows = static_cast<uint32_t>(sourceSize.height);
    if (rowBytes == 0 || rows == 0) return;
    uint64_t dstVa = [dst effectiveGpuVa];
    if (_state && _state->_hasCeCh && src->_bo.gpuVa != 0 && dstVa != 0) {
        if (dst->_bo.imported && _cmdBuf) {
            [_cmdBuf recordImportedBo:dst->_bo];
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint64_t dOff = destinationOrigin.y * dst->_bytesPerRow + destinationOrigin.x * bpp;
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        os_unfair_lock_lock(&_state->_lock);
        uint64_t semVal = 0, semVa = 0;
        [_state allocFenceForGrLocked:false outVal:&semVal outVa:&semVa];
        os_unfair_lock_unlock(&_state->_lock);
        uint32_t words[64];
        uint32_t wordCount = 0;
        if (nnv_ffi_encode_ce_copy_2d_and_sem64(
                words, 64, clsCe,
                src->_bo.gpuVa + sourceOffset, static_cast<uint32_t>(sourceBytesPerRow),
                dstVa + dOff, static_cast<uint32_t>(dst->_bytesPerRow),
                rowBytes, rows, semVa, semVal, &wordCount) == 0 && _cmdBuf) {
            [_cmdBuf submitWords:words count:wordCount useGr:false semVal:semVal];
            return;
        }
    }
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin options:(MTLBlitOption)options {
    (void)options;
    [self copyFromBuffer:sourceBuffer sourceOffset:sourceOffset sourceBytesPerRow:sourceBytesPerRow sourceBytesPerImage:sourceBytesPerImage sourceSize:sourceSize toTexture:destinationTexture destinationSlice:destinationSlice destinationLevel:destinationLevel destinationOrigin:destinationOrigin];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    if (![sourceTexture isKindOfClass:[NNVTexture class]] || ![destinationBuffer isKindOfClass:[NNVBuffer class]]) return;
    NNVTexture *src = (NNVTexture *)sourceTexture;
    NNVBuffer *dst = (NNVBuffer *)destinationBuffer;
    uint32_t bpp = nnv_bytes_per_pixel(src->_pixelFormat);
    uint32_t rowBytes = static_cast<uint32_t>(sourceSize.width * bpp);
    uint32_t rows = static_cast<uint32_t>(sourceSize.height);
    if (rowBytes == 0 || rows == 0) return;
    uint64_t srcVa = [src effectiveGpuVa];
    if (_state && _state->_hasCeCh && srcVa != 0 && dst->_bo.gpuVa != 0) {
        if (src->_bo.imported && _cmdBuf) {
            [_cmdBuf recordImportedBo:src->_bo];
            [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint64_t sOff = sourceOrigin.y * src->_bytesPerRow + sourceOrigin.x * bpp;
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        os_unfair_lock_lock(&_state->_lock);
        uint64_t semVal = 0, semVa = 0;
        [_state allocFenceForGrLocked:false outVal:&semVal outVa:&semVa];
        os_unfair_lock_unlock(&_state->_lock);
        uint32_t words[64];
        uint32_t wordCount = 0;
        if (nnv_ffi_encode_ce_copy_2d_and_sem64(
                words, 64, clsCe,
                srcVa + sOff, static_cast<uint32_t>(src->_bytesPerRow),
                dst->_bo.gpuVa + destinationOffset, static_cast<uint32_t>(destinationBytesPerRow),
                rowBytes, rows, semVa, semVal, &wordCount) == 0 && _cmdBuf) {
            [_cmdBuf submitWords:words count:wordCount useGr:false semVal:semVal];
            return;
        }
    }
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage options:(MTLBlitOption)options {
    (void)options;
    [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel sourceOrigin:sourceOrigin sourceSize:sourceSize toBuffer:destinationBuffer destinationOffset:destinationOffset destinationBytesPerRow:destinationBytesPerRow destinationBytesPerImage:destinationBytesPerImage];
}
- (void)synchronizeResource:(id<MTLResource>)resource {
    if ([resource isKindOfClass:[NNVTexture class]]) {
        NNVTexture *t = (NNVTexture *)resource;
        if (_state && t->_bo.imported) [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
    } else if ([resource isKindOfClass:[NNVBuffer class]]) {
        NNVBuffer *b = (NNVBuffer *)resource;
        if (_state && b->_bo.imported) [_state syncBo:&b->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
    }
}
- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [self synchronizeResource:texture];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel sliceCount:(NSUInteger)sliceCount levelCount:(NSUInteger)levelCount {
    [self copyFromTexture:sourceTexture toTexture:destinationTexture];
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture {}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture {}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {}
- (void)updateFence:(id<MTLFence>)fence {}
- (void)waitForFence:(id<MTLFence>)fence {}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string {}
- (void)endEncoding { _ended = true; }
@end

@interface NNVCommandQueue : NNVObject {
@public
    __weak id _device;
    NNVDeviceState *_state;
}
- (instancetype)initWithState:(NNVDeviceState *)state;
@end

@implementation NNVCommandBuffer
+ (const char *)nnvRefClass { return "IOGPUMetalCommandBuffer"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLCommandBuffer"; }
- (instancetype)initWithQueue:(NNVCommandQueue *)queue {
    self = [super init];
    if (self) {
        _queue = queue;
        _state = queue ? queue->_state : nil;
        _status = MTLCommandBufferStatusNotEnqueued;
        _scheduledHandlers = [[NSMutableArray alloc] init];
        _completedHandlers = [[NSMutableArray alloc] init];
        _drawables = [[NSMutableArray alloc] init];
        _pendingSignals = [[NSMutableArray alloc] init];
        _lastWaitOk = true;
    }
    return self;
}
- (id<MTLDevice>)device { return _state ? _state->_device : nil; }
- (id<MTLCommandQueue>)commandQueue { return _queue; }
- (MTLCommandBufferStatus)status { return _status; }
- (NSError *)error { return nil; }
- (BOOL)retainedReferences { return YES; }
- (NSMutableDictionary *)userDictionary {
    if (!_userDict) _userDict = [[NSMutableDictionary alloc] init];
    return _userDict;
}
- (void)enqueue { _status = MTLCommandBufferStatusEnqueued; }
- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (block) [_scheduledHandlers addObject:[block copy]];
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (block) [_completedHandlers addObject:[block copy]];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable {
    static std::atomic<uint32_t> sPres{0};
    if (sPres.fetch_add(1, std::memory_order_relaxed) == 0U) nnv_klog("first presentDrawable");
    if (drawable) [_drawables addObject:drawable];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)presentationTime {
    [self presentDrawable:drawable];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration {
    [self presentDrawable:drawable];
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if ([event isKindOfClass:[NNVSharedEvent class]]) {
        [_pendingSignals addObject:@{@"event": event, @"value": @(value)}];
    }
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {}
- (void)recordImportedBo:(const NnvBoAlloc &)bo {
    for (const auto &e : _touchedImports) {
        if (e.handle == bo.handle) return;
    }
    _touchedImports.push_back(bo);
}
- (void)submitWords:(const uint32_t *)words count:(uint32_t)count useGr:(bool)useGr semVal:(uint64_t)semVal {
    if (!_state) return;
    _anyGpuWork = true;
    _lastSemValue = semVal;
    _lastWaitOk = [_state submitPushbufWords:words count:count useGr:useGr waitSem:semVal timeoutMs:500U];
}
- (void)commit {
    static std::atomic<uint32_t> sCommits{0};
    uint32_t cidx = sCommits.fetch_add(1, std::memory_order_relaxed);
    if (cidx < 8U) {
        nnv_klog("commit #%u gpu=%d waitOk=%d sem=%llu imports=%zu",
                 cidx + 1U, _anyGpuWork ? 1 : 0, _lastWaitOk ? 1 : 0,
                 (unsigned long long)_lastSemValue, _touchedImports.size());
    }
    _status = MTLCommandBufferStatusScheduled;
    for (void (^h)(id<MTLCommandBuffer>) in _scheduledHandlers) {
        h((id<MTLCommandBuffer>)self);
    }
    if (_state && _anyGpuWork) {
        for (const auto &bo : _touchedImports) {
            [_state syncBo:&bo flags:NNV_SYNC_FLAG_FOR_CPU];
        }
    }
    for (NSDictionary *sig in _pendingSignals) {
        NNVSharedEvent *ev = sig[@"event"];
        NSNumber *val = sig[@"value"];
        if (ev && val) [ev setSignaledValue:val.unsignedLongLongValue];
    }
    [_pendingSignals removeAllObjects];
    for (id<MTLDrawable> d in _drawables) {
        [d present];
    }
    _status = MTLCommandBufferStatusCompleted;
    for (void (^h)(id<MTLCommandBuffer>) in _completedHandlers) {
        h((id<MTLCommandBuffer>)self);
    }
}
- (void)waitUntilScheduled {}
- (void)waitUntilCompleted {}
- (NSUInteger)protectionOptions { return 0; }
- (void)setProtectionOptions:(NSUInteger)opts {}
- (BOOL)isProfilingEnabled { return NO; }
- (void)setProfilingEnabled:(BOOL)e {}
- (NSDictionary *)profilingResults { return @{}; }
- (double)kernelStartTime { return 0.0; }
- (double)kernelEndTime { return 0.0; }
- (double)GPUStartTime { return 0.0; }
- (double)GPUEndTime { return 0.0; }
- (NSUInteger)errorOptions { return 0; }
- (void)setErrorOptions:(NSUInteger)opts {}
- (void)setResourceGroups:(const id *)groups count:(NSUInteger)count {}
- (void)commitAndHold {}
- (BOOL)commitAndWaitUntilSubmitted { [self commit]; return YES; }
- (void)addPresentedHandler:(void (^)(id<MTLCommandBuffer>))block {
    if (block) [self addCompletedHandler:block];
}
- (void)setResponsibleProcess:(int)pid {}
- (int)responsibleProcess { return 0; }
- (void)encodeCacheHintTag:(uint64_t)tag resourceGroups:(const id *)groups count:(NSUInteger)count {}
- (void)encodeCacheHintFinalize:(uint64_t)tag resourceGroups:(const id *)groups count:(NSUInteger)count {}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet {}
- (void)useResidencySets:(const id<MTLResidencySet> *)residencySets count:(NSUInteger)count {}
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor {
    static std::atomic<uint32_t> sRp{0};
    if (sRp.fetch_add(1, std::memory_order_relaxed) == 0U) {
        MTLRenderPassColorAttachmentDescriptor *ca = renderPassDescriptor ? renderPassDescriptor.colorAttachments[0] : nil;
        nnv_klog("first renderPass %lux%lu fmt=%lu load=%lu",
                 (unsigned long)(ca && ca.texture ? ca.texture.width : 0),
                 (unsigned long)(ca && ca.texture ? ca.texture.height : 0),
                 (unsigned long)(ca && ca.texture ? ca.texture.pixelFormat : 0),
                 (unsigned long)(ca ? ca.loadAction : 0));
    }
    return [[NNVRenderCommandEncoder alloc] initWithCommandBuffer:self descriptor:renderPassDescriptor];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [[NNVComputeCommandEncoder alloc] initWithCommandBuffer:self];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)computePassDescriptor {
    return [[NNVComputeCommandEncoder alloc] initWithCommandBuffer:self];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    return [[NNVComputeCommandEncoder alloc] initWithCommandBuffer:self];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    return [[NNVBlitCommandEncoder alloc] initWithCommandBuffer:self];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)blitPassDescriptor {
    return [[NNVBlitCommandEncoder alloc] initWithCommandBuffer:self];
}
@end

@implementation NNVCommandQueue
+ (const char *)nnvRefClass { return "IOGPUMetalCommandQueue"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLCommandQueue"; }
- (instancetype)initWithState:(NNVDeviceState *)state {
    self = [super init];
    if (self) {
        _state = state;
        _device = state ? state->_device : nil;
    }
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandBuffer>)commandBuffer {
    return [[NNVCommandBuffer alloc] initWithQueue:self];
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    return [[NNVCommandBuffer alloc] initWithQueue:self];
}
- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor {
    return [[NNVCommandBuffer alloc] initWithQueue:self];
}
- (void)insertDebugCaptureBoundary {}
- (void)finish {}
- (void)setCompletionQueue:(dispatch_queue_t)queue {}
- (void)setSubmissionQueue:(dispatch_queue_t)queue {}
- (BOOL)setGPUPriority:(NSUInteger)priority { return YES; }
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(uint16_t)offset { return YES; }
- (NSUInteger)getGPUPriority { return 1; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority { return YES; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(uint16_t)offset { return YES; }
- (NSUInteger)getBackgroundGPUPriority { return 1; }
- (BOOL)setBackgroundEnable:(BOOL)enable { return YES; }
- (BOOL)isBackgroundEnabled { return NO; }
- (void)setExecutionEnabled:(BOOL)enable {}
- (BOOL)executionEnabled { return YES; }
- (void)setSkipRender:(BOOL)skip {}
- (BOOL)skipRender { return NO; }
- (void)setProfilingEnabled:(BOOL)e {}
- (BOOL)isProfilingEnabled { return NO; }
- (void)setResponsibleProcess:(int)pid {}
- (int)responsibleProcess { return 0; }
- (void)addResidencySet:(id<MTLResidencySet>)residencySet {}
- (void)addResidencySets:(const id<MTLResidencySet> *)residencySets count:(NSUInteger)count {}
- (void)removeResidencySet:(id<MTLResidencySet>)residencySet {}
- (void)removeResidencySets:(const id<MTLResidencySet> *)residencySets count:(NSUInteger)count {}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet {}
- (void)useResidencySets:(const id<MTLResidencySet> *)residencySets count:(NSUInteger)count {}
@end

// ============================================================================
// Dynamic _MTLDevice Subclass Methods (#179.4)
// ============================================================================
@interface NNVDeviceMethods : NSObject
@end

@implementation NNVDeviceMethods

- (NSString *)name {
    NNVDeviceState *st = nnv_state(self);
    if (st && (st->_caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B ||
               st->_caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B_120)) {
        return @"NVIDIA GB10B (NativeMetal NAK)";
    }
    return @"NVIDIA Orin GA10B (NativeMetal NAK)";
}

- (uint64_t)registryID {
    NNVDeviceState *st = nnv_state(self);
    return st ? st->_registryID : 0ULL;
}

- (NSString *)vendorName { return @"NVIDIA"; }
- (NSString *)productName {
    NNVDeviceState *st = nnv_state(self);
    return (st && (st->_caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B ||
                   st->_caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B_120))
        ? @"NVIDIA GB10B" : @"NVIDIA Orin GA10B";
}
- (NSString *)familyName {
    NNVDeviceState *st = nnv_state(self);
    return (st && (st->_caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B ||
                   st->_caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B_120))
        ? @"GB10B" : @"GA10B";
}
- (uint64_t)featureProfile { return 10002; }
- (BOOL)isSystemDefaultDevice { return YES; }
- (uint64_t)sharedMemorySize { return [self recommendedMaxWorkingSetSize]; }
- (NSUInteger)gpuCoreCount { return 16; }
- (NSUInteger)commandQueueLimit { return 64; }
- (NSUInteger)currentCommandQueueCount { return 1; }
- (uint64_t)cmdBufArgsSize { return 48; }
- (uint64_t)queryTimestampFrequency { return 1000000000ULL; }
- (NSUInteger)singleFPConfig { return 0x54u; }
- (NSUInteger)halfFPConfig { return 0x0eu; }
- (NSUInteger)doubleFPConfig { return 0; }
- (void)initLimits {
    extern void nnv_fill_base_limits(id device);
    nnv_fill_base_limits(self);
}
- (void)initFeatureQueries {}
- (void)initGPUFamilySupport {}
- (void)initWorkarounds {}
- (void)initDefaultLogState {}
- (void)initProgressTracking {}
- (void)initSerializationPaths {}
- (void)initializeLegacyCompilerProcessCountFallbacks {}
- (void)unloadShaderCaches {}
- (void)kickCleanupQueue {}
- (void)updateGPUSelectionProperties {}
- (void)updateResourcePoolPurgeability {}
- (void)periodicUpdateResourcePoolPurgeability {}
- (void)cancelPeriodicUpdateResourcePoolPurgeability {}
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes { return 16; }
- (NSUInteger)iosurfaceTextureAlignmentBytes { return 16; }
- (NSUInteger)linearTextureAlignmentBytes { return 64; }
- (NSUInteger)deviceLinearTextureAlignmentBytes { return 64; }
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes { return 64; }
- (NSUInteger)linearTextureArrayAlignmentBytes { return 64; }
- (NSUInteger)linearTextureArrayAlignmentSlice { return 64; }
- (NSUInteger)minBufferNoCopyAlignmentBytes { return 4096; }
- (NSUInteger)minConstantBufferAlignmentBytes { return 64; }
- (NSUInteger)minLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format { return 256; }
- (NSUInteger)minLinearTextureBaseAddressAlignmentForDescriptor:(MTLTextureDescriptor *)desc { return 64; }
- (NSUInteger)minLinearTexturePitchAlignmentForDescriptor:(MTLTextureDescriptor *)desc mustMatchExactly:(NSUInteger *)mustMatchExactly {
    if (mustMatchExactly) *mustMatchExactly = 0;
    return 64;
}
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)desc {
    if (!desc) return 256;
    return static_cast<NSUInteger>(nnv_align_up(std::max<NSUInteger>(1, desc.width) * nnv_bytes_per_pixel(desc.pixelFormat), 64ULL));
}
- (NSUInteger)maxColorAttachments { return 8; }
- (NSUInteger)maxFramebufferStorageBits { return 512; }
- (NSUInteger)maxVertexBuffers { return 31; }
- (NSUInteger)maxFragmentBuffers { return 31; }
- (NSUInteger)maxComputeBuffers { return 31; }
- (NSUInteger)maxVertexTextures { return 16; }
- (NSUInteger)maxFragmentTextures { return 16; }
- (NSUInteger)maxComputeTextures { return 16; }
- (NSUInteger)maxVertexSamplers { return 16; }
- (NSUInteger)maxFragmentSamplers { return 16; }
- (NSUInteger)maxComputeSamplers { return 16; }
- (NSUInteger)maxVertexInlineDataSize { return 4096; }
- (NSUInteger)maxFragmentInlineDataSize { return 4096; }
- (NSUInteger)maxComputeInlineDataSize { return 4096; }
- (NSUInteger)maxVertexAttributes { return 16; }
- (NSUInteger)maxInterpolants { return 32; }
- (NSUInteger)maxInterpolatedComponents { return 128; }
- (NSUInteger)maxViewportCount { return 1; }
- (NSUInteger)maxTextureWidth1D { return 16384; }
- (NSUInteger)maxTextureWidth2D { return 16384; }
- (NSUInteger)maxTextureHeight2D { return 16384; }
- (NSUInteger)maxTextureDimensionCube { return 16384; }
- (NSUInteger)maxTextureWidth3D { return 2048; }
- (NSUInteger)maxTextureHeight3D { return 2048; }
- (NSUInteger)maxTextureDepth3D { return 2048; }
- (NSUInteger)maxTextureLayers { return 2048; }
- (NSUInteger)maxTextureBufferWidth { return 65536; }
- (NSUInteger)maxTotalComputeThreadsPerThreadgroup { return 1024; }
- (NSUInteger)maxComputeThreadgroupMemory { return 32768; }
- (NSUInteger)maxComputeThreadgroupMemoryAlignmentBytes { return 16; }
- (NSUInteger)maxConstantBufferArguments { return 31; }
- (NSUInteger)maxFunctionConstantIndices { return 65536; }
- (NSUInteger)maxVertexAmplificationCount { return 1; }
- (NSUInteger)maxVertexAmplificationFactor { return 1; }
- (BOOL)supportsTileShaders { return NO; }
- (BOOL)supportsImageBlocks { return NO; }
- (BOOL)supportsMemorylessRenderTargets { return NO; }
- (BOOL)supportsMeshShaders { return NO; }
- (BOOL)supportsBinaryArchives { return NO; }
- (BOOL)supportsPipelineLibraries { return NO; }
- (BOOL)supportsRenderToLinearTextures { return YES; }
- (BOOL)supportsLinearTextureFromSharedBuffer { return YES; }
- (BOOL)supportsSharedStorageTextures { return YES; }
- (BOOL)supportsBufferWithIOSurface { return YES; }
- (BOOL)supportsPrimitiveType:(MTLPrimitiveType)primitiveType { return primitiveType <= MTLPrimitiveTypeTriangleStrip; }
- (BOOL)supportsSampleCount:(NSUInteger)sampleCount { return [self supportsTextureSampleCount:sampleCount]; }
- (BOOL)deviceSupportsFeatureSet:(NSUInteger)featureSet { return [self supportsFeatureSet:(MTLFeatureSet)featureSet]; }
- (BOOL)deviceOrFeatureProfileSupportsFeatureSet:(NSUInteger)featureSet { return [self supportsFeatureSet:(MTLFeatureSet)featureSet]; }
- (void)sampleTimestamps:(MTLTimestamp *)cpuTimestamp gpuTimestamp:(MTLTimestamp *)gpuTimestamp {
    const uint64_t ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (cpuTimestamp) *cpuTimestamp = (MTLTimestamp)ns;
    if (gpuTimestamp) *gpuTimestamp = (MTLTimestamp)ns;
}
- (void)getDefaultSamplePositions:(MTLSamplePosition *)positions count:(NSUInteger)count {
    if (!positions || count == 0) return;
    for (NSUInteger i = 0; i < count; ++i) positions[i] = MTLSamplePositionMake(0.5f, 0.5f);
}
- (BOOL)isBuiltIn { return YES; }
- (BOOL)supportPriorityBand { return NO; }
- (BOOL)supportsBackgroundAppRole { return NO; }
- (BOOL)isSlotted { return NO; }
- (BOOL)supportsResourceDetachBacking { return NO; }
- (BOOL)supportsVertexAmplification { return NO; }
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count { return count == 1; }
- (uint64_t)maxTransferRate { return 0; }
- (uint64_t)location { return 0; }
- (uint64_t)locationNumber { return 0; }
- (uint64_t)peerGroupID { return 0; }
- (uint32_t)peerIndex { return 0; }
- (uint32_t)peerCount { return 1; }
- (uint64_t)dedicatedMemorySize { return 0; }
- (uint32_t)hwResourcePoolCount { return 0; }
- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode { (void)mode; }
- (void)setQosLevel:(NSUInteger)level { (void)level; }
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint { return NO; }
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)layerCount { return NO; }
- (BOOL)supportsTessellation { return NO; }
- (BOOL)supportsIndirectTessellation { return NO; }
- (BOOL)supportsIndirectStageInRegion { return NO; }
- (BOOL)supportsGFXIndirectCommandBuffers { return NO; }
- (BOOL)supportsCMPIndirectCommandBuffers { return NO; }
- (BOOL)supports3DBCTextures { return NO; }
- (BOOL)supportsBinaryLibraries { return NO; }
- (BOOL)supportsStatefulDynamicLibraries { return NO; }
- (BOOL)supportsMSAADepthResolve { return NO; }
- (BOOL)supportsMSAADepthResolveFilter { return NO; }
- (BOOL)supportsMSAAStencilResolve { return NO; }
- (BOOL)supportsMSAAStencilResolveFilter { return NO; }
- (BOOL)supportsGPUStatistics { return NO; }
- (BOOL)supportsPerformanceStateAssertion { return NO; }
- (BOOL)supportsHeapAccelerationStructureAllocation { return NO; }
- (BOOL)supportsRayTracingPerPrimitiveData { return NO; }
- (BOOL)supportsRayTracingIndirectInstanceAccelerationStructureBuild { return NO; }
- (BOOL)supportsRayTracingExtendedVertexFormats { return NO; }
- (BOOL)supportsRayTracingMultiLevelInstancing { return NO; }
- (BOOL)supportsRayTracingICBs { return NO; }
- (BOOL)supportsRayTracingGPUTableUpdateBuffers { return NO; }
- (BOOL)supportsRayTracingBuffersFromTables { return NO; }
- (BOOL)supportsRayTracingCurves { return NO; }
- (BOOL)areBarycentricCoordsSupported { return YES; }
- (BOOL)isFloat32FilteringSupported { return YES; }
- (BOOL)isMsaa32bSupported { return YES; }
- (BOOL)supportsQueryTextureLOD { return YES; }
- (BOOL)supportsBCTextureCompression { return YES; }
- (BOOL)isBCTextureCompressionSupported { return YES; }
- (BOOL)supportsASTCTextureCompression { return NO; }
- (BOOL)isASTCPixelFormatsSupported { return NO; }
- (BOOL)supportsProgrammableBlending { return NO; }
- (BOOL)isFramebufferReadSupported { return NO; }
- (BOOL)supportsPlacementHeaps { return YES; }
- (BOOL)isPlacementHeapSupported { return YES; }
- (BOOL)supportsResourceHeaps { return YES; }
- (BOOL)supportsSharedStorageHeapResources { return YES; }
- (BOOL)supportsBufferlessClientStorageTexture { return NO; }
- (BOOL)supportsLinearTexture2DArray { return YES; }
- (BOOL)supports2DLinearTexArraySPI { return YES; }
- (BOOL)supportsTextureSwizzle { return YES; }
- (BOOL)supportsSRGBwrites { return YES; }
- (BOOL)supportsBGR10A2 { return NO; }
- (BOOL)supportsExtendedXR10Formats { return NO; }
- (BOOL)isRGB10A2GammaSupported { return NO; }
- (BOOL)supportsExtendedYUVFormats { return NO; }
- (BOOL)supportsNonUniformThreadgroupSize { return YES; }
- (BOOL)supportsBaseVertexInstanceDrawing { return YES; }
- (BOOL)supportsIndirectDrawAndDispatch { return NO; }
- (BOOL)supportsDepthClipMode { return YES; }
- (BOOL)supportsSamplerCompareFunction { return NO; }
- (BOOL)supportsBlackOrWhiteSamplerBorderColors { return YES; }
- (BOOL)supportsReadWriteBufferArguments { return YES; }
- (BOOL)supportsReadWriteTextureArguments { return YES; }
- (BOOL)supportsReadWriteTextureArgumentsTier2 { return YES; }
- (BOOL)supportsFragmentBufferWrites { return YES; }
- (BOOL)supportsRenderMemoryBarrier { return YES; }
- (BOOL)supportsComputeMemoryBarrier { return YES; }
- (BOOL)supportsConcurrentComputeDispatch { return YES; }
- (BOOL)supportsCombinedMSAAStoreAndResolveAction { return YES; }
- (BOOL)supportsViewportAndScissorArray { return NO; }
- (BOOL)supportsArrayOfTextures { return YES; }
- (BOOL)supportsArrayOfSamplers { return YES; }
- (BOOL)supportsArgumentBuffers { return YES; }
- (BOOL)supportsArgumentBuffersTier2 { return YES; }
- (BOOL)supportsNativeHardwareFP16 { return YES; }
- (BOOL)supportsSIMDGroup { return YES; }
- (BOOL)supportsSIMDShufflesAndBroadcast { return YES; }
- (BOOL)supportsSIMDReduction { return YES; }
- (BOOL)supportsQuadGroup { return YES; }
- (BOOL)supportsQuadShufflesAndBroadcast { return YES; }
- (BOOL)supportsQuadReduction { return YES; }
- (BOOL)supportsInt64 { return YES; }
- (BOOL)supportsYCBCRFormats { return NO; }
- (BOOL)supportsLargeFramebufferConfigs { return YES; }
- (BOOL)isLargeMRTSupported { return YES; }
- (BOOL)supportsRenderPassWithoutRenderTarget { return NO; }
- (BOOL)supportsLayeredRendering { return YES; }
- (BOOL)supportsFragmentOnlyEncoders { return NO; }
- (BOOL)supportsDepthBoundsTesting { return NO; }
- (BOOL)supportsSparseTextures { return NO; }
- (BOOL)supportsSparseHeaps { return NO; }
- (BOOL)supportsPlacementSparse { return NO; }
- (BOOL)supportsRasterOrderGroups { return NO; }
- (BOOL)supportsVariableRateRasterization { return NO; }
- (BOOL)areWritableHeapsEnabled { return NO; }
- (BOOL)areGPUAssertionsEnabled { return NO; }
- (BOOL)metalAssertionsEnabled { return NO; }
- (void)setMetalAssertionsEnabled:(BOOL)enabled { (void)enabled; }
- (BOOL)requiresBFloat16Emulation { return YES; }
- (BOOL)requiresMeshShaderEmulation { return NO; }
- (BOOL)requiresRaytracingEmulation { return NO; }
- (BOOL)supportsMTL4CommandQueue { return NO; }
- (BOOL)supportsMTL4CommandAllocator { return NO; }
- (BOOL)supportsMTL4Compiler { return NO; }
- (BOOL)supportsMTL4ComputeCommandEncoder { return NO; }
- (BOOL)supportsMTL4RenderCommandEncoder { return NO; }
- (BOOL)supportsMTL4Counters { return NO; }
- (BOOL)supportsTensors { return NO; }
- (BOOL)supportsDynamicAttributeStride { return YES; }
- (BOOL)supportsSharedTextureHandles { return YES; }
- (BOOL)supportsPrimitiveRestartOverride { return YES; }
- (BOOL)supportsMirrorClampToEdgeSamplerMode { return YES; }
- (BOOL)supports32bpcMSAATextures { return YES; }
- (BOOL)supportsTexture2DMultisampleArray { return NO; }
- (BOOL)supportsCustomBorderColor { return NO; }
- (BOOL)supportsSamplerAddressModeClampToHalfBorder { return NO; }
- (BOOL)supportsForceSeamsOnCubemaps { return NO; }
- (BOOL)supportsUnalignedVertexFetch { return YES; }
- (NSInteger)defaultTextureWriteRoundingMode { return 0; }
- (NSUInteger)bufferRobustnessSupport { return 0; }
- (NSUInteger)sparseTexturesSupport { return 0; }
- (NSUInteger)maxTessellationFactor { return 0; }
- (NSUInteger)maxCustomSamplePositions { return 0; }
- (float)maxLineWidth { return 1.0f; }
- (float)maxPointSize { return 511.0f; }
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)t pixelFormat:(MTLPixelFormat)f sampleCount:(NSUInteger)s { return MTLSizeMake(0, 0, 0); }
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)t pixelFormat:(MTLPixelFormat)f sampleCount:(NSUInteger)s sparsePageSize:(MTLSparsePageSize)p { return MTLSizeMake(0, 0, 0); }
- (BOOL)supportsRenderDynamicLibraries { return NO; }
- (BOOL)supportsRaytracingFromRender { return NO; }
- (BOOL)supportsFunctionPointersFromRender { return NO; }
- (BOOL)hasUnifiedMemory { return YES; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }
- (BOOL)isDepth24Stencil8PixelFormatSupported { return NO; }
- (BOOL)depth24Stencil8PixelFormatSupported { return NO; }
- (BOOL)areProgrammableSamplePositionsSupported { return NO; }
- (BOOL)areRasterOrderGroupsSupported { return NO; }
- (BOOL)supportsRaytracing { return NO; }
- (BOOL)supportsFunctionPointers { return NO; }
- (BOOL)supportsDynamicLibraries { return NO; }
- (BOOL)supportsPrimitiveMotionBlur { return NO; }
- (BOOL)supports32BitFloatFiltering { return YES; }
- (BOOL)supports32BitMSAA { return YES; }
- (BOOL)supportsPullModelInterpolation { return YES; }
- (BOOL)supportsShaderBarycentricCoordinates { return YES; }
- (uint64_t)recommendedMaxWorkingSetSize {
    return NSProcessInfo.processInfo.physicalMemory / 3ULL * 2ULL;
}
- (NSUInteger)maxThreadgroupMemoryLength { return 49152U; }
- (NSUInteger)maxBufferLength { return 256ULL * 1024ULL * 1024ULL; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 64); }
- (NSUInteger)currentAllocatedSize { return 0; }
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format { return 256U; }
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format { return 256U; }
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier2; }
- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount { return sampleCount == 1 || sampleCount == 2 || sampleCount == 4; }
- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet {
    return (featureSet >= 10000 && featureSet <= 10005);
}
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
    switch (gpuFamily) {
        case MTLGPUFamilyCommon1:
        case MTLGPUFamilyCommon2:
        case MTLGPUFamilyCommon3:
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        case MTLGPUFamilyMac1:
#pragma clang diagnostic pop
        case MTLGPUFamilyMac2:
        case MTLGPUFamilyMetal3:
            return YES;
        case MTLGPUFamilyApple3: {
            const char *prog = getprogname();
            return (prog && strcmp(prog, "WindowServer") == 0);
        }
        default:
            return NO;
    }
}
- (void)_setAcceleratorService:(id)service {
    NNVDeviceState *st = nnv_state(self);
    if (st) st->_acceleratorService = service;
}
- (id)_acceleratorService {
    NNVDeviceState *st = nnv_state(self);
    return st ? st->_acceleratorService : nil;
}
- (void)_setDeviceWrapper:(id)wrapper {
    NNVDeviceState *st = nnv_state(self);
    if (st) st->_deviceWrapper = wrapper;
}
- (id)_deviceWrapper {
    NNVDeviceState *st = nnv_state(self);
    id w = st ? st->_deviceWrapper : nil;
    return w ? w : self;
}
- (id)architecture {
    return [[NNVArchitecture alloc] init];
}
- (id)targetDeviceArchitecture {
    return [self architecture];
}
- (void)doesNotRecognizeSelector:(SEL)aSelector {
    nnv_klog("UNRECOGNIZED -[%s %s]", class_getName(object_getClass(self)), sel_getName(aSelector));
    [super doesNotRecognizeSelector:aSelector];
}
- (unsigned)acceleratorPort {
    NNVDeviceState *st = nnv_state(self);
    return st ? st->_accelPort : 0U;
}

- (id<MTLCommandQueue>)newCommandQueue {
    static std::atomic<uint32_t> sQ{0};
    if (sQ.fetch_add(1, std::memory_order_relaxed) == 0U) nnv_klog("first newCommandQueue");
    return [[NNVCommandQueue alloc] initWithState:nnv_state(self)];
}
- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    static std::atomic<uint32_t> sQ2{0};
    if (sQ2.fetch_add(1, std::memory_order_relaxed) == 0U) nnv_klog("first newCommandQueueWithMax");
    return [[NNVCommandQueue alloc] initWithState:nnv_state(self)];
}
- (id<MTLCommandQueue>)newCommandQueueWithDescriptor:(id)descriptor {
    static std::atomic<uint32_t> sQ3{0};
    if (sQ3.fetch_add(1, std::memory_order_relaxed) == 0U) nnv_klog("first newCommandQueueWithDescriptor");
    return [[NNVCommandQueue alloc] initWithState:nnv_state(self)];
}
- (id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor *)desc error:(NSError **)error {
    NNVResidencySet *rs = [[NNVResidencySet alloc] init];
    rs->_device = self;
    if (desc && desc.label) rs->_label = [desc.label copy];
    return rs;
}
- (id)newPipelineLibraryWithFilePath:(NSString *)filepath error:(NSError **)error {
    if (error) {
        *error = [NSError errorWithDomain:@"NativeNvidiaMetal" code:-8
                                 userInfo:@{NSLocalizedDescriptionKey: @"precompiled Apple pipeline library unsupported"}];
    }
    return nil;
}
- (BOOL)allowLibrariesFromOtherPlatforms { return YES; }
- (NSDictionary *)libraryCacheStats { return @{}; }
- (NSDictionary *)pipelineCacheStats { return @{}; }
- (NSArray *)getShaderCacheKeys { return @[]; }
- (id)compileVisibleFunction:(id<MTLFunction>)function withDescriptor:(id)desc error:(NSError **)error {
    if (error) {
        *error = [NSError errorWithDomain:@"NativeNvidiaMetal" code:-8
                                 userInfo:@{NSLocalizedDescriptionKey: @"visible functions unsupported"}];
    }
    return nil;
}
- (id)compileVisibleFunction:(id<MTLFunction>)function withDescriptor:(id)desc destinationBinaryArchive:(id)archive error:(NSError **)error {
    return [self compileVisibleFunction:function withDescriptor:desc error:error];
}
- (void)compileVisibleFunction:(id<MTLFunction>)function withDescriptor:(id)desc completionHandler:(void (^)(id, NSError *))handler {
    if (handler) {
        NSError *err = nil;
        id fn = [self compileVisibleFunction:function withDescriptor:desc error:&err];
        handler(fn, err);
    }
}
- (void)newPrecompiledComputePipelineStateWithDescriptor:(id)desc options:(MTLPipelineOption)opts pipelineCache:(id)cache completionHandler:(void (^)(id, NSError *))handler {
    if (handler) {
        handler(nil, [NSError errorWithDomain:@"NativeNvidiaMetal" code:-8
                                     userInfo:@{NSLocalizedDescriptionKey: @"precompiled pipeline unsupported"}]);
    }
}
- (void)newPrecompiledRenderPipelineStateWithDescriptor:(id)desc options:(MTLPipelineOption)opts pipelineCache:(id)cache completionHandler:(void (^)(id, NSError *))handler {
    if (handler) {
        handler(nil, [NSError errorWithDomain:@"NativeNvidiaMetal" code:-8
                                     userInfo:@{NSLocalizedDescriptionKey: @"precompiled pipeline unsupported"}]);
    }
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment { return 0; }
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    return [[NNVBuffer alloc] initWithState:nnv_state(self) length:length options:options initialBytes:nullptr];
}
- (id<MTLBuffer>)newBufferWithBytes:(const void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options {
    return [[NNVBuffer alloc] initWithState:nnv_state(self) length:length options:options initialBytes:pointer];
}
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options deallocator:(void (^)(void *, NSUInteger))deallocator {
    return [[NNVBuffer alloc] initWithState:nnv_state(self) bytesNoCopy:pointer length:length options:options];
}
- (id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)surface {
    return [[NNVBuffer alloc] initWithState:nnv_state(self) iosurface:surface];
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    return [[NNVTexture alloc] initWithState:nnv_state(self) descriptor:descriptor];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor iosurface:(IOSurfaceRef)iosurface plane:(NSUInteger)plane {
    return [[NNVTexture alloc] initWithState:nnv_state(self) descriptor:descriptor iosurface:iosurface plane:plane];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor iosurface:(IOSurfaceRef)iosurface plane:(NSUInteger)plane slice:(NSUInteger)slice {
    return [[NNVTexture alloc] initWithState:nnv_state(self) descriptor:descriptor iosurface:iosurface plane:plane];
}

- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor {
    NNVSamplerState *s = [[NNVSamplerState alloc] init];
    s->_device = self;
    s->_normalizedCoords = descriptor ? descriptor.normalizedCoordinates : true;
    s->_linearFilter = descriptor ? (descriptor.minFilter == MTLSamplerMinMagFilterLinear ||
                                     descriptor.magFilter == MTLSamplerMinMagFilterLinear) : false;
    return s;
}
- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor {
    NNVDepthStencilState *ds = [[NNVDepthStencilState alloc] init];
    ds->_device = self;
    return ds;
}
- (id<MTLFence>)newFence {
    NNVFence *f = [[NNVFence alloc] init];
    f->_device = self;
    return f;
}
- (NSMutableDictionary *)copyIOSurfaceSharedTextureProperties:(MTLTextureDescriptor *)desc {
    if (!desc || desc.width == 0 || desc.height == 0 || desc.textureType != MTLTextureType2D ||
        desc.mipmapLevelCount > 1 || desc.sampleCount > 1 || desc.arrayLength > 1 || desc.depth > 1) {
        return nil;
    }
    uint32_t bpp = nnv_bytes_per_pixel(desc.pixelFormat);
    NSUInteger bpr = static_cast<NSUInteger>(nnv_align_up(desc.width * bpp, 64ULL));
    if (bpp == 0 || bpr == 0 || desc.height > (NSUInteger)(UINT32_MAX / bpr)) {
        return nil;
    }
    return [@{
        (id)kIOSurfaceWidth: @(desc.width),
        (id)kIOSurfaceHeight: @(desc.height),
        (id)kIOSurfaceBytesPerElement: @(bpp),
        (id)kIOSurfaceBytesPerRow: @(bpr),
        (id)kIOSurfaceAllocSize: @((uint64_t)bpr * (uint64_t)desc.height),
    } mutableCopy];
}
- (id<MTLTexture>)newSharedTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    NSMutableDictionary *props = [self copyIOSurfaceSharedTextureProperties:descriptor];
    if (!props) return nil;
    IOSurfaceRef surf = IOSurfaceCreate((CFDictionaryRef)props);
    if (!surf) return nil;
    id<MTLTexture> tex = [self newTextureWithDescriptor:descriptor iosurface:surf plane:0];
    CFRelease(surf);
    return tex;
}
- (id<MTLTexture>)newSharedTextureWithHandle:(MTLSharedTextureHandle *)sharedHandle {
    if (!sharedHandle || ![sharedHandle respondsToSelector:@selector(ioSurface)]) return nil;
    IOSurfaceRef surf = [sharedHandle ioSurface];
    if (!surf) return nil;
    size_t w = IOSurfaceGetWidth(surf);
    size_t h = IOSurfaceGetHeight(surf);
    if (w == 0 || h == 0) return nil;
    OSType pfmt = IOSurfaceGetPixelFormat(surf);
    MTLPixelFormat mtlFmt = MTLPixelFormatBGRA8Unorm;
    if (pfmt == 'RGBA') mtlFmt = MTLPixelFormatRGBA8Unorm;
    else if (pfmt == 'RGhA') mtlFmt = MTLPixelFormatRGBA16Float;
    else if (pfmt == 'L008') mtlFmt = MTLPixelFormatR8Unorm;
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:mtlFmt width:w height:h mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    return [self newTextureWithDescriptor:desc iosurface:surf plane:0];
}
- (id<MTLSharedEvent>)_newSharedEventWithIOSurfaceEvent:(id)iosEv {
    NNVSharedEvent *ev = [[NNVSharedEvent alloc] initWithIOSurfaceSharedEvent:iosEv];
    ev->_device = self;
    return ev;
}
- (id<MTLSharedEvent>)newSharedEvent {
    return [self _newSharedEventWithIOSurfaceEvent:nil];
}
- (id<MTLSharedEvent>)newSharedEventWithOptions:(NSInteger)options {
    id iosEv = nil;
    Class cls = NSClassFromString(@"IOSurfaceSharedEvent");
    if (cls && [cls instancesRespondToSelector:@selector(initWithOptions:)]) {
        iosEv = [(id<NNVIOSurfaceSharedEventProtocol>)[cls alloc] initWithOptions:(uint64_t)options];
    }
    return [self _newSharedEventWithIOSurfaceEvent:iosEv];
}
- (id<MTLSharedEvent>)newSharedEventWithHandle:(MTLSharedEventHandle *)handle {
    if (!handle || ![handle respondsToSelector:@selector(eventPort)]) return nil;
    mach_port_t port = [handle eventPort];
    if (!MACH_PORT_VALID(port)) return nil;
    Class cls = NSClassFromString(@"IOSurfaceSharedEvent");
    if (!cls || ![cls instancesRespondToSelector:@selector(initWithMachPort:)]) return nil;
    id iosEv = [(id<NNVIOSurfaceSharedEventProtocol>)[cls alloc] initWithMachPort:port];
    if (!iosEv) return nil;
    NNVSharedEvent *ev = (NNVSharedEvent *)[self _newSharedEventWithIOSurfaceEvent:iosEv];
    if (handle.label) ev.label = handle.label;
    return ev;
}
- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)machPort {
    if (!MACH_PORT_VALID(machPort)) return nil;
    Class cls = NSClassFromString(@"IOSurfaceSharedEvent");
    if (!cls || ![cls instancesRespondToSelector:@selector(initWithMachPort:)]) return nil;
    id iosEv = [(id<NNVIOSurfaceSharedEventProtocol>)[cls alloc] initWithMachPort:machPort];
    return iosEv ? [self _newSharedEventWithIOSurfaceEvent:iosEv] : nil;
}
- (id<MTLEvent>)newEvent { return (id<MTLEvent>)[self newSharedEvent]; }
- (id<MTLEvent>)newEventWithOptions:(NSInteger)options { return [self newEvent]; }
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor error:(NSError **)error {
    if (error) {
        *error = [NSError errorWithDomain:@"NativeNvidiaMetal" code:-8
                                 userInfo:@{NSLocalizedDescriptionKey: @"MTLBinaryArchive unsupported"}];
    }
    return nil;
}
- (id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError **)error {
    if (error) {
        *error = [NSError errorWithDomain:MTLDynamicLibraryDomain code:MTLDynamicLibraryErrorUnsupported
                                 userInfo:@{NSLocalizedDescriptionKey: @"MTLDynamicLibrary unsupported"}];
    }
    return nil;
}
- (id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url error:(NSError **)error {
    if (error) {
        *error = [NSError errorWithDomain:MTLDynamicLibraryDomain code:MTLDynamicLibraryErrorUnsupported
                                 userInfo:@{NSLocalizedDescriptionKey: @"MTLDynamicLibrary unsupported"}];
    }
    return nil;
}
- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)desc {
    if (!desc) return {4096U, 4096U};
    uint64_t bpp = nnv_bytes_per_pixel(desc.pixelFormat);
    uint64_t w = std::max<uint64_t>(1ULL, desc.width);
    uint64_t h = std::max<uint64_t>(1ULL, desc.height);
    uint64_t d = std::max<uint64_t>(1ULL, desc.depth);
    uint64_t arr = std::max<uint64_t>(1ULL, desc.arrayLength);
    uint64_t row = nnv_align_up(w * bpp, 128ULL);
    uint64_t sz = row * h * d * arr;
    if (desc.mipmapLevelCount > 1U) sz = (sz * 3ULL) / 2ULL;
    sz = nnv_align_up(std::max<uint64_t>(sz, 4096ULL), 4096ULL);
    return {static_cast<NSUInteger>(sz), 4096U};
}
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    NSUInteger sz = static_cast<NSUInteger>(nnv_align_up(std::max<uint64_t>(length, 4096ULL), 4096ULL));
    return {sz, 4096U};
}
- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor {
    NNVHeap *h = [[NNVHeap alloc] init];
    h->_device = self;
    h->_state = nnv_state(self);
    h->_size = descriptor ? std::max<NSUInteger>(descriptor.size, 4096U) : 4096U;
    h->_storageMode = descriptor ? descriptor.storageMode : MTLStorageModeShared;
    h->_cpuCacheMode = descriptor ? descriptor.cpuCacheMode : MTLCPUCacheModeDefaultCache;
    h->_hazardTrackingMode = descriptor ? descriptor.hazardTrackingMode : MTLHazardTrackingModeDefault;
    h->_resourceOptions = descriptor ? descriptor.resourceOptions : MTLResourceStorageModeShared;
    h->_type = descriptor ? descriptor.type : MTLHeapTypeAutomatic;
    return h;
}

- (id<MTLLibrary>)newLibraryWithDescriptor:(MTLStitchedLibraryDescriptor *)descriptor error:(NSError **)error {
    return [[NNVLibrary alloc] initWithState:nnv_state(self) data:nil];
}
- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor error:(NSError **)error {
    return [[NNVLibrary alloc] initWithState:nnv_state(self) data:nil];
}
- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor completionHandler:(void (^)(id<MTLLibrary>, NSError *))completionHandler {
    if (completionHandler) completionHandler([[NNVLibrary alloc] initWithState:nnv_state(self) data:nil], nil);
}
- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
    NSData *nsData = nil;
    if (data) {
        NSMutableData *buf = [[NSMutableData alloc] init];
        dispatch_data_apply(data, ^bool(dispatch_data_t, size_t, const void *ptr, size_t size) {
            if (ptr && size > 0) [buf appendBytes:ptr length:size];
            return true;
        });
        nsData = buf;
    }
    return [[NNVLibrary alloc] initWithState:nnv_state(self) data:nsData];
}
- (id<MTLLibrary>)newLibraryWithFile:(NSString *)filepath error:(NSError **)error {
    NSData *d = filepath ? [NSData dataWithContentsOfFile:filepath] : nil;
    return [[NNVLibrary alloc] initWithState:nnv_state(self) data:d];
}
- (id<MTLLibrary>)newLibraryWithURL:(NSURL *)url error:(NSError **)error {
    NSData *d = url ? [NSData dataWithContentsOfURL:url] : nil;
    return [[NNVLibrary alloc] initWithState:nnv_state(self) data:d];
}
- (id<MTLLibrary>)newDefaultLibrary {
    return [self newDefaultLibraryWithBundle:[NSBundle mainBundle] error:nil];
}
- (id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle error:(NSError **)error {
    NSURL *url = bundle ? [bundle URLForResource:@"default" withExtension:@"metallib"] : nil;
    if (!url) return [[NNVLibrary alloc] initWithState:nnv_state(self) data:nil];
    return [self newLibraryWithURL:url error:error];
}
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options error:(NSError **)error {
    return [[NNVLibrary alloc] initWithState:nnv_state(self) data:nil];
}
- (void)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    id<MTLLibrary> lib = [self newLibraryWithSource:source options:options error:nil];
    if (completionHandler) completionHandler(lib, nil);
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor error:(NSError **)error {
    return [[NNVRenderPipelineState alloc] initWithState:nnv_state(self) descriptor:descriptor];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor options:(MTLPipelineOption)options reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection error:(NSError **)error {
    if (reflection) *reflection = nil;
    return [self newRenderPipelineStateWithDescriptor:descriptor error:error];
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor error:nil];
    if (completionHandler) completionHandler(pso, nil);
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor options:(MTLPipelineOption)options completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor error:nil];
    if (completionHandler) completionHandler(pso, nil, nil);
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction error:(NSError **)error {
    return [[NNVComputePipelineState alloc] initWithState:nnv_state(self) function:computeFunction];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction options:(MTLPipelineOption)options reflection:(MTLAutoreleasedComputePipelineReflection *)reflection error:(NSError **)error {
    if (reflection) *reflection = nil;
    return [self newComputePipelineStateWithFunction:computeFunction error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor error:(NSError **)error {
    return [self newComputePipelineStateWithFunction:(descriptor ? descriptor.computeFunction : nil) error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor options:(MTLPipelineOption)options reflection:(MTLAutoreleasedComputePipelineReflection *)reflection error:(NSError **)error {
    if (reflection) *reflection = nil;
    return [self newComputePipelineStateWithFunction:(descriptor ? descriptor.computeFunction : nil) error:error];
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction error:nil];
    if (completionHandler) completionHandler(pso, nil);
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction options:(MTLPipelineOption)options completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction error:nil];
    if (completionHandler) completionHandler(pso, nil, nil);
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descriptor error:nil];
    if (completionHandler) completionHandler(pso, nil);
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor options:(MTLPipelineOption)options completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descriptor error:nil];
    if (completionHandler) completionHandler(pso, nil, nil);
}

@end

static void nnv_register_spi_protocols(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        struct Entry {
            const char *className;
            const char *protoName;
        };
        const Entry entries[] = {
            {"NNVCommandQueue", "MTLCommandQueueSPI"},
            {"NNVCommandBuffer", "MTLCommandBufferSPI"},
            {"NNVBuffer", "MTLResourceSPI"},
            {"NNVBuffer", "MTLBufferSPI"},
            {"NNVTexture", "MTLResourceSPI"},
            {"NNVTexture", "MTLTextureSPI"},
            {"NNVHeap", "MTLHeapSPI"},
            {"NNVRenderCommandEncoder", "MTLRenderCommandEncoderSPI"},
            {"NNVComputeCommandEncoder", "MTLComputeCommandEncoderSPI"},
            {"NNVBlitCommandEncoder", "MTLBlitCommandEncoderSPI"},
            {"NNVRenderPipelineState", "MTLRenderPipelineStateSPI"},
            {"NNVComputePipelineState", "MTLComputePipelineStateSPI"},
            {"NNVSamplerState", "MTLSamplerStateSPI"},
            {"NNVDepthStencilState", "MTLDepthStencilStateSPI"},
            {"NNVFence", "MTLFenceSPI"},
            {"NNVSharedEvent", "MTLEventSPI"},
            {"NNVSharedEvent", "MTLSharedEventSPI"},
            {"NNVLibrary", "MTLLibrarySPI"},
            {"NNVFunction", "MTLFunctionSPI"},
            {"NNVResidencySet", "MTLResidencySetSPI"},
        };
        for (const Entry &e : entries) {
            Class c = objc_getClass(e.className);
            Protocol *p = objc_getProtocol(e.protoName);
            if (c && p) class_addProtocol(c, p);
        }
    });
}

void nnv_fill_base_limits(id device) {
    Class base = objc_getClass("_MTLDevice");
    SEL limitsSel = sel_registerName("limits");
    if (!base || !device || ![device isKindOfClass:base] || !class_getInstanceMethod(base, limitsSel)) {
        return;
    }
    uint8_t *limits = ((uint8_t *(*)(id, SEL))objc_msgSend)(device, limitsSel);
    if (!limits) return;
    const ptrdiff_t at = limits - (uint8_t *)(__bridge void *)device;
    const ptrdiff_t instance = (ptrdiff_t)class_getInstanceSize(base);
    if (at <= 0 || at >= instance) return;
    ptrdiff_t end = instance;
    bool found = false;
    unsigned ivarCount = 0;
    Ivar *ivars = class_copyIvarList(base, &ivarCount);
    for (unsigned i = 0; i < ivarCount; ++i) {
        const ptrdiff_t offset = ivar_getOffset(ivars[i]);
        if (offset == at) {
            const char *enc = ivar_getTypeEncoding(ivars[i]);
            if (enc && enc[0] == '{') found = true;
        } else if (offset > at && offset < end) {
            end = offset;
        }
    }
    free(ivars);
    if (!found || end - at < 8) return;
    const size_t size = (size_t)(end - at);
    unsigned mcount = 0;
    Method *methods = class_copyMethodList([NNVDeviceMethods class], &mcount);
    for (unsigned i = 0; i < mcount; ++i) {
        SEL sel = method_getName(methods[i]);
        const char *name = sel_getName(sel);
        if (!name) continue;
        if (strncmp(name, "max", 3) != 0 && strncmp(name, "min", 3) != 0 &&
            strstr(name, "Alignment") == nullptr) continue;
        Method own = methods[i];
        Method original = class_getInstanceMethod(base, sel);
        if (!own || !original) continue;
        const char *ownEnc = method_getTypeEncoding(own);
        const char *origEnc = method_getTypeEncoding(original);
        if (!ownEnc || !origEnc || ownEnc[0] != 'Q' || (origEnc[0] != 'Q' && origEnc[0] != 'I') ||
            method_getNumberOfArguments(own) != 2 || method_getNumberOfArguments(original) != 2) continue;
        const uint64_t value = (uint64_t)((NSUInteger (*)(id, SEL))method_getImplementation(own))(device, sel);
        for (size_t offset = 0; offset + 4u <= size; offset += 4u) {
            uint32_t saved = 0u;
            memcpy(&saved, limits + offset, 4u);
            const uint32_t marker = 0x5a17c000u | (uint32_t)(offset & 0xfffu);
            memcpy(limits + offset, &marker, 4u);
            uint64_t seen = (origEnc[0] == 'I')
                ? (uint64_t)((uint32_t (*)(id, SEL))method_getImplementation(original))(device, sel)
                : (uint64_t)((NSUInteger (*)(id, SEL))method_getImplementation(original))(device, sel);
            memcpy(limits + offset, &saved, 4u);
            if ((uint32_t)seen != marker || (seen >> 32) != 0ULL) continue;
            bool wide = false;
            if (origEnc[0] == 'Q' && offset + 8u <= size) {
                uint32_t next = 0u, one = 1u;
                memcpy(&next, limits + offset + 4u, 4u);
                memcpy(limits + offset, &marker, 4u);
                memcpy(limits + offset + 4u, &one, 4u);
                wide = (((uint64_t (*)(id, SEL))method_getImplementation(original))(device, sel) >> 32) == 1ULL;
                memcpy(limits + offset, &saved, 4u);
                memcpy(limits + offset + 4u, &next, 4u);
            }
            if (wide) {
                memcpy(limits + offset, &value, 8u);
            } else {
                const uint32_t narrow = (value > UINT32_MAX) ? UINT32_MAX : (uint32_t)value;
                memcpy(limits + offset, &narrow, 4u);
            }
            break;
        }
    }
    free(methods);
}

static BOOL nnv_resolve_device_instance_method(Class cls, SEL sel) {
    return nnv_resolve_ref_instance_method_dual(cls, sel, "IOGPUMetalDevice", "_MTLDevice");
}

static Class nnv_metal_device_class(void) {
    static Class deviceCls = Nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        nnv_register_spi_protocols();
        Class base = objc_getClass("_MTLDevice");
        if (!base) base = [NSObject class];
        Class cls = objc_allocateClassPair(base, "NNVMetalDevice", 0);
        if (!cls) {
            deviceCls = objc_getClass("NNVMetalDevice");
            return;
        }
        unsigned count = 0;
        Method *methods = class_copyMethodList([NNVDeviceMethods class], &count);
        for (unsigned i = 0; i < count; ++i) {
            class_addMethod(cls, method_getName(methods[i]),
                            method_getImplementation(methods[i]),
                            method_getTypeEncoding(methods[i]));
        }
        free(methods);
        class_addProtocol(cls, @protocol(MTLDevice));
        if (Protocol *spi = objc_getProtocol("MTLDeviceSPI")) {
            class_addProtocol(cls, spi);
        }
        class_addMethod(object_getClass(cls), @selector(resolveInstanceMethod:),
                        (IMP)nnv_resolve_device_instance_method, "B24@0:8:16");
        objc_registerClassPair(cls);
        deviceCls = cls;
    });
    return deviceCls;
}

// ============================================================================
// Discovery Shell (NSPrincipalClass = NativeNvidiaMetalDevice)
// ============================================================================
#if TARGET_OS_OSX
@interface IOGPUMetalDevice : NSObject
@end
@interface NativeNvidiaMetalDevice : IOGPUMetalDevice
#else
@interface _MTLDevice : NSObject
@end
@interface NativeNvidiaMetalDevice : _MTLDevice
#endif
- (instancetype)initWithAcceleratorPort:(unsigned)port;
@end

@implementation NativeNvidiaMetalDevice

- (instancetype)initWithAcceleratorPort:(unsigned)port {
    // Keep this IOGPUMetalDevice discovery shell alive forever because
    // -[IOGPUMetalDevice dealloc] crashes tearing down uninitialized _deviceRef state.
    // Return our separate dynamically subclassed _MTLDevice (`NNVMetalDevice`, #179.4).
    static NSMutableArray *sKeptShells = nil;
    static os_unfair_lock sKeptLock = OS_UNFAIR_LOCK_INIT;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ sKeptShells = [[NSMutableArray alloc] init]; });
    os_unfair_lock_lock(&sKeptLock);
    [sKeptShells addObject:self];
    os_unfair_lock_unlock(&sKeptLock);

    if (port == IO_OBJECT_NULL || !nnv_marker_present("NativeNvidiaMetal.publish")) {
        os_log(nnv_log(), "NativeNvidiaMetal: port=%u or publish marker missing, returning nil", port);
        return nil;
    }
    NNVDeviceState *state = [[NNVDeviceState alloc] initWithAcceleratorPort:port];
    if (!state) {
        return nil;
    }
    Class cls = nnv_metal_device_class();
    if (!cls) {
        return nil;
    }
    id deviceObj = [cls alloc];
    if (!deviceObj) {
        return nil;
    }
    state->_device = deviceObj;
    objc_setAssociatedObject(deviceObj, &kNNVDeviceStateKey, state, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    deviceObj = [deviceObj init];
    if (!deviceObj) {
        return nil;
    }
    CFPreferencesSetAppValue(CFSTR("CAEnableFramebufferCompression"), kCFBooleanFalse, kCFPreferencesCurrentApplication);
    CFPreferencesSetAppValue(CFSTR("CAEnableIOSurfaceCompression"), kCFBooleanFalse, kCFPreferencesCurrentApplication);
    nnv_fill_base_limits(deviceObj);
    nnv_klog("NNVMetalDevice init OK port=%u", port);
    os_log(nnv_log(), "NativeNvidiaMetal: returning NNVMetalDevice for port=%u", port);
    return (NativeNvidiaMetalDevice *)deviceObj;
}

@end

extern "C" id<MTLDevice> nm_nv_create_host_test_device(void) {
    NNVDeviceState *state = [[NNVDeviceState alloc] initWithAcceleratorPort:0];
    if (!state) return nil;
    Class cls = nnv_metal_device_class();
    if (!cls) return nil;
    id deviceObj = [cls alloc];
    if (!deviceObj) return nil;
    state->_device = deviceObj;
    objc_setAssociatedObject(deviceObj, &kNNVDeviceStateKey, state, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    deviceObj = [deviceObj init];
    if (!deviceObj) return nil;
    CFPreferencesSetAppValue(CFSTR("CAEnableFramebufferCompression"), kCFBooleanFalse, kCFPreferencesCurrentApplication);
    CFPreferencesSetAppValue(CFSTR("CAEnableIOSurfaceCompression"), kCFBooleanFalse, kCFPreferencesCurrentApplication);
    nnv_fill_base_limits(deviceObj);
    return (id<MTLDevice>)deviceObj;
}
