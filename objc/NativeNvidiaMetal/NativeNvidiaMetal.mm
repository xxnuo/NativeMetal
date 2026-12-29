// SPDX-License-Identifier: BSD-2-Clause-Patent
// macOS 27.3 arm64e NativeNvidiaMetal.bundle — Bare-Metal GA10B/GB10B Metal Runtime.
// Zero libLLVM, zero libdrm, zero libelf, zero zstd, zero Vulkan/Turnip, zero metal2vulkan.
// Release hygiene: zero @synchronized, zero C++/ObjC exceptions, zero _objc_msgSend$ stubs.

#include <TargetConditionals.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <IOKit/IOKitLib.h>
#ifndef kIOMapWriteCombineCache
#define kIOMapWriteCombineCache (4U << 8)
#endif
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <mach/mach.h>
#include <math.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <os/lock.h>
#include <os/log.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/nak_pipeline_cabi.h"
#include "native_nvidia_metal_ffi.h"
#include "NativeMetalXR10.h"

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
        case (MTLPixelFormat)313: // Apple internal padded RGB16Uint
        case (MTLPixelFormat)314: // Apple internal padded RGB16Sint
        case (MTLPixelFormat)315: // Apple internal padded RGB16Float
            return 8U;
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
        case MTLPixelFormatRGBA32Float:
        case (MTLPixelFormat)323: // Apple internal padded RGB32Uint
        case (MTLPixelFormat)324: // Apple internal padded RGB32Sint
        case (MTLPixelFormat)325: // Apple internal padded RGB32Float
            return 16U;
        case (MTLPixelFormat)300: // Apple internal padded RGB8Unorm
        case (MTLPixelFormat)301: // Apple internal padded RGB8Unorm_sRGB
        case (MTLPixelFormat)302: // Apple internal padded RGB8Snorm
        case (MTLPixelFormat)303: // Apple internal padded RGB8Uint
        case (MTLPixelFormat)304: // Apple internal padded RGB8Sint
            return 4U;
        case (MTLPixelFormat)552: // BGRA10_XR (RGBA16Float physical backing)
        case (MTLPixelFormat)553: // BGRA10_XR_sRGB (RGBA16Float physical backing)
        case (MTLPixelFormat)554: // BGR10_XR (RGBA16Float physical backing)
        case (MTLPixelFormat)555: // BGR10_XR_sRGB (RGBA16Float physical backing)
            return 8U;
        case MTLPixelFormatBC1_RGBA:
        case MTLPixelFormatBC1_RGBA_sRGB:
        case MTLPixelFormatBC4_RUnorm:
        case MTLPixelFormatBC4_RSnorm:
            return 8U;
        case MTLPixelFormatBC2_RGBA:
        case MTLPixelFormatBC2_RGBA_sRGB:
        case MTLPixelFormatBC3_RGBA:
        case MTLPixelFormatBC3_RGBA_sRGB:
        case MTLPixelFormatBC5_RGUnorm:
        case MTLPixelFormatBC5_RGSnorm:
        case MTLPixelFormatBC6H_RGBFloat:
        case MTLPixelFormatBC6H_RGBUfloat:
        case MTLPixelFormatBC7_RGBAUnorm:
        case MTLPixelFormatBC7_RGBAUnorm_sRGB:
            return 16U;
        case MTLPixelFormatDepth16Unorm:
            return 2U;
        case MTLPixelFormatStencil8:
            return 1U;
        case MTLPixelFormatDepth32Float:
        case MTLPixelFormatDepth24Unorm_Stencil8:
        case MTLPixelFormatX24_Stencil8:
            return 4U;
        case MTLPixelFormatDepth32Float_Stencil8:
        case MTLPixelFormatX32_Stencil8:
            return 8U;
        default:
            return 4U;
    }
}

static inline uint32_t nnv_hw_zt_fmt(MTLPixelFormat fmt) {
    // Verified against Mesa clc797.h NVC797_SET_ZT_FORMAT_V_*.
    switch (fmt) {
        case MTLPixelFormatDepth16Unorm:          return 0x13U; // Z16
        case MTLPixelFormatDepth32Float:          return 0x0AU; // ZF32
        case MTLPixelFormatStencil8:              return 0x17U; // S8
        case MTLPixelFormatDepth24Unorm_Stencil8:
        case MTLPixelFormatX24_Stencil8:          return 0x16U; // S8Z24
        case MTLPixelFormatDepth32Float_Stencil8:
        case MTLPixelFormatX32_Stencil8:          return 0x19U; // ZF32_X24S8
        default:                                  return 0U;
    }
}

static inline uint8_t nnv_zt_pte_kind(MTLPixelFormat fmt) {
    // Verified against Mesa tu102/dev_mmu.h NV_MMU_PTE_KIND_*.
    switch (fmt) {
        case MTLPixelFormatDepth16Unorm:          return 0x01U; // Z16
        case MTLPixelFormatStencil8:              return 0x02U; // S8
        case MTLPixelFormatDepth24Unorm_Stencil8:
        case MTLPixelFormatX24_Stencil8:          return 0x03U; // S8Z24
        case MTLPixelFormatDepth32Float_Stencil8:
        case MTLPixelFormatX32_Stencil8:          return 0x04U; // ZF32_X24S8
        case MTLPixelFormatDepth32Float:          return 0x7BU; // ZF32
        default:                                  return 0U;
    }
}

static inline bool nnv_is_depth_format(MTLPixelFormat fmt) {
    return fmt == MTLPixelFormatDepth16Unorm ||
           fmt == MTLPixelFormatDepth32Float ||
           fmt == MTLPixelFormatDepth24Unorm_Stencil8 ||
           fmt == MTLPixelFormatDepth32Float_Stencil8;
}

static inline bool nnv_is_stencil_format(MTLPixelFormat fmt) {
    return fmt == MTLPixelFormatStencil8 ||
           fmt == MTLPixelFormatDepth24Unorm_Stencil8 ||
           fmt == MTLPixelFormatDepth32Float_Stencil8 ||
           fmt == MTLPixelFormatX32_Stencil8 ||
           fmt == MTLPixelFormatX24_Stencil8;
}

static inline bool nnv_is_bc_format(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatBC1_RGBA:
        case MTLPixelFormatBC1_RGBA_sRGB:
        case MTLPixelFormatBC2_RGBA:
        case MTLPixelFormatBC2_RGBA_sRGB:
        case MTLPixelFormatBC3_RGBA:
        case MTLPixelFormatBC3_RGBA_sRGB:
        case MTLPixelFormatBC4_RUnorm:
        case MTLPixelFormatBC4_RSnorm:
        case MTLPixelFormatBC5_RGUnorm:
        case MTLPixelFormatBC5_RGSnorm:
        case MTLPixelFormatBC6H_RGBFloat:
        case MTLPixelFormatBC6H_RGBUfloat:
        case MTLPixelFormatBC7_RGBAUnorm:
        case MTLPixelFormatBC7_RGBAUnorm_sRGB:
            return true;
        default:
            return false;
    }
}

static inline bool nnv_is_xr10_format(MTLPixelFormat fmt) {
    const NSUInteger v = static_cast<NSUInteger>(fmt);
    return (v >= 550U && v <= 555U);
}

static inline uint32_t nnv_caller_bytes_per_pixel(MTLPixelFormat fmt) {
    if (nnv_is_xr10_mtl_format(fmt)) {
        return nnv_xr10_bytes_per_pixel(static_cast<uint16_t>(fmt));
    }
    return nnv_bytes_per_pixel(fmt);
}

static inline uint32_t nnv_row_bytes_for_mip(MTLPixelFormat fmt, NSUInteger mw) {
    const uint32_t bpp = nnv_bytes_per_pixel(fmt);
    if (nnv_is_bc_format(fmt)) {
        return static_cast<uint32_t>(((mw + 3U) / 4U) * bpp);
    }
    return static_cast<uint32_t>(mw * bpp);
}

static inline uint32_t nnv_row_count_for_mip(MTLPixelFormat fmt, NSUInteger mh) {
    if (nnv_is_bc_format(fmt)) {
        return static_cast<uint32_t>(std::max<NSUInteger>(1, (mh + 3U) / 4U));
    }
    return static_cast<uint32_t>(std::max<NSUInteger>(1, mh));
}

static inline uint32_t nnv_nv_tex_type(MTLTextureType tt, bool singleMip) {
    switch (tt) {
        case MTLTextureType1D:            return NNV_NV_TEX_TYPE_ONE_D;
        case MTLTextureType1DArray:       return NNV_NV_TEX_TYPE_ONE_D_ARRAY;
        case MTLTextureType2D:            return singleMip ? NNV_NV_TEX_TYPE_TWO_D_NO_MIP : NNV_NV_TEX_TYPE_TWO_D;
        case MTLTextureType2DMultisample: return NNV_NV_TEX_TYPE_TWO_D_NO_MIP;
        case MTLTextureType2DArray:       return NNV_NV_TEX_TYPE_TWO_D_ARRAY;
        case MTLTextureType3D:            return NNV_NV_TEX_TYPE_THREE_D;
        case MTLTextureTypeCube:          return NNV_NV_TEX_TYPE_CUBEMAP;
        case MTLTextureTypeCubeArray:     return NNV_NV_TEX_TYPE_CUBEMAP_ARRAY;
        case MTLTextureTypeTextureBuffer: return NNV_NV_TEX_TYPE_ONE_D_BUFFER;
        default:                          return NNV_NV_TEX_TYPE_TWO_D;
    }
}

static inline uint32_t nnv_map_air_inline_addr(uint32_t airMode) {
    switch (airMode) {
        case 0U: return 4U; // clamp_to_zero -> ClampToZero
        case 1U: return 0U; // clamp_to_edge -> ClampToEdge
        case 2U: return 2U; // repeat -> Repeat
        case 3U: return 3U; // mirrored_repeat -> MirrorRepeat
        case 4U: return 5U; // clamp_to_border -> ClampToBorderColor
        default: return 0U;
    }
}

static inline uint32_t nnv_map_air_compare_func(uint32_t airCmp) {
    switch (airCmp) {
        case 0U: return 0U; // never
        case 1U: return 1U; // less
        case 2U: return 3U; // leq
        case 3U: return 4U; // gt
        case 4U: return 6U; // geq
        case 5U: return 2U; // eq
        case 6U: return 5U; // neq
        case 7U: return 7U; // always
        default: return 7U;
    }
}

static inline uint32_t nnv_tex_fmt_code(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
            return 0U;
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case (MTLPixelFormat)300:
        case (MTLPixelFormat)301:
            return 1U;
        case MTLPixelFormatRGBA16Float:
        case (MTLPixelFormat)315:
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
            return 6U;
        case MTLPixelFormatRGBA32Float:
        case (MTLPixelFormat)325:
            return 7U;
        case MTLPixelFormatR16Unorm:
            return 8U;
        case MTLPixelFormatRG16Unorm:
            return 9U;
        case MTLPixelFormatRGBA16Unorm:
            return 10U;
        case MTLPixelFormatR16Float:
            return 11U;
        case MTLPixelFormatRG16Float:
            return 12U;
        case MTLPixelFormatR32Float:
            return 13U;
        case MTLPixelFormatRG32Float:
            return 14U;
        case MTLPixelFormatRGB10A2Unorm:
            return 15U;
        case MTLPixelFormatRG11B10Float:
            return 16U;
        case MTLPixelFormatRGB9E5Float:
            return 17U;
        case MTLPixelFormatB5G6R5Unorm:
            return 18U;
        case MTLPixelFormatBGR5A1Unorm:
            return 19U;
        case MTLPixelFormatABGR4Unorm:
            return 20U;
        case MTLPixelFormatA1BGR5Unorm:
            return 21U;
        case (MTLPixelFormat)550: // MTLPixelFormatRGB10A8_2P_XR10
        case (MTLPixelFormat)551: // MTLPixelFormatRGB10A8_2P_XR10_sRGB
            return 22U;
        case (MTLPixelFormat)552: // MTLPixelFormatBGRA10_XR (RGBA16Float physical)
        case (MTLPixelFormat)553: // MTLPixelFormatBGRA10_XR_sRGB (RGBA16Float physical)
        case (MTLPixelFormat)554: // MTLPixelFormatBGR10_XR (RGBA16Float physical)
        case (MTLPixelFormat)555: // MTLPixelFormatBGR10_XR_sRGB (RGBA16Float physical)
            return 2U;
        case MTLPixelFormatR8Snorm:      return 24U;
        case MTLPixelFormatRG8Snorm:     return 25U;
        case MTLPixelFormatRGBA8Snorm:
        case (MTLPixelFormat)302:        return 26U;
        case MTLPixelFormatR16Snorm:     return 27U;
        case MTLPixelFormatRG16Snorm:    return 28U;
        case MTLPixelFormatRGBA16Snorm:  return 29U;
        case MTLPixelFormatR8Uint:       return 30U;
        case MTLPixelFormatR8Sint:       return 31U;
        case MTLPixelFormatRG8Uint:      return 32U;
        case MTLPixelFormatRG8Sint:      return 33U;
        case MTLPixelFormatRGBA8Uint:
        case (MTLPixelFormat)303:        return 34U;
        case MTLPixelFormatRGBA8Sint:
        case (MTLPixelFormat)304:        return 35U;
        case MTLPixelFormatR16Uint:      return 36U;
        case MTLPixelFormatR16Sint:      return 37U;
        case MTLPixelFormatRG16Uint:     return 38U;
        case MTLPixelFormatRG16Sint:     return 39U;
        case MTLPixelFormatRGBA16Uint:
        case (MTLPixelFormat)313:        return 40U;
        case MTLPixelFormatRGBA16Sint:
        case (MTLPixelFormat)314:        return 41U;
        case MTLPixelFormatR32Uint:      return 42U;
        case MTLPixelFormatR32Sint:      return 43U;
        case MTLPixelFormatRG32Uint:     return 44U;
        case MTLPixelFormatRG32Sint:     return 45U;
        case MTLPixelFormatRGBA32Uint:
        case (MTLPixelFormat)323:        return 46U;
        case MTLPixelFormatRGBA32Sint:
        case (MTLPixelFormat)324:        return 47U;
        default:
            return 0U; // BGRA8Unorm
    }
}

static inline bool nnv_is_srgb_format(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatR8Unorm_sRGB:
        case MTLPixelFormatRG8Unorm_sRGB:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case (MTLPixelFormat)301:
        case (MTLPixelFormat)551:
        case (MTLPixelFormat)553:
        case (MTLPixelFormat)555:
            return true;
        default:
            return false;
    }
}

static inline uint32_t nnv_swizzle_ch_to_code(MTLTextureSwizzle s, uint32_t fallbackIdx) {
    switch (s) {
        case MTLTextureSwizzleRed:   return 0U;
        case MTLTextureSwizzleGreen: return 1U;
        case MTLTextureSwizzleBlue:  return 2U;
        case MTLTextureSwizzleAlpha: return 3U;
        case MTLTextureSwizzleZero:  return 4U;
        case MTLTextureSwizzleOne:   return 5U;
        default:                     return fallbackIdx;
    }
}

static inline uint32_t nnv_pack_swizzle12(MTLTextureSwizzleChannels sw) {
    uint32_t c0 = nnv_swizzle_ch_to_code(sw.red,   0U);
    uint32_t c1 = nnv_swizzle_ch_to_code(sw.green, 1U);
    uint32_t c2 = nnv_swizzle_ch_to_code(sw.blue,  2U);
    uint32_t c3 = nnv_swizzle_ch_to_code(sw.alpha, 3U);
    return 0x1000U | c0 | (c1 << 3U) | (c2 << 6U) | (c3 << 9U);
}

static inline MTLTextureSwizzle nnv_code_to_swizzle_ch(uint32_t code, MTLTextureSwizzle fallback) {
    switch (code) {
        case 0U: return MTLTextureSwizzleRed;
        case 1U: return MTLTextureSwizzleGreen;
        case 2U: return MTLTextureSwizzleBlue;
        case 3U: return MTLTextureSwizzleAlpha;
        case 4U: return MTLTextureSwizzleZero;
        case 5U: return MTLTextureSwizzleOne;
        default: return fallback;
    }
}

static inline MTLTextureSwizzleChannels nnv_unpack_swizzle12(uint32_t swiz12) {
    const uint32_t s = swiz12 ? (swiz12 & 0xFFFU) : 0x688U;
    return MTLTextureSwizzleChannelsMake(
        nnv_code_to_swizzle_ch((s >> 0U) & 7U, MTLTextureSwizzleRed),
        nnv_code_to_swizzle_ch((s >> 3U) & 7U, MTLTextureSwizzleGreen),
        nnv_code_to_swizzle_ch((s >> 6U) & 7U, MTLTextureSwizzleBlue),
        nnv_code_to_swizzle_ch((s >> 9U) & 7U, MTLTextureSwizzleAlpha));
}

static inline uint32_t nnv_compose_swizzle12(uint32_t parentSwiz, uint32_t childSwiz) {
    uint32_t p = parentSwiz ? (parentSwiz & 0xFFFU) : 0x688U;
    uint32_t c = childSwiz ? (childSwiz & 0xFFFU) : 0x688U;
    uint32_t out = 0U;
    for (uint32_t i = 0; i < 4U; ++i) {
        uint32_t ch = (c >> (i * 3U)) & 7U;
        uint32_t mapped = (ch < 4U) ? ((p >> (ch * 3U)) & 7U) : ch;
        out |= (mapped << (i * 3U));
    }
    return 0x1000U | out;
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
        case (MTLPixelFormat)550: // MTLPixelFormatRGB10A8_2P_XR10 / 'b3a8'
        case (MTLPixelFormat)551: {
            uint32_t b = nnv_clamp_u10(cc.blue);
            uint32_t g = nnv_clamp_u10(cc.green);
            uint32_t r = nnv_clamp_u10(cc.red);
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
        case (MTLPixelFormat)553:
        case (MTLPixelFormat)554:
        case (MTLPixelFormat)555: {
            const float effA = (fmt == (MTLPixelFormat)554 || fmt == (MTLPixelFormat)555)
                ? 1.0f : static_cast<float>(cc.alpha);
            uint16_t hr = nnv_f32_to_f16(static_cast<float>(cc.red));
            uint16_t hg = nnv_f32_to_f16(static_cast<float>(cc.green));
            uint16_t hb = nnv_f32_to_f16(static_cast<float>(cc.blue));
            uint16_t ha = nnv_f32_to_f16(effA);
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
    // Verified directly against Mesa clc797.h & nil_formats.csv.
    switch (fmt) {
        case MTLPixelFormatA8Unorm:         return 0xF7U; // A8
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Unorm_sRGB:    return 0xF3U; // R8
        case MTLPixelFormatR8Snorm:         return 0xF4U; // RN8
        case MTLPixelFormatR8Sint:          return 0xF5U; // RS8
        case MTLPixelFormatR8Uint:          return 0xF6U; // RU8
        case MTLPixelFormatR16Unorm:        return 0xEEU; // R16
        case MTLPixelFormatR16Snorm:        return 0xEFU; // RN16
        case MTLPixelFormatR16Sint:         return 0xF0U; // RS16
        case MTLPixelFormatR16Uint:         return 0xF1U; // RU16
        case MTLPixelFormatR16Float:        return 0xF2U; // RF16
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG8Unorm_sRGB:   return 0xEAU; // G8R8
        case MTLPixelFormatRG8Snorm:        return 0xEBU; // GN8RN8
        case MTLPixelFormatRG8Sint:         return 0xECU; // GS8RS8
        case MTLPixelFormatRG8Uint:         return 0xEDU; // GU8RU8
        case MTLPixelFormatB5G6R5Unorm:     return 0xE8U; // R5G6B5
        case MTLPixelFormatBGR5A1Unorm:     return 0xE9U; // A1R5G5B5
        case MTLPixelFormatR32Sint:         return 0xE3U; // RS32
        case MTLPixelFormatR32Uint:         return 0xE4U; // RU32
        case MTLPixelFormatR32Float:        return 0xE5U; // RF32
        case MTLPixelFormatRG16Unorm:       return 0xDAU; // R16_G16
        case MTLPixelFormatRG16Snorm:       return 0xDBU; // RN16_GN16
        case MTLPixelFormatRG16Sint:        return 0xDCU; // RS16_GS16
        case MTLPixelFormatRG16Uint:        return 0xDDU; // RU16_GU16
        case MTLPixelFormatRG16Float:       return 0xDEU; // RF16_GF16
        case MTLPixelFormatRGBA8Unorm:
        case (MTLPixelFormat)300:           return kNnvHwFmtRgba8; // 0xD5 A8B8G8R8
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case (MTLPixelFormat)301:           return 0xD6U; // A8BL8GL8RL8
        case MTLPixelFormatRGBA8Snorm:
        case (MTLPixelFormat)302:           return 0xD7U; // AN8BN8GN8RN8
        case MTLPixelFormatRGBA8Sint:
        case (MTLPixelFormat)304:           return 0xD8U; // AS8BS8GS8RS8
        case MTLPixelFormatRGBA8Uint:
        case (MTLPixelFormat)303:           return 0xD9U; // AU8BU8GU8RU8
        case MTLPixelFormatBGRA8Unorm:      return kNnvHwFmtBgra8; // 0xCF A8R8G8B8
        case MTLPixelFormatBGRA8Unorm_sRGB: return 0xD0U; // A8RL8GL8BL8
        case MTLPixelFormatRGB10A2Unorm:    return 0xD1U; // A2B10G10R10
        case MTLPixelFormatRG11B10Float:    return 0xE0U; // BF10GF11RF11
        case MTLPixelFormatBGR10A2Unorm:
        case (MTLPixelFormat)550:
        case (MTLPixelFormat)551:           return 0xDFU; // A2R10G10B10
        case MTLPixelFormatRG32Float:       return 0xCBU; // RF32_GF32
        case MTLPixelFormatRG32Sint:        return 0xCCU; // RS32_GS32
        case MTLPixelFormatRG32Uint:        return 0xCDU; // RU32_GU32
        case MTLPixelFormatRGBA16Unorm:     return 0xC6U; // R16_G16_B16_A16
        case MTLPixelFormatRGBA16Snorm:     return 0xC7U; // RN16_GN16_BN16_AN16
        case MTLPixelFormatRGBA16Sint:
        case (MTLPixelFormat)314:           return 0xC8U; // RS16_GS16_BS16_AS16
        case MTLPixelFormatRGBA16Uint:
        case (MTLPixelFormat)313:           return 0xC9U; // RU16_GU16_BU16_AU16
        case MTLPixelFormatRGBA16Float:
        case (MTLPixelFormat)315:
        case (MTLPixelFormat)552:
        case (MTLPixelFormat)553:
        case (MTLPixelFormat)554:
        case (MTLPixelFormat)555:           return kNnvHwFmtRgba16f; // 0xCA RF16_GF16_BF16_AF16
        case MTLPixelFormatRGBA32Float:
        case (MTLPixelFormat)325:           return 0xC0U; // RF32_GF32_BF32_AF32
        case MTLPixelFormatRGBA32Sint:
        case (MTLPixelFormat)324:           return 0xC1U; // RS32_GS32_BS32_AS32
        case MTLPixelFormatRGBA32Uint:
        case (MTLPixelFormat)323:           return 0xC2U; // RU32_GU32_BU32_AU32
        default:                            return kNnvHwFmtBgra8;
    }
}

static inline bool nnv_is_uint_color_fmt(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatRG8Uint:
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatRG16Uint:
        case MTLPixelFormatRGBA8Uint:
        case (MTLPixelFormat)303:
        case MTLPixelFormatRG32Uint:
        case MTLPixelFormatRGBA16Uint:
        case (MTLPixelFormat)313:
        case MTLPixelFormatRGBA32Uint:
        case (MTLPixelFormat)323:
            return true;
        default:
            return false;
    }
}

static inline bool nnv_is_sint_color_fmt(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatR8Sint:
        case MTLPixelFormatR16Sint:
        case MTLPixelFormatRG8Sint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatRG16Sint:
        case MTLPixelFormatRGBA8Sint:
        case (MTLPixelFormat)304:
        case MTLPixelFormatRG32Sint:
        case MTLPixelFormatRGBA16Sint:
        case (MTLPixelFormat)314:
        case MTLPixelFormatRGBA32Sint:
        case (MTLPixelFormat)324:
            return true;
        default:
            return false;
    }
}

static inline bool nnv_can_3d_clear_fmt(MTLPixelFormat fmt) {
    if (nnv_is_bc_format(fmt)) return false;
    if (fmt == (MTLPixelFormat)550 || fmt == (MTLPixelFormat)551) return false;
    switch (fmt) {
        case MTLPixelFormatA8Unorm:
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Unorm_sRGB:
        case MTLPixelFormatR8Snorm:
        case MTLPixelFormatR8Sint:
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatR16Snorm:
        case MTLPixelFormatR16Sint:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG8Unorm_sRGB:
        case MTLPixelFormatRG8Snorm:
        case MTLPixelFormatRG8Sint:
        case MTLPixelFormatRG8Uint:
        case MTLPixelFormatB5G6R5Unorm:
        case MTLPixelFormatBGR5A1Unorm:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRG16Unorm:
        case MTLPixelFormatRG16Snorm:
        case MTLPixelFormatRG16Sint:
        case MTLPixelFormatRG16Uint:
        case MTLPixelFormatRG16Float:
        case MTLPixelFormatRGBA8Unorm:
        case (MTLPixelFormat)300:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case (MTLPixelFormat)301:
        case MTLPixelFormatRGBA8Snorm:
        case (MTLPixelFormat)302:
        case MTLPixelFormatRGBA8Sint:
        case (MTLPixelFormat)304:
        case MTLPixelFormatRGBA8Uint:
        case (MTLPixelFormat)303:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatBGR10A2Unorm:
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatRG32Sint:
        case MTLPixelFormatRG32Uint:
        case MTLPixelFormatRGBA16Unorm:
        case MTLPixelFormatRGBA16Snorm:
        case MTLPixelFormatRGBA16Sint:
        case (MTLPixelFormat)314:
        case MTLPixelFormatRGBA16Uint:
        case (MTLPixelFormat)313:
        case MTLPixelFormatRGBA16Float:
        case (MTLPixelFormat)315:
        case (MTLPixelFormat)552:
        case (MTLPixelFormat)553:
        case (MTLPixelFormat)554:
        case (MTLPixelFormat)555:
        case MTLPixelFormatRGBA32Float:
        case (MTLPixelFormat)325:
        case MTLPixelFormatRGBA32Sint:
        case (MTLPixelFormat)324:
        case MTLPixelFormatRGBA32Uint:
        case (MTLPixelFormat)323:
            return true;
        default:
            return false;
    }
}

static inline void nnv_fill_3d_clear_rgba(MTLPixelFormat fmt, MTLClearColor cc, float outRgba[4]) {
    if (nnv_is_uint_color_fmt(fmt)) {
        const double vals[4] = {cc.red, cc.green, cc.blue, cc.alpha};
        for (int c = 0; c < 4; ++c) {
            uint32_t u = (vals[c] <= 0.0)
                ? 0U
                : ((vals[c] >= 4294967295.0) ? 0xFFFFFFFFU : static_cast<uint32_t>(vals[c]));
            memcpy(&outRgba[c], &u, sizeof(uint32_t));
        }
        return;
    }
    if (nnv_is_sint_color_fmt(fmt)) {
        const double vals[4] = {cc.red, cc.green, cc.blue, cc.alpha};
        for (int c = 0; c < 4; ++c) {
            int32_t s = (vals[c] <= -2147483648.0)
                ? INT32_MIN
                : ((vals[c] >= 2147483647.0) ? INT32_MAX : static_cast<int32_t>(vals[c]));
            memcpy(&outRgba[c], &s, sizeof(int32_t));
        }
        return;
    }
    // BGRA8Unorm_sRGB (0xD0) and RGBA8Unorm_sRGB (0xD6) are native hardware sRGB formats;
    // R8Unorm_sRGB (0xF3) and RG8Unorm_sRGB (0xEA) map to linear hw_fmt and need software sRGB encode.
    if (fmt == MTLPixelFormatR8Unorm_sRGB || fmt == MTLPixelFormatRG8Unorm_sRGB) {
        outRgba[0] = static_cast<float>(nnv_linear_to_srgb(cc.red));
        outRgba[1] = static_cast<float>(nnv_linear_to_srgb(cc.green));
        outRgba[2] = static_cast<float>(nnv_linear_to_srgb(cc.blue));
        outRgba[3] = static_cast<float>(cc.alpha);
    } else {
        outRgba[0] = static_cast<float>(cc.red);
        outRgba[1] = static_cast<float>(cc.green);
        outRgba[2] = static_cast<float>(cc.blue);
        outRgba[3] = (fmt == (MTLPixelFormat)554 || fmt == (MTLPixelFormat)555)
            ? 1.0f : static_cast<float>(cc.alpha);
    }
}

static inline void nnv_atomic_max_u64(std::atomic<uint64_t> &atom, uint64_t val) {
    uint64_t prev = atom.load(std::memory_order_relaxed);
    while (val > prev && !atom.compare_exchange_weak(prev, val, std::memory_order_release, std::memory_order_relaxed)) {}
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

static BOOL nnv_probe_writable_dir(NSFileManager *fm, NSString *dir, const char *metalFilePrefix) {
    if (!dir || dir.length == 0) return NO;
    const char *utf8 = dir.fileSystemRepresentation;
    if (!utf8 || utf8[0] == '\0') return NO;
    if (strlen(utf8) >= 960u) return NO;

    BOOL isDir = NO;
    const BOOL exists = [fm fileExistsAtPath:dir isDirectory:&isDir];
    if (!exists) {
        NSError *mkErr = nil;
        if (![fm createDirectoryAtPath:dir
           withIntermediateDirectories:YES
                            attributes:nil
                                 error:&mkErr]) {
            return NO;
        }
    } else if (!isDir) {
        return NO;
    }

    // Verify real file creation + unlink: macOS Seatbelt sandboxes (e.g. com.apple.WebKit.GPU,
    // Safari, QuickLook, Chromium gpu.sb allow-metal-shader-cache) restrict filenames inside
    // com.apple.metal/<subdir>/ to ^(libraries|functions)[0-9]*\.data(\.tmp)?$.
    char probePath[1024] = {0};
    int n = 0;
    if (metalFilePrefix && metalFilePrefix[0] != '\0') {
        n = snprintf(probePath, sizeof(probePath), "%s/%s%u%04u.data.tmp",
                     utf8, metalFilePrefix, (unsigned)getpid(), (unsigned)(arc4random() % 10000u));
    } else {
        n = snprintf(probePath, sizeof(probePath), "%s/.nnv_probe.%d.%u",
                     utf8, (int)getpid(), (unsigned)arc4random());
    }
    if (n <= 0 || (size_t)n >= sizeof(probePath)) return NO;
    const int fd = open(probePath, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0) return NO;
    close(fd);
    (void)unlink(probePath);
    return YES;
}

static NSString *nnv_pick_writable_cache_dir(NSString *subName,
                                             const char *metalSandboxPrefix,
                                             BOOL allowTempItemsFallback,
                                             BOOL *outMetalSandboxNaming) {
    if (outMetalSandboxNaming) *outMetalSandboxNaming = NO;
    if (!subName || subName.length == 0) return nil;
    NSFileManager *fm = [NSFileManager defaultManager];

    char darwinCacheBuf[1024] = {0};
    const size_t dcLen = confstr(_CS_DARWIN_USER_CACHE_DIR, darwinCacheBuf, sizeof(darwinCacheBuf));
    NSString *darwinCache = nil;
    if (dcLen > 1 && dcLen <= sizeof(darwinCacheBuf) && darwinCacheBuf[0] != '\0') {
        darwinCache = [fm stringWithFileSystemRepresentation:darwinCacheBuf
                                                      length:strlen(darwinCacheBuf)];
    }

    NSString *bundleId = [NSBundle mainBundle].bundleIdentifier;
    if (bundleId.length > 0 &&
        ([bundleId containsString:@"/"] || [bundleId isEqualToString:@"."] || [bundleId isEqualToString:@".."])) {
        bundleId = nil;
    }

    auto tryDir = ^BOOL(NSString *dir, const char *probePrefix, BOOL isMetalNaming) {
        if (!dir || dir.length == 0) return NO;
        if (nnv_probe_writable_dir(fm, dir, probePrefix)) {
            if (outMetalSandboxNaming) *outMetalSandboxNaming = isMetalNaming;
            return YES;
        }
        return NO;
    };

    auto tryMetalSubtreesUnder = ^NSString *(NSString *root) {
        if (!root || root.length == 0 || !metalSandboxPrefix || metalSandboxPrefix[0] == '\0') return nil;
        if (bundleId.length > 0) {
            NSString *bundleMetal = [[[root stringByAppendingPathComponent:bundleId]
                                      stringByAppendingPathComponent:@"com.apple.metal"]
                                     stringByAppendingPathComponent:subName];
            if (tryDir(bundleMetal, metalSandboxPrefix, YES)) return bundleMetal;
        }
        NSString *rootMetal = [[root stringByAppendingPathComponent:@"com.apple.metal"]
                               stringByAppendingPathComponent:subName];
        if (tryDir(rootMetal, metalSandboxPrefix, YES)) return rootMetal;
        return nil;
    };

    // 1. Unsandboxed reboot-persistent _CS_DARWIN_USER_CACHE_DIR/<subName>, then Seatbelt
    //    com.apple.metal/<subName> subtree (Chromium gpu.sb / WebKit.GPU / QuickLook).
    if (darwinCache.length > 0) {
        NSString *topDir = [darwinCache stringByAppendingPathComponent:subName];
        if (tryDir(topDir, nullptr, NO)) return topDir;
        NSString *metalDir = tryMetalSubtreesUnder(darwinCache);
        if (metalDir) return metalDir;
    }

    // 2. $CACHEDIR/com.apple.metal/<subName> when exported by sandbox profiles.
    const char *cacheDirEnv = getenv("CACHEDIR");
    if (cacheDirEnv && cacheDirEnv[0] != '\0') {
        NSString *envCache = [fm stringWithFileSystemRepresentation:cacheDirEnv
                                                             length:strlen(cacheDirEnv)];
        if (envCache.length > 0 && (!darwinCache || ![envCache isEqualToString:darwinCache])) {
            NSString *envTop = [envCache stringByAppendingPathComponent:subName];
            if (tryDir(envTop, nullptr, NO)) return envTop;
            NSString *envMetal = tryMetalSubtreesUnder(envCache);
            if (envMetal) return envMetal;
        }
    }

    // 3. ~/Library/Caches/<subName>, then ~/Library/Caches/[<bundleId>/]com.apple.metal/<subName>
    //    (Apple App Sandbox / Safari / com.apple.WebKit.GPU / QuickLook container caches).
    NSString *userCaches =
        NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
    if (userCaches.length > 0) {
        NSString *dir = [userCaches stringByAppendingPathComponent:subName];
        if (tryDir(dir, nullptr, NO)) return dir;
        NSString *userMetal = tryMetalSubtreesUnder(userCaches);
        if (userMetal) return userMetal;
    }

    // 4. NSTemporaryDirectory() (including com.apple.metal subtree and TemporaryItems) + /var/tmp.
    NSString *tmp = NSTemporaryDirectory();
    if (tmp.length > 0) {
        NSString *dir = [tmp stringByAppendingPathComponent:subName];
        if (tryDir(dir, nullptr, NO)) return dir;
        NSString *tmpMetal = tryMetalSubtreesUnder(tmp);
        if (tmpMetal) return tmpMetal;
        if (allowTempItemsFallback) {
            NSString *tiDir = [[tmp stringByAppendingPathComponent:@"TemporaryItems"]
                               stringByAppendingPathComponent:subName];
            if (tryDir(tiDir, nullptr, NO)) return tiDir;
        }
    }
    NSString *varTmp = [NSString stringWithFormat:@"/var/tmp/%@-%u", subName, (unsigned)getuid()];
    if (tryDir(varTmp, nullptr, NO)) return varTmp;
    return nil;
}

static void nnv_resolve_cache_dir(char *buf, size_t cap) {
    if (!buf || cap == 0U) return;
    const char *disableEnv = getenv("NATIVE_METAL_DISABLE_DISK_CACHE");
    if (disableEnv && disableEnv[0] == '1') {
        buf[0] = '\0';
        return;
    }
    const char *env = getenv("NATIVE_NV_CACHE_DIR");
    if (env && env[0]) {
        snprintf(buf, cap, "%s", env);
        return;
    }
    // Resolve a verified writable directory, automatically picking the Seatbelt-whitelisted
    // com.apple.metal/NativeNvidiaMetal.nmnak-cache subtree (probed with functions*.data.tmp so
    // nak_pipeline.cpp writes flat functions<u64>.data files) inside sandboxed processes.
    @autoreleasepool {
        NSString *picked = nnv_pick_writable_cache_dir(@"NativeNvidiaMetal.nmnak-cache",
                                                       "functions", NO, nullptr);
        if (picked.length > 0) {
            const char *utf8 = picked.fileSystemRepresentation;
            if (utf8 && utf8[0] != '\0') {
                snprintf(buf, cap, "%s", utf8);
                return;
            }
        }
    }
    buf[0] = '\0';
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

static bool nnv_debug_enabled(void) {
    static bool sEnabled = false;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *env = getenv("NATIVE_NV_DEBUG");
        sEnabled = (env && env[0] == '1');
    });
    return sEnabled;
}

static bool nnv_hw_zt_enabled(void) {
    static bool sEnabled = false;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *env = getenv("NATIVE_NV_HW_ZT");
        sEnabled = (env && env[0] == '1');
    });
    return sEnabled;
}

static bool nnv_is_important_klog(const char *msg) {
    if (!msg) return false;
    return strstr(msg, "CRASH") || strstr(msg, "NSException") ||
           strstr(msg, "TIMEOUT") || strstr(msg, "FAIL") ||
           strstr(msg, "fallback") || strstr(msg, "UNRECOGNIZED") ||
           strstr(msg, "NNVMetalDevice init OK") ||
           strstr(msg, "fb-gpu");
}

static void nnv_klog(const char *fmt, ...) {
    char buf[240];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    static const bool sStderrLog = (getenv("NNV_STDERR_LOG") != nullptr);
    if (sStderrLog) {
        fprintf(stderr, "[NNV] %s\n", buf);
    }
    if (!nnv_debug_enabled() && !nnv_is_important_klog(buf)) {
        return;
    }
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

static NSError *nnv_make_error(NSInteger code, NSString *msg) {
    return [NSError errorWithDomain:@"NativeNvidiaMetal"
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"NativeNvidiaMetal error"}];
}

static NSError *nnv_make_library_error(MTLLibraryError code, NSString *msg) {
    return [NSError errorWithDomain:MTLLibraryErrorDomain
                               code:(NSInteger)code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"MTLLibrary error"}];
}

static inline BOOL nnv_is_raw_llvm_bitcode(const uint8_t *bytes, size_t len) {
    if (!bytes || len < 4u) return NO;
    // Raw LLVM bitcode ("BC\xC0\xDE") or Darwin LLVM bitcode wrapper (0x0B17C0DE LE).
    if (bytes[0] == 'B' && bytes[1] == 'C' && bytes[2] == 0xC0u && bytes[3] == 0xDEu) {
        return YES;
    }
    if (bytes[0] == 0xDEu && bytes[1] == 0xC0u && bytes[2] == 0x17u && bytes[3] == 0x0Bu) {
        if (len < 20u) return NO;
        uint32_t bcOff = 0u, bcLen = 0u;
        memcpy(&bcOff, bytes + 8u, 4u);
        memcpy(&bcLen, bytes + 12u, 4u);
        if (bcOff < 20u || bcLen < 4u || (size_t)bcOff > len || (size_t)bcLen > len - (size_t)bcOff) {
            return NO;
        }
        const uint8_t *inner = bytes + bcOff;
        return (inner[0] == 'B' && inner[1] == 'C' && inner[2] == 0xC0u && inner[3] == 0xDEu) ? YES : NO;
    }
    return NO;
}

static NSData *nnv_subdata_nocopy(const uint8_t *slicePtr, size_t sliceLen, id backingOwner) {
    if (!slicePtr || sliceLen == 0u) return nil;
    if (!backingOwner || [backingOwner isKindOfClass:[NSMutableData class]]) {
        return [NSData dataWithBytes:slicePtr length:sliceLen];
    }
    if ([backingOwner isKindOfClass:[NSData class]]) {
        NSData *ns = (NSData *)backingOwner;
        if (ns.bytes == slicePtr && ns.length == sliceLen) {
            return ns;
        }
    }
    id retainedOwner = backingOwner;
    return [[NSData alloc] initWithBytesNoCopy:const_cast<uint8_t *>(slicePtr)
                                        length:sliceLen
                                   deallocator:^(void *p, NSUInteger l) {
        (void)p;
        (void)l;
        (void)retainedOwner;
    }];
}

static NSData *nnv_extract_air_mtlb_data(const uint8_t *bytes, size_t len, id backingOwner) {
    if (!bytes || len < 4u) return nil;
    // Strip unused precompiled Apple AGX Mach-O slices from universal FAT32/FAT64 metallib archives.
    // If a FAT archive has NO "MTLB" slice (e.g., RenderBox/archive.metallib), return nil so we never
    // hand raw Apple AGX Mach-O bytes to the AIR parser.
    if (len >= 8u) {
        const uint32_t magicBe = ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
                                 ((uint32_t)bytes[2] << 8) | (uint32_t)bytes[3];
        if (magicBe == 0xcafebabeu || magicBe == 0xcafebabfu) {
            const bool isFat64 = (magicBe == 0xcafebabfu);
            const size_t entrySize = isFat64 ? 32u : 20u;
            const uint32_t nfat = ((uint32_t)bytes[4] << 24) | ((uint32_t)bytes[5] << 16) |
                                  ((uint32_t)bytes[6] << 8) | (uint32_t)bytes[7];
            if (nfat > 0u && nfat <= 64u && 8u + (size_t)nfat * entrySize <= len) {
                bool found = false;
                uint64_t bestVer = 0ULL;
                size_t bestOff = 0u, bestSz = 0u;
                for (uint32_t i = 0; i < nfat; ++i) {
                    const uint8_t *arch = bytes + 8u + (size_t)i * entrySize;
                    uint64_t off = 0ULL;
                    uint64_t sz = 0ULL;
                    if (isFat64) {
                        off = ((uint64_t)arch[8] << 56) | ((uint64_t)arch[9] << 48) |
                              ((uint64_t)arch[10] << 40) | ((uint64_t)arch[11] << 32) |
                              ((uint64_t)arch[12] << 24) | ((uint64_t)arch[13] << 16) |
                              ((uint64_t)arch[14] << 8) | (uint64_t)arch[15];
                        sz = ((uint64_t)arch[16] << 56) | ((uint64_t)arch[17] << 48) |
                             ((uint64_t)arch[18] << 40) | ((uint64_t)arch[19] << 32) |
                             ((uint64_t)arch[20] << 24) | ((uint64_t)arch[21] << 16) |
                             ((uint64_t)arch[22] << 8) | (uint64_t)arch[23];
                    } else {
                        off = ((uint32_t)arch[8] << 24) | ((uint32_t)arch[9] << 16) |
                              ((uint32_t)arch[10] << 8) | (uint32_t)arch[11];
                        sz = ((uint32_t)arch[12] << 24) | ((uint32_t)arch[13] << 16) |
                             ((uint32_t)arch[14] << 8) | (uint32_t)arch[15];
                    }
                    if (sz < 88ULL || off > (uint64_t)len || sz > (uint64_t)len - off) continue;
                    const uint8_t *s = bytes + (size_t)off;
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
                        bestOff = (size_t)off;
                        bestSz = (size_t)sz;
                    }
                }
                if (found && bestSz > 0u) {
                    return nnv_subdata_nocopy(bytes + bestOff, bestSz, backingOwner);
                }
            }
            return nil;
        }
    }
    // Direct MTLB container or raw/wrapped AIR LLVM bitcode.
    if (memcmp(bytes, "MTLB", 4) == 0 || nnv_is_raw_llvm_bitcode(bytes, len)) {
        return nnv_subdata_nocopy(bytes, len, backingOwner);
    }
    // Unwrap embedded MTLB slice if wrapped in an Apple XPC/libraryDataContents container.
    if (len >= 88u) {
        const size_t scanLimit = std::min<size_t>(len - 88u, 4096u);
        for (size_t off = 4u; off <= scanLimit; ++off) {
            if (memcmp(bytes + off, "MTLB", 4) == 0) {
                uint64_t declSz = 0;
                memcpy(&declSz, bytes + off + 16, sizeof(declSz));
                if (declSz >= 88ULL && declSz <= (uint64_t)(len - off)) {
                    return nnv_subdata_nocopy(bytes + off, static_cast<size_t>(declSz), backingOwner);
                }
            }
        }
    }
    return nil;
}

static NSData *nnv_mmap_read_file(const char *path) {
    if (!path || path[0] == '\0') return nil;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return nil;
    struct stat st{};
    constexpr uint64_t kMaxMetallibBytes = 256ULL * 1024ULL * 1024ULL;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        (uint64_t)st.st_size > kMaxMetallibBytes) {
        close(fd);
        return nil;
    }
    const size_t sz = (size_t)st.st_size;
    struct statfs sfs{};
    const bool roMount = (fstatfs(fd, &sfs) == 0 && (sfs.f_flags & MNT_RDONLY) != 0u);
    if (roMount) {
        void *mapped = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED || !mapped) return nil;
        return [[NSData alloc] initWithBytesNoCopy:mapped length:sz deallocator:^(void *bytes, NSUInteger length) {
            if (bytes && length > 0) (void)munmap(bytes, length);
        }];
    }
    NSMutableData *buf = [[NSMutableData alloc] initWithLength:sz];
    if (!buf) {
        close(fd);
        return nil;
    }
    uint8_t *dst = static_cast<uint8_t *>(buf.mutableBytes);
    size_t got = 0;
    while (got < sz) {
        const ssize_t n = read(fd, dst + got, sz - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return nil;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    close(fd);
    if (got != sz) return nil;
    return buf;
}

static void nnv_prefault_iosurface_range(IOSurfaceRef surface, const void *base, size_t bytes) {
    if (!surface || !base || bytes == 0u) return;
    if (IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) return;
    const volatile uint8_t *p = static_cast<const volatile uint8_t *>(base);
    uint8_t sink = 0u;
    for (size_t off = 0u; off < bytes; off += 4096u) {
        sink ^= p[off];
    }
    sink ^= p[bytes - 1u];
    (void)sink;
    IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nullptr);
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
struct NnvNakCacheKeyHash {
    size_t operator()(const std::array<uint8_t, 32> &k) const noexcept {
        size_t h = 0;
        std::memcpy(&h, k.data(), sizeof(h));
        return h;
    }
};

struct NnvNakInFlightCompile {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t waiters = 0U; // guarded by NNVDeviceState::_nakInFlightMu
    bool done = false;     // guarded by `mu`
    NmAirStatus status = NM_AIR_ERR_BACKEND_UNAVAILABLE;
    int cacheHit = 0;
    NmNakCompiledShader result{}; // valid when done && status == NM_AIR_OK
    ~NnvNakInFlightCompile() {
        nm_nak_shader_free(&result);
    }
};

struct NnvRetiredBo {
    NnvBoAlloc bo;
    uint64_t grFence;
    uint64_t ceFence;
    uint64_t flushEpoch;
};

struct NnvRetiredTic {
    uint32_t slot;
    uint64_t grFence;
    uint64_t flushEpoch;
};

static constexpr uint32_t kNnvIoSurfaceIdleMaxEntries = 96U;
static constexpr uint64_t kNnvIoSurfaceIdleMaxBytes   = 256ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNnvIoSurfaceIdleTtlNs      = 2000000000ULL;

static inline bool nnv_iosurface_cache_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_IOSURFACE_CACHE");
        return !(e && e[0] == '0');
    }();
    return sEnabled;
}

struct NNVIoSurfaceBoKey {
    uint32_t surfaceId = 0;
    uint64_t alignedAddr = 0;
    uint64_t alignedSz = 0;
    bool operator==(const NNVIoSurfaceBoKey &o) const noexcept {
        return surfaceId == o.surfaceId &&
               alignedAddr == o.alignedAddr &&
               alignedSz == o.alignedSz;
    }
};

struct NNVIoSurfaceBoKeyHash {
    size_t operator()(const NNVIoSurfaceBoKey &k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.surfaceId) * 0x9E3779B97F4A7C15ULL;
        h ^= k.alignedAddr + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
        h ^= k.alignedSz + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
        return static_cast<size_t>(h);
    }
};

struct NNVIoSurfaceBoEntry {
    NNVIoSurfaceBoKey key{};
    IOSurfaceRef surface = nullptr; // retained via CFRetain until evicted and BO released
    IOSurfaceRef xr10AnchorSurface = nullptr; // original 'w30r'/'w40a' IOSurface paired with WC 'RGhA' companion
    uint32_t xr10AnchorId = 0U;
    uint32_t xr10CompanionId = 0U;
    bool isXr10Companion = false;
    bool xr10CompIsWriter = false;
    NnvBoAlloc bo{};
    uint32_t refCount = 0;
    uint64_t lastGrFence = 0;
    uint64_t lastCeFence = 0;
    uint64_t lastUsedNs = 0;
    NNVIoSurfaceBoEntry *idlePrev = nullptr;
    NNVIoSurfaceBoEntry *idleNext = nullptr;
    bool inIdleLru = false;
    bool evicted = false;
};

static inline void nnv_untag_xr10_companion_id(IOSurfaceRef anchor, uint32_t expectedCompId) {
    if (!anchor || expectedCompId == 0U) return;
    CFTypeRef curVal = IOSurfaceCopyValue(anchor, CFSTR("NnvXr10Fp16Id"));
    if (curVal) {
        int64_t curId = 0;
        if (CFGetTypeID(curVal) == CFNumberGetTypeID()) {
            CFNumberGetValue((CFNumberRef)curVal, kCFNumberSInt64Type, &curId);
        }
        CFRelease(curVal);
        if (curId == static_cast<int64_t>(expectedCompId)) {
            IOSurfaceRemoveValue(anchor, CFSTR("NnvXr10Fp16Id"));
        }
    }
}

struct NnvCachedStageEntry;
static void nnv_hot_nak_cache_purge(void);
static void nnv_hot_msl_cache_purge(void);

@interface NNVDeviceState : NSObject {
@public
    os_unfair_lock _lock;
    pthread_mutex_t _grSubmitLock; // serializes GR fence alloc + GPFIFO submit (never nested with _ceSubmitLock)
    pthread_mutex_t _ceSubmitLock; // serializes CE fence alloc + GPFIFO submit (never nested with _grSubmitLock)
    os_unfair_lock _compilerLock; // O(1) compiler lifecycle only (never held across nm_nak_compile)
    os_unfair_lock _runtimeLock;
    std::atomic<bool> _runtimeReady;
    id _device;
    id _acceleratorService;
    __weak id _deviceWrapper;
    unsigned _accelPort;
    uint64_t _registryID;
    NnvDeviceHandle *_hw;
    NnvGopCePresenter *_gopCePresenter;
    std::shared_ptr<NmNakCompiler> _compiler; // immutable after create (Mesa NAK contract)
    uint32_t _compilerActiveCompiles;         // guarded by _compilerLock
    std::mutex _nakInFlightMu;                // guards _nakInFlight single-flight table
    std::unordered_map<std::array<uint8_t, 32>, std::shared_ptr<NnvNakInFlightCompile>,
                       NnvNakCacheKeyHash> _nakInFlight;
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
    NnvBoAlloc _ticPoolBo;
    NnvBoAlloc _tscPoolBo;
    uint32_t _ticPoolEntries;
    uint32_t _ticPrimaryLimit;
    uint32_t _tscPoolEntries;
    std::vector<uint32_t> _ticFreeList;
    uint32_t _ticTransientCursor;
    std::unordered_map<std::string, uint32_t> _tscDedupMap;
    uint32_t _tscNextSlot;
    bool _ticPoolDirty;
    bool _tscPoolDirty;
    std::atomic<uint64_t> _ticWriteGen;
    std::atomic<uint64_t> _tscWriteGen;
    uint32_t _gpuPriority;
    uint32_t _slmBytesPerWarp;
    uint32_t _slmBytesPerTpc;
    uint64_t _pbCursor;
    uint64_t _pbHalf0GrFence;
    uint64_t _pbHalf0CeFence;
    uint64_t _pbHalf1GrFence;
    uint64_t _pbHalf1CeFence;
    uint64_t _uploadCursor;
    uint64_t _uploadHalf0GrFence;
    uint64_t _uploadHalf0CeFence;
    uint64_t _uploadHalf1GrFence;
    uint64_t _uploadHalf1CeFence;
    uint32_t _uploadHalfRefs[2];
    uint32_t _unflushedGrBatches;
    uint64_t _flushEpoch;
    uint64_t _lastDrainGrFence;
    bool _uploadDirtyHas;
    uint64_t _uploadDirtyLo;
    uint64_t _uploadDirtyHi;
    bool _uploadWrapHas;
    uint64_t _uploadWrapLo;
    uint64_t _uploadWrapHi;
    uint64_t _nextGrFence;
    uint64_t _pendingGrFence;
    std::atomic<uint64_t> _completedGrFence;
    uint64_t _grFenceRing[256];
    uint32_t _grRingHead;
    uint32_t _grRingTail;
    uint64_t _nextCeFence;
    uint64_t _pendingCeFence;
    std::atomic<uint64_t> _completedCeFence;
    uint64_t _ceFenceRing[256];
    uint32_t _ceRingHead;
    uint32_t _ceRingTail;
    std::deque<NnvRetiredBo> _retiredBos;
    uint64_t _retiredBoBytes;
    std::deque<NnvRetiredTic> _retiredTics;
    uint64_t _submitCount;
    uint64_t _compileCount;
    uint64_t _compileFallbackCount;
    char _lastGrOp[192];
    // GA10B dma-coherent fast path (kernel NNV_CAPS_IOCOH_NO_CPU_CMO): CPU_ONLY syncs are no-ops,
    // FOR_GPU syncs collapse into one deferred L2 invalidate before the next submit, and FOR_CPU
    // syncs issue one L2 flush only when new GPU completions were observed since the last flush.
    bool _cmoFree;
    bool _inbandL2;
    bool _use3dClear;
    bool _gpuSync;
    bool _disableComputeBlit;
    uint32_t _spinUs;
    uint32_t _defaultWaitTimeoutMs;
    std::atomic<bool> _irqWaitDisabled;
    std::atomic<bool> _l2InvalPending;
    std::atomic<bool> _tearingDown;
    std::atomic<bool> _builtinSassWarmStarted;
    std::atomic<bool> _builtinPsoWarmStarted;
    std::atomic<bool> _blitCopyWarmStarted;
    os_unfair_lock _blitCopyLock;
    bool _blitCopyCompileAttempted;
    id<MTLComputePipelineState> _blitCopyPso;
    os_unfair_lock _mipGenLock;
    bool _mipGenCompileAttempted;
    id<MTLComputePipelineState> _mipGen2dPso;
    id<MTLComputePipelineState> _mipGen3dPso;
    // macOS bi-planar YCbCr (500..505 / 420v/420f/x420/xf20) GPU CSC converter & LRU cache.
    os_unfair_lock _ycbcrCacheLock; // leaf lock ONLY for _ycbcrToRgbPso/_ycbcrRgbCache/_internalYcbcrQueue
    std::mutex _ycbcrSubmitMu;      // serializes YCbCr CSC seed/fingerprint check + compute submit
    bool _ycbcrPsoAttempted;
    id<MTLComputePipelineState> _ycbcrToRgbPso;
    NSMutableArray *_ycbcrRgbCache; // bounded LRU of NNVYcbcrRgbEntry (cap 16)
    id<MTLCommandQueue> _internalYcbcrQueue;
    std::mutex _xr10ShadowMu;       // serializes XR10 shadow unpack/writeback per device
    NnvGrStateCache _grChannelState; // guarded by _grSubmitLock
    uint32_t _grEverActiveRtMask;
    uint32_t _grEverActiveStreamMask;
    uint32_t _grEverActiveAttribMask;
    bool _grEverUsedZtDs;
    bool _grEverUsedCompute;
    std::atomic<uint64_t> _l2FlushedGr;
    std::atomic<uint64_t> _l2FlushedCe;
    bool _syncCommit;
    os_unfair_lock _commitOrderLock;
    dispatch_queue_t _completionQueue;
    std::atomic<uint64_t> _commitSeq;
    std::atomic<uint64_t> _completedCommitSeq;
    std::atomic<uint64_t> _allocatedBytes;
    uint64_t _retiredBoByteLimit;
    uint32_t _retiredBoCountLimit;
    std::mutex _compiledCacheMu;
    std::unordered_map<std::array<uint8_t, 32>, std::shared_ptr<NnvCachedStageEntry>,
                       NnvNakCacheKeyHash> _compiledStageCache;
    uint64_t _compiledCacheBytes;
    NSMutableDictionary<NSString *, id> *_stitchedLibCache;
    dispatch_source_t _memPressureSource;
    std::unordered_map<NNVIoSurfaceBoKey, std::shared_ptr<NNVIoSurfaceBoEntry>,
                       NNVIoSurfaceBoKeyHash> _ioSurfaceBoMap;
    NNVIoSurfaceBoEntry *_ioSurfaceIdleHead;
    NNVIoSurfaceBoEntry *_ioSurfaceIdleTail;
    uint32_t _ioSurfaceIdleCount;
    uint64_t _ioSurfaceIdleBytes;
    std::atomic<uint64_t> _ioSurfaceOldestIdleNs;
}
- (instancetype)initWithAcceleratorPort:(unsigned)port;
- (bool)ensureHwRuntime;
- (std::shared_ptr<NmNakCompiler>)acquireCompiler;
- (void)releaseCompiler:(std::shared_ptr<NmNakCompiler>)comp dropOnIdle:(bool)dropOnIdle;
- (bool)allocAndMapBo:(uint64_t)bytes flags:(uint32_t)flags needCpu:(bool)needCpu out:(NnvBoAlloc *)outBo;
- (bool)allocAndMapLargeBo:(uint64_t)bytes flags:(uint32_t)flags out:(NnvBoAlloc *)outBo outMmapPtr:(void **)outMmapPtr outMmapLen:(uint64_t *)outMmapLen;
- (bool)importRange:(uint64_t)userAddr bytes:(uint64_t)bytes out:(NnvBoAlloc *)outBo;
- (bool)importRange:(uint64_t)userAddr bytes:(uint64_t)bytes flags:(uint32_t)flags out:(NnvBoAlloc *)outBo;
- (std::shared_ptr<NNVIoSurfaceBoEntry>)acquireIoSurfaceBoForSurface:(IOSurfaceRef)surface key:(const NNVIoSurfaceBoKey &)key prefaultBase:(const void *)prefaultBase prefaultBytes:(size_t)prefaultBytes outBo:(NnvBoAlloc *)outBo;
- (void)attachXr10AnchorSurface:(IOSurfaceRef)anchor toEntry:(const std::shared_ptr<NNVIoSurfaceBoEntry> &)entry companionId:(uint32_t)compId isWriter:(bool)isWriter;
- (uint32_t)lookupCachedXr10CompanionIdForAnchorId:(uint32_t)anchorId;
- (IOSurfaceRef)copyCachedXr10CompanionSurfaceForAnchorId:(uint32_t)anchorId companionId:(uint32_t)compId;
- (void)releaseIoSurfaceBoEntry:(std::shared_ptr<NNVIoSurfaceBoEntry>)entry lastGrFence:(uint64_t)resGrFence lastCeFence:(uint64_t)resCeFence;
- (void)sweepIoSurfaceCache:(bool)flushAll;
- (id<MTLComputePipelineState>)ycbcrToRgbPso;
- (id<MTLCommandQueue>)internalYcbcrQueue;
- (void)pollCompletedFencesLocked;
- (void)advanceFenceRingsLocked;
- (void)freeBoImmediateLocked:(NnvBoAlloc *)bo;
- (void)reapRetiredLocked;
- (void)releaseBo:(NnvBoAlloc *)bo lastGrFence:(uint64_t)resGrFence lastCeFence:(uint64_t)resCeFence;
- (void)releaseBo:(NnvBoAlloc *)bo;
- (void)syncBo:(const NnvBoAlloc *)bo flags:(uint32_t)flags;
- (void)syncHandle:(uint32_t)handle flags:(uint32_t)flags offset:(uint64_t)off length:(uint64_t)len;
- (void)flushPendingL2InvalLocked;
- (void)seedBatchGrState:(NnvGrStateCache *)outState;
- (bool)submitGrBatchWords:(const uint32_t *)words count:(uint32_t)count uploadHalfMask:(uint32_t)uploadHalfMask batchEndState:(const NnvGrStateCache *)batchEndState outSemVal:(uint64_t *)outSemVal;
- (bool)submitPushbufWords:(const uint32_t *)words count:(uint32_t)count useGr:(bool)useGr waitSem:(uint64_t)semVal waitNow:(bool)waitNow timeoutMs:(uint32_t)timeoutMs;
- (id<MTLComputePipelineState>)mipGenPsoFor3D:(bool)is3d;
- (bool)waitForFenceForGr:(bool)useGr value:(uint64_t)semVal timeoutMs:(uint32_t)timeoutMs;
- (bool)waitForPendingGr:(uint64_t)grSem ce:(uint64_t)ceSem timeoutMs:(uint32_t)timeoutMs;
- (void)waitAllPendingTimeoutMs:(uint32_t)timeoutMs;
- (void)allocFenceForGrLocked:(bool)useGr outVal:(uint64_t *)outVal outVa:(uint64_t *)outVa;
- (uint64_t)readSemLocked;
- (bool)reservePbLocked:(uint32_t)totalWords outOff:(uint64_t *)outOff outAligned:(uint64_t *)outAligned;
- (void)writePbAtOffLocked:(uint64_t)off aligned:(uint64_t)aligned acqWords:(const uint32_t *)acqWords acqCount:(uint32_t)acqCount prependL2Inval:(bool)prependL2Inval words:(const uint32_t *)words count:(uint32_t)count tailWords:(const uint32_t *)tailWords tailCount:(uint32_t)tailCount outVa:(uint64_t *)outVa outCount:(uint32_t *)outCount;
- (void)stampPbHalfFencesLocked:(uint64_t)off aligned:(uint64_t)aligned useGr:(bool)useGr semVal:(uint64_t)semVal;
- (void)syncDirtyUploadAndPoolsLocked;
- (void)warmBuiltinPipelinesAsync;
- (void)warmBlitCopyPsoAsync;
- (id<MTLComputePipelineState>)blitCopyPsoIfReady;
- (uint64_t)uploadHalfRemaining;
- (bool)allocUploadLocked:(uint64_t)bytes align:(uint64_t)align outVa:(uint64_t *)outVa outCpu:(void **)outCpu outHalfMask:(uint32_t *)outHalfMask;
- (bool)allocUploadLocked:(uint64_t)bytes align:(uint64_t)align outVa:(uint64_t *)outVa outCpu:(void **)outCpu;
- (uint32_t)ensureSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytes:(uint32_t)crsBytes;
- (uint32_t)allocPrimaryTicSlot;
- (void)freePrimaryTicSlot:(uint32_t)slot;
- (void)retirePrimaryTicSlot:(uint32_t)slot;
- (uint32_t)allocTransientTicSlot;
- (void)writeTicSlot:(uint32_t)slot words:(const uint32_t *)words8;
- (uint32_t)internTscParamsLocked:(const NnvTscParams *)params;
- (uint32_t)internTscParams:(const NnvTscParams *)params;
- (void)syncPoolsForGpu;
- (void)setLastGrOp:(const char *)op;
@end

static constexpr uint64_t kNnvRingGuardBytes  = 16384ULL;
static constexpr uint32_t kNnvCapsIoCohNoCpuCmo = 1U << 1; // NativeNvidiaABI.h NNV_CAPS_IOCOH_NO_CPU_CMO
static char kNnvCompletionQueueKey;
static constexpr uint64_t kNnvScratchZeroBytes = 65536ULL;

static bool nnv_is_small_helper_proc(void) {
    const char *pn = getprogname();
    if (!pn) return false;
    return strcmp(pn, "com.apple.dock.extra") == 0 ||
           strcmp(pn, "linkd") == 0 ||
           strcmp(pn, "QuickLookThumbnailing") == 0 ||
           strcmp(pn, "QuickLookSatellite") == 0;
}

static inline uint64_t nnv_physical_memory_bytes(void) {
    static uint64_t sPhys = 0ULL;
    static dispatch_once_t sOnce;
    dispatch_once(&sOnce, ^{
        sPhys = NSProcessInfo.processInfo.physicalMemory;
    });
    return sPhys;
}

static std::atomic<bool> gNnvWsInExternalUpdate{false};
static std::atomic<bool> gNnvWsFinishHooked{false};
static std::atomic<bool> gNnvWsAsyncEnabled{true};
static os_unfair_lock gNnvWsStatesLock = OS_UNFAIR_LOCK_INIT;
static NSHashTable<NNVDeviceState *> *gNnvWsStates = nil;

static void nnv_ws_register_state(NNVDeviceState *state) {
    if (!state) return;
    os_unfair_lock_lock(&gNnvWsStatesLock);
    if (!gNnvWsStates) {
        gNnvWsStates = [NSHashTable weakObjectsHashTable];
    }
    [gNnvWsStates addObject:state];
    os_unfair_lock_unlock(&gNnvWsStatesLock);
}

static void nnv_ws_drain_pending_submits(void) {
    NSArray<NNVDeviceState *> *states = nil;
    os_unfair_lock_lock(&gNnvWsStatesLock);
    if (gNnvWsStates && gNnvWsStates.count > 0U) {
        states = [gNnvWsStates allObjects];
    }
    os_unfair_lock_unlock(&gNnvWsStatesLock);
    for (NNVDeviceState *st in states) {
        if (st && st->_completionQueue &&
            dispatch_get_specific(&kNnvCompletionQueueKey) != (__bridge void *)st) {
            dispatch_sync(st->_completionQueue, ^{});
        }
    }
}

static inline bool nnv_gpu_mipgen_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_GPU_MIPGEN");
        return !(e && e[0] == '0');
    }();
    return sEnabled;
}

static inline bool nnv_prewarm_pipelines_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_PREWARM_PIPELINES");
        return !(e && e[0] == '0');
    }();
    return sEnabled;
}

static NSString *nnv_builtin_blit_copy_msl(void) {
    return
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"kernel void nnv_blit_copy_u4(device const uint4 *src [[buffer(0)]],\n"
        @"                             device uint4 *dst [[buffer(1)]],\n"
        @"                             constant uint &n4 [[buffer(2)]],\n"
        @"                             uint tgid [[threadgroup_position_in_grid]],\n"
        @"                             uint lid [[thread_position_in_threadgroup]]) {\n"
        @"    uint base = tgid * 1024u + lid;\n"
        @"    if (base + 768u < n4) {\n"
        @"        uint4 a = src[base];\n"
        @"        uint4 b = src[base + 256u];\n"
        @"        uint4 c = src[base + 512u];\n"
        @"        uint4 d = src[base + 768u];\n"
        @"        dst[base]        = a;\n"
        @"        dst[base + 256u] = b;\n"
        @"        dst[base + 512u] = c;\n"
        @"        dst[base + 768u] = d;\n"
        @"    } else {\n"
        @"        if (base < n4)        dst[base]        = src[base];\n"
        @"        if (base + 256u < n4) dst[base + 256u] = src[base + 256u];\n"
        @"        if (base + 512u < n4) dst[base + 512u] = src[base + 512u];\n"
        @"        if (base + 768u < n4) dst[base + 768u] = src[base + 768u];\n"
        @"    }\n"
        @"}\n";
}

static NSString *nnv_builtin_mipgen_msl(void) {
    return
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct NnvMipParams {\n"
        @"    uint dst_w;\n"
        @"    uint dst_h;\n"
        @"    uint dst_d;\n"
        @"    uint is_srgb;\n"
        @"    float inv_w;\n"
        @"    float inv_h;\n"
        @"    float inv_d;\n"
        @"    float _pad;\n"
        @"};\n"
        @"static inline float nnv_lin2srgb(float c) {\n"
        @"    c = clamp(c, 0.0f, 1.0f);\n"
        @"    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * pow(c, 1.0f / 2.4f) - 0.055f);\n"
        @"}\n"
        @"kernel void nnv_mipgen_2d(texture2d<float, access::sample> src [[texture(0)]],\n"
        @"                          texture2d<float, access::write> dst [[texture(1)]],\n"
        @"                          constant NnvMipParams &p [[buffer(0)]],\n"
        @"                          uint2 gid [[thread_position_in_grid]]) {\n"
        @"    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;\n"
        @"    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
        @"    float2 uv = (float2(gid) + 0.5f) * float2(p.inv_w, p.inv_h);\n"
        @"    float4 c = src.sample(s, uv, level(0.0f));\n"
        @"    if (p.is_srgb != 0u) {\n"
        @"        c.x = nnv_lin2srgb(c.x);\n"
        @"        c.y = nnv_lin2srgb(c.y);\n"
        @"        c.z = nnv_lin2srgb(c.z);\n"
        @"    }\n"
        @"    dst.write(c, gid);\n"
        @"}\n"
        @"kernel void nnv_mipgen_3d(texture3d<float, access::sample> src [[texture(0)]],\n"
        @"                          texture3d<float, access::write> dst [[texture(1)]],\n"
        @"                          constant NnvMipParams &p [[buffer(0)]],\n"
        @"                          uint3 gid [[thread_position_in_grid]]) {\n"
        @"    if (gid.x >= p.dst_w || gid.y >= p.dst_h || gid.z >= p.dst_d) return;\n"
        @"    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
        @"    float3 uvw = (float3(gid) + 0.5f) * float3(p.inv_w, p.inv_h, p.inv_d);\n"
        @"    float4 c = src.sample(s, uvw, level(0.0f));\n"
        @"    if (p.is_srgb != 0u) {\n"
        @"        c.x = nnv_lin2srgb(c.x);\n"
        @"        c.y = nnv_lin2srgb(c.y);\n"
        @"        c.z = nnv_lin2srgb(c.z);\n"
        @"    }\n"
        @"    dst.write(c, gid);\n"
        @"}\n";
}

static NSString *nnv_builtin_ycbcr_to_rgb_msl(void) {
    return
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct NnvYcbcrParams {\n"
        @"    float4 rowR;\n"
        @"    float4 rowG;\n"
        @"    float4 rowB;\n"
        @"    float2 invSize;\n"
        @"    uint width;\n"
        @"    uint height;\n"
        @"};\n"
        @"kernel void nnv_ycbcr_to_rgb(texture2d<float, access::sample> texY [[texture(0)]],\n"
        @"                             texture2d<float, access::sample> texUV [[texture(1)]],\n"
        @"                             texture2d<float, access::write> dst [[texture(2)]],\n"
        @"                             constant NnvYcbcrParams &p [[buffer(0)]],\n"
        @"                             uint2 gid [[thread_position_in_grid]]) {\n"
        @"    if (gid.x >= p.width || gid.y >= p.height) return;\n"
        @"    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
        @"    float2 uv = (float2(gid) + 0.5f) * p.invSize;\n"
        @"    float y = texY.sample(s, uv, level(0.0f)).x;\n"
        @"    float2 cbcr = texUV.sample(s, uv, level(0.0f)).xy;\n"
        @"    float4 v = float4(y, cbcr.x, cbcr.y, 1.0f);\n"
        @"    float3 rgb = saturate(float3(dot(p.rowR, v), dot(p.rowG, v), dot(p.rowB, v)));\n"
        @"    dst.write(float4(rgb, 1.0f), gid);\n"
        @"}\n";
}

static void nnv_prewarm_function_sass_only(NNVDeviceState *state, id<MTLFunction> mtlFn);

@implementation NNVDeviceState

- (instancetype)initWithAcceleratorPort:(unsigned)port {
    self = [super init];
    if (!self) return nil;
    _lock = OS_UNFAIR_LOCK_INIT;
    pthread_mutex_init(&_grSubmitLock, nullptr);
    pthread_mutex_init(&_ceSubmitLock, nullptr);
    _compilerLock = OS_UNFAIR_LOCK_INIT;
    _runtimeLock = OS_UNFAIR_LOCK_INIT;
    _runtimeReady.store(false, std::memory_order_relaxed);
    _accelPort = port;
    _compiler.reset();
    _compilerActiveCompiles = 0U;
    _slmBytesPerWarp = 0U;
    _slmBytesPerTpc = 0U;
    _pbHalf0GrFence = 0ULL;
    _pbHalf0CeFence = 0ULL;
    _pbHalf1GrFence = 0ULL;
    _pbHalf1CeFence = 0ULL;
    _uploadHalf0GrFence = 0ULL;
    _uploadHalf0CeFence = 0ULL;
    _uploadHalf1GrFence = 0ULL;
    _uploadHalf1CeFence = 0ULL;
    _uploadHalfRefs[0] = 0U;
    _uploadHalfRefs[1] = 0U;
    _unflushedGrBatches = 0U;
    _flushEpoch = 0ULL;
    _lastDrainGrFence = 0ULL;
    _nextGrFence = 1ULL;
    _pendingGrFence = 0ULL;
    _completedGrFence.store(0ULL, std::memory_order_relaxed);
    memset(_grFenceRing, 0, sizeof(_grFenceRing));
    _grRingHead = 0U;
    _grRingTail = 0U;
    _nextCeFence = 1ULL;
    _pendingCeFence = 0ULL;
    _completedCeFence.store(0ULL, std::memory_order_relaxed);
    memset(_ceFenceRing, 0, sizeof(_ceFenceRing));
    _ceRingHead = 0U;
    _ceRingTail = 0U;
    _retiredBoBytes = 0ULL;
    _uploadDirtyHas = false;
    _uploadDirtyLo = 0ULL;
    _uploadDirtyHi = 0ULL;
    _uploadWrapHas = false;
    _uploadWrapLo = 0ULL;
    _uploadWrapHi = 0ULL;
    _lastGrOp[0] = '\0';
    _cmoFree = false;
    _inbandL2 = false;
    const char *clr3dEnv = getenv("NNV_3D_CLEAR");
    _use3dClear = !(clr3dEnv && clr3dEnv[0] == '0');
    const char *gpuSyncEnv = getenv("NNV_GPU_SYNC");
    // Default on (GR<->CE NVC76F acquire/release ordering audited lock-safe & acyclic);
    // override with NNV_GPU_SYNC=0 to fall back to CPU fence waits.
    _gpuSync = !(gpuSyncEnv && gpuSyncEnv[0] == '0');
    const char *cbEnv = getenv("NNV_BLIT_COMPUTE");
    _disableComputeBlit = (cbEnv && cbEnv[0] == '0');
    const char *spinEnv = getenv("NNV_SPIN_US");
    _spinUs = (spinEnv && spinEnv[0] != '\0') ? static_cast<uint32_t>(strtoul(spinEnv, nullptr, 10)) : 50U;
    const char *toEnv = getenv("NNV_WAIT_TIMEOUT_MS");
    uint32_t defTo = (toEnv && toEnv[0] != '\0') ? static_cast<uint32_t>(strtoul(toEnv, nullptr, 10)) : 5000U;
    _defaultWaitTimeoutMs = std::clamp<uint32_t>(defTo, 500U, 60000U);
    _irqWaitDisabled.store(getenv("NNV_FORCE_POLL") != nullptr, std::memory_order_relaxed);
    _l2InvalPending.store(false, std::memory_order_relaxed);
    _tearingDown.store(false, std::memory_order_relaxed);
    _builtinSassWarmStarted.store(false, std::memory_order_relaxed);
    _builtinPsoWarmStarted.store(false, std::memory_order_relaxed);
    _blitCopyWarmStarted.store(false, std::memory_order_relaxed);
    _blitCopyLock = OS_UNFAIR_LOCK_INIT;
    _blitCopyCompileAttempted = false;
    _blitCopyPso = nil;
    _mipGenLock = OS_UNFAIR_LOCK_INIT;
    _mipGenCompileAttempted = false;
    _mipGen2dPso = nil;
    _mipGen3dPso = nil;
    _ycbcrCacheLock = OS_UNFAIR_LOCK_INIT;
    _ycbcrPsoAttempted = false;
    _ycbcrToRgbPso = nil;
    _ycbcrRgbCache = nil;
    _internalYcbcrQueue = nil;
    _grChannelState = {};
    _grEverActiveRtMask = 0U;
    _grEverActiveStreamMask = 0U;
    _grEverActiveAttribMask = 0U;
    _grEverUsedZtDs = false;
    _grEverUsedCompute = false;
    _l2FlushedGr.store(0ULL, std::memory_order_relaxed);
    _l2FlushedCe.store(0ULL, std::memory_order_relaxed);
    const char *syncCommitEnv = getenv("NNV_SYNC_COMMIT");
    _syncCommit = (syncCommitEnv && syncCommitEnv[0] == '1');
    _commitOrderLock = OS_UNFAIR_LOCK_INIT;
    dispatch_queue_attr_t cqAttr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    _completionQueue = dispatch_queue_create("org.unixnu.nnv.completion", cqAttr);
    if (_completionQueue) {
        dispatch_queue_set_specific(_completionQueue, &kNnvCompletionQueueKey, (__bridge void *)self, nullptr);
    }
    _commitSeq.store(0ULL, std::memory_order_relaxed);
    _completedCommitSeq.store(0ULL, std::memory_order_relaxed);
    _allocatedBytes.store(0ULL, std::memory_order_relaxed);
    _ticWriteGen.store(1ULL, std::memory_order_relaxed);
    _tscWriteGen.store(1ULL, std::memory_order_relaxed);
    _compiledCacheBytes = 0ULL;
    _stitchedLibCache = [[NSMutableDictionary alloc] init];
    _ioSurfaceIdleHead = nullptr;
    _ioSurfaceIdleTail = nullptr;
    _ioSurfaceIdleCount = 0U;
    _ioSurfaceIdleBytes = 0ULL;
    _ioSurfaceOldestIdleNs.store(0ULL, std::memory_order_relaxed);
    nnv_resolve_cache_dir(_cacheDir, sizeof(_cacheDir));

    const bool isWs = (getprogname() && strcmp(getprogname(), "WindowServer") == 0);
    const bool isSmallHelper = !isWs && nnv_is_small_helper_proc();
    const bool isXLargeMem = nnv_physical_memory_bytes() >= (32ULL * 1024ULL * 1024ULL * 1024ULL);
    _gpuPriority = isWs ? NNV_PRIO_HIGH : NNV_PRIO_MEDIUM;
    _retiredBoByteLimit = (isWs && isXLargeMem) ? (512ULL << 20U) : (256ULL << 20U);
    _retiredBoCountLimit = (isWs && isXLargeMem) ? 1024U : 512U;
    _ticPoolEntries  = isWs ? 65536U : (isSmallHelper ? 512U : 2048U);
    _ticPrimaryLimit = isWs ? 32768U : (isSmallHelper ? 256U : 1024U);
    _tscPoolEntries  = isWs ? 4096U  : (isSmallHelper ? 128U : 512U);

    if (port != IO_OBJECT_NULL) {
        IORegistryEntryGetRegistryEntryID(port, &_registryID);
        io_connect_t accelConn = IO_OBJECT_NULL;
        kern_return_t kr = IOServiceOpen(port, mach_task_self(), kNnvOpenTypeMetal, &accelConn);
        if (kr == KERN_SUCCESS && accelConn != IO_OBJECT_NULL) {
            io_connect_t gopConn = nnv_open_optional_gop_connect();
            // nnv_ffi_open takes ownership of accelConn and gopConn via IoKitNvidiaTransport
            // and closes both in Drop on error; never double-close here (triggers EXC_GUARD
            // GUARD_TYPE_MACH_PORT INVALID_NAME in sandboxed WebKit.WebContent).
            _hw = nnv_ffi_open(accelConn, gopConn, &_caps);
            if (!_hw) {
                os_log_error(nnv_log(), "NativeNvidiaMetal: nnv_ffi_open failed");
            }
        } else {
            os_log_error(nnv_log(), "NativeNvidiaMetal: IOServiceOpen(type=0x%x) failed kr=0x%x",
                         kNnvOpenTypeMetal, (unsigned)kr);
        }
    }

    uint32_t chipId = _caps.chip_id ? _caps.chip_id : NM_AIR_CHIP_NVIDIA_GA10B;
    _cmoFree = _hw && (_caps.io_coherent & kNnvCapsIoCohNoCpuCmo) != 0U && !getenv("NNV_FORCE_SYNC_BO");
    const char *inbandEnv = getenv("NNV_INBAND_L2");
    _inbandL2 = _cmoFree && !(inbandEnv && inbandEnv[0] == '0') && !getenv("NNV_INBAND_L2_OFF");
    os_log(nnv_log(),
           "NativeNvidiaMetal: device shell ready chip=0x%x sm=%u hw=%d iocoh=0x%x cmoFree=%d inbandL2=%d spinUs=%u cache=%{public}s",
           chipId, _caps.sm_version, _hw ? 1 : 0, _caps.io_coherent, _cmoFree ? 1 : 0, _inbandL2 ? 1 : 0, _spinUs, _cacheDir);
    if (_hw) {
        gActiveKlogHw.store(_hw, std::memory_order_release);
        nnv_install_crash_loggers();
        if (isWs) {
            nnv_ws_register_state(self);
            (void)nnv_ffi_set_priority(_hw, NNV_PRIO_ALL_CHANNELS, NNV_PRIO_HIGH, 0U, nullptr, nullptr);
        }
        if (isWs && port != IO_OBJECT_NULL) {
            io_connect_t presentConn = IO_OBJECT_NULL;
            if (IOServiceOpen(port, mach_task_self(), kNnvOpenTypeMetal, &presentConn) == KERN_SUCCESS &&
                presentConn != IO_OBJECT_NULL) {
                _gopCePresenter = nnv_ffi_try_start_gop_ce_presenter(presentConn, 0, 59U);
                if (_gopCePresenter) {
                    nnv_klog("fb-gpu CE presenter active (slot=59)");
                } else {
                    nnv_klog("fb-gpu CE presenter inactive (fb-gpu=0 or init failed)");
                }
            }
        }
    }

    static constexpr unsigned long kNnvMemPressureSystem =
        DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL;
    static constexpr unsigned long kNnvMemPressureProcLimit = 0x10UL | 0x20UL;
    dispatch_queue_t mpQueue = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
    _memPressureSource = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        kNnvMemPressureSystem | kNnvMemPressureProcLimit,
        mpQueue);
    if (!_memPressureSource) {
        _memPressureSource = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            kNnvMemPressureSystem,
            mpQueue);
    }
    if (_memPressureSource) {
        __weak NNVDeviceState *weakSelf = self;
        dispatch_source_set_event_handler(_memPressureSource, ^{
            NNVDeviceState *strongSelf = weakSelf;
            if (!strongSelf) return;
            __attribute__((objc_precise_lifetime)) NSMutableDictionary *dropStitched = nil;
            std::unordered_map<std::array<uint8_t, 32>, std::shared_ptr<NnvCachedStageEntry>,
                               NnvNakCacheKeyHash> dropCompiled;
            os_unfair_lock_lock(&strongSelf->_lock);
            if (strongSelf->_stitchedLibCache.count > 0u) {
                dropStitched = strongSelf->_stitchedLibCache;
                strongSelf->_stitchedLibCache = [[NSMutableDictionary alloc] init];
            }
            os_unfair_lock_unlock(&strongSelf->_lock);
            {
                std::lock_guard<std::mutex> ck(strongSelf->_compiledCacheMu);
                if (!strongSelf->_compiledStageCache.empty()) {
                    dropCompiled.swap(strongSelf->_compiledStageCache);
                    strongSelf->_compiledCacheBytes = 0ULL;
                }
            }
            dropStitched = nil;
            dropCompiled.clear();
            nnv_hot_nak_cache_purge();
            nnv_hot_msl_cache_purge();
            __attribute__((objc_precise_lifetime)) NSMutableArray *dropYcbcrCache = nil;
            os_unfair_lock_lock(&strongSelf->_ycbcrCacheLock);
            if (strongSelf->_ycbcrRgbCache && strongSelf->_ycbcrRgbCache.count > 0U) {
                dropYcbcrCache = strongSelf->_ycbcrRgbCache;
                strongSelf->_ycbcrRgbCache = nil;
            }
            os_unfair_lock_unlock(&strongSelf->_ycbcrCacheLock);
            dropYcbcrCache = nil;
            [strongSelf sweepIoSurfaceCache:true];
            std::shared_ptr<NmNakCompiler> dropCompiler;
            os_unfair_lock_lock(&strongSelf->_compilerLock);
            if (strongSelf->_compiler && strongSelf->_compilerActiveCompiles == 0U) {
                dropCompiler = std::move(strongSelf->_compiler);
            }
            os_unfair_lock_unlock(&strongSelf->_compilerLock);
            dropCompiler.reset();
        });
        dispatch_resume(_memPressureSource);
    }
    return self;
}

- (bool)ensureHwRuntime {
    if (_runtimeReady.load(std::memory_order_acquire)) {
        return _hasGrCh || _hasCeCh;
    }
    if (!_hw) {
        return false;
    }
    os_unfair_lock_lock(&_runtimeLock);
    bool justInitializedGr = false;
    if (!_runtimeReady.load(std::memory_order_relaxed)) {
        const bool isWs = (getprogname() && strcmp(getprogname(), "WindowServer") == 0);
        const bool isSmallHelper = !isWs && nnv_is_small_helper_proc();
        const uint32_t chipId = _caps.chip_id ? _caps.chip_id : NM_AIR_CHIP_NVIDIA_GA10B;
        const uint32_t cls3d = _caps.class_3d ? _caps.class_3d : kNnvClass3d;
        const uint32_t clsCe = _caps.class_copy ? _caps.class_copy : kNnvClassCopy;
        NnvChannel grCh = {};
        NnvChannel ceCh = {};
        const bool hasGr = (nnv_ffi_create_channel(_hw, cls3d, 256U, 0U, &grCh) == 0);
        const bool hasCe = (nnv_ffi_create_channel(_hw, clsCe, 256U, 1U, &ceCh) == 0);

        const bool isXLargeMem = nnv_physical_memory_bytes() >= (32ULL * 1024ULL * 1024ULL * 1024ULL);
        const uint64_t pbBytes = isWs ? (isXLargeMem ? (8ULL * 1024ULL * 1024ULL) : (4ULL * 1024ULL * 1024ULL))
                                      : (isSmallHelper ? (512ULL * 1024ULL) : (1024ULL * 1024ULL));
        const uint64_t upBytes = isWs ? (isXLargeMem ? (32ULL * 1024ULL * 1024ULL) : (16ULL * 1024ULL * 1024ULL))
                                      : (isSmallHelper ? (2ULL * 1024ULL * 1024ULL) : (4ULL * 1024ULL * 1024ULL));
        NnvBoAlloc semBo = {}, pbBo = {}, zeroBo = {}, upBo = {}, ticBo = {}, tscBo = {};
        (void)[self allocAndMapBo:4096U flags:kNnvMemVolatile needCpu:true out:&semBo];
        (void)[self allocAndMapBo:(pbBytes + kNnvRingGuardBytes) flags:kNnvMemVolatile needCpu:true out:&pbBo];
        (void)[self allocAndMapBo:kNnvScratchZeroBytes flags:kNnvMemCoherent needCpu:true out:&zeroBo];
        (void)[self allocAndMapBo:(upBytes + kNnvRingGuardBytes) flags:kNnvMemVolatile needCpu:true out:&upBo];
        if (semBo.cpuMapped && semBo.cpuAddr) {
            memset(reinterpret_cast<void *>(semBo.cpuAddr), 0, 4096U);
            __asm__ volatile("dsb sy" ::: "memory");
            [self syncHandle:semBo.handle flags:(NNV_SYNC_FLAG_FOR_GPU | NNV_SYNC_FLAG_CPU_ONLY) offset:0 length:4096U];
        }
        if (pbBo.cpuMapped && pbBo.cpuAddr) {
            memset(reinterpret_cast<void *>(pbBo.cpuAddr), 0, static_cast<size_t>(pbBo.bytes));
        }
        if (upBo.cpuMapped && upBo.cpuAddr) {
            memset(reinterpret_cast<void *>(upBo.cpuAddr), 0, static_cast<size_t>(upBo.bytes));
        }
        if (zeroBo.cpuMapped && zeroBo.cpuAddr) {
            memset(reinterpret_cast<void *>(zeroBo.cpuAddr), 0, static_cast<size_t>(kNnvScratchZeroBytes));
            __asm__ volatile("dsb sy" ::: "memory");
            [self syncBo:&zeroBo flags:NNV_SYNC_FLAG_FOR_GPU];
            nnv_ffi_unmap_bo_cpu(_hw, zeroBo.handle, zeroBo.cpuAddr);
            zeroBo.cpuAddr = 0ULL;
            zeroBo.cpuSize = 0ULL;
            zeroBo.cpuMapped = false;
        }
        (void)[self allocAndMapBo:(static_cast<uint64_t>(_ticPoolEntries) * 32ULL)
                            flags:kNnvMemCoherent needCpu:true out:&ticBo];
        (void)[self allocAndMapBo:(static_cast<uint64_t>(_tscPoolEntries) * 32ULL)
                            flags:kNnvMemCoherent needCpu:true out:&tscBo];

        bool ticDirty = false;
        bool tscDirty = false;
        if (ticBo.cpuMapped && ticBo.cpuAddr) {
            uint8_t *ticBase = reinterpret_cast<uint8_t *>(ticBo.cpuAddr);
            memset(ticBase, 0, static_cast<size_t>(ticBo.bytes));
            uint32_t nullTic[8] = {};
            (void)nnv_ffi_encode_null_tic(cls3d, zeroBo.gpuVa, nullTic);
            memcpy(ticBase, nullTic, sizeof(nullTic));
            ticDirty = true;
        }
        if (tscBo.cpuMapped && tscBo.cpuAddr) {
            uint8_t *tscBase = reinterpret_cast<uint8_t *>(tscBo.cpuAddr);
            memset(tscBase, 0, static_cast<size_t>(tscBo.bytes));
            // TSC[0]: unnormalized NEAREST + ClampToZero; TSC[1]: normalized NEAREST + ClampToEdge.
            NnvTscParams t0 = {};
            t0.addr_u = 4U; t0.addr_v = 4U; t0.addr_w = 4U;
            t0.normalized_coords = 0U; t0.max_anisotropy = 1U; t0.lod_max_clamp = 15.996f;
            NnvTscParams t1 = {};
            t1.addr_u = 0U; t1.addr_v = 0U; t1.addr_w = 0U;
            t1.normalized_coords = 1U; t1.max_anisotropy = 1U; t1.lod_max_clamp = 15.996f;
            uint32_t w0[8] = {}, w1[8] = {};
            (void)nnv_ffi_encode_tsc(&t0, w0);
            (void)nnv_ffi_encode_tsc(&t1, w1);
            memcpy(tscBase, w0, sizeof(w0));
            memcpy(tscBase + 32U, w1, sizeof(w1));
            tscDirty = true;
        }

        pthread_mutex_lock(&_grSubmitLock);
        _grChannelState = {};
        _grEverActiveRtMask = 0U;
        _grEverActiveStreamMask = 0U;
        _grEverActiveAttribMask = 0U;
        _grEverUsedZtDs = false;
        _grEverUsedCompute = false;
        pthread_mutex_unlock(&_grSubmitLock);
        os_unfair_lock_lock(&_lock);
        if (hasGr) {
            _grCh = grCh;
            _hasGrCh = true;
        }
        if (hasCe) {
            _ceCh = ceCh;
            _hasCeCh = true;
        }
        _semBo = semBo;
        _pbBo = pbBo;
        _scratchZeroBo = zeroBo;
        _uploadBo = upBo;
        _ticPoolBo = ticBo;
        _tscPoolBo = tscBo;
        _ticFreeList.clear();
        _ticFreeList.reserve(_ticPrimaryLimit);
        for (uint32_t slot = _ticPrimaryLimit - 1U; slot >= 1U; --slot) {
            _ticFreeList.push_back(slot);
        }
        _ticTransientCursor = _ticPrimaryLimit;
        _tscNextSlot = 2U;
        _ticPoolDirty = ticDirty;
        _tscPoolDirty = tscDirty;
        os_unfair_lock_unlock(&_lock);

        [self syncPoolsForGpu];
        nnv_klog("state ready chip=0x%x sm=%u gr=%d ce=%d sem=0x%llx pb=0x%llx zero=0x%llx up=0x%llx",
                 chipId, _caps.sm_version, _hasGrCh ? 1 : 0, _hasCeCh ? 1 : 0,
                 (unsigned long long)_semBo.gpuVa, (unsigned long long)_pbBo.gpuVa,
                 (unsigned long long)_scratchZeroBo.gpuVa, (unsigned long long)_uploadBo.gpuVa);
        _runtimeReady.store(true, std::memory_order_release);
        justInitializedGr = _hasGrCh;
    }
    const bool ready = _hasGrCh || _hasCeCh;
    os_unfair_lock_unlock(&_runtimeLock);
    if (justInitializedGr && !_tearingDown.load(std::memory_order_acquire)) {
        [self warmBuiltinPipelinesAsync];
    }
    return ready;
}

- (std::shared_ptr<NmNakCompiler>)acquireCompiler {
    std::shared_ptr<NmNakCompiler> comp;
    os_unfair_lock_lock(&_compilerLock);
    if (!_compiler) {
        uint32_t chipId = _caps.chip_id ? _caps.chip_id : NM_AIR_CHIP_NVIDIA_GA10B;
        NmNakCompiler *raw = nullptr;
        NmAirStatus st = nm_nak_compiler_create(chipId, &raw);
        if (st == NM_AIR_OK && raw) {
            _compiler = std::shared_ptr<NmNakCompiler>(raw, nm_nak_compiler_destroy);
        } else {
            os_log_error(nnv_log(), "NativeNvidiaMetal: lazy nm_nak_compiler_create(0x%x) failed %d", chipId, (int)st);
        }
    }
    if (_compiler) {
        comp = _compiler;
        _compilerActiveCompiles += 1U;
    }
    os_unfair_lock_unlock(&_compilerLock);
    return comp;
}

- (void)releaseCompiler:(std::shared_ptr<NmNakCompiler>)comp dropOnIdle:(bool)dropOnIdle {
    if (!comp) return;
    std::shared_ptr<NmNakCompiler> toDrop;
    os_unfair_lock_lock(&_compilerLock);
    if (_compilerActiveCompiles > 0U) {
        _compilerActiveCompiles -= 1U;
    }
    if (dropOnIdle && _compiler && _compilerActiveCompiles == 0U) {
        toDrop = std::move(_compiler);
    }
    os_unfair_lock_unlock(&_compilerLock);
    comp.reset();
    toDrop.reset();
}

- (void)dealloc {
    _tearingDown.store(true, std::memory_order_release);
    if (_memPressureSource) {
        dispatch_source_cancel(_memPressureSource);
        _memPressureSource = nil;
    }
    if (_gopCePresenter) {
        nnv_ffi_stop_gop_ce_presenter(_gopCePresenter);
        _gopCePresenter = nullptr;
    }
    if (_completionQueue && dispatch_get_specific(&kNnvCompletionQueueKey) != (__bridge void *)self) {
        dispatch_sync(_completionQueue, ^{});
    }
    _completionQueue = nil;
    std::vector<std::shared_ptr<NNVIoSurfaceBoEntry>> dropIoSurf;
    __attribute__((objc_precise_lifetime)) id<MTLComputePipelineState> dropBlitPso = nil;
    __attribute__((objc_precise_lifetime)) id<MTLComputePipelineState> dropMip2dPso = nil;
    __attribute__((objc_precise_lifetime)) id<MTLComputePipelineState> dropMip3dPso = nil;
    __attribute__((objc_precise_lifetime)) id<MTLComputePipelineState> dropYcbcrPso = nil;
    __attribute__((objc_precise_lifetime)) NSMutableArray *dropYcbcrCache = nil;
    __attribute__((objc_precise_lifetime)) id<MTLCommandQueue> dropYcbcrQueue = nil;
    os_unfair_lock_lock(&_blitCopyLock);
    dropBlitPso = _blitCopyPso;
    _blitCopyPso = nil;
    os_unfair_lock_unlock(&_blitCopyLock);
    os_unfair_lock_lock(&_mipGenLock);
    dropMip2dPso = _mipGen2dPso;
    dropMip3dPso = _mipGen3dPso;
    _mipGen2dPso = nil;
    _mipGen3dPso = nil;
    os_unfair_lock_unlock(&_mipGenLock);
    os_unfair_lock_lock(&_ycbcrCacheLock);
    dropYcbcrPso = _ycbcrToRgbPso;
    dropYcbcrCache = _ycbcrRgbCache;
    dropYcbcrQueue = _internalYcbcrQueue;
    _ycbcrToRgbPso = nil;
    _ycbcrRgbCache = nil;
    _internalYcbcrQueue = nil;
    os_unfair_lock_unlock(&_ycbcrCacheLock);
    (void)dropBlitPso;
    (void)dropMip2dPso;
    (void)dropMip3dPso;
    (void)dropYcbcrPso;
    (void)dropYcbcrCache;
    (void)dropYcbcrQueue;
    dropBlitPso = nil;
    dropMip2dPso = nil;
    dropMip3dPso = nil;
    dropYcbcrPso = nil;
    dropYcbcrCache = nil;
    dropYcbcrQueue = nil;
    if (_hw) {
        std::unordered_map<std::array<uint8_t, 32>, std::shared_ptr<NnvCachedStageEntry>,
                           NnvNakCacheKeyHash> dropCompiled;
        {
            std::lock_guard<std::mutex> ck(_compiledCacheMu);
            dropCompiled.swap(_compiledStageCache);
            _compiledCacheBytes = 0ULL;
        }
        dropCompiled.clear();
        [self waitAllPendingTimeoutMs:500U];
        NnvDeviceHandle *expected = _hw;
        gActiveKlogHw.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
        os_unfair_lock_lock(&_lock);
        dropIoSurf.reserve(_ioSurfaceBoMap.size());
        _ioSurfaceIdleHead = nullptr;
        _ioSurfaceIdleTail = nullptr;
        _ioSurfaceIdleCount = 0U;
        _ioSurfaceIdleBytes = 0ULL;
        _ioSurfaceOldestIdleNs.store(0ULL, std::memory_order_relaxed);
        for (auto &kv : _ioSurfaceBoMap) {
            if (kv.second) {
                kv.second->inIdleLru = false;
                kv.second->idlePrev = nullptr;
                kv.second->idleNext = nullptr;
                kv.second->evicted = true;
                [self freeBoImmediateLocked:&kv.second->bo];
                dropIoSurf.push_back(std::move(kv.second));
            }
        }
        _ioSurfaceBoMap.clear();
        while (!_retiredBos.empty()) {
            NnvBoAlloc rbo = _retiredBos.front().bo;
            _retiredBos.pop_front();
            [self freeBoImmediateLocked:&rbo];
        }
        _retiredBoBytes = 0ULL;
        _retiredTics.clear();
        [self freeBoImmediateLocked:&_tscPoolBo];
        [self freeBoImmediateLocked:&_ticPoolBo];
        [self freeBoImmediateLocked:&_slmBo];
        [self freeBoImmediateLocked:&_uploadBo];
        [self freeBoImmediateLocked:&_scratchZeroBo];
        [self freeBoImmediateLocked:&_pbBo];
        [self freeBoImmediateLocked:&_semBo];
        os_unfair_lock_unlock(&_lock);
        if (_hasCeCh) nnv_ffi_destroy_channel(_hw, _ceCh.channel_handle);
        if (_hasGrCh) nnv_ffi_destroy_channel(_hw, _grCh.channel_handle);
        nnv_ffi_close(_hw);
        _hw = nullptr;
    } else {
        os_unfair_lock_lock(&_lock);
        _ioSurfaceIdleHead = nullptr;
        _ioSurfaceIdleTail = nullptr;
        _ioSurfaceIdleCount = 0U;
        _ioSurfaceIdleBytes = 0ULL;
        _ioSurfaceOldestIdleNs.store(0ULL, std::memory_order_relaxed);
        for (auto &kv : _ioSurfaceBoMap) {
            if (kv.second) {
                kv.second->inIdleLru = false;
                kv.second->idlePrev = nullptr;
                kv.second->idleNext = nullptr;
                kv.second->evicted = true;
                dropIoSurf.push_back(std::move(kv.second));
            }
        }
        _ioSurfaceBoMap.clear();
        os_unfair_lock_unlock(&_lock);
    }
    for (auto &ev : dropIoSurf) {
        if (!ev) continue;
        if (ev->isXr10Companion && ev->xr10CompIsWriter &&
            ev->xr10AnchorSurface && ev->xr10CompanionId != 0U) {
            nnv_untag_xr10_companion_id(ev->xr10AnchorSurface, ev->xr10CompanionId);
        }
        if (ev->xr10AnchorSurface) {
            CFRelease(ev->xr10AnchorSurface);
            ev->xr10AnchorSurface = nullptr;
        }
        if (ev->surface) {
            CFRelease(ev->surface);
            ev->surface = nullptr;
        }
    }
    dropIoSurf.clear();
    _compiler.reset();
    pthread_mutex_destroy(&_ceSubmitLock);
    pthread_mutex_destroy(&_grSubmitLock);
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
    _allocatedBytes.fetch_add(outBo->bytes, std::memory_order_relaxed);
    return true;
}

- (bool)allocAndMapLargeBo:(uint64_t)bytes flags:(uint32_t)flags out:(NnvBoAlloc *)outBo outMmapPtr:(void **)outMmapPtr outMmapLen:(uint64_t *)outMmapLen {
    if (!_hw || !outBo || !outMmapPtr || !outMmapLen || bytes == 0) return false;
    memset(outBo, 0, sizeof(*outBo));
    *outMmapPtr = nullptr;
    *outMmapLen = 0ULL;
    const uint64_t alignedLen = nnv_align_up(bytes, kNnvPageSize16k);
    void *ptr = mmap(nullptr, static_cast<size_t>(alignedLen),
                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED || !ptr) {
        return false;
    }
    if (![self importRange:reinterpret_cast<uint64_t>(ptr) bytes:alignedLen flags:flags out:outBo]) {
        munmap(ptr, static_cast<size_t>(alignedLen));
        return false;
    }
    *outMmapPtr = ptr;
    *outMmapLen = alignedLen;
    return true;
}

- (bool)importRange:(uint64_t)userAddr bytes:(uint64_t)bytes flags:(uint32_t)flags out:(NnvBoAlloc *)outBo {
    if (!_hw || !outBo || userAddr == 0 || bytes == 0) return false;
    memset(outBo, 0, sizeof(*outBo));
    NnvMappedBo mapped = {};
    const uint32_t pageHint = (bytes >= (2ULL << 20U)) ? 65536U : kNnvPageSize4k;
    int32_t rc = nnv_ffi_import_user_range(
        _hw, userAddr, bytes, flags, pageHint, &mapped);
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
    _allocatedBytes.fetch_add(outBo->bytes, std::memory_order_relaxed);
    return true;
}

- (bool)importRange:(uint64_t)userAddr bytes:(uint64_t)bytes out:(NnvBoAlloc *)outBo {
    return [self importRange:userAddr bytes:bytes flags:kNnvMemCoherent out:outBo];
}

- (void)linkIoSurfaceIdleLocked:(NNVIoSurfaceBoEntry *)e {
    if (!e || e->inIdleLru) return;
    e->idlePrev = _ioSurfaceIdleTail;
    e->idleNext = nullptr;
    if (_ioSurfaceIdleTail) {
        _ioSurfaceIdleTail->idleNext = e;
    } else {
        _ioSurfaceIdleHead = e;
    }
    _ioSurfaceIdleTail = e;
    e->inIdleLru = true;
    _ioSurfaceIdleCount += 1U;
    _ioSurfaceIdleBytes += e->bo.bytes;
    _ioSurfaceOldestIdleNs.store(_ioSurfaceIdleHead ? _ioSurfaceIdleHead->lastUsedNs : 0ULL,
                                 std::memory_order_relaxed);
}

- (void)unlinkIoSurfaceIdleLocked:(NNVIoSurfaceBoEntry *)e {
    if (!e || !e->inIdleLru) return;
    if (e->idlePrev) {
        e->idlePrev->idleNext = e->idleNext;
    } else {
        _ioSurfaceIdleHead = e->idleNext;
    }
    if (e->idleNext) {
        e->idleNext->idlePrev = e->idlePrev;
    } else {
        _ioSurfaceIdleTail = e->idlePrev;
    }
    e->idlePrev = nullptr;
    e->idleNext = nullptr;
    e->inIdleLru = false;
    if (_ioSurfaceIdleCount > 0U) _ioSurfaceIdleCount -= 1U;
    if (_ioSurfaceIdleBytes >= e->bo.bytes) _ioSurfaceIdleBytes -= e->bo.bytes;
    else _ioSurfaceIdleBytes = 0ULL;
    _ioSurfaceOldestIdleNs.store(_ioSurfaceIdleHead ? _ioSurfaceIdleHead->lastUsedNs : 0ULL,
                                 std::memory_order_relaxed);
}

- (void)collectEvictedIoSurfaceEntriesLocked:(uint64_t)nowNs
                                    flushAll:(bool)flushAll
                                         out:(std::vector<std::shared_ptr<NNVIoSurfaceBoEntry>> *)outEvicted {
    while (_ioSurfaceIdleHead != nullptr) {
        NNVIoSurfaceBoEntry *oldest = _ioSurfaceIdleHead;
        const bool overCount = (_ioSurfaceIdleCount > kNnvIoSurfaceIdleMaxEntries);
        const bool overBytes = (_ioSurfaceIdleBytes > kNnvIoSurfaceIdleMaxBytes);
        const bool expired = (nowNs > oldest->lastUsedNs) &&
                             ((nowNs - oldest->lastUsedNs) > kNnvIoSurfaceIdleTtlNs);
        if (!flushAll && !overCount && !overBytes && !expired) {
            break;
        }
        [self unlinkIoSurfaceIdleLocked:oldest];
        oldest->evicted = true;
        auto it = _ioSurfaceBoMap.find(oldest->key);
        if (it != _ioSurfaceBoMap.end() && it->second.get() == oldest) {
            if (outEvicted) {
                outEvicted->push_back(std::move(it->second));
            }
            _ioSurfaceBoMap.erase(it);
        }
    }
}

- (void)finalizeEvictedIoSurfaceEntries:(std::vector<std::shared_ptr<NNVIoSurfaceBoEntry>> &)evicted {
    if (evicted.empty()) return;
    // Untag XR10 companion IDs strictly BEFORE releasing BO / IOSurface ownership so no concurrent
    // process can observe a dangling IOSurfaceID (must run outside _lock).
    for (auto &ev : evicted) {
        if (ev && ev->isXr10Companion && ev->xr10CompIsWriter &&
            ev->xr10AnchorSurface && ev->xr10CompanionId != 0U) {
            nnv_untag_xr10_companion_id(ev->xr10AnchorSurface, ev->xr10CompanionId);
        }
    }
    if (_hw) {
        os_unfair_lock_lock(&_lock);
        for (auto &ev : evicted) {
            if (ev && ev->bo.handle != 0) {
                [self releaseBo:&ev->bo lastGrFence:ev->lastGrFence lastCeFence:ev->lastCeFence];
            }
        }
        os_unfair_lock_unlock(&_lock);
    }
    for (auto &ev : evicted) {
        if (!ev) continue;
        if (ev->xr10AnchorSurface) {
            CFRelease(ev->xr10AnchorSurface);
            ev->xr10AnchorSurface = nullptr;
        }
        if (ev->surface) {
            CFRelease(ev->surface);
            ev->surface = nullptr;
        }
    }
    evicted.clear();
}

- (void)attachXr10AnchorSurface:(IOSurfaceRef)anchor
                        toEntry:(const std::shared_ptr<NNVIoSurfaceBoEntry> &)entry
                    companionId:(uint32_t)compId
                       isWriter:(bool)isWriter {
    if (!anchor || !entry) return;
    const uint32_t anchorId = IOSurfaceGetID(anchor);
    os_unfair_lock_lock(&_lock);
    if (!entry->evicted) {
        if (!entry->xr10AnchorSurface) {
            CFRetain(anchor);
            entry->xr10AnchorSurface = anchor;
        }
        if (anchorId != 0U) entry->xr10AnchorId = anchorId;
        if (compId != 0U) entry->xr10CompanionId = compId;
        entry->isXr10Companion = true;
        if (isWriter) entry->xr10CompIsWriter = true;
    }
    os_unfair_lock_unlock(&_lock);
}

- (uint32_t)lookupCachedXr10CompanionIdForAnchorId:(uint32_t)anchorId {
    if (anchorId == 0U) return 0U;
    uint32_t compId = 0U;
    os_unfair_lock_lock(&_lock);
    for (const auto &kv : _ioSurfaceBoMap) {
        const auto &e = kv.second;
        if (!e || e->evicted || !e->isXr10Companion) continue;
        if (e->xr10AnchorId == anchorId && e->xr10CompanionId != 0U) {
            compId = e->xr10CompanionId;
            break;
        }
    }
    os_unfair_lock_unlock(&_lock);
    return compId;
}

- (IOSurfaceRef)copyCachedXr10CompanionSurfaceForAnchorId:(uint32_t)anchorId
                                              companionId:(uint32_t)compId {
    if (compId == 0U) return nullptr;
    IOSurfaceRef found = nullptr;
    os_unfair_lock_lock(&_lock);
    for (const auto &kv : _ioSurfaceBoMap) {
        const auto &e = kv.second;
        if (!e || e->evicted || !e->isXr10Companion || !e->surface) continue;
        if (e->xr10CompanionId == compId &&
            (anchorId == 0U || e->xr10AnchorId == 0U || e->xr10AnchorId == anchorId)) {
            CFRetain(e->surface);
            found = e->surface;
            break;
        }
    }
    os_unfair_lock_unlock(&_lock);
    return found;
}

- (std::shared_ptr<NNVIoSurfaceBoEntry>)acquireIoSurfaceBoForSurface:(IOSurfaceRef)surface
                                                                 key:(const NNVIoSurfaceBoKey &)key
                                                        prefaultBase:(const void *)prefaultBase
                                                       prefaultBytes:(size_t)prefaultBytes
                                                               outBo:(NnvBoAlloc *)outBo {
    if (!_hw || !surface || !outBo || key.alignedAddr == 0ULL || key.alignedSz == 0ULL) {
        return nullptr;
    }
    memset(outBo, 0, sizeof(*outBo));
    const uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    std::vector<std::shared_ptr<NNVIoSurfaceBoEntry>> toEvict;
    std::shared_ptr<NNVIoSurfaceBoEntry> hit;

    os_unfair_lock_lock(&_lock);
    auto it = _ioSurfaceBoMap.find(key);
    if (it != _ioSurfaceBoMap.end() && (key.surfaceId != 0U || it->second->surface == surface)) {
        hit = it->second;
        if (hit->inIdleLru) {
            [self unlinkIoSurfaceIdleLocked:hit.get()];
        }
        hit->refCount += 1U;
        hit->lastUsedNs = nowNs;
        *outBo = hit->bo;
    }
    [self collectEvictedIoSurfaceEntriesLocked:nowNs flushAll:false out:&toEvict];
    os_unfair_lock_unlock(&_lock);

    [self finalizeEvictedIoSurfaceEntries:toEvict];
    if (hit) {
        return hit;
    }

    if (prefaultBase && prefaultBytes > 0U) {
        nnv_prefault_iosurface_range(surface, prefaultBase, prefaultBytes);
    }

    NnvBoAlloc importedBo = {};
    os_unfair_lock_lock(&_lock);
    it = _ioSurfaceBoMap.find(key);
    if (it != _ioSurfaceBoMap.end() && (key.surfaceId != 0U || it->second->surface == surface)) {
        hit = it->second;
        if (hit->inIdleLru) {
            [self unlinkIoSurfaceIdleLocked:hit.get()];
        }
        hit->refCount += 1U;
        hit->lastUsedNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        *outBo = hit->bo;
        os_unfair_lock_unlock(&_lock);
        return hit;
    }
    const bool ok = [self importRange:key.alignedAddr bytes:key.alignedSz out:&importedBo];
    if (ok && importedBo.handle != 0 && importedBo.gpuVa != 0) {
        if (it == _ioSurfaceBoMap.end()) {
            hit = std::make_shared<NNVIoSurfaceBoEntry>();
            hit->key = key;
            hit->surface = surface;
            CFRetain(hit->surface);
            hit->bo = importedBo;
            hit->refCount = 1U;
            hit->lastUsedNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            _ioSurfaceBoMap.emplace(key, hit);
        }
        *outBo = importedBo;
    }
    os_unfair_lock_unlock(&_lock);
    return hit;
}

- (void)releaseIoSurfaceBoEntry:(std::shared_ptr<NNVIoSurfaceBoEntry>)entry
                    lastGrFence:(uint64_t)resGrFence
                    lastCeFence:(uint64_t)resCeFence {
    if (!entry) return;
    const uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    std::vector<std::shared_ptr<NNVIoSurfaceBoEntry>> toEvict;

    os_unfair_lock_lock(&_lock);
    if (resGrFence > entry->lastGrFence) entry->lastGrFence = resGrFence;
    if (resCeFence > entry->lastCeFence) entry->lastCeFence = resCeFence;
    entry->lastUsedNs = nowNs;
    if (!entry->evicted && _hw) {
        if (entry->refCount > 0U) {
            entry->refCount -= 1U;
        }
        if (entry->refCount == 0U && !entry->inIdleLru) {
            [self linkIoSurfaceIdleLocked:entry.get()];
        }
        [self collectEvictedIoSurfaceEntriesLocked:nowNs flushAll:false out:&toEvict];
    }
    os_unfair_lock_unlock(&_lock);

    entry.reset();
    [self finalizeEvictedIoSurfaceEntries:toEvict];
}

- (void)sweepIoSurfaceCache:(bool)flushAll {
    const uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    std::vector<std::shared_ptr<NNVIoSurfaceBoEntry>> toEvict;
    os_unfair_lock_lock(&_lock);
    [self collectEvictedIoSurfaceEntriesLocked:nowNs flushAll:flushAll out:&toEvict];
    os_unfair_lock_unlock(&_lock);
    [self finalizeEvictedIoSurfaceEntries:toEvict];
}

- (void)pollCompletedFencesLocked {
    if (!_cmoFree || !_semBo.cpuMapped || !_semBo.cpuAddr) return;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const uint64_t grGot = *reinterpret_cast<volatile uint64_t *>(_semBo.cpuAddr);
    const uint64_t ceGot = *reinterpret_cast<volatile uint64_t *>(_semBo.cpuAddr + 64ULL);
    nnv_atomic_max_u64(_completedGrFence, grGot);
    nnv_atomic_max_u64(_completedCeFence, ceGot);
}

- (void)advanceFenceRingsLocked {
    const uint64_t grDone = _completedGrFence.load(std::memory_order_acquire);
    while (_grRingTail != _grRingHead && _grFenceRing[_grRingTail & 255U] <= grDone) {
        _grRingTail++;
    }
    const uint64_t ceDone = _completedCeFence.load(std::memory_order_acquire);
    while (_ceRingTail != _ceRingHead && _ceFenceRing[_ceRingTail & 255U] <= ceDone) {
        _ceRingTail++;
    }
}

- (void)freeBoImmediateLocked:(NnvBoAlloc *)bo {
    if (!_hw || !bo || bo->handle == 0) return;
    const uint64_t freedBytes = bo->bytes;
    if (bo->cpuMapped && bo->cpuAddr != 0) {
        nnv_ffi_unmap_bo_cpu(_hw, bo->handle, bo->cpuAddr);
    }
    if (!bo->imported && bo->gpuVa != 0) {
        nnv_ffi_unmap_bo(_hw, bo->gpuVa, bo->bytes);
    }
    nnv_ffi_free_bo(_hw, bo->handle);
    if (freedBytes > 0ULL) {
        uint64_t cur = _allocatedBytes.load(std::memory_order_relaxed);
        while (cur > 0ULL && !_allocatedBytes.compare_exchange_weak(
            cur, (cur > freedBytes) ? (cur - freedBytes) : 0ULL, std::memory_order_relaxed)) {}
    }
    memset(bo, 0, sizeof(*bo));
}

- (void)reapRetiredLocked {
    if (!_hw) return;
    if (_retiredBos.empty() && _retiredTics.empty()) return;
    [self pollCompletedFencesLocked];
    const uint64_t grDone = _completedGrFence.load(std::memory_order_acquire);
    const uint64_t ceDone = _completedCeFence.load(std::memory_order_acquire);
    while (!_retiredBos.empty()) {
        const NnvRetiredBo &front = _retiredBos.front();
        if (front.flushEpoch > 0ULL && (_flushEpoch < front.flushEpoch || _lastDrainGrFence > grDone)) break;
        if (front.grFence > grDone || front.ceFence > ceDone) break;
        NnvBoAlloc rbo = front.bo;
        if (_retiredBoBytes >= rbo.bytes) _retiredBoBytes -= rbo.bytes;
        else _retiredBoBytes = 0ULL;
        _retiredBos.pop_front();
        [self freeBoImmediateLocked:&rbo];
    }
    while (!_retiredTics.empty()) {
        const NnvRetiredTic &front = _retiredTics.front();
        if (front.flushEpoch > 0ULL && (_flushEpoch < front.flushEpoch || _lastDrainGrFence > grDone)) break;
        if (front.grFence > grDone) break;
        uint32_t slot = front.slot;
        _retiredTics.pop_front();
        if (slot != 0U && slot < _ticPrimaryLimit) {
            if (_ticPoolBo.cpuMapped && _ticPoolBo.cpuAddr) {
                uint8_t *base = reinterpret_cast<uint8_t *>(_ticPoolBo.cpuAddr);
                memcpy(base + static_cast<size_t>(slot) * 32U, base, 32U);
                _ticPoolDirty = true;
                _ticWriteGen.fetch_add(1ULL, std::memory_order_release);
            }
            _ticFreeList.push_back(slot);
        }
    }
}

- (void)releaseBo:(NnvBoAlloc *)bo lastGrFence:(uint64_t)resGrFence lastCeFence:(uint64_t)resCeFence {
    if (!_hw || !bo || bo->handle == 0) return;
    [self reapRetiredLocked];
    [self pollCompletedFencesLocked];
    if (!bo->imported) {
        const uint64_t grDone = _completedGrFence.load(std::memory_order_acquire);
        const uint64_t ceDone = _completedCeFence.load(std::memory_order_acquire);
        if (_unflushedGrBatches == 0U && _pendingGrFence <= grDone && _pendingCeFence <= ceDone) {
            [self freeBoImmediateLocked:bo];
            return;
        }
        NnvRetiredBo item = {};
        item.bo = *bo;
        item.grFence = _pendingGrFence;
        item.ceFence = _pendingCeFence;
        item.flushEpoch = (_unflushedGrBatches > 0U) ? (_flushEpoch + 1ULL) : 0ULL;
        _retiredBoBytes += bo->bytes;
        _retiredBos.push_back(item);
        memset(bo, 0, sizeof(*bo));
        while ((_retiredBoBytes > _retiredBoByteLimit || _retiredBos.size() > _retiredBoCountLimit) && !_retiredBos.empty()) {
            const NnvRetiredBo &front = _retiredBos.front();
            if (front.flushEpoch > 0ULL && _flushEpoch < front.flushEpoch) break;
            const uint64_t wGr = std::max(front.grFence, front.flushEpoch > 0ULL ? _lastDrainGrFence : 0ULL);
            const uint64_t wCe = front.ceFence;
            os_unfair_lock_unlock(&_lock);
            bool ok = [self waitForPendingGr:wGr ce:wCe timeoutMs:500U];
            os_unfair_lock_lock(&_lock);
            [self reapRetiredLocked];
            if (!ok) break;
        }
        return;
    }
    // Imported BOs (IOSurface / bytesNoCopy / mmap): only wait if THIS resource's fence is still in flight.
    if (resGrFence > _completedGrFence.load(std::memory_order_acquire) ||
        resCeFence > _completedCeFence.load(std::memory_order_acquire)) {
        os_unfair_lock_unlock(&_lock);
        (void)[self waitForPendingGr:resGrFence ce:resCeFence timeoutMs:500U];
        os_unfair_lock_lock(&_lock);
    }
    if (bo->handle == 0) return;
    [self freeBoImmediateLocked:bo];
}

- (void)releaseBo:(NnvBoAlloc *)bo {
    if (!_hw || !bo || bo->handle == 0) return;
    [self releaseBo:bo lastGrFence:_pendingGrFence lastCeFence:_pendingCeFence];
}

- (void)syncBo:(const NnvBoAlloc *)bo flags:(uint32_t)flags {
    if (!_hw || !bo || bo->handle == 0) return;
    if (!bo->imported && !bo->cpuMapped && bo->cpuAddr == 0ULL) return;
    [self syncHandle:bo->handle flags:flags offset:0 length:bo->bytes];
}

- (void)syncHandle:(uint32_t)handle flags:(uint32_t)flags offset:(uint64_t)off length:(uint64_t)len {
    if (!_hw || handle == 0) return;
    if (!_cmoFree) {
        nnv_ffi_sync_bo(_hw, handle, flags, off, len);
        return;
    }
    if ((flags & NNV_SYNC_FLAG_CPU_ONLY) != 0U) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        return;
    }
    if ((flags & NNV_SYNC_FLAG_FOR_GPU) != 0U) {
        // CPU writes are snooped by GPU SYS_MEM_COHERENT reads; only stale GA10B L2 lines need
        // dropping, done once in flushPendingL2InvalLocked right before the next GPFIFO submit.
        // Avoid redundant SEQ_CST + store bouncing when already pending in this batch.
        if (!_l2InvalPending.load(std::memory_order_relaxed)) {
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            _l2InvalPending.store(true, std::memory_order_release);
        } else {
            __atomic_thread_fence(__ATOMIC_RELEASE);
        }
    }
    if ((flags & NNV_SYNC_FLAG_FOR_CPU) != 0U) {
        // GA10B L2 is write-back and Tegra234 coherency is one-way (GPU snoops CPU via SCF,
        // CPU cannot snoop GPU L2), so GPU->CPU visibility requires 1 coalesced L2 dirty write-back
        // per fence completion (0 dc civac, outside ioLock_, spin-polled ~5-10us).
        const uint64_t gr = _completedGrFence.load(std::memory_order_acquire);
        const uint64_t ce = _completedCeFence.load(std::memory_order_acquire);
        if (gr > _l2FlushedGr.load(std::memory_order_acquire) ||
            ce > _l2FlushedCe.load(std::memory_order_acquire)) {
            nnv_ffi_sync_bo(_hw, handle, NNV_SYNC_FLAG_FOR_CPU, off, len);
            uint64_t prev = _l2FlushedGr.load(std::memory_order_relaxed);
            while (gr > prev && !_l2FlushedGr.compare_exchange_weak(prev, gr, std::memory_order_acq_rel)) {}
            prev = _l2FlushedCe.load(std::memory_order_relaxed);
            while (ce > prev && !_l2FlushedCe.compare_exchange_weak(prev, ce, std::memory_order_acq_rel)) {}
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
}

- (void)flushPendingL2InvalLocked {
    if (_cmoFree && _l2InvalPending.exchange(false, std::memory_order_acq_rel) && _semBo.handle != 0) {
        nnv_ffi_sync_bo(_hw, _semBo.handle, NNV_SYNC_FLAG_FOR_GPU, 0, 64U);
    }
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
    if (!_semBo.cpuMapped || !_semBo.cpuAddr) return _completedGrFence.load(std::memory_order_acquire);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    auto *p = reinterpret_cast<volatile uint64_t *>(_semBo.cpuAddr);
    return *p;
}

- (bool)waitForFenceForGr:(bool)useGr value:(uint64_t)semVal timeoutMs:(uint32_t)timeoutMs {
    if (semVal == 0ULL || !_semBo.cpuMapped || !_semBo.cpuAddr) return true;
    const uint32_t effTimeoutMs = std::max<uint32_t>(timeoutMs, _defaultWaitTimeoutMs);
    std::atomic<uint64_t> &doneAtom = useGr ? _completedGrFence : _completedCeFence;
    if (doneAtom.load(std::memory_order_acquire) >= semVal) return true;
    const uint64_t semOff = useGr ? 0ULL : 64ULL;
    auto *semPtr = reinterpret_cast<volatile uint64_t *>(_semBo.cpuAddr + semOff);
    // With timebase-user=1, CLOCK_UPTIME_RAW is ~35ns (0 traps): spin up to _spinUs (default 50us)
    // so short GPU ops (e.g. 1MiB compute/blit) finish with 0 WAIT_SEM syscalls, while longer ops
    // immediately sleep on GA10B hardware nonstall IRQ with 0% CPU burn.
    const uint64_t spinBudgetNs = static_cast<uint64_t>(_spinUs) * 1000ULL;
    uint64_t spinDeadlineNs = 0ULL;
    uint64_t deadlineNs = 0ULL;
    uint64_t gotSem = 0ULL;
    bool ok = false;
    for (int y = 0; y < 16; ++y) __asm__ volatile("yield" ::: "memory");
    for (uint32_t poll = 0U; ; ++poll) {
        if (!_cmoFree) {
            nnv_ffi_sync_bo(_hw, _semBo.handle, NNV_SYNC_FLAG_FOR_CPU | NNV_SYNC_FLAG_CPU_ONLY, semOff, 64U);
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        gotSem = *semPtr;
        if (gotSem >= semVal) {
            uint64_t prev = doneAtom.load(std::memory_order_relaxed);
            while (gotSem > prev && !doneAtom.compare_exchange_weak(prev, gotSem, std::memory_order_release)) {}
            ok = true;
            break;
        }
        if (spinBudgetNs > 0ULL) {
            if (poll < 8U) {
                for (int y = 0; y < 16; ++y) __asm__ volatile("yield" ::: "memory");
                continue;
            }
            if (spinDeadlineNs == 0ULL) {
                const uint64_t tNow = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                spinDeadlineNs = tNow + spinBudgetNs;
                deadlineNs = tNow + static_cast<uint64_t>(effTimeoutMs) * 1000000ULL;
            }
            if ((poll & 7U) != 0U || clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < spinDeadlineNs) {
                for (int y = 0; y < 16; ++y) __asm__ volatile("yield" ::: "memory");
                continue;
            }
        }
        // Prefer GA10B nonstall-IRQ kernel sleep (0 CPU burn, 0 usleep polling).
        if (!_irqWaitDisabled.load(std::memory_order_acquire)) {
            uint64_t remNs = static_cast<uint64_t>(effTimeoutMs) * 1000000ULL;
            if (deadlineNs != 0ULL) {
                const uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                if (nowNs >= deadlineNs) break;
                remNs = deadlineNs - nowNs;
            }
            const int32_t wrc = nnv_ffi_wait_sem(_hw, _semBo.handle, semOff, semVal, remNs);
            if (wrc == 0) {
                if (!_cmoFree) {
                    nnv_ffi_sync_bo(_hw, _semBo.handle, NNV_SYNC_FLAG_FOR_CPU | NNV_SYNC_FLAG_CPU_ONLY, semOff, 64U);
                }
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                const uint64_t curVal = *semPtr;
                gotSem = (curVal >= semVal) ? curVal : semVal;
                uint64_t prev = doneAtom.load(std::memory_order_relaxed);
                while (gotSem > prev && !doneAtom.compare_exchange_weak(prev, gotSem, std::memory_order_release)) {}
                ok = true;
                break;
            }
            if (wrc == -5) { // NNV_ERR_TIMEOUT
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                gotSem = *semPtr;
                break;
            }
            if (wrc == -4) { // NNV_ERR_BUSY (signal interrupted): retry with remaining budget
                if (deadlineNs == 0ULL) {
                    deadlineNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + remNs;
                }
                continue;
            }
            // NNV_ERR_UNSUPPORTED (-8) or unexpected error: fall back cleanly to polling.
            _irqWaitDisabled.store(true, std::memory_order_release);
        }
        if (poll < 32U) {
            for (int y = 0; y < 32; ++y) __asm__ volatile("yield" ::: "memory");
            continue;
        }
        const uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (deadlineNs == 0ULL) {
            deadlineNs = nowNs + static_cast<uint64_t>(effTimeoutMs) * 1000000ULL;
        } else if (nowNs >= deadlineNs) {
            break;
        }
        if (poll < 96U) {
            usleep(15);
        } else {
            usleep(100);
        }
    }
    if (!ok) {
        char opSnap[192] = {};
        if (useGr) {
            os_unfair_lock_lock(&_lock);
            memcpy(opSnap, _lastGrOp, sizeof(opSnap));
            os_unfair_lock_unlock(&_lock);
        }
        if (useGr && opSnap[0] != '\0') {
            nnv_klog("sem TIMEOUT want=%llu got=%llu useGr=1 op=%s",
                     (unsigned long long)semVal, (unsigned long long)gotSem, opSnap);
        } else {
            nnv_klog("sem TIMEOUT want=%llu got=%llu useGr=%d",
                     (unsigned long long)semVal, (unsigned long long)gotSem, useGr ? 1 : 0);
        }
    }
    return ok;
}

- (bool)waitForPendingGr:(uint64_t)grSem ce:(uint64_t)ceSem timeoutMs:(uint32_t)timeoutMs {
    bool ok = true;
    if (grSem > 0ULL && _completedGrFence.load(std::memory_order_acquire) < grSem) {
        if (![self waitForFenceForGr:true value:grSem timeoutMs:timeoutMs]) ok = false;
        os_unfair_lock_lock(&_lock);
        [self advanceFenceRingsLocked];
        os_unfair_lock_unlock(&_lock);
    }
    if (ceSem > 0ULL && _completedCeFence.load(std::memory_order_acquire) < ceSem) {
        if (![self waitForFenceForGr:false value:ceSem timeoutMs:timeoutMs]) ok = false;
        os_unfair_lock_lock(&_lock);
        [self advanceFenceRingsLocked];
        os_unfair_lock_unlock(&_lock);
    }
    return ok;
}

- (void)waitAllPendingTimeoutMs:(uint32_t)timeoutMs {
    os_unfair_lock_lock(&_lock);
    [self pollCompletedFencesLocked];
    uint64_t gr = _pendingGrFence;
    uint64_t ce = _pendingCeFence;
    os_unfair_lock_unlock(&_lock);
    (void)[self waitForPendingGr:gr ce:ce timeoutMs:timeoutMs];
}

- (bool)reservePbLocked:(uint32_t)totalWords outOff:(uint64_t *)outOff outAligned:(uint64_t *)outAligned {
    if (!_pbBo.cpuMapped || !_pbBo.cpuAddr || totalWords == 0U) return false;
    const uint64_t bytes = static_cast<uint64_t>(totalWords) * 4ULL;
    const uint64_t aligned = nnv_align_up(bytes, 256ULL);
    const uint64_t limit = (_pbBo.bytes > kNnvRingGuardBytes) ? (_pbBo.bytes - kNnvRingGuardBytes) : _pbBo.bytes;
    const uint64_t half = (limit / 2ULL) & ~255ULL;
    if (aligned > limit) return false;
    while (true) {
        if (half == 0ULL || aligned > half) {
            [self pollCompletedFencesLocked];
            const uint64_t gr = _pendingGrFence;
            const uint64_t ce = _pendingCeFence;
            if (gr > _completedGrFence.load(std::memory_order_acquire) ||
                ce > _completedCeFence.load(std::memory_order_acquire)) {
                os_unfair_lock_unlock(&_lock);
                bool wOk = [self waitForPendingGr:gr ce:ce timeoutMs:500U];
                os_unfair_lock_lock(&_lock);
                if (!wOk) { _pbCursor = 0ULL; break; }
                continue;
            }
            _pbCursor = 0ULL;
            break;
        }
        if (_pbCursor < half && _pbCursor + aligned > half) {
            // Crossing Half 0 -> Half 1: wait only for Half 1 fences (Half 0 keeps running).
            [self pollCompletedFencesLocked];
            const uint64_t gr = _pbHalf1GrFence;
            const uint64_t ce = _pbHalf1CeFence;
            if (gr > _completedGrFence.load(std::memory_order_acquire) ||
                ce > _completedCeFence.load(std::memory_order_acquire)) {
                os_unfair_lock_unlock(&_lock);
                bool wOk = [self waitForPendingGr:gr ce:ce timeoutMs:500U];
                os_unfair_lock_lock(&_lock);
                if (!wOk) { _pbCursor = half; break; }
                continue;
            }
            _pbCursor = half;
            break;
        }
        if (_pbCursor + aligned > limit) {
            // Wrapping Half 1 -> Half 0: wait only for Half 0 fences (Half 1 keeps running).
            [self pollCompletedFencesLocked];
            const uint64_t gr = _pbHalf0GrFence;
            const uint64_t ce = _pbHalf0CeFence;
            if (gr > _completedGrFence.load(std::memory_order_acquire) ||
                ce > _completedCeFence.load(std::memory_order_acquire)) {
                os_unfair_lock_unlock(&_lock);
                bool wOk = [self waitForPendingGr:gr ce:ce timeoutMs:500U];
                os_unfair_lock_lock(&_lock);
                if (!wOk) { _pbCursor = 0ULL; break; }
                continue;
            }
            _pbCursor = 0ULL;
            break;
        }
        break;
    }
    const uint64_t off = _pbCursor;
    _pbCursor += aligned;
    if (outOff) *outOff = off;
    if (outAligned) *outAligned = aligned;
    return true;
}

- (void)writePbAtOffLocked:(uint64_t)off
                   aligned:(uint64_t)aligned
                  acqWords:(const uint32_t *)acqWords
                  acqCount:(uint32_t)acqCount
            prependL2Inval:(bool)prependL2Inval
                     words:(const uint32_t *)words
                     count:(uint32_t)count
                 tailWords:(const uint32_t *)tailWords
                 tailCount:(uint32_t)tailCount
                     outVa:(uint64_t *)outVa
                  outCount:(uint32_t *)outCount {
    uint8_t *dst = reinterpret_cast<uint8_t *>(_pbBo.cpuAddr) + off;
    uint32_t totalWords = 0U;
    if (acqWords && acqCount > 0U) {
        memcpy(dst, acqWords, static_cast<size_t>(acqCount) * 4U);
        dst += static_cast<size_t>(acqCount) * 4U;
        totalWords += acqCount;
    }
    if (prependL2Inval) {
        // NVC76F_MEM_OP_A..D (subch 0, mthd 0x0028, count 4): OPERATION_L2_SYSMEM_INVALIDATE (0x0e << 27).
        const uint32_t invalWords[5] = {
            (1U << 29) | (4U << 16) | (0U << 13) | (0x0028U >> 2),
            0U, 0U, 0U, (0x0eU << 27),
        };
        memcpy(dst, invalWords, sizeof(invalWords));
        dst += sizeof(invalWords);
        totalWords += 5U;
    }
    if (words && count > 0U) {
        memcpy(dst, words, static_cast<size_t>(count) * 4U);
        dst += static_cast<size_t>(count) * 4U;
        totalWords += count;
    }
    if (tailWords && tailCount > 0U) {
        memcpy(dst, tailWords, static_cast<size_t>(tailCount) * 4U);
        totalWords += tailCount;
    }
    __asm__ volatile("dsb sy" ::: "memory");
    [self syncHandle:_pbBo.handle flags:(NNV_SYNC_FLAG_FOR_GPU | NNV_SYNC_FLAG_CPU_ONLY) offset:off length:aligned];
    if (outVa) *outVa = _pbBo.gpuVa + off;
    if (outCount) *outCount = totalWords;
}

- (void)stampPbHalfFencesLocked:(uint64_t)off aligned:(uint64_t)aligned useGr:(bool)useGr semVal:(uint64_t)semVal {
    if (semVal == 0ULL) return;
    const uint64_t limit = (_pbBo.bytes > kNnvRingGuardBytes) ? (_pbBo.bytes - kNnvRingGuardBytes) : _pbBo.bytes;
    const uint64_t half = (limit / 2ULL) & ~255ULL;
    if (off < half) {
        if (useGr) { if (semVal > _pbHalf0GrFence) _pbHalf0GrFence = semVal; }
        else       { if (semVal > _pbHalf0CeFence) _pbHalf0CeFence = semVal; }
    }
    if (off + aligned > half) {
        if (useGr) { if (semVal > _pbHalf1GrFence) _pbHalf1GrFence = semVal; }
        else       { if (semVal > _pbHalf1CeFence) _pbHalf1CeFence = semVal; }
    }
}

- (void)syncDirtyUploadAndPoolsLocked {
    if (_uploadBo.handle != 0 && (_uploadDirtyHas || _uploadWrapHas)) {
        __asm__ volatile("dsb sy" ::: "memory");
        if (_uploadWrapHas && _uploadWrapHi > _uploadWrapLo) {
            uint64_t lo = _uploadWrapLo & ~63ULL;
            uint64_t hi = nnv_align_up(_uploadWrapHi, 64ULL);
            if (hi > _uploadBo.bytes) hi = _uploadBo.bytes;
            [self syncHandle:_uploadBo.handle flags:(NNV_SYNC_FLAG_FOR_GPU | NNV_SYNC_FLAG_CPU_ONLY) offset:lo length:(hi - lo)];
        }
        if (_uploadDirtyHas && _uploadDirtyHi > _uploadDirtyLo) {
            uint64_t lo = _uploadDirtyLo & ~63ULL;
            uint64_t hi = nnv_align_up(_uploadDirtyHi, 64ULL);
            if (hi > _uploadBo.bytes) hi = _uploadBo.bytes;
            [self syncHandle:_uploadBo.handle flags:(NNV_SYNC_FLAG_FOR_GPU | NNV_SYNC_FLAG_CPU_ONLY) offset:lo length:(hi - lo)];
        }
        _uploadDirtyHas = false;
        _uploadWrapHas = false;
    }
    if (_ticPoolDirty && _ticPoolBo.handle != 0) {
        __asm__ volatile("dsb sy" ::: "memory");
        [self syncHandle:_ticPoolBo.handle flags:NNV_SYNC_FLAG_FOR_GPU offset:0 length:_ticPoolBo.bytes];
        _ticPoolDirty = false;
    }
    if (_tscPoolDirty && _tscPoolBo.handle != 0) {
        __asm__ volatile("dsb sy" ::: "memory");
        [self syncHandle:_tscPoolBo.handle flags:NNV_SYNC_FLAG_FOR_GPU offset:0 length:_tscPoolBo.bytes];
        _tscPoolDirty = false;
    }
}

- (uint64_t)uploadHalfRemaining {
    os_unfair_lock_lock(&_lock);
    uint64_t rem = 0ULL;
    if (_uploadBo.bytes > 0ULL) {
        const uint64_t limit = (_uploadBo.bytes > kNnvRingGuardBytes) ? (_uploadBo.bytes - kNnvRingGuardBytes) : _uploadBo.bytes;
        const uint64_t half = (limit / 2ULL) & ~255ULL;
        if (_uploadCursor < half) {
            rem = half - _uploadCursor;
        } else if (_uploadCursor < limit) {
            rem = limit - _uploadCursor;
        }
    }
    os_unfair_lock_unlock(&_lock);
    return rem;
}

- (bool)allocUploadLocked:(uint64_t)bytes align:(uint64_t)align outVa:(uint64_t *)outVa outCpu:(void **)outCpu outHalfMask:(uint32_t *)outHalfMask {
    if (!_uploadBo.cpuMapped || !_uploadBo.cpuAddr || bytes == 0) return false;
    const uint64_t a = std::max<uint64_t>(16ULL, align);
    const uint64_t sz = nnv_align_up(bytes, 16ULL);
    const uint64_t limit = (_uploadBo.bytes > kNnvRingGuardBytes) ? (_uploadBo.bytes - kNnvRingGuardBytes) : _uploadBo.bytes;
    const uint64_t half = (limit / 2ULL) & ~255ULL;
    if (sz > limit) return false;
    uint64_t cur = 0ULL;
    bool wrapped = false;
    while (true) {
        cur = nnv_align_up(_uploadCursor, a);
        if (half == 0ULL || sz > half) {
            [self pollCompletedFencesLocked];
            const uint64_t gr = _pendingGrFence;
            const uint64_t ce = _pendingCeFence;
            if (gr > _completedGrFence.load(std::memory_order_acquire) ||
                ce > _completedCeFence.load(std::memory_order_acquire)) {
                os_unfair_lock_unlock(&_lock);
                bool wOk = [self waitForPendingGr:gr ce:ce timeoutMs:500U];
                os_unfair_lock_lock(&_lock);
                if (!wOk) { cur = 0ULL; wrapped = true; break; }
                continue;
            }
            cur = 0ULL;
            wrapped = true;
            break;
        }
        if (_uploadCursor < half && cur + sz > half) {
            // Crossing Half 0 -> Half 1: wait for any concurrent unflushed CB holding Half 1 refs first.
            if (_uploadHalfRefs[1] > 0U) {
                uint32_t spins = 0U;
                while (_uploadHalfRefs[1] > 0U && spins++ < 2000U) {
                    os_unfair_lock_unlock(&_lock);
                    usleep(50);
                    os_unfair_lock_lock(&_lock);
                }
            }
            // Snapshot Half 0 fence and wait only for Half 1.
            if (_pendingGrFence > _uploadHalf0GrFence) _uploadHalf0GrFence = _pendingGrFence;
            if (_pendingCeFence > _uploadHalf0CeFence) _uploadHalf0CeFence = _pendingCeFence;
            [self pollCompletedFencesLocked];
            const uint64_t gr = _uploadHalf1GrFence;
            const uint64_t ce = _uploadHalf1CeFence;
            if (gr > _completedGrFence.load(std::memory_order_acquire) ||
                ce > _completedCeFence.load(std::memory_order_acquire)) {
                os_unfair_lock_unlock(&_lock);
                bool wOk = [self waitForPendingGr:gr ce:ce timeoutMs:500U];
                os_unfair_lock_lock(&_lock);
                if (!wOk) { cur = nnv_align_up(half, a); break; }
                continue;
            }
            cur = nnv_align_up(half, a);
            if (cur + sz <= limit) break;
        }
        if (cur + sz > limit) {
            // Wrapping Half 1 -> Half 0: wait for any concurrent unflushed CB holding Half 0 refs first.
            if (_uploadHalfRefs[0] > 0U) {
                uint32_t spins = 0U;
                while (_uploadHalfRefs[0] > 0U && spins++ < 2000U) {
                    os_unfair_lock_unlock(&_lock);
                    usleep(50);
                    os_unfair_lock_lock(&_lock);
                }
            }
            // Snapshot Half 1 fence and wait only for Half 0.
            if (_pendingGrFence > _uploadHalf1GrFence) _uploadHalf1GrFence = _pendingGrFence;
            if (_pendingCeFence > _uploadHalf1CeFence) _uploadHalf1CeFence = _pendingCeFence;
            [self pollCompletedFencesLocked];
            const uint64_t gr = _uploadHalf0GrFence;
            const uint64_t ce = _uploadHalf0CeFence;
            if (gr > _completedGrFence.load(std::memory_order_acquire) ||
                ce > _completedCeFence.load(std::memory_order_acquire)) {
                os_unfair_lock_unlock(&_lock);
                bool wOk = [self waitForPendingGr:gr ce:ce timeoutMs:500U];
                os_unfair_lock_lock(&_lock);
                if (!wOk) { cur = 0ULL; wrapped = true; break; }
                continue;
            }
            cur = 0ULL;
            wrapped = true;
            break;
        }
        break;
    }
    _uploadCursor = cur + sz;
    if (wrapped && _uploadDirtyHas) {
        if (_uploadWrapHas) {
            _uploadWrapLo = 0ULL;
            _uploadWrapHi = limit;
        } else {
            _uploadWrapHas = true;
            _uploadWrapLo = _uploadDirtyLo;
            _uploadWrapHi = _uploadDirtyHi;
        }
        _uploadDirtyLo = cur;
        _uploadDirtyHi = cur + sz;
    } else if (!_uploadDirtyHas) {
        _uploadDirtyHas = true;
        _uploadDirtyLo = cur;
        _uploadDirtyHi = cur + sz;
    } else {
        if (cur < _uploadDirtyLo) _uploadDirtyLo = cur;
        if (cur + sz > _uploadDirtyHi) _uploadDirtyHi = cur + sz;
    }
    if (outHalfMask) {
        uint32_t m = 0U;
        if (cur < half) m |= 1U;
        if (cur + sz > half) m |= 2U;
        *outHalfMask = m;
    }
    if (outVa) *outVa = _uploadBo.gpuVa + cur;
    if (outCpu) *outCpu = reinterpret_cast<uint8_t *>(_uploadBo.cpuAddr) + cur;
    return true;
}

- (bool)allocUploadLocked:(uint64_t)bytes align:(uint64_t)align outVa:(uint64_t *)outVa outCpu:(void **)outCpu {
    return [self allocUploadLocked:bytes align:align outVa:outVa outCpu:outCpu outHalfMask:nullptr];
}

- (uint32_t)ensureSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytes:(uint32_t)crsBytes {
    os_unfair_lock_lock(&_lock);
    if (slmBytesPerLane == 0U && crsBytes == 0U && _slmBo.gpuVa == 0ULL) {
        os_unfair_lock_unlock(&_lock);
        return 0U;
    }
    uint64_t perWarp = static_cast<uint64_t>(slmBytesPerLane) * 32ULL + static_cast<uint64_t>(crsBytes);
    if (perWarp < 0x1000ULL) perWarp = 0x1000ULL;
    perWarp = nnv_align_up(perWarp, 0x200ULL);
    if (_slmBo.gpuVa != 0 && perWarp <= _slmBytesPerWarp) {
        uint32_t cur = _slmBytesPerWarp;
        os_unfair_lock_unlock(&_lock);
        return cur;
    }
    // Ampere/Blackwell: mp_per_tpc == 2 -> 96 warps/TPC on GA10B/GB10B-120, 128 warps/TPC on GB10B.
    const uint64_t warpsPerTpc = (_caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B) ? 128ULL : 96ULL;
    const uint64_t tpcCount = (_caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B ||
                               _caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B_120) ? 10ULL : 8ULL;
    uint64_t perTpc = nnv_align_up(perWarp * warpsPerTpc, 0x8000ULL);
    uint64_t total = nnv_align_up(perTpc * tpcCount, 0x20000ULL);
    if (total > _slmBo.bytes) {
        NnvBoAlloc grown = {};
        if ([self allocAndMapBo:total flags:kNnvMemCoherent needCpu:false out:&grown]) {
            [self releaseBo:&_slmBo lastGrFence:_pendingGrFence lastCeFence:_pendingCeFence];
            _slmBo = grown;
            _slmBytesPerWarp = static_cast<uint32_t>(perWarp);
            _slmBytesPerTpc = static_cast<uint32_t>(perTpc);
        }
    } else if (_slmBo.gpuVa != 0) {
        _slmBytesPerWarp = static_cast<uint32_t>(perWarp);
        _slmBytesPerTpc = static_cast<uint32_t>(perTpc);
    }
    uint32_t ret = _slmBo.gpuVa ? _slmBytesPerWarp : 0U;
    os_unfair_lock_unlock(&_lock);
    return ret;
}

static inline bool nnv_persistent_gr_state_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_PERSISTENT_GR_STATE");
        if (e && e[0] == '0') return false;
        const char *noCache = getenv("NNV_NO_STATE_CACHE");
        if (noCache && noCache[0] == '1') return false;
        return true;
    }();
    return sEnabled;
}

static constexpr uint32_t kNnvRtFlagActive = 1U << 1;

- (void)seedBatchGrState:(NnvGrStateCache *)outState {
    if (!outState) return;
    *outState = {};
    if (!nnv_persistent_gr_state_enabled()) return;
    pthread_mutex_lock(&_grSubmitLock);
    const NnvGrStateCache &ch = _grChannelState;
    if (ch.initialized != 0U) {
        outState->initialized = 1U;
        outState->class_3d = ch.class_3d;
        outState->tic_pool_va = ch.tic_pool_va;
        outState->tsc_pool_va = ch.tsc_pool_va;
        outState->tic_max_index = ch.tic_max_index;
        outState->tsc_max_index = ch.tsc_max_index;
        outState->tic_gen = 0ULL;
        outState->tsc_gen = 0ULL;
        outState->zero_va = ch.zero_va;
        // Always re-emit SLM once per batch (6 dwords) so concurrent _slmBo growth or
        // cross-CB compute SLM changes can never leave stale 3D SLM registers.
        outState->slm_va = 0ULL;
        outState->slm_total_bytes = 0ULL;
        outState->slm_bytes_per_warp = 0U;
        if (_grEverUsedCompute && ch.compute_initialized != 0U) {
            outState->compute_since_3d = 1U;
        } else if (_grEverUsedCompute) {
            outState->compute_since_3d = ch.compute_since_3d;
        }
        // Only carry immutable channel-lifetime init state (class_3d, pools, zero_va)
        // across command buffers; unconditionally force batch-first-draw re-sync of all
        // mutable per-pass state (all 8 RTs, ZT, DS, depth bias, blend, all 32 streams,
        // all 16 attribs) so concurrent CB encoding can never observe stale cross-CB state.
        outState->single_ct_write_disabled = 0U;
        outState->blend_per_target = ch.blend_per_target;
        outState->blend_per_target_valid = 0U;
        for (uint32_t i = 0U; i < 8U; ++i) {
            outState->rts[i].flags = kNnvRtFlagActive;
        }
        outState->zt_select_valid = 0U;
        outState->zt_valid = 0U;
        outState->ds.valid = 1U;
        outState->ds.depth_test_enable = 1U;
        outState->ds.depth_write_enable = 1U;
        outState->ds.stencil_test_enable = 1U;
        outState->ds.two_sided_stencil = 1U;
        outState->ds.depth_compare_func = 0xFFFFFFFFU;
        outState->depth_bias_valid = 1U;
        outState->depth_bias[0] = 0xFFFFFFFFU;
        outState->depth_bias[1] = 0xFFFFFFFFU;
        outState->depth_bias[2] = 0xFFFFFFFFU;
        outState->stream_active_mask = 0xFFFFFFFFU;
        for (uint32_t i = 0U; i < 32U; ++i) {
            outState->streams[i].va = UINT64_MAX;
        }
        outState->attrib_active_mask = 0xFFFFU;
        for (uint32_t loc = 0U; loc < 16U; ++loc) {
            outState->attribs[loc] = 0xFFFFFFFFU;
        }
    }
    if (ch.compute_initialized != 0U) {
        outState->compute_initialized = 1U;
        outState->class_compute = ch.class_compute;
        outState->compute_tic_pool_va = ch.compute_tic_pool_va;
        outState->compute_tsc_pool_va = ch.compute_tsc_pool_va;
        outState->compute_tic_max_index = ch.compute_tic_max_index;
        outState->compute_tsc_max_index = ch.compute_tsc_max_index;
        outState->compute_tic_gen = 0ULL;
        outState->compute_tsc_gen = 0ULL;
        outState->compute_slm_va = 0ULL;
        outState->compute_slm_bytes_per_tpc = 0U;
        outState->threed_since_compute = ch.threed_since_compute;
    }
    pthread_mutex_unlock(&_grSubmitLock);
}

- (bool)submitGrBatchWords:(const uint32_t *)words
                     count:(uint32_t)count
            uploadHalfMask:(uint32_t)uploadHalfMask
             batchEndState:(const NnvGrStateCache *)batchEndState
                 outSemVal:(uint64_t *)outSemVal {
    if (outSemVal) *outSemVal = 0ULL;
    if (!words || count == 0U) return false;
    pthread_mutex_lock(&_grSubmitLock);
    os_unfair_lock_lock(&_lock);
    if (!_hw || !_hasGrCh || !_semBo.gpuVa) {
        _grChannelState = {};
        _grEverActiveRtMask = 0U;
        _grEverActiveStreamMask = 0U;
        _grEverActiveAttribMask = 0U;
        _grEverUsedZtDs = false;
        _grEverUsedCompute = false;
        os_unfair_lock_unlock(&_lock);
        pthread_mutex_unlock(&_grSubmitLock);
        return false;
    }
    [self pollCompletedFencesLocked];
    [self reapRetiredLocked];
    [self advanceFenceRingsLocked];
    while ((_grRingHead - _grRingTail) >= 192U) {
        const uint64_t waitFence = _grFenceRing[(_grRingTail + 63U) & 255U];
        os_unfair_lock_unlock(&_lock);
        bool wOk = [self waitForFenceForGr:true value:waitFence timeoutMs:500U];
        os_unfair_lock_lock(&_lock);
        [self pollCompletedFencesLocked];
        [self advanceFenceRingsLocked];
        if (!wOk) break;
    }
    if (!_gpuSync) {
        const uint64_t cePend = _pendingCeFence;
        if (cePend > _completedCeFence.load(std::memory_order_acquire)) {
            os_unfair_lock_unlock(&_lock);
            (void)[self waitForFenceForGr:false value:cePend timeoutMs:500U];
            os_unfair_lock_lock(&_lock);
            [self pollCompletedFencesLocked];
            [self advanceFenceRingsLocked];
        }
    }
    const uint32_t reserveWords = count + 6U + 5U + 24U;
    uint64_t pbOff = 0ULL, pbAligned = 0ULL;
    if (![self reservePbLocked:reserveWords outOff:&pbOff outAligned:&pbAligned]) {
        os_unfair_lock_unlock(&_lock);
        pthread_mutex_unlock(&_grSubmitLock);
        return false;
    }
    // No _lock drops past this point: GR fence allocation is strictly monotonic with GPFIFO submit.
    [self pollCompletedFencesLocked];
    uint32_t acqBuf[8] = {};
    uint32_t acqCount = 0U;
    if (_gpuSync) {
        const uint64_t cePend = _pendingCeFence;
        if (cePend > _completedCeFence.load(std::memory_order_acquire)) {
            if (nnv_ffi_encode_gpfifo_sem_acq_geq_64(_semBo.gpuVa + 64ULL, cePend, acqBuf, 8U, &acqCount) != 0) {
                acqCount = 0U;
            }
        }
    }
    const bool doInbandInval = _inbandL2 && _l2InvalPending.exchange(false, std::memory_order_acq_rel);
    const uint64_t semVal = _nextGrFence++;
    const uint64_t semVa = _semBo.gpuVa;
    const uint32_t cls3d = _caps.class_3d ? _caps.class_3d : kNnvClass3d;
    uint32_t tailBuf[32] = {};
    uint32_t tailCount = 0U;
    if (nnv_ffi_encode_gr_sem64_notify(cls3d, semVa, semVal, tailBuf, 32U, &tailCount) != 0 ||
        tailCount == 0U || tailCount > 24U) {
        if (_nextGrFence == semVal + 1ULL) _nextGrFence = semVal;
        if (doInbandInval) _l2InvalPending.store(true, std::memory_order_release);
        os_unfair_lock_unlock(&_lock);
        pthread_mutex_unlock(&_grSubmitLock);
        return false;
    }
    uint64_t pbVa = 0ULL;
    uint32_t pbWordCount = 0U;
    [self writePbAtOffLocked:pbOff aligned:pbAligned
                    acqWords:acqBuf acqCount:acqCount
              prependL2Inval:doInbandInval
                       words:words count:count
                   tailWords:tailBuf tailCount:tailCount
                       outVa:&pbVa outCount:&pbWordCount];
    [self syncDirtyUploadAndPoolsLocked];
    if (!_inbandL2) {
        [self flushPendingL2InvalLocked];
    }
    NnvGpfifoEntry entry = {};
    nnv_ffi_encode_gpfifo_entry(pbVa, pbWordCount, 0, &entry);
    uint32_t gpPut = 0U;
    int32_t rc = nnv_ffi_submit_gpfifo(_hw, _grCh.channel_handle, &entry, 1U, semVal, &gpPut);
    if (rc != 0) {
        if (_nextGrFence == semVal + 1ULL) _nextGrFence = semVal;
        _grChannelState = {};
        _grEverActiveRtMask = 0U;
        _grEverActiveStreamMask = 0U;
        _grEverActiveAttribMask = 0U;
        _grEverUsedZtDs = false;
        _grEverUsedCompute = false;
        nnv_klog("submit_gpfifo FAIL rc=%d useGr=1 count=%u", rc, count);
        os_unfair_lock_unlock(&_lock);
        pthread_mutex_unlock(&_grSubmitLock);
        return false;
    }
    if (batchEndState && nnv_persistent_gr_state_enabled()) {
        const bool prev3dInit = (_grChannelState.initialized != 0U);
        const uint32_t prevClass3d = _grChannelState.class_3d;
        const uint64_t prev3dTicVa = _grChannelState.tic_pool_va;
        const uint64_t prev3dTscVa = _grChannelState.tsc_pool_va;
        const uint32_t prev3dTicMax = _grChannelState.tic_max_index;
        const uint32_t prev3dTscMax = _grChannelState.tsc_max_index;
        const uint64_t prevZeroVa = _grChannelState.zero_va;
        const bool prevCompInit = (_grChannelState.compute_initialized != 0U);
        const uint32_t prevClassComp = _grChannelState.class_compute;
        const uint64_t prevCompTicVa = _grChannelState.compute_tic_pool_va;
        const uint64_t prevCompTscVa = _grChannelState.compute_tsc_pool_va;
        const uint32_t prevCompTicMax = _grChannelState.compute_tic_max_index;
        const uint32_t prevCompTscMax = _grChannelState.compute_tsc_max_index;
        _grChannelState = *batchEndState;
        if (_grChannelState.slm_va != _slmBo.gpuVa) {
            _grChannelState.slm_va = 0ULL;
            _grChannelState.slm_total_bytes = 0ULL;
            _grChannelState.slm_bytes_per_warp = 0U;
        }
        if (_grChannelState.compute_slm_va != _slmBo.gpuVa) {
            _grChannelState.compute_slm_va = 0ULL;
            _grChannelState.compute_slm_bytes_per_tpc = 0U;
        }
        if (prev3dInit && _grChannelState.initialized == 0U) {
            _grChannelState.initialized = 1U;
            _grChannelState.class_3d = prevClass3d;
            _grChannelState.tic_pool_va = prev3dTicVa;
            _grChannelState.tsc_pool_va = prev3dTscVa;
            _grChannelState.tic_max_index = prev3dTicMax;
            _grChannelState.tsc_max_index = prev3dTscMax;
            _grChannelState.zero_va = prevZeroVa;
        }
        if (prevCompInit && _grChannelState.compute_initialized == 0U) {
            _grChannelState.compute_initialized = 1U;
            _grChannelState.class_compute = prevClassComp;
            _grChannelState.compute_tic_pool_va = prevCompTicVa;
            _grChannelState.compute_tsc_pool_va = prevCompTscVa;
            _grChannelState.compute_tic_max_index = prevCompTicMax;
            _grChannelState.compute_tsc_max_index = prevCompTscMax;
        }
        for (uint32_t i = 0U; i < 8U; ++i) {
            if ((batchEndState->rts[i].flags & kNnvRtFlagActive) != 0U) {
                _grEverActiveRtMask |= (1U << i);
            }
        }
        _grEverActiveStreamMask |= batchEndState->stream_active_mask;
        _grEverActiveAttribMask |= batchEndState->attrib_active_mask;
        if (batchEndState->zt_valid != 0U || batchEndState->zt_select != 0U ||
            batchEndState->ds.depth_test_enable != 0U || batchEndState->ds.depth_write_enable != 0U ||
            batchEndState->ds.stencil_test_enable != 0U || batchEndState->ds.two_sided_stencil != 0U) {
            _grEverUsedZtDs = true;
        }
        if (batchEndState->compute_initialized != 0U || batchEndState->compute_since_3d != 0U) {
            _grEverUsedCompute = true;
        }
    } else {
        _grChannelState = {};
        _grEverActiveRtMask = 0U;
        _grEverActiveStreamMask = 0U;
        _grEverActiveAttribMask = 0U;
        _grEverUsedZtDs = false;
        _grEverUsedCompute = false;
    }
    const uint64_t submits = ++_submitCount;
    if (semVal > _pendingGrFence) _pendingGrFence = semVal;
    _grFenceRing[_grRingHead & 255U] = semVal;
    _grRingHead++;
    [self stampPbHalfFencesLocked:pbOff aligned:pbAligned useGr:true semVal:semVal];
    if (uploadHalfMask & 1U) {
        if (semVal > _uploadHalf0GrFence) _uploadHalf0GrFence = semVal;
    }
    if (uploadHalfMask & 2U) {
        if (semVal > _uploadHalf1GrFence) _uploadHalf1GrFence = semVal;
    }
    os_unfair_lock_unlock(&_lock);
    pthread_mutex_unlock(&_grSubmitLock);
    if (outSemVal) *outSemVal = semVal;
    if (submits == 1U || nnv_debug_enabled()) {
        const uint64_t gotSem = _completedGrFence.load(std::memory_order_acquire);
        nnv_klog("submit #%llu useGr=1 words=%u sem=%llu ok=1 got=%llu gpPut=%u",
                 (unsigned long long)submits, count,
                 (unsigned long long)semVal, (unsigned long long)gotSem, gpPut);
    }
    return true;
}

- (bool)submitPushbufWords:(const uint32_t *)words
                     count:(uint32_t)count
                     useGr:(bool)useGr
                   waitSem:(uint64_t)semVal
                   waitNow:(bool)waitNow
                 timeoutMs:(uint32_t)timeoutMs {
    os_unfair_lock_lock(&_lock);
    bool hasCh = useGr ? _hasGrCh : _hasCeCh;
    if (!_hw || !hasCh || count == 0) {
        os_unfair_lock_unlock(&_lock);
        return false;
    }
    [self pollCompletedFencesLocked];
    [self reapRetiredLocked];
    [self advanceFenceRingsLocked];
    uint32_t *ringHead = useGr ? &_grRingHead : &_ceRingHead;
    uint32_t *ringTail = useGr ? &_grRingTail : &_ceRingTail;
    uint64_t *fenceRing = useGr ? _grFenceRing : _ceFenceRing;
    while ((*ringHead - *ringTail) >= 192U) {
        const uint64_t waitFence = fenceRing[(*ringTail + 63U) & 255U];
        os_unfair_lock_unlock(&_lock);
        bool wOk = [self waitForFenceForGr:useGr value:waitFence timeoutMs:500U];
        os_unfair_lock_lock(&_lock);
        [self pollCompletedFencesLocked];
        [self advanceFenceRingsLocked];
        if (!wOk) break;
    }
    // Cross-engine ordering barrier: GPU in-band acquire (default) or CPU fallback (NNV_GPU_SYNC=0).
    if (!_gpuSync) {
        uint64_t otherPending = useGr ? _pendingCeFence : _pendingGrFence;
        uint64_t otherDone = useGr ? _completedCeFence.load(std::memory_order_acquire)
                                   : _completedGrFence.load(std::memory_order_acquire);
        if (otherPending > otherDone) {
            os_unfair_lock_unlock(&_lock);
            (void)[self waitForFenceForGr:!useGr value:otherPending timeoutMs:timeoutMs];
            os_unfair_lock_lock(&_lock);
            [self pollCompletedFencesLocked];
            [self advanceFenceRingsLocked];
        }
    }
    const uint32_t reserveWords = count + 6U + 5U;
    uint64_t pbOff = 0ULL, pbAligned = 0ULL;
    if (![self reservePbLocked:reserveWords outOff:&pbOff outAligned:&pbAligned]) {
        os_unfair_lock_unlock(&_lock);
        return false;
    }
    [self pollCompletedFencesLocked];
    uint32_t acqBuf[8] = {};
    uint32_t acqCount = 0U;
    if (_gpuSync && _semBo.gpuVa != 0ULL) {
        const uint64_t otherPending = useGr ? _pendingCeFence : _pendingGrFence;
        const uint64_t otherDone = useGr ? _completedCeFence.load(std::memory_order_acquire)
                                         : _completedGrFence.load(std::memory_order_acquire);
        if (otherPending > otherDone) {
            const uint64_t otherSemVa = useGr ? (_semBo.gpuVa + 64ULL) : _semBo.gpuVa;
            if (nnv_ffi_encode_gpfifo_sem_acq_geq_64(otherSemVa, otherPending, acqBuf, 8U, &acqCount) != 0) {
                acqCount = 0U;
            }
        }
    }
    const bool doInbandInval = _inbandL2 && _l2InvalPending.exchange(false, std::memory_order_acq_rel);
    uint64_t pbVa = 0;
    uint32_t pbWordCount = 0;
    [self writePbAtOffLocked:pbOff aligned:pbAligned
                    acqWords:acqBuf acqCount:acqCount
              prependL2Inval:doInbandInval
                       words:words count:count
                   tailWords:nullptr tailCount:0U
                       outVa:&pbVa outCount:&pbWordCount];
    [self syncDirtyUploadAndPoolsLocked];
    if (!_inbandL2) {
        [self flushPendingL2InvalLocked];
    }
    NnvGpfifoEntry entry = {};
    nnv_ffi_encode_gpfifo_entry(pbVa, pbWordCount, 0, &entry);
    uint32_t chHandle = useGr ? _grCh.channel_handle : _ceCh.channel_handle;
    uint32_t gpPut = 0;
    int32_t rc = nnv_ffi_submit_gpfifo(_hw, chHandle, &entry, 1U, semVal, &gpPut);
    if (rc != 0) {
        nnv_klog("submit_gpfifo FAIL rc=%d useGr=%d count=%u", rc, useGr ? 1 : 0, count);
        os_unfair_lock_unlock(&_lock);
        return false;
    }
    uint64_t submits = ++_submitCount;
    if (semVal > 0ULL) {
        if (useGr) {
            if (semVal > _pendingGrFence) _pendingGrFence = semVal;
            _grFenceRing[_grRingHead & 255U] = semVal;
            _grRingHead++;
        } else {
            if (semVal > _pendingCeFence) _pendingCeFence = semVal;
            _ceFenceRing[_ceRingHead & 255U] = semVal;
            _ceRingHead++;
        }
        [self stampPbHalfFencesLocked:pbOff aligned:pbAligned useGr:useGr semVal:semVal];
    }
    os_unfair_lock_unlock(&_lock);

    bool ok = true;
    if (waitNow && semVal > 0ULL && timeoutMs > 0U) {
        ok = [self waitForFenceForGr:useGr value:semVal timeoutMs:timeoutMs];
        os_unfair_lock_lock(&_lock);
        [self advanceFenceRingsLocked];
        os_unfair_lock_unlock(&_lock);
    }
    if (submits == 1U || nnv_debug_enabled()) {
        uint64_t gotSem = useGr ? _completedGrFence.load(std::memory_order_acquire)
                                : _completedCeFence.load(std::memory_order_acquire);
        nnv_klog("submit #%llu useGr=%d words=%u sem=%llu ok=%d got=%llu gpPut=%u",
                 (unsigned long long)submits, useGr ? 1 : 0, count,
                 (unsigned long long)semVal, ok ? 1 : 0, (unsigned long long)gotSem, gpPut);
    }
    return ok;
}

- (uint32_t)allocPrimaryTicSlot {
    os_unfair_lock_lock(&_lock);
    [self reapRetiredLocked];
    if (_ticFreeList.empty() && !_retiredTics.empty()) {
        const uint64_t waitGr = _retiredTics.front().grFence;
        os_unfair_lock_unlock(&_lock);
        (void)[self waitForFenceForGr:true value:waitGr timeoutMs:500U];
        os_unfair_lock_lock(&_lock);
        [self reapRetiredLocked];
    }
    uint32_t slot = 0U;
    if (!_ticFreeList.empty()) {
        slot = _ticFreeList.back();
        _ticFreeList.pop_back();
    }
    os_unfair_lock_unlock(&_lock);
    return slot;
}

- (void)freePrimaryTicSlot:(uint32_t)slot {
    if (slot == 0U || slot >= _ticPrimaryLimit) return;
    os_unfair_lock_lock(&_lock);
    if (_ticPoolBo.cpuMapped && _ticPoolBo.cpuAddr) {
        uint8_t *base = reinterpret_cast<uint8_t *>(_ticPoolBo.cpuAddr);
        memcpy(base + static_cast<size_t>(slot) * 32U, base, 32U);
        _ticPoolDirty = true;
        _ticWriteGen.fetch_add(1ULL, std::memory_order_release);
    }
    _ticFreeList.push_back(slot);
    os_unfair_lock_unlock(&_lock);
}

- (void)retirePrimaryTicSlot:(uint32_t)slot {
    if (slot == 0U || slot >= _ticPrimaryLimit) return;
    os_unfair_lock_lock(&_lock);
    [self reapRetiredLocked];
    [self pollCompletedFencesLocked];
    if (_unflushedGrBatches == 0U && _pendingGrFence <= _completedGrFence.load(std::memory_order_acquire)) {
        if (_ticPoolBo.cpuMapped && _ticPoolBo.cpuAddr) {
            uint8_t *base = reinterpret_cast<uint8_t *>(_ticPoolBo.cpuAddr);
            memcpy(base + static_cast<size_t>(slot) * 32U, base, 32U);
            _ticPoolDirty = true;
            _ticWriteGen.fetch_add(1ULL, std::memory_order_release);
        }
        _ticFreeList.push_back(slot);
    } else {
        NnvRetiredTic item = {};
        item.slot = slot;
        item.grFence = _pendingGrFence;
        item.flushEpoch = (_unflushedGrBatches > 0U) ? (_flushEpoch + 1ULL) : 0ULL;
        _retiredTics.push_back(item);
    }
    os_unfair_lock_unlock(&_lock);
}

- (uint32_t)allocTransientTicSlot {
    os_unfair_lock_lock(&_lock);
    if (_ticTransientCursor >= _ticPoolEntries) {
        uint32_t spins = 0U;
        while (_unflushedGrBatches > 0U && spins++ < 2000U) {
            os_unfair_lock_unlock(&_lock);
            usleep(50);
            os_unfair_lock_lock(&_lock);
        }
        [self pollCompletedFencesLocked];
        uint64_t gr = _pendingGrFence;
        if (gr > _completedGrFence.load(std::memory_order_acquire)) {
            os_unfair_lock_unlock(&_lock);
            (void)[self waitForFenceForGr:true value:gr timeoutMs:500U];
            os_unfair_lock_lock(&_lock);
        }
        if (_ticTransientCursor >= _ticPoolEntries) {
            _ticTransientCursor = _ticPrimaryLimit;
        }
    }
    uint32_t slot = _ticTransientCursor++;
    os_unfair_lock_unlock(&_lock);
    return slot;
}

- (void)writeTicSlot:(uint32_t)slot words:(const uint32_t *)words8 {
    if (!words8 || slot >= _ticPoolEntries) return;
    os_unfair_lock_lock(&_lock);
    if (_ticPoolBo.cpuMapped && _ticPoolBo.cpuAddr) {
        memcpy(reinterpret_cast<uint8_t *>(_ticPoolBo.cpuAddr) + static_cast<size_t>(slot) * 32U, words8, 32U);
        _ticPoolDirty = true;
        _ticWriteGen.fetch_add(1ULL, std::memory_order_release);
    }
    os_unfair_lock_unlock(&_lock);
}

- (uint32_t)internTscParamsLocked:(const NnvTscParams *)params {
    if (!params) return 1U;
    uint32_t words[8] = {};
    if (nnv_ffi_encode_tsc(params, words) != 0) return 1U;
    std::string key(reinterpret_cast<const char *>(words), sizeof(words));
    auto it = _tscDedupMap.find(key);
    if (it != _tscDedupMap.end()) return it->second;
    if (_tscNextSlot >= _tscPoolEntries) return 1U;
    uint32_t slot = _tscNextSlot++;
    _tscDedupMap.emplace(std::move(key), slot);
    if (_tscPoolBo.cpuMapped && _tscPoolBo.cpuAddr) {
        memcpy(reinterpret_cast<uint8_t *>(_tscPoolBo.cpuAddr) + static_cast<size_t>(slot) * 32U, words, 32U);
        _tscPoolDirty = true;
        _tscWriteGen.fetch_add(1ULL, std::memory_order_release);
    }
    return slot;
}

- (uint32_t)internTscParams:(const NnvTscParams *)params {
    (void)[self ensureHwRuntime];
    os_unfair_lock_lock(&_lock);
    uint32_t slot = [self internTscParamsLocked:params];
    os_unfair_lock_unlock(&_lock);
    return slot;
}

- (void)syncPoolsForGpu {
    if (!_hw || _cmoFree) return;
    if (!_ticPoolDirty && !_tscPoolDirty) return;
    os_unfair_lock_lock(&_lock);
    bool flushed = false;
    if (_ticPoolDirty && _ticPoolBo.handle != 0) {
        __asm__ volatile("dsb sy" ::: "memory");
        [self syncHandle:_ticPoolBo.handle flags:NNV_SYNC_FLAG_FOR_GPU offset:0 length:_ticPoolBo.bytes];
        _ticPoolDirty = false;
        flushed = true;
    }
    if (_tscPoolDirty && _tscPoolBo.handle != 0) {
        if (!flushed) __asm__ volatile("dsb sy" ::: "memory");
        [self syncHandle:_tscPoolBo.handle flags:NNV_SYNC_FLAG_FOR_GPU offset:0 length:_tscPoolBo.bytes];
        _tscPoolDirty = false;
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)setLastGrOp:(const char *)op {
    os_unfair_lock_lock(&_lock);
    if (op && op[0] != '\0') {
        std::snprintf(_lastGrOp, sizeof(_lastGrOp), "%s", op);
    } else {
        _lastGrOp[0] = '\0';
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)_installBlitCopyPsoFromLibrary:(id<MTLLibrary>)preloadedLib device:(id<MTLDevice>)dev {
    if (_disableComputeBlit || !dev || _tearingDown.load(std::memory_order_acquire)) return;
    os_unfair_lock_lock(&_blitCopyLock);
    const bool alreadyDone = _blitCopyCompileAttempted;
    os_unfair_lock_unlock(&_blitCopyLock);
    if (alreadyDone) return;

    NSError *err = nil;
    id<MTLLibrary> lib = preloadedLib ?: [dev newLibraryWithSource:nnv_builtin_blit_copy_msl() options:nil error:&err];
    if (_tearingDown.load(std::memory_order_acquire)) return;
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"nnv_blit_copy_u4"] : nil;
    id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;

    bool installed = false;
    bool hadPso = (pso != nil);
    os_unfair_lock_lock(&_blitCopyLock);
    if (!_blitCopyCompileAttempted && !_tearingDown.load(std::memory_order_acquire)) {
        _blitCopyPso = pso;
        _blitCopyCompileAttempted = true;
        pso = nil; // ownership transferred; never release under os_unfair_lock
        installed = true;
    }
    os_unfair_lock_unlock(&_blitCopyLock);
    pso = nil;
    if (installed) {
        if (hadPso) {
            nnv_klog("blit copy uint4 compute PSO ready");
        } else {
            nnv_klog("blit copy uint4 compute PSO fallback to CE");
        }
    }
}

- (void)_installMipGenPsosFromLibrary:(id<MTLLibrary>)preloadedLib device:(id<MTLDevice>)dev {
    if (!dev || _tearingDown.load(std::memory_order_acquire)) return;
    os_unfair_lock_lock(&_mipGenLock);
    const bool alreadyDone = _mipGenCompileAttempted;
    os_unfair_lock_unlock(&_mipGenLock);
    if (alreadyDone) return;

    NSError *err = nil;
    id<MTLLibrary> lib = preloadedLib ?: [dev newLibraryWithSource:nnv_builtin_mipgen_msl() options:nil error:&err];
    if (_tearingDown.load(std::memory_order_acquire)) return;
    id<MTLFunction> fn2d = lib ? [lib newFunctionWithName:@"nnv_mipgen_2d"] : nil;
    id<MTLFunction> fn3d = lib ? [lib newFunctionWithName:@"nnv_mipgen_3d"] : nil;
    id<MTLComputePipelineState> pso2d = fn2d ? [dev newComputePipelineStateWithFunction:fn2d error:&err] : nil;
    id<MTLComputePipelineState> pso3d = fn3d ? [dev newComputePipelineStateWithFunction:fn3d error:&err] : nil;

    os_unfair_lock_lock(&_mipGenLock);
    if (!_mipGenCompileAttempted && !_tearingDown.load(std::memory_order_acquire)) {
        _mipGen2dPso = pso2d;
        _mipGen3dPso = pso3d;
        _mipGenCompileAttempted = true;
        pso2d = nil; // ownership transferred; never release under os_unfair_lock
        pso3d = nil;
    }
    os_unfair_lock_unlock(&_mipGenLock);
    pso2d = nil;
    pso3d = nil;
}

- (void)warmBuiltinPipelinesAsync {
    if (!_hw || _tearingDown.load(std::memory_order_acquire) || !nnv_prewarm_pipelines_enabled()) {
        return;
    }
    const bool wantBlit = !_disableComputeBlit;
    const bool wantMip = nnv_gpu_mipgen_enabled();
    if (!wantBlit && !wantMip) return;

    const bool hwReady = _runtimeReady.load(std::memory_order_acquire);
    if (hwReady) {
        if (!_hasGrCh) return;
        if (_builtinPsoWarmStarted.exchange(true, std::memory_order_acq_rel)) return;
    } else {
        if (_builtinSassWarmStarted.exchange(true, std::memory_order_acq_rel)) return;
    }

    __weak NNVDeviceState *weakSelf = self;
    __weak id weakDev = _device;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        @autoreleasepool {
            NNVDeviceState *st = weakSelf;
            id<MTLDevice> d = weakDev;
            if (!st || !d || !st->_hw || st->_tearingDown.load(std::memory_order_acquire)) {
                return;
            }
            NSError *err = nil;
            id<MTLLibrary> copyLib = (!st->_disableComputeBlit)
                ? [d newLibraryWithSource:nnv_builtin_blit_copy_msl() options:nil error:&err]
                : nil;
            if (st->_tearingDown.load(std::memory_order_acquire)) return;
            id<MTLLibrary> mipLib = nnv_gpu_mipgen_enabled()
                ? [d newLibraryWithSource:nnv_builtin_mipgen_msl() options:nil error:&err]
                : nil;
            if (st->_tearingDown.load(std::memory_order_acquire)) return;

            if (st->_runtimeReady.load(std::memory_order_acquire)) {
                if (st->_hasGrCh) {
                    st->_builtinPsoWarmStarted.store(true, std::memory_order_release);
                    if (copyLib) [st _installBlitCopyPsoFromLibrary:copyLib device:d];
                    if (mipLib) [st _installMipGenPsosFromLibrary:mipLib device:d];
                }
                return;
            }

            // Hardware channels not yet created: warm in-memory hot SASS LRU + .nmnak disk cache
            // without allocating GPU channels or pushbuffers.
            if (copyLib) {
                id<MTLFunction> fnCopy = [copyLib newFunctionWithName:@"nnv_blit_copy_u4"];
                if (fnCopy) nnv_prewarm_function_sass_only(st, fnCopy);
            }
            if (mipLib && !st->_tearingDown.load(std::memory_order_acquire)) {
                id<MTLFunction> fn2d = [mipLib newFunctionWithName:@"nnv_mipgen_2d"];
                id<MTLFunction> fn3d = [mipLib newFunctionWithName:@"nnv_mipgen_3d"];
                if (fn2d) nnv_prewarm_function_sass_only(st, fn2d);
                if (fn3d) nnv_prewarm_function_sass_only(st, fn3d);
            }

            // If foreground initialized HW runtime while we were warming SASS, materialize PSOs now.
            if (!st->_tearingDown.load(std::memory_order_acquire) &&
                st->_runtimeReady.load(std::memory_order_acquire) &&
                st->_hasGrCh &&
                !st->_builtinPsoWarmStarted.exchange(true, std::memory_order_acq_rel)) {
                if (copyLib) [st _installBlitCopyPsoFromLibrary:copyLib device:d];
                if (mipLib) [st _installMipGenPsosFromLibrary:mipLib device:d];
            }
        }
    });
}

- (void)warmBlitCopyPsoAsync {
    if (_disableComputeBlit) return;
    if (_blitCopyWarmStarted.exchange(true, std::memory_order_acq_rel)) {
        // Still allow Stage B PSO materialization if only Stage A SASS prewarm ran earlier.
        if (_builtinPsoWarmStarted.load(std::memory_order_acquire)) return;
    }
    [self warmBuiltinPipelinesAsync];
}

- (id<MTLComputePipelineState>)blitCopyPsoIfReady {
    if (_disableComputeBlit) return nil;
    os_unfair_lock_lock(&_blitCopyLock);
    id<MTLComputePipelineState> pso = _blitCopyPso;
    os_unfair_lock_unlock(&_blitCopyLock);
    return pso;
}

- (id<MTLComputePipelineState>)mipGenPsoFor3D:(bool)is3d {
    os_unfair_lock_lock(&_mipGenLock);
    if (_mipGenCompileAttempted) {
        id<MTLComputePipelineState> cached = is3d ? _mipGen3dPso : _mipGen2dPso;
        os_unfair_lock_unlock(&_mipGenLock);
        return cached;
    }
    os_unfair_lock_unlock(&_mipGenLock);

    id<MTLDevice> dev = _device;
    if (!dev || _tearingDown.load(std::memory_order_acquire)) return nil;
    [self _installMipGenPsosFromLibrary:nil device:dev];

    os_unfair_lock_lock(&_mipGenLock);
    id<MTLComputePipelineState> ret = is3d ? _mipGen3dPso : _mipGen2dPso;
    os_unfair_lock_unlock(&_mipGenLock);
    return ret;
}

- (id<MTLComputePipelineState>)ycbcrToRgbPso {
    os_unfair_lock_lock(&_ycbcrCacheLock);
    if (_ycbcrPsoAttempted) {
        id<MTLComputePipelineState> cached = _ycbcrToRgbPso;
        os_unfair_lock_unlock(&_ycbcrCacheLock);
        return cached;
    }
    os_unfair_lock_unlock(&_ycbcrCacheLock);

    id<MTLDevice> dev = _device;
    if (!dev || _tearingDown.load(std::memory_order_acquire)) return nil;

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:nnv_builtin_ycbcr_to_rgb_msl() options:nil error:&err];
    if (_tearingDown.load(std::memory_order_acquire)) return nil;
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"nnv_ycbcr_to_rgb"] : nil;
    id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;

    bool logFail = false;
    os_unfair_lock_lock(&_ycbcrCacheLock);
    if (!_ycbcrPsoAttempted && !_tearingDown.load(std::memory_order_acquire)) {
        _ycbcrToRgbPso = pso;
        _ycbcrPsoAttempted = true;
        logFail = (pso == nil);
        pso = nil; // ownership transferred; never release under os_unfair_lock
    }
    id<MTLComputePipelineState> ret = _ycbcrToRgbPso;
    os_unfair_lock_unlock(&_ycbcrCacheLock);
    pso = nil;
    if (logFail) {
        os_log_error(nnv_log(), "NativeNvidiaMetal: YCbCr->RGB compute PSO compile failed: %{public}@",
                     err ? err.localizedDescription : @"unknown");
    }
    return ret;
}

- (id<MTLCommandQueue>)internalYcbcrQueue {
    os_unfair_lock_lock(&_ycbcrCacheLock);
    id<MTLCommandQueue> q = _internalYcbcrQueue;
    os_unfair_lock_unlock(&_ycbcrCacheLock);
    if (q) return q;

    id<MTLDevice> dev = _device;
    if (!dev || _tearingDown.load(std::memory_order_acquire)) return nil;
    id<MTLCommandQueue> created = [dev newCommandQueue];
    if (!created) return nil;

    os_unfair_lock_lock(&_ycbcrCacheLock);
    if (!_internalYcbcrQueue && !_tearingDown.load(std::memory_order_acquire)) {
        _internalYcbcrQueue = created;
        created = nil; // ownership transferred; never release under os_unfair_lock
    }
    q = _internalYcbcrQueue;
    os_unfair_lock_unlock(&_ycbcrCacheLock);
    created = nil;
    return q;
}

@end

static inline NNVDeviceState *nnv_state(id dev) {
    return dev ? (NNVDeviceState *)objc_getAssociatedObject(dev, &kNNVDeviceStateKey) : nil;
}

// ============================================================================
// Buffer
// ============================================================================
@class NNVTexture;
@protocol NNVHeapReclaimSPI <NSObject>
- (void)_reclaimAliasableRangeOffset:(uint64_t)offset size:(uint64_t)size;
@end

static constexpr uint64_t kNnvMaxBufferBytes      = 32ULL * 1024ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNnvLargeBoThreshold    = 64ULL * 1024ULL * 1024ULL;

@interface NNVBuffer : NNVObject {
@public
    __weak id _device;
    __weak id<MTLHeap> _heap;
    NNVDeviceState *_state;
    NnvBoAlloc _bo;
    NSUInteger _boOffset;
    NSUInteger _heapAllocSize;
    bool _ownsBo;
    bool _aliasable;
    NSUInteger _length;
    MTLResourceOptions _options;
    void *_hostFallback;
    bool _ownsFallback;
    void *_mmapPtr;
    uint64_t _mmapLen;
    void *_noCopyPtr;
    void (^_noCopyDeallocator)(void *, NSUInteger);
    IOSurfaceRef _iosurface;
    std::shared_ptr<NNVIoSurfaceBoEntry> _ioSurfaceBoEntry;
    std::atomic<uint64_t> _lastGrFence;
    std::atomic<uint64_t> _lastCeFence;
}
- (instancetype)initWithState:(NNVDeviceState *)state length:(NSUInteger)length options:(MTLResourceOptions)options initialBytes:(const void *)bytes;
- (instancetype)initWithState:(NNVDeviceState *)state bytesNoCopy:(void *)ptr length:(NSUInteger)length options:(MTLResourceOptions)options deallocator:(void (^)(void *, NSUInteger))deallocator;
- (instancetype)initWithState:(NNVDeviceState *)state bytesNoCopy:(void *)ptr length:(NSUInteger)length options:(MTLResourceOptions)options;
- (instancetype)initWithState:(NNVDeviceState *)state iosurface:(IOSurfaceRef)surface;
- (instancetype)initWithState:(NNVDeviceState *)state heap:(id<MTLHeap>)heap bo:(const NnvBoAlloc &)bo offset:(NSUInteger)offset length:(NSUInteger)length allocSize:(NSUInteger)allocSize options:(MTLResourceOptions)options;
- (instancetype)initWithState:(NNVDeviceState *)state heap:(id<MTLHeap>)heap bo:(const NnvBoAlloc &)bo offset:(NSUInteger)offset length:(NSUInteger)length options:(MTLResourceOptions)options;
- (uint64_t)effectiveGpuVa;
@end

@implementation NNVBuffer
+ (const char *)nnvRefClass { return "IOGPUMetalBuffer"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLBuffer"; }

- (instancetype)initWithState:(NNVDeviceState *)state length:(NSUInteger)length options:(MTLResourceOptions)options initialBytes:(const void *)bytes {
    if (length > kNnvMaxBufferBytes) {
        nnv_klog("newBufferWithLength OOM/cap rejected len=%llu", (unsigned long long)length);
        return nil;
    }
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _length = length;
    _options = options;
    _ownsBo = true;
    if (length >= (256ULL * 1024ULL)) {
        [state warmBlitCopyPsoAsync];
    }
    NSUInteger allocLen = length ? length : 16U;
    bool hwOk = false;
    if (state && state->_hw) {
        if (allocLen > kNnvLargeBoThreshold) {
            // Multi-GB buffers use userspace anonymous mmap + streaming zero-copy GMMU import
            // (zero kernel_map KVA pressure, scatter-gather non-contiguous pages, safe OOM return).
            os_unfair_lock_lock(&state->_lock);
            hwOk = [state allocAndMapLargeBo:allocLen flags:kNnvMemCoherent out:&_bo outMmapPtr:&_mmapPtr outMmapLen:&_mmapLen];
            os_unfair_lock_unlock(&state->_lock);
            if (hwOk && _mmapPtr) {
                _hostFallback = _mmapPtr;
            }
        } else {
            os_unfair_lock_lock(&state->_lock);
            [state reapRetiredLocked];
            hwOk = [state allocAndMapBo:allocLen flags:kNnvMemCoherent needCpu:true out:&_bo];
            if (!hwOk && allocLen > (16ULL << 20U)) {
                hwOk = [state allocAndMapLargeBo:allocLen flags:kNnvMemCoherent out:&_bo outMmapPtr:&_mmapPtr outMmapLen:&_mmapLen];
                if (hwOk && _mmapPtr) _hostFallback = _mmapPtr;
            }
            os_unfair_lock_unlock(&state->_lock);
        }
        if (!hwOk || (!_bo.cpuMapped && !_hostFallback)) {
            if (_bo.handle != 0) {
                os_unfair_lock_lock(&state->_lock);
                [state releaseBo:&_bo];
                os_unfair_lock_unlock(&state->_lock);
            }
            if (_mmapPtr && _mmapLen > 0ULL) {
                munmap(_mmapPtr, static_cast<size_t>(_mmapLen));
                _mmapPtr = nullptr;
                _mmapLen = 0ULL;
            }
            nnv_klog("newBufferWithLength GPU alloc failed len=%llu", (unsigned long long)length);
            return nil;
        }
    } else {
        if (allocLen > kNnvLargeBoThreshold) {
            uint64_t mlen = nnv_align_up(allocLen, kNnvPageSize16k);
            void *p = mmap(nullptr, static_cast<size_t>(mlen), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED || !p) return nil;
            _mmapPtr = p;
            _mmapLen = mlen;
            _hostFallback = p;
        } else {
            _hostFallback = calloc(1, allocLen);
            _ownsFallback = (_hostFallback != nullptr);
            if (!_hostFallback) return nil;
        }
    }
    void *dst = [self contents];
    if (dst && bytes && length > 0) {
        memcpy(dst, bytes, length);
        if (_state && _bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            [_state syncHandle:_bo.handle flags:NNV_SYNC_FLAG_FOR_GPU offset:0 length:_bo.bytes];
        }
    }
    return self;
}

- (instancetype)initWithState:(NNVDeviceState *)state bytesNoCopy:(void *)ptr length:(NSUInteger)length options:(MTLResourceOptions)options deallocator:(void (^)(void *, NSUInteger))deallocator {
    if (!ptr || length == 0 || length > (48ULL << 30U)) return nil;
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _length = length;
    _options = options;
    _ownsBo = true;
    _hostFallback = nullptr;
    _ownsFallback = false;
    if (!state || !state->_hw) {
        _hostFallback = ptr;
        _noCopyPtr = ptr;
        _noCopyDeallocator = deallocator ? [deallocator copy] : nil;
        return self;
    }
    bool imported = false;
    {
        uint64_t rawAddr = reinterpret_cast<uint64_t>(ptr);
        uint64_t alignedAddr = rawAddr & ~0xFFFULL;
        uint64_t pageDelta = rawAddr - alignedAddr;
        uint64_t alignedSz = nnv_align_up(static_cast<uint64_t>(length) + pageDelta, kNnvPageSize4k);
        os_unfair_lock_lock(&state->_lock);
        imported = [state importRange:alignedAddr bytes:alignedSz out:&_bo];
        os_unfair_lock_unlock(&state->_lock);
        if (imported && _bo.gpuVa != 0) {
            _boOffset = static_cast<NSUInteger>(pageDelta);
            _hostFallback = ptr;
            _noCopyPtr = ptr;
            _noCopyDeallocator = deallocator ? [deallocator copy] : nil;
        }
    }
    if (!imported || _bo.gpuVa == 0) {
        // Never duplicate multi-GB NoCopy buffers via memcpy: fail cleanly so caller retains ownership.
        if (length > kNnvLargeBoThreshold) {
            nnv_klog("newBufferWithBytesNoCopy zero-copy import failed len=%llu ptr=%p",
                     (unsigned long long)length, ptr);
            return nil;
        }
        NSUInteger allocLen = length ? length : 16U;
        bool hwOk = false;
        os_unfair_lock_lock(&state->_lock);
        hwOk = [state allocAndMapBo:allocLen flags:kNnvMemCoherent needCpu:true out:&_bo];
        os_unfair_lock_unlock(&state->_lock);
        if (hwOk && _bo.cpuMapped && _bo.cpuAddr) {
            memcpy(reinterpret_cast<void *>(_bo.cpuAddr), ptr, length);
            __asm__ volatile("dsb sy" ::: "memory");
            [state syncHandle:_bo.handle flags:NNV_SYNC_FLAG_FOR_GPU offset:0 length:_bo.bytes];
        } else {
            return nil;
        }
        if (deallocator) {
            deallocator(ptr, length);
        }
    }
    return self;
}

- (instancetype)initWithState:(NNVDeviceState *)state bytesNoCopy:(void *)ptr length:(NSUInteger)length options:(MTLResourceOptions)options {
    return [self initWithState:state bytesNoCopy:ptr length:length options:options deallocator:nil];
}

- (instancetype)initWithState:(NNVDeviceState *)state iosurface:(IOSurfaceRef)surface {
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _options = MTLResourceStorageModeShared;
    _ownsBo = true;
    if (surface) {
        CFRetain(surface);
        _iosurface = surface;
        void *base = nullptr;
        size_t sz = 0u;
        if (IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess) {
            base = IOSurfaceGetBaseAddress(surface);
            sz = IOSurfaceGetAllocSize(surface);
            IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nullptr);
        }
        _length = sz;
        _hostFallback = base;
        if (state && base && sz > 0u) {
            const uint64_t rawAddr = reinterpret_cast<uint64_t>(base);
            const uint64_t alignedAddr = rawAddr & ~0xFFFULL;
            const uint64_t pageDelta = rawAddr - alignedAddr;
            const uint64_t alignedSz = nnv_align_up(static_cast<uint64_t>(sz) + pageDelta, kNnvPageSize4k);
            if (state->_hw && nnv_iosurface_cache_enabled()) {
                const NNVIoSurfaceBoKey key{IOSurfaceGetID(surface), alignedAddr, alignedSz};
                _ioSurfaceBoEntry = [state acquireIoSurfaceBoForSurface:surface
                                                                    key:key
                                                           prefaultBase:base
                                                          prefaultBytes:sz
                                                                  outBo:&_bo];
                if (_ioSurfaceBoEntry) {
                    _boOffset = static_cast<NSUInteger>(pageDelta);
                    _ownsBo = true;
                    _lastGrFence.store(_ioSurfaceBoEntry->lastGrFence, std::memory_order_relaxed);
                    _lastCeFence.store(_ioSurfaceBoEntry->lastCeFence, std::memory_order_relaxed);
                } else {
                    _ownsBo = false;
                }
            } else {
                nnv_prefault_iosurface_range(surface, base, sz);
                os_unfair_lock_lock(&state->_lock);
                const bool ok = [state importRange:alignedAddr bytes:alignedSz out:&_bo];
                os_unfair_lock_unlock(&state->_lock);
                if (ok) {
                    _boOffset = static_cast<NSUInteger>(pageDelta);
                }
                _ownsBo = ok;
            }
        }
    }
    return self;
}

- (instancetype)initWithState:(NNVDeviceState *)state heap:(id<MTLHeap>)heap bo:(const NnvBoAlloc &)bo offset:(NSUInteger)offset length:(NSUInteger)length allocSize:(NSUInteger)allocSize options:(MTLResourceOptions)options {
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _heap = heap;
    _bo = bo;
    _boOffset = offset;
    _heapAllocSize = allocSize;
    _ownsBo = false;
    _aliasable = false;
    _length = length;
    _options = options;
    if (!bo.cpuMapped && bo.cpuAddr != 0) {
        _hostFallback = reinterpret_cast<void *>(bo.cpuAddr + offset);
    }
    return self;
}

- (instancetype)initWithState:(NNVDeviceState *)state heap:(id<MTLHeap>)heap bo:(const NnvBoAlloc &)bo offset:(NSUInteger)offset length:(NSUInteger)length options:(MTLResourceOptions)options {
    return [self initWithState:state heap:heap bo:bo offset:offset length:length allocSize:length options:options];
}

- (void)dealloc {
    id<MTLHeap> h = _heap;
    if (h && !_aliasable && _heapAllocSize > 0U && [h respondsToSelector:@selector(_reclaimAliasableRangeOffset:size:)]) {
        [(id<NNVHeapReclaimSPI>)h _reclaimAliasableRangeOffset:_boOffset size:_heapAllocSize];
    }
    void (^deallocBlk)(void *, NSUInteger) = _noCopyDeallocator;
    void *rawPtr = _noCopyPtr;
    NSUInteger len = _length;
    _noCopyDeallocator = nil;
    _noCopyPtr = nullptr;
    if (_ioSurfaceBoEntry) {
        auto entry = std::move(_ioSurfaceBoEntry);
        memset(&_bo, 0, sizeof(_bo));
        _ownsBo = false;
        if (_state) {
            [_state releaseIoSurfaceBoEntry:std::move(entry)
                                lastGrFence:_lastGrFence.load(std::memory_order_acquire)
                                lastCeFence:_lastCeFence.load(std::memory_order_acquire)];
        }
    } else if (_ownsBo && _state && _bo.handle != 0) {
        os_unfair_lock_lock(&_state->_lock);
        [_state releaseBo:&_bo
              lastGrFence:_lastGrFence.load(std::memory_order_acquire)
              lastCeFence:_lastCeFence.load(std::memory_order_acquire)];
        os_unfair_lock_unlock(&_state->_lock);
    }
    if (_mmapPtr && _mmapLen > 0ULL) {
        munmap(_mmapPtr, static_cast<size_t>(_mmapLen));
        _mmapPtr = nullptr;
        _mmapLen = 0ULL;
    }
    if (deallocBlk) {
        deallocBlk(rawPtr, len);
    }
    if (_ownsFallback && _hostFallback) {
        free(_hostFallback);
    }
    if (_iosurface) {
        CFRelease(_iosurface);
        _iosurface = nullptr;
    }
}

- (uint64_t)effectiveGpuVa {
    return _bo.gpuVa ? (_bo.gpuVa + _boOffset) : 0ULL;
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)length { return _length; }
- (NSUInteger)allocatedSize { return _ownsBo ? (_bo.bytes ? _bo.bytes : _length) : (_heapAllocSize ? _heapAllocSize : _length); }
- (void *)contents { return _bo.cpuMapped ? reinterpret_cast<void *>(_bo.cpuAddr + _boOffset) : _hostFallback; }
- (uint64_t)gpuAddress { return [self effectiveGpuVa]; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (void)didModifyRange:(NSRange)range {
    if (_state && _bo.handle != 0 && _boOffset + range.location < _bo.bytes) {
        uint64_t len = std::min<uint64_t>(range.length, _bo.bytes - (_boOffset + range.location));
        __asm__ volatile("dsb sy" ::: "memory");
        [_state syncHandle:_bo.handle flags:NNV_SYNC_FLAG_FOR_GPU offset:(_boOffset + range.location) length:len];
    }
}
- (NSUInteger)protectionOptions { return 0; }
- (void)setProtectionOptions:(NSUInteger)opts {}
- (void)setResponsibleProcess:(int)pid {}
- (int)responsibleProcess { return 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (MTLResourceID)gpuResourceID { MTLResourceID r = { [self effectiveGpuVa] ? [self effectiveGpuVa] : _globalTraceObjectID }; return r; }
- (uint64_t)gpuHandle { return [self effectiveGpuVa] ? [self effectiveGpuVa] : _globalTraceObjectID; }
- (uint64_t)uniqueIdentifier { return [self effectiveGpuVa] ? [self effectiveGpuVa] : _globalTraceObjectID; }
- (id<MTLResource>)rootResource { return (id<MTLResource>)self; }
- (id<MTLHeap>)heap { return _heap; }
- (NSUInteger)heapOffset { return _heap ? _boOffset : 0U; }
- (void)makeAliasable {
    id<MTLHeap> h = _heap;
    if (!h || _aliasable) return;
    _aliasable = true;
    if (_heapAllocSize > 0U && [h respondsToSelector:@selector(_reclaimAliasableRangeOffset:size:)]) {
        [(id<NNVHeapReclaimSPI>)h _reclaimAliasableRangeOffset:_boOffset size:_heapAllocSize];
    }
}
- (BOOL)isAliasable { return _aliasable ? YES : NO; }
- (BOOL)doesAliasResource:(id<MTLResource>)resource {
    if (!resource || !_heap) return NO;
    id<MTLHeap> otherHeap = [resource heap];
    if (!otherHeap || otherHeap != _heap) return NO;
    const uint64_t s0 = static_cast<uint64_t>(_boOffset);
    const uint64_t e0 = s0 + static_cast<uint64_t>(_heapAllocSize ? _heapAllocSize : _length);
    const uint64_t s1 = static_cast<uint64_t>([resource heapOffset]);
    const uint64_t e1 = s1 + static_cast<uint64_t>([resource allocatedSize]);
    return (s0 < e1) && (s1 < e0);
}
- (BOOL)doesAliasAnyResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    if (!resources || count == 0) return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if ([self doesAliasResource:resources[i]]) return YES;
    }
    return NO;
}
- (BOOL)doesAliasAllResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    if (!resources || count == 0) return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if (![self doesAliasResource:resources[i]]) return NO;
    }
    return YES;
}
- (IOSurfaceRef)iosurface { return _iosurface; }
- (BOOL)isShareable { return _iosurface != nullptr; }
@end

// Metal SPI: shared texture handle around IOSurface (matches IOGPUMetalTexture).
@interface MTLSharedTextureHandle (NNVSharedTextureHandleSPI)
- (instancetype)initWithIOSurface:(IOSurfaceRef)ioSurface label:(NSString *)label;
- (IOSurfaceRef)ioSurface;
@end

// ============================================================================
// Texture (owned pitch BO, zero-copy IOSurface import, texture views)
// ============================================================================
@class NNVCommandBuffer;
static void nnv_cb_flush_gr_batch(NNVCommandBuffer *cb);
static bool nnv_cb_submit_ce(
    NNVCommandBuffer *cb,
    bool (^encoderBlock)(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount));

static inline bool nnv_gpu_bl_shadow_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_GPU_BL_SHADOW");
        return !(e && e[0] == '0');
    }();
    return sEnabled;
}

static inline bool nnv_pass_batch_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_PASS_BATCH");
        return !(e && e[0] == '0');
    }();
    return sEnabled;
}

static inline bool nnv_fbf_direct_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_FBF_DIRECT");
        return !(e && e[0] == '0');
    }();
    return sEnabled;
}

static inline bool nnv_native_bl_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_NATIVE_BL");
        return !(e && e[0] == '0');
    }();
    return sEnabled;
}

static inline bool nnv_demand_barrier_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_DEMAND_BARRIER");
        return !(e && e[0] == '0');
    }();
    return sEnabled;
}

static inline bool nnv_cb0_reuse_enabled(void) {
    static const bool sEnabled = []() {
        const char *e = getenv("NNV_CB0_REUSE");
        return !(e && e[0] == '0');
    }();
    return sEnabled;
}

static inline bool nnv_is_gpu_only_storage(MTLStorageMode mode) {
    return mode == MTLStorageModePrivate || mode == MTLStorageModeMemoryless;
}

@class NNVCommandBuffer;

struct NnvYcbcrCscParams {
    float rowR[4];
    float rowG[4];
    float rowB[4];
    float invSize[2];
    uint32_t width;
    uint32_t height;
};
static_assert(sizeof(NnvYcbcrCscParams) == 64, "NnvYcbcrCscParams must be 64 bytes");

@class NNVTexture;
static void nnv_refresh_ycbcr_rgb_texture(NNVTexture *tex, NNVCommandBuffer *callerCb, uint32_t pinHalfMask = 0U);

@interface NNVYcbcrRgbEntry : NSObject {
@public
    uint32_t _surfId;
    uint32_t _width;
    uint32_t _height;
    bool _isP010;
    NNVTexture *_rgbTex; // Owned LINEAR RGBA8Unorm / RGBA16Float texture (ShaderRead|ShaderWrite)
    std::atomic<uint32_t> _lastSeed;
    std::atomic<uint32_t> _lastMatrixKey;
    std::atomic<uint64_t> _lastSampleHash;
    std::atomic<uint64_t> _lastRefreshCbSeq;
    std::atomic<bool> _forceRefresh;
    std::atomic<bool> _hasConverted;
}
@end
@implementation NNVYcbcrRgbEntry
@end

@interface NNVTexture : NNVObject {
@public
    __weak id _device;
    __weak id<MTLHeap> _heap;
    NNVDeviceState *_state;
    MTLTextureType _textureType;
    MTLPixelFormat _pixelFormat;
    MTLPixelFormat _ycbcrLogicalFormat; // Non-zero only for wrapped 500..505 YCbCr textures
    MTLStorageMode _storageMode;
    NSUInteger _width;
    NSUInteger _height;
    NSUInteger _depth;
    NSUInteger _mipmapLevelCount;
    NSUInteger _sampleCount;
    NSUInteger _arrayLength;
    MTLTextureUsage _usage;
    NSUInteger _bytesPerRow;
    NSUInteger _boOffset;
    NSUInteger _heapAllocSize;
    bool _aliasable;
    bool _useTransientTic;
    bool _isBlockLinear;
    bool _hasIosurfaceBacking; // Immutable fast-path guard for YCbCr / XR10 IOSurface hooks
    bool _isXr10Shadow;
    bool _isXr10Companion;
    std::atomic<bool> _xr10ShadowUploaded;
    std::atomic<uint32_t> _xr10ShadowSeed;
    size_t _xr10OrigWidth;
    size_t _xr10OrigHeight;
    size_t _xr10OrigStride;
    size_t _xr10OrigOffset;
    uint32_t _gobHLog2;
    uint32_t _gobDLog2;
    uint32_t _mipGobHLog2[16];
    uint32_t _mipWidthEl[16];
    uint32_t _mipAlignedRows[16];
    NSUInteger _baseLevel;
    NSUInteger _baseSlice;
    NSUInteger _rootWidth;
    NSUInteger _rootHeight;
    NSUInteger _rootDepth;
    NSUInteger _rootMipCount;
    NSUInteger _rootArraySlices;
    uint32_t _swizzle12;
    uint64_t _mipOffsets[16];
    uint32_t _mipRowBytes[16];
    uint64_t _slicePitch;
    NnvBoAlloc _bo;
    bool _ownsBo;
    void *_cpuBase;
    bool _ownsCpu;
    IOSurfaceRef _iosurface;
    NSUInteger _iosurfacePlane;
    std::shared_ptr<NNVIoSurfaceBoEntry> _ioSurfaceBoEntry;
    NNVTexture *_parentTexture;
    NNVBuffer *_parentBuffer;
    // Bi-planar YCbCr (500..505) GPU CSC source planes & shared RGB cache entry.
    NNVTexture *_ycbcrSourceY;
    NNVTexture *_ycbcrSourceUV;
    NNVYcbcrRgbEntry *_ycbcrRgbEntry;
    NnvBoAlloc _rtShadowBo;
    NSUInteger _rtShadowPitch;
    bool _hasRtShadow;
    NnvBoAlloc _pitchShadowBo;
    uint32_t _pitchShadowPitch;
    NnvBoAlloc _blShadowBo;
    uint64_t _blMipOffsets[16];
    uint64_t _blSliceStride;
    NnvBoAlloc _fbSnapBo;
    uint32_t _fbSnapPitch;
    NnvBoAlloc _ztShadowBo;
    uint32_t _ztShadowPitch;
    uint32_t _ztShadowHeight;
    uint64_t _ztShadowSliceStride;
    uint8_t _ztShadowPteKind;
    uint32_t _primaryTicSlot;
    uint64_t _writeGen;
    uint64_t _shadowSyncedGen;
    uint64_t _ticSyncedGen;
    uint64_t _ticSyncedVa;
    uint32_t _shadowSyncedSeed;
    uint32_t _ticSyncedSeed;
    bool _hasShadowSyncedSeed;
    bool _hasTicSyncedSeed;
    std::atomic<uint64_t> _lastGrFence;
    std::atomic<uint64_t> _lastCeFence;
}
- (instancetype)initWithState:(NNVDeviceState *)state descriptor:(MTLTextureDescriptor *)desc;
- (instancetype)initWithState:(NNVDeviceState *)state heap:(id<MTLHeap>)heap bo:(const NnvBoAlloc &)bo offset:(NSUInteger)offset allocSize:(NSUInteger)allocSize descriptor:(MTLTextureDescriptor *)desc;
- (instancetype)initWithState:(NNVDeviceState *)state heap:(id<MTLHeap>)heap bo:(const NnvBoAlloc &)bo offset:(NSUInteger)offset descriptor:(MTLTextureDescriptor *)desc;
- (instancetype)initWithState:(NNVDeviceState *)state descriptor:(MTLTextureDescriptor *)desc iosurface:(IOSurfaceRef)surface plane:(NSUInteger)plane;
- (instancetype)initViewFromTexture:(NNVTexture *)parent pixelFormat:(MTLPixelFormat)fmt type:(MTLTextureType)type levels:(NSRange)levelRange slices:(NSRange)sliceRange swizzle:(uint32_t)childSwiz;
- (instancetype)initViewFromBuffer:(NNVBuffer *)buf descriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow;
- (NNVTexture *)rootTexture;
- (void)markModified;
- (uint64_t)byteOffsetForLevel:(NSUInteger)level slice:(NSUInteger)slice;
- (uint32_t)rowBytesForLevel:(NSUInteger)level;
- (uint64_t)gpuVaForLevel:(NSUInteger)level slice:(NSUInteger)slice;
- (uint64_t)effectiveGpuVa;
- (uint32_t)effectiveSlicePitch;
- (uint32_t)effectiveLayerCount;
- (bool)needsRenderTargetShadow;
- (bool)ensureRenderTargetShadow;
- (bool)ensurePitchRtShadowForWidth:(uint32_t)w height:(uint32_t)h;
- (bool)ensureZtShadowForWidth:(uint32_t)w height:(uint32_t)h format:(MTLPixelFormat)fmt;
- (bool)ensureFbSnapForWidth:(uint32_t)w height:(uint32_t)h;
- (bool)canDirectPitch;
- (bool)needsCpuShadowSync;
- (uint32_t)ensureHardwareTicSlot;
- (uint32_t)ensureHardwareTicSlotWithCmdBuf:(NNVCommandBuffer *)cmdBuf;
- (void)refreshTicIfAllocated;
- (void)ensureXr10ShadowUploadedWithCmdBuf:(NNVCommandBuffer *)cmdBuf;
- (void)writebackXr10ShadowToIosurface;
@end

static inline NSUInteger nnv_tex_total_slices(MTLTextureType tt, NSUInteger arrayLength) {
    NSUInteger arr = std::max<NSUInteger>(1, arrayLength);
    if (tt == MTLTextureTypeCube || tt == MTLTextureTypeCubeArray) {
        return arr * 6U;
    }
    return arr;
}

static inline uint32_t nnv_swizzle_for_desc(MTLTextureDescriptor *desc) {
    return desc ? nnv_pack_swizzle12(desc.swizzle) : 0x1688U;
}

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
    _storageMode = desc.storageMode;
    _width = std::max<NSUInteger>(1, desc.width);
    _height = std::max<NSUInteger>(1, desc.height);
    _depth = std::max<NSUInteger>(1, desc.depth);
    _mipmapLevelCount = std::min<NSUInteger>(16, std::max<NSUInteger>(1, desc.mipmapLevelCount));
    _sampleCount = std::max<NSUInteger>(1, desc.sampleCount);
    _arrayLength = std::max<NSUInteger>(1, desc.arrayLength);
    _usage = desc.usage;
    _baseLevel = 0;
    _baseSlice = 0;
    _rootWidth = _width;
    _rootHeight = _height;
    _rootDepth = _depth;
    _rootMipCount = _mipmapLevelCount;
    _rootArraySlices = nnv_tex_total_slices(_textureType, _arrayLength);
    _swizzle12 = nnv_swizzle_for_desc(desc);
    _writeGen = 1ULL;

    const uint8_t ztKind = nnv_zt_pte_kind(_pixelFormat);
    const bool isBc = nnv_is_bc_format(_pixelFormat);
    const bool canNativeBl =
        nnv_native_bl_enabled() &&
        state && state->_hw &&
        nnv_is_gpu_only_storage(_storageMode) &&
        (_mipmapLevelCount <= 1U || nnv_gpu_mipgen_enabled() || ztKind != 0U || isBc) &&
        _textureType != MTLTextureType1D &&
        _textureType != MTLTextureType1DArray &&
        _textureType != MTLTextureTypeTextureBuffer &&
        _textureType != MTLTextureType2DMultisample &&
        _sampleCount <= 1U &&
        !nnv_is_xr10_format(_pixelFormat);

    if (canNativeBl) {
        const uint32_t bpp = std::max<uint32_t>(1U, nnv_bytes_per_pixel(_pixelFormat));
        const uint32_t h0Rows = nnv_row_count_for_mip(_pixelFormat, _height);
        // Cap baseGobH to 3 (8 GOBs = 4096 B block) so every 4 KiB-aligned GPU VA satisfies
        // Ampere NVC797 block-linear RT tile alignment without requiring 8 KiB BO alignment.
        const uint32_t baseGobH = nnv_ffi_choose_gob_h_log2(h0Rows, 3U);
        const uint32_t baseGobD = 0U;
        uint64_t blSliceBytes = 0ULL;
        uint64_t blOffsets[16] = {};
        uint32_t blRowBytes[16] = {};
        uint32_t blGobH[16] = {};
        uint32_t blWidthEl[16] = {};
        uint32_t blAlignedRows[16] = {};
        for (NSUInteger m = 0; m < _mipmapLevelCount; ++m) {
            NSUInteger mw = std::max<NSUInteger>(1, _width >> m);
            NSUInteger mh = std::max<NSUInteger>(1, _height >> m);
            NSUInteger md = (_textureType == MTLTextureType3D) ? std::max<NSUInteger>(1, _depth >> m) : 1U;
            uint32_t wb = nnv_row_bytes_for_mip(_pixelFormat, mw);
            uint32_t hr = nnv_row_count_for_mip(_pixelFormat, mh);
            uint32_t mipGobH = 0U, mipGobD = 0U, wGobs = 0U, hGobsAligned = 0U;
            uint64_t lvlBytes = nnv_ffi_bl_mip_level_layout(
                wb, hr, static_cast<uint32_t>(md), baseGobH, baseGobD,
                &mipGobH, &mipGobD, &wGobs, &hGobsAligned);
            blGobH[m] = mipGobH;
            blRowBytes[m] = wGobs * 64U;
            blWidthEl[m] = isBc ? ((wGobs * 64U) / bpp * 4U) : ((wGobs * 64U) / bpp);
            blAlignedRows[m] = hGobsAligned * 8U;
            blOffsets[m] = blSliceBytes;
            blSliceBytes = nnv_align_up(blSliceBytes + lvlBytes, 512ULL);
        }
        const uint64_t baseBlockAlign = 512ULL << (baseGobH + baseGobD);
        // Always align array slice stride to level-0 tile size (Mesa NIL nil_image_init).
        blSliceBytes = nnv_align_up(blSliceBytes, baseBlockAlign);
        const uint64_t blTotal = (_textureType == MTLTextureType3D)
            ? blSliceBytes
            : (blSliceBytes * _rootArraySlices);
        const uint32_t pteKind = (ztKind != 0U) ? ztKind : NNV_PTE_KIND_GENERIC_MEMORY;
        const uint32_t blFlags = kNnvMemCoherent | NNV_MEM_FLAG_PTE_KIND(pteKind);
        os_unfair_lock_lock(&state->_lock);
        [state reapRetiredLocked];
        bool blOk = (blTotal > 0ULL) && [state allocAndMapBo:blTotal flags:blFlags needCpu:false out:&_bo];
        os_unfair_lock_unlock(&state->_lock);
        if (blOk) {
            _isBlockLinear = true;
            _gobHLog2 = baseGobH;
            _gobDLog2 = baseGobD;
            memcpy(_mipGobHLog2, blGobH, sizeof(_mipGobHLog2));
            memcpy(_mipWidthEl, blWidthEl, sizeof(_mipWidthEl));
            memcpy(_mipAlignedRows, blAlignedRows, sizeof(_mipAlignedRows));
            memcpy(_mipOffsets, blOffsets, sizeof(_mipOffsets));
            memcpy(_mipRowBytes, blRowBytes, sizeof(_mipRowBytes));
            _bytesPerRow = _mipRowBytes[0];
            _slicePitch = (_textureType == MTLTextureType3D)
                ? (static_cast<uint64_t>(_mipRowBytes[0]) * _mipAlignedRows[0])
                : blSliceBytes;
            _ownsBo = true;
            _cpuBase = nullptr;
            return self;
        }
    }

    uint64_t sliceBytes = 0ULL;
    for (NSUInteger m = 0; m < _mipmapLevelCount; ++m) {
        NSUInteger mw = std::max<NSUInteger>(1, _width >> m);
        NSUInteger mh = std::max<NSUInteger>(1, _height >> m);
        NSUInteger md = (_textureType == MTLTextureType3D) ? std::max<NSUInteger>(1, _depth >> m) : 1U;
        uint32_t rb = static_cast<uint32_t>(nnv_align_up(nnv_row_bytes_for_mip(_pixelFormat, mw), 128ULL));
        uint32_t rows = nnv_row_count_for_mip(_pixelFormat, mh);
        _mipRowBytes[m] = rb;
        _mipOffsets[m] = sliceBytes;
        sliceBytes = nnv_align_up(sliceBytes + static_cast<uint64_t>(rb) * rows * md, 128ULL);
    }
    _bytesPerRow = _mipRowBytes[0];
    _slicePitch = (_textureType == MTLTextureType3D)
        ? static_cast<uint64_t>(_mipRowBytes[0]) * nnv_row_count_for_mip(_pixelFormat, _height)
        : sliceBytes;
    uint64_t total = (_textureType == MTLTextureType3D)
        ? sliceBytes
        : (sliceBytes * _rootArraySlices);
    if (state) {
        os_unfair_lock_lock(&state->_lock);
        [state reapRetiredLocked];
        bool ok = [state allocAndMapBo:total flags:kNnvMemCoherent needCpu:true out:&_bo];
        os_unfair_lock_unlock(&state->_lock);
        if (ok) {
            _ownsBo = true;
            _cpuBase = _bo.cpuMapped ? reinterpret_cast<void *>(_bo.cpuAddr) : nullptr;
            return self;
        }
    }
    _cpuBase = calloc(1, static_cast<size_t>(total));
    _ownsCpu = (_cpuBase != nullptr);
    return self;
}

- (instancetype)initWithState:(NNVDeviceState *)state heap:(id<MTLHeap>)heap bo:(const NnvBoAlloc &)bo offset:(NSUInteger)offset allocSize:(NSUInteger)allocSize descriptor:(MTLTextureDescriptor *)desc {
    self = [super init];
    if (!self || !desc) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _heap = heap;
    _textureType = desc.textureType;
    _pixelFormat = desc.pixelFormat;
    _storageMode = desc.storageMode;
    _width = std::max<NSUInteger>(1, desc.width);
    _height = std::max<NSUInteger>(1, desc.height);
    _depth = std::max<NSUInteger>(1, desc.depth);
    _mipmapLevelCount = std::min<NSUInteger>(16, std::max<NSUInteger>(1, desc.mipmapLevelCount));
    _sampleCount = std::max<NSUInteger>(1, desc.sampleCount);
    _arrayLength = std::max<NSUInteger>(1, desc.arrayLength);
    _usage = desc.usage;
    _baseLevel = 0;
    _baseSlice = 0;
    _rootWidth = _width;
    _rootHeight = _height;
    _rootDepth = _depth;
    _rootMipCount = _mipmapLevelCount;
    _rootArraySlices = nnv_tex_total_slices(_textureType, _arrayLength);
    _swizzle12 = nnv_swizzle_for_desc(desc);
    _writeGen = 1ULL;

    uint64_t sliceBytes = 0ULL;
    for (NSUInteger m = 0; m < _mipmapLevelCount; ++m) {
        NSUInteger mw = std::max<NSUInteger>(1, _width >> m);
        NSUInteger mh = std::max<NSUInteger>(1, _height >> m);
        NSUInteger md = (_textureType == MTLTextureType3D) ? std::max<NSUInteger>(1, _depth >> m) : 1U;
        uint32_t rb = static_cast<uint32_t>(nnv_align_up(nnv_row_bytes_for_mip(_pixelFormat, mw), 128ULL));
        uint32_t rows = nnv_row_count_for_mip(_pixelFormat, mh);
        _mipRowBytes[m] = rb;
        _mipOffsets[m] = sliceBytes;
        sliceBytes = nnv_align_up(sliceBytes + static_cast<uint64_t>(rb) * rows * md, 128ULL);
    }
    _bytesPerRow = _mipRowBytes[0];
    _slicePitch = (_textureType == MTLTextureType3D)
        ? static_cast<uint64_t>(_mipRowBytes[0]) * nnv_row_count_for_mip(_pixelFormat, _height)
        : sliceBytes;
    _bo = bo;
    _boOffset = offset;
    _heapAllocSize = allocSize;
    _ownsBo = false;
    _aliasable = false;
    _cpuBase = (bo.cpuMapped || bo.cpuAddr != 0ULL) ? reinterpret_cast<void *>(bo.cpuAddr + offset) : nullptr;
    return self;
}

- (instancetype)initWithState:(NNVDeviceState *)state heap:(id<MTLHeap>)heap bo:(const NnvBoAlloc &)bo offset:(NSUInteger)offset descriptor:(MTLTextureDescriptor *)desc {
    return [self initWithState:state heap:heap bo:bo offset:offset allocSize:0U descriptor:desc];
}

- (instancetype)initWithState:(NNVDeviceState *)state descriptor:(MTLTextureDescriptor *)desc iosurface:(IOSurfaceRef)surface plane:(NSUInteger)plane {
    self = [super init];
    if (!self || !desc || !surface) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _textureType = desc.textureType;
    _pixelFormat = desc.pixelFormat;
    _storageMode = desc.storageMode;
    _width = std::max<NSUInteger>(1, desc.width);
    _height = std::max<NSUInteger>(1, desc.height);
    _depth = std::max<NSUInteger>(1, desc.depth);
    _mipmapLevelCount = 1;
    _sampleCount = std::max<NSUInteger>(1, desc.sampleCount);
    _arrayLength = std::max<NSUInteger>(1, desc.arrayLength);
    _usage = desc.usage;
    _baseLevel = 0;
    _baseSlice = 0;
    _rootWidth = _width;
    _rootHeight = _height;
    _rootDepth = _depth;
    _rootMipCount = 1;
    _rootArraySlices = nnv_tex_total_slices(_textureType, _arrayLength);
    _swizzle12 = nnv_swizzle_for_desc(desc);
    _writeGen = 1ULL;
    _iosurface = surface;
    CFRetain(_iosurface);
    _iosurfacePlane = plane;
    _hasIosurfaceBacking = true;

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
    size_t planeW = (planeCount > 0 && plane < planeCount)
        ? IOSurfaceGetWidthOfPlane(surface, plane)
        : IOSurfaceGetWidth(surface);
    size_t planeH = (planeCount > 0 && plane < planeCount)
        ? IOSurfaceGetHeightOfPlane(surface, plane)
        : IOSurfaceGetHeight(surface);
    size_t allocSz = (planeCount > 0 && plane < planeCount)
        ? (stride * planeH)
        : IOSurfaceGetAllocSize(surface);
    const size_t fullAlloc = IOSurfaceGetAllocSize(surface);
    const size_t yPlaneW = (planeCount == 2u) ? IOSurfaceGetWidthOfPlane(surface, 0) : 0u;
    const size_t yPlaneH = (planeCount == 2u) ? IOSurfaceGetHeightOfPlane(surface, 0) : 0u;
    const size_t uvPlaneW = (planeCount == 2u) ? IOSurfaceGetWidthOfPlane(surface, 1) : 0u;
    const size_t uvPlaneH = (planeCount == 2u) ? IOSurfaceGetHeightOfPlane(surface, 1) : 0u;
    // '&BGA' (0x26424741) reports 16-line tiled stride on macOS 27; unwrap to linear pitch bytes.
    if (fourcc == 0x26424741U && _width > 0 && stride >= _width * 64ULL &&
        (stride % 16ULL) == 0ULL && (stride / 16ULL) * _height <= fullAlloc) {
        stride /= 16ULL;
        allocSz = stride * _height;
    }
    // '&w4a' (0x26773461) reports 16-line tiled RGBA16F stride on macOS 27; unwrap to linear pitch bytes.
    if (fourcc == 0x26773461U && _width > 0 && stride >= _width * 128ULL &&
        (stride % 16ULL) == 0ULL && (stride / 16ULL) * _height <= fullAlloc) {
        stride /= 16ULL;
        allocSz = stride * _height;
    }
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

    // ------------------------------------------------------------------------
    // Case 1: Bi-planar YCbCr IOSurface ('420v'/'420f'/'x420'/'xf20') requested
    // as Apple single-texture YCbCr (500..505 or Invalid on plane 0).
    // Keep supportsYCBCRFormats / supportsExtendedYUVFormats == NO and reject
    // writable usages; read-only combined requests run GPU compute CSC into a
    // surfId-cached LINEAR RGBA8Unorm / RGBA16Float target with sparse 24-word
    // Y-plane FNV-1a fingerprint refresh for VtHost P3 pooled buffers.
    // ------------------------------------------------------------------------
    const uint64_t rawMtlFmt = static_cast<uint64_t>(desc.pixelFormat);
    const bool isBiPlanarYcbcrFourcc =
        (planeCount == 2u) &&
        (fourcc == 0x34323076U /* '420v' */ ||
         fourcc == 0x34323066U /* '420f' */ ||
         fourcc == 0x78343230U /* 'x420' */ ||
         fourcc == 0x78663230U /* 'xf20' */);
    const bool bindBiPlanarYCbCr =
        isBiPlanarYcbcrFourcc &&
        (plane == 0u) &&
        (rawMtlFmt == static_cast<uint64_t>(MTLPixelFormatInvalid) ||
         (rawMtlFmt >= 500ULL && rawMtlFmt <= 505ULL));
    if (bindBiPlanarYCbCr) {
        if (!state || !state->_hw ||
            (_usage & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite)) != 0U) {
            return nil;
        }
        const bool isP010 = (fourcc == 0x78343230U /* 'x420' */ ||
                             fourcc == 0x78663230U /* 'xf20' */);
        const NSUInteger yW = yPlaneW ? static_cast<NSUInteger>(yPlaneW) : _width;
        const NSUInteger yH = yPlaneH ? static_cast<NSUInteger>(yPlaneH) : _height;
        const NSUInteger uvW = uvPlaneW ? static_cast<NSUInteger>(uvPlaneW) : std::max<NSUInteger>(1U, (_width + 1U) >> 1U);
        const NSUInteger uvH = uvPlaneH ? static_cast<NSUInteger>(uvPlaneH) : std::max<NSUInteger>(1U, (_height + 1U) >> 1U);
        MTLTextureDescriptor *yDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(isP010 ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm)
                                                               width:yW height:yH mipmapped:NO];
        yDesc.storageMode = MTLStorageModeShared;
        yDesc.usage = MTLTextureUsageShaderRead;
        MTLTextureDescriptor *uvDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(isP010 ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm)
                                                               width:uvW height:uvH mipmapped:NO];
        uvDesc.storageMode = MTLStorageModeShared;
        uvDesc.usage = MTLTextureUsageShaderRead;
        NNVTexture *srcY = [[NNVTexture alloc] initWithState:state descriptor:yDesc iosurface:surface plane:0];
        NNVTexture *srcUV = [[NNVTexture alloc] initWithState:state descriptor:uvDesc iosurface:surface plane:1];
        if (!srcY || !srcUV || srcY->_bo.gpuVa == 0ULL || srcUV->_bo.gpuVa == 0ULL) {
            return nil;
        }

        const uint32_t surfId = IOSurfaceGetID(surface);
        const uint32_t w = static_cast<uint32_t>(_width);
        const uint32_t h = static_cast<uint32_t>(_height);
        const MTLPixelFormat rgbMtlFmt = isP010 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;

        NNVYcbcrRgbEntry *entry = nil;
        if (surfId != 0U) {
            os_unfair_lock_lock(&state->_ycbcrCacheLock);
            if (state->_ycbcrRgbCache) {
                const NSUInteger cnt = state->_ycbcrRgbCache.count;
                for (NSUInteger i = 0; i < cnt; ++i) {
                    NNVYcbcrRgbEntry *e = (NNVYcbcrRgbEntry *)state->_ycbcrRgbCache[i];
                    if (e->_surfId == surfId && e->_width == w && e->_height == h && e->_isP010 == isP010) {
                        entry = e;
                        if (i + 1U < cnt) {
                            [state->_ycbcrRgbCache removeObjectAtIndex:i];
                            [state->_ycbcrRgbCache addObject:e];
                        }
                        break;
                    }
                }
            }
            os_unfair_lock_unlock(&state->_ycbcrCacheLock);
        }

        if (!entry) {
            MTLTextureDescriptor *rgbDesc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:rgbMtlFmt width:w height:h mipmapped:NO];
            rgbDesc.storageMode = MTLStorageModeShared;
            rgbDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            NNVTexture *rgbTex = [[NNVTexture alloc] initWithState:state descriptor:rgbDesc];
            if (!rgbTex || rgbTex->_bo.gpuVa == 0ULL) {
                return nil;
            }
            entry = [[NNVYcbcrRgbEntry alloc] init];
            entry->_surfId = surfId;
            entry->_width = w;
            entry->_height = h;
            entry->_isP010 = isP010;
            entry->_rgbTex = rgbTex;
            entry->_lastSeed.store(0U, std::memory_order_relaxed);
            entry->_lastMatrixKey.store(0U, std::memory_order_relaxed);
            entry->_lastSampleHash.store(0ULL, std::memory_order_relaxed);
            entry->_lastRefreshCbSeq.store(0ULL, std::memory_order_relaxed);
            entry->_forceRefresh.store(true, std::memory_order_relaxed);
            entry->_hasConverted.store(false, std::memory_order_relaxed);
            if (surfId != 0U) {
                __attribute__((objc_precise_lifetime)) NSMutableArray *evicted = nil;
                os_unfair_lock_lock(&state->_ycbcrCacheLock);
                if (!state->_ycbcrRgbCache) {
                    state->_ycbcrRgbCache = [[NSMutableArray alloc] init];
                }
                [state->_ycbcrRgbCache addObject:entry];
                while (state->_ycbcrRgbCache.count > 16U) {
                    if (!evicted) evicted = [[NSMutableArray alloc] init];
                    [evicted addObject:state->_ycbcrRgbCache[0]];
                    [state->_ycbcrRgbCache removeObjectAtIndex:0];
                }
                os_unfair_lock_unlock(&state->_ycbcrCacheLock);
                evicted = nil;
            }
        }

        NNVTexture *rgbTex = entry->_rgbTex;
        _parentTexture = rgbTex;
        _ycbcrSourceY = srcY;
        _ycbcrSourceUV = srcUV;
        _ycbcrRgbEntry = entry;
        _pixelFormat = rgbMtlFmt;
        _ycbcrLogicalFormat = (rawMtlFmt >= 500ULL && rawMtlFmt <= 505ULL)
            ? desc.pixelFormat : (MTLPixelFormat)0;
        _swizzle12 = 0x1688U;
        _storageMode = rgbTex->_storageMode;
        _bytesPerRow = rgbTex->_bytesPerRow;
        _mipOffsets[0] = 0ULL;
        _mipRowBytes[0] = rgbTex->_mipRowBytes[0];
        _slicePitch = rgbTex->_slicePitch;
        _boOffset = rgbTex->_boOffset;
        _bo = rgbTex->_bo;
        _ownsBo = false;
        _cpuBase = rgbTex->_cpuBase;
        // Brand-new rgbTex has zero prior GPU readers -> run initial CSC now.
        // Cached surfId re-imports arm _forceRefresh=true and defer CSC to first GPU
        // bind/useResource/gpuResourceID so prior frame reads flush strictly ahead.
        if (!entry->_hasConverted.load(std::memory_order_acquire)) {
            nnv_refresh_ycbcr_rgb_texture(self, nil);
        } else {
            entry->_lastRefreshCbSeq.store(0ULL, std::memory_order_relaxed);
            entry->_forceRefresh.store(true, std::memory_order_release);
        }
        return self;
    }

    // ------------------------------------------------------------------------
    // Case 2: Display P3 Extended XR10 (552..555) IOSurface import.
    //  2a) Native 'RGhA'/'&w4a' FP16 IOSurface -> direct zero-copy import.
    //  2b) 'w30r'/'w40a' CAMetalLayer producer/WindowServer consumer -> zero-copy
    //      global WC 'RGhA' companion IOSurface tagged via CFSTR("NnvXr10Fp16Id").
    //  2c) Non-companion CPU/CoreImage CVPixelBuffer or ShaderWrite -> bit-exact
    //      0-ULP FP16<->XR10 shadow BO with seed-checked upload & commit writeback.
    // ------------------------------------------------------------------------
    const bool isXr10Mtl = nnv_is_xr10_mtl_format(_pixelFormat);
    const bool isNativeFp16Surf = (fourcc == 0x52476841U /* 'RGhA' */ ||
                                   fourcc == 0x26773461U /* '&w4a' */);
    if (isXr10Mtl && !isNativeFp16Surf) {
        const uint32_t surfId = IOSurfaceGetID(surface);
        const bool isXr10Fourcc = (fourcc == 0x77333072U /* 'w30r' */ ||
                                   fourcc == 0x77343061U /* 'w40a' */);
        if (state && state->_hw && planeCount <= 1u && plane == 0u && isXr10Fourcc &&
            _width == IOSurfaceGetWidth(surface) &&
            _height == IOSurfaceGetHeight(surface) &&
            surfId != 0U) {
            const bool wantRo = (_usage != MTLTextureUsageUnknown) &&
                                ((_usage & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite)) == 0U);
            const bool xr10CompProducerEligible =
                !wantRo &&
                (_usage == MTLTextureUsageUnknown ||
                 ((_usage & MTLTextureUsageRenderTarget) != 0U &&
                  (_usage & MTLTextureUsageShaderWrite) == 0U));
            const uint64_t compBpr64 = nnv_align_up(static_cast<uint64_t>(_width) * 8ULL, 128ULL);
            const uint64_t compBytes64 =
                (compBpr64 <= UINT32_MAX && static_cast<uint64_t>(_height) <= (UINT64_MAX / compBpr64))
                    ? (compBpr64 * static_cast<uint64_t>(_height)) : 0ULL;
            if (compBytes64 > 0ULL && compBytes64 <= (128ULL << 20U)) {
                const uint32_t compBpr = static_cast<uint32_t>(compBpr64);
                uint32_t pairedCompId = wantRo ? [state lookupCachedXr10CompanionIdForAnchorId:surfId] : 0U;
                if (pairedCompId == 0U) {
                    CFTypeRef compIdVal = IOSurfaceCopyValue(surface, CFSTR("NnvXr10Fp16Id"));
                    if (compIdVal) {
                        int64_t tmpId = 0;
                        if (CFGetTypeID(compIdVal) == CFNumberGetTypeID() &&
                            CFNumberGetValue((CFNumberRef)compIdVal, kCFNumberSInt64Type, &tmpId) &&
                            tmpId > 0 && tmpId <= static_cast<int64_t>(UINT32_MAX)) {
                            pairedCompId = static_cast<uint32_t>(tmpId);
                        }
                        CFRelease(compIdVal);
                    }
                }
                bool compBound = false;
                void *compCpuBase = nullptr;
                if (pairedCompId != 0U) {
                    IOSurfaceRef compSurf = [state copyCachedXr10CompanionSurfaceForAnchorId:surfId
                                                                                 companionId:pairedCompId];
                    if (!compSurf) compSurf = IOSurfaceLookup((IOSurfaceID)pairedCompId);
                    if (compSurf &&
                        IOSurfaceGetWidth(compSurf) == _width &&
                        IOSurfaceGetHeight(compSurf) == _height &&
                        IOSurfaceGetBytesPerElement(compSurf) == 8U &&
                        IOSurfaceGetBytesPerRow(compSurf) == compBpr &&
                        static_cast<uint64_t>(IOSurfaceGetAllocSize(compSurf)) >= compBytes64 &&
                        IOSurfaceLock(compSurf, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess) {
                        void *cb = IOSurfaceGetBaseAddress(compSurf);
                        const size_t ca = IOSurfaceGetAllocSize(compSurf);
                        IOSurfaceUnlock(compSurf, kIOSurfaceLockReadOnly, nullptr);
                        const uint64_t rawAddr = reinterpret_cast<uint64_t>(cb);
                        if (rawAddr != 0ULL && (rawAddr & 0xFFFULL) == 0ULL && ca >= compBytes64) {
                            const uint64_t alignedSz = nnv_align_up(static_cast<uint64_t>(ca), kNnvPageSize4k);
                            const NNVIoSurfaceBoKey ckey{pairedCompId, rawAddr, alignedSz};
                            if (nnv_iosurface_cache_enabled()) {
                                _ioSurfaceBoEntry = [state acquireIoSurfaceBoForSurface:compSurf
                                                                                    key:ckey
                                                                           prefaultBase:cb
                                                                          prefaultBytes:ca
                                                                                  outBo:&_bo];
                                if (_ioSurfaceBoEntry && _bo.handle != 0) {
                                    [state attachXr10AnchorSurface:surface
                                                           toEntry:_ioSurfaceBoEntry
                                                       companionId:pairedCompId
                                                          isWriter:!wantRo];
                                    _lastGrFence.store(_ioSurfaceBoEntry->lastGrFence, std::memory_order_relaxed);
                                    _lastCeFence.store(_ioSurfaceBoEntry->lastCeFence, std::memory_order_relaxed);
                                    compCpuBase = cb;
                                    compBound = true;
                                }
                            } else {
                                nnv_prefault_iosurface_range(compSurf, cb, ca);
                                os_unfair_lock_lock(&state->_lock);
                                compBound = [state importRange:rawAddr bytes:alignedSz out:&_bo];
                                os_unfair_lock_unlock(&state->_lock);
                                if (compBound) compCpuBase = cb;
                            }
                        }
                    } else if (!wantRo) {
                        IOSurfaceRemoveValue(surface, CFSTR("NnvXr10Fp16Id"));
                    }
                    if (compSurf) CFRelease(compSurf);
                }
                if (!compBound && xr10CompProducerEligible) {
                    NSDictionary *compProps = @{
                        (__bridge NSString *)kIOSurfaceWidth: @(_width),
                        (__bridge NSString *)kIOSurfaceHeight: @(_height),
                        (__bridge NSString *)kIOSurfaceBytesPerElement: @(8U),
                        (__bridge NSString *)kIOSurfaceBytesPerRow: @(compBpr),
                        (__bridge NSString *)kIOSurfaceAllocSize: @(compBytes64),
                        (__bridge NSString *)kIOSurfacePixelFormat: @(0x52476841U /* 'RGhA' */),
                        (__bridge NSString *)kIOSurfaceCacheMode: @(kIOMapWriteCombineCache),
                        @"IOSurfaceIsGlobal": @YES,
                    };
                    IOSurfaceRef compSurf = IOSurfaceCreate((__bridge CFDictionaryRef)compProps);
                    if (compSurf) {
                        const uint32_t newCompId = IOSurfaceGetID(compSurf);
                        void *cb = nullptr;
                        size_t ca = 0;
                        if (newCompId != 0U &&
                            IOSurfaceLock(compSurf, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess) {
                            cb = IOSurfaceGetBaseAddress(compSurf);
                            ca = IOSurfaceGetAllocSize(compSurf);
                            IOSurfaceUnlock(compSurf, kIOSurfaceLockReadOnly, nullptr);
                        }
                        const uint64_t rawAddr = reinterpret_cast<uint64_t>(cb);
                        if (rawAddr != 0ULL && (rawAddr & 0xFFFULL) == 0ULL && ca >= compBytes64) {
                            const uint64_t alignedSz = nnv_align_up(static_cast<uint64_t>(ca), kNnvPageSize4k);
                            const NNVIoSurfaceBoKey ckey{newCompId, rawAddr, alignedSz};
                            if (nnv_iosurface_cache_enabled()) {
                                _ioSurfaceBoEntry = [state acquireIoSurfaceBoForSurface:compSurf
                                                                                    key:ckey
                                                                           prefaultBase:cb
                                                                          prefaultBytes:ca
                                                                                  outBo:&_bo];
                                if (_ioSurfaceBoEntry && _bo.handle != 0) {
                                    [state attachXr10AnchorSurface:surface
                                                           toEntry:_ioSurfaceBoEntry
                                                       companionId:newCompId
                                                          isWriter:true];
                                    IOSurfaceSetValue(surface, CFSTR("NnvXr10Fp16Id"),
                                                      (__bridge CFNumberRef)@((int64_t)newCompId));
                                    compCpuBase = cb;
                                    compBound = true;
                                }
                            } else {
                                nnv_prefault_iosurface_range(compSurf, cb, ca);
                                os_unfair_lock_lock(&state->_lock);
                                compBound = [state importRange:rawAddr bytes:alignedSz out:&_bo];
                                os_unfair_lock_unlock(&state->_lock);
                                if (compBound) {
                                    IOSurfaceSetValue(surface, CFSTR("NnvXr10Fp16Id"),
                                                      (__bridge CFNumberRef)@((int64_t)newCompId));
                                    compCpuBase = cb;
                                }
                            }
                        }
                        CFRelease(compSurf);
                    }
                }
                if (compBound) {
                    _bytesPerRow = compBpr;
                    _mipOffsets[0] = 0ULL;
                    _mipRowBytes[0] = compBpr;
                    _slicePitch = compBytes64;
                    _boOffset = 0U;
                    _cpuBase = compCpuBase;
                    _ownsBo = true;
                    _isXr10Companion = true;
                    return self;
                }
            }
        }

        // Fallback: 0-ULP FP16<->XR10 shadow BO (128B-aligned RGBA16Float pitch).
        const uint32_t shadowPitch = static_cast<uint32_t>(nnv_align_up(static_cast<uint64_t>(_width) * 8ULL, 128ULL));
        const uint64_t shadowBytes = static_cast<uint64_t>(shadowPitch) * static_cast<uint64_t>(_height);
        bool shOk = false;
        if (state && shadowBytes > 0ULL) {
            os_unfair_lock_lock(&state->_lock);
            [state reapRetiredLocked];
            shOk = [state allocAndMapBo:shadowBytes flags:kNnvMemCoherent needCpu:true out:&_bo];
            os_unfair_lock_unlock(&state->_lock);
        }
        if (shOk && _bo.cpuMapped && _bo.cpuAddr != 0ULL) {
            _ownsBo = true;
            _cpuBase = reinterpret_cast<void *>(_bo.cpuAddr);
        } else {
            if (shOk && state && _bo.handle != 0) {
                os_unfair_lock_lock(&state->_lock);
                [state releaseBo:&_bo];
                os_unfair_lock_unlock(&state->_lock);
            }
            _cpuBase = calloc(1, static_cast<size_t>(shadowBytes));
            _ownsCpu = (_cpuBase != nullptr);
            _ownsBo = false;
        }
        _bytesPerRow = shadowPitch;
        _mipOffsets[0] = 0ULL;
        _mipRowBytes[0] = shadowPitch;
        _slicePitch = shadowBytes;
        _boOffset = 0U;
        _isXr10Shadow = true;
        _xr10OrigWidth = planeW ? planeW : _width;
        _xr10OrigHeight = planeH ? planeH : _height;
        _xr10OrigStride = stride ? stride : (_width * nnv_xr10_bytes_per_pixel(static_cast<uint16_t>(_pixelFormat)));
        _xr10OrigOffset = (surfBase && base &&
                           reinterpret_cast<uintptr_t>(base) >= reinterpret_cast<uintptr_t>(surfBase))
            ? static_cast<size_t>(reinterpret_cast<uintptr_t>(base) - reinterpret_cast<uintptr_t>(surfBase))
            : 0U;
        _xr10ShadowUploaded.store(false, std::memory_order_relaxed);
        _xr10ShadowSeed.store(0U, std::memory_order_relaxed);
        [self ensureXr10ShadowUploadedWithCmdBuf:nil];
        return self;
    }

    // Reconcile single-plane fourcc vs descriptor _pixelFormat and linear stride.
    if (planeCount == 0u && !isXr10Mtl) {
        const uint32_t descBpp = nnv_bytes_per_pixel(_pixelFormat);
        if ((fourcc == 'RGhA' || fourcc == 0x26773461U) && descBpp == 4U) {
            _pixelFormat = MTLPixelFormatRGBA16Float;
        } else if ((fourcc == 'BGRA' || fourcc == 0x26424741U) && descBpp == 8U && stride < _width * 8ULL) {
            _pixelFormat = MTLPixelFormatBGRA8Unorm;
        }
        const uint32_t effBpp = nnv_bytes_per_pixel(_pixelFormat);
        if (effBpp > 0U && stride < _width * static_cast<size_t>(effBpp)) {
            const size_t linStride = static_cast<size_t>(nnv_align_up(_width * static_cast<uint64_t>(effBpp), 64ULL));
            if (linStride > 0u && _height > 0u && linStride <= fullAlloc / _height) {
                stride = linStride;
                allocSz = stride * _height;
            }
        }
    }
    if (stride == 0) {
        stride = _width * nnv_bytes_per_pixel(_pixelFormat);
    }
    if (allocSz == 0) {
        allocSz = stride * _height;
    }
    _bytesPerRow = stride;
    _mipOffsets[0] = 0;
    _mipRowBytes[0] = static_cast<uint32_t>(stride);
    _slicePitch = static_cast<uint64_t>(stride) * _height;
    _cpuBase = base;

    if (state && base && allocSz > 0) {
        size_t prefaultLen = allocSz;
        if (surfBase && fullAlloc > 0u &&
            reinterpret_cast<uintptr_t>(base) >= reinterpret_cast<uintptr_t>(surfBase)) {
            const size_t baseOff = static_cast<size_t>(
                reinterpret_cast<uintptr_t>(base) - reinterpret_cast<uintptr_t>(surfBase));
            if (baseOff < fullAlloc && prefaultLen > fullAlloc - baseOff) {
                prefaultLen = fullAlloc - baseOff;
            }
        }
        // Align base down and end up to 4096B pages for NNV_SEL_IMPORT_USER_RANGE (multi-plane / odd-height IOSurfaces).
        uint64_t rawAddr = reinterpret_cast<uint64_t>(base);
        uint64_t alignedAddr = rawAddr & ~0xFFFULL;
        uint64_t pageDelta = rawAddr - alignedAddr;
        uint64_t alignedSz = nnv_align_up(allocSz + pageDelta, kNnvPageSize4k);
        bool ok = false;
        if (state->_hw && nnv_iosurface_cache_enabled()) {
            const NNVIoSurfaceBoKey key{IOSurfaceGetID(surface), alignedAddr, alignedSz};
            _ioSurfaceBoEntry = [state acquireIoSurfaceBoForSurface:surface
                                                                key:key
                                                       prefaultBase:base
                                                      prefaultBytes:prefaultLen
                                                              outBo:&_bo];
            ok = (_ioSurfaceBoEntry != nullptr && _bo.handle != 0);
            if (ok) {
                _lastGrFence.store(_ioSurfaceBoEntry->lastGrFence, std::memory_order_relaxed);
                _lastCeFence.store(_ioSurfaceBoEntry->lastCeFence, std::memory_order_relaxed);
            }
        } else {
            nnv_prefault_iosurface_range(surface, base, prefaultLen);
            os_unfair_lock_lock(&state->_lock);
            ok = [state importRange:alignedAddr bytes:alignedSz out:&_bo];
            os_unfair_lock_unlock(&state->_lock);
        }
        if (ok) {
            _boOffset = static_cast<NSUInteger>(pageDelta);
        }
        _ownsBo = ok;
        static std::atomic<uint32_t> sImpLog{0};
        if (sImpLog.fetch_add(1, std::memory_order_relaxed) < 8U) {
            nnv_klog("import IOSurface %lux%lu fourcc=0x%x stride=%lu sz=%lu aligned=%lu off=%lu ok=%d bo=%u va=0x%llx",
                     (unsigned long)_width, (unsigned long)_height, (unsigned)fourcc,
                     (unsigned long)_bytesPerRow, (unsigned long)allocSz, (unsigned long)alignedSz,
                     (unsigned long)pageDelta, ok ? 1 : 0, _bo.handle, (unsigned long long)_bo.gpuVa);
        }
    }
    return self;
}

- (instancetype)initViewFromTexture:(NNVTexture *)parent
                        pixelFormat:(MTLPixelFormat)fmt
                               type:(MTLTextureType)type
                             levels:(NSRange)levelRange
                             slices:(NSRange)sliceRange
                            swizzle:(uint32_t)childSwiz {
    self = [super init];
    if (!self || !parent) return nil;
    _state = parent->_state;
    _device = parent->_device;
    _parentTexture = parent;
    _textureType = type;
    if (parent->_ycbcrSourceY != nil) {
        const uint64_t reqRaw = static_cast<uint64_t>(fmt);
        if (fmt == MTLPixelFormatInvalid || (reqRaw >= 500ULL && reqRaw <= 505ULL)) {
            _pixelFormat = parent->_pixelFormat;
            _ycbcrLogicalFormat = (reqRaw >= 500ULL && reqRaw <= 505ULL) ? fmt : parent->_ycbcrLogicalFormat;
        } else {
            _pixelFormat = fmt;
            _ycbcrLogicalFormat = (MTLPixelFormat)0;
        }
        _ycbcrSourceY = parent->_ycbcrSourceY;
        _ycbcrSourceUV = parent->_ycbcrSourceUV;
        _ycbcrRgbEntry = parent->_ycbcrRgbEntry;
    } else {
        _pixelFormat = fmt;
    }
    _hasIosurfaceBacking = parent->_hasIosurfaceBacking;
    _isXr10Shadow = parent->_isXr10Shadow;
    _isXr10Companion = parent->_isXr10Companion;
    _storageMode = parent->_storageMode;
    _isBlockLinear = parent->_isBlockLinear;
    _gobHLog2 = parent->_gobHLog2;
    _gobDLog2 = parent->_gobDLog2;
    memcpy(_mipGobHLog2, parent->_mipGobHLog2, sizeof(_mipGobHLog2));
    memcpy(_mipWidthEl, parent->_mipWidthEl, sizeof(_mipWidthEl));
    memcpy(_mipAlignedRows, parent->_mipAlignedRows, sizeof(_mipAlignedRows));
    _rootWidth = parent->_rootWidth ? parent->_rootWidth : parent->_width;
    _rootHeight = parent->_rootHeight ? parent->_rootHeight : parent->_height;
    _rootDepth = parent->_rootDepth ? parent->_rootDepth : parent->_depth;
    _rootMipCount = parent->_rootMipCount ? parent->_rootMipCount : parent->_mipmapLevelCount;
    _rootArraySlices = parent->_rootArraySlices ? parent->_rootArraySlices : nnv_tex_total_slices(parent->_textureType, parent->_arrayLength);
    NSUInteger relLvl = (levelRange.location < parent->_mipmapLevelCount) ? levelRange.location : 0;
    NSUInteger lenLvl = (levelRange.length > 0 && relLvl + levelRange.length <= parent->_mipmapLevelCount)
        ? levelRange.length : std::max<NSUInteger>(1, parent->_mipmapLevelCount - relLvl);
    NSUInteger parentSlices = nnv_tex_total_slices(parent->_textureType, parent->_arrayLength);
    NSUInteger relSlc = (sliceRange.location < parentSlices) ? sliceRange.location : 0;
    NSUInteger lenSlc = (sliceRange.length > 0 && relSlc + sliceRange.length <= parentSlices)
        ? sliceRange.length : std::max<NSUInteger>(1, parentSlices - relSlc);
    _baseLevel = parent->_baseLevel + relLvl;
    _baseSlice = parent->_baseSlice + relSlc;
    _mipmapLevelCount = std::min<NSUInteger>(16, lenLvl);
    _width = std::max<NSUInteger>(1, _rootWidth >> _baseLevel);
    _height = std::max<NSUInteger>(1, _rootHeight >> _baseLevel);
    _depth = (type == MTLTextureType3D) ? std::max<NSUInteger>(1, _rootDepth >> _baseLevel) : 1U;
    _sampleCount = parent->_sampleCount;
    _arrayLength = (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray)
        ? std::max<NSUInteger>(1, lenSlc / 6U)
        : ((type == MTLTextureType2DArray || type == MTLTextureType1DArray) ? lenSlc : 1U);
    _usage = parent->_usage;
    memcpy(_mipOffsets, parent->_mipOffsets, sizeof(_mipOffsets));
    memcpy(_mipRowBytes, parent->_mipRowBytes, sizeof(_mipRowBytes));
    if (_isBlockLinear &&
        (nnv_bytes_per_pixel(fmt) != nnv_bytes_per_pixel(parent->_pixelFormat) ||
         nnv_is_bc_format(fmt) != nnv_is_bc_format(parent->_pixelFormat))) {
        const uint32_t bpp = std::max<uint32_t>(1U, nnv_bytes_per_pixel(fmt));
        const bool isBc = nnv_is_bc_format(fmt);
        for (NSUInteger m = 0; m < 16U; ++m) {
            if (_mipRowBytes[m] > 0U) {
                _mipWidthEl[m] = isBc ? ((_mipRowBytes[m] / bpp) * 4U) : (_mipRowBytes[m] / bpp);
            }
        }
    }
    _slicePitch = parent->_slicePitch;
    _bytesPerRow = (_baseLevel < 16 && _mipRowBytes[_baseLevel]) ? _mipRowBytes[_baseLevel] : parent->_bytesPerRow;
    _swizzle12 = nnv_compose_swizzle12(parent->_swizzle12, childSwiz);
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
    // XR10 formats (552..555) are backed by 8 B/px RGBA16Float internally while BGR10_XR
    // exposes 4 B/px to callers; reject linear buffer-backed views to prevent stride mismatch.
    if (nnv_is_xr10_mtl_format(desc.pixelFormat)) return nil;
    _state = buf->_state;
    _device = buf->_device;
    _parentBuffer = buf;
    _textureType = desc.textureType;
    _pixelFormat = desc.pixelFormat;
    _storageMode = [buf storageMode];
    _width = std::max<NSUInteger>(1, desc.width);
    _height = std::max<NSUInteger>(1, desc.height);
    _depth = std::max<NSUInteger>(1, desc.depth);
    _mipmapLevelCount = 1;
    _sampleCount = std::max<NSUInteger>(1, desc.sampleCount);
    _arrayLength = std::max<NSUInteger>(1, desc.arrayLength);
    _usage = desc.usage;
    _baseLevel = 0;
    _baseSlice = 0;
    _rootWidth = _width;
    _rootHeight = _height;
    _rootDepth = _depth;
    _rootMipCount = 1;
    _rootArraySlices = nnv_tex_total_slices(_textureType, _arrayLength);
    _swizzle12 = nnv_swizzle_for_desc(desc);
    _writeGen = 1ULL;
    _bytesPerRow = bytesPerRow;
    _mipOffsets[0] = 0;
    _mipRowBytes[0] = static_cast<uint32_t>(bytesPerRow);
    _slicePitch = static_cast<uint64_t>(bytesPerRow) * _height;
    _boOffset = buf->_boOffset + offset;
    _bo = buf->_bo;
    _ownsBo = false;
    uint8_t *base = static_cast<uint8_t *>([buf contents]);
    _cpuBase = base ? (base + offset) : nullptr;
    return self;
}

- (void)dealloc {
    id<MTLHeap> h = _heap;
    if (h && !_aliasable && _heapAllocSize > 0U && [h respondsToSelector:@selector(_reclaimAliasableRangeOffset:size:)]) {
        [(id<NNVHeapReclaimSPI>)h _reclaimAliasableRangeOffset:_boOffset size:_heapAllocSize];
    }
    if (_state && _primaryTicSlot != 0U) {
        if (!_useTransientTic) {
            [_state retirePrimaryTicSlot:_primaryTicSlot];
        }
        _primaryTicSlot = 0U;
    }
    if (_state && (_ztShadowBo.handle != 0 || _fbSnapBo.handle != 0 || _blShadowBo.handle != 0 || _pitchShadowBo.handle != 0 || (_hasRtShadow && _rtShadowBo.handle != 0))) {
        os_unfair_lock_lock(&_state->_lock);
        if (_ztShadowBo.handle != 0) [_state releaseBo:&_ztShadowBo];
        if (_fbSnapBo.handle != 0) [_state releaseBo:&_fbSnapBo];
        if (_blShadowBo.handle != 0) [_state releaseBo:&_blShadowBo];
        if (_pitchShadowBo.handle != 0) [_state releaseBo:&_pitchShadowBo];
        if (_hasRtShadow && _rtShadowBo.handle != 0) {
            [_state releaseBo:&_rtShadowBo];
            _hasRtShadow = false;
        }
        os_unfair_lock_unlock(&_state->_lock);
    }
    if (_ioSurfaceBoEntry) {
        auto entry = std::move(_ioSurfaceBoEntry);
        memset(&_bo, 0, sizeof(_bo));
        _ownsBo = false;
        if (_state) {
            [_state releaseIoSurfaceBoEntry:std::move(entry)
                                lastGrFence:_lastGrFence.load(std::memory_order_acquire)
                                lastCeFence:_lastCeFence.load(std::memory_order_acquire)];
        }
    } else if (_ownsBo && _state && _bo.handle != 0) {
        os_unfair_lock_lock(&_state->_lock);
        [_state releaseBo:&_bo
              lastGrFence:_lastGrFence.load(std::memory_order_acquire)
              lastCeFence:_lastCeFence.load(std::memory_order_acquire)];
        os_unfair_lock_unlock(&_state->_lock);
    }
    if (_ownsCpu && _cpuBase) {
        free(_cpuBase);
    }
    _ycbcrSourceY = nil;
    _ycbcrSourceUV = nil;
    _ycbcrRgbEntry = nil;
    if (_iosurface) {
        CFRelease(_iosurface);
        _iosurface = nullptr;
    }
}

- (uint64_t)byteOffsetForLevel:(NSUInteger)level slice:(NSUInteger)slice {
    NSUInteger absLvl = std::min<NSUInteger>(15, _baseLevel + level);
    NSUInteger absSlc = _baseSlice + slice;
    if (_textureType == MTLTextureType3D) {
        uint64_t rows = _isBlockLinear
            ? static_cast<uint64_t>(_mipAlignedRows[absLvl])
            : static_cast<uint64_t>(nnv_row_count_for_mip(_pixelFormat, std::max<NSUInteger>(1, _rootHeight >> absLvl)));
        return _mipOffsets[absLvl] + static_cast<uint64_t>(_mipRowBytes[absLvl]) * rows * slice;
    }
    return absSlc * _slicePitch + _mipOffsets[absLvl];
}
- (uint32_t)rowBytesForLevel:(NSUInteger)level {
    NSUInteger absLvl = std::min<NSUInteger>(15, _baseLevel + level);
    return _mipRowBytes[absLvl] ? _mipRowBytes[absLvl] : static_cast<uint32_t>(_bytesPerRow);
}
- (uint64_t)gpuVaForLevel:(NSUInteger)level slice:(NSUInteger)slice {
    if (!_bo.gpuVa) return 0ULL;
    return _bo.gpuVa + _boOffset + [self byteOffsetForLevel:level slice:slice];
}
- (uint64_t)effectiveGpuVa { return [self gpuVaForLevel:0 slice:0]; }
- (uint32_t)effectiveSlicePitch {
    if (_textureType == MTLTextureType3D) {
        NSUInteger absLvl = std::min<NSUInteger>(15, _baseLevel);
        uint32_t rows = _isBlockLinear
            ? _mipAlignedRows[absLvl]
            : nnv_row_count_for_mip(_pixelFormat, _height);
        return static_cast<uint32_t>([self rowBytesForLevel:0] * rows);
    }
    return static_cast<uint32_t>(_slicePitch);
}
- (uint32_t)effectiveLayerCount {
    if (_textureType == MTLTextureType3D) {
        return static_cast<uint32_t>(std::max<NSUInteger>(1, _depth));
    }
    return static_cast<uint32_t>(nnv_tex_total_slices(_textureType, _arrayLength));
}
- (bool)needsRenderTargetShadow {
    if (_isBlockLinear) return false;
    uint64_t va = [self effectiveGpuVa];
    return ((va & 127ULL) != 0ULL) || ((_bytesPerRow & 127ULL) != 0ULL);
}
- (NNVTexture *)rootTexture {
    NNVTexture *cur = self;
    while (cur->_parentTexture) cur = cur->_parentTexture;
    return cur;
}
- (void)markModified {
    NNVTexture *root = [self rootTexture];
    if (root->_isBlockLinear) return;
    __atomic_fetch_add(&root->_writeGen, 1ULL, __ATOMIC_RELEASE);
}
- (bool)ensureFbSnapForWidth:(uint32_t)w height:(uint32_t)h {
    if (!_state || w == 0U || h == 0U) return false;
    uint32_t bpp = nnv_bytes_per_pixel(_pixelFormat);
    uint32_t pitch = static_cast<uint32_t>(nnv_align_up(static_cast<uint64_t>(w) * bpp, 128ULL));
    uint64_t need = static_cast<uint64_t>(pitch) * h;
    if (_fbSnapBo.handle != 0 && _fbSnapBo.bytes >= need && _fbSnapPitch == pitch) return true;
    os_unfair_lock_lock(&_state->_lock);
    NnvBoAlloc nb = {};
    bool ok = [_state allocAndMapBo:need flags:kNnvMemCoherent needCpu:false out:&nb];
    if (ok) {
        if (_fbSnapBo.handle != 0) [_state releaseBo:&_fbSnapBo];
        _fbSnapBo = nb;
        _fbSnapPitch = pitch;
    }
    os_unfair_lock_unlock(&_state->_lock);
    return ok;
}
- (bool)ensurePitchShadowSyncedOnRoot:(NNVTexture *)root isXr10:(bool)isXr10 cmdBuf:(NNVCommandBuffer *)cmdBuf {
    if (!_state || !root || !root->_cpuBase) return false;
    const uint32_t w = static_cast<uint32_t>(std::max<NSUInteger>(1, root->_width));
    const uint32_t h = static_cast<uint32_t>(std::max<NSUInteger>(1, root->_height));
    const uint32_t dstBpp = isXr10 ? 8U : nnv_bytes_per_pixel(root->_pixelFormat);
    const uint32_t dstPitch = static_cast<uint32_t>(nnv_align_up(static_cast<uint64_t>(w) * dstBpp, 64ULL));
    const uint64_t need = static_cast<uint64_t>(dstPitch) * h;
    if (root->_pitchShadowBo.handle == 0 || root->_pitchShadowBo.bytes < need || root->_pitchShadowPitch != dstPitch) {
        os_unfair_lock_lock(&_state->_lock);
        NnvBoAlloc nb = {};
        bool ok = [_state allocAndMapBo:need flags:kNnvMemCoherent needCpu:true out:&nb];
        if (ok) {
            if (root->_pitchShadowBo.handle != 0) [_state releaseBo:&root->_pitchShadowBo];
            root->_pitchShadowBo = nb;
            root->_pitchShadowPitch = dstPitch;
            root->_shadowSyncedGen = 0ULL;
            root->_hasShadowSyncedSeed = false;
        }
        os_unfair_lock_unlock(&_state->_lock);
        if (!ok) return false;
    }
    const uint64_t curGen = __atomic_load_n(&root->_writeGen, __ATOMIC_ACQUIRE);
    const uint32_t curSeed = root->_iosurface ? IOSurfaceGetSeed(root->_iosurface) : 0U;
    if (root->_shadowSyncedGen >= curGen &&
        (!root->_iosurface || (root->_hasShadowSyncedSeed && root->_shadowSyncedSeed == curSeed))) {
        return true;
    }
    if (root->_bo.handle != 0) {
        if (cmdBuf) nnv_cb_flush_gr_batch(cmdBuf);
        [_state waitAllPendingTimeoutMs:500U];
        [_state syncBo:&root->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
    }
    const uint32_t srcPitch = static_cast<uint32_t>(root->_bytesPerRow);
    const uint8_t *src = static_cast<const uint8_t *>(root->_cpuBase);
    uint8_t *dst = reinterpret_cast<uint8_t *>(root->_pitchShadowBo.cpuAddr);
    if (!dst) return false;
    if (isXr10) {
        nnv_xr10_upload_plane(dst, dstPitch, w, h, src, srcPitch, static_cast<uint16_t>(root->_pixelFormat));
    } else {
        const size_t copyBytes = std::min<size_t>(static_cast<size_t>(w) * dstBpp, std::min<size_t>(srcPitch, dstPitch));
        for (uint32_t y = 0; y < h; ++y) {
            memcpy(dst + static_cast<size_t>(y) * dstPitch, src + static_cast<size_t>(y) * srcPitch, copyBytes);
        }
    }
    __asm__ volatile("dsb sy" ::: "memory");
    [_state syncBo:&root->_pitchShadowBo flags:NNV_SYNC_FLAG_FOR_GPU];
    root->_shadowSyncedGen = curGen;
    if (root->_iosurface) {
        root->_shadowSyncedSeed = curSeed;
        root->_hasShadowSyncedSeed = true;
    }
    return true;
}
- (bool)ensureBlockLinearShadowSyncedOnRoot:(NNVTexture *)root cmdBuf:(NNVCommandBuffer *)cmdBuf {
    if (!_state || !root) return false;
    const NSUInteger mips = std::min<NSUInteger>(16, std::max<NSUInteger>(1, root->_rootMipCount ? root->_rootMipCount : root->_mipmapLevelCount));
    const NSUInteger slices = std::max<NSUInteger>(1, root->_rootArraySlices ? root->_rootArraySlices : nnv_tex_total_slices(root->_textureType, root->_arrayLength));
    const bool is3d = (root->_textureType == MTLTextureType3D);
    const bool isBc = nnv_is_bc_format(root->_pixelFormat);
    uint64_t sliceBytes = 0ULL;
    uint64_t mipOffs[16] = {};
    for (NSUInteger m = 0; m < mips; ++m) {
        NSUInteger mw = std::max<NSUInteger>(1, root->_rootWidth >> m);
        NSUInteger mh = std::max<NSUInteger>(1, root->_rootHeight >> m);
        NSUInteger md = is3d ? std::max<NSUInteger>(1, root->_rootDepth >> m) : 1U;
        uint32_t wb = nnv_row_bytes_for_mip(root->_pixelFormat, mw);
        uint32_t hr = nnv_row_count_for_mip(root->_pixelFormat, mh);
        mipOffs[m] = sliceBytes;
        sliceBytes += nnv_ffi_gob_level_size_bytes(wb, hr, static_cast<uint32_t>(md));
    }
    const uint64_t totalBytes = is3d ? sliceBytes : (sliceBytes * slices);
    if (totalBytes == 0ULL) return false;
    if (root->_blShadowBo.handle == 0 || root->_blShadowBo.bytes < totalBytes) {
        os_unfair_lock_lock(&_state->_lock);
        NnvBoAlloc nb = {};
        const uint32_t blFlags = kNnvMemCoherent | NNV_MEM_FLAG_PTE_KIND(NNV_PTE_KIND_GENERIC_MEMORY);
        bool ok = [_state allocAndMapBo:totalBytes flags:blFlags needCpu:true out:&nb];
        if (ok) {
            if (root->_blShadowBo.handle != 0) [_state releaseBo:&root->_blShadowBo];
            root->_blShadowBo = nb;
            root->_blSliceStride = sliceBytes;
            memcpy(root->_blMipOffsets, mipOffs, sizeof(mipOffs));
            root->_shadowSyncedGen = 0ULL;
            root->_hasShadowSyncedSeed = false;
        }
        os_unfair_lock_unlock(&_state->_lock);
        if (!ok) return false;
    }
    const uint64_t curGen = __atomic_load_n(&root->_writeGen, __ATOMIC_ACQUIRE);
    const uint32_t curSeed = root->_iosurface ? IOSurfaceGetSeed(root->_iosurface) : 0U;
    if (root->_shadowSyncedGen >= curGen &&
        (!root->_iosurface || (root->_hasShadowSyncedSeed && root->_shadowSyncedSeed == curSeed))) {
        return true;
    }
    // GPU Copy Engine fast path: pitch-linear -> Turing/Ampere blocklinear GOB tiling
    // directly in VRAM with zero CPU waitAllPendingTimeoutMs stall and zero CPU packing.
    if (cmdBuf && _state->_hasCeCh && !isBc && !is3d && nnv_gpu_bl_shadow_enabled() &&
        root->_bo.gpuVa != 0ULL && root->_blShadowBo.gpuVa != 0ULL) {
        if (root->_bo.handle != 0 && [root storageMode] != MTLStorageModePrivate) {
            [_state syncBo:&root->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        const uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        NnvCeBlCopyDesc descs[24];
        uint32_t batchCount = 0U;
        bool ceOk = true;
        auto flushCeBatch = [&]() -> bool {
            if (batchCount == 0U) return true;
            const uint32_t cnt = batchCount;
            const NnvCeBlCopyDesc *dp = descs;
            batchCount = 0U;
            return nnv_cb_submit_ce(cmdBuf, ^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
                return nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                    words, 512, clsCe, dp, cnt, semVa, semVal, outCount) == 0;
            });
        };
        for (NSUInteger s = 0; s < slices && ceOk; ++s) {
            for (NSUInteger m = 0; m < mips && ceOk; ++m) {
                NSUInteger mw = std::max<NSUInteger>(1, root->_rootWidth >> m);
                NSUInteger mh = std::max<NSUInteger>(1, root->_rootHeight >> m);
                uint32_t wb = nnv_row_bytes_for_mip(root->_pixelFormat, mw);
                uint32_t hr = nnv_row_count_for_mip(root->_pixelFormat, mh);
                uint32_t srcPitch = [root rowBytesForLevel:m];
                uint32_t dstPitch = static_cast<uint32_t>(nnv_align_up(wb, 64ULL));
                uint64_t srcVa = [root gpuVaForLevel:m slice:s];
                uint64_t dstVa = root->_blShadowBo.gpuVa + s * sliceBytes + mipOffs[m];
                if (wb == 0U || hr == 0U || srcPitch == 0U || srcVa == 0ULL) {
                    ceOk = false;
                    break;
                }
                NnvCeBlCopyDesc d = {};
                d.src_va = srcVa;
                d.src_pitch = srcPitch;
                d.src_is_bl = 0;
                d.src_height = hr;
                d.dst_va = dstVa;
                d.dst_pitch = dstPitch;
                d.dst_is_bl = 1;
                d.dst_height = hr;
                d.row_bytes = wb;
                d.rows = hr;
                d.gob_h_log2 = 0U;
                descs[batchCount++] = d;
                if (batchCount == 24U) {
                    ceOk = flushCeBatch();
                }
            }
        }
        if (ceOk && flushCeBatch()) {
            root->_shadowSyncedGen = curGen;
            if (root->_iosurface) {
                root->_shadowSyncedSeed = curSeed;
                root->_hasShadowSyncedSeed = true;
            }
            return true;
        }
    }
    if (!root->_cpuBase) return false;
    if (cmdBuf) nnv_cb_flush_gr_batch(cmdBuf);
    if (root->_bo.handle != 0) {
        [_state waitAllPendingTimeoutMs:500U];
        [_state syncBo:&root->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
    }
    uint8_t *dstBase = reinterpret_cast<uint8_t *>(root->_blShadowBo.cpuAddr);
    const uint8_t *srcBase = static_cast<const uint8_t *>(root->_cpuBase);
    if (!dstBase || !srcBase) return false;
    for (NSUInteger s = 0; s < (is3d ? 1U : slices); ++s) {
        for (NSUInteger m = 0; m < mips; ++m) {
            NSUInteger mw = std::max<NSUInteger>(1, root->_rootWidth >> m);
            NSUInteger mh = std::max<NSUInteger>(1, root->_rootHeight >> m);
            NSUInteger md = is3d ? std::max<NSUInteger>(1, root->_rootDepth >> m) : 1U;
            uint32_t wb = nnv_row_bytes_for_mip(root->_pixelFormat, mw);
            uint32_t hr = nnv_row_count_for_mip(root->_pixelFormat, mh);
            uint32_t srcPitch = [root rowBytesForLevel:m];
            uint64_t lvlSliceBytes = nnv_ffi_gob_level_size_bytes(wb, hr, 1U);
            for (NSUInteger z = 0; z < md; ++z) {
                const uint8_t *srcSlice = srcBase + [root byteOffsetForLevel:m slice:(is3d ? z : s)];
                uint8_t *dstSlice = dstBase + (is3d ? 0ULL : s * sliceBytes) + mipOffs[m] + z * lvlSliceBytes;
                (void)nnv_ffi_pack_gob_turing_2d(srcSlice, srcPitch, wb, hr, dstSlice, static_cast<size_t>(lvlSliceBytes));
            }
        }
    }
    __asm__ volatile("dsb sy" ::: "memory");
    [_state syncBo:&root->_blShadowBo flags:NNV_SYNC_FLAG_FOR_GPU];
    root->_shadowSyncedGen = curGen;
    if (root->_iosurface) {
        root->_shadowSyncedSeed = curSeed;
        root->_hasShadowSyncedSeed = true;
    }
    return true;
}
- (bool)canDirectPitch {
    if (_isBlockLinear) return false;
    const bool isBc = nnv_is_bc_format(_pixelFormat);
    const bool isBuf = (_textureType == MTLTextureTypeTextureBuffer);
    if (isBuf || isBc) return false;
    const NSUInteger viewSlices = nnv_tex_total_slices(_textureType, _arrayLength);
    const bool isSimple2d = (_textureType == MTLTextureType1D ||
                             _textureType == MTLTextureType2D ||
                             _textureType == MTLTextureType2DMultisample) &&
                            _mipmapLevelCount <= 1U &&
                            viewSlices <= 1U;
    if (!isSimple2d) return false;
    const uint64_t directVa = [self gpuVaForLevel:0 slice:0];
    const uint32_t directPitch = [self rowBytesForLevel:0];
    return directVa != 0ULL && ((directVa & 31ULL) == 0ULL) && ((directPitch & 31ULL) == 0ULL);
}
- (bool)needsCpuShadowSync {
    NNVTexture *root = [self rootTexture];
    if (!root || root->_isBlockLinear || !root->_cpuBase || root->_bo.handle == 0) return false;
    const bool isBc = nnv_is_bc_format(_pixelFormat);
    const bool isBuf = (_textureType == MTLTextureTypeTextureBuffer);
    if (isBuf) return false;
    const NSUInteger viewSlices = nnv_tex_total_slices(_textureType, _arrayLength);
    const bool isSimple2d = (_textureType == MTLTextureType1D ||
                             _textureType == MTLTextureType2D ||
                             _textureType == MTLTextureType2DMultisample) &&
                            _mipmapLevelCount <= 1U &&
                            viewSlices <= 1U &&
                            !isBc;
    const uint64_t directVa = [self gpuVaForLevel:0 slice:0];
    const uint32_t directPitch = [self rowBytesForLevel:0];
    const bool canDirectPitch = isSimple2d && directVa != 0ULL &&
                                ((directVa & 31ULL) == 0ULL) && ((directPitch & 31ULL) == 0ULL);
    if (canDirectPitch) return false;
    const uint64_t curGen = __atomic_load_n(&root->_writeGen, __ATOMIC_ACQUIRE);
    if (root->_shadowSyncedGen < curGen) return true;
    if (root->_iosurface) {
        return !root->_hasShadowSyncedSeed ||
               root->_shadowSyncedSeed != IOSurfaceGetSeed(root->_iosurface);
    }
    return false;
}
- (uint32_t)ensureHardwareTicSlot {
    return [self ensureHardwareTicSlotWithCmdBuf:nil];
}
- (uint32_t)ensureHardwareTicSlotWithCmdBuf:(NNVCommandBuffer *)cmdBuf {
    if (!_state) return 0U;
    (void)[_state ensureHwRuntime];
    if (!_state->_ticPoolBo.cpuMapped) return 0U;
    NNVTexture *root = [self rootTexture];
    if (_primaryTicSlot == 0U) {
        if (_useTransientTic && cmdBuf) {
            os_unfair_lock_lock(&_state->_lock);
            const bool nearWrap = (_state->_ticTransientCursor >= _state->_ticPoolEntries);
            os_unfair_lock_unlock(&_state->_lock);
            if (nearWrap) {
                nnv_cb_flush_gr_batch(cmdBuf);
            }
        }
        _primaryTicSlot = _useTransientTic ? [_state allocTransientTicSlot] : [_state allocPrimaryTicSlot];
        if (_primaryTicSlot == 0U) return 0U;
        _ticSyncedGen = 0ULL;
        _ticSyncedVa = 0ULL;
        _hasTicSyncedSeed = false;
    }
    const uint32_t cls3d = _state->_caps.class_3d ? _state->_caps.class_3d : kNnvClass3d;
    const bool isBc = nnv_is_bc_format(_pixelFormat);
    const bool isBuf = (_textureType == MTLTextureTypeTextureBuffer);
    const NSUInteger viewSlices = nnv_tex_total_slices(_textureType, _arrayLength);
    const bool isSimple2d = (_textureType == MTLTextureType1D ||
                             _textureType == MTLTextureType2D ||
                             _textureType == MTLTextureType2DMultisample) &&
                            _mipmapLevelCount <= 1U &&
                            viewSlices <= 1U &&
                            !isBc;
    const uint64_t directVa = [self gpuVaForLevel:0 slice:0];
    const uint32_t directPitch = [self rowBytesForLevel:0];
    const bool canDirectPitch = !root->_isBlockLinear && isSimple2d && directVa != 0ULL &&
                                ((directVa & 31ULL) == 0ULL) && ((directPitch & 31ULL) == 0ULL);

    NnvTicParams tp = {};
    tp.class_3d = cls3d;
    tp.swizzle12 = _swizzle12 ? _swizzle12 : 0x1688U;
    tp.sample_count = static_cast<uint32_t>(std::max<NSUInteger>(1, _sampleCount));

    const uint64_t rootGen = __atomic_load_n(&root->_writeGen, __ATOMIC_ACQUIRE);
    const uint32_t rootSeed = root->_iosurface ? IOSurfaceGetSeed(root->_iosurface) : 0U;
    bool needWrite = !root->_isBlockLinear &&
                     ((_ticSyncedGen < rootGen) ||
                      (root->_iosurface && (!_hasTicSyncedSeed || _ticSyncedSeed != rootSeed)));

    if (isBuf) {
        tp.mtl_pixel_format = static_cast<uint32_t>(_pixelFormat);
        tp.tex_kind = NNV_TEX_KIND_1D_BUFFER;
        tp.nv_tex_type = NNV_NV_TEX_TYPE_ONE_D_BUFFER;
        tp.gpu_va = directVa;
        tp.width = static_cast<uint32_t>(std::max<NSUInteger>(1, _width));
        tp.height = 1U;
        tp.depth_or_layers = 1U;
        tp.num_mips = 1U;
        tp.total_image_mips = 1U;
    } else if (root->_isBlockLinear) {
        if (root->_bo.gpuVa == 0ULL) return 0U;
        const uint32_t totalMips = static_cast<uint32_t>(std::min<NSUInteger>(
            16, std::max<NSUInteger>(1, root->_rootMipCount ? root->_rootMipCount : root->_mipmapLevelCount)));
        const uint32_t blSlices = (_textureType == MTLTextureType3D)
            ? static_cast<uint32_t>(std::max<NSUInteger>(1, root->_rootDepth))
            : static_cast<uint32_t>(nnv_tex_total_slices(_textureType, _arrayLength));
        const bool singleMip2d = (_textureType == MTLTextureType2D && _mipmapLevelCount <= 1U && totalMips <= 1U);
        tp.mtl_pixel_format = static_cast<uint32_t>(_pixelFormat);
        tp.tex_kind = NNV_TEX_KIND_BLOCKLINEAR;
        tp.nv_tex_type = nnv_nv_tex_type(_textureType, singleMip2d);
        tp.gpu_va = root->_bo.gpuVa + root->_boOffset +
                    ((_textureType == MTLTextureType3D) ? 0ULL : (_baseSlice * root->_slicePitch));
        tp.width = static_cast<uint32_t>(std::max<NSUInteger>(1, root->_rootWidth));
        tp.height = static_cast<uint32_t>(std::max<NSUInteger>(1, root->_rootHeight));
        tp.depth_or_layers = blSlices;
        tp.base_mip = static_cast<uint32_t>(_baseLevel);
        tp.num_mips = static_cast<uint32_t>(std::max<NSUInteger>(1, _mipmapLevelCount));
        tp.total_image_mips = totalMips;
        tp.gob_h_log2 = root->_gobHLog2;
        tp.gob_d_log2 = root->_gobDLog2;
        needWrite = (tp.gpu_va != _ticSyncedVa);
    } else if (canDirectPitch) {
        tp.mtl_pixel_format = static_cast<uint32_t>(_pixelFormat);
        tp.tex_kind = NNV_TEX_KIND_2D_PITCH;
        tp.nv_tex_type = NNV_NV_TEX_TYPE_TWO_D_NO_MIP;
        tp.gpu_va = directVa;
        tp.pitch_bytes = directPitch;
        tp.width = static_cast<uint32_t>(std::max<NSUInteger>(1, _width));
        tp.height = static_cast<uint32_t>(std::max<NSUInteger>(1, _height));
        tp.depth_or_layers = 1U;
        tp.num_mips = 1U;
        tp.total_image_mips = 1U;
    } else if (isSimple2d && [self ensurePitchShadowSyncedOnRoot:root isXr10:false cmdBuf:cmdBuf]) {
        tp.mtl_pixel_format = static_cast<uint32_t>(_pixelFormat);
        tp.tex_kind = NNV_TEX_KIND_2D_PITCH;
        tp.nv_tex_type = NNV_NV_TEX_TYPE_TWO_D_NO_MIP;
        tp.gpu_va = root->_pitchShadowBo.gpuVa;
        tp.pitch_bytes = root->_pitchShadowPitch;
        tp.width = static_cast<uint32_t>(std::max<NSUInteger>(1, root->_width));
        tp.height = static_cast<uint32_t>(std::max<NSUInteger>(1, root->_height));
        tp.depth_or_layers = 1U;
        tp.num_mips = 1U;
        tp.total_image_mips = 1U;
        if (tp.gpu_va != _ticSyncedVa) needWrite = true;
    } else if ([self ensureBlockLinearShadowSyncedOnRoot:root cmdBuf:cmdBuf]) {
        const uint32_t totalMips = static_cast<uint32_t>(std::min<NSUInteger>(16, std::max<NSUInteger>(1, root->_rootMipCount ? root->_rootMipCount : root->_mipmapLevelCount)));
        const uint32_t blSlices = (_textureType == MTLTextureType3D)
            ? static_cast<uint32_t>(std::max<NSUInteger>(1, root->_rootDepth))
            : static_cast<uint32_t>(nnv_tex_total_slices(_textureType, _arrayLength));
        const bool singleMip2d = (_textureType == MTLTextureType2D && _mipmapLevelCount <= 1U && totalMips <= 1U);
        tp.mtl_pixel_format = static_cast<uint32_t>(_pixelFormat);
        tp.tex_kind = NNV_TEX_KIND_BLOCKLINEAR;
        tp.nv_tex_type = nnv_nv_tex_type(_textureType, singleMip2d);
        tp.gpu_va = root->_blShadowBo.gpuVa + ((_textureType == MTLTextureType3D) ? 0ULL : (_baseSlice * root->_blSliceStride));
        tp.width = static_cast<uint32_t>(std::max<NSUInteger>(1, root->_rootWidth));
        tp.height = static_cast<uint32_t>(std::max<NSUInteger>(1, root->_rootHeight));
        tp.depth_or_layers = blSlices;
        tp.base_mip = static_cast<uint32_t>(_baseLevel);
        tp.num_mips = static_cast<uint32_t>(std::max<NSUInteger>(1, _mipmapLevelCount));
        tp.total_image_mips = totalMips;
        tp.gob_h_log2 = 0U;
        tp.gob_d_log2 = 0U;
        if (tp.gpu_va != _ticSyncedVa) needWrite = true;
    } else {
        return 0U;
    }

    if (needWrite || _ticSyncedGen == 0ULL || tp.gpu_va != _ticSyncedVa) {
        uint32_t words[8] = {};
        if (nnv_ffi_encode_tic(&tp, words) == 0) {
            [_state writeTicSlot:_primaryTicSlot words:words];
            _ticSyncedGen = rootGen;
            _ticSyncedVa = tp.gpu_va;
            if (root->_iosurface) {
                _ticSyncedSeed = rootSeed;
                _hasTicSyncedSeed = true;
            }
        }
    }
    return _primaryTicSlot;
}
- (void)refreshTicIfAllocated {
    if (_primaryTicSlot != 0U) {
        (void)[self ensureHardwareTicSlot];
    }
}
- (void)ensureXr10ShadowUploadedWithCmdBuf:(NNVCommandBuffer *)cmdBuf {
    NNVTexture *root = [self rootTexture];
    if (!root || !root->_isXr10Shadow || !root->_iosurface || !root->_cpuBase || !root->_state) return;
    const uint32_t curSeed = IOSurfaceGetSeed(root->_iosurface);
    if (__builtin_expect(root->_xr10ShadowUploaded.load(std::memory_order_acquire) &&
                         root->_xr10ShadowSeed.load(std::memory_order_relaxed) == curSeed, 1)) {
        return;
    }
    if (cmdBuf) nnv_cb_flush_gr_batch(cmdBuf);
    const uint64_t waitGr = root->_lastGrFence.load(std::memory_order_acquire);
    const uint64_t waitCe = root->_lastCeFence.load(std::memory_order_acquire);
    if (waitGr > root->_state->_completedGrFence.load(std::memory_order_acquire) ||
        waitCe > root->_state->_completedCeFence.load(std::memory_order_acquire)) {
        (void)[root->_state waitForPendingGr:waitGr ce:waitCe timeoutMs:500U];
    }
    std::lock_guard<std::mutex> g(root->_state->_xr10ShadowMu);
    const uint32_t seedNow = IOSurfaceGetSeed(root->_iosurface);
    if (root->_xr10ShadowUploaded.load(std::memory_order_acquire) &&
        root->_xr10ShadowSeed.load(std::memory_order_relaxed) == seedNow) {
        return;
    }
    if (IOSurfaceLock(root->_iosurface, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
        return;
    }
    void *surfBase = IOSurfaceGetBaseAddress(root->_iosurface);
    const size_t fullAlloc = IOSurfaceGetAllocSize(root->_iosurface);
    const size_t pCnt = IOSurfaceGetPlaneCount(root->_iosurface);
    const uint16_t xrFmt = static_cast<uint16_t>(root->_pixelFormat);
    const uint32_t xrBpp = nnv_xr10_bytes_per_pixel(xrFmt);
    void *planeBase = (pCnt > 0U && root->_iosurfacePlane < pCnt)
        ? IOSurfaceGetBaseAddressOfPlane(root->_iosurface, root->_iosurfacePlane)
        : (surfBase ? static_cast<uint8_t *>(surfBase) + root->_xr10OrigOffset : nullptr);
    const size_t srcStride = (pCnt > 0U && root->_iosurfacePlane < pCnt)
        ? IOSurfaceGetBytesPerRowOfPlane(root->_iosurface, root->_iosurfacePlane)
        : (IOSurfaceGetBytesPerRow(root->_iosurface) ? IOSurfaceGetBytesPerRow(root->_iosurface) : root->_xr10OrigStride);
    const size_t copyW = std::min<size_t>(root->_width, root->_xr10OrigWidth ? root->_xr10OrigWidth : root->_width);
    const size_t copyH = std::min<size_t>(root->_height, root->_xr10OrigHeight ? root->_xr10OrigHeight : root->_height);
    bool copied = false;
    if (surfBase && planeBase && srcStride >= copyW * xrBpp && copyW > 0U && copyH > 0U &&
        reinterpret_cast<uintptr_t>(planeBase) >= reinterpret_cast<uintptr_t>(surfBase)) {
        const size_t relOff = static_cast<size_t>(
            reinterpret_cast<uintptr_t>(planeBase) - reinterpret_cast<uintptr_t>(surfBase));
        const size_t needBytes = (copyH - 1U) * srcStride + copyW * xrBpp;
        if (relOff <= fullAlloc && needBytes <= fullAlloc - relOff) {
            nnv_xr10_upload_plane(static_cast<uint8_t *>(root->_cpuBase),
                                  root->_bytesPerRow,
                                  copyW, copyH,
                                  static_cast<const uint8_t *>(planeBase),
                                  srcStride,
                                  xrFmt);
            copied = true;
        }
    }
    IOSurfaceUnlock(root->_iosurface, kIOSurfaceLockReadOnly, nullptr);
    if (copied) {
        if (root->_bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            [root->_state syncBo:&root->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        root->_xr10ShadowSeed.store(seedNow, std::memory_order_relaxed);
        root->_xr10ShadowUploaded.store(true, std::memory_order_release);
        [root markModified];
    }
}
- (void)writebackXr10ShadowToIosurface {
    NNVTexture *root = [self rootTexture];
    if (!root || !root->_isXr10Shadow || !root->_iosurface || !root->_cpuBase || !root->_state) return;
    std::lock_guard<std::mutex> g(root->_state->_xr10ShadowMu);
    if (root->_bo.handle != 0) {
        [root->_state syncBo:&root->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
    }
    if (IOSurfaceLock(root->_iosurface, 0, nullptr) != kIOReturnSuccess) {
        return;
    }
    void *surfBase = IOSurfaceGetBaseAddress(root->_iosurface);
    const size_t fullAlloc = IOSurfaceGetAllocSize(root->_iosurface);
    const size_t pCnt = IOSurfaceGetPlaneCount(root->_iosurface);
    const uint16_t xrFmt = static_cast<uint16_t>(root->_pixelFormat);
    const uint32_t xrBpp = nnv_xr10_bytes_per_pixel(xrFmt);
    void *planeBase = (pCnt > 0U && root->_iosurfacePlane < pCnt)
        ? IOSurfaceGetBaseAddressOfPlane(root->_iosurface, root->_iosurfacePlane)
        : (surfBase ? static_cast<uint8_t *>(surfBase) + root->_xr10OrigOffset : nullptr);
    const size_t dstStride = (pCnt > 0U && root->_iosurfacePlane < pCnt)
        ? IOSurfaceGetBytesPerRowOfPlane(root->_iosurface, root->_iosurfacePlane)
        : (IOSurfaceGetBytesPerRow(root->_iosurface) ? IOSurfaceGetBytesPerRow(root->_iosurface) : root->_xr10OrigStride);
    const size_t copyW = std::min<size_t>(root->_width, root->_xr10OrigWidth ? root->_xr10OrigWidth : root->_width);
    const size_t copyH = std::min<size_t>(root->_height, root->_xr10OrigHeight ? root->_xr10OrigHeight : root->_height);
    if (surfBase && planeBase && dstStride >= copyW * xrBpp && copyW > 0U && copyH > 0U &&
        reinterpret_cast<uintptr_t>(planeBase) >= reinterpret_cast<uintptr_t>(surfBase)) {
        const size_t relOff = static_cast<size_t>(
            reinterpret_cast<uintptr_t>(planeBase) - reinterpret_cast<uintptr_t>(surfBase));
        const size_t needBytes = (copyH - 1U) * dstStride + copyW * xrBpp;
        if (relOff <= fullAlloc && needBytes <= fullAlloc - relOff) {
            nnv_xr10_writeback_plane(static_cast<uint8_t *>(planeBase),
                                     dstStride,
                                     copyW, copyH,
                                     static_cast<const uint8_t *>(root->_cpuBase),
                                     root->_bytesPerRow,
                                     xrFmt);
        }
    }
    IOSurfaceUnlock(root->_iosurface, 0, nullptr);
    root->_xr10ShadowSeed.store(IOSurfaceGetSeed(root->_iosurface), std::memory_order_relaxed);
    root->_xr10ShadowUploaded.store(true, std::memory_order_release);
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
- (bool)ensurePitchRtShadowForWidth:(uint32_t)w height:(uint32_t)h {
    if (!_state || w == 0U || h == 0U) return false;
    uint32_t bpp = nnv_bytes_per_pixel(_pixelFormat);
    if (bpp == 0U) return false;
    NSUInteger pitch = static_cast<NSUInteger>(nnv_align_up(static_cast<uint64_t>(w) * bpp, 128ULL));
    uint64_t total = static_cast<uint64_t>(pitch) * h;
    if (total == 0ULL) return false;
    if (_hasRtShadow && _rtShadowBo.handle != 0 && _rtShadowBo.bytes >= total && _rtShadowPitch == pitch) {
        return true;
    }
    os_unfair_lock_lock(&_state->_lock);
    NnvBoAlloc nb = {};
    bool ok = [_state allocAndMapBo:total flags:kNnvMemCoherent needCpu:true out:&nb];
    if (ok) {
        if (_hasRtShadow && _rtShadowBo.handle != 0) [_state releaseBo:&_rtShadowBo];
        _rtShadowBo = nb;
        _rtShadowPitch = pitch;
        _hasRtShadow = true;
    }
    os_unfair_lock_unlock(&_state->_lock);
    return ok;
}
- (bool)ensureZtShadowForWidth:(uint32_t)w height:(uint32_t)h format:(MTLPixelFormat)fmt {
    if (!_state || w == 0U || h == 0U) return false;
    const uint8_t kind = nnv_zt_pte_kind(fmt);
    if (kind == 0U) return false;
    const uint32_t bpp = nnv_bytes_per_pixel(fmt);
    // Turing+/Ampere ZT requires blocklinear GOB layout (64B x 8 rows = 512B per GOB).
    const uint32_t pitch = static_cast<uint32_t>(nnv_align_up(static_cast<uint64_t>(w) * bpp, 64ULL));
    const uint32_t alignedH = static_cast<uint32_t>(nnv_align_up(h, 8ULL));
    const uint64_t sliceBytes = static_cast<uint64_t>(pitch) * alignedH;
    if (sliceBytes == 0ULL) return false;
    if (_ztShadowBo.handle != 0 && _ztShadowBo.bytes >= sliceBytes &&
        _ztShadowPitch == pitch && _ztShadowHeight == h && _ztShadowPteKind == kind) {
        return true;
    }
    os_unfair_lock_lock(&_state->_lock);
    NnvBoAlloc nb = {};
    const uint32_t ztFlags = kNnvMemCoherent | NNV_MEM_FLAG_PTE_KIND(kind);
    bool ok = [_state allocAndMapBo:sliceBytes flags:ztFlags needCpu:false out:&nb];
    if (ok) {
        if (_ztShadowBo.handle != 0) [_state releaseBo:&_ztShadowBo];
        _ztShadowBo = nb;
        _ztShadowPitch = pitch;
        _ztShadowHeight = h;
        _ztShadowSliceStride = sliceBytes;
        _ztShadowPteKind = kind;
    }
    os_unfair_lock_unlock(&_state->_lock);
    return ok;
}
- (id<MTLDevice>)device { return _device; }
- (MTLTextureType)textureType { return _textureType; }
- (MTLPixelFormat)pixelFormat { return _ycbcrLogicalFormat ? _ycbcrLogicalFormat : _pixelFormat; }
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
- (BOOL)isDrawable { return NO; }
- (NSUInteger)protectionOptions { return 0; }
- (void)setProtectionOptions:(NSUInteger)opts {}
- (void)setResponsibleProcess:(int)pid {}
- (int)responsibleProcess { return 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { (void)state; return MTLPurgeableStateNonVolatile; }
- (MTLStorageMode)storageMode { return _storageMode; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions {
    return static_cast<MTLResourceOptions>(_storageMode) << MTLResourceStorageModeShift;
}
- (NSUInteger)allocatedSize {
    if (_heapAllocSize > 0U) return _heapAllocSize;
    if (_ownsBo && _bo.bytes > 0ULL) return static_cast<NSUInteger>(_bo.bytes);
    return _bo.bytes ? static_cast<NSUInteger>(_bo.bytes) : (_bytesPerRow * _height);
}

static void nnv_heap_max_fences(id<MTLHeap> h, uint64_t *waitGr, uint64_t *waitCe);

- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage {
    if (!_cpuBase || !pixelBytes) return;
    if (_state) {
        NNVTexture *root = [self rootTexture];
        uint64_t waitGr = _lastGrFence.load(std::memory_order_acquire);
        uint64_t waitCe = _lastCeFence.load(std::memory_order_acquire);
        if (root && root != self) {
            waitGr = std::max(waitGr, root->_lastGrFence.load(std::memory_order_acquire));
            waitCe = std::max(waitCe, root->_lastCeFence.load(std::memory_order_acquire));
        }
        if (root && root->_parentBuffer) {
            waitGr = std::max(waitGr, root->_parentBuffer->_lastGrFence.load(std::memory_order_acquire));
            waitCe = std::max(waitCe, root->_parentBuffer->_lastCeFence.load(std::memory_order_acquire));
        }
        id<MTLHeap> h = root ? root->_heap : _heap;
        nnv_heap_max_fences(h, &waitGr, &waitCe);
        if (waitGr > _state->_completedGrFence.load(std::memory_order_acquire) ||
            waitCe > _state->_completedCeFence.load(std::memory_order_acquire)) {
            (void)[_state waitForPendingGr:waitGr ce:waitCe timeoutMs:500U];
        }
    }
    const bool isBc = nnv_is_bc_format(_pixelFormat);
    const bool isXr10 = nnv_is_xr10_mtl_format(_pixelFormat);
    uint32_t physBpp = nnv_bytes_per_pixel(_pixelFormat);
    uint32_t callerBpp = isXr10 ? nnv_xr10_bytes_per_pixel(static_cast<uint16_t>(_pixelFormat)) : physBpp;
    uint32_t dstPitch = [self rowBytesForLevel:level];
    NSUInteger lw = std::max<NSUInteger>(1, _width >> level);
    NSUInteger lh = std::max<NSUInteger>(1, _height >> level);
    NSUInteger ld = (_textureType == MTLTextureType3D) ? std::max<NSUInteger>(1, _depth >> level) : 1U;
    NSUInteger dstRows = nnv_row_count_for_mip(_pixelFormat, lh);
    NSUInteger regRows = isBc ? std::max<NSUInteger>(1, (region.size.height + 3U) / 4U) : region.size.height;
    NSUInteger regX = isBc ? (region.origin.x / 4U) : region.origin.x;
    NSUInteger regY = isBc ? (region.origin.y / 4U) : region.origin.y;
    NSUInteger regWBytes = isBc ? (((region.size.width + 3U) / 4U) * physBpp) : (region.size.width * callerBpp);
    NSUInteger srcRowStride = bytesPerRow ? bytesPerRow : regWBytes;
    NSUInteger srcImgStride = bytesPerImage ? bytesPerImage : (srcRowStride * regRows);
    uint64_t baseOff = [self byteOffsetForLevel:level slice:slice];
    uint8_t *dstBase = static_cast<uint8_t *>(_cpuBase) + baseOff;
    const uint8_t *srcBase = static_cast<const uint8_t *>(pixelBytes);
    size_t copyW = std::min<size_t>(regWBytes, dstPitch);
    size_t xrCopyPx = 0U;
    if (isXr10 && dstPitch > regX * physBpp) {
        xrCopyPx = std::min<size_t>(region.size.width, (dstPitch - regX * physBpp) / physBpp);
    }
    NSUInteger minZ = region.size.depth ? region.size.depth : 1U;
    uint64_t syncStart = UINT64_MAX, syncEnd = 0ULL;
    for (NSUInteger z = 0; z < minZ; ++z) {
        if (region.origin.z + z >= ld) break;
        uint8_t *dstImg = dstBase + (region.origin.z + z) * static_cast<uint64_t>(dstPitch) * dstRows;
        const uint8_t *srcImg = srcBase + z * srcImgStride;
        for (NSUInteger y = 0; y < regRows; ++y) {
            if (regY + y >= dstRows) break;
            if (region.origin.x >= lw) break;
            uint64_t rowOff = baseOff + (region.origin.z + z) * static_cast<uint64_t>(dstPitch) * dstRows +
                              (regY + y) * dstPitch;
            if (isXr10) {
                nnv_xr10_unpack_row(reinterpret_cast<uint16_t *>(dstImg + (regY + y) * dstPitch + regX * physBpp),
                                    srcImg + y * srcRowStride,
                                    xrCopyPx,
                                    static_cast<uint16_t>(_pixelFormat));
            } else {
                memcpy(dstImg + (regY + y) * dstPitch + regX * physBpp,
                       srcImg + y * srcRowStride, copyW);
            }
            if (_boOffset + rowOff < syncStart) syncStart = _boOffset + rowOff;
            if (_boOffset + rowOff + dstPitch > syncEnd) syncEnd = _boOffset + rowOff + dstPitch;
        }
    }
    if (_state && _bo.handle != 0 && syncEnd > syncStart && syncStart < _bo.bytes) {
        __asm__ volatile("dsb sy" ::: "memory");
        uint64_t len = std::min<uint64_t>(syncEnd - syncStart, _bo.bytes - syncStart);
        [_state syncHandle:_bo.handle flags:NNV_SYNC_FLAG_FOR_GPU offset:syncStart length:len];
    }
    if (_isXr10Shadow) {
        [self writebackXr10ShadowToIosurface];
    }
    [self markModified];
    [self refreshTicIfAllocated];
}

- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level withBytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow {
    [self replaceRegion:region mipmapLevel:level slice:0 withBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0];
}

- (void)getBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice {
    if (!_cpuBase || !pixelBytes) return;
    if (__builtin_expect(_hasIosurfaceBacking, 0)) {
        if (_ycbcrSourceY) {
            nnv_refresh_ycbcr_rgb_texture(self, nil);
        } else if (_isXr10Shadow) {
            [self ensureXr10ShadowUploadedWithCmdBuf:nil];
        }
    }
    if (_state && _bo.handle != 0) {
        [_state waitAllPendingTimeoutMs:500U];
        os_unfair_lock_lock(&_state->_lock);
        [_state syncBo:&_bo flags:NNV_SYNC_FLAG_FOR_CPU];
        os_unfair_lock_unlock(&_state->_lock);
    }
    const bool isXr10 = nnv_is_xr10_mtl_format(_pixelFormat);
    uint32_t physBpp = nnv_bytes_per_pixel(_pixelFormat);
    uint32_t callerBpp = isXr10 ? nnv_xr10_bytes_per_pixel(static_cast<uint16_t>(_pixelFormat)) : physBpp;
    uint32_t srcPitch = [self rowBytesForLevel:level];
    NSUInteger lh = std::max<NSUInteger>(1, _height >> level);
    NSUInteger ld = (_textureType == MTLTextureType3D) ? std::max<NSUInteger>(1, _depth >> level) : 1U;
    NSUInteger dstRowStride = bytesPerRow ? bytesPerRow : (region.size.width * callerBpp);
    NSUInteger dstImgStride = bytesPerImage ? bytesPerImage : (dstRowStride * region.size.height);
    const uint8_t *srcBase = static_cast<const uint8_t *>(_cpuBase) + [self byteOffsetForLevel:level slice:slice];
    uint8_t *dstBase = static_cast<uint8_t *>(pixelBytes);
    size_t copyW = std::min<size_t>(region.size.width * callerBpp, dstRowStride);
    size_t xrCopyPx = 0U;
    if (isXr10 && srcPitch > region.origin.x * physBpp) {
        xrCopyPx = std::min<size_t>(region.size.width,
                                    std::min<size_t>(dstRowStride / callerBpp, (srcPitch - region.origin.x * physBpp) / physBpp));
    }
    NSUInteger minZ = region.size.depth ? region.size.depth : 1U;
    for (NSUInteger z = 0; z < minZ; ++z) {
        if (region.origin.z + z >= ld) break;
        const uint8_t *srcImg = srcBase + (region.origin.z + z) * static_cast<uint64_t>(srcPitch) * lh;
        uint8_t *dstImg = dstBase + z * dstImgStride;
        for (NSUInteger y = 0; y < region.size.height; ++y) {
            if (region.origin.y + y >= lh) break;
            if (isXr10) {
                nnv_xr10_pack_row(dstImg + y * dstRowStride,
                                  reinterpret_cast<const uint16_t *>(srcImg + (region.origin.y + y) * srcPitch + region.origin.x * physBpp),
                                  xrCopyPx,
                                  static_cast<uint16_t>(_pixelFormat));
            } else {
                memcpy(dstImg + y * dstRowStride,
                       srcImg + (region.origin.y + y) * srcPitch + region.origin.x * physBpp, copyW);
            }
        }
    }
}

- (void)getBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level {
    [self getBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0 fromRegion:region mipmapLevel:level slice:0];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat {
    return [[NNVTexture alloc] initViewFromTexture:self pixelFormat:pixelFormat type:_textureType
                                            levels:NSMakeRange(0, _mipmapLevelCount)
                                            slices:NSMakeRange(0, nnv_tex_total_slices(_textureType, _arrayLength))
                                           swizzle:0x1688U];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat textureType:(MTLTextureType)textureType levels:(NSRange)levelRange slices:(NSRange)sliceRange {
    return [[NNVTexture alloc] initViewFromTexture:self pixelFormat:pixelFormat type:textureType
                                            levels:levelRange slices:sliceRange swizzle:0x1688U];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat textureType:(MTLTextureType)textureType levels:(NSRange)levelRange slices:(NSRange)sliceRange swizzle:(MTLTextureSwizzleChannels)swizzle {
    return [[NNVTexture alloc] initViewFromTexture:self pixelFormat:pixelFormat type:textureType
                                            levels:levelRange slices:sliceRange swizzle:nnv_pack_swizzle12(swizzle)];
}
- (MTLResourceID)gpuResourceID {
    if (__builtin_expect(_hasIosurfaceBacking, 0)) {
        if (_ycbcrSourceY) {
            nnv_refresh_ycbcr_rgb_texture(self, nil);
        } else if (_isXr10Shadow) {
            [self ensureXr10ShadowUploadedWithCmdBuf:nil];
        }
    }
    uint32_t tic = [self ensureHardwareTicSlot];
    MTLResourceID r = { tic ? static_cast<uint64_t>(tic) : 0ULL };
    return r;
}
- (uint64_t)gpuHandle {
    return [self gpuResourceID]._impl;
}
- (uint64_t)uniqueIdentifier {
    return [self gpuResourceID]._impl;
}
- (id<MTLResource>)rootResource {
    NNVTexture *cur = self;
    while (cur->_parentTexture) cur = cur->_parentTexture;
    if (cur->_parentBuffer) return (id<MTLResource>)cur->_parentBuffer;
    return (id<MTLResource>)cur;
}
- (MTLTextureSwizzleChannels)swizzle { return nnv_unpack_swizzle12(_swizzle12); }
- (uint32_t)swizzleKey { return _swizzle12 ? (_swizzle12 & 0xFFFU) : 0x688U; }
- (NSUInteger)parentRelativeLevel { return _baseLevel; }
- (NSUInteger)parentRelativeSlice { return _baseSlice; }
- (id<MTLHeap>)heap { return _heap; }
- (NSUInteger)heapOffset { return _heap ? _boOffset : 0U; }
- (void)makeAliasable {
    id<MTLHeap> h = _heap;
    if (!h || _aliasable) return;
    _aliasable = true;
    if (_heapAllocSize > 0U && [h respondsToSelector:@selector(_reclaimAliasableRangeOffset:size:)]) {
        [(id<NNVHeapReclaimSPI>)h _reclaimAliasableRangeOffset:_boOffset size:_heapAllocSize];
    }
}
- (BOOL)isAliasable { return _aliasable ? YES : NO; }
- (BOOL)doesAliasResource:(id<MTLResource>)resource {
    if (!resource || !_heap) return NO;
    id<MTLHeap> otherHeap = [resource heap];
    if (!otherHeap || otherHeap != _heap) return NO;
    const uint64_t s0 = static_cast<uint64_t>(_boOffset);
    const uint64_t e0 = s0 + static_cast<uint64_t>([self allocatedSize]);
    const uint64_t s1 = static_cast<uint64_t>([resource heapOffset]);
    const uint64_t e1 = s1 + static_cast<uint64_t>([resource allocatedSize]);
    return (s0 < e1) && (s1 < e0);
}
- (BOOL)doesAliasAnyResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    if (!resources || count == 0) return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if ([self doesAliasResource:resources[i]]) return YES;
    }
    return NO;
}
- (BOOL)doesAliasAllResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    if (!resources || count == 0) return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if (![self doesAliasResource:resources[i]]) return NO;
    }
    return YES;
}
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
// Tier-2 Argument Buffer Layout & Encoder (port of NativeAdrenoMetalV2)
// ============================================================================
struct NnvArgBufLayoutEntry {
    uint32_t encoded_length;
    uint32_t alignment;
    uint32_t slot_start;
    uint32_t slot_count;
};

struct NnvArgBufSlotEntry {
    uint32_t argument_index;
    uint32_t kind;
    uint32_t byte_offset;
    uint32_t byte_size;
    uint32_t nested_layout;
};

struct NnvArgBufTable {
    std::vector<NnvArgBufLayoutEntry> layouts;
    std::vector<NnvArgBufSlotEntry> slots;
};

static bool nnv_argdesc_type_size_align(MTLDataType dt,
                                        uint64_t &outSize,
                                        uint64_t &outAlign,
                                        uint32_t &outKind) {
    auto setHandle = [&](uint32_t kind) -> bool {
        outSize = 8ULL;
        outAlign = 8ULL;
        outKind = kind;
        return true;
    };
    uint64_t scalar = 0ULL, cols = 1ULL, rows = 1ULL;
    switch ((NSUInteger)dt) {
        case MTLDataTypePointer: return setHandle(NM_AIR_ARGBUF_BUFFER);
        case MTLDataTypeTexture: return setHandle(NM_AIR_ARGBUF_TEXTURE);
        case MTLDataTypeSampler: return setHandle(NM_AIR_ARGBUF_SAMPLER);
        case 78:
        case 79:
        case 80:
        case 115:
        case 116:
        case 117:
        case 118:
        case 132:
            return setHandle(NM_AIR_ARGBUF_VFT);
        case MTLDataTypeFloat:    scalar = 4; cols = 1; rows = 1; break;
        case MTLDataTypeFloat2:   scalar = 4; cols = 1; rows = 2; break;
        case MTLDataTypeFloat3:   scalar = 4; cols = 1; rows = 3; break;
        case MTLDataTypeFloat4:   scalar = 4; cols = 1; rows = 4; break;
        case MTLDataTypeFloat2x2: scalar = 4; cols = 2; rows = 2; break;
        case MTLDataTypeFloat2x3: scalar = 4; cols = 2; rows = 3; break;
        case MTLDataTypeFloat2x4: scalar = 4; cols = 2; rows = 4; break;
        case MTLDataTypeFloat3x2: scalar = 4; cols = 3; rows = 2; break;
        case MTLDataTypeFloat3x3: scalar = 4; cols = 3; rows = 3; break;
        case MTLDataTypeFloat3x4: scalar = 4; cols = 3; rows = 4; break;
        case MTLDataTypeFloat4x2: scalar = 4; cols = 4; rows = 2; break;
        case MTLDataTypeFloat4x3: scalar = 4; cols = 4; rows = 3; break;
        case MTLDataTypeFloat4x4: scalar = 4; cols = 4; rows = 4; break;
        case MTLDataTypeHalf:     scalar = 2; cols = 1; rows = 1; break;
        case MTLDataTypeHalf2:    scalar = 2; cols = 1; rows = 2; break;
        case MTLDataTypeHalf3:    scalar = 2; cols = 1; rows = 3; break;
        case MTLDataTypeHalf4:    scalar = 2; cols = 1; rows = 4; break;
        case MTLDataTypeHalf2x2:  scalar = 2; cols = 2; rows = 2; break;
        case MTLDataTypeHalf2x3:  scalar = 2; cols = 2; rows = 3; break;
        case MTLDataTypeHalf2x4:  scalar = 2; cols = 2; rows = 4; break;
        case MTLDataTypeHalf3x2:  scalar = 2; cols = 3; rows = 2; break;
        case MTLDataTypeHalf3x3:  scalar = 2; cols = 3; rows = 3; break;
        case MTLDataTypeHalf3x4:  scalar = 2; cols = 3; rows = 4; break;
        case MTLDataTypeHalf4x2:  scalar = 2; cols = 4; rows = 2; break;
        case MTLDataTypeHalf4x3:  scalar = 2; cols = 4; rows = 3; break;
        case MTLDataTypeHalf4x4:  scalar = 2; cols = 4; rows = 4; break;
        case 121: scalar = 2; cols = 1; rows = 1; break;
        case 122: scalar = 2; cols = 1; rows = 2; break;
        case 123: scalar = 2; cols = 1; rows = 3; break;
        case 124: scalar = 2; cols = 1; rows = 4; break;
        case MTLDataTypeInt:
        case MTLDataTypeUInt:     scalar = 4; cols = 1; rows = 1; break;
        case MTLDataTypeInt2:
        case MTLDataTypeUInt2:    scalar = 4; cols = 1; rows = 2; break;
        case MTLDataTypeInt3:
        case MTLDataTypeUInt3:    scalar = 4; cols = 1; rows = 3; break;
        case MTLDataTypeInt4:
        case MTLDataTypeUInt4:    scalar = 4; cols = 1; rows = 4; break;
        case MTLDataTypeShort:
        case MTLDataTypeUShort:   scalar = 2; cols = 1; rows = 1; break;
        case MTLDataTypeShort2:
        case MTLDataTypeUShort2:  scalar = 2; cols = 1; rows = 2; break;
        case MTLDataTypeShort3:
        case MTLDataTypeUShort3:  scalar = 2; cols = 1; rows = 3; break;
        case MTLDataTypeShort4:
        case MTLDataTypeUShort4:  scalar = 2; cols = 1; rows = 4; break;
        case MTLDataTypeChar:
        case MTLDataTypeUChar:
        case MTLDataTypeBool:     scalar = 1; cols = 1; rows = 1; break;
        case MTLDataTypeChar2:
        case MTLDataTypeUChar2:
        case MTLDataTypeBool2:    scalar = 1; cols = 1; rows = 2; break;
        case MTLDataTypeChar3:
        case MTLDataTypeUChar3:
        case MTLDataTypeBool3:    scalar = 1; cols = 1; rows = 3; break;
        case MTLDataTypeChar4:
        case MTLDataTypeUChar4:
        case MTLDataTypeBool4:    scalar = 1; cols = 1; rows = 4; break;
        case 103: case 107:       scalar = 8; cols = 1; rows = 1; break;
        case 104: case 108:       scalar = 8; cols = 1; rows = 2; break;
        case 105: case 109:       scalar = 8; cols = 1; rows = 3; break;
        case 106: case 110:       scalar = 8; cols = 1; rows = 4; break;
        default:
            return false;
    }
    const uint64_t vec = scalar * ((rows == 3ULL) ? 4ULL : rows);
    outSize = vec * cols;
    outAlign = vec;
    outKind = NM_AIR_ARGBUF_CONSTANT;
    return true;
}

static uint64_t nnv_packed_vec3_bytes(MTLDataType dt, uint64_t &outScalarAlign) {
    switch ((NSUInteger)dt) {
        case MTLDataTypeChar3:
        case MTLDataTypeUChar3:
        case MTLDataTypeBool3:
            outScalarAlign = 1ULL;
            return 3ULL;
        case MTLDataTypeShort3:
        case MTLDataTypeUShort3:
        case MTLDataTypeHalf3:
        case 123:
            outScalarAlign = 2ULL;
            return 6ULL;
        case MTLDataTypeInt3:
        case MTLDataTypeUInt3:
        case MTLDataTypeFloat3:
            outScalarAlign = 4ULL;
            return 12ULL;
        case 105:
        case 109:
            outScalarAlign = 8ULL;
            return 24ULL;
        default:
            outScalarAlign = 1ULL;
            return 0ULL;
    }
}

struct NnvStructArgBufBuilder {
    std::shared_ptr<NnvArgBufTable> table;
    std::unordered_set<const void *> activeStructs;

    bool flattenArray(MTLArrayType *at,
                      uint64_t baseOff,
                      uint64_t baseArgIdx,
                      uint64_t structSizeHint,
                      uint32_t depth,
                      std::vector<NnvArgBufSlotEntry> &outSlots,
                      uint64_t &outMaxEnd,
                      uint64_t &outMaxAlign,
                      uint64_t &outIdSpan) {
        if (!at || depth >= 16u) return false;
        const uint64_t arrLen = (uint64_t)at.arrayLength;
        const MTLDataType et = at.elementType;
        uint64_t stride = (uint64_t)at.stride;
        uint64_t argIdxStride = (uint64_t)at.argumentIndexStride;

        if (et == MTLDataTypeStruct) {
            MTLStructType *est = at.elementStructType;
            if (!est) return false;
            std::vector<NnvArgBufSlotEntry> elemSlots;
            uint64_t elemMaxEnd = 0ULL, elemMaxAlign = 1ULL, elemIdSpan = 0ULL;
            if (!flattenStruct(est, 0ULL, 0ULL, stride, depth + 1u, elemSlots, elemMaxEnd, elemMaxAlign, elemIdSpan)) {
                return false;
            }
            if (elemMaxAlign > outMaxAlign) outMaxAlign = elemMaxAlign;
            if (stride == 0ULL) {
                const uint64_t mask = elemMaxAlign - 1ULL;
                if (elemMaxEnd > UINT32_MAX - mask) return false;
                stride = (elemMaxEnd + mask) & ~mask;
            }
            if (argIdxStride == 0ULL) argIdxStride = (elemIdSpan > 0ULL) ? elemIdSpan : 1ULL;
            if (stride > 0ULL && arrLen > (UINT32_MAX - baseOff) / stride) return false;
            if (baseOff + arrLen * stride > outMaxEnd) outMaxEnd = baseOff + arrLen * stride;
            for (uint64_t k = 0ULL; k < arrLen; ++k) {
                const uint64_t eOff = baseOff + k * stride;
                const uint64_t eIdx = baseArgIdx + k * argIdxStride;
                if (eOff > UINT32_MAX || eIdx > UINT32_MAX) return false;
                for (const auto &es : elemSlots) {
                    if (eOff > UINT32_MAX - es.byte_offset || eIdx > UINT32_MAX - es.argument_index) return false;
                    NnvArgBufSlotEntry s = es;
                    s.byte_offset = (uint32_t)(eOff + es.byte_offset);
                    s.argument_index = (uint32_t)(eIdx + es.argument_index);
                    outSlots.push_back(s);
                    if ((uint64_t)s.argument_index + 1ULL > outIdSpan) outIdSpan = (uint64_t)s.argument_index + 1ULL;
                }
            }
            return true;
        }
        if (et == MTLDataTypeArray) {
            MTLArrayType *sub = at.elementArrayType;
            if (!sub) return false;
            std::vector<NnvArgBufSlotEntry> elemSlots;
            uint64_t elemMaxEnd = 0ULL, elemMaxAlign = 1ULL, elemIdSpan = 0ULL;
            if (!flattenArray(sub, 0ULL, 0ULL, stride, depth + 1u, elemSlots, elemMaxEnd, elemMaxAlign, elemIdSpan)) {
                return false;
            }
            if (elemMaxAlign > outMaxAlign) outMaxAlign = elemMaxAlign;
            if (stride == 0ULL) stride = elemMaxEnd;
            if (argIdxStride == 0ULL) argIdxStride = (elemIdSpan > 0ULL) ? elemIdSpan : 1ULL;
            if (stride > 0ULL && arrLen > (UINT32_MAX - baseOff) / stride) return false;
            if (baseOff + arrLen * stride > outMaxEnd) outMaxEnd = baseOff + arrLen * stride;
            for (uint64_t k = 0ULL; k < arrLen; ++k) {
                const uint64_t eOff = baseOff + k * stride;
                const uint64_t eIdx = baseArgIdx + k * argIdxStride;
                if (eOff > UINT32_MAX || eIdx > UINT32_MAX) return false;
                for (const auto &es : elemSlots) {
                    if (eOff > UINT32_MAX - es.byte_offset || eIdx > UINT32_MAX - es.argument_index) return false;
                    NnvArgBufSlotEntry s = es;
                    s.byte_offset = (uint32_t)(eOff + es.byte_offset);
                    s.argument_index = (uint32_t)(eIdx + es.argument_index);
                    outSlots.push_back(s);
                    if ((uint64_t)s.argument_index + 1ULL > outIdSpan) outIdSpan = (uint64_t)s.argument_index + 1ULL;
                }
            }
            return true;
        }

        uint64_t elemSize = 0ULL, natAlign = 1ULL;
        uint32_t kind = NM_AIR_ARGBUF_CONSTANT;
        if (!nnv_argdesc_type_size_align(et, elemSize, natAlign, kind)) return false;
        uint64_t slotSize = elemSize;
        uint64_t slotAlign = natAlign;
        uint64_t packedAlign = 1ULL;
        const uint64_t packedSz = nnv_packed_vec3_bytes(et, packedAlign);
        if (packedSz > 0ULL && stride >= packedSz && stride < elemSize) {
            slotSize = packedSz;
            slotAlign = packedAlign;
        }
        if (stride == 0ULL) stride = slotSize;
        if (argIdxStride == 0ULL) argIdxStride = 1ULL;
        if (slotAlign > outMaxAlign) outMaxAlign = slotAlign;

        uint32_t nestedLayout = UINT32_MAX;
        if (et == MTLDataTypePointer) {
            MTLPointerType *pt = at.elementPointerType;
            if (pt && pt.elementIsArgumentBuffer && pt.elementStructType) {
                if (!buildLayout(pt.elementStructType, pt.dataSize, pt.alignment, depth + 1u, nestedLayout)) {
                    return false;
                }
            }
        }
        if (stride > 0ULL && arrLen > (UINT32_MAX - baseOff) / stride) return false;
        if (baseOff + arrLen * stride > outMaxEnd) outMaxEnd = baseOff + arrLen * stride;
        (void)structSizeHint;
        for (uint64_t k = 0ULL; k < arrLen; ++k) {
            const uint64_t eOff = baseOff + k * stride;
            const uint64_t eIdx = baseArgIdx + k * argIdxStride;
            if (eOff > UINT32_MAX || eIdx > UINT32_MAX || slotSize > UINT32_MAX - eOff) return false;
            outSlots.push_back(NnvArgBufSlotEntry{
                (uint32_t)eIdx, kind, (uint32_t)eOff, (uint32_t)slotSize, nestedLayout,
            });
            if (eOff + slotSize > outMaxEnd) outMaxEnd = eOff + slotSize;
            if (eIdx + 1ULL > outIdSpan) outIdSpan = eIdx + 1ULL;
        }
        return true;
    }

    bool flattenStruct(MTLStructType *st,
                       uint64_t baseOff,
                       uint64_t baseArgIdx,
                       uint64_t structSizeHint,
                       uint32_t depth,
                       std::vector<NnvArgBufSlotEntry> &outSlots,
                       uint64_t &outMaxEnd,
                       uint64_t &outMaxAlign,
                       uint64_t &outIdSpan) {
        if (!st || depth >= 16u) return false;
        const void *key = (__bridge const void *)st;
        if (!activeStructs.insert(key).second) return false;
        struct ScopeGuard {
            std::unordered_set<const void *> &s;
            const void *k;
            ~ScopeGuard() { s.erase(k); }
        } guard{activeStructs, key};

        NSArray<MTLStructMember *> *members = st.members;
        const NSUInteger count = members.count;
        for (NSUInteger i = 0; i < count; ++i) {
            MTLStructMember *m = members[i];
            if (!m) continue;
            const uint64_t mOff = (uint64_t)m.offset;
            const uint64_t mIdx = (uint64_t)m.argumentIndex;
            if (mOff > UINT32_MAX - baseOff || mIdx > UINT32_MAX - baseArgIdx) return false;
            const uint64_t off = baseOff + mOff;
            const uint64_t idx = baseArgIdx + mIdx;
            const MTLDataType dt = m.dataType;

            uint64_t nextMemberOff = UINT64_MAX;
            for (NSUInteger j = i + 1; j < count; ++j) {
                MTLStructMember *nm = members[j];
                if (nm && (uint64_t)nm.offset > mOff) {
                    nextMemberOff = (uint64_t)nm.offset;
                    break;
                }
            }
            if (dt == MTLDataTypeStruct) {
                MTLStructType *child = m.structType;
                if (!child) return false;
                uint64_t childHint = (nextMemberOff != UINT64_MAX)
                    ? (nextMemberOff - mOff)
                    : ((structSizeHint > mOff) ? (structSizeHint - mOff) : 0ULL);
                if (!flattenStruct(child, off, idx, childHint, depth + 1u, outSlots, outMaxEnd, outMaxAlign, outIdSpan)) {
                    return false;
                }
            } else if (dt == MTLDataTypeArray) {
                if (!flattenArray(m.arrayType, off, idx, structSizeHint, depth + 1u, outSlots, outMaxEnd, outMaxAlign, outIdSpan)) {
                    return false;
                }
            } else {
                uint64_t elemSize = 0ULL, natAlign = 1ULL;
                uint32_t kind = NM_AIR_ARGBUF_CONSTANT;
                if (!nnv_argdesc_type_size_align(dt, elemSize, natAlign, kind)) return false;
                uint64_t slotSize = elemSize;
                uint64_t slotAlign = natAlign;
                uint64_t packedAlign = 1ULL;
                const uint64_t packedSz = nnv_packed_vec3_bytes(dt, packedAlign);
                if (packedSz > 0ULL) {
                    const uint64_t avail = (nextMemberOff != UINT64_MAX)
                        ? (nextMemberOff - mOff)
                        : ((structSizeHint > mOff) ? (structSizeHint - mOff) : UINT64_MAX);
                    if (avail >= packedSz && avail < elemSize) {
                        slotSize = packedSz;
                        slotAlign = packedAlign;
                    }
                }
                if (slotAlign > outMaxAlign) outMaxAlign = slotAlign;

                uint32_t nestedLayout = UINT32_MAX;
                if (dt == MTLDataTypePointer) {
                    MTLPointerType *pt = m.pointerType;
                    if (pt && pt.elementIsArgumentBuffer && pt.elementStructType) {
                        if (!buildLayout(pt.elementStructType, pt.dataSize, pt.alignment, depth + 1u, nestedLayout)) {
                            return false;
                        }
                    }
                }
                if (off > UINT32_MAX || idx > UINT32_MAX || slotSize > UINT32_MAX - off) return false;
                outSlots.push_back(NnvArgBufSlotEntry{
                    (uint32_t)idx, kind, (uint32_t)off, (uint32_t)slotSize, nestedLayout,
                });
                if (off + slotSize > outMaxEnd) outMaxEnd = off + slotSize;
                if (idx + 1ULL > outIdSpan) outIdSpan = idx + 1ULL;
            }
        }
        return true;
    }

    bool buildLayout(MTLStructType *st,
                     NSUInteger sizeHint,
                     NSUInteger alignHint,
                     uint32_t depth,
                     uint32_t &outLayoutIdx) {
        if (!st || depth >= 16u || sizeHint > UINT32_MAX || alignHint > UINT32_MAX) return false;
        const uint32_t layIdx = (uint32_t)table->layouts.size();
        table->layouts.push_back(NnvArgBufLayoutEntry{0u, 1u, 0u, 0u});
        std::vector<NnvArgBufSlotEntry> localSlots;
        uint64_t maxEnd = 0ULL, maxAlign = (alignHint > 0u) ? (uint64_t)alignHint : 1ULL, idSpan = 0ULL;
        if (!flattenStruct(st, 0ULL, 0ULL, (uint64_t)sizeHint, depth, localSlots, maxEnd, maxAlign, idSpan)) {
            return false;
        }
        if (maxAlign == 0ULL) maxAlign = 1ULL;
        if (maxAlign > UINT32_MAX) return false;
        const uint64_t alignMask = maxAlign - 1ULL;
        if (maxEnd > UINT32_MAX - alignMask) return false;
        uint64_t encodedLen = (maxEnd + alignMask) & ~alignMask;
        if ((uint64_t)sizeHint > encodedLen) encodedLen = (uint64_t)sizeHint;
        if (encodedLen > UINT32_MAX) return false;
        for (const auto &s : localSlots) {
            if ((uint64_t)s.byte_offset > encodedLen ||
                (uint64_t)s.byte_size > encodedLen - (uint64_t)s.byte_offset) {
                return false;
            }
        }
        table->layouts[layIdx].encoded_length = (uint32_t)encodedLen;
        table->layouts[layIdx].alignment = (uint32_t)maxAlign;
        table->layouts[layIdx].slot_start = (uint32_t)table->slots.size();
        table->layouts[layIdx].slot_count = (uint32_t)localSlots.size();
        table->slots.insert(table->slots.end(), localSlots.begin(), localSlots.end());
        outLayoutIdx = layIdx;
        return true;
    }
};

static std::shared_ptr<NnvArgBufTable> nnv_build_argbuf_table_from_struct(MTLStructType *structType,
                                                                          NSUInteger sizeHint,
                                                                          NSUInteger alignHint) {
    if (!structType) return nullptr;
    NnvStructArgBufBuilder b;
    b.table = std::make_shared<NnvArgBufTable>();
    uint32_t rootIdx = UINT32_MAX;
    if (!b.buildLayout(structType, sizeHint, alignHint, 0u, rootIdx) ||
        rootIdx != 0u || b.table->layouts.empty()) {
        return nullptr;
    }
    return b.table;
}

@interface NNVIndirectArgumentBufferLayout : NNVObject {
@public
    __weak id<MTLDevice> _device;
    MTLStructType *_structType;
    std::shared_ptr<NnvArgBufTable> _table;
    uint32_t _layoutIndex;
    NSUInteger _encodedLength;
    NSUInteger _alignment;
    std::unordered_map<uint32_t, NnvArgBufSlotEntry> _slotMap;
}
+ (instancetype)_layoutWithDevice:(id<MTLDevice>)device
                            table:(std::shared_ptr<NnvArgBufTable>)table
                      layoutIndex:(uint32_t)layoutIndex
                       structType:(MTLStructType *)structType;
+ (instancetype)_layoutWithDevice:(id<MTLDevice>)device
                       structType:(MTLStructType *)structType
                         sizeHint:(NSUInteger)sizeHint
                        alignHint:(NSUInteger)alignHint;
@end

@implementation NNVIndirectArgumentBufferLayout
+ (const char *)nnvRefClass { return "_MTLIndirectArgumentBufferLayout"; }
+ (instancetype)_layoutWithDevice:(id<MTLDevice>)device
                            table:(std::shared_ptr<NnvArgBufTable>)table
                      layoutIndex:(uint32_t)layoutIndex
                       structType:(MTLStructType *)structType {
    if (!table || layoutIndex >= table->layouts.size()) return nil;
    const NnvArgBufLayoutEntry &lay = table->layouts[layoutIndex];
    if (lay.slot_start > table->slots.size() || lay.slot_count > table->slots.size() - lay.slot_start) return nil;
    NNVIndirectArgumentBufferLayout *obj = [[NNVIndirectArgumentBufferLayout alloc] init];
    if (!obj) return nil;
    obj->_device = device;
    obj->_structType = structType;
    obj->_table = std::move(table);
    obj->_layoutIndex = layoutIndex;
    obj->_encodedLength = (NSUInteger)lay.encoded_length;
    obj->_alignment = (NSUInteger)(lay.alignment ? lay.alignment : 1u);
    obj->_slotMap.reserve(lay.slot_count);
    for (uint32_t i = 0u; i < lay.slot_count; ++i) {
        const NnvArgBufSlotEntry &s = obj->_table->slots[lay.slot_start + i];
        obj->_slotMap[s.argument_index] = s;
    }
    return obj;
}
+ (instancetype)_layoutWithDevice:(id<MTLDevice>)device
                       structType:(MTLStructType *)structType
                         sizeHint:(NSUInteger)sizeHint
                        alignHint:(NSUInteger)alignHint {
    auto table = nnv_build_argbuf_table_from_struct(structType, sizeHint, alignHint);
    if (!table) return nil;
    return [self _layoutWithDevice:device table:std::move(table) layoutIndex:0u structType:structType];
}
- (void)setStructType:(MTLStructType *)structType withDevice:(id<MTLDevice>)device {
    if (device) _device = device;
    if (!structType || structType == _structType) return;
    auto table = nnv_build_argbuf_table_from_struct(structType, 0u, 0u);
    if (!table || table->layouts.empty()) return;
    const NnvArgBufLayoutEntry &lay = table->layouts[0u];
    _structType = structType;
    _table = std::move(table);
    _layoutIndex = 0u;
    _encodedLength = (NSUInteger)lay.encoded_length;
    _alignment = (NSUInteger)(lay.alignment ? lay.alignment : 1u);
    _slotMap.clear();
    _slotMap.reserve(lay.slot_count);
    for (uint32_t i = 0u; i < lay.slot_count; ++i) {
        const NnvArgBufSlotEntry &s = _table->slots[lay.slot_start + i];
        _slotMap[s.argument_index] = s;
    }
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)encodedLength { return _encodedLength; }
- (NSUInteger)alignment { return _alignment; }
- (BOOL)bufferLayoutMatchesFrontEndLayout { return YES; }
- (uint32_t)hashValue { return UINT32_MAX; }
- (uint32_t)hashOffset { return UINT32_MAX; }
- (uint32_t)hashMask { return UINT32_MAX; }
- (uint32_t)hashSignature { return UINT32_MAX; }
- (id)bufferLayoutForResourceAtIndex:(NSUInteger)resourceIndex {
    if (!_table || resourceIndex > UINT32_MAX) return nil;
    auto it = _slotMap.find((uint32_t)resourceIndex);
    if (it == _slotMap.end()) return nil;
    const NnvArgBufSlotEntry &s = it->second;
    if (s.nested_layout == UINT32_MAX || s.nested_layout >= _table->layouts.size()) return nil;
    return [NNVIndirectArgumentBufferLayout _layoutWithDevice:_device table:_table layoutIndex:s.nested_layout structType:nil];
}
- (NSUInteger)constantOffsetAtIndex:(NSUInteger)index {
    if (index > UINT32_MAX) return NSNotFound;
    auto it = _slotMap.find((uint32_t)index);
    if (it == _slotMap.end() || it->second.kind != NM_AIR_ARGBUF_CONSTANT) return NSNotFound;
    return (NSUInteger)it->second.byte_offset;
}
- (uint64_t)_readHandleAtIndex:(NSUInteger)index expectedKind:(uint32_t)kind inBuffer:(id<MTLBuffer>)buf atOffset:(NSUInteger)offset {
    if (!buf || index > UINT32_MAX) return 0ULL;
    auto it = _slotMap.find((uint32_t)index);
    if (it == _slotMap.end() || it->second.kind != kind || it->second.byte_size != 8u) return 0ULL;
    const uint8_t *base = (const uint8_t *)[buf contents];
    const NSUInteger len = [buf length];
    if (!base || offset > len || (NSUInteger)it->second.byte_offset > len - offset ||
        8u > len - offset - (NSUInteger)it->second.byte_offset) return 0ULL;
    uint64_t word = 0ULL;
    memcpy(&word, base + offset + it->second.byte_offset, sizeof(word));
    return word;
}
- (void *)virtualAddressForBufferAtIndex:(NSUInteger)index inIndirectArgumentBuffer:(id<MTLBuffer>)buf atOffset:(NSUInteger)offset {
    return (void *)(uintptr_t)[self _readHandleAtIndex:index expectedKind:NM_AIR_ARGBUF_BUFFER inBuffer:buf atOffset:offset];
}
- (uint64_t)uniqueIdentifierForTextureAtIndex:(NSUInteger)index inIndirectArgumentBuffer:(id<MTLBuffer>)buf atOffset:(NSUInteger)offset {
    return [self _readHandleAtIndex:index expectedKind:NM_AIR_ARGBUF_TEXTURE inBuffer:buf atOffset:offset];
}
- (uint64_t)uniqueIdentifierForSamplerAtIndex:(NSUInteger)index inIndirectArgumentBuffer:(id<MTLBuffer>)buf atOffset:(NSUInteger)offset {
    return [self _readHandleAtIndex:index expectedKind:NM_AIR_ARGBUF_SAMPLER inBuffer:buf atOffset:offset];
}
@end

@interface NNVArgumentEncoder : NNVObject <MTLArgumentEncoder> {
@public
    __weak id<MTLDevice> _device;
    std::shared_ptr<NnvArgBufTable> _table;
    uint32_t _layoutIndex;
    NSUInteger _encodedLength;
    NSUInteger _alignment;
    std::unordered_map<uint32_t, NnvArgBufSlotEntry> _slotMap;
    NNVBuffer *_argBuffer;
    NSUInteger _argOffset;
    uint8_t *_argBasePtr;
}
+ (instancetype)_encoderWithDevice:(id<MTLDevice>)device
                             table:(std::shared_ptr<NnvArgBufTable>)table
                       layoutIndex:(uint32_t)layoutIndex;
+ (instancetype)_encoderWithDevice:(id<MTLDevice>)device
                       descriptors:(NSArray<MTLArgumentDescriptor *> *)arguments;
+ (instancetype)_encoderWithDevice:(id<MTLDevice>)device
                        structType:(MTLStructType *)structType
                          sizeHint:(NSUInteger)sizeHint
                         alignHint:(NSUInteger)alignHint;
@end

@implementation NNVArgumentEncoder
+ (const char *)nnvRefClass { return "_MTLArgumentEncoder"; }
+ (instancetype)_encoderWithDevice:(id<MTLDevice>)device
                             table:(std::shared_ptr<NnvArgBufTable>)table
                       layoutIndex:(uint32_t)layoutIndex {
    if (!table || layoutIndex >= table->layouts.size()) return nil;
    const NnvArgBufLayoutEntry &lay = table->layouts[layoutIndex];
    if (lay.slot_start > table->slots.size() || lay.slot_count > table->slots.size() - lay.slot_start) return nil;
    NNVArgumentEncoder *enc = [[NNVArgumentEncoder alloc] init];
    if (!enc) return nil;
    enc->_device = device;
    enc->_table = std::move(table);
    enc->_layoutIndex = layoutIndex;
    enc->_encodedLength = (NSUInteger)lay.encoded_length;
    enc->_alignment = (NSUInteger)(lay.alignment ? lay.alignment : 1u);
    enc->_slotMap.reserve(lay.slot_count);
    for (uint32_t i = 0u; i < lay.slot_count; ++i) {
        const NnvArgBufSlotEntry &s = enc->_table->slots[lay.slot_start + i];
        enc->_slotMap[s.argument_index] = s;
    }
    return enc;
}
+ (instancetype)_encoderWithDevice:(id<MTLDevice>)device
                       descriptors:(NSArray<MTLArgumentDescriptor *> *)arguments {
    if (!arguments || arguments.count == 0) return nil;
    auto table = std::make_shared<NnvArgBufTable>();
    uint64_t cursor = 0ULL;
    uint64_t maxAlign = 1ULL;
    bool inConstBlock = false;
    for (MTLArgumentDescriptor *d in arguments) {
        if (!d) return nil;
        uint64_t elemSize = 0ULL, natAlign = 1ULL;
        uint32_t kind = NM_AIR_ARGBUF_CONSTANT;
        if (!nnv_argdesc_type_size_align(d.dataType, elemSize, natAlign, kind)) return nil;
        uint64_t align = natAlign;
        if (kind == NM_AIR_ARGBUF_CONSTANT) {
            const uint64_t blkAlign = (uint64_t)d.constantBlockAlignment;
            if (blkAlign != 0ULL) {
                if (inConstBlock) return nil;
                if (blkAlign > align) align = blkAlign;
            }
            inConstBlock = true;
        } else {
            inConstBlock = false;
        }
        const uint64_t count = (d.arrayLength > 0) ? (uint64_t)d.arrayLength : 1ULL;
        const uint64_t mask = (align > 0ULL) ? (align - 1ULL) : 0ULL;
        if (cursor > UINT32_MAX - mask) return nil;
        const uint64_t offset = (cursor + mask) & ~mask;
        if (elemSize > 0ULL && count > (UINT32_MAX - offset) / elemSize) return nil;
        if ((uint64_t)d.index > UINT32_MAX - count) return nil;
        for (uint64_t k = 0ULL; k < count; ++k) {
            table->slots.push_back(NnvArgBufSlotEntry{
                (uint32_t)(d.index + k), kind, (uint32_t)(offset + k * elemSize), (uint32_t)elemSize, UINT32_MAX,
            });
        }
        cursor = offset + count * elemSize;
        if (natAlign > maxAlign) maxAlign = natAlign;
    }
    const uint64_t finMask = maxAlign - 1ULL;
    if (cursor > UINT32_MAX - finMask) return nil;
    const uint32_t encodedLen = (uint32_t)((cursor + finMask) & ~finMask);
    table->layouts.push_back(NnvArgBufLayoutEntry{
        encodedLen, (uint32_t)maxAlign, 0u, (uint32_t)table->slots.size(),
    });
    return [self _encoderWithDevice:device table:std::move(table) layoutIndex:0u];
}
+ (instancetype)_encoderWithDevice:(id<MTLDevice>)device
                        structType:(MTLStructType *)structType
                          sizeHint:(NSUInteger)sizeHint
                         alignHint:(NSUInteger)alignHint {
    auto table = nnv_build_argbuf_table_from_struct(structType, sizeHint, alignHint);
    if (!table) return nil;
    return [self _encoderWithDevice:device table:std::move(table) layoutIndex:0u];
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)encodedLength { return _encodedLength; }
- (NSUInteger)alignment { return _alignment; }
- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset {
    if (!argumentBuffer || ![(id)argumentBuffer isKindOfClass:[NNVBuffer class]]) {
        _argBuffer = nil;
        _argOffset = 0;
        _argBasePtr = nullptr;
        return;
    }
    NNVBuffer *buf = (NNVBuffer *)argumentBuffer;
    uint8_t *base = (uint8_t *)[buf contents];
    if (!base || offset > buf->_length || _encodedLength > buf->_length - offset) {
        _argBuffer = nil;
        _argOffset = 0;
        _argBasePtr = nullptr;
        return;
    }
    _argBuffer = buf;
    _argOffset = offset;
    _argBasePtr = base + offset;
}
- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer startOffset:(NSUInteger)startOffset arrayElement:(NSUInteger)arrayElement {
    if (!argumentBuffer || (_encodedLength > 0 && arrayElement > (NSUIntegerMax - startOffset) / _encodedLength)) {
        [self setArgumentBuffer:nil offset:0];
        return;
    }
    [self setArgumentBuffer:argumentBuffer offset:(startOffset + arrayElement * _encodedLength)];
}
- (void)_writeHandle:(uint64_t)word expectedKind:(uint32_t)kind atIndex:(NSUInteger)index {
    if (!_argBuffer || !_argBasePtr || index > UINT32_MAX) return;
    auto it = _slotMap.find((uint32_t)index);
    if (it == _slotMap.end()) return;
    const NnvArgBufSlotEntry &s = it->second;
    if (s.kind != kind || s.byte_size != 8u) return;
    if ((NSUInteger)s.byte_offset > _encodedLength || 8u > _encodedLength - (NSUInteger)s.byte_offset) return;
    memcpy(_argBasePtr + s.byte_offset, &word, sizeof(word));
    [_argBuffer didModifyRange:NSMakeRange(_argOffset + s.byte_offset, 8u)];
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!buffer) {
        [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_BUFFER atIndex:index];
        return;
    }
    if (![(id)buffer isKindOfClass:[NNVBuffer class]]) return;
    NNVBuffer *nb = (NNVBuffer *)buffer;
    if (offset > nb->_length) return;
    [self _writeHandle:([nb effectiveGpuVa] + (uint64_t)offset) expectedKind:NM_AIR_ARGBUF_BUFFER atIndex:index];
}
- (void)setBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setBuffer:(buffers ? buffers[i] : nil) offset:(offsets ? offsets[i] : 0) atIndex:(range.location + i)];
    }
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (!texture) {
        [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_TEXTURE atIndex:index];
        return;
    }
    if (![(id)texture isKindOfClass:[NNVTexture class]]) return;
    uint64_t rid = [(NNVTexture *)texture gpuResourceID]._impl;
    [self _writeHandle:rid expectedKind:NM_AIR_ARGBUF_TEXTURE atIndex:index];
}
- (void)setTextures:(const id<MTLTexture> *)textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setTexture:(textures ? textures[i] : nil) atIndex:(range.location + i)];
    }
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (!sampler) {
        [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_SAMPLER atIndex:index];
        return;
    }
    uint64_t rid = [sampler gpuResourceID]._impl;
    [self _writeHandle:rid expectedKind:NM_AIR_ARGBUF_SAMPLER atIndex:index];
}
- (void)setSamplerStates:(const id<MTLSamplerState> *)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setSamplerState:(samplers ? samplers[i] : nil) atIndex:(range.location + i)];
    }
}
- (void *)constantDataAtIndex:(NSUInteger)index {
    if (!_argBuffer || !_argBasePtr || index > UINT32_MAX) return nullptr;
    auto it = _slotMap.find((uint32_t)index);
    if (it == _slotMap.end() || it->second.kind != NM_AIR_ARGBUF_CONSTANT) return nullptr;
    const NnvArgBufSlotEntry &s = it->second;
    if ((NSUInteger)s.byte_offset > _encodedLength || (NSUInteger)s.byte_size > _encodedLength - (NSUInteger)s.byte_offset) return nullptr;
    return _argBasePtr + s.byte_offset;
}
- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index {
    if (!_table || index > UINT32_MAX) return nil;
    auto it = _slotMap.find((uint32_t)index);
    if (it == _slotMap.end()) return nil;
    const NnvArgBufSlotEntry &s = it->second;
    if (s.nested_layout == UINT32_MAX || s.nested_layout >= _table->layouts.size()) return nil;
    return [NNVArgumentEncoder _encoderWithDevice:_device table:_table layoutIndex:s.nested_layout];
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipeline atIndex:(NSUInteger)index {
    [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_VFT atIndex:index];
}
- (void)setRenderPipelineStates:(const id<MTLRenderPipelineState> *)pipelines withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setRenderPipelineState:nil atIndex:(range.location + i)];
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline atIndex:(NSUInteger)index {
    [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_VFT atIndex:index];
}
- (void)setComputePipelineStates:(const id<MTLComputePipelineState> *)pipelines withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setComputePipelineState:nil atIndex:(range.location + i)];
}
- (void)setIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)icb atIndex:(NSUInteger)index {
    [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_VFT atIndex:index];
}
- (void)setIndirectCommandBuffers:(const id<MTLIndirectCommandBuffer> *)icbs withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setIndirectCommandBuffer:nil atIndex:(range.location + i)];
}
- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)as atIndex:(NSUInteger)index {
    [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_VFT atIndex:index];
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)vft atIndex:(NSUInteger)index {
    [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_VFT atIndex:index];
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> *)vfts withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setVisibleFunctionTable:nil atIndex:(range.location + i)];
}
- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)ift atIndex:(NSUInteger)index {
    [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_VFT atIndex:index];
}
- (void)setIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> *)ifts withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setIntersectionFunctionTable:nil atIndex:(range.location + i)];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)ds atIndex:(NSUInteger)index {
    [self _writeHandle:0ULL expectedKind:NM_AIR_ARGBUF_VFT atIndex:index];
}
- (void)setDepthStencilStates:(const id<MTLDepthStencilState> *)dss withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setDepthStencilState:nil atIndex:(range.location + i)];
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

struct NnvFlatStitchArg {
    uint32_t isInput;
    uint32_t index;
};

struct NnvFlatStitchNode {
    std::string calleeName;
    std::vector<NnvFlatStitchArg> args;
};

@class NNVFunction;
@class NNVLibrary;

@interface NNVStitchGraphData : NSObject {
@public
    NSString *_symbolName;
    std::vector<NnvFlatStitchNode> _nodes;
    uint32_t _outputNodeIndex;
    NSArray<NNVFunction *> *_functions;
}
@end
@implementation NNVStitchGraphData
@end

@interface NNVFunction : NNVObject {
@public
    __weak id _device;
    NNVDeviceState *_state;
    __weak NNVLibrary *_parentLibrary;
    NSString *_name;
    NSString *_specializedName;
    MTLFunctionType _functionType;
    MTLFunctionOptions _options;
    NSData *_metallibData;
    NSData *_specializedBitcodeData;
    MTLFunctionConstantValues *_constantValues;
    NSArray<MTLAttribute *> *_vertexAttributes;
    os_unfair_lock _fcLock;
    BOOL _hasFcMeta;
    NSDictionary<NSString *, MTLFunctionConstant *> *_functionConstantsDictionary;
    NSSet<NSNumber *> *_declaredFcIndices;
    BOOL _stitchReflectionParsed;
    NSArray *_stitchArguments;
    id _stitchReturnType;
    uint8_t _bitCodeHash[32];
    uint8_t _fcHash[32];
    BOOL _isStitched;
    NNVStitchGraphData *_stitchData;
}
- (void)_ensureFunctionConstantMetadata;
- (NNVFunction *)cloneWithConstants:(MTLFunctionConstantValues *)constants
                            options:(MTLFunctionOptions)options
                    specializedName:(NSString *)specializedName;
@end

@interface NSObject (NnvMetalReflectionSPI)
- (instancetype)initWithDataType:(NSUInteger)dataType;
- (instancetype)initWithMembers:(const void *)members count:(NSUInteger)count typeName:(NSString *)typeName;
- (instancetype)initWithName:(NSString *)name type:(NSUInteger)type access:(NSUInteger)access index:(NSUInteger)index active:(BOOL)active arrayLength:(NSUInteger)arrayLength typeDescription:(id)typeDescription;
@end

// Parse AIRR FlatBuffer reflection for stitchable/visible/CIKernel functions (CoreImage CIKernel SPI).
static void nnv_parse_airr_function_reflection(NSData *metallib, NSString *funcName, NSArray **outArgs, id *outRet) {
    if (!metallib || !funcName || metallib.length < 88) return;
    const uint8_t *file = static_cast<const uint8_t *>(metallib.bytes);
    const size_t length = metallib.length;
    const char *wanted = funcName.UTF8String;
    if (!file || !wanted || memcmp(file, "MTLB", 4) != 0) return;
    uint64_t listAt = 0, listSz = 0;
    memcpy(&listAt, file + 24, 8);
    memcpy(&listSz, file + 32, 8);
    if (listAt > length - 4 || listSz > length - listAt) return;
    size_t ext = static_cast<size_t>(listAt + listSz);
    if (ext + 4 <= length && memcmp(file + ext, "ENDT", 4) == 0) ext += 4;
    uint64_t rlstAt = 0, rlstSz = 0;
    bool haveRlst = false;
    while (ext + 4 <= length && memcmp(file + ext, "ENDT", 4) != 0) {
        if (ext + 6 > length) break;
        uint16_t n = 0;
        memcpy(&n, file + ext + 4, 2);
        if (n > length - (ext + 6)) break;
        if (memcmp(file + ext, "RLST", 4) == 0 && n >= 16) {
            memcpy(&rlstAt, file + ext + 6, 8);
            memcpy(&rlstSz, file + ext + 14, 8);
            haveRlst = true;
            break;
        }
        ext += 6 + n;
    }
    if (!haveRlst || rlstAt > length || rlstSz > length - rlstAt) return;
    uint32_t fnCount = 0;
    memcpy(&fnCount, file + listAt, 4);
    size_t pos = static_cast<size_t>(listAt) + 4;
    uint64_t rfltOff = 0;
    bool haveRflt = false;
    for (uint32_t i = 0; i < fnCount && pos + 4 <= length; i++) {
        uint32_t sz = 0;
        memcpy(&sz, file + pos, 4);
        if (sz < 8 || sz > length - pos) break;
        const size_t end = pos + sz;
        std::string nm;
        uint64_t r = 0;
        bool gotR = false;
        for (size_t t = pos + 4; t + 4 <= end && memcmp(file + t, "ENDT", 4) != 0;) {
            if (t + 6 > end) break;
            uint16_t n = 0;
            memcpy(&n, file + t + 4, 2);
            const uint8_t *v = file + t + 6;
            if (n > end - (t + 6)) break;
            if (memcmp(file + t, "NAME", 4) == 0) nm.assign(reinterpret_cast<const char *>(v), strnlen(reinterpret_cast<const char *>(v), n));
            else if (memcmp(file + t, "RFLT", 4) == 0 && n >= 8) { memcpy(&r, v, 8); gotR = true; }
            t += 6 + n;
        }
        if (nm == wanted && gotR) { rfltOff = r; haveRflt = true; break; }
        pos = end;
    }
    if (!haveRflt || rfltOff > rlstSz || rlstSz - rfltOff < 8) return;
    const size_t entAt = static_cast<size_t>(rlstAt + rfltOff);
    uint32_t entSz = 0;
    memcpy(&entSz, file + entAt, 4);
    if (entSz < 12 || entSz > length - entAt) return;
    const uint8_t *fb = nullptr;
    size_t fbLen = 0;
    for (size_t t = entAt + 4; t + 4 <= entAt + entSz && memcmp(file + t, "ENDT", 4) != 0;) {
        if (t + 8 > entAt + entSz) break;
        uint32_t n32 = 0;
        memcpy(&n32, file + t + 4, 4);
        if (n32 > entAt + entSz - (t + 8)) break;
        if (memcmp(file + t, "RBUF", 4) == 0 && n32 >= 16) {
            const uint8_t *p = file + t + 8;
            for (size_t a = 4; a + 4 <= n32 && a <= 24; a++) {
                if (memcmp(p + a, "AIRR", 4) == 0) { fb = p + (a - 4); fbLen = n32 - (a - 4); break; }
            }
            break;
        }
        t += 8 + n32;
    }
    if (!fb || fbLen < 32) return;
    auto rdU16 = [&](size_t o, uint16_t &v) -> bool { if (o + 2 > fbLen) return false; memcpy(&v, fb + o, 2); return true; };
    auto rdU32 = [&](size_t o, uint32_t &v) -> bool { if (o + 4 > fbLen) return false; memcpy(&v, fb + o, 4); return true; };
    auto rdI32 = [&](size_t o, int32_t &v) -> bool { if (o + 4 > fbLen) return false; memcpy(&v, fb + o, 4); return true; };
    auto fieldOff = [&](size_t tbl, size_t idx, size_t &out) -> bool {
        int32_t soff = 0;
        if (!rdI32(tbl, soff)) return false;
        if (soff < 0 && static_cast<size_t>(-soff) > fbLen - tbl) return false;
        if (soff > 0 && static_cast<size_t>(soff) > tbl) return false;
        const size_t vt = static_cast<size_t>(static_cast<int64_t>(tbl) - static_cast<int64_t>(soff));
        uint16_t vsz = 0;
        if (!rdU16(vt, vsz) || vt + vsz > fbLen) return false;
        const size_t slot = 4 + idx * 2;
        if (slot + 2 > vsz) return false;
        uint16_t fo = 0;
        if (!rdU16(vt + slot, fo) || !fo || tbl + fo > fbLen) return false;
        out = tbl + fo;
        return true;
    };
    auto rdStr = [&](size_t f) -> NSString * {
        uint32_t rel = 0;
        if (!rdU32(f, rel) || rel > fbLen - f) return nil;
        const size_t s = f + rel;
        uint32_t n = 0;
        if (!rdU32(s, n) || n > fbLen - (s + 4)) return nil;
        return [[NSString alloc] initWithBytes:fb + s + 4 length:n encoding:NSUTF8StringEncoding];
    };
    uint32_t root = 0;
    if (!rdU32(0, root) || root >= fbLen) return;
    size_t f1 = 0;
    if (!fieldOff(root, 1, f1)) return;
    uint32_t vecRel = 0;
    if (!rdU32(f1, vecRel) || vecRel > fbLen - f1) return;
    const size_t vecAt = f1 + vecRel;
    uint32_t nNodes = 0;
    if (!rdU32(vecAt, nNodes) || nNodes == 0 || nNodes > 4096 || static_cast<size_t>(nNodes) * 4 > fbLen - (vecAt + 4)) return;
    struct AirrNode { uint16_t utype; size_t sub; bool hasSub; };
    std::vector<AirrNode> nodes(nNodes);
    for (uint32_t i = 0; i < nNodes; i++) {
        const size_t e = vecAt + 4 + i * 4;
        uint32_t rel = 0;
        if (!rdU32(e, rel) || rel > fbLen - e) return;
        const size_t tbl = e + rel;
        size_t nf0 = 0, nf1 = 0;
        if (fieldOff(tbl, 0, nf0)) { uint16_t ut = 0; if (rdU16(nf0, ut)) nodes[i].utype = ut; }
        if (fieldOff(tbl, 1, nf1)) { uint32_t sr = 0; if (rdU32(nf1, sr) && sr <= fbLen - nf1) { nodes[i].sub = nf1 + sr; nodes[i].hasSub = true; } }
    }
    if (!nodes[0].hasSub) return;
    size_t sigField = 0;
    if (!fieldOff(nodes[0].sub, 1, sigField)) return;
    uint32_t sigRel = 0;
    if (!rdU32(sigField, sigRel) || sigRel > fbLen - sigField) return;
    const size_t sigTbl = sigField + sigRel;
    Class typeCls = NSClassFromString(@"MTLTypeInternal");
    Class structCls = NSClassFromString(@"MTLStructTypeInternal");
    Class bindCls = NSClassFromString(@"MTLBindingInternal");
    if (!typeCls || !structCls || !bindCls) return;
    auto scalarBase = [](uint16_t ut) -> NSUInteger {
        switch (ut) {
            case 0x1002: return MTLDataTypeBool;   case 0x1003: return MTLDataTypeChar;
            case 0x1004: return MTLDataTypeUChar;  case 0x1005: return MTLDataTypeShort;
            case 0x1006: return MTLDataTypeUShort; case 0x1007: return MTLDataTypeInt;
            case 0x1008: return MTLDataTypeUInt;   case 0x1009: return MTLDataTypeLong;
            case 0x100a: return MTLDataTypeULong;  case 0x100d: return MTLDataTypeHalf;
            case 0x100e: return MTLDataTypeFloat;  default: return MTLDataTypeNone;
        }
    };
    auto makeMtlType = [&](uint32_t tidx) -> id {
        if (tidx >= nNodes) return nil;
        const AirrNode &nd = nodes[tidx];
        if (nd.utype == 0x101c && nd.hasSub) {
            size_t nf = 0;
            NSString *sname = fieldOff(nd.sub, 3, nf) ? rdStr(nf) : nil;
            return [[structCls alloc] initWithMembers:nullptr count:0 typeName:sname ?: @""];
        }
        if (nd.utype == 0x1011 && nd.hasSub) {
            size_t ef = 0, cf = 0;
            uint32_t eidx = 0, cnt = 0;
            if (fieldOff(nd.sub, 3, ef) && fieldOff(nd.sub, 4, cf) && rdU32(ef, eidx) && rdU32(cf, cnt) && eidx < nNodes && cnt >= 1 && cnt <= 4) {
                const NSUInteger base = scalarBase(nodes[eidx].utype);
                if (base != MTLDataTypeNone) return [[typeCls alloc] initWithDataType:base + (cnt - 1)];
            }
        }
        if (nd.utype == 0x1013 && nd.hasSub) {
            size_t ef = 0, cf = 0, rf = 0;
            uint32_t eidx = 0, cols = 0, rows = 0;
            if (fieldOff(nd.sub, 3, ef) && fieldOff(nd.sub, 4, cf) && fieldOff(nd.sub, 5, rf) &&
                rdU32(ef, eidx) && rdU32(cf, cols) && rdU32(rf, rows) && eidx < nNodes && cols >= 2 && cols <= 4 && rows >= 2 && rows <= 4) {
                const uint16_t eu = nodes[eidx].utype;
                if (eu == 0x100e) return [[typeCls alloc] initWithDataType:MTLDataTypeFloat2x2 + (cols - 2) * 3 + (rows - 2)];
                if (eu == 0x100d) return [[typeCls alloc] initWithDataType:MTLDataTypeHalf2x2 + (cols - 2) * 3 + (rows - 2)];
            }
        }
        const NSUInteger base = scalarBase(nd.utype);
        return base != MTLDataTypeNone ? [[typeCls alloc] initWithDataType:base] : nil;
    };
    size_t retField = 0;
    uint32_t retIdx = 0;
    if (fieldOff(sigTbl, 0, retField) && rdU32(retField, retIdx)) *outRet = makeMtlType(retIdx);
    size_t paramsField = 0;
    uint32_t paramsRel = 0;
    if (fieldOff(sigTbl, 1, paramsField) && rdU32(paramsField, paramsRel) && paramsRel <= fbLen - paramsField) {
        const size_t pvec = paramsField + paramsRel;
        uint32_t pcnt = 0;
        if (rdU32(pvec, pcnt) && pcnt <= 256 && static_cast<size_t>(pcnt) * 4 <= fbLen - (pvec + 4)) {
            NSMutableArray *arr = [NSMutableArray arrayWithCapacity:pcnt];
            for (uint32_t i = 0; i < pcnt; i++) {
                uint32_t pidx = 0;
                if (!rdU32(pvec + 4 + i * 4, pidx) || pidx >= nNodes || !nodes[pidx].hasSub) continue;
                size_t tf = 0, nf = 0;
                uint32_t tidx = 0;
                NSString *pname = fieldOff(nodes[pidx].sub, 1, nf) ? rdStr(nf) : @"";
                id mtype = (fieldOff(nodes[pidx].sub, 0, tf) && rdU32(tf, tidx)) ? makeMtlType(tidx) : nil;
                if (!mtype) mtype = [[typeCls alloc] initWithDataType:MTLDataTypeNone];
                // CoreImage CIKernelReflection::reflect checks arg.type == 28 (or 18) for non-struct
                // value parameters (float/float2/float4/etc.) and drops type == 0 (MTLBindingTypeBuffer),
                // causing CIKernelReflection::consolidate to crash when consolidating CIKernels.
                const NSUInteger btype = [mtype isKindOfClass:structCls] ? 0u : 28u;
                id binding = [[bindCls alloc] initWithName:pname ?: @"" type:btype access:0 index:i active:YES arrayLength:1 typeDescription:mtype];
                if (binding) [arr addObject:binding];
            }
            *outArgs = arr;
        }
    }
}

static BOOL nnv_extract_fc_values(NNVFunction *fn, std::vector<NmAirFuncConstValue> &outFcBuf, uint8_t *outFcHash32 = nullptr);

@implementation NNVFunction
+ (const char *)nnvRefClass { return "_MTLFunction"; }
- (instancetype)init {
    self = [super init];
    if (self) {
        _fcLock = OS_UNFAIR_LOCK_INIT;
        CC_SHA256("", 0, _fcHash);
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
    fn->_parentLibrary = _parentLibrary;
    fn->_name = [_name copy];
    fn->_specializedName = specializedName ? [specializedName copy] : nil;
    fn->_functionType = _functionType;
    fn->_options = options;
    fn->_metallibData = _metallibData;
    fn->_constantValues = constants ? [constants copy] : nil;
    fn->_vertexAttributes = _vertexAttributes;
    fn->_isStitched = _isStitched;
    fn->_stitchData = _stitchData;
    memcpy(fn->_bitCodeHash, _bitCodeHash, sizeof(fn->_bitCodeHash));
    os_unfair_lock_lock(&_fcLock);
    fn->_hasFcMeta = _hasFcMeta;
    fn->_functionConstantsDictionary = _functionConstantsDictionary;
    fn->_declaredFcIndices = _declaredFcIndices;
    fn->_stitchReflectionParsed = _stitchReflectionParsed;
    fn->_stitchArguments = _stitchArguments;
    fn->_stitchReturnType = _stitchReturnType;
    os_unfair_lock_unlock(&_fcLock);
    if (fn->_constantValues) {
        std::vector<NmAirFuncConstValue> fcTmp;
        (void)nnv_extract_fc_values(fn, fcTmp, fn->_fcHash);
    } else {
        CC_SHA256("", 0, fn->_fcHash);
    }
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
- (void)_ensureStitchReflection {
    os_unfair_lock_lock(&_fcLock);
    if (_stitchReflectionParsed) {
        os_unfair_lock_unlock(&_fcLock);
        return;
    }
    _stitchReflectionParsed = YES;
    NSData *ml = _metallibData;
    NSString *nm = _name;
    os_unfair_lock_unlock(&_fcLock);
    if (ml && ml.length >= 88 && nm && nm.length > 0) {
        NSArray *args = nil;
        id ret = nil;
        nnv_parse_airr_function_reflection(ml, nm, &args, &ret);
        os_unfair_lock_lock(&_fcLock);
        _stitchArguments = args;
        _stitchReturnType = ret;
        os_unfair_lock_unlock(&_fcLock);
    }
}
- (void)reflectionWithOptions:(MTLPipelineOption)options completionHandler:(void (^)(id))completionHandler {
    if (completionHandler) completionHandler(nil);
}
- (MTLFunctionOptions)options { return _options; }
- (NSArray *)arguments {
    [self _ensureStitchReflection];
    os_unfair_lock_lock(&_fcLock);
    NSArray *args = _stitchArguments ?: @[];
    os_unfair_lock_unlock(&_fcLock);
    return args;
}
- (NSUInteger)patchType { return MTLPatchTypeNone; }
- (NSArray<MTLAttribute *> *)patchControlPointAttributes { return @[]; }
- (id)returnType {
    [self _ensureStitchReflection];
    os_unfair_lock_lock(&_fcLock);
    id ret = _stitchReturnType;
    os_unfair_lock_unlock(&_fcLock);
    return ret;
}
- (id)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex {
    if (bufferIndex > UINT32_MAX || !_metallibData || _metallibData.length == 0 || !_name || _name.length == 0) {
        return nil;
    }
    std::vector<NmAirFuncConstValue> fcBuf;
    (void)nnv_extract_fc_values(self, fcBuf);
    NmAirInspectedArgBuf inspected{};
    NmAirStatus st = nm_nak_metallib_inspect_argument_buffer(
        static_cast<const uint8_t *>(_metallibData.bytes), _metallibData.length,
        _name.UTF8String, static_cast<uint32_t>(bufferIndex),
        fcBuf.empty() ? nullptr : fcBuf.data(), static_cast<uint32_t>(fcBuf.size()),
        &inspected);
    if (st != NM_AIR_OK || inspected.layout_count == 0u || !inspected.layouts) {
        nm_nak_free_inspected_argument_buffer(&inspected);
        return nil;
    }
    auto table = std::make_shared<NnvArgBufTable>();
    table->layouts.reserve(inspected.layout_count);
    for (uint32_t i = 0u; i < inspected.layout_count; ++i) {
        const NmAirArgBufLayout &l = inspected.layouts[i];
        table->layouts.push_back(NnvArgBufLayoutEntry{l.encoded_length, l.alignment, l.slot_start, l.slot_count});
    }
    table->slots.reserve(inspected.slot_count);
    for (uint32_t i = 0u; i < inspected.slot_count; ++i) {
        const NmAirArgBufSlot &s = inspected.slots[i];
        table->slots.push_back(NnvArgBufSlotEntry{s.argument_index, s.kind, s.byte_offset, s.byte_size, s.nested_layout});
    }
    nm_nak_free_inspected_argument_buffer(&inspected);
    return [NNVArgumentEncoder _encoderWithDevice:_device table:std::move(table) layoutIndex:0u];
}
- (id)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex reflection:(id *)reflection {
    if (reflection) *reflection = nil;
    return [self newArgumentEncoderWithBufferIndex:bufferIndex];
}
- (id)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex pipelineLibrary:(id)pipelineLibrary {
    (void)pipelineLibrary;
    return [self newArgumentEncoderWithBufferIndex:bufferIndex];
}
- (id)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex reflection:(id *)reflection pipelineLibrary:(id)pipelineLibrary {
    (void)pipelineLibrary;
    return [self newArgumentEncoderWithBufferIndex:bufferIndex reflection:reflection];
}
- (const char *)unpackedFilePath { return nullptr; }
- (const void *)bitCodeHash { return _bitCodeHash; }
- (NSString *)filePath { return nil; }
- (NSInteger)lineNumber { return 0; }
- (NSString *)unpackedFilePathString { return nil; }
@end

static BOOL nnv_extract_fc_values(NNVFunction *fn, std::vector<NmAirFuncConstValue> &outFcBuf, uint8_t *outFcHash32) {
    outFcBuf.clear();
    CC_SHA256_CTX fcSha;
    if (outFcHash32) CC_SHA256_Init(&fcSha);
    MTLFunctionConstantValues *cv = fn ? fn->_constantValues : nil;
    if (!cv || !fn) {
        if (outFcHash32) CC_SHA256_Final(outFcHash32, &fcSha);
        return YES;
    }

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
        if (outFcHash32) CC_SHA256_Update(&fcSha, &kv.second, sizeof(NmAirFuncConstValue));
        outFcBuf.push_back(kv.second);
    }
    if (outFcHash32) CC_SHA256_Final(outFcHash32, &fcSha);
    return YES;
}

@interface NNVLibrary : NNVObject {
@public
    __weak id _device;
    NNVDeviceState *_state;
    NSData *_data;
    os_unfair_lock _functionsLock;
    NSMutableDictionary<NSString *, NNVFunction *> *_functions;
    NSArray<NSString *> *_externFunctionNames;
    os_unfair_lock _appleLibLock;
    id _appleLibrary;
}
@end

@implementation NNVLibrary
+ (const char *)nnvRefClass { return "_MTLLibrary"; }
- (instancetype)init {
    self = [super init];
    if (self) {
        _functionsLock = OS_UNFAIR_LOCK_INIT;
        _appleLibLock = OS_UNFAIR_LOCK_INIT;
        _functions = [[NSMutableDictionary alloc] init];
        _externFunctionNames = @[];
    }
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSArray<NSString *> *)functionNames {
    os_unfair_lock_lock(&_functionsLock);
    NSArray<NSString *> *keys = _functions.allKeys ?: @[];
    os_unfair_lock_unlock(&_functionsLock);
    return keys;
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)functionName {
    if (!functionName) return nil;
    static std::atomic<uint32_t> sFnLog{0};
    if (sFnLog.fetch_add(1, std::memory_order_relaxed) == 0U) {
        nnv_klog("first newFunction %s", functionName.UTF8String ?: "<nil>");
    }
    os_unfair_lock_lock(&_functionsLock);
    NNVFunction *proto = _functions[functionName];
    os_unfair_lock_unlock(&_functionsLock);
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
        if (error) *error = nnv_make_library_error(MTLLibraryErrorFunctionNotFound, @"functionName is nil");
        return nil;
    }
    static std::atomic<uint32_t> sFnSpecLog{0};
    if (sFnSpecLog.fetch_add(1, std::memory_order_relaxed) == 0U) {
        nnv_klog("first newFunctionWithCV %s cv=%d", name.UTF8String ?: "<nil>", constantValues ? 1 : 0);
    }
    os_unfair_lock_lock(&_functionsLock);
    NNVFunction *proto = _functions[name];
    os_unfair_lock_unlock(&_functionsLock);
    if (!proto) {
        if (error) {
            *error = nnv_make_library_error(MTLLibraryErrorFunctionNotFound,
                                            [NSString stringWithFormat:@"function '%@' not found", name]);
        }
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
- (NSArray<NSString *> *)externFunctionNames { return _externFunctionNames ?: @[]; }
- (id<MTLFunction>)newExternFunctionWithName:(NSString *)name { return [self newFunctionWithName:name]; }
@end

// ============================================================================
// Compiled Shader Artifact (SPH + SASS / QMD in GPU BO)
// ============================================================================
struct NnvCachedStageEntry {
    __weak NNVDeviceState *state = nil;
    NnvBoAlloc codeBo{};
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
    uint32_t inlineTscShifted[NM_NAK_CB0_MAX_INLINE_SAMPLER_SLOTS]{};
    uint32_t inlineSamplerCount = 0;
    uint32_t fbFetchMask = 0;
    uint32_t rwBufMask = 0;
    uint64_t rwTexMask[2]{0ULL, 0ULL};
    char fnName[96]{};

    ~NnvCachedStageEntry() {
        NNVDeviceState *st = state;
        if (st && st->_hw && codeBo.handle != 0) {
            os_unfair_lock_lock(&st->_lock);
            [st releaseBo:&codeBo];
            os_unfair_lock_unlock(&st->_lock);
        }
    }
};

struct NnvCompiledStage {
    bool valid = false;
    bool fallback = false;
    NnvBoAlloc codeBo{};
    std::shared_ptr<NnvCachedStageEntry> cacheRef;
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
    uint32_t inlineTscShifted[NM_NAK_CB0_MAX_INLINE_SAMPLER_SLOTS]{};
    uint32_t inlineSamplerCount = 0;
    uint32_t fbFetchMask = 0;
    uint32_t rwBufMask = 0;
    uint64_t rwTexMask[2]{0ULL, 0ULL};
    char fnName[96]{};
};

static constexpr uint64_t kNnvCompiledCacheMaxBytes = 256ULL * 1024ULL * 1024ULL;
static constexpr size_t kNnvCompiledCacheMaxEntries = 4096U;

static inline void nnv_populate_stage_from_cache(const std::shared_ptr<NnvCachedStageEntry> &entry,
                                                 NnvCompiledStage *out) {
    out->valid = true;
    out->fallback = false;
    out->codeBo = entry->codeBo;
    out->cacheRef = entry;
    out->codeBytes = entry->codeBytes;
    out->numGprs = entry->numGprs;
    out->inputCount = entry->inputCount;
    memcpy(out->qmdWords, entry->qmdWords, sizeof(out->qmdWords));
    out->qmdSizeB = entry->qmdSizeB;
    out->smemSizeB = entry->smemSizeB;
    out->slmSize = entry->slmSize;
    out->crsSize = entry->crsSize;
    out->maxWarpsPerSm = entry->maxWarpsPerSm;
    out->imageblockSampleBytes = entry->imageblockSampleBytes;
    memcpy(out->localSize, entry->localSize, sizeof(out->localSize));
    memcpy(out->outVaryings, entry->outVaryings, sizeof(out->outVaryings));
    out->outVaryingCount = entry->outVaryingCount;
    memcpy(out->inlineTscShifted, entry->inlineTscShifted, sizeof(out->inlineTscShifted));
    out->inlineSamplerCount = entry->inlineSamplerCount;
    out->fbFetchMask = entry->fbFetchMask;
    out->rwBufMask = entry->rwBufMask;
    out->rwTexMask[0] = entry->rwTexMask[0];
    out->rwTexMask[1] = entry->rwTexMask[1];
    memcpy(out->fnName, entry->fnName, sizeof(out->fnName));
}

// ============================================================================
// Process-Wide os_unfair_lock Hot In-Memory .nmnak SASS + Metadata LRU Cache
// ============================================================================
// Sits directly in front of the on-disk .nmnak v3 cache (`nm_nak_cache_load`) so
// repeated pipeline creations across contexts, layers, or multiple NNVDeviceStates
// hit RAM in sub-microseconds with zero open/fstat/read syscalls, zero SHA-256
// verification, and zero heap allocation/deallocation while holding os_unfair_lock.
static constexpr uint32_t kNnvHotNakCacheMaxEntries     = 512U;
static constexpr uint32_t kNnvHotNakCacheBuckets        = 1024U;
static constexpr size_t   kNnvHotNakCacheMaxBytes       = 32ULL * 1024ULL * 1024ULL;
static constexpr size_t   kNnvHotNakCacheMaxSingleBytes = 4ULL * 1024ULL * 1024ULL;
static constexpr uint16_t kNnvHotNakNilIdx              = 0xFFFFU;

struct NnvHotNakBlobEntry {
    NmNakCompiledShader shader{};
    size_t approxBytes = 0U;
    ~NnvHotNakBlobEntry() {
        nm_nak_shader_free(&shader);
    }
};

struct NnvHotNakSlot {
    uint32_t chipId = 0U;
    std::array<uint8_t, 32> key{};
    std::shared_ptr<const NnvHotNakBlobEntry> blob;
    uint16_t lruPrev = kNnvHotNakNilIdx;
    uint16_t lruNext = kNnvHotNakNilIdx;
    uint16_t hashNext = kNnvHotNakNilIdx;
    bool occupied = false;
};

struct NnvHotNakTable {
    NnvHotNakSlot slots[kNnvHotNakCacheMaxEntries]{};
    uint16_t buckets[kNnvHotNakCacheBuckets];
    uint16_t freeList[kNnvHotNakCacheMaxEntries];
    uint32_t freeCount = kNnvHotNakCacheMaxEntries;
    uint16_t lruHead = kNnvHotNakNilIdx;
    uint16_t lruTail = kNnvHotNakNilIdx;
    uint32_t count = 0U;
    size_t totalBytes = 0U;

    NnvHotNakTable() {
        for (uint32_t i = 0U; i < kNnvHotNakCacheBuckets; ++i) {
            buckets[i] = kNnvHotNakNilIdx;
        }
        for (uint32_t i = 0U; i < kNnvHotNakCacheMaxEntries; ++i) {
            freeList[i] = static_cast<uint16_t>(kNnvHotNakCacheMaxEntries - 1U - i);
        }
    }
};

static os_unfair_lock gHotNakCacheLock = OS_UNFAIR_LOCK_INIT;

static NnvHotNakTable *nnv_hot_nak_table(void) {
    static NnvHotNakTable *sTable = nullptr;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *e = getenv("NNV_HOT_SHADER_CACHE");
        if (!(e && e[0] == '0')) {
            sTable = new (std::nothrow) NnvHotNakTable();
        }
    });
    return sTable;
}

static inline uint32_t nnv_hot_nak_bucket(uint32_t chipId, const std::array<uint8_t, 32> &key) {
    uint64_t h = 0ULL;
    std::memcpy(&h, key.data(), sizeof(h));
    h ^= static_cast<uint64_t>(chipId) * 0x9E3779B97F4A7C15ULL;
    return static_cast<uint32_t>((h ^ (h >> 32U)) & (kNnvHotNakCacheBuckets - 1U));
}

static inline void nnv_hot_nak_lru_detach(NnvHotNakTable *t, uint16_t idx) {
    NnvHotNakSlot &s = t->slots[idx];
    if (s.lruPrev != kNnvHotNakNilIdx) {
        t->slots[s.lruPrev].lruNext = s.lruNext;
    } else {
        t->lruHead = s.lruNext;
    }
    if (s.lruNext != kNnvHotNakNilIdx) {
        t->slots[s.lruNext].lruPrev = s.lruPrev;
    } else {
        t->lruTail = s.lruPrev;
    }
    s.lruPrev = kNnvHotNakNilIdx;
    s.lruNext = kNnvHotNakNilIdx;
}

static inline void nnv_hot_nak_lru_push_front(NnvHotNakTable *t, uint16_t idx) {
    NnvHotNakSlot &s = t->slots[idx];
    s.lruPrev = kNnvHotNakNilIdx;
    s.lruNext = t->lruHead;
    if (t->lruHead != kNnvHotNakNilIdx) {
        t->slots[t->lruHead].lruPrev = idx;
    } else {
        t->lruTail = idx;
    }
    t->lruHead = idx;
}

static inline void nnv_hot_nak_hash_unlink(NnvHotNakTable *t, uint16_t idx) {
    NnvHotNakSlot &s = t->slots[idx];
    const uint32_t b = nnv_hot_nak_bucket(s.chipId, s.key);
    uint16_t *link = &t->buckets[b];
    while (*link != kNnvHotNakNilIdx) {
        if (*link == idx) {
            *link = s.hashNext;
            s.hashNext = kNnvHotNakNilIdx;
            return;
        }
        link = &t->slots[*link].hashNext;
    }
}

static inline std::shared_ptr<const NnvHotNakBlobEntry> nnv_hot_nak_evict_slot(NnvHotNakTable *t, uint16_t idx) {
    nnv_hot_nak_lru_detach(t, idx);
    nnv_hot_nak_hash_unlink(t, idx);
    NnvHotNakSlot &s = t->slots[idx];
    std::shared_ptr<const NnvHotNakBlobEntry> old = std::move(s.blob);
    if (old && t->totalBytes >= old->approxBytes) {
        t->totalBytes -= old->approxBytes;
    } else {
        t->totalBytes = 0U;
    }
    s.occupied = false;
    s.chipId = 0U;
    if (t->count > 0U) t->count -= 1U;
    t->freeList[t->freeCount++] = idx;
    return old;
}

static inline uint16_t nnv_hot_nak_find_locked(NnvHotNakTable *t, uint32_t chipId,
                                               const std::array<uint8_t, 32> &key) {
    const uint32_t b = nnv_hot_nak_bucket(chipId, key);
    uint16_t cur = t->buckets[b];
    while (cur != kNnvHotNakNilIdx) {
        const NnvHotNakSlot &s = t->slots[cur];
        if (s.occupied && s.chipId == chipId && s.key == key) {
            return cur;
        }
        cur = s.hashNext;
    }
    return kNnvHotNakNilIdx;
}

static bool nnv_hot_nak_cache_has(uint32_t chipId, const std::array<uint8_t, 32> &key) {
    NnvHotNakTable *t = nnv_hot_nak_table();
    if (!t) return false;
    os_unfair_lock_lock(&gHotNakCacheLock);
    const uint16_t idx = nnv_hot_nak_find_locked(t, chipId, key);
    if (idx != kNnvHotNakNilIdx && t->lruHead != idx) {
        nnv_hot_nak_lru_detach(t, idx);
        nnv_hot_nak_lru_push_front(t, idx);
    }
    os_unfair_lock_unlock(&gHotNakCacheLock);
    return idx != kNnvHotNakNilIdx;
}

static bool nnv_hot_nak_cache_lookup(uint32_t chipId,
                                     const std::array<uint8_t, 32> &key,
                                     NmNakCompiledShader *outCompiled) {
    if (!outCompiled) return false;
    NnvHotNakTable *t = nnv_hot_nak_table();
    if (!t) return false;
    std::shared_ptr<const NnvHotNakBlobEntry> hit;
    os_unfair_lock_lock(&gHotNakCacheLock);
    const uint16_t idx = nnv_hot_nak_find_locked(t, chipId, key);
    if (idx != kNnvHotNakNilIdx) {
        if (t->lruHead != idx) {
            nnv_hot_nak_lru_detach(t, idx);
            nnv_hot_nak_lru_push_front(t, idx);
        }
        hit = t->slots[idx].blob;
    }
    os_unfair_lock_unlock(&gHotNakCacheLock);
    if (!hit) return false;
    return nm_nak_shader_clone(&hit->shader, outCompiled) == NM_AIR_OK;
}

static void nnv_hot_nak_cache_store(uint32_t chipId,
                                    const std::array<uint8_t, 32> &key,
                                    const NmNakCompiledShader &src) {
    if (!src.sass_bytes || src.sass_byte_count == 0U) return;
    NnvHotNakTable *t = nnv_hot_nak_table();
    if (!t) return;
    const size_t approxBytes =
        sizeof(NnvHotNakBlobEntry) + src.sass_byte_count +
        static_cast<size_t>(src.binding_count) * sizeof(NmAirBinding) +
        static_cast<size_t>(src.input_count + src.output_count) * sizeof(NmAirIoSlot) +
        static_cast<size_t>(src.func_constant_count) * sizeof(NmAirFuncConstInfo) +
        static_cast<size_t>(src.inline_sampler_count) * sizeof(NmAirInlineSamplerInfo);
    if (approxBytes > kNnvHotNakCacheMaxSingleBytes || approxBytes > kNnvHotNakCacheMaxBytes) {
        return;
    }
    if (nnv_hot_nak_cache_has(chipId, key)) {
        return;
    }

    auto entry = std::make_shared<NnvHotNakBlobEntry>();
    if (nm_nak_shader_clone(&src, &entry->shader) != NM_AIR_OK) {
        return;
    }
    entry->approxBytes = approxBytes;

    for (;;) {
        std::shared_ptr<const NnvHotNakBlobEntry> dropBatch[16];
        uint32_t dropCnt = 0U;
        bool done = false;

        os_unfair_lock_lock(&gHotNakCacheLock);
        const uint16_t existing = nnv_hot_nak_find_locked(t, chipId, key);
        if (existing != kNnvHotNakNilIdx) {
            if (t->lruHead != existing) {
                nnv_hot_nak_lru_detach(t, existing);
                nnv_hot_nak_lru_push_front(t, existing);
            }
            done = true;
        } else {
            while ((t->count >= kNnvHotNakCacheMaxEntries ||
                    (t->count > 0U && t->totalBytes + approxBytes > kNnvHotNakCacheMaxBytes)) &&
                   t->lruTail != kNnvHotNakNilIdx &&
                   dropCnt < 16U) {
                dropBatch[dropCnt++] = nnv_hot_nak_evict_slot(t, t->lruTail);
            }
            if (t->count < kNnvHotNakCacheMaxEntries &&
                (t->count == 0U || t->totalBytes + approxBytes <= kNnvHotNakCacheMaxBytes) &&
                t->freeCount > 0U) {
                const uint16_t slotIdx = t->freeList[--t->freeCount];
                const uint32_t b = nnv_hot_nak_bucket(chipId, key);
                NnvHotNakSlot &s = t->slots[slotIdx];
                s.chipId = chipId;
                s.key = key;
                s.blob = std::move(entry);
                s.occupied = true;
                s.hashNext = t->buckets[b];
                t->buckets[b] = slotIdx;
                nnv_hot_nak_lru_push_front(t, slotIdx);
                t->count += 1U;
                t->totalBytes += approxBytes;
                done = true;
            } else if (t->lruTail == kNnvHotNakNilIdx) {
                done = true;
            }
        }
        os_unfair_lock_unlock(&gHotNakCacheLock);

        // Release evicted blobs outside os_unfair_lock.
        for (uint32_t i = 0U; i < dropCnt; ++i) {
            dropBatch[i].reset();
        }
        if (done) break;
    }
    entry.reset();
}

static void nnv_hot_nak_cache_purge(void) {
    NnvHotNakTable *t = nnv_hot_nak_table();
    if (!t) return;
    for (;;) {
        std::shared_ptr<const NnvHotNakBlobEntry> dropBatch[32];
        uint32_t dropCnt = 0U;
        bool empty = false;
        os_unfair_lock_lock(&gHotNakCacheLock);
        while (t->lruTail != kNnvHotNakNilIdx && dropCnt < 32U) {
            dropBatch[dropCnt++] = nnv_hot_nak_evict_slot(t, t->lruTail);
        }
        empty = (t->count == 0U || t->lruTail == kNnvHotNakNilIdx);
        os_unfair_lock_unlock(&gHotNakCacheLock);
        for (uint32_t i = 0U; i < dropCnt; ++i) {
            dropBatch[i].reset();
        }
        if (empty) break;
    }
}

// SM 8.7 (GA10B) CTA register-file budget helpers (matches Mesa nak/ir.rs:9820-9842):
// 65,536 32-bit GPRs per SM across 4 subpartitions; warps allocate in multiples of 4 (128 threads),
// GPRs allocate in multiples of 8 per thread. Exceeding 65,536 triggers MPC_HWW_ESR on all TPCs.
static inline uint32_t nnv_max_warps_for_gprs(uint32_t maxWarpsPerSm, uint32_t numGprs) {
    uint32_t g = std::max<uint32_t>(numGprs, 1U);
    g = (g + 7U) & ~7U;
    uint32_t regWarps = ((2048U / g) / 4U) * 4U;
    if (regWarps < 4U) regWarps = 4U;
    uint32_t limit = maxWarpsPerSm ? std::min<uint32_t>(maxWarpsPerSm, regWarps) : regWarps;
    limit = (limit / 4U) * 4U;
    return std::max<uint32_t>(4U, limit);
}

static inline uint32_t nnv_max_threads_for_stage(const NnvCompiledStage &cs) {
    if (!cs.valid) return 1024U;
    uint32_t w = nnv_max_warps_for_gprs(cs.maxWarpsPerSm, cs.numGprs);
    return std::min<uint32_t>(1024U, w * 32U);
}

static inline bool nnv_stage_fits_cta(const NnvCompiledStage &cs, uint32_t threads) {
    if (!cs.valid || threads == 0U || threads > 1024U) return false;
    uint32_t alignedThreads = (threads + 127U) & ~127U;
    uint32_t g = (std::max<uint32_t>(cs.numGprs, 1U) + 7U) & ~7U;
    return (static_cast<uint64_t>(alignedThreads) * static_cast<uint64_t>(g)) <= 65536ULL;
}

// Pointer-stable backing storage for C ABI NmAirLinkedFunction / NmAirStitchGraph arrays.
struct NnvLinkedCompileBundle {
    std::deque<std::string> strings;
    std::deque<std::vector<NmAirFuncConstValue>> fcArrays;
    std::deque<std::vector<NmAirStitchArg>> argArrays;
    std::deque<std::vector<NmAirStitchNode>> nodeArrays;
    std::deque<std::vector<NmAirLinkedFunction>> graphFuncArrays;
    std::vector<NmAirLinkedFunction> linkedFuncs;
    std::vector<NmAirStitchGraph> stitchedGraphs;
    std::unordered_set<std::string> visitingStitched;
    std::unordered_set<std::string> emittedStitched;

    const char *intern(const char *s) {
        strings.emplace_back(s ? s : "");
        return strings.back().c_str();
    }

    const char *internNS(NSString *s) {
        return intern((s && s.UTF8String) ? s.UTF8String : "");
    }

    BOOL appendLinkedFunction(NNVFunction *lf,
                              std::vector<NmAirLinkedFunction> &outVec,
                              BOOL allowStitchedRef) {
        if (!lf || !lf->_name || lf->_name.length == 0) {
            return NO;
        }
        NSString *effSym =
            (lf->_specializedName && lf->_specializedName.length > 0) ? lf->_specializedName : lf->_name;
        if (lf->_isStitched && lf->_stitchData != nil && !lf->_stitchData->_nodes.empty()) {
            if (!appendStitchedGraph(lf, effSym)) return NO;
            if (allowStitchedRef) {
                NmAirLinkedFunction ref{};
                const char *symPtr = internNS(effSym);
                ref.symbol_name = symPtr;
                ref.entry_name = symPtr;
                outVec.push_back(ref);
            }
            return YES;
        }
        if (!lf->_metallibData || lf->_metallibData.length == 0) {
            return NO;
        }
        NmAirLinkedFunction al{};
        al.symbol_name = internNS(effSym);
        const uint8_t *lfBytes = static_cast<const uint8_t *>(lf->_metallibData.bytes);
        const size_t lfLen = lf->_metallibData.length;
        if (nnv_is_raw_llvm_bitcode(lfBytes, lfLen)) {
            al.bitcode_bytes = lfBytes;
            al.bitcode_size = lfLen;
        } else {
            al.metallib_bytes = lfBytes;
            al.metallib_size = lfLen;
        }
        al.entry_name = internNS(lf->_name);
        if (lf->_constantValues) {
            fcArrays.emplace_back();
            (void)nnv_extract_fc_values(lf, fcArrays.back());
            if (!fcArrays.back().empty()) {
                al.func_constants = fcArrays.back().data();
                al.func_constant_count = static_cast<uint32_t>(fcArrays.back().size());
            }
        }
        outVec.push_back(al);
        return YES;
    }

    BOOL appendStitchedGraph(NNVFunction *fn, NSString *overrideSymbol) {
        NNVStitchGraphData *gd = fn ? fn->_stitchData : nil;
        if (!gd || gd->_nodes.empty() || gd->_outputNodeIndex >= gd->_nodes.size()) {
            return NO;
        }
        NSString *sym = (overrideSymbol && overrideSymbol.length > 0)
            ? overrideSymbol
            : ((gd->_symbolName && gd->_symbolName.length > 0) ? gd->_symbolName : fn->_name);
        const std::string symKey = (sym && sym.UTF8String) ? sym.UTF8String : "";
        if (emittedStitched.count(symKey)) {
            return YES;
        }
        if (visitingStitched.count(symKey)) {
            return NO;
        }
        visitingStitched.insert(symKey);

        nodeArrays.emplace_back();
        auto &nodes = nodeArrays.back();
        nodes.reserve(gd->_nodes.size());
        for (const auto &sn : gd->_nodes) {
            NmAirStitchNode cn{};
            cn.callee_name = intern(sn.calleeName.c_str());
            if (!sn.args.empty()) {
                argArrays.emplace_back();
                auto &args = argArrays.back();
                args.reserve(sn.args.size());
                for (const auto &sa : sn.args) {
                    args.push_back(NmAirStitchArg{sa.isInput ? 1u : 0u, sa.index});
                }
                cn.args = args.data();
                cn.arg_count = static_cast<uint32_t>(args.size());
            }
            nodes.push_back(cn);
        }

        graphFuncArrays.emplace_back();
        auto &gfuncs = graphFuncArrays.back();
        gfuncs.reserve(gd->_functions.count);
        for (NNVFunction *cf in gd->_functions) {
            if (!appendLinkedFunction(cf, gfuncs, NO)) {
                visitingStitched.erase(symKey);
                return NO;
            }
        }

        NmAirStitchGraph sg{};
        sg.symbol_name = internNS(sym);
        sg.nodes = nodes.data();
        sg.node_count = static_cast<uint32_t>(nodes.size());
        sg.output_node_index = gd->_outputNodeIndex;
        sg.functions = gfuncs.empty() ? nullptr : gfuncs.data();
        sg.function_count = static_cast<uint32_t>(gfuncs.size());
        stitchedGraphs.push_back(sg);
        visitingStitched.erase(symKey);
        emittedStitched.insert(symKey);
        return YES;
    }
};

static NSArray<NNVFunction *> *nnv_collect_linked_functions(MTLLinkedFunctions *lf) {
    if (!lf) return @[];
    NSMutableArray<NNVFunction *> *resolved = [[NSMutableArray alloc] init];
    NSMutableArray<NSArray *> *lists = [[NSMutableArray alloc] initWithArray:@[
        lf.functions ?: @[],
        lf.privateFunctions ?: @[],
        lf.binaryFunctions ?: @[],
    ]];
    NSDictionary<NSString *, NSArray<id<MTLFunction>> *> *groups = lf.groups;
    for (NSString *key in [groups.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
        NSArray *group = groups[key];
        if ([group isKindOfClass:[NSArray class]]) [lists addObject:group];
    }
    std::unordered_set<const void *> seen;
    std::unordered_set<std::string> seenBitcode;
    for (NSArray *arr in lists) {
        for (id item in arr) {
            if (!seen.insert((__bridge const void *)item).second) continue;
            if (![item isKindOfClass:[NNVFunction class]]) continue;
            NNVFunction *fn = (NNVFunction *)item;
            const BOOL hasBitcode = (fn->_metallibData && fn->_metallibData.length > 0);
            const BOOL hasStitch = (fn->_isStitched && fn->_stitchData != nil &&
                                    !fn->_stitchData->_nodes.empty());
            if ((!hasBitcode && !hasStitch) || !fn->_name || fn->_name.length == 0) continue;
            if (!hasStitch) {
                uint8_t h[32]{};
                CC_SHA256_CTX ctx;
                CC_SHA256_Init(&ctx);
                NSString *effSym =
                    (fn->_specializedName && fn->_specializedName.length > 0) ? fn->_specializedName : fn->_name;
                const char *sym = effSym.UTF8String ?: "";
                const char *nm = fn->_name.UTF8String ?: "";
                CC_SHA256_Update(&ctx, sym, (CC_LONG)strlen(sym) + 1u);
                CC_SHA256_Update(&ctx, nm, (CC_LONG)strlen(nm) + 1u);
                CC_SHA256_Update(&ctx, fn->_bitCodeHash, 32);
                CC_SHA256_Update(&ctx, fn->_fcHash, 32);
                CC_SHA256_Final(h, &ctx);
                if (!seenBitcode.insert(std::string(reinterpret_cast<const char *>(h), sizeof(h))).second) {
                    continue;
                }
            }
            [resolved addObject:fn];
        }
    }
    return resolved;
}

static bool nnv_compile_function_stage(NNVDeviceState *state,
                                       NNVFunction *fn,
                                       const NmNakVaryingLink *vsVaryings,
                                       uint32_t vsVaryingCount,
                                       MTLLinkedFunctions *linkedFns,
                                       NnvCompiledStage *out,
                                       const uint32_t localSizeOverride[3] = nullptr) {
    *out = NnvCompiledStage{};
    const BOOL hasBitcode = (fn && fn->_metallibData && fn->_metallibData.length > 0);
    const BOOL hasStitch = (fn && fn->_isStitched && fn->_stitchData != nil &&
                            !fn->_stitchData->_nodes.empty());
    if (!state || !fn || (!hasBitcode && !hasStitch) ||
        !fn->_name || fn->_name.length == 0) {
        out->fallback = true;
        return false;
    }
    std::vector<NmAirFuncConstValue> fcBuf;
    if (hasBitcode) {
        (void)nnv_extract_fc_values(fn, fcBuf);
    }

    NnvLinkedCompileBundle bundle;
    if (hasStitch) {
        NSString *entrySym =
            (fn->_specializedName && fn->_specializedName.length > 0) ? fn->_specializedName : fn->_name;
        if (!bundle.appendStitchedGraph(fn, entrySym)) {
            out->fallback = true;
            return false;
        }
    }
    NSArray<NNVFunction *> *resolvedLinked = nnv_collect_linked_functions(linkedFns);
    bundle.linkedFuncs.reserve(resolvedLinked.count);
    for (NNVFunction *lfn in resolvedLinked) {
        if (!bundle.appendLinkedFunction(lfn, bundle.linkedFuncs, YES)) {
            out->fallback = true;
            return false;
        }
    }

    NmAirCompileRequest req = {};
    if (hasBitcode) {
        const uint8_t *fnBytes = static_cast<const uint8_t *>(fn->_metallibData.bytes);
        const size_t fnLen = fn->_metallibData.length;
        if (nnv_is_raw_llvm_bitcode(fnBytes, fnLen)) {
            req.bitcode_bytes = fnBytes;
            req.bitcode_size = fnLen;
        } else {
            req.metallib_bytes = fnBytes;
            req.metallib_size = fnLen;
        }
        req.function_name = fn->_name.UTF8String;
    } else {
        NSString *entrySym =
            (fn->_specializedName && fn->_specializedName.length > 0) ? fn->_specializedName : fn->_name;
        req.function_name = bundle.internNS(entrySym);
    }
    req.flags = NM_AIR_FLAG_SINGLE_SAMPLE;
    if (localSizeOverride && (localSizeOverride[0] || localSizeOverride[1] || localSizeOverride[2])) {
        req.local_size_override[0] = localSizeOverride[0] ? localSizeOverride[0] : 1U;
        req.local_size_override[1] = localSizeOverride[1] ? localSizeOverride[1] : 1U;
        req.local_size_override[2] = localSizeOverride[2] ? localSizeOverride[2] : 1U;
    }
    if (!fcBuf.empty()) {
        req.func_constants = fcBuf.data();
        req.func_constant_count = static_cast<uint32_t>(fcBuf.size());
    }
    if (!bundle.linkedFuncs.empty()) {
        req.linked_functions = bundle.linkedFuncs.data();
        req.linked_function_count = static_cast<uint32_t>(bundle.linkedFuncs.size());
    }
    if (!bundle.stitchedGraphs.empty()) {
        req.stitched_functions = bundle.stitchedGraphs.data();
        req.stitched_function_count = static_cast<uint32_t>(bundle.stitchedGraphs.size());
    }

    NmNakCompiledShader compiled = {};
    int cacheHit = 0;
    const bool releaseCompilerAfter = nnv_is_small_helper_proc();
    (void)[state ensureHwRuntime];
    const uint32_t chipId = state->_caps.chip_id ? state->_caps.chip_id : NM_AIR_CHIP_NVIDIA_GA10B;

    // Parallel Turnip/Metal-aligned shader compilation (upstream a21c97d):
    // never hold `_compilerLock` or `_lock` across `nm_nak_compile_cached_linked()`,
    // and coalesce concurrent identical compile keys via single-flight `_nakInFlight`.
    NmAirCacheKey cacheKey{};
    const bool haveKey =
        nm_nak_cache_compute_key_linked(chipId, &req, vsVaryings, vsVaryingCount, &cacheKey) == NM_AIR_OK;
    std::array<uint8_t, 32> keyArr{};
    if (haveKey) {
        std::memcpy(keyArr.data(), cacheKey.bytes, 32U);
        // Fast in-process memory cache hit: retain shared uploaded codeBo without disk I/O or SHA-256.
        std::shared_ptr<NnvCachedStageEntry> cachedEntry;
        {
            std::lock_guard<std::mutex> ck(state->_compiledCacheMu);
            auto cit = state->_compiledStageCache.find(keyArr);
            if (cit != state->_compiledStageCache.end()) {
                cachedEntry = cit->second;
            }
        }
        if (cachedEntry && cachedEntry->codeBo.handle != 0 && cachedEntry->codeBo.gpuVa != 0) {
            nnv_populate_stage_from_cache(cachedEntry, out);
            return true;
        }
    }

    std::shared_ptr<NnvNakInFlightCompile> flight;
    bool isOwner = true;
    NmAirStatus st = NM_AIR_ERR_BACKEND_UNAVAILABLE;
    // Tier-2 hot in-process memory LRU cache in front of .nmnak disk cache:
    // serves repeated pipeline creations across contexts/layers/devices directly from RAM
    // without open/fstat/read syscalls, SHA-256 verification, or NmNakCompiler creation.
    const bool hotRamHit = haveKey && nnv_hot_nak_cache_lookup(chipId, keyArr, &compiled);
    if (hotRamHit) {
        st = NM_AIR_OK;
        cacheHit = 2;
    } else if (haveKey) {
        std::lock_guard<std::mutex> flk(state->_nakInFlightMu);
        auto it = state->_nakInFlight.find(keyArr);
        if (it != state->_nakInFlight.end()) {
            flight = it->second;
            flight->waiters += 1U;
            isOwner = false;
        } else {
            flight = std::make_shared<NnvNakInFlightCompile>();
            state->_nakInFlight.emplace(keyArr, flight);
            isOwner = true;
        }
    }

    if (!hotRamHit) {
        if (!isOwner && flight) {
            {
                std::unique_lock<std::mutex> ulk(flight->mu);
                flight->cv.wait(ulk, [&] { return flight->done; });
                st = flight->status;
                cacheHit = flight->cacheHit;
                if (st == NM_AIR_OK) {
                    st = nm_nak_shader_clone(&flight->result, &compiled);
                } else if (flight->result.error_detail_utf8) {
                    compiled.error_detail_utf8 = strdup(flight->result.error_detail_utf8);
                }
            }
            std::lock_guard<std::mutex> flk(state->_nakInFlightMu);
            if (flight->waiters > 0U) {
                flight->waiters -= 1U;
            }
        } else {
            if (haveKey && nnv_hot_nak_cache_lookup(chipId, keyArr, &compiled)) {
                st = NM_AIR_OK;
                cacheHit = 2;
            } else if (haveKey && state->_cacheDir[0] != '\0' &&
                       nm_nak_cache_load(state->_cacheDir, chipId, &cacheKey, &compiled) == NM_AIR_CACHE_HIT) {
                st = NM_AIR_OK;
                cacheHit = 1;
                nnv_hot_nak_cache_store(chipId, keyArr, compiled);
            } else {
                std::shared_ptr<NmNakCompiler> comp = [state acquireCompiler];
                if (comp) {
                    gTlsCompilingFn = req.function_name;
                    st = nm_nak_compile_linked(
                        comp.get(), &req, vsVaryings, vsVaryingCount, &compiled);
                    gTlsCompilingFn = nullptr;
                    [state releaseCompiler:std::move(comp) dropOnIdle:releaseCompilerAfter];
                    if (st == NM_AIR_OK && haveKey) {
                        if (state->_cacheDir[0] != '\0') {
                            (void)nm_nak_cache_store(state->_cacheDir, &cacheKey, &compiled);
                        }
                        nnv_hot_nak_cache_store(chipId, keyArr, compiled);
                    }
                }
            }
            if (haveKey && flight) {
                bool hasWaiters = false;
                {
                    std::lock_guard<std::mutex> flk(state->_nakInFlightMu);
                    auto it = state->_nakInFlight.find(keyArr);
                    if (it != state->_nakInFlight.end() && it->second == flight) {
                        state->_nakInFlight.erase(it);
                    }
                    hasWaiters = (flight->waiters > 0U);
                }
                {
                    std::lock_guard<std::mutex> ulk(flight->mu);
                    flight->status = st;
                    flight->cacheHit = cacheHit;
                    if (hasWaiters) {
                        if (st == NM_AIR_OK) {
                            NmAirStatus cst = nm_nak_shader_clone(&compiled, &flight->result);
                            if (cst != NM_AIR_OK) {
                                flight->status = cst;
                            }
                        } else if (compiled.error_detail_utf8) {
                            flight->result.error_detail_utf8 = strdup(compiled.error_detail_utf8);
                        }
                    }
                    flight->done = true;
                }
                flight->cv.notify_all();
            }
        }
    }

    os_unfair_lock_lock(&state->_lock);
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
        [state syncHandle:out->codeBo.handle flags:NNV_SYNC_FLAG_FOR_GPU offset:0 length:totalBytes];
        out->valid = true;
        std::snprintf(out->fnName, sizeof(out->fnName), "%s", req.function_name ?: "<null>");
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
            if (b.kind == NM_AIR_BIND_FRAMEBUFFER_FETCH && b.metal_index < 8U) {
                out->fbFetchMask |= (1U << b.metal_index);
            }
            if (b.kind == NM_AIR_BIND_BUFFER_DEVICE &&
                b.metal_index < NM_NAK_CB0_MAX_BUF_SLOTS &&
                (b.access & NM_AIR_ACCESS_WRITE) != 0U) {
                out->rwBufMask |= (1U << b.metal_index);
            }
            if (b.kind == NM_AIR_BIND_TEXTURE &&
                b.metal_index < NM_NAK_CB0_MAX_TEX_SLOTS &&
                (b.access & NM_AIR_ACCESS_WRITE) != 0U) {
                out->rwTexMask[b.metal_index >> 6U] |= (1ULL << (b.metal_index & 63U));
            }
            if (b.metal_index == 31U && b.buffer_size == 400U && b.type_size > 0U) {
                out->imageblockSampleBytes = b.type_size;
            }
        }
        out->inlineSamplerCount = std::min<uint32_t>(compiled.inline_sampler_count, NM_NAK_CB0_MAX_INLINE_SAMPLER_SLOTS);
        for (uint32_t si = 0U; si < out->inlineSamplerCount && compiled.inline_samplers; ++si) {
            const NmAirInlineSamplerInfo &inf = compiled.inline_samplers[si];
            NnvTscParams tp = {};
            tp.addr_u = nnv_map_air_inline_addr(inf.address_s);
            tp.addr_v = nnv_map_air_inline_addr(inf.address_t);
            tp.addr_w = nnv_map_air_inline_addr(inf.address_r);
            tp.min_filter = inf.min_filter;
            tp.mag_filter = inf.mag_filter;
            tp.mip_filter = inf.mip_filter;
            tp.max_anisotropy = inf.max_anisotropy ? inf.max_anisotropy : 1U;
            tp.normalized_coords = inf.unnormalized_coords ? 0U : 1U;
            tp.compare_enable = (inf.compare_func < 8U) ? 1U : 0U;
            tp.compare_func = nnv_map_air_compare_func(inf.compare_func);
            tp.border_color = inf.border_color;
            tp.lod_min_clamp = inf.lod_min;
            tp.lod_max_clamp = (inf.lod_max > inf.lod_min || inf.lod_max > 0.0f) ? inf.lod_max : 15.996f;
            uint32_t tscIdx = [state internTscParamsLocked:&tp];
            out->inlineTscShifted[si] = tscIdx << 20U;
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
    if (out->valid && haveKey && out->codeBo.handle != 0 && out->codeBo.gpuVa != 0) {
        auto entry = std::make_shared<NnvCachedStageEntry>();
        entry->state = state;
        entry->codeBo = out->codeBo;
        entry->codeBytes = out->codeBytes;
        entry->numGprs = out->numGprs;
        entry->inputCount = out->inputCount;
        memcpy(entry->qmdWords, out->qmdWords, sizeof(entry->qmdWords));
        entry->qmdSizeB = out->qmdSizeB;
        entry->smemSizeB = out->smemSizeB;
        entry->slmSize = out->slmSize;
        entry->crsSize = out->crsSize;
        entry->maxWarpsPerSm = out->maxWarpsPerSm;
        entry->imageblockSampleBytes = out->imageblockSampleBytes;
        memcpy(entry->localSize, out->localSize, sizeof(entry->localSize));
        memcpy(entry->outVaryings, out->outVaryings, sizeof(entry->outVaryings));
        entry->outVaryingCount = out->outVaryingCount;
        memcpy(entry->inlineTscShifted, out->inlineTscShifted, sizeof(entry->inlineTscShifted));
        entry->inlineSamplerCount = out->inlineSamplerCount;
        entry->fbFetchMask = out->fbFetchMask;
        entry->rwBufMask = out->rwBufMask;
        entry->rwTexMask[0] = out->rwTexMask[0];
        entry->rwTexMask[1] = out->rwTexMask[1];
        memcpy(entry->fnName, out->fnName, sizeof(entry->fnName));
        std::unordered_map<std::array<uint8_t, 32>, std::shared_ptr<NnvCachedStageEntry>,
                           NnvNakCacheKeyHash> evicted;
        {
            std::lock_guard<std::mutex> ck(state->_compiledCacheMu);
            if (state->_compiledStageCache.size() >= kNnvCompiledCacheMaxEntries ||
                state->_compiledCacheBytes + entry->codeBo.bytes > kNnvCompiledCacheMaxBytes) {
                evicted.swap(state->_compiledStageCache);
                state->_compiledCacheBytes = 0ULL;
            }
            auto [it, inserted] = state->_compiledStageCache.emplace(keyArr, entry);
            if (inserted) {
                state->_compiledCacheBytes += entry->codeBo.bytes;
                out->cacheRef = entry;
            } else {
                // Another thread won the race to populate this key; share the winning entry
                // and let our duplicate `entry` drop outside locks.
                nnv_populate_stage_from_cache(it->second, out);
            }
        }
        evicted.clear();
    }
    if (compIdx <= 24U) {
        nnv_klog("compiled #%llu fn=%s fcs=%zu hit=%d sass=%zuB gprs=%u in=%u vout=%u va=0x%llx",
                 (unsigned long long)compIdx, req.function_name ?: "<null>", fcBuf.size(), cacheHit,
                 compiled.sass_byte_count, out->numGprs, out->inputCount, out->outVaryingCount,
                 (unsigned long long)out->codeBo.gpuVa);
    }
    nm_nak_shader_free(&compiled);
    return out->valid;
}

static void nnv_prewarm_function_sass_only(NNVDeviceState *state, id<MTLFunction> mtlFn) {
    if (!state || !mtlFn || state->_tearingDown.load(std::memory_order_acquire)) return;
    if (![mtlFn isKindOfClass:[NNVFunction class]]) return;
    NNVFunction *fn = (NNVFunction *)mtlFn;
    if (!fn->_metallibData || fn->_metallibData.length == 0 ||
        !fn->_name || fn->_name.length == 0) {
        return;
    }

    NmAirCompileRequest req = {};
    const uint8_t *fnBytes = static_cast<const uint8_t *>(fn->_metallibData.bytes);
    const size_t fnLen = fn->_metallibData.length;
    if (nnv_is_raw_llvm_bitcode(fnBytes, fnLen)) {
        req.bitcode_bytes = fnBytes;
        req.bitcode_size = fnLen;
    } else {
        req.metallib_bytes = fnBytes;
        req.metallib_size = fnLen;
    }
    req.function_name = fn->_name.UTF8String;
    req.flags = NM_AIR_FLAG_SINGLE_SAMPLE;

    const uint32_t chipId = state->_caps.chip_id ? state->_caps.chip_id : NM_AIR_CHIP_NVIDIA_GA10B;
    NmAirCacheKey cacheKey{};
    if (nm_nak_cache_compute_key_linked(chipId, &req, nullptr, 0U, &cacheKey) != NM_AIR_OK) {
        return;
    }
    std::array<uint8_t, 32> keyArr{};
    std::memcpy(keyArr.data(), cacheKey.bytes, 32U);
    if (nnv_hot_nak_cache_has(chipId, keyArr)) {
        return;
    }

    std::shared_ptr<NnvNakInFlightCompile> flight;
    {
        std::lock_guard<std::mutex> flk(state->_nakInFlightMu);
        if (state->_nakInFlight.find(keyArr) != state->_nakInFlight.end()) {
            return;
        }
        flight = std::make_shared<NnvNakInFlightCompile>();
        state->_nakInFlight.emplace(keyArr, flight);
    }

    NmNakCompiledShader compiled = {};
    NmAirStatus st = NM_AIR_ERR_BACKEND_UNAVAILABLE;
    int cacheHit = 0;
    if (nnv_hot_nak_cache_lookup(chipId, keyArr, &compiled)) {
        st = NM_AIR_OK;
        cacheHit = 2;
    } else if (state->_cacheDir[0] != '\0' &&
               nm_nak_cache_load(state->_cacheDir, chipId, &cacheKey, &compiled) == NM_AIR_CACHE_HIT) {
        st = NM_AIR_OK;
        cacheHit = 1;
        nnv_hot_nak_cache_store(chipId, keyArr, compiled);
    } else if (!state->_tearingDown.load(std::memory_order_acquire)) {
        const bool releaseCompilerAfter = nnv_is_small_helper_proc();
        std::shared_ptr<NmNakCompiler> comp = [state acquireCompiler];
        if (comp) {
            gTlsCompilingFn = req.function_name;
            st = nm_nak_compile_linked(comp.get(), &req, nullptr, 0U, &compiled);
            gTlsCompilingFn = nullptr;
            [state releaseCompiler:std::move(comp) dropOnIdle:releaseCompilerAfter];
            if (st == NM_AIR_OK) {
                if (state->_cacheDir[0] != '\0') {
                    (void)nm_nak_cache_store(state->_cacheDir, &cacheKey, &compiled);
                }
                nnv_hot_nak_cache_store(chipId, keyArr, compiled);
            }
        }
    }

    bool hasWaiters = false;
    {
        std::lock_guard<std::mutex> flk(state->_nakInFlightMu);
        auto it = state->_nakInFlight.find(keyArr);
        if (it != state->_nakInFlight.end() && it->second == flight) {
            state->_nakInFlight.erase(it);
        }
        hasWaiters = (flight->waiters > 0U);
    }
    {
        std::lock_guard<std::mutex> ulk(flight->mu);
        flight->status = st;
        flight->cacheHit = cacheHit;
        if (hasWaiters) {
            if (st == NM_AIR_OK) {
                NmAirStatus cst = nm_nak_shader_clone(&compiled, &flight->result);
                if (cst != NM_AIR_OK) {
                    flight->status = cst;
                }
            } else if (compiled.error_detail_utf8) {
                flight->result.error_detail_utf8 = strdup(compiled.error_detail_utf8);
            }
        }
        flight->done = true;
    }
    flight->cv.notify_all();
    nm_nak_shader_free(&compiled);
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
    bool _blendEnable[8];
    uint32_t _blendColorOp[8];
    uint32_t _blendSrcRgb[8];
    uint32_t _blendDstRgb[8];
    uint32_t _blendAlphaOp[8];
    uint32_t _blendSrcA[8];
    uint32_t _blendDstA[8];
    uint32_t _colorWriteMask[8];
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
    for (uint32_t i = 0; i < 8U; ++i) {
        _colorWriteMask[i] = 0xFU;
        _blendColorOp[i] = 0x8006U;
        _blendSrcRgb[i] = 0x4001U;
        _blendDstRgb[i] = 0x4000U;
        _blendAlphaOp[i] = 0x8006U;
        _blendSrcA[i] = 0x4001U;
        _blendDstA[i] = 0x4000U;
    }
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
        const bool noFrag = (desc.fragmentFunction == nil);
        for (NSUInteger i = 0; i < 8U; ++i) {
            MTLRenderPipelineColorAttachmentDescriptor *ca = desc.colorAttachments[i];
            if (!ca) continue;
            if (noFrag) {
                _blendEnable[i] = false;
                _colorWriteMask[i] = 0U;
                continue;
            }
            _blendEnable[i] = ca.blendingEnabled;
            _blendColorOp[i] = nnv_blend_op_from_mtl(ca.rgbBlendOperation);
            _blendSrcRgb[i] = nnv_blend_factor_from_mtl(ca.sourceRGBBlendFactor);
            _blendDstRgb[i] = nnv_blend_factor_from_mtl(ca.destinationRGBBlendFactor);
            _blendAlphaOp[i] = nnv_blend_op_from_mtl(ca.alphaBlendOperation);
            _blendSrcA[i] = nnv_blend_factor_from_mtl(ca.sourceAlphaBlendFactor);
            _blendDstA[i] = nnv_blend_factor_from_mtl(ca.destinationAlphaBlendFactor);
            uint32_t wm = 0U;
            if (ca.writeMask & MTLColorWriteMaskRed) wm |= 0x1U;
            if (ca.writeMask & MTLColorWriteMaskGreen) wm |= 0x2U;
            if (ca.writeMask & MTLColorWriteMaskBlue) wm |= 0x4U;
            if (ca.writeMask & MTLColorWriteMaskAlpha) wm |= 0x8U;
            _colorWriteMask[i] = wm;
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
    std::shared_ptr<NnvCachedStageEntry> dropVs = std::move(_vs.cacheRef);
    std::shared_ptr<NnvCachedStageEntry> dropFs = std::move(_fs.cacheRef);
    if (dropVs) memset(&_vs.codeBo, 0, sizeof(_vs.codeBo));
    if (dropFs) memset(&_fs.codeBo, 0, sizeof(_fs.codeBo));
    if (_state && (_vs.codeBo.handle != 0 || _fs.codeBo.handle != 0)) {
        os_unfair_lock_lock(&_state->_lock);
        if (_vs.codeBo.handle != 0) [_state releaseBo:&_vs.codeBo];
        if (_fs.codeBo.handle != 0) [_state releaseBo:&_fs.codeBo];
        os_unfair_lock_unlock(&_state->_lock);
    }
    dropVs.reset();
    dropFs.reset();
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
    NNVFunction *_fn;
    MTLLinkedFunctions *_linkedFns;
    NnvCompiledStage _cs;
    os_unfair_lock _variantLock;
    std::unordered_map<uint64_t, NnvCompiledStage> _tgVariants;
}
- (instancetype)initWithState:(NNVDeviceState *)state function:(id<MTLFunction>)fn linkedFunctions:(MTLLinkedFunctions *)linkedFns;
- (instancetype)initWithState:(NNVDeviceState *)state function:(id<MTLFunction>)fn;
- (const NnvCompiledStage *)stageForThreadgroup:(uint32_t)lx ly:(uint32_t)ly lz:(uint32_t)lz;
@end

@implementation NNVComputePipelineState
+ (const char *)nnvRefClass { return "_MTLComputePipelineState"; }
+ (const char *)nnvSecondaryRefClass { return "IOGPUMetalComputePipelineState"; }
- (instancetype)initWithState:(NNVDeviceState *)state function:(id<MTLFunction>)fn linkedFunctions:(MTLLinkedFunctions *)linkedFns {
    self = [super init];
    if (!self) return nil;
    _state = state;
    _device = state ? state->_device : nil;
    _variantLock = OS_UNFAIR_LOCK_INIT;
    if ([fn isKindOfClass:[NNVFunction class]]) {
        _fn = (NNVFunction *)fn;
        _linkedFns = linkedFns;
        (void)nnv_compile_function_stage(state, _fn, nullptr, 0U, linkedFns, &_cs);
    }
    return self;
}
- (instancetype)initWithState:(NNVDeviceState *)state function:(id<MTLFunction>)fn {
    return [self initWithState:state function:fn linkedFunctions:nil];
}
- (const NnvCompiledStage *)stageForThreadgroup:(uint32_t)lx ly:(uint32_t)ly lz:(uint32_t)lz {
    if (!_cs.valid) return nullptr;
    uint32_t threads = lx * ly * lz;
    if (nnv_stage_fits_cta(_cs, threads)) {
        return &_cs;
    }
    const uint64_t tgKey = (static_cast<uint64_t>(lx & 0xFFFFU) << 32U) |
                           (static_cast<uint64_t>(ly & 0xFFFFU) << 16U) |
                           static_cast<uint64_t>(lz & 0xFFFFU);
    os_unfair_lock_lock(&_variantLock);
    auto it = _tgVariants.find(tgKey);
    if (it != _tgVariants.end()) {
        const NnvCompiledStage *res = nnv_stage_fits_cta(it->second, threads) ? &it->second : nullptr;
        os_unfair_lock_unlock(&_variantLock);
        return res;
    }
    os_unfair_lock_unlock(&_variantLock);

    if (!_state || !_fn) return nullptr;
    uint32_t ov[3] = {lx, ly, lz};
    NnvCompiledStage variant{};
    bool ok = nnv_compile_function_stage(_state, _fn, nullptr, 0U, _linkedFns, &variant, ov);
    bool fits = ok && nnv_stage_fits_cta(variant, threads);
    static std::atomic<uint32_t> sRecompLogs{0};
    if (sRecompLogs.fetch_add(1U, std::memory_order_relaxed) < 16U) {
        nnv_klog("CS-RECOMPILE fn=%.48s tg=%ux%ux%u gprs=%u->%u ok=%d fits=%d",
                 _cs.fnName, lx, ly, lz, _cs.numGprs, variant.numGprs, ok ? 1 : 0, fits ? 1 : 0);
    }
    if (!fits && (variant.cacheRef || variant.codeBo.handle != 0)) {
        std::shared_ptr<NnvCachedStageEntry> dropVar = std::move(variant.cacheRef);
        if (dropVar) {
            memset(&variant.codeBo, 0, sizeof(variant.codeBo));
        } else {
            os_unfair_lock_lock(&_state->_lock);
            [_state releaseBo:&variant.codeBo];
            os_unfair_lock_unlock(&_state->_lock);
        }
        dropVar.reset();
        variant.valid = false;
    }
    os_unfair_lock_lock(&_variantLock);
    auto [insIt, inserted] = _tgVariants.emplace(tgKey, variant);
    const NnvCompiledStage *res = nullptr;
    std::shared_ptr<NnvCachedStageEntry> dropDup;
    if (inserted) {
        res = fits ? &insIt->second : nullptr;
    } else {
        if (variant.cacheRef) {
            dropDup = std::move(variant.cacheRef);
            memset(&variant.codeBo, 0, sizeof(variant.codeBo));
        } else if (variant.codeBo.handle != 0) {
            os_unfair_lock_lock(&_state->_lock);
            [_state releaseBo:&variant.codeBo];
            os_unfair_lock_unlock(&_state->_lock);
        }
        res = nnv_stage_fits_cta(insIt->second, threads) ? &insIt->second : nullptr;
    }
    os_unfair_lock_unlock(&_variantLock);
    dropDup.reset();
    return res;
}
- (void)dealloc {
    std::vector<std::shared_ptr<NnvCachedStageEntry>> dropRefs;
    if (_state) {
        os_unfair_lock_lock(&_variantLock);
        if (_cs.cacheRef) {
            dropRefs.push_back(std::move(_cs.cacheRef));
            memset(&_cs.codeBo, 0, sizeof(_cs.codeBo));
        }
        for (auto &kv : _tgVariants) {
            if (kv.second.cacheRef) {
                dropRefs.push_back(std::move(kv.second.cacheRef));
                memset(&kv.second.codeBo, 0, sizeof(kv.second.codeBo));
            }
        }
        os_unfair_lock_lock(&_state->_lock);
        if (_cs.codeBo.handle != 0) [_state releaseBo:&_cs.codeBo];
        for (auto &kv : _tgVariants) {
            if (kv.second.codeBo.handle != 0) [_state releaseBo:&kv.second.codeBo];
        }
        _tgVariants.clear();
        os_unfair_lock_unlock(&_state->_lock);
        os_unfair_lock_unlock(&_variantLock);
    }
    dropRefs.clear();
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return nnv_max_threads_for_stage(_cs); }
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
    uint32_t _tscIndex;
    uint32_t _cb0Word;
}
@end
@implementation NNVSamplerState
+ (const char *)nnvRefClass { return "_MTLSamplerState"; }
+ (const char *)nnvSecondaryRefClass { return "IOGPUMetalSamplerState"; }
- (id<MTLDevice>)device { return _device; }
- (MTLResourceID)gpuResourceID { MTLResourceID r = { static_cast<uint64_t>(_tscIndex) }; return r; }
- (uint64_t)gpuHandle { return static_cast<uint64_t>(_tscIndex); }
- (uint64_t)uniqueIdentifier { return static_cast<uint64_t>(_tscIndex); }
@end

struct NnvStencilFaceState {
    MTLCompareFunction compareFunction;
    MTLStencilOperation failureOperation;
    MTLStencilOperation depthFailureOperation;
    MTLStencilOperation depthStencilPassOperation;
    uint32_t readMask;
    uint32_t writeMask;
};

@interface NNVDepthStencilState : NNVObject {
@public
    __weak id _device;
    MTLCompareFunction _depthCompareFunction;
    BOOL _depthWriteEnabled;
    NnvStencilFaceState _frontFaceStencil;
    NnvStencilFaceState _backFaceStencil;
    bool _hasFrontStencil;
    bool _hasBackStencil;
}
- (MTLCompareFunction)depthCompareFunction;
- (BOOL)isDepthWriteEnabled;
- (NnvStencilFaceState)frontFaceStencilState;
- (NnvStencilFaceState)backFaceStencilState;
@end
@implementation NNVDepthStencilState
+ (const char *)nnvRefClass { return "_MTLDepthStencilState"; }
+ (const char *)nnvSecondaryRefClass { return "IOGPUMetalDepthStencilState"; }
- (id<MTLDevice>)device { return _device; }
- (MTLResourceID)gpuResourceID { MTLResourceID r = { _globalTraceObjectID }; return r; }
- (uint64_t)uniqueIdentifier { return _globalTraceObjectID; }
- (MTLCompareFunction)depthCompareFunction { return _depthCompareFunction; }
- (BOOL)isDepthWriteEnabled { return _depthWriteEnabled; }
- (NnvStencilFaceState)frontFaceStencilState { return _frontFaceStencil; }
- (NnvStencilFaceState)backFaceStencilState { return _backFaceStencil; }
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

static inline uint64_t nnv_compute_texture_heap_bytes(MTLTextureDescriptor *desc) {
    if (!desc) return 4096ULL;
    const MTLTextureType tt = desc.textureType;
    const MTLPixelFormat fmt = desc.pixelFormat;
    const NSUInteger w = std::max<NSUInteger>(1, desc.width);
    const NSUInteger h = std::max<NSUInteger>(1, desc.height);
    const NSUInteger d = std::max<NSUInteger>(1, desc.depth);
    const NSUInteger mips = std::min<NSUInteger>(16, std::max<NSUInteger>(1, desc.mipmapLevelCount));
    const NSUInteger slices = nnv_tex_total_slices(tt, desc.arrayLength);
    uint64_t sliceBytes = 0ULL;
    for (NSUInteger m = 0; m < mips; ++m) {
        NSUInteger mw = std::max<NSUInteger>(1, w >> m);
        NSUInteger mh = std::max<NSUInteger>(1, h >> m);
        NSUInteger md = (tt == MTLTextureType3D) ? std::max<NSUInteger>(1, d >> m) : 1U;
        uint64_t rb = nnv_align_up(nnv_row_bytes_for_mip(fmt, mw), 128ULL);
        uint64_t rows = nnv_row_count_for_mip(fmt, mh);
        sliceBytes = nnv_align_up(sliceBytes + rb * rows * md, 128ULL);
    }
    uint64_t total = (tt == MTLTextureType3D) ? sliceBytes : (sliceBytes * slices);
    return nnv_align_up(std::max<uint64_t>(total, 4096ULL), 4096ULL);
}

@interface NNVHeap : NNVObject <NNVHeapReclaimSPI> {
@public
    __weak id _device;
    NNVDeviceState *_state;
    NnvBoAlloc _bo;
    void *_mmapPtr;
    uint64_t _mmapLen;
    NSUInteger _size;
    os_unfair_lock _heapLock;
    std::vector<std::pair<uint64_t, uint64_t>> _freeRanges;
    uint64_t _usedBytes;
    MTLStorageMode _storageMode;
    MTLCPUCacheMode _cpuCacheMode;
    MTLHazardTrackingMode _hazardTrackingMode;
    MTLResourceOptions _resourceOptions;
    MTLHeapType _type;
    std::atomic<uint64_t> _lastGrFence;
    std::atomic<uint64_t> _lastCeFence;
}
- (void)_initFreeList;
- (BOOL)_allocateOffset:(uint64_t *)outOffset size:(uint64_t)size align:(uint64_t)align explicitOffset:(NSUInteger)explicitOff hasExplicitOffset:(BOOL)hasExplicit;
- (void)_reclaimAliasableRangeOffset:(uint64_t)offset size:(uint64_t)size;
@end
@implementation NNVHeap
+ (const char *)nnvRefClass { return "IOGPUMetalHeap"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLHeap"; }
- (instancetype)init {
    self = [super init];
    if (self) {
        _heapLock = OS_UNFAIR_LOCK_INIT;
    }
    return self;
}
static void nnv_heap_max_fences(id<MTLHeap> h, uint64_t *waitGr, uint64_t *waitCe) {
    if (h && [h isKindOfClass:[NNVHeap class]]) {
        NNVHeap *nh = (NNVHeap *)h;
        *waitGr = std::max(*waitGr, nh->_lastGrFence.load(std::memory_order_acquire));
        *waitCe = std::max(*waitCe, nh->_lastCeFence.load(std::memory_order_acquire));
    }
}
- (void)_initFreeList {
    os_unfair_lock_lock(&_heapLock);
    _freeRanges.clear();
    if (_size > 0U) {
        _freeRanges.push_back({0ULL, static_cast<uint64_t>(_size)});
    }
    _usedBytes = 0ULL;
    os_unfair_lock_unlock(&_heapLock);
}
- (void)dealloc {
    if (_state && _bo.handle != 0) {
        os_unfair_lock_lock(&_state->_lock);
        [_state releaseBo:&_bo
              lastGrFence:_lastGrFence.load(std::memory_order_acquire)
              lastCeFence:_lastCeFence.load(std::memory_order_acquire)];
        os_unfair_lock_unlock(&_state->_lock);
    }
    if (_mmapPtr && _mmapLen > 0ULL) {
        munmap(_mmapPtr, static_cast<size_t>(_mmapLen));
        _mmapPtr = nullptr;
        _mmapLen = 0ULL;
    }
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)size { return _size; }
- (NSUInteger)allocatedSize { return _bo.bytes ? static_cast<NSUInteger>(_bo.bytes) : _size; }
- (NSUInteger)usedSize {
    os_unfair_lock_lock(&_heapLock);
    NSUInteger u = static_cast<NSUInteger>(_usedBytes);
    os_unfair_lock_unlock(&_heapLock);
    return u;
}
- (NSUInteger)currentAllocatedSize { return _bo.bytes ? static_cast<NSUInteger>(_bo.bytes) : _size; }
- (uint64_t)gpuAddress { return _bo.gpuVa; }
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
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment {
    const uint64_t effAlign = (alignment > 256U && (alignment & (alignment - 1U)) == 0U)
        ? static_cast<uint64_t>(alignment) : 256ULL;
    os_unfair_lock_lock(&_heapLock);
    uint64_t best = 0ULL;
    for (const auto &r : _freeRanges) {
        const uint64_t alignedStart = (r.first + effAlign - 1ULL) & ~(effAlign - 1ULL);
        if (alignedStart < r.second) {
            const uint64_t avail = r.second - alignedStart;
            if (avail > best) best = avail;
        }
    }
    os_unfair_lock_unlock(&_heapLock);
    return static_cast<NSUInteger>(best);
}
- (BOOL)_allocateOffset:(uint64_t *)outOffset
                   size:(uint64_t)size
                  align:(uint64_t)align
         explicitOffset:(NSUInteger)explicitOff
      hasExplicitOffset:(BOOL)hasExplicit {
    if (!outOffset || size == 0ULL || align == 0ULL || (align & (align - 1ULL)) != 0ULL) return NO;
    os_unfair_lock_lock(&_heapLock);
    if (_size == 0U || size > _size) {
        os_unfair_lock_unlock(&_heapLock);
        return NO;
    }
    if (hasExplicit) {
        const uint64_t off = static_cast<uint64_t>(explicitOff);
        if ((off & (align - 1ULL)) != 0ULL || off > _size || size > _size - off) {
            os_unfair_lock_unlock(&_heapLock);
            return NO;
        }
        const uint64_t end = off + size;
        std::vector<std::pair<uint64_t, uint64_t>> next;
        next.reserve(_freeRanges.size() + 1U);
        for (const auto &r : _freeRanges) {
            if (r.second <= off || r.first >= end) {
                next.push_back(r);
            } else {
                if (r.first < off) next.push_back({r.first, off});
                if (r.second > end) next.push_back({end, r.second});
            }
        }
        _freeRanges.swap(next);
        uint64_t freeTotal = 0ULL;
        for (const auto &r : _freeRanges) freeTotal += (r.second - r.first);
        _usedBytes = (_size > freeTotal) ? (_size - freeTotal) : 0ULL;
        *outOffset = off;
        os_unfair_lock_unlock(&_heapLock);
        return YES;
    }
    for (size_t i = 0U; i < _freeRanges.size(); ++i) {
        const uint64_t rStart = _freeRanges[i].first;
        const uint64_t rEnd = _freeRanges[i].second;
        const uint64_t alignedStart = (rStart + align - 1ULL) & ~(align - 1ULL);
        if (alignedStart <= rEnd && size <= rEnd - alignedStart) {
            const uint64_t allocEnd = alignedStart + size;
            _freeRanges.erase(_freeRanges.begin() + static_cast<ptrdiff_t>(i));
            if (alignedStart > rStart) {
                _freeRanges.push_back({rStart, alignedStart});
            }
            if (allocEnd < rEnd) {
                _freeRanges.push_back({allocEnd, rEnd});
            }
            std::sort(_freeRanges.begin(), _freeRanges.end());
            uint64_t freeTotal = 0ULL;
            for (const auto &r : _freeRanges) freeTotal += (r.second - r.first);
            _usedBytes = (_size > freeTotal) ? (_size - freeTotal) : 0ULL;
            *outOffset = alignedStart;
            os_unfair_lock_unlock(&_heapLock);
            return YES;
        }
    }
    os_unfair_lock_unlock(&_heapLock);
    return NO;
}
- (void)_reclaimAliasableRangeOffset:(uint64_t)offset size:(uint64_t)size {
    if (size == 0ULL) return;
    os_unfair_lock_lock(&_heapLock);
    if (offset >= _size) {
        os_unfair_lock_unlock(&_heapLock);
        return;
    }
    const uint64_t end = std::min<uint64_t>(_size, offset + size);
    _freeRanges.push_back({offset, end});
    std::sort(_freeRanges.begin(), _freeRanges.end());
    std::vector<std::pair<uint64_t, uint64_t>> merged;
    merged.reserve(_freeRanges.size());
    for (const auto &r : _freeRanges) {
        if (!merged.empty() && r.first <= merged.back().second) {
            if (r.second > merged.back().second) merged.back().second = r.second;
        } else {
            merged.push_back(r);
        }
    }
    _freeRanges.swap(merged);
    uint64_t freeTotal = 0ULL;
    for (const auto &r : _freeRanges) freeTotal += (r.second - r.first);
    _usedBytes = (_size > freeTotal) ? (_size - freeTotal) : 0ULL;
    os_unfair_lock_unlock(&_heapLock);
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (length == 0U) return nil;
    const uint64_t need = nnv_align_up(std::max<uint64_t>(length, 256ULL), 256ULL);
    uint64_t off = 0ULL;
    if (![self _allocateOffset:&off size:need align:256ULL explicitOffset:0U hasExplicitOffset:NO]) {
        return nil;
    }
    return [[NNVBuffer alloc] initWithState:_state heap:(id<MTLHeap>)self bo:_bo
                                     offset:static_cast<NSUInteger>(off)
                                     length:length
                                  allocSize:static_cast<NSUInteger>(need)
                                    options:options];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(NSUInteger)offset {
    if (length == 0U) return nil;
    const uint64_t need = nnv_align_up(std::max<uint64_t>(length, 256ULL), 256ULL);
    uint64_t off = 0ULL;
    if (![self _allocateOffset:&off size:need align:256ULL explicitOffset:offset hasExplicitOffset:YES]) {
        return nil;
    }
    return [[NNVBuffer alloc] initWithState:_state heap:(id<MTLHeap>)self bo:_bo
                                     offset:static_cast<NSUInteger>(off)
                                     length:length
                                  allocSize:static_cast<NSUInteger>(need)
                                    options:options];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options atOffset:(NSUInteger)offset {
    return [self newBufferWithLength:length options:options offset:offset];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc {
    if (!desc) return nil;
    const uint64_t need = nnv_compute_texture_heap_bytes(desc);
    uint64_t off = 0ULL;
    if (![self _allocateOffset:&off size:need align:4096ULL explicitOffset:0U hasExplicitOffset:NO]) {
        return nil;
    }
    return [[NNVTexture alloc] initWithState:_state heap:(id<MTLHeap>)self bo:_bo
                                      offset:static_cast<NSUInteger>(off)
                                   allocSize:static_cast<NSUInteger>(need)
                                  descriptor:desc];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset {
    if (!desc) return nil;
    const uint64_t need = nnv_compute_texture_heap_bytes(desc);
    uint64_t off = 0ULL;
    if (![self _allocateOffset:&off size:need align:4096ULL explicitOffset:offset hasExplicitOffset:YES]) {
        return nil;
    }
    return [[NNVTexture alloc] initWithState:_state heap:(id<MTLHeap>)self bo:_bo
                                      offset:static_cast<NSUInteger>(off)
                                   allocSize:static_cast<NSUInteger>(need)
                                  descriptor:desc];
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
    NNVTexture *_colorTargets[8];
    NSUInteger _colorLevels[8];
    NSUInteger _colorSlices[8];
    NNVTexture *_resolveTargets[8];
    NSUInteger _resolveLevels[8];
    NSUInteger _resolveSlices[8];
    MTLStoreAction _storeActions[8];
    bool _doClear[8];
    MTLClearColor _clearColor[8];
    bool _clearEmitted[8];
    bool _usingRtShadow[8];
    bool _rtShadowLoaded[8];
    uint32_t _passWidth;
    uint32_t _passHeight;
    uint32_t _rtCount;
    float _blendConst[4];
    uint32_t _cullMode;
    bool _frontFaceCcw;
    NNVTexture *_depthTarget;
    NSUInteger _depthLevel;
    NSUInteger _depthSlice;
    MTLStoreAction _depthStoreAction;
    bool _doClearDepth;
    float _clearDepth;
    NNVTexture *_stencilTarget;
    NSUInteger _stencilLevel;
    NSUInteger _stencilSlice;
    MTLStoreAction _stencilStoreAction;
    bool _doClearStencil;
    uint32_t _clearStencil;
    bool _ztClearEmitted;
    bool _usingZtShadow;
    bool _ztShadowLoaded;
    NNVDepthStencilState *_depthStencilState;
    uint32_t _stencilRefFront;
    uint32_t _stencilRefBack;
    bool _depthClipClamp;
    float _depthBias;
    float _depthBiasSlopeScale;
    float _depthBiasClamp;
    NNVRenderPipelineState *_pipeline;
    NNVBuffer *_vsBuffers[32];
    NSUInteger _vsOffsets[32];
    uint32_t _vsDynamicStrides[32];
    bool _hasVsDynamicStride[32];
    uint64_t _vsInlineVa[32];
    uint32_t _vsInlineLen[32];
    uint32_t _vsInlineHalfMask[32];
    NNVBuffer *_fsBuffers[32];
    NSUInteger _fsOffsets[32];
    uint64_t _fsInlineVa[32];
    uint32_t _fsInlineLen[32];
    uint32_t _fsInlineHalfMask[32];
    NNVTexture *_vsTextures[NM_NAK_CB0_MAX_TEX_SLOTS];
    NNVTexture *_fsTextures[NM_NAK_CB0_MAX_TEX_SLOTS];
    NNVSamplerState *_vsSamplers[16];
    NNVSamplerState *_fsSamplers[16];
    bool _hasViewport;
    MTLViewport _viewport;
    bool _hasScissor;
    MTLScissorRect _scissor;
    bool _bindingsDirty;
    bool _vsBindingsDirty;
    bool _fsBindingsDirty;
    bool _hasCachedVsCb0;
    bool _hasCachedFsCb0;
    uint64_t _cachedVsCb0Va;
    uint64_t _cachedFsCb0Va;
    uint32_t _cachedVsCb0Half;
    uint32_t _cachedFsCb0Half;
    uint64_t _cachedVsCb0FlushGen;
    uint64_t _cachedFsCb0FlushGen;
    bool _passHazardChecked;
    uint32_t _passIndexBoHandle;
    uint32_t _passWrittenBos[32];
    uint32_t _passWrittenBoCount;
    bool _passWrittenBoOverflow;
    uint32_t _passReadBos[32];
    uint32_t _passReadBoCount;
    bool _passReadBoOverflow;
    uint32_t _drawCount;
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
    uint32_t _inlineHalfMask[32];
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
    uint64_t _cbSeqId;
    std::atomic<NSUInteger> _status;
    NSMutableArray<void (^)(id<MTLCommandBuffer>)> *_scheduledHandlers;
    NSMutableArray<void (^)(id<MTLCommandBuffer>)> *_completedHandlers;
    NSMutableArray<id<MTLDrawable>> *_drawables;
    NSMutableArray *_retainedObjects;
    NSMutableArray *_importedResources;
    NSMutableArray<NNVTexture *> *_xr10WritebackTextures;
    std::unordered_set<const void *> _retainedObjectSet;
    std::unordered_set<const void *> _trackedResourceSet;
    std::vector<NnvBoAlloc> _touchedImports;
    std::vector<uint32_t> _grPendingWords;
    NnvGrStateCache _grState;
    bool _hasGrBatchState;
    uint64_t _grFlushCount;
    uint64_t _grBatchUploadBytes;
    uint32_t _grBatchUploadHalfMask;
    uint32_t _writtenBoHandles[32];
    uint32_t _writtenBoCount;
    bool _writtenBoOverflow;
    uint32_t _readBoHandles[32];
    uint32_t _readBoCount;
    bool _readBoOverflow;
    NSMutableArray<NSDictionary *> *_pendingSignals;
    NSMutableDictionary *_userDict;
    pthread_mutex_t _waitMutex;
    pthread_cond_t _waitCond;
    std::atomic<uint32_t> _activeEncoderTotalAtomic;
    uint32_t _activeEncoderCount;
    BOOL _activeEncoderOwnerValid;
    pthread_t _activeEncoderOwnerThread;
    std::atomic<bool> _committed;
    std::atomic<uint8_t> _finishState; // 0=pending, 1=running, 2=done
    uint64_t _commitSeq;
    bool _anyGpuWork;
    bool _lastWaitOk;
    uint64_t _lastSemValue;
    uint64_t _pendingGrSem;
    uint64_t _pendingCeSem;
}
- (instancetype)initWithQueue:(NNVCommandQueue *)queue;
- (void)trackResourceForFence:(id)res;
- (void)retainObj:(id)obj;
- (void)recordImportedBo:(const NnvBoAlloc &)bo;
- (void)recordXr10WritebackTexture:(NNVTexture *)tex;
- (void)ensureGrBatchState;
- (void)clearHazardTracking;
- (void)recordWrittenBoHandle:(uint32_t)handle;
- (void)recordReadBoHandle:(uint32_t)handle;
- (bool)hasReadHazardForBo:(uint32_t)handle;
- (bool)hasWriteHazardForBo:(uint32_t)handle;
- (void)emitInBandGrBarrier;
- (void)prepareGrBatchForWords:(uint32_t)needWords uploadBytes:(uint64_t)needBytes;
- (void)appendGrWords:(const uint32_t *)words count:(uint32_t)count uploadBytes:(uint64_t)uploadBytes uploadHalfMask:(uint32_t)halfMask;
- (void)flushGrBatchIfUploadNear:(uint64_t)needBytes;
- (void)addGrBatchUploadBytes:(uint64_t)bytes;
- (void)flushGrBatch;
- (void)_beginActiveEncoder;
- (void)_endActiveEncoder;
- (void)_waitForActiveEncodersBeforeCommit;
- (bool)submitWords:(const uint32_t *)words count:(uint32_t)count useGr:(bool)useGr semVal:(uint64_t)semVal;
- (bool)submitCeWithEncoder:(bool (^)(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount))encoderBlock;
@end

static inline void nnv_write_cb0_uav_slot(uint32_t *cb0, uint32_t slot, NNVTexture *t) {
    if (!cb0 || !t || slot >= NM_NAK_CB0_MAX_TEX_SLOTS) return;
    if (nnv_is_bc_format(t->_pixelFormat) ||
        t->_pixelFormat == (MTLPixelFormat)550 ||
        t->_pixelFormat == (MTLPixelFormat)551) return;
    uint64_t va = [t effectiveGpuVa];
    if (va == 0ULL) return;
    uint32_t w = static_cast<uint32_t>(t->_width);
    uint32_t h = static_cast<uint32_t>(t->_height);
    uint32_t pitch = [t rowBytesForLevel:0];
    uint32_t blMode = 0U;
    if (t->_isBlockLinear &&
        t->_textureType != MTLTextureType1D &&
        t->_textureType != MTLTextureType1DArray &&
        t->_textureType != MTLTextureTypeTextureBuffer) {
        NSUInteger absLvl = std::min<NSUInteger>(15, t->_baseLevel);
        blMode = (1U + t->_mipGobHLog2[absLvl]) & 0xFU;
    }
    uint32_t fmt = nnv_tex_fmt_code(t->_pixelFormat);
    uint32_t layers = [t effectiveLayerCount];
    uint32_t layersField = (layers < 64U) ? layers : 0U;
    uint32_t d = (NM_NAK_CB0_UAV_OFFSET / 4U) + slot * 4U;
    cb0[d + 0] = static_cast<uint32_t>(va);
    cb0[d + 1] = static_cast<uint32_t>(va >> 32);
    cb0[d + 2] = (w & 0xFFFFU) | ((h & 0xFFFFU) << 16U);
    cb0[d + 3] = ((pitch & 0xFFFF0U) | blMode) | ((fmt & 0x3FU) << 20U) | ((layersField & 0x3FU) << 26U);
    cb0[(NM_NAK_CB0_UAV_EXT_OFFSET / 4U) + slot] = [t effectiveSlicePitch];
}

static inline void nnv_populate_color_target_layout(
    NnvColorTargetDesc *dst,
    NNVTexture *ct,
    NSUInteger level,
    uint64_t va,
    uint32_t pitchBytes,
    uint32_t rw,
    uint32_t rh,
    bool usingShadow) {
    if (!dst || !ct) return;
    dst->va = va;
    dst->pitch_bytes = pitchBytes;
    dst->width = rw;
    dst->height = rh;
    dst->hw_fmt = nnv_hw_color_fmt(ct->_pixelFormat);
    if (ct->_isBlockLinear && !usingShadow) {
        const NSUInteger absLvl = std::min<NSUInteger>(15, ct->_baseLevel + level);
        dst->is_blocklinear = 1U;
        dst->gob_h_log2 = ct->_mipGobHLog2[absLvl];
        dst->gob_d_log2 = ct->_gobDLog2;
        dst->is_3d = 0U;
        dst->width_el = ct->_mipWidthEl[absLvl];
        // Mesa NVK nvk_cmd_draw.c:1311: SET_COLOR_TARGET_HEIGHT takes logical mip height.
        dst->height_aligned = rh;
        dst->array_pitch_dwords = (ct->_rootArraySlices > 1U)
            ? static_cast<uint32_t>(ct->_slicePitch >> 2)
            : 0U;
        dst->layer_index = 0U;
    } else {
        dst->is_blocklinear = 0U;
        dst->gob_h_log2 = 0U;
        dst->gob_d_log2 = 0U;
        dst->is_3d = 0U;
        dst->width_el = 0U;
        dst->height_aligned = rh;
        dst->array_pitch_dwords = 0U;
        dst->layer_index = 0U;
    }
}

@implementation NNVRenderCommandEncoder
+ (const char *)nnvRefClass { return "IOGPUMetalRenderCommandEncoder"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLRenderCommandEncoder"; }
- (instancetype)initWithCommandBuffer:(NNVCommandBuffer *)cb descriptor:(MTLRenderPassDescriptor *)desc {
    self = [super init];
    if (!self) return nil;
    _cmdBuf = cb;
    _state = cb ? cb->_state : nil;
    if (_cmdBuf) [_cmdBuf _beginActiveEncoder];
    _frontFaceCcw = false; // Metal default frontFacingWinding is MTLWindingClockwise
    _bindingsDirty = true;
    _vsBindingsDirty = true;
    _fsBindingsDirty = true;
    if (desc) {
        _passWidth = static_cast<uint32_t>(desc.renderTargetWidth);
        _passHeight = static_cast<uint32_t>(desc.renderTargetHeight);
        for (NSUInteger i = 0; i < 8U; ++i) {
            MTLRenderPassColorAttachmentDescriptor *ca = desc.colorAttachments[i];
            if (!ca || ![ca.texture isKindOfClass:[NNVTexture class]]) continue;
            NNVTexture *tex = (NNVTexture *)ca.texture;
            _colorTargets[i] = tex;
            if (_cmdBuf) [_cmdBuf retainObj:tex];
            _colorLevels[i] = ca.level;
            _colorSlices[i] = (tex->_textureType == MTLTextureType3D && ca.slice == 0U) ? ca.depthPlane : ca.slice;
            _resolveTargets[i] = [ca.resolveTexture isKindOfClass:[NNVTexture class]] ? (NNVTexture *)ca.resolveTexture : nil;
            if (_cmdBuf && _resolveTargets[i]) [_cmdBuf retainObj:_resolveTargets[i]];
            _resolveLevels[i] = ca.resolveLevel;
            _resolveSlices[i] = (_resolveTargets[i] && _resolveTargets[i]->_textureType == MTLTextureType3D && ca.resolveSlice == 0U)
                ? ca.resolveDepthPlane
                : ca.resolveSlice;
            _storeActions[i] = ca.storeAction;
            _doClear[i] = (ca.loadAction == MTLLoadActionClear);
            _clearColor[i] = ca.clearColor;
            if (!_doClear[i] && __builtin_expect(tex->_hasIosurfaceBacking && tex->_isXr10Shadow, 0)) {
                [tex ensureXr10ShadowUploadedWithCmdBuf:_cmdBuf];
            }
            _rtCount = static_cast<uint32_t>(i + 1U);
            if (_passWidth == 0U || _passHeight == 0U) {
                _passWidth = static_cast<uint32_t>(std::max<NSUInteger>(1, tex->_width >> ca.level));
                _passHeight = static_cast<uint32_t>(std::max<NSUInteger>(1, tex->_height >> ca.level));
            }
        }
        MTLRenderPassDepthAttachmentDescriptor *da = desc.depthAttachment;
        if (da && [da.texture isKindOfClass:[NNVTexture class]]) {
            NNVTexture *dtex = (NNVTexture *)da.texture;
            _depthTarget = dtex;
            if (_cmdBuf) [_cmdBuf retainObj:dtex];
            _depthLevel = da.level;
            _depthSlice = (dtex->_textureType == MTLTextureType3D && da.slice == 0U) ? da.depthPlane : da.slice;
            _depthStoreAction = da.storeAction;
            _doClearDepth = (da.loadAction == MTLLoadActionClear);
            _clearDepth = static_cast<float>(da.clearDepth);
            if (_passWidth == 0U || _passHeight == 0U) {
                _passWidth = static_cast<uint32_t>(std::max<NSUInteger>(1, dtex->_width >> da.level));
                _passHeight = static_cast<uint32_t>(std::max<NSUInteger>(1, dtex->_height >> da.level));
            }
        }
        MTLRenderPassStencilAttachmentDescriptor *sa = desc.stencilAttachment;
        if (sa && [sa.texture isKindOfClass:[NNVTexture class]]) {
            NNVTexture *stex = (NNVTexture *)sa.texture;
            _stencilTarget = stex;
            if (_cmdBuf) [_cmdBuf retainObj:stex];
            _stencilLevel = sa.level;
            _stencilSlice = (stex->_textureType == MTLTextureType3D && sa.slice == 0U) ? sa.depthPlane : sa.slice;
            _stencilStoreAction = sa.storeAction;
            _doClearStencil = (sa.loadAction == MTLLoadActionClear);
            _clearStencil = sa.clearStencil & 0xFFU;
            if (_passWidth == 0U || _passHeight == 0U) {
                _passWidth = static_cast<uint32_t>(std::max<NSUInteger>(1, stex->_width >> sa.level));
                _passHeight = static_cast<uint32_t>(std::max<NSUInteger>(1, stex->_height >> sa.level));
            }
        }
    }
    return self;
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if ([pipelineState isKindOfClass:[NNVRenderPipelineState class]]) {
        NNVRenderPipelineState *next = (NNVRenderPipelineState *)pipelineState;
        if (_pipeline != next) {
            _pipeline = next;
            _bindingsDirty = true;
            _vsBindingsDirty = true;
            _fsBindingsDirty = true;
        }
        if (_cmdBuf) [_cmdBuf retainObj:_pipeline];
    }
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        _vsBuffers[index] = [buffer isKindOfClass:[NNVBuffer class]] ? (NNVBuffer *)buffer : nil;
        if (_cmdBuf && _vsBuffers[index]) [_cmdBuf retainObj:_vsBuffers[index]];
        _vsOffsets[index] = offset;
        _vsInlineVa[index] = 0;
        _vsInlineLen[index] = 0;
        _hasVsDynamicStride[index] = false;
        _bindingsDirty = true;
        _vsBindingsDirty = true;
    }
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    [self setVertexBuffer:buffer offset:offset atIndex:index];
    if (index < 32) {
        if (stride != NSUIntegerMax && stride > 0) {
            _vsDynamicStrides[index] = static_cast<uint32_t>(stride);
            _hasVsDynamicStride[index] = true;
        } else {
            _hasVsDynamicStride[index] = false;
        }
    }
}
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        _vsOffsets[index] = offset;
        _hasVsDynamicStride[index] = false;
        _bindingsDirty = true;
        _vsBindingsDirty = true;
    }
}
- (void)setVertexBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (index < 32) {
        _vsOffsets[index] = offset;
        if (stride != NSUIntegerMax && stride > 0) {
            _vsDynamicStrides[index] = static_cast<uint32_t>(stride);
            _hasVsDynamicStride[index] = true;
        } else {
            _hasVsDynamicStride[index] = false;
        }
        _bindingsDirty = true;
        _vsBindingsDirty = true;
    }
}
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!_state || !bytes || length == 0 || index >= 32) return;
    [_cmdBuf flushGrBatchIfUploadNear:static_cast<uint64_t>(length)];
    uint64_t va = 0;
    void *cpu = nullptr;
    uint32_t halfMask = 0U;
    os_unfair_lock_lock(&_state->_lock);
    bool ok = [_state allocUploadLocked:length align:16 outVa:&va outCpu:&cpu outHalfMask:&halfMask];
    os_unfair_lock_unlock(&_state->_lock);
    if (ok && cpu) {
        memcpy(cpu, bytes, length);
        __asm__ volatile("dsb sy" ::: "memory");
        _vsBuffers[index] = nil;
        _vsOffsets[index] = 0;
        _vsInlineVa[index] = va;
        _vsInlineLen[index] = static_cast<uint32_t>(length);
        _vsInlineHalfMask[index] = halfMask;
        _hasVsDynamicStride[index] = false;
        _bindingsDirty = true;
        _vsBindingsDirty = true;
        [_cmdBuf addGrBatchUploadBytes:nnv_align_up(length, 16ULL)];
    }
}
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    [self setVertexBytes:bytes length:length atIndex:index];
    if (index < 32) {
        if (stride != NSUIntegerMax && stride > 0) {
            _vsDynamicStrides[index] = static_cast<uint32_t>(stride);
            _hasVsDynamicStride[index] = true;
        } else {
            _hasVsDynamicStride[index] = false;
        }
    }
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        _fsBuffers[index] = [buffer isKindOfClass:[NNVBuffer class]] ? (NNVBuffer *)buffer : nil;
        if (_cmdBuf && _fsBuffers[index]) [_cmdBuf retainObj:_fsBuffers[index]];
        _fsOffsets[index] = offset;
        _fsInlineVa[index] = 0;
        _fsInlineLen[index] = 0;
        _bindingsDirty = true;
        _fsBindingsDirty = true;
    }
}
- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        _fsOffsets[index] = offset;
        _bindingsDirty = true;
        _fsBindingsDirty = true;
    }
}
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!_state || !bytes || length == 0 || index >= 32) return;
    [_cmdBuf flushGrBatchIfUploadNear:static_cast<uint64_t>(length)];
    uint64_t va = 0;
    void *cpu = nullptr;
    uint32_t halfMask = 0U;
    os_unfair_lock_lock(&_state->_lock);
    bool ok = [_state allocUploadLocked:length align:16 outVa:&va outCpu:&cpu outHalfMask:&halfMask];
    os_unfair_lock_unlock(&_state->_lock);
    if (ok && cpu) {
        memcpy(cpu, bytes, length);
        __asm__ volatile("dsb sy" ::: "memory");
        _fsBuffers[index] = nil;
        _fsOffsets[index] = 0;
        _fsInlineVa[index] = va;
        _fsInlineLen[index] = static_cast<uint32_t>(length);
        _fsInlineHalfMask[index] = halfMask;
        _bindingsDirty = true;
        _fsBindingsDirty = true;
        [_cmdBuf addGrBatchUploadBytes:nnv_align_up(length, 16ULL)];
    }
}
- (uint32_t)liveInlineHalfMask {
    uint32_t mask = 0U;
    for (uint32_t i = 0U; i < 32U; ++i) {
        if (_vsInlineVa[i] != 0ULL) mask |= _vsInlineHalfMask[i];
        if (_fsInlineVa[i] != 0ULL) mask |= _fsInlineHalfMask[i];
    }
    return mask;
}
- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < NM_NAK_CB0_MAX_TEX_SLOTS) {
        NNVTexture *t = [texture isKindOfClass:[NNVTexture class]] ? (NNVTexture *)texture : nil;
        if (t && __builtin_expect(t->_hasIosurfaceBacking, 0)) {
            if (t->_ycbcrSourceY) nnv_refresh_ycbcr_rgb_texture(t, _cmdBuf, [self liveInlineHalfMask]);
            else if (t->_isXr10Shadow) [t ensureXr10ShadowUploadedWithCmdBuf:_cmdBuf];
        }
        _vsTextures[index] = t;
        if (_cmdBuf && t) [_cmdBuf retainObj:t];
        _bindingsDirty = true;
        _vsBindingsDirty = true;
    }
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < NM_NAK_CB0_MAX_TEX_SLOTS) {
        NNVTexture *t = [texture isKindOfClass:[NNVTexture class]] ? (NNVTexture *)texture : nil;
        if (t && __builtin_expect(t->_hasIosurfaceBacking, 0)) {
            if (t->_ycbcrSourceY) nnv_refresh_ycbcr_rgb_texture(t, _cmdBuf, [self liveInlineHalfMask]);
            else if (t->_isXr10Shadow) [t ensureXr10ShadowUploadedWithCmdBuf:_cmdBuf];
        }
        _fsTextures[index] = t;
        if (_cmdBuf && t) [_cmdBuf retainObj:t];
        _bindingsDirty = true;
        _fsBindingsDirty = true;
    }
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < 16) {
        _vsSamplers[index] = [sampler isKindOfClass:[NNVSamplerState class]] ? (NNVSamplerState *)sampler : nil;
        _bindingsDirty = true;
        _vsBindingsDirty = true;
    }
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp;
    [self setVertexSamplerState:sampler atIndex:index];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index < 16) {
        _fsSamplers[index] = [sampler isKindOfClass:[NNVSamplerState class]] ? (NNVSamplerState *)sampler : nil;
        _bindingsDirty = true;
        _fsBindingsDirty = true;
    }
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
- (void)setVertexBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets attributeStrides:(const NSUInteger *)strides withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexBuffer:(buffers ? buffers[i] : nil)
                       offset:(offsets ? offsets[i] : 0)
              attributeStride:(strides ? strides[i] : NSUIntegerMax)
                      atIndex:(range.location + i)];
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
       samplers:(NNVSamplerState *const *)samps
          stage:(const NnvCompiledStage *)stage {
    uint64_t zeroVa = _state->_scratchZeroBo.gpuVa;
    memset(cb0, 0, NM_NAK_CB0_ROOT_SIZE_BYTES);
    for (uint32_t i = 0; i < NM_NAK_CB0_MAX_BUF_SLOTS; ++i) {
        uint64_t va = zeroVa;
        uint64_t sz64 = kNnvScratchZeroBytes;
        if (inVas[i] != 0) {
            va = inVas[i];
            sz64 = std::max<uint64_t>(inLens[i], 16ULL);
        } else if (bufs[i] && bufs[i]->_bo.gpuVa != 0 && (bufs[i]->_boOffset + offs[i]) < bufs[i]->_bo.bytes) {
            if (bufs[i]->_bo.handle != 0 && _state) {
                const bool bufWritable = !stage || !stage->valid || ((stage->rwBufMask & (1U << i)) != 0U);
                if (_cmdBuf && bufWritable) [_cmdBuf recordImportedBo:bufs[i]->_bo];
                if ([bufs[i] storageMode] != MTLStorageModePrivate) {
                    [_state syncBo:&bufs[i]->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
                }
            }
            va = bufs[i]->_bo.gpuVa + bufs[i]->_boOffset + offs[i];
            uint64_t avail = bufs[i]->_bo.bytes - (bufs[i]->_boOffset + offs[i]);
            if (bufs[i]->_length > offs[i]) avail = std::min<uint64_t>(avail, bufs[i]->_length - offs[i]);
            sz64 = avail;
        }
        cb0[i * 4 + 0] = static_cast<uint32_t>(va);
        cb0[i * 4 + 1] = static_cast<uint32_t>(va >> 32);
        cb0[i * 4 + 2] = static_cast<uint32_t>(sz64);
        cb0[i * 4 + 3] = static_cast<uint32_t>(sz64 >> 32);
    }
    const uint32_t texBase = NM_NAK_CB0_TEX_OFFSET / 4U;
    for (uint32_t i = 0; i < NM_NAK_CB0_MAX_TEX_SLOTS; ++i) {
        NNVTexture *t = texs[i];
        if (!t) continue;
        const bool texWritable = (!stage || !stage->valid)
            ? ((t->_usage & MTLTextureUsageShaderWrite) != 0U)
            : ((stage->rwTexMask[i >> 6U] & (1ULL << (i & 63U))) != 0ULL);
        if (t->_bo.handle != 0 && _state) {
            if (_cmdBuf && texWritable) [_cmdBuf recordImportedBo:t->_bo];
            if ([t storageMode] != MTLStorageModePrivate) {
                [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
        }
        cb0[texBase + i] = [t ensureHardwareTicSlotWithCmdBuf:_cmdBuf];
        nnv_write_cb0_uav_slot(cb0, i, t);
        if (texWritable) [t markModified];
    }
    const uint32_t smpBase = NM_NAK_CB0_SAMPLER_OFFSET / 4U;
    for (uint32_t s = 0; s < 16U; ++s) {
        if (samps[s]) {
            cb0[smpBase + s] = (samps[s]->_tscIndex ? samps[s]->_tscIndex : 1U) << 20U;
        } else {
            cb0[smpBase + s] = (1U << 20U); // TSC[1] normalized NEAREST ClampToEdge
        }
    }
    if (stage && stage->inlineSamplerCount > 0U) {
        const uint32_t inlBase = NM_NAK_CB0_INLINE_SAMPLER_OFFSET / 4U;
        memcpy(&cb0[inlBase], stage->inlineTscShifted, stage->inlineSamplerCount * sizeof(uint32_t));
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
    [_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
        return nnv_ffi_encode_ce_copy_2d_and_sem64(
            words, 96, clsCe, srcVa, srcPitch, dstVa, dstPitch,
            rowBytes, rows, semVa, semVal, outCount) == 0;
    }];
}
- (void)emitCeClearTarget:(NNVTexture *)tex va:(uint64_t)va pitch:(uint32_t)pitch width:(uint32_t)w height:(uint32_t)h clearColor:(MTLClearColor)cc {
    if (!_state || !tex || va == 0 || pitch == 0 || w == 0 || h == 0) {
        return;
    }
    uint32_t bpp = 0U, constA = 0U, constB = 0U;
    if (nnv_pack_clear_pixel(tex->_pixelFormat, cc, &bpp, &constA, &constB) &&
        _state->_hasCeCh && _cmdBuf) {
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        if ([_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
            return nnv_ffi_encode_ce_fill_2d_and_sem64(
                words, 96, clsCe, va, pitch, w, h,
                bpp, constA, constB, semVa, semVal, outCount) == 0;
        }]) {
            return;
        }
    }
    // Fallback for 16-byte RGBA32Float (or if CE channel unavailable): CPU row fill + GPU sync.
    if (tex->_cpuBase && tex->_pixelFormat == MTLPixelFormatRGBA32Float) {
        if (_cmdBuf) [_cmdBuf flushGrBatch];
        if (_state) [_state waitAllPendingTimeoutMs:500U];
        float px[4] = {
            static_cast<float>(cc.red),
            static_cast<float>(cc.green),
            static_cast<float>(cc.blue),
            static_cast<float>(cc.alpha),
        };
        uint8_t *base = static_cast<uint8_t *>(tex->_cpuBase) + (va - (tex->_bo.gpuVa + tex->_boOffset));
        for (uint32_t y = 0; y < h; ++y) {
            float *row = reinterpret_cast<float *>(base + y * pitch);
            for (uint32_t x = 0; x < w; ++x) {
                memcpy(row + x * 4U, px, sizeof(px));
            }
        }
        if (tex->_bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            [_state syncBo:&tex->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
    }
}
- (void)emitCeCopyPitchBlSrc:(uint64_t)srcVa
                    srcPitch:(uint32_t)srcPitch
                     srcIsBl:(bool)srcIsBl
                   srcHeight:(uint32_t)srcHeight
                         dst:(uint64_t)dstVa
                    dstPitch:(uint32_t)dstPitch
                     dstIsBl:(bool)dstIsBl
                   dstHeight:(uint32_t)dstHeight
                    rowBytes:(uint32_t)rowBytes
                        rows:(uint32_t)rows {
    if (!_state || !_state->_hasCeCh || !_cmdBuf || srcVa == 0 || dstVa == 0 || rowBytes == 0 || rows == 0) {
        return;
    }
    uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
    [_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
        return nnv_ffi_encode_ce_copy_bl_pitch_and_sem64(
            words, 96, clsCe,
            srcVa, srcPitch, srcIsBl ? 1 : 0, srcHeight,
            dstVa, dstPitch, dstIsBl ? 1 : 0, dstHeight,
            rowBytes, rows, 0U, semVa, semVal, outCount) == 0;
    }];
}
- (void)recordPassWrittenBo:(uint32_t)handle {
    if (handle == 0U || _passWrittenBoOverflow) return;
    for (uint32_t i = 0U; i < _passWrittenBoCount; ++i) {
        if (_passWrittenBos[i] == handle) return;
    }
    if (_passWrittenBoCount < 32U) {
        _passWrittenBos[_passWrittenBoCount++] = handle;
    } else {
        _passWrittenBoOverflow = true;
    }
}
- (void)recordPassReadBo:(uint32_t)handle {
    if (handle == 0U || _passReadBoOverflow) return;
    for (uint32_t i = 0U; i < _passReadBoCount; ++i) {
        if (_passReadBos[i] == handle) return;
    }
    if (_passReadBoCount < 32U) {
        _passReadBos[_passReadBoCount++] = handle;
    } else {
        _passReadBoOverflow = true;
    }
}
- (void)checkAndRecordAttachmentHazards {
    if (_passHazardChecked) return;
    _passHazardChecked = true;
    NNVCommandBuffer *cb = _cmdBuf;
    if (!cb) return;
    bool needBarrier = !nnv_demand_barrier_enabled();
    for (uint32_t i = 0U; i < _rtCount && i < 8U; ++i) {
        NNVTexture *ct = _colorTargets[i];
        if (ct) {
            NNVTexture *root = [ct rootTexture];
            uint32_t h = root ? root->_bo.handle : ct->_bo.handle;
            if (h != 0U) {
                if (!needBarrier && [cb hasWriteHazardForBo:h]) needBarrier = true;
                [self recordPassWrittenBo:h];
                if (!_doClear[i]) [self recordPassReadBo:h];
            }
        }
        NNVTexture *res = _resolveTargets[i];
        if (res && res != ct) {
            NNVTexture *rroot = [res rootTexture];
            uint32_t rh = rroot ? rroot->_bo.handle : res->_bo.handle;
            if (rh != 0U) {
                if (!needBarrier && [cb hasWriteHazardForBo:rh]) needBarrier = true;
                [self recordPassWrittenBo:rh];
            }
        }
    }
    NNVTexture *zt = nnv_hw_zt_enabled() ? (_depthTarget ?: _stencilTarget) : nil;
    if (zt) {
        NNVTexture *zroot = [zt rootTexture];
        uint32_t zh = zroot ? zroot->_bo.handle : zt->_bo.handle;
        if (zh != 0U) {
            if (!needBarrier && [cb hasWriteHazardForBo:zh]) needBarrier = true;
            [self recordPassWrittenBo:zh];
            if (!_doClearDepth || (_stencilTarget == zt && !_doClearStencil)) {
                [self recordPassReadBo:zh];
            }
        }
    }
    if (needBarrier) {
        [cb emitInBandGrBarrier];
    }
}
- (void)fillZtAndDsParams:(NnvDraw3dParams *)p
                    ztTex:(NNVTexture *)zt
                  ztLevel:(NSUInteger)ztLvl
                  ztSlice:(NSUInteger)ztSlc
                      ztW:(uint32_t)zw
                      ztH:(uint32_t)zh
                   origVa:(uint64_t)origVa
                origPitch:(uint32_t)origPitch
                clearOnly:(bool)clearOnly {
    if (!p || !zt) return;
    const uint32_t hwZt = nnv_hw_zt_fmt(zt->_pixelFormat);
    const uint32_t bpp = nnv_bytes_per_pixel(zt->_pixelFormat);
    if (hwZt == 0U || bpp == 0U) return;
    const bool hasDepthAtt = (_depthTarget == zt);
    const bool hasStencilAtt = (_stencilTarget == zt);
    if (zt->_isBlockLinear && origVa != 0ULL && ((origVa & 511ULL) == 0ULL)) {
        _usingZtShadow = false;
        const NSUInteger absLvl = std::min<NSUInteger>(15, zt->_baseLevel + ztLvl);
        p->zt.va = origVa;
        p->zt.width_el = zt->_mipWidthEl[absLvl] ? zt->_mipWidthEl[absLvl] : (origPitch / bpp);
        p->zt.height = zh;
        p->zt.hw_zt_fmt = hwZt;
        p->zt.gob_h_log2 = zt->_mipGobHLog2[absLvl];
        p->zt.array_pitch_dwords = (zt->_rootArraySlices > 1U)
            ? static_cast<uint32_t>(zt->_slicePitch >> 2)
            : 0U;
        p->zt.layer_index = 0U;
    } else {
        if (![zt ensureZtShadowForWidth:zw height:zh format:zt->_pixelFormat]) return;
        _usingZtShadow = true;
        const bool needLoad = ((!hasDepthAtt || !_doClearDepth) ||
                               (hasStencilAtt && !_doClearStencil)) &&
                              !_ztShadowLoaded;
        if (needLoad && origVa != 0ULL) {
            if (zt->_bo.handle != 0 && _state) {
                [_state syncBo:&zt->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            [self emitCeCopyPitchBlSrc:origVa srcPitch:origPitch srcIsBl:false srcHeight:zh
                                   dst:zt->_ztShadowBo.gpuVa dstPitch:zt->_ztShadowPitch dstIsBl:true dstHeight:zh
                              rowBytes:(zw * bpp) rows:zh];
            _ztShadowLoaded = true;
        }
        p->zt.va = zt->_ztShadowBo.gpuVa;
        p->zt.width_el = zt->_ztShadowPitch / bpp;
        p->zt.height = zh;
        p->zt.hw_zt_fmt = hwZt;
        p->zt.gob_h_log2 = 0U;
        p->zt.array_pitch_dwords = static_cast<uint32_t>(zt->_ztShadowSliceStride >> 2);
        p->zt.layer_index = 0U;
    }
    if (!_ztClearEmitted) {
        p->zt.do_clear_depth = (hasDepthAtt && _doClearDepth) ? 1 : 0;
        p->zt.do_clear_stencil = (hasStencilAtt && _doClearStencil) ? 1 : 0;
        p->zt.clear_depth = _clearDepth;
        p->zt.clear_stencil = _clearStencil & 0xFFU;
    }
    (void)ztSlc;
    p->ds.depth_clip_mode = _depthClipClamp ? 1U : 0U;
    p->ds.depth_bias = _depthBias;
    p->ds.depth_bias_slope_scale = _depthBiasSlopeScale;
    p->ds.depth_bias_clamp = _depthBiasClamp;
    if (!clearOnly && _depthStencilState) {
        NNVDepthStencilState *ds = _depthStencilState;
        const bool zWrite = hasDepthAtt && ds->_depthWriteEnabled;
        const bool zTest = hasDepthAtt && (ds->_depthCompareFunction != MTLCompareFunctionAlways || zWrite);
        const bool sFront = hasStencilAtt && ds->_hasFrontStencil;
        const bool sBack = hasStencilAtt && ds->_hasBackStencil;
        const bool sTest = sFront || sBack;
        const NnvStencilFaceState f = ds->_frontFaceStencil;
        const NnvStencilFaceState b = ds->_hasBackStencil ? ds->_backFaceStencil : f;
        const bool facesDiffer = (f.compareFunction != b.compareFunction) ||
                                 (f.failureOperation != b.failureOperation) ||
                                 (f.depthFailureOperation != b.depthFailureOperation) ||
                                 (f.depthStencilPassOperation != b.depthStencilPassOperation) ||
                                 ((f.readMask & 0xFFU) != (b.readMask & 0xFFU)) ||
                                 ((f.writeMask & 0xFFU) != (b.writeMask & 0xFFU)) ||
                                 ((_stencilRefFront & 0xFFU) != (_stencilRefBack & 0xFFU));
        p->ds.depth_test_enable = zTest ? 1U : 0U;
        p->ds.depth_write_enable = zWrite ? 1U : 0U;
        p->ds.depth_compare_func = static_cast<uint32_t>(ds->_depthCompareFunction);
        p->ds.stencil_test_enable = sTest ? 1U : 0U;
        p->ds.two_sided_stencil = (sTest && facesDiffer) ? 1U : 0U;
        p->ds.stencil_ref_front = _stencilRefFront & 0xFFU;
        p->ds.stencil_ref_back = _stencilRefBack & 0xFFU;
        p->ds.front_stencil.compare_func = static_cast<uint32_t>(f.compareFunction);
        p->ds.front_stencil.fail_op = static_cast<uint32_t>(f.failureOperation);
        p->ds.front_stencil.depth_fail_op = static_cast<uint32_t>(f.depthFailureOperation);
        p->ds.front_stencil.depth_pass_op = static_cast<uint32_t>(f.depthStencilPassOperation);
        p->ds.front_stencil.read_mask = f.readMask & 0xFFU;
        p->ds.front_stencil.write_mask = f.writeMask & 0xFFU;
        p->ds.back_stencil.compare_func = static_cast<uint32_t>(b.compareFunction);
        p->ds.back_stencil.fail_op = static_cast<uint32_t>(b.failureOperation);
        p->ds.back_stencil.depth_fail_op = static_cast<uint32_t>(b.depthFailureOperation);
        p->ds.back_stencil.depth_pass_op = static_cast<uint32_t>(b.depthStencilPassOperation);
        p->ds.back_stencil.read_mask = b.readMask & 0xFFU;
        p->ds.back_stencil.write_mask = b.writeMask & 0xFFU;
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
    NNVTexture *rawZtTex = _depthTarget ?: _stencilTarget;
    const bool hwZtOn = nnv_hw_zt_enabled();
    NNVTexture *ztTex = hwZtOn ? rawZtTex : nil;
    if (!_state || _ended || !_state->_hasGrCh) return;
    if (rawZtTex) {
        static std::atomic<uint32_t> sZtLog{0};
        if (sZtLog.fetch_add(1, std::memory_order_relaxed) < 8U) {
            NSUInteger zLvl = (_depthTarget == rawZtTex) ? _depthLevel : _stencilLevel;
            uint32_t zw = static_cast<uint32_t>(std::max<NSUInteger>(1, rawZtTex->_width >> zLvl));
            uint32_t zh = static_cast<uint32_t>(std::max<NSUInteger>(1, rawZtTex->_height >> zLvl));
            bool zW = (_depthTarget == rawZtTex) && _depthStencilState && _depthStencilState->_depthWriteEnabled;
            bool zT = (_depthTarget == rawZtTex) && _depthStencilState &&
                      (_depthStencilState->_depthCompareFunction != MTLCompareFunctionAlways || zW);
            bool sT = (_stencilTarget == rawZtTex) && _depthStencilState &&
                      (_depthStencilState->_hasFrontStencil || _depthStencilState->_hasBackStencil);
            nnv_klog("ZT bind hw=%d fmt=%lu hwZt=0x%x kind=0x%x sz=%ux%u rt_cnt=%u clrZ=%d clrS=%d zT=%d zW=%d sT=%d clip=%d",
                     hwZtOn ? 1 : 0, (unsigned long)rawZtTex->_pixelFormat,
                     nnv_hw_zt_fmt(rawZtTex->_pixelFormat),
                     static_cast<unsigned>(nnv_zt_pte_kind(rawZtTex->_pixelFormat)),
                     zw, zh, _rtCount,
                     (_depthTarget == rawZtTex && _doClearDepth) ? 1 : 0,
                     (_stencilTarget == rawZtTex && _doClearStencil) ? 1 : 0,
                     zT ? 1 : 0, zW ? 1 : 0, sT ? 1 : 0, _depthClipClamp ? 1 : 0);
        }
    }
    if (_rtCount == 0U && !ztTex) return;
    _drawCount++;
    [self checkAndRecordAttachmentHazards];
    if (_cmdBuf) {
        NNVCommandBuffer *hcb = _cmdBuf;
        bool drawHazard = false;
        if (isIndexed && _passIndexBoHandle != 0U) {
            if ([hcb hasReadHazardForBo:_passIndexBoHandle]) drawHazard = true;
            [self recordPassReadBo:_passIndexBoHandle];
        }
        if (_vsBindingsDirty || _drawCount == 1U) {
            const NnvCompiledStage *vsSt = _pipeline ? &_pipeline->_vs : nullptr;
            for (uint32_t i = 0U; i < 32U; ++i) {
                if (_vsInlineVa[i] == 0ULL && _vsBuffers[i] && _vsBuffers[i]->_bo.handle != 0U) {
                    const uint32_t h = _vsBuffers[i]->_bo.handle;
                    const bool w = vsSt && vsSt->valid && ((vsSt->rwBufMask & (1U << i)) != 0U);
                    if (!drawHazard && (w ? [hcb hasWriteHazardForBo:h] : [hcb hasReadHazardForBo:h])) drawHazard = true;
                    [self recordPassReadBo:h];
                    if (w) [self recordPassWrittenBo:h];
                }
            }
            for (uint32_t i = 0U; i < NM_NAK_CB0_MAX_TEX_SLOTS; ++i) {
                if (!_vsTextures[i]) continue;
                NNVTexture *rt = [_vsTextures[i] rootTexture];
                const uint32_t h = rt ? rt->_bo.handle : _vsTextures[i]->_bo.handle;
                if (h == 0U) continue;
                const bool w = (!vsSt || !vsSt->valid)
                    ? ((_vsTextures[i]->_usage & MTLTextureUsageShaderWrite) != 0U)
                    : ((vsSt->rwTexMask[i >> 6U] & (1ULL << (i & 63U))) != 0ULL);
                if (!drawHazard && (w ? [hcb hasWriteHazardForBo:h] : [hcb hasReadHazardForBo:h])) drawHazard = true;
                [self recordPassReadBo:h];
                if (w) [self recordPassWrittenBo:h];
            }
        }
        if (_fsBindingsDirty || _drawCount == 1U) {
            const NnvCompiledStage *fsSt = _pipeline ? &_pipeline->_fs : nullptr;
            for (uint32_t i = 0U; i < 32U; ++i) {
                if (_fsInlineVa[i] == 0ULL && _fsBuffers[i] && _fsBuffers[i]->_bo.handle != 0U) {
                    const uint32_t h = _fsBuffers[i]->_bo.handle;
                    const bool w = fsSt && fsSt->valid && ((fsSt->rwBufMask & (1U << i)) != 0U);
                    if (!drawHazard && (w ? [hcb hasWriteHazardForBo:h] : [hcb hasReadHazardForBo:h])) drawHazard = true;
                    [self recordPassReadBo:h];
                    if (w) [self recordPassWrittenBo:h];
                }
            }
            for (uint32_t i = 0U; i < NM_NAK_CB0_MAX_TEX_SLOTS; ++i) {
                if (!_fsTextures[i]) continue;
                NNVTexture *rt = [_fsTextures[i] rootTexture];
                const uint32_t h = rt ? rt->_bo.handle : _fsTextures[i]->_bo.handle;
                if (h == 0U) continue;
                const bool w = (!fsSt || !fsSt->valid)
                    ? ((_fsTextures[i]->_usage & MTLTextureUsageShaderWrite) != 0U)
                    : ((fsSt->rwTexMask[i >> 6U] & (1ULL << (i & 63U))) != 0ULL);
                if (!drawHazard && (w ? [hcb hasWriteHazardForBo:h] : [hcb hasReadHazardForBo:h])) drawHazard = true;
                [self recordPassReadBo:h];
                if (w) [self recordPassWrittenBo:h];
            }
        }
        if (drawHazard) {
            [hcb emitInBandGrBarrier];
        }
    }

    uint64_t rtVas[8] = {};
    uint32_t rtPitches[8] = {};
    uint32_t rtWidths[8] = {};
    uint32_t rtHeights[8] = {};
    bool rtDo3dClear[8] = {};
    bool needPreFbf3dClear = false;
    uint32_t firstActive = 8U;
    const uint32_t preFbfMask = _pipeline ? _pipeline->_fs.fbFetchMask : 0U;
    bool anyBlColor = false;
    bool anyPitchColor = false;
    if (_drawCount == 1U && _rtCount > 1U) {
        for (uint32_t i = 0U; i < _rtCount && i < 8U; ++i) {
            NNVTexture *ct = _colorTargets[i];
            if (!ct) continue;
            if ([ct gpuVaForLevel:_colorLevels[i] slice:_colorSlices[i]] == 0ULL) continue;
            if (ct->_isBlockLinear && !_usingRtShadow[i]) anyBlColor = true;
            else anyPitchColor = true;
        }
    }
    const bool mixedBlPitchMrt = (anyBlColor && anyPitchColor);
    for (uint32_t i = 0; i < _rtCount && i < 8U; ++i) {
        NNVTexture *ct = _colorTargets[i];
        if (!ct) continue;
        uint64_t origVa = [ct gpuVaForLevel:_colorLevels[i] slice:_colorSlices[i]];
        if (origVa == 0) continue;
        if (firstActive == 8U) firstActive = i;
        uint32_t rw = static_cast<uint32_t>(std::max<NSUInteger>(1, ct->_width >> _colorLevels[i]));
        uint32_t rh = static_cast<uint32_t>(std::max<NSUInteger>(1, ct->_height >> _colorLevels[i]));
        uint32_t origPitch = [ct rowBytesForLevel:_colorLevels[i]];
        if (ct->_bo.handle != 0 && _cmdBuf) {
            [_cmdBuf recordImportedBo:ct->_bo];
            if (_drawCount == 1U) {
                [_state syncBo:&ct->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
        }
        const bool isBl = ct->_isBlockLinear;
        if (_drawCount == 1U) {
            if (!isBl && (((origVa & 127ULL) != 0ULL) || ((origPitch & 127ULL) != 0ULL)) &&
                _colorLevels[i] == 0 && _colorSlices[i] == 0 && [ct ensureRenderTargetShadow]) {
                _usingRtShadow[i] = true;
            } else if (isBl && mixedBlPitchMrt && [ct ensurePitchRtShadowForWidth:rw height:rh]) {
                _usingRtShadow[i] = true;
            }
        }
        if (_usingRtShadow[i] && !_doClear[i] && !_rtShadowLoaded[i]) {
            if (isBl && _state->_hasCeCh && _cmdBuf) {
                const NSUInteger srcAbs = std::min<NSUInteger>(15, ct->_baseLevel + _colorLevels[i]);
                const uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
                NnvCeBlCopyDesc d = {};
                d.src_va = origVa;
                d.src_pitch = origPitch;
                d.src_is_bl = 1;
                d.src_height = ct->_mipAlignedRows[srcAbs];
                d.dst_va = ct->_rtShadowBo.gpuVa;
                d.dst_pitch = static_cast<uint32_t>(ct->_rtShadowPitch);
                d.dst_is_bl = 0;
                d.dst_height = rh;
                d.row_bytes = nnv_row_bytes_for_mip(ct->_pixelFormat, rw);
                d.rows = nnv_row_count_for_mip(ct->_pixelFormat, rh);
                d.gob_h_log2 = ct->_mipGobHLog2[srcAbs];
                d.dst_gob_h_log2_plus1 = 1U;
                [_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *cWords, uint32_t *outCnt) {
                    return nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                        cWords, 512, clsCe, &d, 1U, semVa, semVal, outCnt) == 0;
                }];
            } else if (!isBl) {
                [self emitCeCopy2dSrc:origVa srcPitch:origPitch
                                  dst:ct->_rtShadowBo.gpuVa dstPitch:static_cast<uint32_t>(ct->_rtShadowPitch)
                             rowBytes:origPitch rows:rh];
            }
            _rtShadowLoaded[i] = true;
        }
        rtVas[i] = _usingRtShadow[i] ? ct->_rtShadowBo.gpuVa : origVa;
        rtPitches[i] = _usingRtShadow[i] ? static_cast<uint32_t>(ct->_rtShadowPitch) : origPitch;
        rtWidths[i] = rw;
        rtHeights[i] = rh;
        if (_doClear[i] && !_clearEmitted[i]) {
            const bool clearAlignOk = (isBl && !_usingRtShadow[i])
                ? ((rtVas[i] & 511ULL) == 0ULL)
                : (((rtVas[i] & 127ULL) == 0ULL) && ((rtPitches[i] & 127ULL) == 0ULL));
            if (_state->_use3dClear && nnv_can_3d_clear_fmt(ct->_pixelFormat) && clearAlignOk) {
                if ((preFbfMask & (1U << i)) != 0U) {
                    needPreFbf3dClear = true;
                } else {
                    rtDo3dClear[i] = true;
                }
            } else if (!isBl || _usingRtShadow[i]) {
                [self emitCeClearTarget:ct va:rtVas[i] pitch:rtPitches[i] width:rw height:rh clearColor:_clearColor[i]];
                _clearEmitted[i] = true;
            }
        }
    }
    if (needPreFbf3dClear && _cmdBuf) {
        [_cmdBuf prepareGrBatchForWords:2048U uploadBytes:0ULL];
        [_cmdBuf ensureGrBatchState];
        NnvDraw3dParams preClr = {};
        preClr.class_3d = _state->_caps.class_3d ? _state->_caps.class_3d : kNnvClass3d;
        uint32_t preClrCnt = 0U;
        uint32_t preMinW = (_passWidth > 0U) ? _passWidth : UINT32_MAX;
        uint32_t preMinH = (_passHeight > 0U) ? _passHeight : UINT32_MAX;
        for (uint32_t i = 0; i < _rtCount && i < 8U; ++i) {
            NNVTexture *ct = _colorTargets[i];
            if (!ct || !rtVas[i] || !_doClear[i] || _clearEmitted[i] || !(preFbfMask & (1U << i))) continue;
            nnv_populate_color_target_layout(&preClr.rts[i], ct, _colorLevels[i],
                                             rtVas[i], rtPitches[i], rtWidths[i], rtHeights[i], _usingRtShadow[i]);
            preClr.rts[i].write_mask = 0xFU;
            preClr.rts[i].do_clear = 1;
            nnv_fill_3d_clear_rgba(ct->_pixelFormat, _clearColor[i], preClr.rts[i].clear_rgba);
            preMinW = std::min(preMinW, rtWidths[i]);
            preMinH = std::min(preMinH, rtHeights[i]);
            preClrCnt = i + 1U;
            _clearEmitted[i] = true;
        }
        if (preClrCnt > 0U) {
            preClr.width = (preMinW != UINT32_MAX && preMinW > 0U) ? preMinW : 1U;
            preClr.height = (preMinH != UINT32_MAX && preMinH > 0U) ? preMinH : 1U;
            preClr.rt_count = preClrCnt;
            uint32_t preWords[2048];
            uint32_t preWordCount = 0U;
            const uint64_t ticG = _state->_ticWriteGen.load(std::memory_order_acquire);
            const uint64_t tscG = _state->_tscWriteGen.load(std::memory_order_acquire);
            if (nnv_ffi_encode_3d_draw_ex_stateful(
                    preWords, 2048, &preClr, &_cmdBuf->_grState, ticG, tscG, &preWordCount) == 0 &&
                preWordCount > 0U) {
                [_cmdBuf appendGrWords:preWords count:preWordCount uploadBytes:0ULL uploadHalfMask:0U];
            }
        }
    }
    if (firstActive == 8U && !ztTex) return;

    if (_drawCount == 1U) {
        for (uint32_t ti = 0; ti < NM_NAK_CB0_MAX_TEX_SLOTS; ++ti) {
            if (_vsTextures[ti] && _vsTextures[ti]->_bo.imported) {
                [_state syncBo:&_vsTextures[ti]->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            if (_fsTextures[ti] && _fsTextures[ti]->_bo.imported) {
                [_state syncBo:&_fsTextures[ti]->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
        }
    }

    uint64_t vsVa = (_pipeline && _pipeline->_vs.valid) ? _pipeline->_vs.codeBo.gpuVa : 0ULL;
    uint64_t fsVa = (_pipeline && _pipeline->_fs.valid) ? _pipeline->_fs.codeBo.gpuVa : 0ULL;
    static std::atomic<uint32_t> sDrawLog{0};
    uint32_t dIdx = sDrawLog.fetch_add(1, std::memory_order_relaxed);
    if (!vsVa || !fsVa || elemCount == 0U || instanceCount == 0U) {
        if (dIdx < 24U) {
            nnv_klog("draw #%u SKIP rt=%ux%u cnt_rt=%u vs=0x%llx fs=0x%llx cnt=%u inst=%u idx=%d",
                     dIdx + 1U, _passWidth, _passHeight, _rtCount,
                     (unsigned long long)vsVa, (unsigned long long)fsVa,
                     elemCount, instanceCount, isIndexed ? 1 : 0);
        }
        return;
    }

    uint32_t reqSlm = _pipeline ? std::max(_pipeline->_vs.slmSize, _pipeline->_fs.slmSize) : 0U;
    uint32_t reqCrs = _pipeline ? std::max(_pipeline->_vs.crsSize, _pipeline->_fs.crsSize) : 0U;
    if ((reqSlm > 0U || reqCrs > 0U) && _state->_slmBo.gpuVa != 0ULL) {
        uint64_t needPw = nnv_align_up(std::max<uint64_t>(0x1000ULL, static_cast<uint64_t>(reqSlm) * 32ULL + reqCrs), 0x200ULL);
        if (needPw > _state->_slmBytesPerWarp) {
            [_cmdBuf flushGrBatch];
        }
    }

    const uint32_t fbfMask = _pipeline ? _pipeline->_fs.fbFetchMask : 0U;
    const bool fbfNeedsPerDrawSnap = (fbfMask != 0U) && !nnv_fbf_direct_enabled();
    if (fbfNeedsPerDrawSnap && _cmdBuf) {
        [_cmdBuf flushGrBatch];
    }
    if (_cmdBuf) {
        [_cmdBuf prepareGrBatchForWords:2048U uploadBytes:(2ULL * NM_NAK_CB0_ROOT_SIZE_BYTES)];
    }

    const uint64_t curFlushGen = _cmdBuf ? _cmdBuf->_grFlushCount : 0ULL;
    const bool canReuseCb0 = nnv_cb0_reuse_enabled() && (_cmdBuf != nil);
    const bool reuseVsCb0 = canReuseCb0 && !_vsBindingsDirty && _hasCachedVsCb0 && (_cachedVsCb0FlushGen == curFlushGen);
    const bool reuseFsCb0 = canReuseCb0 && !_fsBindingsDirty && !fbfNeedsPerDrawSnap &&
                            _hasCachedFsCb0 && (_cachedFsCb0FlushGen == curFlushGen);

    uint64_t vsCb0Va = reuseVsCb0 ? _cachedVsCb0Va : 0ULL;
    uint64_t fsCb0Va = reuseFsCb0 ? _cachedFsCb0Va : 0ULL;
    void *vsCb0Cpu = nullptr, *fsCb0Cpu = nullptr;
    uint32_t vsCb0Half = reuseVsCb0 ? _cachedVsCb0Half : 0U;
    uint32_t fsCb0Half = reuseFsCb0 ? _cachedFsCb0Half : 0U;
    uint64_t newCb0UploadBytes = 0ULL;
    bool upOk = true;
    if (!reuseVsCb0 || !reuseFsCb0) {
        os_unfair_lock_lock(&_state->_lock);
        if (!reuseVsCb0) {
            upOk = [_state allocUploadLocked:NM_NAK_CB0_ROOT_SIZE_BYTES align:256 outVa:&vsCb0Va outCpu:&vsCb0Cpu outHalfMask:&vsCb0Half];
            if (upOk) newCb0UploadBytes += NM_NAK_CB0_ROOT_SIZE_BYTES;
        }
        if (upOk && !reuseFsCb0) {
            upOk = [_state allocUploadLocked:NM_NAK_CB0_ROOT_SIZE_BYTES align:256 outVa:&fsCb0Va outCpu:&fsCb0Cpu outHalfMask:&fsCb0Half];
            if (upOk) newCb0UploadBytes += NM_NAK_CB0_ROOT_SIZE_BYTES;
        }
        os_unfair_lock_unlock(&_state->_lock);
    }

    if (upOk) {
        if (!reuseVsCb0 && vsCb0Cpu) {
            [self fillCb0:static_cast<uint32_t *>(vsCb0Cpu)
                  buffers:_vsBuffers offsets:_vsOffsets inlineVa:_vsInlineVa inlineLen:_vsInlineLen
                 textures:_vsTextures samplers:_vsSamplers stage:(_pipeline ? &_pipeline->_vs : nullptr)];
            _cachedVsCb0Va = vsCb0Va;
            _cachedVsCb0Half = vsCb0Half;
            _cachedVsCb0FlushGen = _cmdBuf ? _cmdBuf->_grFlushCount : 0ULL;
            _hasCachedVsCb0 = true;
        }
        bool needDirectFbfBarrier = false;
        if (!reuseFsCb0 && fsCb0Cpu) {
            uint32_t *fsCb0Words = static_cast<uint32_t *>(fsCb0Cpu);
            [self fillCb0:fsCb0Words
                  buffers:_fsBuffers offsets:_fsOffsets inlineVa:_fsInlineVa inlineLen:_fsInlineLen
                 textures:_fsTextures samplers:_fsSamplers stage:(_pipeline ? &_pipeline->_fs : nullptr)];
            // Framebuffer fetch ([[color(0..7)]]):
            // Fast path (default, killswitch NNV_FBF_DIRECT=0): bind render target VA directly via
            // an in-band GR WFI + L1/L2 texture cache barrier (zero 8 MiB CE snapshot, zero GPFIFO flush).
            const uint32_t fbfBase = NM_NAK_CB0_FB_FETCH_OFFSET / 4U;
            const uint32_t cls3d = _state->_caps.class_3d ? _state->_caps.class_3d : kNnvClass3d;
            for (uint32_t i = 0; i < _rtCount && i < 8U; ++i) {
                if (!(fbfMask & (1U << i))) continue;
                NNVTexture *ct = _colorTargets[i];
                if (!ct || !rtVas[i]) continue;
                const bool isBlRt = ct->_isBlockLinear && !_usingRtShadow[i];
                if (isBlRt && nnv_fbf_direct_enabled() && ((rtVas[i] & 511ULL) == 0ULL)) {
                    needDirectFbfBarrier = true;
                    if (_colorLevels[i] == 0U && _colorSlices[i] == 0U &&
                        ct->_mipmapLevelCount <= 1U && [ct effectiveLayerCount] <= 1U) {
                        fsCb0Words[fbfBase + i] = [ct ensureHardwareTicSlotWithCmdBuf:_cmdBuf];
                    } else {
                        const NSUInteger absLvl = std::min<NSUInteger>(15, ct->_baseLevel + _colorLevels[i]);
                        uint32_t ticSlot = [_state allocTransientTicSlot];
                        NnvTicParams tp = {};
                        tp.class_3d = cls3d;
                        tp.mtl_pixel_format = static_cast<uint32_t>(ct->_pixelFormat);
                        tp.tex_kind = NNV_TEX_KIND_BLOCKLINEAR;
                        tp.nv_tex_type = NNV_NV_TEX_TYPE_TWO_D_NO_MIP;
                        tp.gpu_va = rtVas[i];
                        tp.width = rtWidths[i];
                        tp.height = rtHeights[i];
                        tp.depth_or_layers = 1U;
                        tp.num_mips = 1U;
                        tp.total_image_mips = 1U;
                        tp.swizzle12 = 0x1688U;
                        tp.sample_count = 1U;
                        tp.gob_h_log2 = ct->_mipGobHLog2[absLvl];
                        tp.gob_d_log2 = 0U;
                        uint32_t ticW[8] = {};
                        if (nnv_ffi_encode_tic(&tp, ticW) == 0) {
                            [_state writeTicSlot:ticSlot words:ticW];
                            fsCb0Words[fbfBase + i] = ticSlot;
                        }
                    }
                } else if (!isBlRt && nnv_fbf_direct_enabled() &&
                           ((rtVas[i] & 31ULL) == 0ULL) && ((rtPitches[i] & 31U) == 0U)) {
                    needDirectFbfBarrier = true;
                    if (!_usingRtShadow[i] && _colorLevels[i] == 0 && _colorSlices[i] == 0 && [ct canDirectPitch]) {
                        fsCb0Words[fbfBase + i] = [ct ensureHardwareTicSlotWithCmdBuf:_cmdBuf];
                    } else {
                        uint32_t ticSlot = [_state allocTransientTicSlot];
                        NnvTicParams tp = {};
                        tp.class_3d = cls3d;
                        tp.mtl_pixel_format = static_cast<uint32_t>(ct->_pixelFormat);
                        tp.tex_kind = NNV_TEX_KIND_2D_PITCH;
                        tp.nv_tex_type = NNV_NV_TEX_TYPE_TWO_D_NO_MIP;
                        tp.gpu_va = rtVas[i];
                        tp.pitch_bytes = rtPitches[i];
                        tp.width = rtWidths[i];
                        tp.height = rtHeights[i];
                        tp.depth_or_layers = 1U;
                        tp.num_mips = 1U;
                        tp.total_image_mips = 1U;
                        tp.swizzle12 = 0x1688U;
                        tp.sample_count = 1U;
                        uint32_t ticW[8] = {};
                        if (nnv_ffi_encode_tic(&tp, ticW) == 0) {
                            [_state writeTicSlot:ticSlot words:ticW];
                            fsCb0Words[fbfBase + i] = ticSlot;
                        }
                    }
                } else {
                    if ([ct ensureFbSnapForWidth:rtWidths[i] height:rtHeights[i]]) {
                        uint32_t bpp = nnv_bytes_per_pixel(ct->_pixelFormat);
                        if (isBlRt && _state->_hasCeCh && _cmdBuf) {
                            const NSUInteger absLvl = std::min<NSUInteger>(15, ct->_baseLevel + _colorLevels[i]);
                            const uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
                            NnvCeBlCopyDesc d = {};
                            d.src_va = rtVas[i];
                            d.src_pitch = rtPitches[i];
                            d.src_is_bl = 1;
                            d.src_height = ct->_mipAlignedRows[absLvl];
                            d.dst_va = ct->_fbSnapBo.gpuVa;
                            d.dst_pitch = ct->_fbSnapPitch;
                            d.dst_is_bl = 0;
                            d.dst_height = rtHeights[i];
                            d.row_bytes = rtWidths[i] * bpp;
                            d.rows = rtHeights[i];
                            d.gob_h_log2 = ct->_mipGobHLog2[absLvl];
                            d.dst_gob_h_log2_plus1 = 1U;
                            [_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *cWords, uint32_t *outCnt) {
                                return nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                                    cWords, 512, clsCe, &d, 1U, semVa, semVal, outCnt) == 0;
                            }];
                        } else {
                            [self emitCeCopy2dSrc:rtVas[i] srcPitch:rtPitches[i]
                                              dst:ct->_fbSnapBo.gpuVa dstPitch:ct->_fbSnapPitch
                                         rowBytes:(rtWidths[i] * bpp) rows:rtHeights[i]];
                        }
                        uint32_t ticSlot = [_state allocTransientTicSlot];
                        NnvTicParams tp = {};
                        tp.class_3d = cls3d;
                        tp.mtl_pixel_format = static_cast<uint32_t>(ct->_pixelFormat);
                        tp.tex_kind = NNV_TEX_KIND_2D_PITCH;
                        tp.nv_tex_type = NNV_NV_TEX_TYPE_TWO_D_NO_MIP;
                        tp.gpu_va = ct->_fbSnapBo.gpuVa;
                        tp.pitch_bytes = ct->_fbSnapPitch;
                        tp.width = rtWidths[i];
                        tp.height = rtHeights[i];
                        tp.depth_or_layers = 1U;
                        tp.num_mips = 1U;
                        tp.total_image_mips = 1U;
                        tp.swizzle12 = 0x1688U;
                        tp.sample_count = 1U;
                        uint32_t ticW[8] = {};
                        if (nnv_ffi_encode_tic(&tp, ticW) == 0) {
                            [_state writeTicSlot:ticSlot words:ticW];
                            fsCb0Words[fbfBase + i] = ticSlot;
                        }
                    }
                }
            }
            _cachedFsCb0Va = fsCb0Va;
            _cachedFsCb0Half = fsCb0Half;
            _cachedFsCb0FlushGen = _cmdBuf ? _cmdBuf->_grFlushCount : 0ULL;
            _hasCachedFsCb0 = !fbfNeedsPerDrawSnap;
        } else if (reuseFsCb0 && fbfMask != 0U && nnv_fbf_direct_enabled()) {
            needDirectFbfBarrier = true;
        }
        if (needDirectFbfBarrier && _cmdBuf && !_cmdBuf->_grPendingWords.empty()) {
            [_cmdBuf emitInBandGrBarrier];
        }
        if ((!reuseVsCb0 || !reuseFsCb0) && !_state->_cmoFree) {
            __asm__ volatile("dsb sy" ::: "memory");
        }
        _bindingsDirty = false;
        _vsBindingsDirty = false;
        _fsBindingsDirty = false;
    }

    NnvDraw3dParams p = {};
    p.class_3d = _state->_caps.class_3d ? _state->_caps.class_3d : kNnvClass3d;
    uint32_t clipMinW = (_passWidth > 0U) ? _passWidth : UINT32_MAX;
    uint32_t clipMinH = (_passHeight > 0U) ? _passHeight : UINT32_MAX;
    if (firstActive < 8U) {
        p.hw_fmt = nnv_hw_color_fmt(_colorTargets[firstActive]->_pixelFormat);
        p.rt_va = rtVas[firstActive];
        p.pitch_bytes = rtPitches[firstActive];
        p.color_write_mask = _pipeline ? _pipeline->_colorWriteMask[firstActive] : 0xFU;
        p.rt_count = _rtCount;
    } else {
        p.rt_count = 0U;
    }
    p.cull_mode = _cullMode;
    p.front_face_ccw = _frontFaceCcw ? 1U : 0U;
    memcpy(p.blend_const, _blendConst, sizeof(_blendConst));
    for (uint32_t i = 0; i < _rtCount && i < 8U; ++i) {
        if (!_colorTargets[i] || !rtVas[i]) continue;
        clipMinW = std::min(clipMinW, rtWidths[i]);
        clipMinH = std::min(clipMinH, rtHeights[i]);
        nnv_populate_color_target_layout(&p.rts[i], _colorTargets[i], _colorLevels[i],
                                         rtVas[i], rtPitches[i], rtWidths[i], rtHeights[i], _usingRtShadow[i]);
        p.rts[i].write_mask = _pipeline ? _pipeline->_colorWriteMask[i] : 0xFU;
        if (rtDo3dClear[i]) {
            p.rts[i].do_clear = 1;
            nnv_fill_3d_clear_rgba(_colorTargets[i]->_pixelFormat, _clearColor[i], p.rts[i].clear_rgba);
            _clearEmitted[i] = true;
        }
        if (_pipeline && _pipeline->_blendEnable[i]) {
            p.rts[i].blend_enable = 1;
            p.rts[i].blend_color_op = _pipeline->_blendColorOp[i];
            p.rts[i].blend_src_rgb = _pipeline->_blendSrcRgb[i];
            p.rts[i].blend_dst_rgb = _pipeline->_blendDstRgb[i];
            p.rts[i].blend_alpha_op = _pipeline->_blendAlphaOp[i];
            p.rts[i].blend_src_a = _pipeline->_blendSrcA[i];
            p.rts[i].blend_dst_a = _pipeline->_blendDstA[i];
        }
    }
    if (ztTex) {
        NSUInteger zLvl = (_depthTarget == ztTex) ? _depthLevel : _stencilLevel;
        NSUInteger zSlc = (_depthTarget == ztTex) ? _depthSlice : _stencilSlice;
        uint32_t zw = static_cast<uint32_t>(std::max<NSUInteger>(1, ztTex->_width >> zLvl));
        uint32_t zh = static_cast<uint32_t>(std::max<NSUInteger>(1, ztTex->_height >> zLvl));
        uint64_t zOrigVa = [ztTex gpuVaForLevel:zLvl slice:zSlc];
        uint32_t zOrigPitch = [ztTex rowBytesForLevel:zLvl];
        [self fillZtAndDsParams:&p ztTex:ztTex ztLevel:zLvl ztSlice:zSlc
                            ztW:zw ztH:zh origVa:zOrigVa origPitch:zOrigPitch clearOnly:false];
        if (p.zt.va != 0ULL) {
            clipMinW = std::min(clipMinW, zw);
            clipMinH = std::min(clipMinH, zh);
        }
        if (p.zt.do_clear_depth || p.zt.do_clear_stencil) {
            _ztClearEmitted = true;
        }
    }
    if (firstActive == 8U && p.zt.va == 0ULL) return;
    p.width = (clipMinW != UINT32_MAX && clipMinW > 0U) ? clipMinW : 1U;
    p.height = (clipMinH != UINT32_MAX && clipMinH > 0U) ? clipMinH : 1U;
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
        uint64_t sva = _vsInlineVa[i] ? _vsInlineVa[i] : ((_vsBuffers[i] && _vsBuffers[i]->_bo.gpuVa) ? (_vsBuffers[i]->_bo.gpuVa + _vsBuffers[i]->_boOffset + _vsOffsets[i]) : 0ULL);
        uint64_t ssz = _vsInlineVa[i]
            ? _vsInlineLen[i]
            : ((_vsBuffers[i] && (_vsBuffers[i]->_boOffset + _vsOffsets[i]) < _vsBuffers[i]->_bo.bytes)
                ? std::min<uint64_t>(_vsBuffers[i]->_length > _vsOffsets[i] ? (_vsBuffers[i]->_length - _vsOffsets[i]) : (_vsBuffers[i]->_bo.bytes - (_vsBuffers[i]->_boOffset + _vsOffsets[i])),
                                     _vsBuffers[i]->_bo.bytes - (_vsBuffers[i]->_boOffset + _vsOffsets[i]))
                : 0ULL);
        if (sva != 0 && ssz > 0) {
            uint32_t stride = _hasVsDynamicStride[i]
                ? _vsDynamicStrides[i]
                : ((_pipeline && _pipeline->_streamValid[i]) ? _pipeline->_streamStrides[i] : 16U);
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
    for (uint32_t a = 0U; a < p.attrib_count && a < 16U; ++a) {
        if ((p.attribs[a].packed_format & (1U << 6U)) != 0U) continue;
        const uint32_t streamIdx = p.attribs[a].packed_format & 0x1FU;
        if (streamIdx >= p.stream_count ||
            p.streams[streamIdx].va == 0ULL ||
            p.streams[streamIdx].size_bytes == 0ULL ||
            p.streams[streamIdx].stride == 0U) {
            p.attribs[a].packed_format = 0x38200040U;
        }
    }
    p.topology = nnv_topology_from_mtl(primitiveType);
    p.is_indexed = isIndexed ? 1 : 0;
    p.ib_va = ibVa;
    p.ib_size = ibSize;
    p.index_format = ibFmt;
    p.first_elem = firstElem;
    p.elem_count = elemCount;
    p.sem_va = 0ULL;
    p.sem_value = 0ULL;
    p.zero_va = _state->_scratchZeroBo.gpuVa;
    p.vs_code_bytes = (_pipeline && _pipeline->_vs.codeBytes) ? _pipeline->_vs.codeBytes : 256U;
    p.fs_code_bytes = (_pipeline && _pipeline->_fs.codeBytes) ? _pipeline->_fs.codeBytes : 256U;
    if (reqSlm == 0U && reqCrs == 0U) {
        os_unfair_lock_lock(&_state->_lock);
        p.slm_va = _state->_slmBo.gpuVa;
        p.slm_total_bytes = static_cast<uint32_t>(_state->_slmBo.bytes);
        p.slm_bytes_per_warp = (p.slm_va != 0ULL) ? _state->_slmBytesPerWarp : 0U;
        os_unfair_lock_unlock(&_state->_lock);
    } else {
        p.slm_bytes_per_warp = [_state ensureSlmForBytesPerLane:reqSlm crsBytes:reqCrs];
        os_unfair_lock_lock(&_state->_lock);
        p.slm_va = _state->_slmBo.gpuVa;
        p.slm_total_bytes = static_cast<uint32_t>(_state->_slmBo.bytes);
        os_unfair_lock_unlock(&_state->_lock);
    }
    p.instance_count = instanceCount;
    p.base_vertex = baseVertex;
    p.base_instance = baseInstance;
    if (_state->_ticPoolBo.gpuVa && _state->_tscPoolBo.gpuVa) {
        [_state syncPoolsForGpu];
        p.tic_pool_va = _state->_ticPoolBo.gpuVa;
        p.tsc_pool_va = _state->_tscPoolBo.gpuVa;
        p.tic_max_index = _state->_ticPoolEntries - 1U;
        p.tsc_max_index = _state->_tscPoolEntries - 1U;
    }

    if (dIdx < 24U) {
        NNVTexture *ct0 = (firstActive < 8U) ? _colorTargets[firstActive] : nil;
        nnv_klog("draw #%u rt_cnt=%u fa=%u rt=%ux%u pitch=%u va=0x%llx sh=%d fmt=%lu->0x%x zt=%d clr=%d bl=%d vs=0x%llx(%uB) fs=0x%llx(%uB) sc=%u ac=%u prim=%lu cnt=%u idx=%d fe=%u bv=%d inst=%u bi=%u",
                 dIdx + 1U, _rtCount, firstActive, p.width, p.height, p.pitch_bytes, (unsigned long long)p.rt_va,
                 (firstActive < 8U && _usingRtShadow[firstActive]) ? 1 : 0, (unsigned long)(ct0 ? ct0->_pixelFormat : 0), p.hw_fmt,
                 p.zt.va ? 1 : 0, (firstActive < 8U) ? p.rts[firstActive].do_clear : p.do_clear, (firstActive < 8U) ? p.rts[firstActive].blend_enable : 0,
                 (unsigned long long)vsVa, p.vs_code_bytes,
                 (unsigned long long)fsVa, p.fs_code_bytes, p.stream_count, p.attrib_count,
                 (unsigned long)primitiveType, elemCount, isIndexed ? 1 : 0,
                 firstElem, baseVertex, instanceCount, baseInstance);
    }

    uint32_t words[2048];
    uint32_t wordCount = 0;
    NNVCommandBuffer *cb = _cmdBuf;
    if (cb) [cb ensureGrBatchState];
    const uint64_t ticGen = _state->_ticWriteGen.load(std::memory_order_acquire);
    const uint64_t tscGen = _state->_tscWriteGen.load(std::memory_order_acquire);
    if (nnv_ffi_encode_3d_draw_ex_stateful(
            words, 2048, &p, cb ? &cb->_grState : nullptr, ticGen, tscGen, &wordCount) == 0 &&
        wordCount > 0 && cb) {
        if (nnv_debug_enabled()) {
            char opBuf[160];
            std::snprintf(opBuf, sizeof(opBuf), "3D vs=%.36s fs=%.36s rt=%ux%u cnt=%u",
                          _pipeline ? _pipeline->_vs.fnName : "?",
                          _pipeline ? _pipeline->_fs.fnName : "?",
                          p.width, p.height, elemCount);
            [_state setLastGrOp:opBuf];
        }
        uint32_t drawHalfMask = vsCb0Half | fsCb0Half;
        for (uint32_t i = 0; i < 32U; ++i) {
            if (_vsInlineVa[i] != 0ULL) drawHalfMask |= _vsInlineHalfMask[i];
            if (_fsInlineVa[i] != 0ULL) drawHalfMask |= _fsInlineHalfMask[i];
        }
        [_cmdBuf appendGrWords:words count:wordCount
                   uploadBytes:(upOk ? newCb0UploadBytes : 0ULL)
                uploadHalfMask:drawHalfMask];
    }
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:1 baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:instanceCount baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance {
    _passIndexBoHandle = 0U;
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
    _passIndexBoHandle = 0U;
    if ([indexBuffer isKindOfClass:[NNVBuffer class]]) {
        NNVBuffer *ib = (NNVBuffer *)indexBuffer;
        if (_cmdBuf) [_cmdBuf retainObj:ib];
        _passIndexBoHandle = ib->_bo.handle;
        if (ib->_bo.handle != 0 && _state) {
            [_state syncBo:&ib->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        if (ib->_bo.gpuVa && (ib->_boOffset + indexBufferOffset) < ib->_bo.bytes) {
            ibVa = ib->_bo.gpuVa + ib->_boOffset + indexBufferOffset;
            uint64_t avail = ib->_bo.bytes - (ib->_boOffset + indexBufferOffset);
            if (ib->_length > indexBufferOffset) avail = std::min<uint64_t>(avail, ib->_length - indexBufferOffset);
            ibSz = static_cast<uint32_t>(std::min<uint64_t>(avail, 0xFFFFFFFFULL));
        }
    }
    [self encodeDraw:primitiveType isIndexed:(ibVa != 0) ibVa:ibVa ibSize:ibSz ibFmt:ibFmt
           firstElem:0 elemCount:static_cast<uint32_t>(indexCount)
       instanceCount:static_cast<uint32_t>(instanceCount) baseVertex:static_cast<int32_t>(baseVertex) baseInstance:static_cast<uint32_t>(baseInstance)];
}
- (void)dealloc {
    if (!_ended && _cmdBuf) {
        _ended = true;
        [_cmdBuf _endActiveEncoder];
    }
}
- (void)endEncoding {
    if (_ended) return;
    _ended = true;
    struct NnvRenderEncGuard {
        __weak NNVCommandBuffer *cb;
        ~NnvRenderEncGuard() {
            NNVCommandBuffer *strong = cb;
            if (strong) [strong _endActiveEncoder];
        }
    } encGuard{_cmdBuf};
    NnvDraw3dParams clrP = {};
    uint32_t clrRtCount = 0U;
    uint32_t clrMinW = (_passWidth > 0U) ? _passWidth : UINT32_MAX;
    uint32_t clrMinH = (_passHeight > 0U) ? _passHeight : UINT32_MAX;
    bool clrAnyBl = false;
    bool clrAnyPitch = false;
    if (_rtCount > 1U) {
        for (uint32_t i = 0U; i < _rtCount && i < 8U; ++i) {
            NNVTexture *ct = _colorTargets[i];
            if (!ct || !_doClear[i] || _clearEmitted[i]) continue;
            if ([ct gpuVaForLevel:_colorLevels[i] slice:_colorSlices[i]] == 0ULL) continue;
            if (ct->_isBlockLinear && !_usingRtShadow[i]) clrAnyBl = true;
            else clrAnyPitch = true;
        }
    }
    const bool clrMixedBlPitch = (clrAnyBl && clrAnyPitch);
    for (uint32_t i = 0; i < _rtCount && i < 8U; ++i) {
        NNVTexture *ct = _colorTargets[i];
        if (!ct) continue;
        uint64_t origVa = [ct gpuVaForLevel:_colorLevels[i] slice:_colorSlices[i]];
        uint32_t origPitch = [ct rowBytesForLevel:_colorLevels[i]];
        uint32_t rw = static_cast<uint32_t>(std::max<NSUInteger>(1, ct->_width >> _colorLevels[i]));
        uint32_t rh = static_cast<uint32_t>(std::max<NSUInteger>(1, ct->_height >> _colorLevels[i]));
        if (_doClear[i] && !_clearEmitted[i] && _state && origVa != 0) {
            [self checkAndRecordAttachmentHazards];
            if (ct->_bo.handle != 0 && _cmdBuf) {
                [_cmdBuf recordImportedBo:ct->_bo];
                [_state syncBo:&ct->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            if (!_usingRtShadow[i]) {
                if (!ct->_isBlockLinear && (((origVa & 127ULL) != 0ULL) || ((origPitch & 127ULL) != 0ULL)) &&
                    _colorLevels[i] == 0 && _colorSlices[i] == 0 && [ct ensureRenderTargetShadow]) {
                    _usingRtShadow[i] = true;
                } else if (ct->_isBlockLinear && clrMixedBlPitch && [ct ensurePitchRtShadowForWidth:rw height:rh]) {
                    _usingRtShadow[i] = true;
                }
            }
            const uint64_t dstVa = _usingRtShadow[i] ? ct->_rtShadowBo.gpuVa : origVa;
            const uint32_t dstPitch = _usingRtShadow[i] ? static_cast<uint32_t>(ct->_rtShadowPitch) : origPitch;
            const bool isBl = ct->_isBlockLinear && !_usingRtShadow[i];
            const bool clearAlignOk = isBl
                ? ((dstVa & 511ULL) == 0ULL)
                : (((dstVa & 127ULL) == 0ULL) && ((dstPitch & 127ULL) == 0ULL));
            if (_state->_use3dClear && _state->_hasGrCh && _cmdBuf &&
                nnv_can_3d_clear_fmt(ct->_pixelFormat) && clearAlignOk) {
                nnv_populate_color_target_layout(&clrP.rts[i], ct, _colorLevels[i],
                                                 dstVa, dstPitch, rw, rh, _usingRtShadow[i]);
                clrP.rts[i].write_mask = 0xFU;
                clrP.rts[i].do_clear = 1;
                nnv_fill_3d_clear_rgba(ct->_pixelFormat, _clearColor[i], clrP.rts[i].clear_rgba);
                clrMinW = std::min(clrMinW, rw);
                clrMinH = std::min(clrMinH, rh);
                clrRtCount = i + 1U;
                _clearEmitted[i] = true;
            } else if (!isBl) {
                [self emitCeClearTarget:ct va:dstVa pitch:dstPitch width:rw height:rh clearColor:_clearColor[i]];
                _clearEmitted[i] = true;
            }
        }
    }
    if (clrRtCount > 0U && _state && _cmdBuf) {
        [_cmdBuf prepareGrBatchForWords:2048U uploadBytes:0ULL];
        [_cmdBuf ensureGrBatchState];
        clrP.class_3d = _state->_caps.class_3d ? _state->_caps.class_3d : kNnvClass3d;
        clrP.width = (clrMinW != UINT32_MAX && clrMinW > 0U) ? clrMinW : 1U;
        clrP.height = (clrMinH != UINT32_MAX && clrMinH > 0U) ? clrMinH : 1U;
        clrP.rt_count = clrRtCount;
        clrP.sem_va = 0ULL;
        clrP.sem_value = 0ULL;
        uint32_t clrWords[2048];
        uint32_t clrWordCount = 0U;
        const uint64_t ticGen = _state->_ticWriteGen.load(std::memory_order_acquire);
        const uint64_t tscGen = _state->_tscWriteGen.load(std::memory_order_acquire);
        if (nnv_ffi_encode_3d_draw_ex_stateful(
                clrWords, 2048, &clrP, &_cmdBuf->_grState, ticGen, tscGen, &clrWordCount) == 0 &&
            clrWordCount > 0U) {
            [_cmdBuf appendGrWords:clrWords count:clrWordCount uploadBytes:0ULL uploadHalfMask:0U];
        }
    }
    for (uint32_t i = 0; i < _rtCount && i < 8U; ++i) {
        NNVTexture *ct = _colorTargets[i];
        if (!ct) continue;
        uint64_t origVa = [ct gpuVaForLevel:_colorLevels[i] slice:_colorSlices[i]];
        uint32_t origPitch = [ct rowBytesForLevel:_colorLevels[i]];
        uint32_t rw = static_cast<uint32_t>(std::max<NSUInteger>(1, ct->_width >> _colorLevels[i]));
        uint32_t rh = static_cast<uint32_t>(std::max<NSUInteger>(1, ct->_height >> _colorLevels[i]));
        if (_usingRtShadow[i] && (_drawCount > 0U || _doClear[i]) && origVa != 0) {
            if (ct->_isBlockLinear && _state && _state->_hasCeCh && _cmdBuf) {
                const NSUInteger dstAbs = std::min<NSUInteger>(15, ct->_baseLevel + _colorLevels[i]);
                const uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
                NnvCeBlCopyDesc d = {};
                d.src_va = ct->_rtShadowBo.gpuVa;
                d.src_pitch = static_cast<uint32_t>(ct->_rtShadowPitch);
                d.src_is_bl = 0;
                d.src_height = rh;
                d.dst_va = origVa;
                d.dst_pitch = origPitch;
                d.dst_is_bl = 1;
                d.dst_height = ct->_mipAlignedRows[dstAbs];
                d.row_bytes = nnv_row_bytes_for_mip(ct->_pixelFormat, rw);
                d.rows = nnv_row_count_for_mip(ct->_pixelFormat, rh);
                d.gob_h_log2 = 0U;
                d.dst_gob_h_log2_plus1 = ct->_mipGobHLog2[dstAbs] + 1U;
                [_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *cWords, uint32_t *outCnt) {
                    return nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                        cWords, 512, clsCe, &d, 1U, semVa, semVal, outCnt) == 0;
                }];
            } else {
                [self emitCeCopy2dSrc:ct->_rtShadowBo.gpuVa srcPitch:static_cast<uint32_t>(ct->_rtShadowPitch)
                                  dst:origVa dstPitch:origPitch rowBytes:origPitch rows:rh];
            }
        }
        if (_drawCount > 0U || _doClear[i]) {
            [ct markModified];
            if (__builtin_expect(ct->_hasIosurfaceBacking && ct->_isXr10Shadow, 0) &&
                _storeActions[i] != MTLStoreActionDontCare && _cmdBuf) {
                [_cmdBuf recordXr10WritebackTexture:ct];
            }
        }
        NNVTexture *rtResolve = _resolveTargets[i];
        if (rtResolve && rtResolve != ct &&
            (_storeActions[i] == MTLStoreActionMultisampleResolve ||
             _storeActions[i] == MTLStoreActionStoreAndMultisampleResolve) &&
            (_drawCount > 0U || _doClear[i])) {
            uint64_t dstVa = [rtResolve gpuVaForLevel:_resolveLevels[i] slice:_resolveSlices[i]];
            uint32_t dstPitch = [rtResolve rowBytesForLevel:_resolveLevels[i]];
            if (origVa != 0ULL && dstVa != 0ULL) {
                if (rtResolve->_bo.handle != 0 && _state) {
                    if (_cmdBuf) [_cmdBuf recordImportedBo:rtResolve->_bo];
                    [_state syncBo:&rtResolve->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
                }
                if ((ct->_isBlockLinear || rtResolve->_isBlockLinear) && _state && _state->_hasCeCh && _cmdBuf) {
                    const NSUInteger srcAbs = std::min<NSUInteger>(15, ct->_baseLevel + _colorLevels[i]);
                    const NSUInteger dstAbs = std::min<NSUInteger>(15, rtResolve->_baseLevel + _resolveLevels[i]);
                    const uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
                    NnvCeBlCopyDesc d = {};
                    d.src_va = origVa;
                    d.src_pitch = origPitch;
                    d.src_is_bl = ct->_isBlockLinear ? 1 : 0;
                    d.src_height = ct->_isBlockLinear ? ct->_mipAlignedRows[srcAbs] : rh;
                    d.dst_va = dstVa;
                    d.dst_pitch = dstPitch;
                    d.dst_is_bl = rtResolve->_isBlockLinear ? 1 : 0;
                    d.dst_height = rtResolve->_isBlockLinear ? rtResolve->_mipAlignedRows[dstAbs] : rh;
                    d.row_bytes = nnv_row_bytes_for_mip(ct->_pixelFormat, rw);
                    d.rows = nnv_row_count_for_mip(ct->_pixelFormat, rh);
                    d.gob_h_log2 = ct->_isBlockLinear ? ct->_mipGobHLog2[srcAbs] : 0U;
                    d.dst_gob_h_log2_plus1 = rtResolve->_isBlockLinear ? (rtResolve->_mipGobHLog2[dstAbs] + 1U) : 1U;
                    [_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *cWords, uint32_t *outCnt) {
                        return nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                            cWords, 512, clsCe, &d, 1U, semVa, semVal, outCnt) == 0;
                    }];
                } else {
                    [self emitCeCopy2dSrc:origVa srcPitch:origPitch
                                      dst:dstVa dstPitch:dstPitch
                                 rowBytes:std::min(origPitch, dstPitch) rows:rh];
                }
                [rtResolve markModified];
                if (__builtin_expect(rtResolve->_hasIosurfaceBacking && rtResolve->_isXr10Shadow, 0) && _cmdBuf) {
                    [_cmdBuf recordXr10WritebackTexture:rtResolve];
                }
            }
        }
    }
    NNVTexture *ztTex = nnv_hw_zt_enabled() ? (_depthTarget ?: _stencilTarget) : nil;
    if (ztTex) {
        NSUInteger zLvl = (_depthTarget == ztTex) ? _depthLevel : _stencilLevel;
        NSUInteger zSlc = (_depthTarget == ztTex) ? _depthSlice : _stencilSlice;
        uint32_t zw = static_cast<uint32_t>(std::max<NSUInteger>(1, ztTex->_width >> zLvl));
        uint32_t zh = static_cast<uint32_t>(std::max<NSUInteger>(1, ztTex->_height >> zLvl));
        uint32_t bpp = nnv_bytes_per_pixel(ztTex->_pixelFormat);
        uint64_t zOrigVa = [ztTex gpuVaForLevel:zLvl slice:zSlc];
        uint32_t zOrigPitch = [ztTex rowBytesForLevel:zLvl];
        if ((_doClearDepth || _doClearStencil) && !_ztClearEmitted && _drawCount == 0U && _state && _state->_hasGrCh && _cmdBuf) {
            [self checkAndRecordAttachmentHazards];
            [_cmdBuf prepareGrBatchForWords:2048U uploadBytes:0ULL];
            [_cmdBuf ensureGrBatchState];
            NnvDraw3dParams cp = {};
            cp.class_3d = _state->_caps.class_3d ? _state->_caps.class_3d : kNnvClass3d;
            cp.width = (_passWidth > 0U) ? std::min(_passWidth, zw) : zw;
            cp.height = (_passHeight > 0U) ? std::min(_passHeight, zh) : zh;
            [self fillZtAndDsParams:&cp ztTex:ztTex ztLevel:zLvl ztSlice:zSlc
                                ztW:zw ztH:zh origVa:zOrigVa origPitch:zOrigPitch clearOnly:true];
            if (cp.zt.va != 0ULL && (cp.zt.do_clear_depth || cp.zt.do_clear_stencil)) {
                cp.sem_va = 0ULL;
                cp.sem_value = 0ULL;
                uint32_t words[2048];
                uint32_t wordCount = 0;
                const uint64_t ticGen = _state->_ticWriteGen.load(std::memory_order_acquire);
                const uint64_t tscGen = _state->_tscWriteGen.load(std::memory_order_acquire);
                if (nnv_ffi_encode_3d_draw_ex_stateful(
                        words, 2048, &cp, &_cmdBuf->_grState, ticGen, tscGen, &wordCount) == 0 &&
                    wordCount > 0) {
                    [_cmdBuf appendGrWords:words count:wordCount uploadBytes:0ULL uploadHalfMask:0U];
                    _ztClearEmitted = true;
                }
            }
        }
        bool wantStore = (_depthTarget == ztTex && _depthStoreAction != MTLStoreActionDontCare) ||
                         (_stencilTarget == ztTex && _stencilStoreAction != MTLStoreActionDontCare);
        if (_usingZtShadow && wantStore && (_drawCount > 0U || _doClearDepth || _doClearStencil) && zOrigVa != 0ULL) {
            if (ztTex->_bo.handle != 0 && _cmdBuf) [_cmdBuf recordImportedBo:ztTex->_bo];
            [self emitCeCopyPitchBlSrc:ztTex->_ztShadowBo.gpuVa srcPitch:ztTex->_ztShadowPitch srcIsBl:true srcHeight:zh
                                   dst:zOrigVa dstPitch:zOrigPitch dstIsBl:false dstHeight:zh
                              rowBytes:(zw * bpp) rows:zh];
            [ztTex markModified];
        } else if (_drawCount > 0U || _ztClearEmitted) {
            [ztTex markModified];
        }
        // Fallback clear for a separate S8 stencil attachment (NVC797 lacks separate SET_ST_*).
        if (_stencilTarget && _stencilTarget != _depthTarget && _doClearStencil && _stencilTarget->_cpuBase) {
            uint32_t sw = static_cast<uint32_t>(std::max<NSUInteger>(1, _stencilTarget->_width >> _stencilLevel));
            uint32_t sh = static_cast<uint32_t>(std::max<NSUInteger>(1, _stencilTarget->_height >> _stencilLevel));
            uint32_t spitch = [_stencilTarget rowBytesForLevel:_stencilLevel];
            uint8_t *sp = static_cast<uint8_t *>(_stencilTarget->_cpuBase) +
                          [_stencilTarget byteOffsetForLevel:_stencilLevel slice:_stencilSlice];
            for (uint32_t y = 0; y < sh; ++y) {
                memset(sp + y * spitch, static_cast<int>(_clearStencil & 0xFFU), sw);
            }
            if (_state && _stencilTarget->_bo.handle != 0) {
                __asm__ volatile("dsb sy" ::: "memory");
                [_state syncBo:&_stencilTarget->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            [_stencilTarget markModified];
            [_stencilTarget refreshTicIfAllocated];
        }
    }
    if (_cmdBuf) {
        if (nnv_pass_batch_enabled()) {
            if (_drawCount > 0U || clrRtCount > 0U || _ztClearEmitted) {
                if (nnv_demand_barrier_enabled()) {
                    if (_passWrittenBoOverflow) {
                        _cmdBuf->_writtenBoOverflow = true;
                    } else {
                        for (uint32_t hi = 0U; hi < _passWrittenBoCount; ++hi) {
                            [_cmdBuf recordWrittenBoHandle:_passWrittenBos[hi]];
                        }
                    }
                    if (_passReadBoOverflow) {
                        _cmdBuf->_readBoOverflow = true;
                    } else {
                        for (uint32_t hi = 0U; hi < _passReadBoCount; ++hi) {
                            [_cmdBuf recordReadBoHandle:_passReadBos[hi]];
                        }
                    }
                } else {
                    [_cmdBuf emitInBandGrBarrier];
                }
            }
        } else {
            [_cmdBuf flushGrBatch];
        }
    }
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {
    _depthStencilState = [depthStencilState isKindOfClass:[NNVDepthStencilState class]]
        ? (NNVDepthStencilState *)depthStencilState
        : nil;
}
- (void)setCullMode:(MTLCullMode)cullMode {
    if (cullMode == MTLCullModeFront) _cullMode = 1U;
    else if (cullMode == MTLCullModeBack) _cullMode = 2U;
    else _cullMode = 0U;
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    _frontFaceCcw = (frontFacingWinding == MTLWindingCounterClockwise);
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    _depthClipClamp = (depthClipMode == MTLDepthClipModeClamp);
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    _depthBias = depthBias;
    _depthBiasSlopeScale = slopeScale;
    _depthBiasClamp = clamp;
}
- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    _stencilRefFront = referenceValue & 0xFFU;
    _stencilRefBack = referenceValue & 0xFFU;
}
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue {
    _stencilRefFront = frontReferenceValue & 0xFFU;
    _stencilRefBack = backReferenceValue & 0xFFU;
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    _blendConst[0] = red;
    _blendConst[1] = green;
    _blendConst[2] = blue;
    _blendConst[3] = alpha;
}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    if (colorAttachmentIndex < 8U) {
        _storeActions[colorAttachmentIndex] = storeAction;
    }
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    _depthStoreAction = storeAction;
}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    _stencilStoreAction = storeAction;
}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string {}
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages {}
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages {}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if (!_state || !resource) return;
    if (_cmdBuf) [_cmdBuf retainObj:resource];
    if ([resource isKindOfClass:[NNVTexture class]]) {
        NNVTexture *t = (NNVTexture *)resource;
        if (__builtin_expect(t->_hasIosurfaceBacking, 0)) {
            if (t->_ycbcrSourceY) nnv_refresh_ycbcr_rgb_texture(t, _cmdBuf, [self liveInlineHalfMask]);
            else if (t->_isXr10Shadow && (usage & MTLResourceUsageRead)) [t ensureXr10ShadowUploadedWithCmdBuf:_cmdBuf];
        }
        NNVTexture *root = [t rootTexture];
        uint32_t h = root ? root->_bo.handle : t->_bo.handle;
        if (t->_bo.handle != 0) {
            if (_cmdBuf && (usage & MTLResourceUsageWrite)) [_cmdBuf recordImportedBo:t->_bo];
            [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        if (h != 0U && _cmdBuf) {
            const bool w = (usage & MTLResourceUsageWrite) != 0U;
            if (!nnv_demand_barrier_enabled() ||
                (w ? [_cmdBuf hasWriteHazardForBo:h] : [_cmdBuf hasReadHazardForBo:h])) {
                [_cmdBuf emitInBandGrBarrier];
            }
            if (usage & MTLResourceUsageRead) [self recordPassReadBo:h];
            if (w) [self recordPassWrittenBo:h];
        }
        if (usage & MTLResourceUsageRead) (void)[t ensureHardwareTicSlotWithCmdBuf:_cmdBuf];
        if (usage & MTLResourceUsageWrite) {
            [t markModified];
            if (__builtin_expect(t->_hasIosurfaceBacking && t->_isXr10Shadow, 0) && _cmdBuf) {
                [_cmdBuf recordXr10WritebackTexture:t];
            }
        }
    } else if ([resource isKindOfClass:[NNVBuffer class]]) {
        NNVBuffer *b = (NNVBuffer *)resource;
        if (b->_bo.handle != 0) {
            if (_cmdBuf && (usage & MTLResourceUsageWrite)) [_cmdBuf recordImportedBo:b->_bo];
            [_state syncBo:&b->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            if (_cmdBuf) {
                const bool w = (usage & MTLResourceUsageWrite) != 0U;
                if (!nnv_demand_barrier_enabled() ||
                    (w ? [_cmdBuf hasWriteHazardForBo:b->_bo.handle] : [_cmdBuf hasReadHazardForBo:b->_bo.handle])) {
                    [_cmdBuf emitInBandGrBarrier];
                }
                if (usage & MTLResourceUsageRead) [self recordPassReadBo:b->_bo.handle];
                if (w) [self recordPassWrittenBo:b->_bo.handle];
            }
        }
    }
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    (void)stages;
    [self useResource:resource usage:usage];
}
- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    for (NSUInteger i = 0; i < count; ++i) [self useResource:(resources ? resources[i] : nil) usage:usage];
}
- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    (void)stages;
    [self useResources:resources count:count usage:usage];
}
- (void)useHeap:(id<MTLHeap>)heap {
    if (!_state || ![heap isKindOfClass:[NNVHeap class]]) return;
    NNVHeap *h = (NNVHeap *)heap;
    if (_cmdBuf) [_cmdBuf retainObj:h];
    if (h->_bo.handle != 0) {
        if (_cmdBuf) {
            [_cmdBuf recordImportedBo:h->_bo];
            if (!nnv_demand_barrier_enabled() || [_cmdBuf hasWriteHazardForBo:h->_bo.handle]) {
                [_cmdBuf emitInBandGrBarrier];
            }
            [self recordPassReadBo:h->_bo.handle];
            [self recordPassWrittenBo:h->_bo.handle];
        }
        [_state syncBo:&h->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
    }
}
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages {
    (void)stages;
    [self useHeap:heap];
}
- (void)useHeaps:(const id<MTLHeap> *)heaps count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; ++i) [self useHeap:(heaps ? heaps[i] : nil)];
}
- (void)useHeaps:(const id<MTLHeap> *)heaps count:(NSUInteger)count stages:(MTLRenderStages)stages {
    (void)stages;
    [self useHeaps:heaps count:count];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)scope; (void)after; (void)before;
    if (!_ended && _cmdBuf) [_cmdBuf emitInBandGrBarrier];
}
- (void)memoryBarrierWithResources:(const id<MTLResource> *)resources count:(NSUInteger)count afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)resources; (void)after; (void)before;
    if (count > 0U && !_ended && _cmdBuf) [_cmdBuf emitInBandGrBarrier];
}
- (void)textureBarrier {
    if (!_ended && _cmdBuf) [_cmdBuf emitInBandGrBarrier];
}
@end

@implementation NNVComputeCommandEncoder
+ (const char *)nnvRefClass { return "IOGPUMetalComputeCommandEncoder"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLComputeCommandEncoder"; }
- (instancetype)initWithCommandBuffer:(NNVCommandBuffer *)cb {
    self = [super init];
    if (self) {
        _cmdBuf = cb;
        _state = cb ? cb->_state : nil;
        if (_cmdBuf) [_cmdBuf _beginActiveEncoder];
    }
    return self;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if ([state isKindOfClass:[NNVComputePipelineState class]]) {
        _pipeline = (NNVComputePipelineState *)state;
        if (_cmdBuf) [_cmdBuf retainObj:_pipeline];
    }
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 32) {
        _buffers[index] = [buffer isKindOfClass:[NNVBuffer class]] ? (NNVBuffer *)buffer : nil;
        if (_cmdBuf && _buffers[index]) [_cmdBuf retainObj:_buffers[index]];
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
    [_cmdBuf flushGrBatchIfUploadNear:static_cast<uint64_t>(length)];
    uint64_t va = 0;
    void *cpu = nullptr;
    uint32_t halfMask = 0U;
    os_unfair_lock_lock(&_state->_lock);
    bool ok = [_state allocUploadLocked:length align:16 outVa:&va outCpu:&cpu outHalfMask:&halfMask];
    os_unfair_lock_unlock(&_state->_lock);
    if (ok && cpu) {
        memcpy(cpu, bytes, length);
        __asm__ volatile("dsb sy" ::: "memory");
        _buffers[index] = nil;
        _offsets[index] = 0;
        _inlineVa[index] = va;
        _inlineLen[index] = static_cast<uint32_t>(length);
        _inlineHalfMask[index] = halfMask;
        [_cmdBuf addGrBatchUploadBytes:nnv_align_up(length, 16ULL)];
    }
}
- (void)setBuffers:(const id<MTLBuffer> *)buffers offsets:(const NSUInteger *)offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setBuffer:(buffers ? buffers[i] : nil) offset:(offsets ? offsets[i] : 0) atIndex:(range.location + i)];
    }
}
- (uint32_t)liveInlineHalfMask {
    uint32_t mask = 0U;
    for (uint32_t i = 0U; i < 32U; ++i) {
        if (_inlineVa[i] != 0ULL) mask |= _inlineHalfMask[i];
    }
    return mask;
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index < NM_NAK_CB0_MAX_TEX_SLOTS) {
        NNVTexture *t = [texture isKindOfClass:[NNVTexture class]] ? (NNVTexture *)texture : nil;
        if (t && __builtin_expect(t->_hasIosurfaceBacking, 0)) {
            if (t->_ycbcrSourceY) nnv_refresh_ycbcr_rgb_texture(t, _cmdBuf, [self liveInlineHalfMask]);
            else if (t->_isXr10Shadow) [t ensureXr10ShadowUploadedWithCmdBuf:_cmdBuf];
        }
        _textures[index] = t;
        if (_cmdBuf && t) [_cmdBuf retainObj:t];
    }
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
    if (!_state || !_pipeline || !_pipeline->_cs.valid || _ended) return;
    if (threadgroupsPerGrid.width == 0U || threadgroupsPerGrid.height == 0U || threadgroupsPerGrid.depth == 0U ||
        threadsPerThreadgroup.width == 0U || threadsPerThreadgroup.height == 0U || threadsPerThreadgroup.depth == 0U) {
        return;
    }
    static std::atomic<uint32_t> sCsGuardLogs{0};
    const uint32_t lx = static_cast<uint32_t>(std::max<NSUInteger>(1, threadsPerThreadgroup.width));
    const uint32_t ly = static_cast<uint32_t>(std::max<NSUInteger>(1, threadsPerThreadgroup.height));
    const uint32_t lz = static_cast<uint32_t>(std::max<NSUInteger>(1, threadsPerThreadgroup.depth));
    if (lx > 1024U || ly > 1024U || lz > 64U ||
        static_cast<uint64_t>(lx) * ly * lz > 1024ULL ||
        threadgroupsPerGrid.height > 65535U || threadgroupsPerGrid.depth > 65535U) {
        if (sCsGuardLogs.fetch_add(1U, std::memory_order_relaxed) < 16U) {
            nnv_klog("CS-GUARD dim fn=%.48s g=%lux%lux%lu tg=%ux%ux%u",
                     _pipeline->_cs.fnName,
                     (unsigned long)threadgroupsPerGrid.width,
                     (unsigned long)threadgroupsPerGrid.height,
                     (unsigned long)threadgroupsPerGrid.depth, lx, ly, lz);
        }
        return;
    }
    const NnvCompiledStage *stage = [_pipeline stageForThreadgroup:lx ly:ly lz:lz];
    if (!stage || !stage->valid || stage->codeBo.gpuVa == 0ULL) {
        if (sCsGuardLogs.fetch_add(1U, std::memory_order_relaxed) < 16U) {
            nnv_klog("CS-GUARD regfile fn=%.48s tg=%ux%ux%u gprs=%u maxW=%u",
                     _pipeline->_cs.fnName, lx, ly, lz,
                     _pipeline->_cs.numGprs, _pipeline->_cs.maxWarpsPerSm);
        }
        return;
    }
    (void)[_state ensureHwRuntime];
    if (!_state->_hasGrCh) return;
    if (_cmdBuf) {
        NNVCommandBuffer *hcb = _cmdBuf;
        bool needBarrier = !nnv_demand_barrier_enabled();
        if (!needBarrier) {
            for (uint32_t i = 0U; i < NM_NAK_CB0_MAX_BUF_SLOTS; ++i) {
                if (_inlineVa[i] == 0ULL && _buffers[i] && _buffers[i]->_bo.handle != 0U) {
                    const bool w = !stage->valid || ((stage->rwBufMask & (1U << i)) != 0U);
                    if (w ? [hcb hasWriteHazardForBo:_buffers[i]->_bo.handle]
                          : [hcb hasReadHazardForBo:_buffers[i]->_bo.handle]) {
                        needBarrier = true;
                        break;
                    }
                }
            }
        }
        if (!needBarrier) {
            for (uint32_t i = 0U; i < NM_NAK_CB0_MAX_TEX_SLOTS; ++i) {
                if (!_textures[i]) continue;
                NNVTexture *rt = [_textures[i] rootTexture];
                const uint32_t th = rt ? rt->_bo.handle : _textures[i]->_bo.handle;
                if (th == 0U) continue;
                const bool w = !stage->valid
                    ? ((_textures[i]->_usage & MTLTextureUsageShaderWrite) != 0U)
                    : ((stage->rwTexMask[i >> 6U] & (1ULL << (i & 63U))) != 0ULL);
                if (w ? [hcb hasWriteHazardForBo:th] : [hcb hasReadHazardForBo:th]) {
                    needBarrier = true;
                    break;
                }
            }
        }
        if (needBarrier) {
            [hcb emitInBandGrBarrier];
        }
        [hcb prepareGrBatchForWords:160U uploadBytes:(256ULL + NM_NAK_CB0_ROOT_SIZE_BYTES)];
    }
    uint64_t qmdVa = 0, cb0Va = 0;
    void *qmdCpu = nullptr, *cb0Cpu = nullptr;
    uint32_t qmdHalf = 0U, cb0Half = 0U;
    os_unfair_lock_lock(&_state->_lock);
    bool ok = [_state allocUploadLocked:256U align:256U outVa:&qmdVa outCpu:&qmdCpu outHalfMask:&qmdHalf] &&
              [_state allocUploadLocked:NM_NAK_CB0_ROOT_SIZE_BYTES align:256U outVa:&cb0Va outCpu:&cb0Cpu outHalfMask:&cb0Half];
    uint64_t zeroVa = _state->_scratchZeroBo.gpuVa;
    os_unfair_lock_unlock(&_state->_lock);
    if (!ok || !qmdCpu || !cb0Cpu) {
        return;
    }
    uint32_t *cb0Words = static_cast<uint32_t *>(cb0Cpu);
    memset(cb0Words, 0, NM_NAK_CB0_ROOT_SIZE_BYTES);
    for (uint32_t i = 0; i < NM_NAK_CB0_MAX_BUF_SLOTS; ++i) {
        uint64_t va = zeroVa;
        uint64_t sz64 = kNnvScratchZeroBytes;
        if (_inlineVa[i] != 0) {
            va = _inlineVa[i];
            sz64 = std::max<uint64_t>(_inlineLen[i], 16ULL);
        } else if (_buffers[i] && _buffers[i]->_bo.gpuVa != 0 && (_buffers[i]->_boOffset + _offsets[i]) < _buffers[i]->_bo.bytes) {
            if (_buffers[i]->_bo.handle != 0) {
                const bool bufWritable = !stage || !stage->valid || ((stage->rwBufMask & (1U << i)) != 0U);
                if (_cmdBuf && bufWritable) [_cmdBuf recordImportedBo:_buffers[i]->_bo];
                [_state syncBo:&_buffers[i]->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            va = _buffers[i]->_bo.gpuVa + _buffers[i]->_boOffset + _offsets[i];
            uint64_t avail = _buffers[i]->_bo.bytes - (_buffers[i]->_boOffset + _offsets[i]);
            if (_buffers[i]->_length > _offsets[i]) avail = std::min<uint64_t>(avail, _buffers[i]->_length - _offsets[i]);
            sz64 = avail;
        }
        cb0Words[i * 4 + 0] = static_cast<uint32_t>(va);
        cb0Words[i * 4 + 1] = static_cast<uint32_t>(va >> 32);
        cb0Words[i * 4 + 2] = static_cast<uint32_t>(sz64);
        cb0Words[i * 4 + 3] = static_cast<uint32_t>(sz64 >> 32);
    }
    // num_workgroups at NM_NAK_CB0_NUM_WG_OFFSET (512, dword 128).
    const uint32_t nwgBase = NM_NAK_CB0_NUM_WG_OFFSET / 4U;
    cb0Words[nwgBase + 0] = static_cast<uint32_t>(threadgroupsPerGrid.width);
    cb0Words[nwgBase + 1] = static_cast<uint32_t>(threadgroupsPerGrid.height);
    cb0Words[nwgBase + 2] = static_cast<uint32_t>(threadgroupsPerGrid.depth);
    cb0Words[nwgBase + 3] = 0U;
    const uint32_t csTexBase = NM_NAK_CB0_TEX_OFFSET / 4U;
    for (uint32_t i = 0; i < NM_NAK_CB0_MAX_TEX_SLOTS; ++i) {
        NNVTexture *t = _textures[i];
        if (!t) continue;
        const bool texWritable = (!stage || !stage->valid)
            ? ((t->_usage & MTLTextureUsageShaderWrite) != 0U)
            : ((stage->rwTexMask[i >> 6U] & (1ULL << (i & 63U))) != 0ULL);
        if (t->_bo.handle != 0) {
            if (_cmdBuf && texWritable) [_cmdBuf recordImportedBo:t->_bo];
            [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        cb0Words[csTexBase + i] = [t ensureHardwareTicSlotWithCmdBuf:_cmdBuf];
        nnv_write_cb0_uav_slot(cb0Words, i, t);
    }
    const uint32_t wgsBase = NM_NAK_CB0_WG_SIZE_OFFSET / 4U;
    cb0Words[wgsBase + 0] = lx;
    cb0Words[wgsBase + 1] = ly;
    cb0Words[wgsBase + 2] = lz;
    cb0Words[wgsBase + 3] = 0U;
    const uint32_t csSmpBase = NM_NAK_CB0_SAMPLER_OFFSET / 4U;
    for (uint32_t s = 0; s < 16U; ++s) {
        cb0Words[csSmpBase + s] = ((_samplers[s] && _samplers[s]->_tscIndex) ? _samplers[s]->_tscIndex : 1U) << 20U;
    }
    if (stage->inlineSamplerCount > 0U) {
        const uint32_t csInlBase = NM_NAK_CB0_INLINE_SAMPLER_OFFSET / 4U;
        memcpy(&cb0Words[csInlBase], stage->inlineTscShifted, stage->inlineSamplerCount * sizeof(uint32_t));
    }
    uint64_t totalSmem64 = stage->smemSizeB;
    for (uint32_t ti = 0U; ti < 32U; ++ti) {
        if (_tgMemLengths[ti] > 0U) {
            totalSmem64 = (totalSmem64 + 15ULL) & ~15ULL;
            totalSmem64 += static_cast<uint64_t>(_tgMemLengths[ti]);
        }
    }
    if (stage->imageblockSampleBytes > 0U) {
        uint32_t ibW = static_cast<uint32_t>(_imageblockWidth ? _imageblockWidth : lx);
        uint32_t ibH = static_cast<uint32_t>(_imageblockHeight ? _imageblockHeight : ly);
        uint64_t dynBase = (totalSmem64 + 15ULL) & ~15ULL;
        uint64_t ibBytes = static_cast<uint64_t>(ibW) * ibH * stage->imageblockSampleBytes;
        totalSmem64 = dynBase + ibBytes;
        // Imageblock metadata at NM_NAK_CB0_IMAGEBLOCK_OFFSET (1280, dword 320..323).
        const uint32_t ibBase = NM_NAK_CB0_IMAGEBLOCK_OFFSET / 4U;
        cb0Words[ibBase + 0] = ibW;
        cb0Words[ibBase + 1] = ibH;
        cb0Words[ibBase + 2] = static_cast<uint32_t>(dynBase);
        cb0Words[ibBase + 3] = 0U;
    }
    if (totalSmem64 > 163840ULL) {
        if (sCsGuardLogs.fetch_add(1U, std::memory_order_relaxed) < 16U) {
            nnv_klog("CS-GUARD smem fn=%.48s bytes=%llu", stage->fnName, (unsigned long long)totalSmem64);
        }
        return;
    }
    const uint32_t totalSmem = static_cast<uint32_t>(totalSmem64);
    uint32_t qmd[64];
    memcpy(qmd, stage->qmdWords, sizeof(qmd));
    // QMD v03.00 CTA_THREAD_DIMENSION0..2 (clc6c0qmd.h: MW(607:592), MW(623:608), MW(639:624)).
    qmd[18] = (qmd[18] & 0x0000FFFFU) | ((lx & 0xFFFFU) << 16U);
    qmd[19] = (ly & 0xFFFFU) | ((lz & 0xFFFFU) << 16U);
    if (totalSmem > 0U) {
        static constexpr uint32_t kGa10bSmemKb[] = {0U, 8U, 16U, 32U, 64U, 100U, 132U, 164U};
        uint32_t smemAligned = (totalSmem + 0xFFU) & ~0xFFU;
        uint32_t threads = lx * ly * lz;
        uint32_t warps = (threads + 31U) / 32U;
        uint32_t maxWarps = nnv_max_warps_for_gprs(stage->maxWarpsPerSm, stage->numGprs);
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
    const uint32_t barriers = (qmd[23] >> 27U) & 0x1FU;
    if (barriers > 16U) {
        if (sCsGuardLogs.fetch_add(1U, std::memory_order_relaxed) < 16U) {
            nnv_klog("CS-GUARD bar fn=%.48s bar=%u", stage->fnName, barriers);
        }
        return;
    }
    uint32_t words[128];
    uint32_t wordCount = 0;
    uint32_t clsComp = _state->_caps.class_compute ? _state->_caps.class_compute : kNnvClassCompute;
    uint32_t cls3d = _state->_caps.class_3d ? _state->_caps.class_3d : kNnvClass3d;
    if (_state->_ticPoolBo.gpuVa && _state->_tscPoolBo.gpuVa) {
        [_state syncPoolsForGpu];
    }
    uint32_t reqSlm = std::max(stage->slmSize,
                               (qmd[23] & 0x00FFFFFFU) + (qmd[50] & 0x00FFFFFFU));
    if (reqSlm > 0U || stage->crsSize > 0U) {
        if (_state->_slmBo.gpuVa != 0ULL) {
            uint64_t needPw = nnv_align_up(std::max<uint64_t>(0x1000ULL, static_cast<uint64_t>(reqSlm) * 32ULL + stage->crsSize), 0x200ULL);
            if (needPw > _state->_slmBytesPerWarp) {
                [_cmdBuf flushGrBatch];
            }
        }
        (void)[_state ensureSlmForBytesPerLane:reqSlm crsBytes:stage->crsSize];
        if (_state->_slmBo.gpuVa == 0ULL || _state->_slmBytesPerTpc == 0U) {
            if (sCsGuardLogs.fetch_add(1U, std::memory_order_relaxed) < 16U) {
                nnv_klog("CS-GUARD slm fn=%.48s reqSlm=%u crs=%u", stage->fnName, reqSlm, stage->crsSize);
            }
            return;
        }
    }
    NNVCommandBuffer *cb = _cmdBuf;
    if (cb) [cb ensureGrBatchState];
    const uint64_t ticGen = _state->_ticWriteGen.load(std::memory_order_acquire);
    const uint64_t tscGen = _state->_tscWriteGen.load(std::memory_order_acquire);
    int32_t rc = nnv_ffi_patch_and_encode_compute_qmd3_stateful(
        qmd, stage->codeBo.gpuVa,
        static_cast<uint32_t>(threadgroupsPerGrid.width),
        static_cast<uint32_t>(threadgroupsPerGrid.height),
        static_cast<uint32_t>(threadgroupsPerGrid.depth),
        cb0Va, NM_NAK_CB0_ROOT_SIZE_BYTES, qmdVa, clsComp, cls3d,
        _state->_slmBo.gpuVa,
        _state->_slmBo.gpuVa ? _state->_slmBo.bytes : 0ULL,
        _state->_slmBo.gpuVa ? _state->_slmBytesPerWarp : 0U,
        _state->_slmBo.gpuVa ? _state->_slmBytesPerTpc : 0U,
        _state->_ticPoolBo.gpuVa, _state->_ticPoolBo.gpuVa ? (_state->_ticPoolEntries - 1U) : 0U,
        _state->_tscPoolBo.gpuVa, _state->_tscPoolBo.gpuVa ? (_state->_tscPoolEntries - 1U) : 0U,
        0ULL, 0ULL,
        cb ? &cb->_grState : nullptr, ticGen, tscGen,
        words, 128, &wordCount);
    if (rc == 0 && wordCount > 0 && cb) {
        memcpy(qmdCpu, qmd, sizeof(qmd));
        __asm__ volatile("dsb sy" ::: "memory");
        if (nnv_debug_enabled()) {
            char opBuf[180];
            std::snprintf(opBuf, sizeof(opBuf), "CS %.32s g=%ux%ux%u tg=%ux%ux%u r=%u sm=%u slm=%u b=%u q17=%x q20=%x",
                          stage->fnName,
                          static_cast<uint32_t>(threadgroupsPerGrid.width),
                          static_cast<uint32_t>(threadgroupsPerGrid.height),
                          static_cast<uint32_t>(threadgroupsPerGrid.depth),
                          lx, ly, lz, stage->numGprs, totalSmem, reqSlm, barriers, qmd[17], qmd[20]);
            [_state setLastGrOp:opBuf];
        }
        uint32_t csHalfMask = qmdHalf | cb0Half;
        for (uint32_t i = 0; i < 32U; ++i) {
            if (_inlineVa[i] != 0ULL) csHalfMask |= _inlineHalfMask[i];
        }
        [cb appendGrWords:words count:wordCount
              uploadBytes:(256ULL + NM_NAK_CB0_ROOT_SIZE_BYTES)
           uploadHalfMask:csHalfMask];
        for (uint32_t i = 0; i < NM_NAK_CB0_MAX_BUF_SLOTS; ++i) {
            if (_inlineVa[i] == 0ULL && _buffers[i] && _buffers[i]->_bo.handle != 0U) {
                const bool bufW = !stage->valid || ((stage->rwBufMask & (1U << i)) != 0U);
                [cb recordReadBoHandle:_buffers[i]->_bo.handle];
                if (bufW) [cb recordWrittenBoHandle:_buffers[i]->_bo.handle];
            }
        }
        for (uint32_t i = 0; i < NM_NAK_CB0_MAX_TEX_SLOTS; ++i) {
            if (!_textures[i]) continue;
            NNVTexture *rt = [_textures[i] rootTexture];
            const uint32_t th = rt ? rt->_bo.handle : _textures[i]->_bo.handle;
            const bool texWritable = (!stage || !stage->valid)
                ? ((_textures[i]->_usage & MTLTextureUsageShaderWrite) != 0U)
                : ((stage->rwTexMask[i >> 6U] & (1ULL << (i & 63U))) != 0ULL);
            if (th != 0U) {
                [cb recordReadBoHandle:th];
                if (texWritable) [cb recordWrittenBoHandle:th];
            }
            if (texWritable) {
                [_textures[i] markModified];
                if (__builtin_expect(_textures[i]->_hasIosurfaceBacking && _textures[i]->_isXr10Shadow, 0)) {
                    [cb recordXr10WritebackTexture:_textures[i]];
                }
            }
        }
        if (!nnv_demand_barrier_enabled()) {
            [cb emitInBandGrBarrier];
        }
    }
}
- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (threadsPerGrid.width == 0U || threadsPerGrid.height == 0U || threadsPerGrid.depth == 0U ||
        threadsPerThreadgroup.width == 0U || threadsPerThreadgroup.height == 0U || threadsPerThreadgroup.depth == 0U) {
        return;
    }
    MTLSize tg = {
        (threadsPerGrid.width + std::max<NSUInteger>(1, threadsPerThreadgroup.width) - 1) / std::max<NSUInteger>(1, threadsPerThreadgroup.width),
        (threadsPerGrid.height + std::max<NSUInteger>(1, threadsPerThreadgroup.height) - 1) / std::max<NSUInteger>(1, threadsPerThreadgroup.height),
        (threadsPerGrid.depth + std::max<NSUInteger>(1, threadsPerThreadgroup.depth) - 1) / std::max<NSUInteger>(1, threadsPerThreadgroup.depth),
    };
    [self dispatchThreadgroups:tg threadsPerThreadgroup:threadsPerThreadgroup];
}
- (void)updateFence:(id<MTLFence>)fence {}
- (void)waitForFence:(id<MTLFence>)fence {}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if (!_state || !resource) return;
    if (_cmdBuf) [_cmdBuf retainObj:resource];
    if ([resource isKindOfClass:[NNVTexture class]]) {
        NNVTexture *t = (NNVTexture *)resource;
        if (__builtin_expect(t->_hasIosurfaceBacking, 0)) {
            if (t->_ycbcrSourceY) nnv_refresh_ycbcr_rgb_texture(t, _cmdBuf, [self liveInlineHalfMask]);
            else if (t->_isXr10Shadow && (usage & MTLResourceUsageRead)) [t ensureXr10ShadowUploadedWithCmdBuf:_cmdBuf];
        }
        NNVTexture *root = [t rootTexture];
        uint32_t h = root ? root->_bo.handle : t->_bo.handle;
        if (t->_bo.handle != 0) {
            if (_cmdBuf && (usage & MTLResourceUsageWrite)) [_cmdBuf recordImportedBo:t->_bo];
            [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        if (h != 0U && _cmdBuf) {
            const bool w = (usage & MTLResourceUsageWrite) != 0U;
            if (!nnv_demand_barrier_enabled() ||
                (w ? [_cmdBuf hasWriteHazardForBo:h] : [_cmdBuf hasReadHazardForBo:h])) {
                [_cmdBuf emitInBandGrBarrier];
            }
            if (usage & MTLResourceUsageRead) [_cmdBuf recordReadBoHandle:h];
            if (w) [_cmdBuf recordWrittenBoHandle:h];
        }
        if (usage & MTLResourceUsageRead) (void)[t ensureHardwareTicSlotWithCmdBuf:_cmdBuf];
        if (usage & MTLResourceUsageWrite) {
            [t markModified];
            if (__builtin_expect(t->_hasIosurfaceBacking && t->_isXr10Shadow, 0) && _cmdBuf) {
                [_cmdBuf recordXr10WritebackTexture:t];
            }
        }
    } else if ([resource isKindOfClass:[NNVBuffer class]]) {
        NNVBuffer *b = (NNVBuffer *)resource;
        if (b->_bo.handle != 0) {
            if (_cmdBuf && (usage & MTLResourceUsageWrite)) [_cmdBuf recordImportedBo:b->_bo];
            [_state syncBo:&b->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            if (_cmdBuf) {
                const bool w = (usage & MTLResourceUsageWrite) != 0U;
                if (!nnv_demand_barrier_enabled() ||
                    (w ? [_cmdBuf hasWriteHazardForBo:b->_bo.handle] : [_cmdBuf hasReadHazardForBo:b->_bo.handle])) {
                    [_cmdBuf emitInBandGrBarrier];
                }
                if (usage & MTLResourceUsageRead) [_cmdBuf recordReadBoHandle:b->_bo.handle];
                if (w) [_cmdBuf recordWrittenBoHandle:b->_bo.handle];
            }
        }
    }
}
- (void)useResources:(const id<MTLResource> *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    for (NSUInteger i = 0; i < count; ++i) [self useResource:(resources ? resources[i] : nil) usage:usage];
}
- (void)useHeap:(id<MTLHeap>)heap {
    if (!_state || ![heap isKindOfClass:[NNVHeap class]]) return;
    NNVHeap *h = (NNVHeap *)heap;
    if (_cmdBuf) [_cmdBuf retainObj:h];
    if (h->_bo.handle != 0) {
        if (_cmdBuf) {
            [_cmdBuf recordImportedBo:h->_bo];
            if (!nnv_demand_barrier_enabled() || [_cmdBuf hasWriteHazardForBo:h->_bo.handle]) {
                [_cmdBuf emitInBandGrBarrier];
            }
            [_cmdBuf recordReadBoHandle:h->_bo.handle];
            [_cmdBuf recordWrittenBoHandle:h->_bo.handle];
        }
        [_state syncBo:&h->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
    }
}
- (void)useHeaps:(const id<MTLHeap> *)heaps count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; ++i) [self useHeap:(heaps ? heaps[i] : nil)];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    if (_ended || !_cmdBuf || !_state || !_state->_hasGrCh) return;
    [_cmdBuf emitInBandGrBarrier];
}
- (void)memoryBarrierWithResources:(const id<MTLResource> *)resources count:(NSUInteger)count {
    (void)resources;
    if (count == 0U) return;
    [self memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string {}
- (void)dealloc {
    if (!_ended && _cmdBuf) {
        _ended = true;
        [_cmdBuf _endActiveEncoder];
    }
}
- (void)endEncoding {
    if (_ended) return;
    _ended = true;
    struct NnvComputeEncGuard {
        __weak NNVCommandBuffer *cb;
        ~NnvComputeEncGuard() {
            NNVCommandBuffer *strong = cb;
            if (strong) [strong _endActiveEncoder];
        }
    } encGuard{_cmdBuf};
    if (_cmdBuf && !nnv_pass_batch_enabled()) [_cmdBuf flushGrBatch];
}
@end

@implementation NNVBlitCommandEncoder
+ (const char *)nnvRefClass { return "IOGPUMetalBlitCommandEncoder"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLBlitCommandEncoder"; }
- (instancetype)initWithCommandBuffer:(NNVCommandBuffer *)cb {
    self = [super init];
    if (self) {
        _cmdBuf = cb;
        _state = cb ? cb->_state : nil;
        if (_cmdBuf) [_cmdBuf _beginActiveEncoder];
    }
    return self;
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset size:(NSUInteger)size {
    if (![sourceBuffer isKindOfClass:[NNVBuffer class]] || ![destinationBuffer isKindOfClass:[NNVBuffer class]] || size == 0) return;
    static constexpr NSUInteger kMaxBlitChunk = 256ULL * 1024ULL * 1024ULL;
    if (size > kMaxBlitChunk) {
        // Chunk multi-GB copies into 256 MiB dispatches so compute uint32 indices & CE 32-bit length never overflow.
        NSUInteger copied = 0;
        while (copied < size) {
            NSUInteger chunk = std::min<NSUInteger>(kMaxBlitChunk, size - copied);
            [self copyFromBuffer:sourceBuffer sourceOffset:(sourceOffset + copied)
                        toBuffer:destinationBuffer destinationOffset:(destinationOffset + copied)
                            size:chunk];
            copied += chunk;
        }
        return;
    }
    NNVBuffer *src = (NNVBuffer *)sourceBuffer;
    NNVBuffer *dst = (NNVBuffer *)destinationBuffer;
    if (_cmdBuf) {
        [_cmdBuf retainObj:src];
        [_cmdBuf retainObj:dst];
    }
    if (_state && _state->_hasGrCh && _cmdBuf && src->_bo.gpuVa && dst->_bo.gpuVa &&
        size >= (256ULL * 1024ULL) && size <= (256ULL * 1024ULL * 1024ULL) &&
        ((src->_boOffset + sourceOffset) & 15ULL) == 0ULL &&
        ((dst->_boOffset + destinationOffset) & 15ULL) == 0ULL &&
        (size & 15ULL) == 0ULL) {
        const bool overlaps =
            (src->_bo.gpuVa == dst->_bo.gpuVa) &&
            ((src->_boOffset + sourceOffset) < (dst->_boOffset + destinationOffset + size)) &&
            ((dst->_boOffset + destinationOffset) < (src->_boOffset + sourceOffset + size));
        id<MTLComputePipelineState> copyPso = overlaps ? nil : [_state blitCopyPsoIfReady];
        if (copyPso) {
            // Single GA10B LCE2 tops out at ~70 GB/s rd+wr; dispatch across all 16 SMs on GR0
            // using 128-bit uint4 x4 unrolled loads/stores (~150-180 GB/s) with 0 GR<->CE stall.
            NNVComputeCommandEncoder *cenc = [[NNVComputeCommandEncoder alloc] initWithCommandBuffer:_cmdBuf];
            [cenc setComputePipelineState:copyPso];
            [cenc setBuffer:src offset:sourceOffset atIndex:0];
            [cenc setBuffer:dst offset:destinationOffset atIndex:1];
            const uint32_t n4 = static_cast<uint32_t>(size >> 4);
            [cenc setBytes:&n4 length:sizeof(n4) atIndex:2];
            const uint32_t groups = (n4 + 1023U) / 1024U;
            [cenc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [cenc endEncoding];
            return;
        }
    }
    if (_state && _state->_hasCeCh && _cmdBuf && src->_bo.gpuVa && dst->_bo.gpuVa) {
        if (src->_bo.handle != 0) {
            [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        if (dst->_bo.handle != 0) {
            [_cmdBuf recordImportedBo:dst->_bo];
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        uint64_t srcVa = src->_bo.gpuVa + src->_boOffset + sourceOffset;
        uint64_t dstVa = dst->_bo.gpuVa + dst->_boOffset + destinationOffset;
        uint32_t len32 = static_cast<uint32_t>(size);
        if ([_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
            return nnv_ffi_encode_ce_obj_copy_and_sem64(
                words, 96, clsCe, srcVa, dstVa, len32, semVa, semVal, outCount) == 0;
        }]) {
            return;
        }
    }
    void *s = [src contents];
    void *d = [dst contents];
    if (s && d) {
        if (_cmdBuf) [_cmdBuf flushGrBatch];
        if (_state) [_state waitAllPendingTimeoutMs:500U];
        if (_state && src->_bo.handle != 0) [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
        memcpy(static_cast<uint8_t *>(d) + destinationOffset, static_cast<const uint8_t *>(s) + sourceOffset, size);
        if (_state && dst->_bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
    }
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    if (![buffer isKindOfClass:[NNVBuffer class]] || range.length == 0) return;
    static constexpr NSUInteger kMaxFillChunk = 256ULL * 1024ULL * 1024ULL;
    if (range.length > kMaxFillChunk) {
        NSUInteger filled = 0;
        while (filled < range.length) {
            NSUInteger chunk = std::min<NSUInteger>(kMaxFillChunk, range.length - filled);
            [self fillBuffer:buffer range:NSMakeRange(range.location + filled, chunk) value:value];
            filled += chunk;
        }
        return;
    }
    NNVBuffer *dst = (NNVBuffer *)buffer;
    if (_cmdBuf) [_cmdBuf retainObj:dst];
    if (_state && _state->_hasCeCh && dst->_bo.gpuVa && range.length >= 4U) {
        NSUInteger headOff = range.location;
        NSUInteger headLen = (4U - (headOff & 3U)) & 3U;
        if (headLen > range.length) headLen = range.length;
        NSUInteger midOff = headOff + headLen;
        NSUInteger midLen = (range.length - headLen) & ~static_cast<NSUInteger>(3U);
        NSUInteger tailOff = midOff + midLen;
        NSUInteger tailLen = range.length - headLen - midLen;
        void *dcpu = ((headLen || tailLen) ? [dst contents] : nullptr);
        if (dcpu && (headLen || tailLen)) {
            if (_cmdBuf) [_cmdBuf flushGrBatch];
            [_state waitAllPendingTimeoutMs:500U];
            if (headLen) memset(static_cast<uint8_t *>(dcpu) + headOff, value, headLen);
            if (tailLen) memset(static_cast<uint8_t *>(dcpu) + tailOff, value, tailLen);
            __asm__ volatile("dsb sy" ::: "memory");
        }
        if (midLen > 0U && ((!headLen && !tailLen) || dcpu != nullptr) && _cmdBuf) {
            if (dst->_bo.handle != 0) {
                [_cmdBuf recordImportedBo:dst->_bo];
                [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            uint32_t pat = static_cast<uint32_t>(value) * 0x01010101U;
            uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
            uint64_t dstVa = dst->_bo.gpuVa + dst->_boOffset + midOff;
            uint32_t midLen32 = static_cast<uint32_t>(midLen);
            if ([_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
                return nnv_ffi_encode_ce_obj_fill_and_sem64(
                    words, 96, clsCe, dstVa, midLen32, pat, semVa, semVal, outCount) == 0;
            }]) {
                return;
            }
        }
    }
    void *d = [dst contents];
    if (d) {
        if (_cmdBuf) [_cmdBuf flushGrBatch];
        if (_state) [_state waitAllPendingTimeoutMs:500U];
        memset(static_cast<uint8_t *>(d) + range.location, value, range.length);
        if (_state && dst->_bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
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
    if (__builtin_expect(src->_hasIosurfaceBacking, 0)) {
        if (src->_ycbcrSourceY) nnv_refresh_ycbcr_rgb_texture(src, _cmdBuf);
        else if (src->_isXr10Shadow) [src ensureXr10ShadowUploadedWithCmdBuf:_cmdBuf];
    }
    if (_cmdBuf) {
        [_cmdBuf retainObj:src];
        [_cmdBuf retainObj:dst];
    }
    const bool isBc = nnv_is_bc_format(src->_pixelFormat);
    const uint32_t bpp = nnv_bytes_per_pixel(src->_pixelFormat);
    const uint32_t rowBytes = nnv_row_bytes_for_mip(src->_pixelFormat, sourceSize.width);
    const uint32_t rows = nnv_row_count_for_mip(src->_pixelFormat, sourceSize.height);
    const uint32_t srcOX = isBc ? static_cast<uint32_t>((sourceOrigin.x / 4U) * bpp) : static_cast<uint32_t>(sourceOrigin.x * bpp);
    const uint32_t srcOY = isBc ? static_cast<uint32_t>(sourceOrigin.y / 4U) : static_cast<uint32_t>(sourceOrigin.y);
    const uint32_t dstOX = isBc ? static_cast<uint32_t>((destinationOrigin.x / 4U) * bpp) : static_cast<uint32_t>(destinationOrigin.x * bpp);
    const uint32_t dstOY = isBc ? static_cast<uint32_t>(destinationOrigin.y / 4U) : static_cast<uint32_t>(destinationOrigin.y);
    NSUInteger depth = sourceSize.depth ? sourceSize.depth : 1U;
    if (rowBytes == 0 || rows == 0) return;

    uint32_t srcPitch = [src rowBytesForLevel:sourceLevel];
    uint32_t dstPitch = [dst rowBytesForLevel:destinationLevel];
    uint32_t srcRows = nnv_row_count_for_mip(src->_pixelFormat, std::max<NSUInteger>(1, src->_height >> sourceLevel));
    uint32_t dstRows = nnv_row_count_for_mip(dst->_pixelFormat, std::max<NSUInteger>(1, dst->_height >> destinationLevel));
    uint64_t srcVaBase = [src gpuVaForLevel:sourceLevel slice:sourceSlice];
    uint64_t dstVaBase = [dst gpuVaForLevel:destinationLevel slice:destinationSlice];
    if (_state && _state->_hasCeCh && _cmdBuf && srcVaBase != 0 && dstVaBase != 0) {
        if (src->_bo.handle != 0) {
            [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        if (dst->_bo.handle != 0) {
            [_cmdBuf recordImportedBo:dst->_bo];
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        bool allOk = true;
        if (src->_isBlockLinear || dst->_isBlockLinear) {
            const NSUInteger srcAbs = std::min<NSUInteger>(15, src->_baseLevel + sourceLevel);
            const NSUInteger dstAbs = std::min<NSUInteger>(15, dst->_baseLevel + destinationLevel);
            const uint64_t srcPlaneStride = static_cast<uint64_t>(srcPitch) *
                                            (src->_isBlockLinear ? src->_mipAlignedRows[srcAbs] : srcRows);
            const uint64_t dstPlaneStride = static_cast<uint64_t>(dstPitch) *
                                            (dst->_isBlockLinear ? dst->_mipAlignedRows[dstAbs] : dstRows);
            NSUInteger zBase = 0U;
            while (zBase < depth) {
                const uint32_t batchCnt = static_cast<uint32_t>(std::min<NSUInteger>(16U, depth - zBase));
                NnvCeBlCopyDesc descs[16] = {};
                for (uint32_t bi = 0U; bi < batchCnt; ++bi) {
                    const NSUInteger z = zBase + bi;
                    NnvCeBlCopyDesc &d = descs[bi];
                    d.src_va = srcVaBase + (sourceOrigin.z + z) * srcPlaneStride;
                    d.src_pitch = srcPitch;
                    d.src_is_bl = src->_isBlockLinear ? 1 : 0;
                    d.src_height = src->_isBlockLinear ? src->_mipAlignedRows[srcAbs] : srcRows;
                    d.dst_va = dstVaBase + (destinationOrigin.z + z) * dstPlaneStride;
                    d.dst_pitch = dstPitch;
                    d.dst_is_bl = dst->_isBlockLinear ? 1 : 0;
                    d.dst_height = dst->_isBlockLinear ? dst->_mipAlignedRows[dstAbs] : dstRows;
                    d.row_bytes = rowBytes;
                    d.rows = rows;
                    d.gob_h_log2 = src->_isBlockLinear ? src->_mipGobHLog2[srcAbs] : 0U;
                    d.dst_gob_h_log2_plus1 = dst->_isBlockLinear ? (dst->_mipGobHLog2[dstAbs] + 1U) : 1U;
                    d.src_origin_x_bytes = srcOX;
                    d.src_origin_y = srcOY;
                    d.dst_origin_x_bytes = dstOX;
                    d.dst_origin_y = dstOY;
                }
                const NnvCeBlCopyDesc *descPtr = descs;
                if (![_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
                    return nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                        words, 512, clsCe, descPtr, batchCnt, semVa, semVal, outCount) == 0;
                }]) {
                    allOk = false;
                    break;
                }
                zBase += batchCnt;
            }
        } else {
            for (NSUInteger z = 0; z < depth; ++z) {
                uint64_t sOff = (sourceOrigin.z + z) * static_cast<uint64_t>(srcPitch) * srcRows +
                                static_cast<uint64_t>(srcOY) * srcPitch + srcOX;
                uint64_t dOff = (destinationOrigin.z + z) * static_cast<uint64_t>(dstPitch) * dstRows +
                                static_cast<uint64_t>(dstOY) * dstPitch + dstOX;
                uint64_t srcVa = srcVaBase + sOff;
                uint64_t dstVa = dstVaBase + dOff;
                if (![_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
                    return nnv_ffi_encode_ce_copy_2d_and_sem64(
                        words, 96, clsCe, srcVa, srcPitch, dstVa, dstPitch,
                        rowBytes, rows, semVa, semVal, outCount) == 0;
                }]) {
                    allOk = false;
                    break;
                }
            }
        }
        if (allOk) {
            [dst markModified];
            if (__builtin_expect(dst->_hasIosurfaceBacking && dst->_isXr10Shadow, 0) && _cmdBuf) {
                [_cmdBuf recordXr10WritebackTexture:dst];
            }
            return;
        }
    }
    if (src->_cpuBase && dst->_cpuBase) {
        if (_cmdBuf) [_cmdBuf flushGrBatch];
        if (_state) [_state waitAllPendingTimeoutMs:500U];
        if (_state && src->_bo.handle != 0) [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
        const uint8_t *sp = static_cast<const uint8_t *>(src->_cpuBase) + [src byteOffsetForLevel:sourceLevel slice:sourceSlice];
        uint8_t *dp = static_cast<uint8_t *>(dst->_cpuBase) + [dst byteOffsetForLevel:destinationLevel slice:destinationSlice];
        for (NSUInteger z = 0; z < depth; ++z) {
            const uint8_t *si = sp + (sourceOrigin.z + z) * static_cast<uint64_t>(srcPitch) * srcRows;
            uint8_t *di = dp + (destinationOrigin.z + z) * static_cast<uint64_t>(dstPitch) * dstRows;
            for (uint32_t y = 0; y < rows; ++y) {
                memcpy(di + (dstOY + y) * dstPitch + dstOX,
                       si + (srcOY + y) * srcPitch + srcOX,
                       rowBytes);
            }
        }
        if (_state && dst->_bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        [dst markModified];
        [dst refreshTicIfAllocated];
        if (__builtin_expect(dst->_hasIosurfaceBacking && dst->_isXr10Shadow, 0) && _cmdBuf) {
            [_cmdBuf recordXr10WritebackTexture:dst];
        }
    }
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin {
    if (![sourceBuffer isKindOfClass:[NNVBuffer class]] || ![destinationTexture isKindOfClass:[NNVTexture class]]) return;
    NNVBuffer *src = (NNVBuffer *)sourceBuffer;
    NNVTexture *dst = (NNVTexture *)destinationTexture;
    if (_cmdBuf) {
        [_cmdBuf retainObj:src];
        [_cmdBuf retainObj:dst];
    }
    const bool isBc = nnv_is_bc_format(dst->_pixelFormat);
    const bool isXr10Dst = nnv_is_xr10_mtl_format(dst->_pixelFormat);
    const uint32_t bpp = nnv_bytes_per_pixel(dst->_pixelFormat);
    const uint32_t callerBpp = isXr10Dst ? nnv_xr10_bytes_per_pixel(static_cast<uint16_t>(dst->_pixelFormat)) : bpp;
    const uint32_t rowBytes = isXr10Dst
        ? static_cast<uint32_t>(sourceSize.width * callerBpp)
        : nnv_row_bytes_for_mip(dst->_pixelFormat, sourceSize.width);
    const uint32_t rows = nnv_row_count_for_mip(dst->_pixelFormat, sourceSize.height);
    const uint32_t dstOX = isBc ? static_cast<uint32_t>((destinationOrigin.x / 4U) * bpp) : static_cast<uint32_t>(destinationOrigin.x * bpp);
    const uint32_t dstOY = isBc ? static_cast<uint32_t>(destinationOrigin.y / 4U) : static_cast<uint32_t>(destinationOrigin.y);
    NSUInteger depth = sourceSize.depth ? sourceSize.depth : 1U;
    if (rowBytes == 0 || rows == 0) return;
    uint32_t srcPitch = sourceBytesPerRow ? static_cast<uint32_t>(sourceBytesPerRow) : rowBytes;
    uint32_t dstPitch = [dst rowBytesForLevel:destinationLevel];
    uint32_t dstRows = nnv_row_count_for_mip(dst->_pixelFormat, std::max<NSUInteger>(1, dst->_height >> destinationLevel));
    uint64_t dstVaBase = [dst gpuVaForLevel:destinationLevel slice:destinationSlice];
    uint64_t srcImgStride = sourceBytesPerImage ? sourceBytesPerImage : (static_cast<uint64_t>(srcPitch) * rows);
    if (!isXr10Dst && _state && _state->_hasCeCh && _cmdBuf && src->_bo.gpuVa != 0 && dstVaBase != 0) {
        if (src->_bo.handle != 0) {
            [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        if (dst->_bo.handle != 0) {
            [_cmdBuf recordImportedBo:dst->_bo];
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        bool allOk = true;
        if (dst->_isBlockLinear) {
            const NSUInteger dstAbs = std::min<NSUInteger>(15, dst->_baseLevel + destinationLevel);
            const uint64_t dstPlaneStride = static_cast<uint64_t>(dstPitch) * dst->_mipAlignedRows[dstAbs];
            NSUInteger zBase = 0U;
            while (zBase < depth) {
                const uint32_t batchCnt = static_cast<uint32_t>(std::min<NSUInteger>(16U, depth - zBase));
                NnvCeBlCopyDesc descs[16] = {};
                for (uint32_t bi = 0U; bi < batchCnt; ++bi) {
                    const NSUInteger z = zBase + bi;
                    NnvCeBlCopyDesc &d = descs[bi];
                    d.src_va = src->_bo.gpuVa + src->_boOffset + sourceOffset + z * srcImgStride;
                    d.src_pitch = srcPitch;
                    d.src_is_bl = 0;
                    d.src_height = rows;
                    d.dst_va = dstVaBase + (destinationOrigin.z + z) * dstPlaneStride;
                    d.dst_pitch = dstPitch;
                    d.dst_is_bl = 1;
                    d.dst_height = dst->_mipAlignedRows[dstAbs];
                    d.row_bytes = rowBytes;
                    d.rows = rows;
                    d.gob_h_log2 = 0U;
                    d.dst_gob_h_log2_plus1 = dst->_mipGobHLog2[dstAbs] + 1U;
                    d.src_origin_x_bytes = 0U;
                    d.src_origin_y = 0U;
                    d.dst_origin_x_bytes = dstOX;
                    d.dst_origin_y = dstOY;
                }
                const NnvCeBlCopyDesc *descPtr = descs;
                if (![_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
                    return nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                        words, 512, clsCe, descPtr, batchCnt, semVa, semVal, outCount) == 0;
                }]) {
                    allOk = false;
                    break;
                }
                zBase += batchCnt;
            }
        } else {
            for (NSUInteger z = 0; z < depth; ++z) {
                uint64_t dOff = (destinationOrigin.z + z) * static_cast<uint64_t>(dstPitch) * dstRows +
                                static_cast<uint64_t>(dstOY) * dstPitch + dstOX;
                uint64_t srcVa = src->_bo.gpuVa + src->_boOffset + sourceOffset + z * srcImgStride;
                uint64_t dstVa = dstVaBase + dOff;
                if (![_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
                    return nnv_ffi_encode_ce_copy_2d_and_sem64(
                        words, 96, clsCe, srcVa, srcPitch, dstVa, dstPitch,
                        rowBytes, rows, semVa, semVal, outCount) == 0;
                }]) {
                    allOk = false;
                    break;
                }
            }
        }
        if (allOk) {
            [dst markModified];
            return;
        }
    }
    const uint8_t *scpu = static_cast<const uint8_t *>([src contents]);
    if (scpu && dst->_cpuBase) {
        if (_cmdBuf) [_cmdBuf flushGrBatch];
        if (_state) [_state waitAllPendingTimeoutMs:500U];
        if (_state && src->_bo.handle != 0) [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
        uint8_t *dp = static_cast<uint8_t *>(dst->_cpuBase) + [dst byteOffsetForLevel:destinationLevel slice:destinationSlice];
        for (NSUInteger z = 0; z < depth; ++z) {
            const uint8_t *si = scpu + sourceOffset + z * srcImgStride;
            uint8_t *di = dp + (destinationOrigin.z + z) * static_cast<uint64_t>(dstPitch) * dstRows;
            for (uint32_t y = 0; y < rows; ++y) {
                if (isXr10Dst) {
                    nnv_xr10_unpack_row(reinterpret_cast<uint16_t *>(di + (dstOY + y) * dstPitch + dstOX),
                                        si + static_cast<uint64_t>(y) * srcPitch,
                                        static_cast<size_t>(sourceSize.width),
                                        static_cast<uint16_t>(dst->_pixelFormat));
                } else {
                    memcpy(di + (dstOY + y) * dstPitch + dstOX, si + static_cast<uint64_t>(y) * srcPitch, rowBytes);
                }
            }
        }
        if (_state && dst->_bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        [dst markModified];
        [dst refreshTicIfAllocated];
        if (__builtin_expect(dst->_hasIosurfaceBacking && dst->_isXr10Shadow, 0) && _cmdBuf) {
            [_cmdBuf recordXr10WritebackTexture:dst];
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
    if (__builtin_expect(src->_hasIosurfaceBacking, 0)) {
        if (src->_ycbcrSourceY) nnv_refresh_ycbcr_rgb_texture(src, _cmdBuf);
        else if (src->_isXr10Shadow) [src ensureXr10ShadowUploadedWithCmdBuf:_cmdBuf];
    }
    if (_cmdBuf) {
        [_cmdBuf retainObj:src];
        [_cmdBuf retainObj:dst];
    }
    const bool isBc = nnv_is_bc_format(src->_pixelFormat);
    const bool isXr10Src = nnv_is_xr10_mtl_format(src->_pixelFormat);
    const uint32_t bpp = nnv_bytes_per_pixel(src->_pixelFormat);
    const uint32_t callerBpp = isXr10Src ? nnv_xr10_bytes_per_pixel(static_cast<uint16_t>(src->_pixelFormat)) : bpp;
    const uint32_t rowBytes = isXr10Src
        ? static_cast<uint32_t>(sourceSize.width * callerBpp)
        : nnv_row_bytes_for_mip(src->_pixelFormat, sourceSize.width);
    const uint32_t rows = nnv_row_count_for_mip(src->_pixelFormat, sourceSize.height);
    const uint32_t srcOX = isBc ? static_cast<uint32_t>((sourceOrigin.x / 4U) * bpp) : static_cast<uint32_t>(sourceOrigin.x * bpp);
    const uint32_t srcOY = isBc ? static_cast<uint32_t>(sourceOrigin.y / 4U) : static_cast<uint32_t>(sourceOrigin.y);
    NSUInteger depth = sourceSize.depth ? sourceSize.depth : 1U;
    if (rowBytes == 0 || rows == 0) return;
    uint32_t srcPitch = [src rowBytesForLevel:sourceLevel];
    uint32_t dstPitch = destinationBytesPerRow ? static_cast<uint32_t>(destinationBytesPerRow) : rowBytes;
    uint32_t srcRows = nnv_row_count_for_mip(src->_pixelFormat, std::max<NSUInteger>(1, src->_height >> sourceLevel));
    uint64_t srcVaBase = [src gpuVaForLevel:sourceLevel slice:sourceSlice];
    uint64_t dstImgStride = destinationBytesPerImage ? destinationBytesPerImage : (static_cast<uint64_t>(dstPitch) * rows);
    if (!isXr10Src && _state && _state->_hasCeCh && _cmdBuf && srcVaBase != 0 && dst->_bo.gpuVa != 0) {
        if (src->_bo.handle != 0) {
            [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        if (dst->_bo.handle != 0) {
            [_cmdBuf recordImportedBo:dst->_bo];
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
        uint32_t clsCe = _state->_caps.class_copy ? _state->_caps.class_copy : kNnvClassCopy;
        bool allOk = true;
        if (src->_isBlockLinear) {
            const NSUInteger srcAbs = std::min<NSUInteger>(15, src->_baseLevel + sourceLevel);
            const uint64_t srcPlaneStride = static_cast<uint64_t>(srcPitch) * src->_mipAlignedRows[srcAbs];
            NSUInteger zBase = 0U;
            while (zBase < depth) {
                const uint32_t batchCnt = static_cast<uint32_t>(std::min<NSUInteger>(16U, depth - zBase));
                NnvCeBlCopyDesc descs[16] = {};
                for (uint32_t bi = 0U; bi < batchCnt; ++bi) {
                    const NSUInteger z = zBase + bi;
                    NnvCeBlCopyDesc &d = descs[bi];
                    d.src_va = srcVaBase + (sourceOrigin.z + z) * srcPlaneStride;
                    d.src_pitch = srcPitch;
                    d.src_is_bl = 1;
                    d.src_height = src->_mipAlignedRows[srcAbs];
                    d.dst_va = dst->_bo.gpuVa + dst->_boOffset + destinationOffset + z * dstImgStride;
                    d.dst_pitch = dstPitch;
                    d.dst_is_bl = 0;
                    d.dst_height = rows;
                    d.row_bytes = rowBytes;
                    d.rows = rows;
                    d.gob_h_log2 = src->_mipGobHLog2[srcAbs];
                    d.dst_gob_h_log2_plus1 = 1U;
                    d.src_origin_x_bytes = srcOX;
                    d.src_origin_y = srcOY;
                    d.dst_origin_x_bytes = 0U;
                    d.dst_origin_y = 0U;
                }
                const NnvCeBlCopyDesc *descPtr = descs;
                if (![_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
                    return nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                        words, 512, clsCe, descPtr, batchCnt, semVa, semVal, outCount) == 0;
                }]) {
                    allOk = false;
                    break;
                }
                zBase += batchCnt;
            }
        } else {
            for (NSUInteger z = 0; z < depth; ++z) {
                uint64_t sOff = (sourceOrigin.z + z) * static_cast<uint64_t>(srcPitch) * srcRows +
                                static_cast<uint64_t>(srcOY) * srcPitch + srcOX;
                uint64_t srcVa = srcVaBase + sOff;
                uint64_t dstVa = dst->_bo.gpuVa + dst->_boOffset + destinationOffset + z * dstImgStride;
                if (![_cmdBuf submitCeWithEncoder:^bool(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount) {
                    return nnv_ffi_encode_ce_copy_2d_and_sem64(
                        words, 96, clsCe, srcVa, srcPitch, dstVa, dstPitch,
                        rowBytes, rows, semVa, semVal, outCount) == 0;
                }]) {
                    allOk = false;
                    break;
                }
            }
        }
        if (allOk) return;
    }
    uint8_t *dcpu = static_cast<uint8_t *>([dst contents]);
    if (src->_cpuBase && dcpu) {
        if (_cmdBuf) [_cmdBuf flushGrBatch];
        if (_state) [_state waitAllPendingTimeoutMs:500U];
        if (_state && src->_bo.handle != 0) [_state syncBo:&src->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
        const uint8_t *sp = static_cast<const uint8_t *>(src->_cpuBase) + [src byteOffsetForLevel:sourceLevel slice:sourceSlice];
        for (NSUInteger z = 0; z < depth; ++z) {
            const uint8_t *si = sp + (sourceOrigin.z + z) * static_cast<uint64_t>(srcPitch) * srcRows;
            uint8_t *di = dcpu + destinationOffset + z * dstImgStride;
            for (uint32_t y = 0; y < rows; ++y) {
                if (isXr10Src) {
                    nnv_xr10_pack_row(di + static_cast<uint64_t>(y) * dstPitch,
                                      reinterpret_cast<const uint16_t *>(si + (srcOY + y) * srcPitch + srcOX),
                                      static_cast<size_t>(sourceSize.width),
                                      static_cast<uint16_t>(src->_pixelFormat));
                } else {
                    memcpy(di + static_cast<uint64_t>(y) * dstPitch, si + (srcOY + y) * srcPitch + srcOX, rowBytes);
                }
            }
        }
        if (_state && dst->_bo.handle != 0) {
            __asm__ volatile("dsb sy" ::: "memory");
            [_state syncBo:&dst->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
        }
    }
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage options:(MTLBlitOption)options {
    (void)options;
    [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel sourceOrigin:sourceOrigin sourceSize:sourceSize toBuffer:destinationBuffer destinationOffset:destinationOffset destinationBytesPerRow:destinationBytesPerRow destinationBytesPerImage:destinationBytesPerImage];
}
- (void)synchronizeResource:(id<MTLResource>)resource {
    if (!resource) return;
    if (_cmdBuf) {
        [_cmdBuf retainObj:resource];
        if ([resource isKindOfClass:[NNVTexture class]]) {
            NNVTexture *t = (NNVTexture *)resource;
            if (t->_bo.handle != 0) [_cmdBuf recordImportedBo:t->_bo];
        } else if ([resource isKindOfClass:[NNVBuffer class]]) {
            NNVBuffer *b = (NNVBuffer *)resource;
            if (b->_bo.handle != 0) [_cmdBuf recordImportedBo:b->_bo];
        }
        return;
    }
    if (_state) [_state waitAllPendingTimeoutMs:500U];
    if ([resource isKindOfClass:[NNVTexture class]]) {
        NNVTexture *t = (NNVTexture *)resource;
        if (_state && t->_bo.handle != 0) [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
    } else if ([resource isKindOfClass:[NNVBuffer class]]) {
        NNVBuffer *b = (NNVBuffer *)resource;
        if (_state && b->_bo.handle != 0) [_state syncBo:&b->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
    }
}
- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [self synchronizeResource:texture];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel sliceCount:(NSUInteger)sliceCount levelCount:(NSUInteger)levelCount {
    if (![sourceTexture isKindOfClass:[NNVTexture class]] || ![destinationTexture isKindOfClass:[NNVTexture class]]) return;
    NNVTexture *s = (NNVTexture *)sourceTexture;
    NNVTexture *d = (NNVTexture *)destinationTexture;
    for (NSUInteger sl = 0; sl < sliceCount; ++sl) {
        for (NSUInteger lv = 0; lv < levelCount; ++lv) {
            NSUInteger w = std::min(std::max<NSUInteger>(1, s->_width >> (sourceLevel + lv)),
                                    std::max<NSUInteger>(1, d->_width >> (destinationLevel + lv)));
            NSUInteger h = std::min(std::max<NSUInteger>(1, s->_height >> (sourceLevel + lv)),
                                    std::max<NSUInteger>(1, d->_height >> (destinationLevel + lv)));
            [self copyFromTexture:sourceTexture sourceSlice:(sourceSlice + sl) sourceLevel:(sourceLevel + lv)
                     sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                        toTexture:destinationTexture destinationSlice:(destinationSlice + sl)
                 destinationLevel:(destinationLevel + lv) destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    }
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    if (![texture isKindOfClass:[NNVTexture class]]) return;
    NNVTexture *tex = (NNVTexture *)texture;
    if (tex->_mipmapLevelCount <= 1U) return;

    const bool is3d = (tex->_textureType == MTLTextureType3D);
    const bool is2dLike = (tex->_textureType == MTLTextureType2D ||
                           tex->_textureType == MTLTextureType2DArray ||
                           tex->_textureType == MTLTextureTypeCube ||
                           tex->_textureType == MTLTextureTypeCubeArray);
    const bool canGpuMip =
        nnv_gpu_mipgen_enabled() &&
        _state && _cmdBuf &&
        [_state ensureHwRuntime] && _state->_hasGrCh &&
        tex->_bo.gpuVa != 0ULL &&
        tex->_sampleCount <= 1U &&
        (is2dLike || (is3d && tex->_isBlockLinear)) &&
        !nnv_is_bc_format(tex->_pixelFormat) &&
        tex->_pixelFormat != (MTLPixelFormat)550 &&
        tex->_pixelFormat != (MTLPixelFormat)551 &&
        nnv_zt_pte_kind(tex->_pixelFormat) == 0U &&
        !nnv_is_uint_color_fmt(tex->_pixelFormat) &&
        !nnv_is_sint_color_fmt(tex->_pixelFormat);

    if (canGpuMip) {
        id<MTLComputePipelineState> mipPso = [_state mipGenPsoFor3D:is3d];
        if (mipPso) {
            [_cmdBuf retainObj:tex];
            if (tex->_bo.handle != 0) {
                [_state syncBo:&tex->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            const uint32_t slices = is3d ? 1U : [tex effectiveLayerCount];
            const uint32_t isSrgb = (!nnv_is_xr10_mtl_format(tex->_pixelFormat) && nnv_is_srgb_format(tex->_pixelFormat)) ? 1U : 0U;
            const NSUInteger mipCnt = std::min<NSUInteger>(16U, tex->_mipmapLevelCount);
            struct NnvMipGenUniforms {
                uint32_t dstW;
                uint32_t dstH;
                uint32_t dstD;
                uint32_t isSrgb;
                float invW;
                float invH;
                float invD;
                float pad;
            };
            NNVComputeCommandEncoder *cenc = [[NNVComputeCommandEncoder alloc] initWithCommandBuffer:_cmdBuf];
            [cenc setComputePipelineState:mipPso];
            for (uint32_t sl = 0U; sl < slices; ++sl) {
                NNVTexture *mipViews[16] = {};
                for (NSUInteger lv = 0U; lv < mipCnt; ++lv) {
                    mipViews[lv] = [[NNVTexture alloc] initViewFromTexture:tex
                                                               pixelFormat:tex->_pixelFormat
                                                                      type:(is3d ? MTLTextureType3D : MTLTextureType2D)
                                                                    levels:NSMakeRange(lv, 1U)
                                                                    slices:NSMakeRange(is3d ? 0U : sl, 1U)
                                                                   swizzle:0x1688U];
                    if (mipViews[lv]) {
                        mipViews[lv]->_swizzle12 = 0x1688U;
                        mipViews[lv]->_useTransientTic = true;
                    }
                }
                for (NSUInteger lv = 1U; lv < mipCnt; ++lv) {
                    if (!mipViews[lv - 1U] || !mipViews[lv]) break;
                    const uint32_t dw = static_cast<uint32_t>(std::max<NSUInteger>(1U, tex->_width >> lv));
                    const uint32_t dh = static_cast<uint32_t>(std::max<NSUInteger>(1U, tex->_height >> lv));
                    const uint32_t dd = is3d ? static_cast<uint32_t>(std::max<NSUInteger>(1U, tex->_depth >> lv)) : 1U;
                    const NnvMipGenUniforms mp = {
                        dw, dh, dd, isSrgb,
                        1.0f / static_cast<float>(dw),
                        1.0f / static_cast<float>(dh),
                        1.0f / static_cast<float>(dd),
                        0.0f,
                    };
                    [cenc setTexture:mipViews[lv - 1U] atIndex:0];
                    [cenc setTexture:mipViews[lv] atIndex:1];
                    [cenc setBytes:&mp length:sizeof(mp) atIndex:0];
                    if (is3d) {
                        [cenc dispatchThreadgroups:MTLSizeMake((dw + 3U) / 4U, (dh + 3U) / 4U, (dd + 3U) / 4U)
                             threadsPerThreadgroup:MTLSizeMake(4U, 4U, 4U)];
                    } else {
                        [cenc dispatchThreadgroups:MTLSizeMake((dw + 7U) / 8U, (dh + 7U) / 8U, 1U)
                             threadsPerThreadgroup:MTLSizeMake(8U, 8U, 1U)];
                    }
                }
            }
            [cenc endEncoding];
            [tex markModified];
            return;
        }
    }

    if (!tex->_cpuBase) return;
    if (_cmdBuf) [_cmdBuf flushGrBatch];
    if (_state) [_state waitAllPendingTimeoutMs:500U];
    if (_state && tex->_bo.handle != 0) {
        [_state syncBo:&tex->_bo flags:NNV_SYNC_FLAG_FOR_CPU];
    }
    uint32_t bpp = nnv_bytes_per_pixel(tex->_pixelFormat);
    uint32_t slices = [tex effectiveLayerCount];
    auto f16_to_f32 = [](uint16_t h) -> float {
        __fp16 fp;
        memcpy(&fp, &h, 2);
        return static_cast<float>(fp);
    };
    for (uint32_t sl = 0; sl < slices; ++sl) {
        for (NSUInteger lv = 1; lv < tex->_mipmapLevelCount; ++lv) {
            NSUInteger sw = std::max<NSUInteger>(1, tex->_width >> (lv - 1));
            NSUInteger sh = std::max<NSUInteger>(1, tex->_height >> (lv - 1));
            NSUInteger dw = std::max<NSUInteger>(1, tex->_width >> lv);
            NSUInteger dh = std::max<NSUInteger>(1, tex->_height >> lv);
            uint32_t spitch = [tex rowBytesForLevel:(lv - 1)];
            uint32_t dpitch = [tex rowBytesForLevel:lv];
            const uint8_t *sp = static_cast<const uint8_t *>(tex->_cpuBase) + [tex byteOffsetForLevel:(lv - 1) slice:sl];
            uint8_t *dp = static_cast<uint8_t *>(tex->_cpuBase) + [tex byteOffsetForLevel:lv slice:sl];
            for (NSUInteger y = 0; y < dh; ++y) {
                NSUInteger sy0 = std::min(y * 2, sh - 1), sy1 = std::min(y * 2 + 1, sh - 1);
                for (NSUInteger x = 0; x < dw; ++x) {
                    NSUInteger sx0 = std::min(x * 2, sw - 1), sx1 = std::min(x * 2 + 1, sw - 1);
                    const uint8_t *p00 = sp + sy0 * spitch + sx0 * bpp;
                    const uint8_t *p10 = sp + sy0 * spitch + sx1 * bpp;
                    const uint8_t *p01 = sp + sy1 * spitch + sx0 * bpp;
                    const uint8_t *p11 = sp + sy1 * spitch + sx1 * bpp;
                    uint8_t *out = dp + y * dpitch + x * bpp;
                    if (tex->_pixelFormat == MTLPixelFormatRGBA16Float ||
                        tex->_pixelFormat == MTLPixelFormatRG16Float ||
                        tex->_pixelFormat == MTLPixelFormatR16Float ||
                        nnv_is_xr10_mtl_format(tex->_pixelFormat)) {
                        uint32_t ch = bpp / 2U;
                        for (uint32_t c = 0; c < ch; ++c) {
                            uint16_t h00, h10, h01, h11;
                            memcpy(&h00, p00 + c * 2, 2); memcpy(&h10, p10 + c * 2, 2);
                            memcpy(&h01, p01 + c * 2, 2); memcpy(&h11, p11 + c * 2, 2);
                            float avg = 0.25f * (f16_to_f32(h00) + f16_to_f32(h10) + f16_to_f32(h01) + f16_to_f32(h11));
                            uint16_t ho = nnv_f32_to_f16(avg);
                            memcpy(out + c * 2, &ho, 2);
                        }
                    } else if (tex->_pixelFormat == MTLPixelFormatR16Unorm ||
                               tex->_pixelFormat == MTLPixelFormatRG16Unorm ||
                               tex->_pixelFormat == MTLPixelFormatRGBA16Unorm) {
                        uint32_t ch = bpp / 2U;
                        for (uint32_t c = 0; c < ch; ++c) {
                            uint16_t u00, u10, u01, u11;
                            memcpy(&u00, p00 + c * 2, 2); memcpy(&u10, p10 + c * 2, 2);
                            memcpy(&u01, p01 + c * 2, 2); memcpy(&u11, p11 + c * 2, 2);
                            uint16_t uo = static_cast<uint16_t>((uint32_t(u00) + u10 + u01 + u11 + 2U) >> 2);
                            memcpy(out + c * 2, &uo, 2);
                        }
                    } else if (tex->_pixelFormat == MTLPixelFormatR32Float ||
                               tex->_pixelFormat == MTLPixelFormatRG32Float ||
                               tex->_pixelFormat == MTLPixelFormatRGBA32Float) {
                        uint32_t ch = bpp / 4U;
                        for (uint32_t c = 0; c < ch; ++c) {
                            float v00, v10, v01, v11;
                            memcpy(&v00, p00 + c * 4, 4); memcpy(&v10, p10 + c * 4, 4);
                            memcpy(&v01, p01 + c * 4, 4); memcpy(&v11, p11 + c * 4, 4);
                            float avg = 0.25f * (v00 + v10 + v01 + v11);
                            memcpy(out + c * 4, &avg, 4);
                        }
                    } else if (nnv_is_srgb_format(tex->_pixelFormat) && (bpp == 1U || bpp == 2U || bpp == 4U)) {
                        const uint32_t colorCh = (bpp == 4U) ? 3U : bpp;
                        auto srgb_to_lin = [](uint8_t v) -> double {
                            double c = static_cast<double>(v) / 255.0;
                            return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
                        };
                        for (uint32_t c = 0; c < colorCh; ++c) {
                            double lin = 0.25 * (srgb_to_lin(p00[c]) + srgb_to_lin(p10[c]) +
                                                 srgb_to_lin(p01[c]) + srgb_to_lin(p11[c]));
                            out[c] = nnv_clamp_u8(nnv_linear_to_srgb(lin));
                        }
                        if (bpp == 4U) {
                            out[3] = static_cast<uint8_t>((uint32_t(p00[3]) + p10[3] + p01[3] + p11[3] + 2U) >> 2);
                        }
                    } else if (bpp == 1U || bpp == 2U || bpp == 4U) {
                        for (uint32_t c = 0; c < bpp; ++c) {
                            out[c] = static_cast<uint8_t>((uint32_t(p00[c]) + p10[c] + p01[c] + p11[c] + 2U) >> 2);
                        }
                    } else {
                        memcpy(out, p00, bpp);
                    }
                }
            }
        }
    }
    if (_state && tex->_bo.handle != 0) {
        __asm__ volatile("dsb sy" ::: "memory");
        [_state syncBo:&tex->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
    }
    [tex markModified];
    [tex refreshTicIfAllocated];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture {}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture {}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {}
- (void)updateFence:(id<MTLFence>)fence {}
- (void)waitForFence:(id<MTLFence>)fence {}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string {}
- (void)dealloc {
    if (!_ended && _cmdBuf) {
        _ended = true;
        [_cmdBuf _endActiveEncoder];
    }
}
- (void)endEncoding {
    if (_ended) return;
    _ended = true;
    struct NnvBlitEncGuard {
        __weak NNVCommandBuffer *cb;
        ~NnvBlitEncGuard() {
            NNVCommandBuffer *strong = cb;
            if (strong) [strong _endActiveEncoder];
        }
    } encGuard{_cmdBuf};
    if (_cmdBuf && !nnv_pass_batch_enabled()) [_cmdBuf flushGrBatch];
}
@end

@interface NNVCommandQueue : NNVObject {
@public
    __weak id _device;
    NNVDeviceState *_state;
    NSUInteger _gpuPriority;
    NSUInteger _bgGpuPriority;
}
- (instancetype)initWithState:(NNVDeviceState *)state;
@end

static std::atomic<uint64_t> gNnvNextCbSeqId{1ULL};

@implementation NNVCommandBuffer
+ (const char *)nnvRefClass { return "IOGPUMetalCommandBuffer"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLCommandBuffer"; }
- (instancetype)initWithQueue:(NNVCommandQueue *)queue {
    self = [super init];
    if (self) {
        _queue = queue;
        _state = queue ? queue->_state : nil;
        _cbSeqId = gNnvNextCbSeqId.fetch_add(1ULL, std::memory_order_relaxed);
        if (_state) (void)[_state ensureHwRuntime];
        _status.store(MTLCommandBufferStatusNotEnqueued, std::memory_order_relaxed);
        _scheduledHandlers = [[NSMutableArray alloc] init];
        _completedHandlers = [[NSMutableArray alloc] init];
        _drawables = [[NSMutableArray alloc] init];
        _retainedObjects = [[NSMutableArray alloc] init];
        _importedResources = [[NSMutableArray alloc] init];
        _pendingSignals = [[NSMutableArray alloc] init];
        _grState = {};
        _hasGrBatchState = false;
        _grFlushCount = 0ULL;
        _grBatchUploadBytes = 0ULL;
        _grBatchUploadHalfMask = 0U;
        _writtenBoCount = 0U;
        _writtenBoOverflow = false;
        _readBoCount = 0U;
        _readBoOverflow = false;
        pthread_mutex_init(&_waitMutex, nullptr);
        pthread_cond_init(&_waitCond, nullptr);
        _activeEncoderTotalAtomic.store(0U, std::memory_order_relaxed);
        _activeEncoderCount = 0U;
        _activeEncoderOwnerValid = NO;
        _activeEncoderOwnerThread = pthread_t{};
        _committed.store(false, std::memory_order_relaxed);
        _finishState.store(0U, std::memory_order_relaxed);
        _commitSeq = 0ULL;
        _lastWaitOk = true;
    }
    return self;
}
- (void)dealloc {
    if (_state && (!_grPendingWords.empty() || _grBatchUploadHalfMask != 0U)) {
        os_unfair_lock_lock(&_state->_lock);
        if (_grBatchUploadHalfMask & 1U) {
            if (_state->_uploadHalfRefs[0] > 0U) _state->_uploadHalfRefs[0]--;
        }
        if (_grBatchUploadHalfMask & 2U) {
            if (_state->_uploadHalfRefs[1] > 0U) _state->_uploadHalfRefs[1]--;
        }
        if (!_grPendingWords.empty() && _state->_unflushedGrBatches > 0U) {
            _state->_unflushedGrBatches--;
            if (_state->_unflushedGrBatches == 0U) {
                _state->_lastDrainGrFence = _state->_pendingGrFence;
                _state->_flushEpoch++;
            }
        }
        os_unfair_lock_unlock(&_state->_lock);
        _grPendingWords.clear();
        _grState = {};
        _hasGrBatchState = false;
        _grBatchUploadHalfMask = 0U;
        [self clearHazardTracking];
    }
    if (_state && _anyGpuWork && !_committed.load(std::memory_order_acquire)) {
        (void)[_state waitForPendingGr:_pendingGrSem ce:_pendingCeSem timeoutMs:500U];
    }
    pthread_cond_destroy(&_waitCond);
    pthread_mutex_destroy(&_waitMutex);
}
- (void)trackResourceForFence:(id)res {
    if (!res) return;
    if (_trackedResourceSet.insert((__bridge const void *)res).second) {
        [_importedResources addObject:res];
    }
}
- (void)retainObj:(id)obj {
    if (!obj) return;
    if ([obj isKindOfClass:[NNVTexture class]]) {
        NNVTexture *tv = (NNVTexture *)obj;
        if (tv->_useTransientTic) {
            NNVTexture *root = [tv rootTexture];
            if (root && root != tv) [self retainObj:root];
            return;
        }
    }
    if (!_retainedObjectSet.insert((__bridge const void *)obj).second) {
        return;
    }
    [_retainedObjects addObject:obj];
    if ([obj isKindOfClass:[NNVBuffer class]]) {
        NNVBuffer *b = (NNVBuffer *)obj;
        [self trackResourceForFence:b];
        id<MTLHeap> h = b->_heap;
        if ([h isKindOfClass:[NNVHeap class]]) {
            [self trackResourceForFence:h];
        }
    } else if ([obj isKindOfClass:[NNVTexture class]]) {
        NNVTexture *t = (NNVTexture *)obj;
        [self trackResourceForFence:t];
        NNVTexture *root = [t rootTexture];
        if (root && root != t) {
            [self trackResourceForFence:root];
        }
        if (root && root->_parentBuffer) {
            [self trackResourceForFence:root->_parentBuffer];
        }
        id<MTLHeap> h = root ? root->_heap : nil;
        if ([h isKindOfClass:[NNVHeap class]]) {
            [self trackResourceForFence:h];
        }
    } else if ([obj isKindOfClass:[NNVHeap class]]) {
        [self trackResourceForFence:obj];
    }
}
- (void)stampImportedResourcesForGr:(bool)useGr fence:(uint64_t)semVal {
    if (semVal == 0ULL || _importedResources.count == 0U) return;
    for (id res in _importedResources) {
        if ([res isKindOfClass:[NNVTexture class]]) {
            NNVTexture *t = (NNVTexture *)res;
            nnv_atomic_max_u64(useGr ? t->_lastGrFence : t->_lastCeFence, semVal);
        } else if ([res isKindOfClass:[NNVBuffer class]]) {
            NNVBuffer *b = (NNVBuffer *)res;
            nnv_atomic_max_u64(useGr ? b->_lastGrFence : b->_lastCeFence, semVal);
        } else if ([res isKindOfClass:[NNVHeap class]]) {
            NNVHeap *h = (NNVHeap *)res;
            nnv_atomic_max_u64(useGr ? h->_lastGrFence : h->_lastCeFence, semVal);
        }
    }
}
- (id<MTLDevice>)device { return _state ? _state->_device : nil; }
- (id<MTLCommandQueue>)commandQueue { return _queue; }
- (MTLCommandBufferStatus)status {
    return static_cast<MTLCommandBufferStatus>(_status.load(std::memory_order_acquire));
}
- (NSError *)error { return nil; }
- (BOOL)retainedReferences { return YES; }
- (NSMutableDictionary *)userDictionary {
    if (!_userDict) _userDict = [[NSMutableDictionary alloc] init];
    return _userDict;
}
- (void)enqueue {
    NSUInteger expected = MTLCommandBufferStatusNotEnqueued;
    _status.compare_exchange_strong(expected, MTLCommandBufferStatusEnqueued, std::memory_order_acq_rel);
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (block) [_scheduledHandlers addObject:[block copy]];
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (!block) return;
    pthread_mutex_lock(&_waitMutex);
    if (_finishState.load(std::memory_order_acquire) == 2U) {
        pthread_mutex_unlock(&_waitMutex);
        block((id<MTLCommandBuffer>)self);
        return;
    }
    [_completedHandlers addObject:[block copy]];
    pthread_mutex_unlock(&_waitMutex);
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
    if (bo.handle == 0) return;
    if (!bo.imported && !bo.cpuMapped && bo.cpuAddr == 0ULL) return;
    for (const auto &e : _touchedImports) {
        if (e.handle == bo.handle) return;
    }
    _touchedImports.push_back(bo);
}
- (void)recordXr10WritebackTexture:(NNVTexture *)tex {
    if (!tex) return;
    NNVTexture *root = [tex rootTexture];
    if (!root || !root->_isXr10Shadow || !root->_iosurface) return;
    [self retainObj:root];
    if (root->_bo.handle != 0) [self recordImportedBo:root->_bo];
    if (!_xr10WritebackTextures) {
        _xr10WritebackTextures = [[NSMutableArray alloc] init];
    }
    if (![_xr10WritebackTextures containsObject:root]) {
        [_xr10WritebackTextures addObject:root];
    }
}
- (void)ensureGrBatchState {
    if (_hasGrBatchState) return;
    if (_state) {
        [_state seedBatchGrState:&_grState];
    } else {
        _grState = {};
    }
    _hasGrBatchState = true;
}
- (void)clearHazardTracking {
    _writtenBoCount = 0U;
    _writtenBoOverflow = false;
    _readBoCount = 0U;
    _readBoOverflow = false;
}
- (void)recordWrittenBoHandle:(uint32_t)handle {
    if (handle == 0U || _writtenBoOverflow) return;
    for (uint32_t i = 0U; i < _writtenBoCount; ++i) {
        if (_writtenBoHandles[i] == handle) return;
    }
    if (_writtenBoCount < 32U) {
        _writtenBoHandles[_writtenBoCount++] = handle;
    } else {
        _writtenBoOverflow = true;
    }
}
- (void)recordReadBoHandle:(uint32_t)handle {
    if (handle == 0U || _readBoOverflow) return;
    for (uint32_t i = 0U; i < _readBoCount; ++i) {
        if (_readBoHandles[i] == handle) return;
    }
    if (_readBoCount < 32U) {
        _readBoHandles[_readBoCount++] = handle;
    } else {
        _readBoOverflow = true;
    }
}
- (bool)hasReadHazardForBo:(uint32_t)handle {
    if (handle == 0U) return false;
    if (_writtenBoOverflow) return true;
    for (uint32_t i = 0U; i < _writtenBoCount; ++i) {
        if (_writtenBoHandles[i] == handle) return true;
    }
    return false;
}
- (bool)hasWriteHazardForBo:(uint32_t)handle {
    if (handle == 0U) return false;
    if ([self hasReadHazardForBo:handle]) return true;
    if (_readBoOverflow) return true;
    for (uint32_t i = 0U; i < _readBoCount; ++i) {
        if (_readBoHandles[i] == handle) return true;
    }
    return false;
}
- (void)emitInBandGrBarrier {
    if (_grPendingWords.empty()) {
        [self clearHazardTracking];
        return;
    }
    uint32_t barWords[32] = {};
    uint32_t totalCount = 0U;
    if (_grState.compute_initialized != 0U &&
        (_grState.compute_since_3d != 0U || _grState.initialized == 0U)) {
        uint32_t cCnt = 0U;
        if (nnv_ffi_encode_compute_barrier(barWords + totalCount, 16U, &cCnt) == 0 && cCnt > 0U) {
            totalCount += cCnt;
        }
    }
    if (_grState.initialized != 0U) {
        uint32_t gCnt = 0U;
        if (nnv_ffi_encode_3d_pass_barrier(barWords + totalCount, 16U, &gCnt) == 0 && gCnt > 0U) {
            totalCount += gCnt;
        }
    }
    if (totalCount > 0U) {
        [self appendGrWords:barWords count:totalCount uploadBytes:0ULL uploadHalfMask:0U];
        if (_hasGrBatchState) _grState.threed_since_compute = 1U;
    }
    [self clearHazardTracking];
}
- (void)prepareGrBatchForWords:(uint32_t)needWords uploadBytes:(uint64_t)needBytes {
    if (_grPendingWords.empty() || !_state) return;
    const uint64_t pbLimit = (_state->_pbBo.bytes > kNnvRingGuardBytes)
        ? (_state->_pbBo.bytes - kNnvRingGuardBytes)
        : _state->_pbBo.bytes;
    const uint32_t maxBatchWords = std::max<uint32_t>(
        2048U,
        static_cast<uint32_t>(std::min<uint64_t>(32768ULL, pbLimit / 16ULL)));
    const uint64_t upLimit = (_state->_uploadBo.bytes > 0ULL) ? (_state->_uploadBo.bytes / 4ULL) : 0ULL;
    if ((_grPendingWords.size() + needWords > maxBatchWords) ||
        ([_state uploadHalfRemaining] < (needBytes + 65536ULL)) ||
        (upLimit > 0ULL && (_grBatchUploadBytes + needBytes) >= upLimit)) {
        [self flushGrBatch];
    }
}
- (void)appendGrWords:(const uint32_t *)words
                count:(uint32_t)count
          uploadBytes:(uint64_t)uploadBytes
       uploadHalfMask:(uint32_t)halfMask {
    if (!_state || !words || count == 0U) return;
    const uint64_t pbLimit = (_state->_pbBo.bytes > kNnvRingGuardBytes)
        ? (_state->_pbBo.bytes - kNnvRingGuardBytes)
        : _state->_pbBo.bytes;
    const uint32_t maxBatchWords = std::max<uint32_t>(
        2048U,
        static_cast<uint32_t>(std::min<uint64_t>(32768ULL, pbLimit / 16ULL)));
    if (!_grPendingWords.empty() && (_grPendingWords.size() + count > maxBatchWords)) {
        [self flushGrBatch];
    }
    const bool wasEmpty = _grPendingWords.empty();
    const uint32_t newHalfBits = halfMask & ~_grBatchUploadHalfMask;
    if (wasEmpty || newHalfBits != 0U) {
        os_unfair_lock_lock(&_state->_lock);
        if (wasEmpty) _state->_unflushedGrBatches++;
        if (newHalfBits & 1U) _state->_uploadHalfRefs[0]++;
        if (newHalfBits & 2U) _state->_uploadHalfRefs[1]++;
        os_unfair_lock_unlock(&_state->_lock);
    }
    _grPendingWords.insert(_grPendingWords.end(), words, words + count);
    _grBatchUploadBytes += uploadBytes;
    _grBatchUploadHalfMask |= halfMask;
    const uint64_t upLimit = (_state->_uploadBo.bytes > 0ULL) ? (_state->_uploadBo.bytes / 4ULL) : 0ULL;
    if (_grPendingWords.size() >= maxBatchWords || (upLimit > 0ULL && _grBatchUploadBytes >= upLimit)) {
        [self flushGrBatch];
    }
}
- (void)flushGrBatchIfUploadNear:(uint64_t)needBytes {
    if (_grPendingWords.empty() || !_state) return;
    if ([_state uploadHalfRemaining] < (needBytes + 65536ULL) ||
        (_state->_uploadBo.bytes > 0ULL && _grBatchUploadBytes >= (_state->_uploadBo.bytes / 4ULL))) {
        [self flushGrBatch];
    }
}
- (void)addGrBatchUploadBytes:(uint64_t)bytes {
    _grBatchUploadBytes += bytes;
}
- (void)flushGrBatch {
    if (_grPendingWords.empty()) {
        if (_state && _grBatchUploadHalfMask != 0U) {
            os_unfair_lock_lock(&_state->_lock);
            if (_grBatchUploadHalfMask & 1U) {
                if (_state->_uploadHalfRefs[0] > 0U) _state->_uploadHalfRefs[0]--;
            }
            if (_grBatchUploadHalfMask & 2U) {
                if (_state->_uploadHalfRefs[1] > 0U) _state->_uploadHalfRefs[1]--;
            }
            os_unfair_lock_unlock(&_state->_lock);
        }
        _grBatchUploadBytes = 0ULL;
        _grBatchUploadHalfMask = 0U;
        _hasGrBatchState = false;
        _grState = {};
        [self clearHazardTracking];
        return;
    }
    if (!_state) {
        _grPendingWords.clear();
        _grBatchUploadBytes = 0ULL;
        _grBatchUploadHalfMask = 0U;
        _hasGrBatchState = false;
        _grState = {};
        [self clearHazardTracking];
        return;
    }
    const uint32_t heldHalfMask = _grBatchUploadHalfMask;
    uint64_t semVal = 0ULL;
    const bool ok = [_state submitGrBatchWords:_grPendingWords.data()
                                         count:static_cast<uint32_t>(_grPendingWords.size())
                                uploadHalfMask:heldHalfMask
                                 batchEndState:(_hasGrBatchState ? &_grState : nullptr)
                                     outSemVal:&semVal];
    os_unfair_lock_lock(&_state->_lock);
    if (heldHalfMask & 1U) {
        if (_state->_uploadHalfRefs[0] > 0U) _state->_uploadHalfRefs[0]--;
    }
    if (heldHalfMask & 2U) {
        if (_state->_uploadHalfRefs[1] > 0U) _state->_uploadHalfRefs[1]--;
    }
    if (_state->_unflushedGrBatches > 0U) {
        _state->_unflushedGrBatches--;
        if (_state->_unflushedGrBatches == 0U) {
            _state->_lastDrainGrFence = _state->_pendingGrFence;
            _state->_flushEpoch++;
        }
    }
    os_unfair_lock_unlock(&_state->_lock);
    _grPendingWords.clear();
    _grState = {};
    _hasGrBatchState = false;
    _grFlushCount++;
    _grBatchUploadBytes = 0ULL;
    _grBatchUploadHalfMask = 0U;
    [self clearHazardTracking];
    if (ok) {
        _anyGpuWork = true;
        _lastSemValue = semVal;
        if (semVal > _pendingGrSem) _pendingGrSem = semVal;
        [self stampImportedResourcesForGr:true fence:semVal];
    } else {
        _lastWaitOk = false;
    }
}
- (bool)submitWords:(const uint32_t *)words count:(uint32_t)count useGr:(bool)useGr semVal:(uint64_t)semVal {
    if (!_state) return false;
    if (!useGr && !_grPendingWords.empty()) {
        [self flushGrBatch];
    }
    if (![_state submitPushbufWords:words count:count useGr:useGr waitSem:semVal waitNow:false timeoutMs:500U]) {
        _lastWaitOk = false;
        return false;
    }
    _anyGpuWork = true;
    _lastSemValue = semVal;
    if (useGr) {
        if (semVal > _pendingGrSem) _pendingGrSem = semVal;
    } else {
        if (semVal > _pendingCeSem) _pendingCeSem = semVal;
    }
    [self stampImportedResourcesForGr:useGr fence:semVal];
    return true;
}
- (bool)submitCeWithEncoder:(bool (^)(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount))encoderBlock {
    if (!_state || !_state->_hasCeCh || !encoderBlock) return false;
    [self flushGrBatch];
    pthread_mutex_lock(&_state->_ceSubmitLock);
    os_unfair_lock_lock(&_state->_lock);
    uint64_t semVal = 0ULL, semVa = 0ULL;
    [_state allocFenceForGrLocked:false outVal:&semVal outVa:&semVa];
    os_unfair_lock_unlock(&_state->_lock);
    uint32_t words[512];
    uint32_t wordCount = 0U;
    bool ok = false;
    if (encoderBlock(semVa, semVal, words, &wordCount) && wordCount > 0U) {
        ok = [self submitWords:words count:wordCount useGr:false semVal:semVal];
    } else {
        os_unfair_lock_lock(&_state->_lock);
        if (_state->_nextCeFence == semVal + 1ULL) _state->_nextCeFence = semVal;
        os_unfair_lock_unlock(&_state->_lock);
    }
    pthread_mutex_unlock(&_state->_ceSubmitLock);
    return ok;
}
- (void)_finishBody {
    if (_state && _anyGpuWork) {
        if (![_state waitForPendingGr:_pendingGrSem ce:_pendingCeSem timeoutMs:2000U]) {
            _lastWaitOk = false;
        }
        for (const auto &bo : _touchedImports) {
            [_state syncBo:&bo flags:NNV_SYNC_FLAG_FOR_CPU];
        }
    }
    if (_xr10WritebackTextures && _xr10WritebackTextures.count > 0U) {
        for (NNVTexture *xrTex in _xr10WritebackTextures) {
            [xrTex writebackXr10ShadowToIosurface];
        }
        [_xr10WritebackTextures removeAllObjects];
    }
    [_importedResources removeAllObjects];
    _trackedResourceSet.clear();
    [_retainedObjects removeAllObjects];
    _retainedObjectSet.clear();
    if (_state) {
        const uint64_t oldestIdle = _state->_ioSurfaceOldestIdleNs.load(std::memory_order_relaxed);
        if (oldestIdle != 0ULL) {
            const uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (nowNs > oldestIdle && (nowNs - oldestIdle) > kNnvIoSurfaceIdleTtlNs) {
                [_state sweepIoSurfaceCache:false];
            }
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
    [_drawables removeAllObjects];
    _status.store(MTLCommandBufferStatusCompleted, std::memory_order_release);

    pthread_mutex_lock(&_waitMutex);
    NSArray<void (^)(id<MTLCommandBuffer>)> *handlers =
        (_completedHandlers.count > 0) ? [_completedHandlers copy] : nil;
    [_completedHandlers removeAllObjects];
    pthread_mutex_unlock(&_waitMutex);

    if (handlers) {
        for (void (^h)(id<MTLCommandBuffer>) in handlers) {
            h((id<MTLCommandBuffer>)self);
        }
    }

    if (_state && _commitSeq != 0ULL) {
        _state->_completedCommitSeq.store(_commitSeq, std::memory_order_release);
    }
    pthread_mutex_lock(&_waitMutex);
    _finishState.store(2U, std::memory_order_release);
    pthread_cond_broadcast(&_waitCond);
    pthread_mutex_unlock(&_waitMutex);
}
- (void)_runCompletionFromQueue {
    uint8_t expected = 0U;
    if (_finishState.compare_exchange_strong(expected, 1U, std::memory_order_acq_rel)) {
        [self _finishBody];
        return;
    }
    // Caller-thread fast path in waitUntilCompleted claimed this CB; wait until it completes
    // before letting the serial completion queue advance to later command buffers (strict FIFO).
    if (expected == 1U) {
        pthread_mutex_lock(&_waitMutex);
        while (_finishState.load(std::memory_order_acquire) != 2U) {
            pthread_cond_wait(&_waitCond, &_waitMutex);
        }
        pthread_mutex_unlock(&_waitMutex);
    }
}
- (void)_beginActiveEncoder {
    pthread_mutex_lock(&_waitMutex);
    _activeEncoderCount += 1U;
    if (_activeEncoderCount == 1U) {
        _activeEncoderOwnerThread = pthread_self();
        _activeEncoderOwnerValid = YES;
    }
    _activeEncoderTotalAtomic.store(_activeEncoderCount, std::memory_order_release);
    pthread_mutex_unlock(&_waitMutex);
}
- (void)_endActiveEncoder {
    pthread_mutex_lock(&_waitMutex);
    if (_activeEncoderCount > 0U) _activeEncoderCount -= 1U;
    if (_activeEncoderCount == 0U) _activeEncoderOwnerValid = NO;
    const uint32_t total = _activeEncoderCount;
    _activeEncoderTotalAtomic.store(total, std::memory_order_release);
    if (total == 0U) pthread_cond_broadcast(&_waitCond);
    pthread_mutex_unlock(&_waitMutex);
}
- (void)_waitForActiveEncodersBeforeCommit {
    if (_activeEncoderTotalAtomic.load(std::memory_order_acquire) == 0U) {
        return;
    }
    const pthread_t selfThr = pthread_self();
    struct timespec ts = {};
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 2;
    pthread_mutex_lock(&_waitMutex);
    while (_activeEncoderCount > 0U) {
        // Avoid self-deadlock when a caller commits while holding an open encoder on the same thread.
        if (_activeEncoderOwnerValid && pthread_equal(_activeEncoderOwnerThread, selfThr)) {
            break;
        }
        if (pthread_cond_timedwait(&_waitCond, &_waitMutex, &ts) == ETIMEDOUT) {
            break;
        }
    }
    pthread_mutex_unlock(&_waitMutex);
}
- (void)commit {
    [self _waitForActiveEncodersBeforeCommit];
    if (_committed.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    [self flushGrBatch];
    static std::atomic<uint32_t> sCommits{0};
    uint32_t cidx = sCommits.fetch_add(1, std::memory_order_relaxed);
    if (cidx < 8U) {
        nnv_klog("commit #%u gpu=%d async=%d sem=%llu imports=%zu",
                 cidx + 1U, _anyGpuWork ? 1 : 0, (_state && !_state->_syncCommit && _state->_completionQueue) ? 1 : 0,
                 (unsigned long long)_lastSemValue, _touchedImports.size());
    }
    // Pushbuffers were already submitted to GPFIFO during encoding, so the CB is immediately scheduled.
    _status.store(MTLCommandBufferStatusScheduled, std::memory_order_release);
    if (_scheduledHandlers.count > 0) {
        NSArray<void (^)(id<MTLCommandBuffer>)> *sh = [_scheduledHandlers copy];
        [_scheduledHandlers removeAllObjects];
        for (void (^h)(id<MTLCommandBuffer>) in sh) {
            h((id<MTLCommandBuffer>)self);
        }
    }
    const bool wsForceSync = gNnvWsInExternalUpdate.load(std::memory_order_acquire) &&
                             !gNnvWsAsyncEnabled.load(std::memory_order_acquire);
    if (!_state || !_state->_completionQueue || _state->_syncCommit || wsForceSync) {
        if (_state && _state->_completionQueue &&
            dispatch_get_specific(&kNnvCompletionQueueKey) != (__bridge void *)_state) {
            dispatch_sync(_state->_completionQueue, ^{});
        }
        _finishState.store(1U, std::memory_order_release);
        [self _finishBody];
        return;
    }

    // Hold _commitOrderLock across sequence assignment and dispatch_async so _completionQueue
    // order strictly matches _commitSeq order even under multi-threaded commits.
    os_unfair_lock_lock(&_state->_commitOrderLock);
    const uint64_t seq = _state->_commitSeq.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
    _commitSeq = seq;
    const bool inlineEmpty =
        !_anyGpuWork && (_state->_completedCommitSeq.load(std::memory_order_acquire) == seq - 1ULL);
    if (inlineEmpty) {
        _finishState.store(1U, std::memory_order_release);
        os_unfair_lock_unlock(&_state->_commitOrderLock);
        [self _finishBody];
        return;
    }
    NNVCommandBuffer *strongSelf = self;
    dispatch_async(_state->_completionQueue, ^{
        [strongSelf _runCompletionFromQueue];
    });
    os_unfair_lock_unlock(&_state->_commitOrderLock);
}
- (void)waitUntilScheduled {}
- (void)waitUntilCompleted {
    if (!_committed.load(std::memory_order_acquire)) {
        return;
    }
    if (_finishState.load(std::memory_order_acquire) == 2U) {
        return;
    }
    // Avoid deadlocking if invoked re-entrantly from a completedHandler on _completionQueue.
    if (_state && dispatch_get_specific(&kNnvCompletionQueueKey) == (__bridge void *)_state) {
        return;
    }
    // Zero-overhead caller-thread fast path for synchronous `[cb commit]; [cb waitUntilCompleted];`
    // when this CB is next in FIFO order and has no handlers/drawables/events to dispatch.
    if (_state && _commitSeq != 0ULL &&
        _state->_completedCommitSeq.load(std::memory_order_acquire) == _commitSeq - 1ULL &&
        _drawables.count == 0 && _pendingSignals.count == 0) {
        pthread_mutex_lock(&_waitMutex);
        const bool noHandlers = (_completedHandlers.count == 0);
        pthread_mutex_unlock(&_waitMutex);
        if (noHandlers) {
            uint8_t expected = 0U;
            if (_finishState.compare_exchange_strong(expected, 1U, std::memory_order_acq_rel)) {
                [self _finishBody];
                return;
            }
        }
    }
    pthread_mutex_lock(&_waitMutex);
    while (_finishState.load(std::memory_order_acquire) != 2U) {
        pthread_cond_wait(&_waitCond, &_waitMutex);
    }
    pthread_mutex_unlock(&_waitMutex);
}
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
- (BOOL)commitAndWaitUntilSubmitted {
    [self _waitForActiveEncodersBeforeCommit];
    [self commit];
    return YES;
}
- (void)addPresentedHandler:(void (^)(id<MTLCommandBuffer>))block {
    if (block) [self addCompletedHandler:block];
}
- (void)setResponsibleProcess:(int)pid {}
- (int)responsibleProcess { return 0; }
- (void)encodeCacheHintTag:(uint64_t)tag resourceGroups:(const id *)groups count:(NSUInteger)count {}
- (void)encodeCacheHintFinalize:(uint64_t)tag resourceGroups:(const id *)groups count:(NSUInteger)count {}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet {
    if (!_state || !residencySet) return;
    NSArray<id<MTLAllocation>> *allocs = [residencySet allAllocations];
    for (id alloc in allocs) {
        if ([alloc isKindOfClass:[NNVTexture class]]) {
            NNVTexture *t = (NNVTexture *)alloc;
            if (__builtin_expect(t->_hasIosurfaceBacking, 0)) {
                if (t->_ycbcrSourceY) nnv_refresh_ycbcr_rgb_texture(t, self);
                else if (t->_isXr10Shadow) [t ensureXr10ShadowUploadedWithCmdBuf:self];
            }
            [self retainObj:t];
            if (t->_bo.handle != 0) {
                if ((t->_usage & MTLTextureUsageShaderWrite) != 0U) {
                    [self recordImportedBo:t->_bo];
                }
                [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            (void)[t ensureHardwareTicSlot];
        } else if ([alloc isKindOfClass:[NNVBuffer class]]) {
            NNVBuffer *b = (NNVBuffer *)alloc;
            [self retainObj:b];
            if (b->_bo.handle != 0) {
                [self recordImportedBo:b->_bo];
                [_state syncBo:&b->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
        }
    }
}
- (void)useResidencySets:(const id<MTLResidencySet> *)residencySets count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; ++i) [self useResidencySet:(residencySets ? residencySets[i] : nil)];
}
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

static void nnv_cb_flush_gr_batch(NNVCommandBuffer *cb) {
    if (cb) [cb flushGrBatch];
}

static bool nnv_cb_submit_ce(
    NNVCommandBuffer *cb,
    bool (^encoderBlock)(uint64_t semVa, uint64_t semVal, uint32_t *words, uint32_t *outCount)) {
    return cb ? [cb submitCeWithEncoder:encoderBlock] : false;
}

@implementation NNVCommandQueue
+ (const char *)nnvRefClass { return "IOGPUMetalCommandQueue"; }
+ (const char *)nnvSecondaryRefClass { return "_MTLCommandQueue"; }
- (instancetype)initWithState:(NNVDeviceState *)state {
    self = [super init];
    if (self) {
        _state = state;
        _device = state ? state->_device : nil;
        _gpuPriority = (state && state->_gpuPriority == NNV_PRIO_HIGH) ? 0U : 1U;
        _bgGpuPriority = 1U;
        if (_state) (void)[_state ensureHwRuntime];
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
- (void)finish {
    if (_state && _state->_completionQueue &&
        dispatch_get_specific(&kNnvCompletionQueueKey) != (__bridge void *)_state) {
        dispatch_sync(_state->_completionQueue, ^{});
    }
    if (_state) {
        [_state waitAllPendingTimeoutMs:2000U];
    }
}
- (void)setCompletionQueue:(dispatch_queue_t)queue {}
- (void)setSubmissionQueue:(dispatch_queue_t)queue {}
static inline uint32_t nnv_map_mtl_gpu_priority(NSUInteger mtlPrio) {
    // Apple IOGPUMetalCommandQueue priority: 0=High, 1=Normal/Medium, 2/4/5=Low/Background.
    switch (mtlPrio) {
        case 0U: return NNV_PRIO_HIGH;
        case 1U: return NNV_PRIO_MEDIUM;
        default: return NNV_PRIO_LOW;
    }
}
- (BOOL)setGPUPriority:(NSUInteger)priority {
    return [self setGPUPriority:priority offset:0];
}
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(uint16_t)offset {
    (void)offset;
    if (priority == 3U || priority > 5U) return NO;
    _gpuPriority = priority;
    if (_state && _state->_hw) {
        const uint32_t nvPrio = nnv_map_mtl_gpu_priority(priority);
        uint32_t applied = nvPrio;
        (void)nnv_ffi_set_priority(_state->_hw, NNV_PRIO_ALL_CHANNELS, nvPrio, 0U, &applied, nullptr);
        _state->_gpuPriority = applied;
    }
    return YES;
}
- (NSUInteger)getGPUPriority { return _gpuPriority; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority {
    return [self setBackgroundGPUPriority:priority offset:0];
}
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(uint16_t)offset {
    (void)offset;
    if (priority == 3U || priority > 5U) return NO;
    _bgGpuPriority = priority;
    if (_state && _state->_hw && _state->_gpuPriority != NNV_PRIO_HIGH) {
        const uint32_t nvPrio = nnv_map_mtl_gpu_priority(priority);
        (void)nnv_ffi_set_priority(_state->_hw, NNV_PRIO_ALL_CHANNELS, nvPrio, 0U, nullptr, nullptr);
    }
    return YES;
}
- (NSUInteger)getBackgroundGPUPriority { return _bgGpuPriority; }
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
- (void)useResidencySet:(id<MTLResidencySet>)residencySet {
    if (!_state || !residencySet) return;
    NSArray<id<MTLAllocation>> *allocs = [residencySet allAllocations];
    for (id alloc in allocs) {
        if ([alloc isKindOfClass:[NNVTexture class]]) {
            NNVTexture *t = (NNVTexture *)alloc;
            if (__builtin_expect(t->_hasIosurfaceBacking, 0)) {
                if (t->_ycbcrSourceY) nnv_refresh_ycbcr_rgb_texture(t, nil);
                else if (t->_isXr10Shadow) [t ensureXr10ShadowUploadedWithCmdBuf:nil];
            }
            if (t->_bo.handle != 0) {
                [_state syncBo:&t->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
            (void)[t ensureHardwareTicSlot];
        } else if ([alloc isKindOfClass:[NNVBuffer class]]) {
            NNVBuffer *b = (NNVBuffer *)alloc;
            if (b->_bo.handle != 0) {
                [_state syncBo:&b->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
            }
        }
    }
}
- (void)useResidencySets:(const id<MTLResidencySet> *)residencySets count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; ++i) [self useResidencySet:(residencySets ? residencySets[i] : nil)];
}
@end

// ============================================================================
// macOS Bi-Planar YCbCr (500..505 / 420v/420f/x420/xf20) GPU CSC + Fingerprint
// ============================================================================
// Fast (~0.3 us) 24-word sparse Y-plane FNV-1a content fingerprint across 12
// rows of plane 0 (Y luma). Zero-copy hardware video decoders (e.g. VtHost P3)
// recycle pooled CVPixelBuffer IOSurfaces without incrementing IOSurfaceGetSeed;
// hashing 24 sparse 64-bit words detects every new decoded frame with ~0 CPU
// cost and 0.00 ms GPU cost on static frames.
static inline uint64_t nnv_ycbcr_sample_hash(NNVTexture *tex) {
    if (!tex) return 0ULL;
    NNVTexture *srcY = tex->_ycbcrSourceY;
    NNVYcbcrRgbEntry *entry = tex->_ycbcrRgbEntry;
    if (!srcY || !srcY->_cpuBase || !entry || !entry->_width || !entry->_height) return 0ULL;
    const uint64_t bpr = static_cast<uint64_t>(srcY->_bytesPerRow);
    uint64_t availBytes = srcY->_slicePitch;
    if (srcY->_bo.cpuSize > srcY->_boOffset) {
        const uint64_t boAvail = srcY->_bo.cpuSize - srcY->_boOffset;
        if (availBytes == 0ULL || boAvail < availBytes) availBytes = boAvail;
    }
    if (bpr == 0ULL || availBytes == 0ULL) return 0ULL;
    const uint64_t rowBytes = static_cast<uint64_t>(entry->_width) * (entry->_isP010 ? 2ULL : 1ULL);
    const uint64_t effRow = (rowBytes <= bpr) ? rowBytes : bpr;
    if (effRow < 16ULL) return 0ULL;
    const uint64_t h = static_cast<uint64_t>(entry->_height);
    const uint64_t x0 = ((effRow / 3ULL) & ~7ULL);
    const uint64_t x1 = (((effRow * 2ULL) / 3ULL) & ~7ULL);
    const uint8_t *basePtr = static_cast<const uint8_t *>(srcY->_cpuBase);
    uint64_t hash = 14695981039346656037ULL;
    for (uint64_t r = 0ULL; r < 12ULL; ++r) {
        const uint64_t y = (h * (r + 1ULL)) / 13ULL;
        const uint64_t o0 = y * bpr + x0;
        const uint64_t o1 = y * bpr + x1;
        if (o1 + 8ULL > availBytes) return 0ULL;
        uint64_t w0 = 0ULL, w1 = 0ULL;
        memcpy(&w0, basePtr + o0, sizeof(w0));
        memcpy(&w1, basePtr + o1, sizeof(w1));
        hash ^= w0;
        hash *= 1099511628211ULL;
        hash ^= w1;
        hash *= 1099511628211ULL;
    }
    return hash ? hash : 1ULL;
}

static inline uint32_t nnv_ycbcr_csc_params_for_iosurface(IOSurfaceRef surf,
                                                          OSType fourcc,
                                                          uint32_t width,
                                                          uint32_t height,
                                                          NnvYcbcrCscParams *outParams) {
    // 0 = BT.709, 1 = BT.601, 2 = BT.2020, 3 = SMPTE 240M
    uint32_t matId = (width >= 1280U || height >= 720U) ? 0U : 1U;
    if (surf) {
        CFTypeRef mv = IOSurfaceCopyValue(surf, CFSTR("IOSurfaceYCbCrMatrix"));
        if (mv) {
            if (CFGetTypeID(mv) == CFStringGetTypeID()) {
                CFStringRef s = (CFStringRef)mv;
                if (CFStringCompare(s, CFSTR("ITU_R_709_2"), 0) == kCFCompareEqualTo) matId = 0U;
                else if (CFStringCompare(s, CFSTR("ITU_R_601_4"), 0) == kCFCompareEqualTo) matId = 1U;
                else if (CFStringCompare(s, CFSTR("ITU_R_2020"), 0) == kCFCompareEqualTo) matId = 2U;
                else if (CFStringCompare(s, CFSTR("SMPTE_240M_1995"), 0) == kCFCompareEqualTo) matId = 3U;
            }
            CFRelease(mv);
        }
    }
    const bool isP010 = (fourcc == 0x78343230U /* 'x420' */ || fourcc == 0x78663230U /* 'xf20' */);
    const bool isFull = (fourcc == 0x34323066U /* '420f' */ || fourcc == 0x78663230U /* 'xf20' */);

    // Note: P010 ('x420'/'xf20') stores 10-bit values in MSBs [15:6] of uint16 (raw10 << 6),
    // sampled through R16Unorm / RG16Unorm (hardware divides uint16 by 65535.0).
    float yOff = 0.0f, yScale = 1.0f, cOff = 128.0f / 255.0f, cScale = 1.0f;
    if (isP010) {
        cOff = 32768.0f / 65535.0f;
        if (!isFull) {
            yOff = 4096.0f / 65535.0f;
            yScale = 65535.0f / 56064.0f; // 65535 / (876 * 64)
            cScale = 65535.0f / 57344.0f; // 65535 / (896 * 64)
        } else {
            yScale = 65535.0f / 65472.0f; // 65535 / (1023 * 64)
            cScale = 65535.0f / 65472.0f;
        }
    } else {
        cOff = 128.0f / 255.0f;
        if (!isFull) {
            yOff = 16.0f / 255.0f;
            yScale = 255.0f / 219.0f;
            cScale = 255.0f / 224.0f;
        }
    }

    float krCr = 1.5748f, kgCb = 0.187324f, kgCr = 0.468124f, kbCb = 1.8556f; // BT.709
    if (matId == 1U) {
        krCr = 1.402f; kgCb = 0.344136f; kgCr = 0.714136f; kbCb = 1.772f;     // BT.601
    } else if (matId == 2U) {
        krCr = 1.4746f; kgCb = 0.164553f; kgCr = 0.571353f; kbCb = 1.8814f;   // BT.2020
    } else if (matId == 3U) {
        krCr = 1.576f; kgCb = 0.22668f; kgCr = 0.47664f; kbCb = 1.826f;       // SMPTE 240M
    }

    if (outParams) {
        outParams->rowR[0] = yScale;
        outParams->rowR[1] = 0.0f;
        outParams->rowR[2] = krCr * cScale;
        outParams->rowR[3] = -yScale * yOff - krCr * cScale * cOff;

        outParams->rowG[0] = yScale;
        outParams->rowG[1] = -kgCb * cScale;
        outParams->rowG[2] = -kgCr * cScale;
        outParams->rowG[3] = -yScale * yOff + (kgCb + kgCr) * cScale * cOff;

        outParams->rowB[0] = yScale;
        outParams->rowB[1] = kbCb * cScale;
        outParams->rowB[2] = 0.0f;
        outParams->rowB[3] = -yScale * yOff - kbCb * cScale * cOff;

        outParams->invSize[0] = width ? (1.0f / static_cast<float>(width)) : 0.0f;
        outParams->invSize[1] = height ? (1.0f / static_cast<float>(height)) : 0.0f;
        outParams->width = width;
        outParams->height = height;
    }
    return (matId << 4U) | (isP010 ? 2U : 0U) | (isFull ? 1U : 0U);
}

static void nnv_refresh_ycbcr_rgb_texture(NNVTexture *tex, NNVCommandBuffer *callerCb, uint32_t pinHalfMask) {
    if (!tex || !tex->_ycbcrSourceY || !tex->_ycbcrSourceUV || !tex->_ycbcrRgbEntry || !tex->_iosurface) {
        return;
    }
    NNVYcbcrRgbEntry *entry = tex->_ycbcrRgbEntry;
    const uint64_t cbSeq = callerCb ? callerCb->_cbSeqId : 0ULL;
    const bool converted = entry->_hasConverted.load(std::memory_order_acquire);
    const bool forced = entry->_forceRefresh.load(std::memory_order_acquire);
    if (__builtin_expect(converted && !forced && cbSeq != 0ULL &&
                         entry->_lastRefreshCbSeq.load(std::memory_order_relaxed) == cbSeq, 1)) {
        return;
    }
    const uint32_t curSeed = IOSurfaceGetSeed(tex->_iosurface);
    const uint64_t curHash = nnv_ycbcr_sample_hash(tex);
    if (__builtin_expect(converted && !forced &&
                         entry->_lastSeed.load(std::memory_order_relaxed) == curSeed &&
                         curHash != 0ULL &&
                         entry->_lastSampleHash.load(std::memory_order_relaxed) == curHash, 1)) {
        if (cbSeq != 0ULL) entry->_lastRefreshCbSeq.store(cbSeq, std::memory_order_relaxed);
        return;
    }
    NNVDeviceState *st = tex->_state;
    if (!st || st->_tearingDown.load(std::memory_order_acquire) || ![st ensureHwRuntime] || !st->_hasGrCh) {
        return;
    }
    id<MTLComputePipelineState> pso = [st ycbcrToRgbPso];
    if (!pso) return;
    id<MTLCommandQueue> q = [st internalYcbcrQueue];
    if (!q) return;

    // Keep caller's unflushed inline upload half(ves) pinned across mid-encoder flushGrBatch +
    // internalYcbcrQueue compute submission so _uploadBo cannot rotate and overwrite set*Bytes data.
    struct ScopedUploadPin {
        NNVDeviceState *state;
        uint32_t mask;
        ScopedUploadPin(NNVDeviceState *s, uint32_t m) : state(s), mask(m & 3U) {
            if (state && mask != 0U) {
                os_unfair_lock_lock(&state->_lock);
                if (mask & 1U) state->_uploadHalfRefs[0]++;
                if (mask & 2U) state->_uploadHalfRefs[1]++;
                os_unfair_lock_unlock(&state->_lock);
            }
        }
        ~ScopedUploadPin() {
            if (state && mask != 0U) {
                os_unfair_lock_lock(&state->_lock);
                if ((mask & 1U) && state->_uploadHalfRefs[0] > 0U) state->_uploadHalfRefs[0]--;
                if ((mask & 2U) && state->_uploadHalfRefs[1] > 0U) state->_uploadHalfRefs[1]--;
                os_unfair_lock_unlock(&state->_lock);
            }
        }
    } uploadPin(st, pinHalfMask);

    NnvYcbcrCscParams params{};
    const OSType fourcc = IOSurfaceGetPixelFormat(tex->_iosurface);
    const uint32_t matKey = nnv_ycbcr_csc_params_for_iosurface(
        tex->_iosurface, fourcc, entry->_width, entry->_height, &params);

    // Flush any prior GR draws buffered in callerCb BEFORE overwriting entry->_rgbTex so
    // strict hardware FIFO ordering is preserved (prior reads -> CSC write -> new reads).
    if (callerCb && !callerCb->_grPendingWords.empty()) {
        [callerCb flushGrBatch];
    }

    std::lock_guard<std::mutex> g(st->_ycbcrSubmitMu);
    const uint32_t seedNow = IOSurfaceGetSeed(tex->_iosurface);
    const uint64_t hashNow = nnv_ycbcr_sample_hash(tex);
    const bool forcedNow = entry->_forceRefresh.load(std::memory_order_acquire);
    if (entry->_hasConverted.load(std::memory_order_acquire) &&
        !forcedNow &&
        entry->_lastSeed.load(std::memory_order_relaxed) == seedNow &&
        hashNow != 0ULL &&
        entry->_lastSampleHash.load(std::memory_order_relaxed) == hashNow &&
        entry->_lastMatrixKey.load(std::memory_order_relaxed) == matKey) {
        if (cbSeq != 0ULL) entry->_lastRefreshCbSeq.store(cbSeq, std::memory_order_relaxed);
        return;
    }

    NNVTexture *srcY = tex->_ycbcrSourceY;
    NNVTexture *srcUV = tex->_ycbcrSourceUV;
    NNVTexture *dstRgb = entry->_rgbTex;
    if (!srcY || !srcUV || !dstRgb) return;

    // Force unaligned-stride plane shadows (if any) and GA10B L2 cache to re-read fresh Y/UV bytes
    // even when VtHost P3 updated the pooled IOSurface without bumping IOSurfaceGetSeed.
    [srcY markModified];
    [srcUV markModified];
    if (srcY->_bo.handle != 0) [st syncBo:&srcY->_bo flags:NNV_SYNC_FLAG_FOR_GPU];
    if (srcUV->_bo.handle != 0) [st syncBo:&srcUV->_bo flags:NNV_SYNC_FLAG_FOR_GPU];

    NNVCommandBuffer *cb = (NNVCommandBuffer *)[q commandBuffer];
    if (!cb) return;
    NNVComputeCommandEncoder *enc = (NNVComputeCommandEncoder *)[cb computeCommandEncoder];
    if (!enc) return;
    [enc setComputePipelineState:pso];
    [enc setTexture:srcY atIndex:0];
    [enc setTexture:srcUV atIndex:1];
    [enc setTexture:dstRgb atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    const NSUInteger tgW = 16U;
    const NSUInteger tgH = 8U;
    const NSUInteger gridW = (static_cast<NSUInteger>(entry->_width) + tgW - 1U) / tgW;
    const NSUInteger gridH = (static_cast<NSUInteger>(entry->_height) + tgH - 1U) / tgH;
    [enc dispatchThreadgroups:MTLSizeMake(gridW, gridH, 1U)
        threadsPerThreadgroup:MTLSizeMake(tgW, tgH, 1U)];
    [enc endEncoding];
    [cb emitInBandGrBarrier];
    // Synchronously submits pushbuf to GR GPFIFO on the calling thread (zero GPU wait in async mode),
    // guaranteeing the compute CSC executes strictly before the caller's render/blit pass.
    [cb commit];
    [dstRgb markModified];

    entry->_lastSeed.store(seedNow, std::memory_order_relaxed);
    entry->_lastSampleHash.store(hashNow, std::memory_order_relaxed);
    entry->_lastMatrixKey.store(matKey, std::memory_order_relaxed);
    if (cbSeq != 0ULL) entry->_lastRefreshCbSeq.store(cbSeq, std::memory_order_relaxed);
    entry->_forceRefresh.store(false, std::memory_order_release);
    entry->_hasConverted.store(true, std::memory_order_release);
}

// ============================================================================
// Dynamic _MTLDevice Subclass Methods (#179.4)
// ============================================================================
static Class nnv_metal_device_class(void);
static inline Class nnv_device_superclass(void) {
    Class devCls = nnv_metal_device_class();
    return devCls ? class_getSuperclass(devCls) : Nil;
}

static dispatch_queue_t nnv_async_compile_queue(void) {
    qos_class_t qos = qos_class_self();
    if (qos == QOS_CLASS_UNSPECIFIED || qos == QOS_CLASS_USER_INTERACTIVE) {
        qos = QOS_CLASS_USER_INITIATED;
    }
    return dispatch_get_global_queue(qos, 0);
}

// Dispatch asynchronous shader/PSO compile work onto the global concurrent GCD queue at caller QoS
// (capped at USER_INITIATED), matching upstream a21c97d / Apple Metal async scheduling without a
// semaphore throttle that under-utilizes CPU cores or causes libdispatch worker overcommit.
static void nnv_dispatch_async_compile(dispatch_block_t block) {
    if (!block) return;
    dispatch_async(nnv_async_compile_queue(), [block copy]);
}

typedef void (^NnvCodeGenReply)(int32_t status, const void *reply, size_t length, const char *message);

static inline qos_class_t nnv_floor_live_qos(qos_class_t qos) {
    if (qos == QOS_CLASS_UNSPECIFIED) return QOS_CLASS_USER_INTERACTIVE;
    return qos < QOS_CLASS_UTILITY ? QOS_CLASS_UTILITY : qos;
}

static constexpr uint32_t kNnvMaxCompilerWorkers = 8u;
static constexpr uint32_t kNnvDefaultCompilerWorkers = 6u;

class NnvLargeStackPool {
public:
    static constexpr size_t kStackBytes = 16u << 20;

    explicit NnvLargeStackPool(uint32_t maxWorkers)
        : maxWorkers_(std::max(1u, std::min(maxWorkers, kNnvMaxCompilerWorkers))) {}

    uint32_t maxWorkers() const { return maxWorkers_; }

    bool run(void (^body)(uint32_t slotIdx), qos_class_t callerQos = qos_class_self()) {
        std::unique_lock<std::mutex> g(lock_);
        qos_class_t reqQos = nnv_floor_live_qos(callerQos);

        int slotIdx = acquireSlotLocked(g, reqQos);
        if (slotIdx < 0) return false;

        Slot &slot = slots_[slotIdx];
        const qos_class_t launchQos = std::max(reqQos, maxWaitingQosLocked());
        slot.busy = true;
        slot.activeTaskRunning = true;
        slot.block = body;
        slot.activeQos = launchQos;
        slot.done = false;
        ++activeCount_;
        if (activeCount_ > peakActive_) peakActive_ = activeCount_;

        slot.wake.notify_one();
        if (!waiting_.empty() && (findIdleStartedLocked() >= 0 || findUnstartedLocked() >= 0)) {
            slotFree_.notify_all();
        }
        slot.finished.wait(g, [&] { return slot.done; });

        const uint64_t doneJobs = ++jobs_;
        const uint64_t boosts = qosBoosts_;
        const uint64_t waitHits = contendedWaits_;
        const uint32_t startedNow = startedCount_;
        const uint32_t peakNow = peakActive_;
        if (activeCount_ > 0) --activeCount_;
        slot.busy = false;
        g.unlock();
        slotFree_.notify_all();

        static const bool sLogAll = []() {
            const char *e = getenv("NATIVE_METAL_LOG_LARGE_STACK");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        if (sLogAll || doneJobs == 1 || (doneJobs % 16) == 0) {
            nnv_klog("LargeStackPool jobs=%llu workers=%u/%u peak=%u contended=%llu qos_boosts=%llu",
                     (unsigned long long)doneJobs, (unsigned)startedNow, (unsigned)maxWorkers_,
                     (unsigned)peakNow, (unsigned long long)waitHits, (unsigned long long)boosts);
        }
        return true;
    }

private:
    struct Waiting {
        uint64_t seq = 0;
        qos_class_t qos = QOS_CLASS_UTILITY;
    };

    struct Slot {
        NnvLargeStackPool *pool = nullptr;
        uint32_t index = 0;
        pthread_t thread{};
        bool started = false;
        bool failed = false;
        bool busy = false;
        bool activeTaskRunning = false;
        bool done = false;
        void (^block)(uint32_t) = nullptr;
        qos_class_t activeQos = QOS_CLASS_UTILITY;
        std::vector<pthread_override_t> activeOverrides;
        std::condition_variable wake;
        std::condition_variable finished;
    };

    int findIdleStartedLocked() const {
        for (uint32_t i = 0; i < maxWorkers_; ++i) {
            if (slots_[i].started && !slots_[i].busy) return (int)i;
        }
        return -1;
    }

    int findUnstartedLocked() const {
        for (uint32_t i = 0; i < maxWorkers_; ++i) {
            if (!slots_[i].started && !slots_[i].failed && !slots_[i].busy) return (int)i;
        }
        return -1;
    }

    bool startSlotLocked(uint32_t idx) {
        Slot &slot = slots_[idx];
        slot.pool = this;
        slot.index = idx;
        pthread_attr_t attr;
        if (pthread_attr_init(&attr) != 0) {
            slot.failed = true;
            return false;
        }
        const bool ok = (pthread_attr_setstacksize(&attr, kStackBytes) == 0) &&
                        (pthread_create(&slot.thread, &attr, &NnvLargeStackPool::entry, &slot) == 0);
        pthread_attr_destroy(&attr);
        if (ok) {
            slot.started = true;
            ++startedCount_;
            return true;
        }
        slot.failed = true;
        return false;
    }

    int tryClaimOrStartSlotLocked() {
        int idx = findIdleStartedLocked();
        if (idx >= 0) return idx;
        while ((idx = findUnstartedLocked()) >= 0) {
            if (startSlotLocked((uint32_t)idx)) return idx;
        }
        return -1;
    }

    int acquireSlotLocked(std::unique_lock<std::mutex> &g, qos_class_t &reqQos) {
        if (waiting_.empty()) {
            int idx = tryClaimOrStartSlotLocked();
            if (idx >= 0) return idx;
        }
        if (startedCount_ == 0 && findUnstartedLocked() < 0) return -1;

        const uint64_t seq = nextSeq_++;
        waiting_.push_back({seq, reqQos});
        boostActiveLocked(reqQos);

        int claimed = -1;
        slotFree_.wait(g, [&] {
            if (!isNextWaiterLocked(seq)) return false;
            claimed = tryClaimOrStartSlotLocked();
            return claimed >= 0 || (startedCount_ == 0 && findUnstartedLocked() < 0);
        });
        for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
            if (it->seq == seq) {
                if (it->qos > reqQos) reqQos = it->qos;
                waiting_.erase(it);
                break;
            }
        }
        if (claimed < 0) {
            slotFree_.notify_all();
        }
        return claimed;
    }

    qos_class_t maxWaitingQosLocked() const {
        qos_class_t best = QOS_CLASS_UTILITY;
        for (const Waiting &w : waiting_) {
            if (w.qos > best) best = w.qos;
        }
        return best;
    }

    bool isNextWaiterLocked(uint64_t seq) const {
        const Waiting *best = nullptr;
        for (const Waiting &w : waiting_) {
            if (!best || w.qos > best->qos || (w.qos == best->qos && w.seq < best->seq)) {
                best = &w;
            }
        }
        return best && best->seq == seq;
    }

    void boostActiveLocked(qos_class_t target) {
        ++contendedWaits_;
        for (uint32_t i = 0; i < maxWorkers_; ++i) {
            Slot &slot = slots_[i];
            if (!slot.started || !slot.activeTaskRunning || target <= slot.activeQos) continue;
            slot.activeQos = target;
            if (pthread_override_t tok = pthread_override_qos_class_start_np(slot.thread, target, 0)) {
                slot.activeOverrides.push_back(tok);
                ++qosBoosts_;
            }
        }
    }

    static void *entry(void *arg) {
        Slot *slot = static_cast<Slot *>(arg);
        slot->pool->loop(*slot);
        return nullptr;
    }

    void loop(Slot &slot) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::unique_lock<std::mutex> g(lock_);
        for (;;) {
            slot.wake.wait(g, [&] { return slot.block != nullptr; });
            void (^work)(uint32_t) = slot.block;
            const qos_class_t qos = slot.activeQos;
            const uint32_t idx = slot.index;
            slot.block = nullptr;
            g.unlock();

            pthread_set_qos_class_self_np(qos, 0);
            @autoreleasepool {
                work(idx);
            }

            std::vector<pthread_override_t> toEnd;
            g.lock();
            slot.activeTaskRunning = false;
            toEnd.swap(slot.activeOverrides);
            g.unlock();

            for (pthread_override_t tok : toEnd) {
                if (tok) pthread_override_qos_class_end_np(tok);
            }
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

            g.lock();
            slot.done = true;
            slot.finished.notify_one();
        }
    }

    uint32_t maxWorkers_ = kNnvDefaultCompilerWorkers;
    uint32_t startedCount_ = 0;
    uint32_t activeCount_ = 0;
    uint32_t peakActive_ = 0;
    std::mutex lock_;
    std::condition_variable slotFree_;
    Slot slots_[kNnvMaxCompilerWorkers];
    std::vector<Waiting> waiting_;
    uint64_t nextSeq_ = 1;
    uint64_t jobs_ = 0;
    uint64_t contendedWaits_ = 0;
    uint64_t qosBoosts_ = 0;
};

static uint32_t nnv_compiler_worker_count(void) {
    static uint32_t sCount = kNnvDefaultCompilerWorkers;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *env = getenv("NATIVE_METAL_COMPILER_WORKERS");
        if (env && env[0] != '\0') {
            char *end = nullptr;
            const unsigned long parsed = strtoul(env, &end, 10);
            if (end && end != env) {
                if (parsed < 1ul) sCount = 1u;
                else if (parsed > kNnvMaxCompilerWorkers) sCount = kNnvMaxCompilerWorkers;
                else sCount = (uint32_t)parsed;
            }
        }
    });
    return sCount;
}

static void nnv_on_large_stack(void (^body)(uint32_t slotIdx)) {
    static NnvLargeStackPool *sPool = nullptr;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        sPool = new NnvLargeStackPool(nnv_compiler_worker_count());
    });
    if (!sPool || !sPool->run(body)) {
        static std::mutex sFallbackLock;
        std::lock_guard<std::mutex> guard(sFallbackLock);
        @autoreleasepool {
            body(0u);
        }
    }
}

// Extract a single function's wrapped AIR bitcode slice from an MTLB container for MTLCompiler requests 5/14.
static NSData *nnv_extract_function_bitcode(NSData *metallib, NSString *funcName) {
    if (!metallib || !funcName || metallib.length < 88u) return nil;
    const uint8_t *file = static_cast<const uint8_t *>(metallib.bytes);
    const size_t length = metallib.length;
    const char *wanted = funcName.UTF8String;
    if (!file || !wanted || memcmp(file, "MTLB", 4) != 0) return nil;
    uint64_t listAt = 0, bitcodeAt = 0, bitcodeSize = 0;
    memcpy(&listAt, file + 24, 8);
    memcpy(&bitcodeAt, file + 72, 8);
    memcpy(&bitcodeSize, file + 80, 8);
    if (listAt > length - 4 || bitcodeAt > length || bitcodeSize > length - bitcodeAt) return nil;
    uint32_t count = 0;
    memcpy(&count, file + listAt, 4);
    size_t at = (size_t)listAt + 4;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t size = 0;
        if (at > length - 4) return nil;
        memcpy(&size, file + at, 4);
        if (size < 8 || size > length - at) return nil;
        const size_t end = at + size;
        std::string name;
        uint64_t bytes = 0, offset = 0;
        bool sized = false, placed = false;
        for (size_t t = at + 4; t + 4 <= end && memcmp(file + t, "ENDT", 4) != 0;) {
            if (t + 6 > end) return nil;
            uint16_t n = 0;
            memcpy(&n, file + t + 4, 2);
            const uint8_t *v = file + t + 6;
            if (n > end - (t + 6)) return nil;
            if (memcmp(file + t, "NAME", 4) == 0) name.assign(reinterpret_cast<const char *>(v), strnlen(reinterpret_cast<const char *>(v), n));
            else if (memcmp(file + t, "MDSZ", 4) == 0 && n >= 8) { memcpy(&bytes, v, 8); sized = true; }
            else if (memcmp(file + t, "OFFT", 4) == 0 && n >= 24) { memcpy(&offset, v + 16, 8); placed = true; }
            t += 6 + n;
        }
        if (name == wanted) {
            if (!sized || !placed || offset > bitcodeSize || bytes > bitcodeSize - offset) return nil;
            return [NSData dataWithBytes:file + bitcodeAt + offset length:(NSUInteger)bytes];
        }
        at = end;
    }
    return nil;
}

static NSData *nnv_mtlcompiler_codegen(uint32_t reqType,
                                       const std::vector<uint8_t> &request,
                                       NSString **outWarnings,
                                       NSString **outFailure) {
    static void *(*sCreateFn)(const char *) = nullptr;
    static void (*sBuild)(void *, void *, uint32_t, const void *, size_t, NnvCodeGenReply) = nullptr;
    static std::atomic<void *> sServices[kNnvMaxCompilerWorkers];
    static std::mutex sSvcInitLock;
    static dispatch_once_t sOnce;
    dispatch_once(&sOnce, ^{
        for (uint32_t i = 0; i < kNnvMaxCompilerWorkers; ++i) {
            sServices[i].store(nullptr, std::memory_order_relaxed);
        }
        static const char kFramework[] = "/System/Library/PrivateFrameworks/MTLCompiler.framework";
        std::string path = std::string(kFramework) + "/MTLCompiler";
        void *library = dlopen(path.c_str(), RTLD_NOW);
        if (!library) {
            static const char kPrefix[] = "/System/Library/PrivateFrameworks/MTLCompiler.framework/Versions/";
            for (uint32_t i = 0, n = _dyld_image_count(); i < n && !library; ++i) {
                const char *imgName = _dyld_get_image_name(i);
                const char *slash = imgName ? strrchr(imgName, '/') : nullptr;
                if (!imgName || !strstr(imgName, "/Metal.framework/") || !slash || strcmp(slash, "/Metal") != 0) continue;
                unsigned long size = 0;
                const char *strings = reinterpret_cast<const char *>(getsectiondata(
                    reinterpret_cast<const struct mach_header_64 *>(_dyld_get_image_header(i)),
                    "__TEXT", "__cstring", &size));
                for (unsigned long at = 0; strings && at + sizeof(kPrefix) < size;) {
                    const char *text = strings + at;
                    const size_t len = strnlen(text, size - at);
                    if (strncmp(text, kPrefix, sizeof(kPrefix) - 1) == 0 &&
                        len > sizeof(kPrefix) && strcmp(text + len - 12, "/MTLCompiler") == 0) {
                        path.assign(text, len);
                        library = dlopen(path.c_str(), RTLD_NOW);
                        break;
                    }
                    at += len + 1;
                }
            }
        }
        if (!library && access((std::string(kFramework) + "/Versions/Current/MTLCompiler").c_str(), R_OK) == 0) {
            path = std::string(kFramework) + "/Versions/Current/MTLCompiler";
            library = dlopen(path.c_str(), RTLD_NOW);
        }
        if (!library) {
            unsigned long highest = 0;
            NSArray<NSString *> *entries = [[NSFileManager defaultManager]
                contentsOfDirectoryAtPath:[@(kFramework) stringByAppendingString:@"/Versions"] error:nil];
            for (NSString *entry in entries) {
                const unsigned long ver = strtoul(entry.UTF8String, nullptr, 10);
                if (ver > highest && [entry isEqualToString:[NSString stringWithFormat:@"%lu", ver]]) {
                    highest = ver;
                }
            }
            if (highest > 0) {
                path = std::string(kFramework) + "/Versions/" + std::to_string(highest) + "/MTLCompiler";
                library = dlopen(path.c_str(), RTLD_NOW);
            }
        }
        sCreateFn = library ? reinterpret_cast<void *(*)(const char *)>(dlsym(library, "MTLCodeGenServiceCreate")) : nullptr;
        sBuild = library ? reinterpret_cast<void (*)(void *, void *, uint32_t, const void *, size_t, NnvCodeGenReply)>(dlsym(library, "MTLCodeGenServiceBuildRequest")) : nullptr;
        void *svc0 = (sCreateFn && sBuild) ? sCreateFn("native-nvidia-metal") : nullptr;
        sServices[0].store(svc0, std::memory_order_release);
        nnv_klog("MTLCompiler init path=%s service0=%p build=%p workers=%u",
                 path.c_str(), svc0, reinterpret_cast<void *>(sBuild), nnv_compiler_worker_count());
    });
    if (!sServices[0].load(std::memory_order_acquire) || !sBuild) {
        if (outFailure) *outFailure = @"MTLCompiler.framework codegen service unavailable";
        return nil;
    }
    __block NSData *metallib = nil;
    __block NSString *warned = nil;
    __block NSString *message = nil;
    __block bool called = false;
    nnv_on_large_stack(^(uint32_t slotIdx) {
        const uint32_t safeSlot = (slotIdx < kNnvMaxCompilerWorkers) ? slotIdx : 0u;
        void *slotService = sServices[safeSlot].load(std::memory_order_acquire);
        if (!slotService) {
            std::lock_guard<std::mutex> initGuard(sSvcInitLock);
            slotService = sServices[safeSlot].load(std::memory_order_relaxed);
            if (!slotService && sCreateFn) {
                slotService = sCreateFn("native-nvidia-metal");
                if (slotService) {
                    sServices[safeSlot].store(slotService, std::memory_order_release);
                    nnv_klog("MTLCompiler lazy slot=%u service=%p", safeSlot, slotService);
                }
            }
        }
        if (!slotService) {
            message = @"MTLCompiler slot codegen service unavailable";
            return;
        }
        sBuild(slotService, nullptr, reqType, request.data(), request.size(),
               ^(int32_t status, const void *reply, size_t length, const char *why) {
            called = true;
            uint32_t header = 0, warning = 0;
            if (reply && length >= 16) {
                memcpy(&header, static_cast<const uint8_t *>(reply) + 8, 4);
                memcpy(&warning, static_cast<const uint8_t *>(reply) + 12, 4);
            }
            if (status != 0 || !reply || length < 16 || (uint64_t)header + (uint64_t)warning > length) {
                message = (why && *why)
                    ? [NSString stringWithUTF8String:why]
                    : [NSString stringWithFormat:@"MTLCompiler failed (status=%d)", status];
                return;
            }
            if (warning > 0) {
                warned = [[NSString alloc] initWithBytes:static_cast<const uint8_t *>(reply) + header
                                                  length:warning
                                                encoding:NSUTF8StringEncoding];
            }
            metallib = [NSData dataWithBytes:static_cast<const uint8_t *>(reply) + header + warning
                                      length:length - header - warning];
        });
    });
    if (!called && !message) message = @"MTLCompiler did not answer";
    if (outWarnings) *outWarnings = warned;
    if (outFailure) *outFailure = message;
    return message ? nil : metallib;
}

static NSString *nnv_msl_quote_arg(NSString *text) {
    if (!text) return @"";
    if ([text rangeOfCharacterFromSet:[NSCharacterSet characterSetWithCharactersInString:@" \t\"\'"]].location == NSNotFound) {
        return text;
    }
    NSString *escaped = [[text stringByReplacingOccurrencesOfString:@"\\" withString:@"\\\\"]
                         stringByReplacingOccurrencesOfString:@"\"" withString:@"\\\""];
    return [NSString stringWithFormat:@"\"%@\"", escaped];
}

static NSString *nnv_msl_cache_dir(BOOL *outMetalSandboxNaming) {
    static NSString *sDir = nil;
    static BOOL sMetalNaming = NO;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *disableEnv = getenv("NATIVE_METAL_DISABLE_DISK_CACHE");
        if (disableEnv && disableEnv[0] == '1') {
            return;
        }
        BOOL metalNaming = NO;
        sDir = [nnv_pick_writable_cache_dir(@"NativeNvidiaMetal-msl-cache",
                                            "libraries", NO, &metalNaming) copy];
        sMetalNaming = metalNaming;
    });
    if (outMetalSandboxNaming) *outMetalSandboxNaming = sMetalNaming;
    return sDir;
}

static NSString *nnv_msl_modules_cache_dir(void) {
    static NSString *sDir = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        sDir = [nnv_pick_writable_cache_dir(@"NativeNvidiaMetal-msl-modules",
                                            nullptr, YES, nullptr) copy];
    });
    return sDir;
}

static NSString *nnv_msl_compile_args(MTLCompileOptions *options,
                                      NSString *source,
                                      NSString **outCacheKeyArgs) {
    NSUInteger srcLang = 0;
    const SEL srcLangSel = sel_registerName("sourceLanguage");
    if (options && [options respondsToSelector:srcLangSel]) {
        srcLang = ((NSUInteger (*)(id, SEL))objc_msgSend)(options, srcLangSel);
    }
    if (srcLang == 1u) {
        NSMutableArray<NSString *> *clArgs = [NSMutableArray arrayWithObjects:@"-x", @"cl", @"-finclude-default-header", nil];
        NSDictionary<NSString *, NSObject *> *macros = options ? options.preprocessorMacros : nil;
        if (macros.count > 0) {
            NSArray<NSString *> *sortedKeys = [[macros allKeys] sortedArrayUsingSelector:@selector(compare:)];
            for (NSString *name in sortedKeys) {
                NSObject *val = macros[name];
                if (!name || !val) continue;
                [clArgs addObject:nnv_msl_quote_arg([NSString stringWithFormat:@"-D%@=%@", name, val])];
            }
        }
        const SEL addArgsSel = sel_registerName("additionalCompilerArguments");
        if (options && [options respondsToSelector:addArgsSel]) {
            id raw = ((id (*)(id, SEL))objc_msgSend)(options, addArgsSel);
            if ([raw isKindOfClass:[NSString class]] && [(NSString *)raw length] > 0) {
                [clArgs addObject:(NSString *)raw];
            }
        }
        if (outCacheKeyArgs) {
            *outCacheKeyArgs = [clArgs componentsJoinedByString:@" "];
        }
        return [clArgs componentsJoinedByString:@" "];
    }
    NSMutableArray<NSString *> *args = [NSMutableArray arrayWithObjects:@"--driver-mode=metal", @"-x", @"metal", nil];
    const NSUInteger version = (options && options.languageVersion)
        ? (NSUInteger)options.languageVersion
        : (NSUInteger)MTLLanguageVersion3_1;
    const unsigned major = (unsigned)(version >> 16);
    const unsigned minor = (unsigned)(version & 0xffffu);
#if TARGET_OS_OSX
    [args addObject:[NSString stringWithFormat:(major >= 3u ? @"-std=metal%u.%u" : @"-std=macos-metal%u.%u"), major, minor]];
#else
    [args addObject:[NSString stringWithFormat:(major >= 3u ? @"-std=metal%u.%u" : @"-std=ios-metal%u.%u"), major, minor]];
#endif

    const SEL modeSel = sel_registerName("mathMode");
    const SEL fnSel = sel_registerName("mathFloatingPointFunctions");
    NSString *modeName = nil;
    NSString *fnName = nil;
    if (options && [options respondsToSelector:modeSel] && [options respondsToSelector:fnSel]) {
        switch (((NSInteger (*)(id, SEL))objc_msgSend)(options, modeSel)) {
            case 0: modeName = @"safe"; break;
            case 1: modeName = @"relaxed"; break;
            case 2: modeName = @"fast"; break;
            default: break;
        }
        switch (((NSInteger (*)(id, SEL))objc_msgSend)(options, fnSel)) {
            case 0: fnName = @"fast"; break;
            case 1: fnName = @"precise"; break;
            default: break;
        }
    }
    if (modeName && fnName) {
        [args addObject:[@"-fmetal-math-mode=" stringByAppendingString:modeName]];
        [args addObject:[@"-fmetal-math-fp32-functions=" stringByAppendingString:fnName]];
    } else {
        const SEL fastSel = sel_registerName("fastMathEnabled");
        const BOOL fast = (options && [options respondsToSelector:fastSel])
            ? ((BOOL (*)(id, SEL))objc_msgSend)(options, fastSel)
            : YES;
        [args addObject:(fast ? @"-ffast-math" : @"-fno-fast-math")];
    }
    if (options && options.preserveInvariance) {
        [args addObject:@"-fpreserve-invariance"];
    }
    if (options && options.optimizationLevel == MTLLibraryOptimizationLevelSize) {
        [args addObject:@"-Os"];
    }
    NSDictionary<NSString *, NSObject *> *macros = options ? options.preprocessorMacros : nil;
    if (macros.count > 0) {
        NSArray<NSString *> *sortedKeys = [[macros allKeys] sortedArrayUsingSelector:@selector(compare:)];
        for (NSString *name in sortedKeys) {
            NSObject *val = macros[name];
            if (!name || !val) continue;
            [args addObject:nnv_msl_quote_arg([NSString stringWithFormat:@"-D%@=%@", name, val])];
        }
    }
    NSString *extraArgs = nil;
    const SEL extraSel = sel_registerName("additionalCompilerArguments");
    if (options && [options respondsToSelector:extraSel]) {
        id raw = ((id (*)(id, SEL))objc_msgSend)(options, extraSel);
        if ([raw isKindOfClass:[NSString class]] && [(NSString *)raw length] > 0) {
            extraArgs = (NSString *)raw;
            [args addObject:extraArgs];
        }
    }
    const BOOL needsCoreImageHeaders =
        (extraArgs && [extraArgs containsString:@"_BUILDING_CORE_IMAGE_LIB_"]) ||
        (source && [source containsString:@"CIKernelMetalLib.h"]);
    if (needsCoreImageHeaders) {
        static BOOL sHasCiHeaders = NO;
        static dispatch_once_t sCiOnce;
        dispatch_once(&sCiOnce, ^{
            sHasCiHeaders = (access("/System/Library/Frameworks/CoreImage.framework/Versions/A/Headers/CIKernelMetalLib.h", R_OK) == 0);
        });
        if (sHasCiHeaders) {
            [args addObject:@"-I/System/Library/Frameworks/CoreImage.framework/Versions/A/Headers"];
        }
    }
    if (outCacheKeyArgs) {
        *outCacheKeyArgs = [args componentsJoinedByString:@" "];
    }
    NSString *modCacheDir = nnv_msl_modules_cache_dir();
    if (modCacheDir.length > 0) {
        [args addObject:nnv_msl_quote_arg([@"-fmodules-cache-path=" stringByAppendingString:modCacheDir])];
    }
    return [args componentsJoinedByString:@" "];
}

static const std::string &nnv_kern_osversion(void) {
    static std::string sVer;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        char buf[128]{};
        size_t len = sizeof(buf) - 1u;
        if (sysctlbyname("kern.osversion", buf, &len, nullptr, 0) == 0 && len > 0u) {
            buf[len] = '\0';
            sVer.assign(buf);
        } else {
            sVer = "unknown";
        }
    });
    return sVer;
}

static BOOL nnv_msl_options_supported_inprocess(MTLCompileOptions *options) {
    if (!options) return YES;
    if (options.libraryType != MTLLibraryTypeExecutable) return NO;
    if (options.installName.length > 0) return NO;
    if (options.libraries.count > 0) return NO;
    if (options.optimizationLevel != MTLLibraryOptimizationLevelDefault &&
        options.optimizationLevel != MTLLibraryOptimizationLevelSize) {
        return NO;
    }
    if ([options respondsToSelector:@selector(maxTotalThreadsPerThreadgroup)] &&
        options.maxTotalThreadsPerThreadgroup != 0) {
        return NO;
    }
    const SEL undefSel = sel_registerName("allowReferencingUndefinedSymbols");
    if ([options respondsToSelector:undefSel] &&
        ((BOOL (*)(id, SEL))objc_msgSend)(options, undefSel)) {
        return NO;
    }
    const SEL visSel = sel_registerName("compileSymbolVisibility");
    if ([options respondsToSelector:visSel] &&
        ((NSInteger (*)(id, SEL))objc_msgSend)(options, visSel) != 0) {
        return NO;
    }
    const SEL langSel = sel_registerName("sourceLanguage");
    if ([options respondsToSelector:langSel] &&
        ((NSInteger (*)(id, SEL))objc_msgSend)(options, langSel) != 0) {
        return NO;
    }
    const SEL logSel = sel_registerName("enableLogging");
    if ([options respondsToSelector:logSel] &&
        ((BOOL (*)(id, SEL))objc_msgSend)(options, logSel)) {
        return NO;
    }
    const SEL roundSel = sel_registerName("floatingPointConversionRoundingMode");
    if ([options respondsToSelector:roundSel] &&
        ((NSInteger (*)(id, SEL))objc_msgSend)(options, roundSel) != 0) {
        return NO;
    }
    return YES;
}

static NSString *nnv_msl_cache_path_and_digest(NSString *cacheKeyArgs,
                                               NSData *sourceUtf8,
                                               uint8_t outDigest[CC_SHA256_DIGEST_LENGTH],
                                               BOOL *outMetalSandboxNaming) {
    BOOL metalNaming = NO;
    NSString *cacheDir = nnv_msl_cache_dir(&metalNaming);
    if (outMetalSandboxNaming) *outMetalSandboxNaming = metalNaming;
    if (!cacheDir || cacheDir.length == 0 || !sourceUtf8) return nil;
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    static const char kTag[] = "nnv-msl-v2\0";
    CC_SHA256_Update(&ctx, kTag, (CC_LONG)sizeof(kTag));
    const std::string &osVer = nnv_kern_osversion();
    CC_SHA256_Update(&ctx, osVer.c_str(), (CC_LONG)(osVer.size() + 1u));
    if (cacheKeyArgs) {
        const char *a = cacheKeyArgs.UTF8String;
        if (a) CC_SHA256_Update(&ctx, a, (CC_LONG)(strlen(a) + 1));
    }
    CC_SHA256_Update(&ctx, sourceUtf8.bytes, (CC_LONG)sourceUtf8.length);
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    if (outDigest) {
        memcpy(outDigest, digest, CC_SHA256_DIGEST_LENGTH);
    }
    if (metalNaming) {
        uint64_t prefix = 0;
        for (int i = 0; i < 8; ++i) {
            prefix |= ((uint64_t)digest[i]) << (i * 8);
        }
        return [cacheDir stringByAppendingPathComponent:
                [NSString stringWithFormat:@"libraries%llu.data", (unsigned long long)prefix]];
    }
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        hex[i * 2] = kHex[digest[i] >> 4];
        hex[i * 2 + 1] = kHex[digest[i] & 0xF];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
    return [cacheDir stringByAppendingPathComponent:[NSString stringWithFormat:@"%s.mtlb", hex]];
}

// ============================================================================
// Process-Wide os_unfair_lock Hot In-Memory MSL->MTLB LRU Cache
// ============================================================================
static constexpr uint32_t kNnvHotMslCacheMaxEntries     = 128U;
static constexpr uint32_t kNnvHotMslCacheBuckets        = 256U;
static constexpr size_t   kNnvHotMslCacheMaxBytes       = 16ULL * 1024ULL * 1024ULL;
static constexpr size_t   kNnvHotMslCacheMaxSingleBytes = 2ULL * 1024ULL * 1024ULL;
static constexpr uint16_t kNnvHotMslNilIdx              = 0xFFFFU;

struct NnvHotMslSlot {
    std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> digest{};
    NSData *mtlbData = nil;
    uint16_t lruPrev = kNnvHotMslNilIdx;
    uint16_t lruNext = kNnvHotMslNilIdx;
    uint16_t hashNext = kNnvHotMslNilIdx;
    bool occupied = false;
};

struct NnvHotMslTable {
    NnvHotMslSlot slots[kNnvHotMslCacheMaxEntries]{};
    uint16_t buckets[kNnvHotMslCacheBuckets];
    uint16_t freeList[kNnvHotMslCacheMaxEntries];
    uint32_t freeCount = kNnvHotMslCacheMaxEntries;
    uint16_t lruHead = kNnvHotMslNilIdx;
    uint16_t lruTail = kNnvHotMslNilIdx;
    uint32_t count = 0U;
    size_t totalBytes = 0U;

    NnvHotMslTable() {
        for (uint32_t i = 0U; i < kNnvHotMslCacheBuckets; ++i) {
            buckets[i] = kNnvHotMslNilIdx;
        }
        for (uint32_t i = 0U; i < kNnvHotMslCacheMaxEntries; ++i) {
            freeList[i] = static_cast<uint16_t>(kNnvHotMslCacheMaxEntries - 1U - i);
        }
    }
};

static os_unfair_lock gHotMslCacheLock = OS_UNFAIR_LOCK_INIT;

static NnvHotMslTable *nnv_hot_msl_table(void) {
    static NnvHotMslTable *sTable = nullptr;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *e = getenv("NNV_HOT_SHADER_CACHE");
        if (!(e && e[0] == '0')) {
            sTable = new (std::nothrow) NnvHotMslTable();
        }
    });
    return sTable;
}

static inline uint32_t nnv_hot_msl_bucket(const uint8_t digest[CC_SHA256_DIGEST_LENGTH]) {
    uint64_t h = 0ULL;
    std::memcpy(&h, digest, sizeof(h));
    return static_cast<uint32_t>((h ^ (h >> 32U)) & (kNnvHotMslCacheBuckets - 1U));
}

static inline void nnv_hot_msl_lru_detach(NnvHotMslTable *t, uint16_t idx) {
    NnvHotMslSlot &s = t->slots[idx];
    if (s.lruPrev != kNnvHotMslNilIdx) {
        t->slots[s.lruPrev].lruNext = s.lruNext;
    } else {
        t->lruHead = s.lruNext;
    }
    if (s.lruNext != kNnvHotMslNilIdx) {
        t->slots[s.lruNext].lruPrev = s.lruPrev;
    } else {
        t->lruTail = s.lruPrev;
    }
    s.lruPrev = kNnvHotMslNilIdx;
    s.lruNext = kNnvHotMslNilIdx;
}

static inline void nnv_hot_msl_lru_push_front(NnvHotMslTable *t, uint16_t idx) {
    NnvHotMslSlot &s = t->slots[idx];
    s.lruPrev = kNnvHotMslNilIdx;
    s.lruNext = t->lruHead;
    if (t->lruHead != kNnvHotMslNilIdx) {
        t->slots[t->lruHead].lruPrev = idx;
    } else {
        t->lruTail = idx;
    }
    t->lruHead = idx;
}

static inline NSData *nnv_hot_msl_evict_slot(NnvHotMslTable *t, uint16_t idx) {
    nnv_hot_msl_lru_detach(t, idx);
    NnvHotMslSlot &s = t->slots[idx];
    const uint32_t b = nnv_hot_msl_bucket(s.digest.data());
    uint16_t *link = &t->buckets[b];
    while (*link != kNnvHotMslNilIdx) {
        if (*link == idx) {
            *link = s.hashNext;
            s.hashNext = kNnvHotMslNilIdx;
            break;
        }
        link = &t->slots[*link].hashNext;
    }
    NSData *old = s.mtlbData;
    s.mtlbData = nil;
    if (old && t->totalBytes >= old.length) {
        t->totalBytes -= old.length;
    } else {
        t->totalBytes = 0U;
    }
    s.occupied = false;
    if (t->count > 0U) t->count -= 1U;
    t->freeList[t->freeCount++] = idx;
    return old;
}

static NSData *nnv_hot_msl_cache_lookup(const uint8_t digest[CC_SHA256_DIGEST_LENGTH]) {
    NnvHotMslTable *t = nnv_hot_msl_table();
    if (!t || !digest) return nil;
    NSData *hit = nil;
    os_unfair_lock_lock(&gHotMslCacheLock);
    const uint32_t b = nnv_hot_msl_bucket(digest);
    uint16_t cur = t->buckets[b];
    while (cur != kNnvHotMslNilIdx) {
        const NnvHotMslSlot &s = t->slots[cur];
        if (s.occupied && std::memcmp(s.digest.data(), digest, CC_SHA256_DIGEST_LENGTH) == 0) {
            if (t->lruHead != cur) {
                nnv_hot_msl_lru_detach(t, cur);
                nnv_hot_msl_lru_push_front(t, cur);
            }
            hit = s.mtlbData;
            break;
        }
        cur = s.hashNext;
    }
    os_unfair_lock_unlock(&gHotMslCacheLock);
    return hit;
}

static void nnv_hot_msl_cache_store(const uint8_t digest[CC_SHA256_DIGEST_LENGTH], NSData *mtlb) {
    if (!digest || !mtlb || mtlb.length < 4U) return;
    if (mtlb.length > kNnvHotMslCacheMaxSingleBytes || mtlb.length > kNnvHotMslCacheMaxBytes) return;
    NnvHotMslTable *t = nnv_hot_msl_table();
    if (!t) return;
    if (nnv_hot_msl_cache_lookup(digest) != nil) return;
    NSData *owned = [NSData dataWithBytes:mtlb.bytes length:mtlb.length];
    if (!owned) return;
    const size_t bytes = owned.length;

    for (;;) {
        __attribute__((objc_precise_lifetime)) NSData *dropBatch[16] = {};
        uint32_t dropCnt = 0U;
        bool done = false;

        os_unfair_lock_lock(&gHotMslCacheLock);
        const uint32_t b = nnv_hot_msl_bucket(digest);
        uint16_t cur = t->buckets[b];
        while (cur != kNnvHotMslNilIdx) {
            if (t->slots[cur].occupied &&
                std::memcmp(t->slots[cur].digest.data(), digest, CC_SHA256_DIGEST_LENGTH) == 0) {
                if (t->lruHead != cur) {
                    nnv_hot_msl_lru_detach(t, cur);
                    nnv_hot_msl_lru_push_front(t, cur);
                }
                done = true;
                break;
            }
            cur = t->slots[cur].hashNext;
        }
        if (!done) {
            while ((t->count >= kNnvHotMslCacheMaxEntries ||
                    (t->count > 0U && t->totalBytes + bytes > kNnvHotMslCacheMaxBytes)) &&
                   t->lruTail != kNnvHotMslNilIdx &&
                   dropCnt < 16U) {
                dropBatch[dropCnt++] = nnv_hot_msl_evict_slot(t, t->lruTail);
            }
            if (t->count < kNnvHotMslCacheMaxEntries &&
                (t->count == 0U || t->totalBytes + bytes <= kNnvHotMslCacheMaxBytes) &&
                t->freeCount > 0U) {
                const uint16_t slotIdx = t->freeList[--t->freeCount];
                NnvHotMslSlot &s = t->slots[slotIdx];
                std::memcpy(s.digest.data(), digest, CC_SHA256_DIGEST_LENGTH);
                s.mtlbData = owned;
                owned = nil;
                s.occupied = true;
                s.hashNext = t->buckets[b];
                t->buckets[b] = slotIdx;
                nnv_hot_msl_lru_push_front(t, slotIdx);
                t->count += 1U;
                t->totalBytes += bytes;
                done = true;
            } else if (t->lruTail == kNnvHotMslNilIdx) {
                done = true;
            }
        }
        os_unfair_lock_unlock(&gHotMslCacheLock);
        for (uint32_t i = 0U; i < dropCnt; ++i) {
            dropBatch[i] = nil;
        }
        if (done) break;
    }
    owned = nil;
}

static void nnv_hot_msl_cache_purge(void) {
    NnvHotMslTable *t = nnv_hot_msl_table();
    if (!t) return;
    for (;;) {
        __attribute__((objc_precise_lifetime)) NSData *dropBatch[32] = {};
        uint32_t dropCnt = 0U;
        bool empty = false;
        os_unfair_lock_lock(&gHotMslCacheLock);
        while (t->lruTail != kNnvHotMslNilIdx && dropCnt < 32U) {
            dropBatch[dropCnt++] = nnv_hot_msl_evict_slot(t, t->lruTail);
        }
        empty = (t->count == 0U || t->lruTail == kNnvHotMslNilIdx);
        os_unfair_lock_unlock(&gHotMslCacheLock);
        for (uint32_t i = 0U; i < dropCnt; ++i) {
            dropBatch[i] = nil;
        }
        if (empty) break;
    }
}

static NNVStitchGraphData *nnv_flatten_stitch_graph(MTLFunctionStitchingGraph *graph,
                                                    NSArray<NNVFunction *> *functions,
                                                    uint8_t outHash32[32],
                                                    NSError **error) {
    if (!graph || ![graph isKindOfClass:[MTLFunctionStitchingGraph class]]) {
        if (error) *error = nnv_make_library_error(MTLLibraryErrorCompileFailure, @"invalid MTLFunctionStitchingGraph");
        return nil;
    }
    NSString *fnName = graph.functionName;
    if (!fnName || fnName.length == 0 || !fnName.UTF8String) {
        if (error) *error = nnv_make_library_error(MTLLibraryErrorCompileFailure, @"MTLFunctionStitchingGraph missing functionName");
        return nil;
    }
    MTLFunctionStitchingFunctionNode *rootNode = graph.outputNode;
    if (!rootNode && graph.nodes.count > 0) {
        rootNode = graph.nodes.lastObject;
    }
    if (!rootNode) {
        if (error) *error = nnv_make_library_error(MTLLibraryErrorCompileFailure, @"MTLFunctionStitchingGraph has no outputNode");
        return nil;
    }

    struct StitchFlattener {
        std::vector<NnvFlatStitchNode> nodes;
        std::unordered_map<const void *, uint32_t> visited;
        std::unordered_map<const void *, uint8_t> state;
        NSString *errMsg = nil;

        int32_t visit(MTLFunctionStitchingFunctionNode *node) {
            if (!node || ![node isKindOfClass:[MTLFunctionStitchingFunctionNode class]]) {
                errMsg = @"MTLFunctionStitchingGraph contains nil or invalid function node";
                return -1;
            }
            const void *key = (__bridge const void *)node;
            auto sit = state.find(key);
            if (sit != state.end()) {
                if (sit->second == 1u) {
                    errMsg = @"MTLFunctionStitchingGraph contains a cycle";
                    return -1;
                }
                return (int32_t)visited[key];
            }
            NSString *callee = node.name;
            if (!callee || callee.length == 0 || !callee.UTF8String) {
                errMsg = @"MTLFunctionStitchingFunctionNode missing callee name";
                return -1;
            }
            state[key] = 1u;
            for (MTLFunctionStitchingFunctionNode *dep in (node.controlDependencies ?: @[])) {
                if (visit(dep) < 0) return -1;
            }
            NnvFlatStitchNode flat;
            flat.calleeName = callee.UTF8String;
            NSArray<id<MTLFunctionStitchingNode>> *args = node.arguments ?: @[];
            flat.args.reserve(args.count);
            for (id arg in args) {
                if ([arg isKindOfClass:[MTLFunctionStitchingInputNode class]]) {
                    MTLFunctionStitchingInputNode *inNode = (MTLFunctionStitchingInputNode *)arg;
                    flat.args.push_back(NnvFlatStitchArg{1u, (uint32_t)inNode.argumentIndex});
                } else if ([arg isKindOfClass:[MTLFunctionStitchingFunctionNode class]]) {
                    const int32_t childIdx = visit((MTLFunctionStitchingFunctionNode *)arg);
                    if (childIdx < 0) return -1;
                    flat.args.push_back(NnvFlatStitchArg{0u, (uint32_t)childIdx});
                } else {
                    errMsg = @"MTLFunctionStitchingFunctionNode argument has unsupported node type";
                    return -1;
                }
            }
            const uint32_t myIdx = (uint32_t)nodes.size();
            nodes.push_back(std::move(flat));
            visited[key] = myIdx;
            state[key] = 2u;
            return (int32_t)myIdx;
        }
    };

    StitchFlattener fl;
    const int32_t outIdx = fl.visit(rootNode);
    if (outIdx < 0 || fl.nodes.empty()) {
        if (error) {
            *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                            fl.errMsg ?: @"failed to flatten MTLFunctionStitchingGraph");
        }
        return nil;
    }

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    static const char kTag[] = "NM-STITCH-V1";
    CC_SHA256_Update(&ctx, kTag, (CC_LONG)sizeof(kTag));
    const char *symUtf8 = fnName.UTF8String;
    CC_SHA256_Update(&ctx, symUtf8, (CC_LONG)strlen(symUtf8) + 1u);
    const uint32_t uOutIdx = (uint32_t)outIdx;
    const uint32_t uNodeCnt = (uint32_t)fl.nodes.size();
    CC_SHA256_Update(&ctx, &uOutIdx, sizeof(uOutIdx));
    CC_SHA256_Update(&ctx, &uNodeCnt, sizeof(uNodeCnt));
    for (const auto &sn : fl.nodes) {
        CC_SHA256_Update(&ctx, sn.calleeName.c_str(), (CC_LONG)sn.calleeName.size() + 1u);
        const uint32_t ac = (uint32_t)sn.args.size();
        CC_SHA256_Update(&ctx, &ac, sizeof(ac));
        if (ac > 0) {
            CC_SHA256_Update(&ctx, sn.args.data(), (CC_LONG)(ac * sizeof(NnvFlatStitchArg)));
        }
    }
    const uint32_t fCnt = (uint32_t)functions.count;
    CC_SHA256_Update(&ctx, &fCnt, sizeof(fCnt));
    for (NNVFunction *cf in functions) {
        NSString *csym = (cf->_specializedName && cf->_specializedName.length > 0) ? cf->_specializedName : cf->_name;
        const char *cs = (csym && csym.UTF8String) ? csym.UTF8String : "";
        const char *cn = (cf->_name && cf->_name.UTF8String) ? cf->_name.UTF8String : "";
        CC_SHA256_Update(&ctx, cs, (CC_LONG)strlen(cs) + 1u);
        CC_SHA256_Update(&ctx, cn, (CC_LONG)strlen(cn) + 1u);
        CC_SHA256_Update(&ctx, cf->_bitCodeHash, 32);
        CC_SHA256_Update(&ctx, cf->_fcHash, 32);
    }
    CC_SHA256_Final(outHash32, &ctx);

    NNVStitchGraphData *gd = [[NNVStitchGraphData alloc] init];
    gd->_symbolName = [fnName copy];
    gd->_nodes = std::move(fl.nodes);
    gd->_outputNodeIndex = uOutIdx;
    gd->_functions = [functions copy];
    return gd;
}

typedef struct {
    uint64_t key[2];
} NnvTextureLayoutWatermark;

static inline BOOL nnv_texture_layout_block_metrics(MTLPixelFormat mtlFmt,
                                                    uint32_t *outBw,
                                                    uint32_t *outBh,
                                                    uint32_t *outBpp) {
    if (mtlFmt == MTLPixelFormatInvalid) return NO;
    uint32_t bw = 1u, bh = 1u, bpp = 0u;
    switch (mtlFmt) {
        case MTLPixelFormatBC1_RGBA:
        case MTLPixelFormatBC1_RGBA_sRGB:
        case MTLPixelFormatBC4_RUnorm:
        case MTLPixelFormatBC4_RSnorm:
            bw = 4u; bh = 4u; bpp = 8u; break;
        case MTLPixelFormatBC2_RGBA:
        case MTLPixelFormatBC2_RGBA_sRGB:
        case MTLPixelFormatBC3_RGBA:
        case MTLPixelFormatBC3_RGBA_sRGB:
        case MTLPixelFormatBC5_RGUnorm:
        case MTLPixelFormatBC5_RGSnorm:
        case MTLPixelFormatBC6H_RGBFloat:
        case MTLPixelFormatBC6H_RGBUfloat:
        case MTLPixelFormatBC7_RGBAUnorm:
        case MTLPixelFormatBC7_RGBAUnorm_sRGB:
            bw = 4u; bh = 4u; bpp = 16u; break;
        case MTLPixelFormatEAC_R11Unorm:
        case MTLPixelFormatEAC_R11Snorm:
        case MTLPixelFormatETC2_RGB8:
        case MTLPixelFormatETC2_RGB8_sRGB:
        case MTLPixelFormatETC2_RGB8A1:
        case MTLPixelFormatETC2_RGB8A1_sRGB:
            bw = 4u; bh = 4u; bpp = 8u; break;
        case MTLPixelFormatEAC_RG11Unorm:
        case MTLPixelFormatEAC_RG11Snorm:
        case MTLPixelFormatEAC_RGBA8:
        case MTLPixelFormatEAC_RGBA8_sRGB:
            bw = 4u; bh = 4u; bpp = 16u; break;
        case MTLPixelFormatASTC_4x4_sRGB:
        case MTLPixelFormatASTC_4x4_LDR:
        case MTLPixelFormatASTC_4x4_HDR:
            bw = 4u; bh = 4u; bpp = 16u; break;
        case MTLPixelFormatASTC_5x4_sRGB:
        case MTLPixelFormatASTC_5x4_LDR:
        case MTLPixelFormatASTC_5x4_HDR:
            bw = 5u; bh = 4u; bpp = 16u; break;
        case MTLPixelFormatASTC_5x5_sRGB:
        case MTLPixelFormatASTC_5x5_LDR:
        case MTLPixelFormatASTC_5x5_HDR:
            bw = 5u; bh = 5u; bpp = 16u; break;
        case MTLPixelFormatASTC_6x5_sRGB:
        case MTLPixelFormatASTC_6x5_LDR:
        case MTLPixelFormatASTC_6x5_HDR:
            bw = 6u; bh = 5u; bpp = 16u; break;
        case MTLPixelFormatASTC_6x6_sRGB:
        case MTLPixelFormatASTC_6x6_LDR:
        case MTLPixelFormatASTC_6x6_HDR:
            bw = 6u; bh = 6u; bpp = 16u; break;
        case MTLPixelFormatASTC_8x5_sRGB:
        case MTLPixelFormatASTC_8x5_LDR:
        case MTLPixelFormatASTC_8x5_HDR:
            bw = 8u; bh = 5u; bpp = 16u; break;
        case MTLPixelFormatASTC_8x6_sRGB:
        case MTLPixelFormatASTC_8x6_LDR:
        case MTLPixelFormatASTC_8x6_HDR:
            bw = 8u; bh = 6u; bpp = 16u; break;
        case MTLPixelFormatASTC_8x8_sRGB:
        case MTLPixelFormatASTC_8x8_LDR:
        case MTLPixelFormatASTC_8x8_HDR:
            bw = 8u; bh = 8u; bpp = 16u; break;
        case MTLPixelFormatASTC_10x5_sRGB:
        case MTLPixelFormatASTC_10x5_LDR:
        case MTLPixelFormatASTC_10x5_HDR:
            bw = 10u; bh = 5u; bpp = 16u; break;
        case MTLPixelFormatASTC_10x6_sRGB:
        case MTLPixelFormatASTC_10x6_LDR:
        case MTLPixelFormatASTC_10x6_HDR:
            bw = 10u; bh = 6u; bpp = 16u; break;
        case MTLPixelFormatASTC_10x8_sRGB:
        case MTLPixelFormatASTC_10x8_LDR:
        case MTLPixelFormatASTC_10x8_HDR:
            bw = 10u; bh = 8u; bpp = 16u; break;
        case MTLPixelFormatASTC_10x10_sRGB:
        case MTLPixelFormatASTC_10x10_LDR:
        case MTLPixelFormatASTC_10x10_HDR:
            bw = 10u; bh = 10u; bpp = 16u; break;
        case MTLPixelFormatASTC_12x10_sRGB:
        case MTLPixelFormatASTC_12x10_LDR:
        case MTLPixelFormatASTC_12x10_HDR:
            bw = 12u; bh = 10u; bpp = 16u; break;
        case MTLPixelFormatASTC_12x12_sRGB:
        case MTLPixelFormatASTC_12x12_LDR:
        case MTLPixelFormatASTC_12x12_HDR:
            bw = 12u; bh = 12u; bpp = 16u; break;
        default:
            bw = 1u; bh = 1u; bpp = nnv_caller_bytes_per_pixel(mtlFmt); break;
    }
    if (bw == 0u || bh == 0u || bpp == 0u) return NO;
    if (outBw) *outBw = bw;
    if (outBh) *outBh = bh;
    if (outBpp) *outBpp = bpp;
    return YES;
}

@interface NNVLinearTextureLayout : NSObject {
@public
    NSUInteger _size;
    NSUInteger _alignment;
    MTLSize _copyGranularity;
    NnvTextureLayoutWatermark _watermark;
    NSUInteger _width;
    NSUInteger _height;
    NSUInteger _depth;
    NSUInteger _mipLevels;
    NSUInteger _arraySlices;
    BOOL _is3D;
    uint32_t _blockWidth;
    uint32_t _blockHeight;
    uint32_t _bytesPerBlock;
    uint64_t _sliceStrideBytes;
    uint64_t _levelOffset[16];
    uint64_t _levelRowBytes[16];
    uint64_t _levelSliceBytes[16];
}
- (instancetype)initWithDescriptor:(MTLTextureDescriptor *)desc isHeapOrBufferBacked:(BOOL)isHeapOrBufferBacked;
- (NSUInteger)size;
- (NSUInteger)alignment;
- (NSUInteger)bytesPerRow;
- (NSUInteger)bytesPerImage;
- (MTLSize)copyGranularity;
- (NnvTextureLayoutWatermark)watermark;
- (void)initializeTextureMemory:(void *)textureMemory;
- (void)finalizeTextureMemory:(void *)textureMemory;
- (void)copyFromLinearBytes:(const void *)linearBytes
               linearOffset:(NSUInteger)linearOffset
          linearBytesPerRow:(NSUInteger)linearBytesPerRow
        linearBytesPerImage:(NSUInteger)linearBytesPerImage
            toTextureMemory:(void *)textureMemory
               textureSlice:(NSUInteger)textureSlice
               textureLevel:(NSUInteger)textureLevel
              textureRegion:(MTLRegion)textureRegion;
- (void)copyFromTextureMemory:(const void *)textureMemory
                 textureSlice:(NSUInteger)textureSlice
                 textureLevel:(NSUInteger)textureLevel
                textureRegion:(MTLRegion)textureRegion
                toLinearBytes:(void *)linearBytes
                 linearOffset:(NSUInteger)linearOffset
            linearBytesPerRow:(NSUInteger)linearBytesPerRow
          linearBytesPerImage:(NSUInteger)linearBytesPerImage;
@end

@implementation NNVLinearTextureLayout
+ (void)load {
    Protocol *p = objc_getProtocol("MTLTextureLayout");
    if (p) class_addProtocol(self, p);
}
- (instancetype)initWithDescriptor:(MTLTextureDescriptor *)desc isHeapOrBufferBacked:(BOOL)isHeapOrBufferBacked {
    self = [super init];
    if (!self || !desc) return nil;
    uint32_t bw = 1u, bh = 1u, bpp = 0u;
    if (!nnv_texture_layout_block_metrics(desc.pixelFormat, &bw, &bh, &bpp)) {
        return nil;
    }
    const NSUInteger w = desc.width ? desc.width : 1u;
    const NSUInteger h = desc.height ? desc.height : 1u;
    const BOOL is3D = (desc.textureType == MTLTextureType3D);
    const NSUInteger d = is3D ? (desc.depth ? desc.depth : 1u) : 1u;
    const NSUInteger mips = desc.mipmapLevelCount ? desc.mipmapLevelCount : 1u;
    if (mips > 16u) return nil;
    NSUInteger slices = desc.arrayLength ? desc.arrayLength : 1u;
    if (desc.textureType == MTLTextureTypeCube) slices = 6u;
    else if (desc.textureType == MTLTextureTypeCubeArray) slices *= 6u;
    else if (is3D) slices = 1u;

    _width = w;
    _height = h;
    _depth = d;
    _mipLevels = mips;
    _arraySlices = slices;
    _is3D = is3D;
    _blockWidth = bw;
    _blockHeight = bh;
    _bytesPerBlock = bpp;
    _alignment = isHeapOrBufferBacked ? 256u : 64u;
    _copyGranularity = MTLSizeMake(bw, bh, 1u);

    uint64_t off = 0ULL;
    for (NSUInteger l = 0; l < mips; ++l) {
        const uint64_t lw = (w >> l) ? (uint64_t)(w >> l) : 1ULL;
        const uint64_t lh = (h >> l) ? (uint64_t)(h >> l) : 1ULL;
        const uint64_t ld = is3D ? ((d >> l) ? (uint64_t)(d >> l) : 1ULL) : 1ULL;
        const uint64_t bx = (lw + bw - 1ULL) / bw;
        const uint64_t by = (lh + bh - 1ULL) / bh;
        const uint64_t rowBytes = ((bx * (uint64_t)bpp) + 63ULL) & ~63ULL;
        const uint64_t sliceBytes = by * rowBytes;
        _levelOffset[l] = off;
        _levelRowBytes[l] = rowBytes;
        _levelSliceBytes[l] = sliceBytes;
        off += sliceBytes * ld;
        off = (off + 63ULL) & ~63ULL;
    }
    _sliceStrideBytes = (off + 63ULL) & ~63ULL;
    const uint64_t total = _sliceStrideBytes * (uint64_t)slices;
    const uint64_t alignMask = (uint64_t)_alignment - 1ULL;
    _size = (NSUInteger)std::max<uint64_t>((total + alignMask) & ~alignMask, (uint64_t)_alignment);

    uint64_t k0 = 0x4E4E564D544C4159ULL ^ ((uint64_t)desc.pixelFormat << 32) ^ (uint64_t)w ^ ((uint64_t)h << 16);
    uint64_t k1 = 0x585231304C494E52ULL ^ ((uint64_t)d << 32) ^ ((uint64_t)mips << 24) ^
                  ((uint64_t)slices << 8) ^ ((uint64_t)bw << 4) ^ (uint64_t)bh ^ ((uint64_t)bpp << 48);
    if (k0 == 0ULL) k0 = 1ULL;
    if (k1 == 0ULL) k1 = 1ULL;
    _watermark.key[0] = k0;
    _watermark.key[1] = k1;
    return self;
}
- (NSUInteger)size { return _size; }
- (NSUInteger)alignment { return _alignment; }
- (NSUInteger)bytesPerRow { return static_cast<NSUInteger>(_levelRowBytes[0]); }
- (NSUInteger)bytesPerImage { return static_cast<NSUInteger>(_levelSliceBytes[0]); }
- (MTLSize)copyGranularity { return _copyGranularity; }
- (NnvTextureLayoutWatermark)watermark { return _watermark; }
- (void)initializeTextureMemory:(void *)textureMemory {
    if (textureMemory && _size > 0u) {
        memset(textureMemory, 0, _size);
    }
}
- (void)finalizeTextureMemory:(void *)textureMemory {
    (void)textureMemory;
}
- (void)_copyDirection:(BOOL)linearToTexture
           linearBytes:(void *)linearBytes
          linearOffset:(NSUInteger)linearOffset
     linearBytesPerRow:(NSUInteger)linearBytesPerRow
   linearBytesPerImage:(NSUInteger)linearBytesPerImage
         textureMemory:(void *)textureMemory
          textureSlice:(NSUInteger)textureSlice
          textureLevel:(NSUInteger)textureLevel
         textureRegion:(MTLRegion)textureRegion {
    if (!linearBytes || !textureMemory) return;
    if (textureLevel >= _mipLevels || textureSlice >= _arraySlices) return;
    const NSUInteger lw = (_width >> textureLevel) ? (_width >> textureLevel) : 1u;
    const NSUInteger lh = (_height >> textureLevel) ? (_height >> textureLevel) : 1u;
    const NSUInteger ld = _is3D ? ((_depth >> textureLevel) ? (_depth >> textureLevel) : 1u) : 1u;
    if (textureRegion.origin.x > lw || textureRegion.size.width > lw - textureRegion.origin.x ||
        textureRegion.origin.y > lh || textureRegion.size.height > lh - textureRegion.origin.y ||
        textureRegion.origin.z > ld || textureRegion.size.depth > ld - textureRegion.origin.z) {
        return;
    }
    if (textureRegion.size.width == 0u || textureRegion.size.height == 0u || textureRegion.size.depth == 0u) {
        return;
    }
    if ((_blockWidth > 1u && (textureRegion.origin.x % _blockWidth) != 0u) ||
        (_blockHeight > 1u && (textureRegion.origin.y % _blockHeight) != 0u)) {
        return;
    }
    const uint64_t copyBx = ((uint64_t)textureRegion.size.width + _blockWidth - 1ULL) / _blockWidth;
    const uint64_t copyBy = ((uint64_t)textureRegion.size.height + _blockHeight - 1ULL) / _blockHeight;
    const uint64_t rowCopyBytes = copyBx * (uint64_t)_bytesPerBlock;
    const uint64_t linBpr = linearBytesPerRow ? (uint64_t)linearBytesPerRow : rowCopyBytes;
    const uint64_t linBpi = linearBytesPerImage ? (uint64_t)linearBytesPerImage : (linBpr * copyBy);
    const uint64_t texRowBytes = _levelRowBytes[textureLevel];
    const uint64_t texSliceBytes = _levelSliceBytes[textureLevel];
    const uint64_t texBaseOff = (uint64_t)textureSlice * _sliceStrideBytes + _levelOffset[textureLevel];
    const uint64_t xByteOff = ((uint64_t)textureRegion.origin.x / _blockWidth) * (uint64_t)_bytesPerBlock;
    const uint64_t yBlockBase = (uint64_t)textureRegion.origin.y / _blockHeight;

    uint8_t *texPtr = static_cast<uint8_t *>(textureMemory);
    uint8_t *linPtr = static_cast<uint8_t *>(linearBytes);
    for (uint64_t z = 0ULL; z < (uint64_t)textureRegion.size.depth; ++z) {
        const uint64_t texZOff = texBaseOff + ((uint64_t)textureRegion.origin.z + z) * texSliceBytes;
        const uint64_t linZOff = (uint64_t)linearOffset + z * linBpi;
        for (uint64_t y = 0ULL; y < copyBy; ++y) {
            const uint64_t texOff = texZOff + (yBlockBase + y) * texRowBytes + xByteOff;
            if (texOff > (uint64_t)_size || rowCopyBytes > (uint64_t)_size - texOff) {
                return;
            }
            const uint64_t linOff = linZOff + y * linBpr;
            if (linearToTexture) {
                memcpy(texPtr + texOff, linPtr + linOff, (size_t)rowCopyBytes);
            } else {
                memcpy(linPtr + linOff, texPtr + texOff, (size_t)rowCopyBytes);
            }
        }
    }
}
- (void)copyFromLinearBytes:(const void *)linearBytes
               linearOffset:(NSUInteger)linearOffset
          linearBytesPerRow:(NSUInteger)linearBytesPerRow
        linearBytesPerImage:(NSUInteger)linearBytesPerImage
            toTextureMemory:(void *)textureMemory
               textureSlice:(NSUInteger)textureSlice
               textureLevel:(NSUInteger)textureLevel
              textureRegion:(MTLRegion)textureRegion {
    [self _copyDirection:YES
             linearBytes:(void *)linearBytes
            linearOffset:linearOffset
       linearBytesPerRow:linearBytesPerRow
     linearBytesPerImage:linearBytesPerImage
           textureMemory:textureMemory
            textureSlice:textureSlice
            textureLevel:textureLevel
           textureRegion:textureRegion];
}
- (void)copyFromTextureMemory:(const void *)textureMemory
                 textureSlice:(NSUInteger)textureSlice
                 textureLevel:(NSUInteger)textureLevel
                textureRegion:(MTLRegion)textureRegion
                toLinearBytes:(void *)linearBytes
                 linearOffset:(NSUInteger)linearOffset
            linearBytesPerRow:(NSUInteger)linearBytesPerRow
          linearBytesPerImage:(NSUInteger)linearBytesPerImage {
    [self _copyDirection:NO
             linearBytes:linearBytes
            linearOffset:linearOffset
       linearBytesPerRow:linearBytesPerRow
     linearBytesPerImage:linearBytesPerImage
           textureMemory:(void *)textureMemory
            textureSlice:textureSlice
            textureLevel:textureLevel
           textureRegion:textureRegion];
}
@end

struct NnvImageFilterArgumentSPI {
    uint64_t type;
    uint64_t operands[2];
};
struct NnvImageFilterFunctionInfoSPI {
    bool earlyOut;
    uint64_t argumentCount;
    const NnvImageFilterArgumentSPI *arguments;
};
static_assert(sizeof(NnvImageFilterArgumentSPI) == 24 && sizeof(NnvImageFilterFunctionInfoSPI) == 24,
              "MTLImageFilterFunctionInfoSPI layout");

@interface NNVDeviceMethods : NSObject
- (id<MTLLibrary>)_newLibraryFromMetallibNSData:(NSData *)data error:(NSError **)error;
- (id<MTLLibrary>)_nnvWrapAppleLibrary:(id)mtlLib sourceName:(const char *)srcName error:(NSError **)error;
- (NSData *)_nnvBitcodeForStitchedFunction:(NNVFunction *)cf
                            localAppleLibs:(NSMutableDictionary<NSValue *, id> *)localAppleLibs
                                     error:(NSError **)error;
- (id<MTLLibrary>)_nnvStitchWithMTLCompilerDag:(NSString *)dag
                                     functions:(NSArray<NNVFunction *> *)functions
                                         error:(NSError **)error;
- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error;
- (id<MTLLibrary>)newLibraryWithFile:(NSString *)filepath error:(NSError **)error;
- (id<MTLLibrary>)newLibraryWithURL:(NSURL *)url error:(NSError **)error;
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options error:(NSError **)error;
- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor error:(NSError **)error;
- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor completionHandler:(MTLNewLibraryCompletionHandler)completionHandler;
- (id<MTLLibrary>)newLibraryWithCIFilters:(NSArray *)imageFilterFunctions imageFilterFunctionInfo:(const void *)functionInfo error:(NSError **)error;
- (id<MTLLibrary>)newLibraryWithImageFilterFunctionsSPI:(NSArray *)imageFilterFunctions imageFilterFunctionInfo:(const void *)functionInfo error:(NSError **)error;
- (id<MTLLibrary>)newLibraryWithDescriptor:(id)descriptor error:(NSError **)error;
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction error:(NSError **)error;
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
- (NSUInteger)linearTextureAlignmentBytes { return 128; }
- (NSUInteger)deviceLinearTextureAlignmentBytes { return 128; }
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes { return 128; }
- (NSUInteger)linearTextureArrayAlignmentBytes { return 128; }
- (NSUInteger)linearTextureArrayAlignmentSlice { return 128; }
- (NSUInteger)minBufferNoCopyAlignmentBytes { return 4096; }
- (NSUInteger)minConstantBufferAlignmentBytes { return 64; }
- (NSUInteger)minLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format { return 256; }
- (NSUInteger)minLinearTextureBaseAddressAlignmentForDescriptor:(MTLTextureDescriptor *)desc { return 128; }
- (NSUInteger)minLinearTexturePitchAlignmentForDescriptor:(MTLTextureDescriptor *)desc mustMatchExactly:(NSUInteger *)mustMatchExactly {
    if (mustMatchExactly) *mustMatchExactly = 0;
    return 128;
}
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)desc {
    if (!desc) return 256;
    return static_cast<NSUInteger>(nnv_align_up(std::max<NSUInteger>(1, desc.width) * nnv_caller_bytes_per_pixel(desc.pixelFormat), 128ULL));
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
- (NSUInteger)maxComputeThreadgroupMemory { return 49152; }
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
- (BOOL)supportsProgrammableBlending { return YES; }
- (BOOL)isFramebufferReadSupported { return YES; }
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
- (BOOL)supportsExtendedXR10Formats {
    static const BOOL sEnabled = []() {
        const char *dis = getenv("NNV_DISABLE_XR10");
        return !(dis && dis[0] != '\0' && dis[0] != '0');
    }();
    return sEnabled;
}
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
    static uint64_t sCapBytes = 0ULL;
    static dispatch_once_t sCapOnce;
    dispatch_once(&sCapOnce, ^{
        const uint64_t phys = NSProcessInfo.processInfo.physicalMemory;
        const char *prog = getprogname();
        const bool isWs = (prog && strcmp(prog, "WindowServer") == 0);
        uint64_t cap = 0ULL;
        if (isWs) {
            cap = (phys >= (24ULL << 30U)) ? (2048ULL << 20U) : (512ULL << 20U);
        } else if (phys >= (48ULL << 30U)) {
            // 64 GiB Jetson AGX Orin UMA: expose ~48 GiB working set for MLX / llama.cpp / PyTorch MPS / Blender.
            cap = (phys / 4ULL) * 3ULL;
        } else {
            cap = (phys / 3ULL) * 2ULL;
        }
        NNVDeviceState *st = nnv_state(self);
        if (st && st->_caps.va_range_end > st->_caps.va_range_start) {
            const uint64_t vaCap = ((st->_caps.va_range_end - st->_caps.va_range_start) * 3ULL) / 4ULL;
            if (vaCap > 0ULL && cap > vaCap) cap = vaCap;
        }
        const char *env = getenv("NNV_WORKING_SET_MB");
        if (env && env[0] != '\0') {
            unsigned long long mb = strtoull(env, nullptr, 10);
            if (mb >= 128ULL && mb <= 65536ULL) cap = mb * 1024ULL * 1024ULL;
        }
        sCapBytes = cap;
    });
    return sCapBytes;
}
- (NSUInteger)maxThreadgroupMemoryLength { return 49152U; }
- (NSUInteger)maxBufferLength {
    const uint64_t phys = NSProcessInfo.processInfo.physicalMemory;
    uint64_t limit = kNnvMaxBufferBytes; // 32 GiB on 64 GiB Orin
    const uint64_t physCap = (phys / 4ULL) * 3ULL;
    if (physCap > 0ULL && physCap < limit) {
        limit = physCap;
    }
    NNVDeviceState *st = nnv_state(self);
    if (st && st->_caps.va_range_end > st->_caps.va_range_start) {
        const uint64_t vaHalf = (st->_caps.va_range_end - st->_caps.va_range_start) / 2ULL;
        if (vaHalf > 0ULL && vaHalf < limit) limit = vaHalf;
    }
    return static_cast<NSUInteger>(limit);
}
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 64); }
- (NSUInteger)currentAllocatedSize {
    NNVDeviceState *st = nnv_state(self);
    return st ? static_cast<NSUInteger>(st->_allocatedBytes.load(std::memory_order_relaxed)) : 0U;
}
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
            if (prog && strcmp(prog, "WindowServer") == 0) return YES;
            static const bool sApple7 = (getenv("NNV_TEST_APPLE7") != nullptr && getenv("NNV_TEST_APPLE7")[0] == '1');
            return sApple7 ? YES : NO;
        }
        case MTLGPUFamilyApple1:
        case MTLGPUFamilyApple2: {
            // Keep Apple1/Apple2 disabled by default in WindowServer on GA10B (IMR):
            // reporting Apple1/Apple2 causes QuartzCore to abandon macOS's native zero-copy
            // 2-plane R8Unorm+RG8Unorm video path and switch to Apple single-texture YCbCr
            // (500..505) + Apple1/2 compositor paths, producing black video/wallpaper and
            // cursor-redraw corruption. Keep opt-in via NNV_ENABLE_WS_APPLE2=1 for testing.
            static const BOOL sWsApple12 = []() {
                const char *prog = getprogname();
                if (!prog || strcmp(prog, "WindowServer") != 0) return NO;
                const char *en = getenv("NNV_ENABLE_WS_APPLE2");
                return (en && en[0] == '1') ? YES : NO;
            }();
            if (sWsApple12) return YES;
            static const bool sApple7 = (getenv("NNV_TEST_APPLE7") != nullptr && getenv("NNV_TEST_APPLE7")[0] == '1');
            return sApple7 ? YES : NO;
        }
        case MTLGPUFamilyApple4:
        case MTLGPUFamilyApple5:
        case MTLGPUFamilyApple6:
        case MTLGPUFamilyApple7: {
            static const bool sApple7 = (getenv("NNV_TEST_APPLE7") != nullptr && getenv("NNV_TEST_APPLE7")[0] == '1');
            return sApple7 ? YES : NO;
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
- (id<MTLArgumentEncoder>)newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor *> *)arguments {
    return [NNVArgumentEncoder _encoderWithDevice:(id<MTLDevice>)self descriptors:arguments];
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferBinding:(id<MTLBufferBinding>)bufferBinding {
    if (!bufferBinding) return nil;
    MTLStructType *st = [bufferBinding bufferStructType];
    if (!st) return nil;
    return [NNVArgumentEncoder _encoderWithDevice:(id<MTLDevice>)self
                                       structType:st
                                         sizeHint:[bufferBinding bufferDataSize]
                                        alignHint:[bufferBinding bufferAlignment]];
}
- (id)newIndirectArgumentBufferLayoutWithStructType:(id)structType {
    if (![structType isKindOfClass:[MTLStructType class]]) return nil;
    return [NNVIndirectArgumentBufferLayout _layoutWithDevice:(id<MTLDevice>)self
                                                   structType:(MTLStructType *)structType
                                                     sizeHint:0u
                                                    alignHint:0u];
}
- (id<MTLArgumentEncoder>)newIndirectArgumentEncoderWithLayout:(id)layout {
    if (![layout isKindOfClass:[NNVIndirectArgumentBufferLayout class]]) return nil;
    NNVIndirectArgumentBufferLayout *l = (NNVIndirectArgumentBufferLayout *)layout;
    return [NNVArgumentEncoder _encoderWithDevice:(id<MTLDevice>)self table:l->_table layoutIndex:l->_layoutIndex];
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithLayout:(id)layout {
    return [self newIndirectArgumentEncoderWithLayout:layout];
}
- (id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor *)desc error:(NSError **)error {
    NNVResidencySet *rs = [[NNVResidencySet alloc] init];
    rs->_device = self;
    if (desc && desc.label) rs->_label = [desc.label copy];
    return rs;
}
- (id)newPipelineLibraryWithFilePath:(NSString *)filepath error:(NSError **)error {
    if (error) {
        *error = nnv_make_error(
            -8,
            [NSString stringWithFormat:@"precompiled Apple pipeline library unsupported (%@)",
                                       filepath ?: @""]);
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
    return [[NNVBuffer alloc] initWithState:nnv_state(self) bytesNoCopy:pointer length:length options:options deallocator:deallocator];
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
    bool norm = descriptor ? descriptor.normalizedCoordinates : true;
    bool lin = descriptor ? (descriptor.minFilter == MTLSamplerMinMagFilterLinear ||
                             descriptor.magFilter == MTLSamplerMinMagFilterLinear) : false;
    uint32_t addrS = descriptor ? static_cast<uint32_t>(descriptor.sAddressMode) : 0U;
    uint32_t addrT = descriptor ? static_cast<uint32_t>(descriptor.tAddressMode) : 0U;
    uint32_t border = descriptor ? static_cast<uint32_t>(descriptor.borderColor) : 0U;
    s->_normalizedCoords = norm;
    s->_linearFilter = lin;
    s->_cb0Word = (1U << 31U) |
                  (!norm ? 1U : 0U) |
                  (lin ? 2U : 0U) |
                  ((addrS & 7U) << 2U) |
                  ((addrT & 7U) << 5U) |
                  ((border & 3U) << 8U);
    NNVDeviceState *st = nnv_state(self);
    if (st) {
        NnvTscParams tp = {};
        tp.addr_u = addrS;
        tp.addr_v = addrT;
        tp.addr_w = descriptor ? static_cast<uint32_t>(descriptor.rAddressMode) : 0U;
        tp.min_filter = descriptor ? ((descriptor.minFilter == MTLSamplerMinMagFilterLinear) ? 1U : 0U) : 0U;
        tp.mag_filter = descriptor ? ((descriptor.magFilter == MTLSamplerMinMagFilterLinear) ? 1U : 0U) : 0U;
        tp.mip_filter = descriptor ? static_cast<uint32_t>(descriptor.mipFilter) : 0U;
        tp.max_anisotropy = descriptor ? static_cast<uint32_t>(std::max<NSUInteger>(1, descriptor.maxAnisotropy)) : 1U;
        tp.normalized_coords = norm ? 1U : 0U;
        tp.compare_enable = (descriptor && descriptor.compareFunction != MTLCompareFunctionNever) ? 1U : 0U;
        tp.compare_func = descriptor ? static_cast<uint32_t>(descriptor.compareFunction) : 0U;
        tp.border_color = border;
        tp.lod_min_clamp = descriptor ? descriptor.lodMinClamp : 0.0f;
        tp.lod_max_clamp = descriptor ? descriptor.lodMaxClamp : 15.996f;
        s->_tscIndex = [st internTscParams:&tp];
    } else {
        s->_tscIndex = 1U;
    }
    return s;
}
- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor {
    NNVDepthStencilState *ds = [[NNVDepthStencilState alloc] init];
    ds->_device = self;
    if (descriptor) {
        ds->_depthCompareFunction = descriptor.depthCompareFunction;
        ds->_depthWriteEnabled = descriptor.isDepthWriteEnabled;
        auto captureFace = [](MTLStencilDescriptor *sd, bool *hasActive) -> NnvStencilFaceState {
            NnvStencilFaceState st = {};
            st.compareFunction = MTLCompareFunctionAlways;
            st.failureOperation = MTLStencilOperationKeep;
            st.depthFailureOperation = MTLStencilOperationKeep;
            st.depthStencilPassOperation = MTLStencilOperationKeep;
            st.readMask = 0xFFU;
            st.writeMask = 0xFFU;
            if (sd) {
                st.compareFunction = sd.stencilCompareFunction;
                st.failureOperation = sd.stencilFailureOperation;
                st.depthFailureOperation = sd.depthFailureOperation;
                st.depthStencilPassOperation = sd.depthStencilPassOperation;
                st.readMask = sd.readMask & 0xFFU;
                st.writeMask = sd.writeMask & 0xFFU;
                if (hasActive) {
                    *hasActive = !(st.compareFunction == MTLCompareFunctionAlways &&
                                   st.failureOperation == MTLStencilOperationKeep &&
                                   st.depthFailureOperation == MTLStencilOperationKeep &&
                                   st.depthStencilPassOperation == MTLStencilOperationKeep);
                }
            } else if (hasActive) {
                *hasActive = false;
            }
            return st;
        };
        ds->_frontFaceStencil = captureFace(descriptor.frontFaceStencil, &ds->_hasFrontStencil);
        ds->_backFaceStencil = captureFace(descriptor.backFaceStencil, &ds->_hasBackStencil);
    } else {
        ds->_depthCompareFunction = MTLCompareFunctionAlways;
        ds->_depthWriteEnabled = NO;
    }
    return ds;
}
- (id<MTLFence>)newFence {
    NNVFence *f = [[NNVFence alloc] init];
    f->_device = self;
    return f;
}
- (id)newTextureLayoutWithDescriptor:(MTLTextureDescriptor *)desc isHeapOrBufferBacked:(BOOL)isHeapOrBufferBacked {
    if (!desc) return nil;
    return [[NNVLinearTextureLayout alloc] initWithDescriptor:desc isHeapOrBufferBacked:isHeapOrBufferBacked];
}
- (NSMutableDictionary *)copyIOSurfaceSharedTextureProperties:(MTLTextureDescriptor *)desc {
    if (!desc || desc.width == 0 || desc.height == 0 || desc.textureType != MTLTextureType2D ||
        desc.mipmapLevelCount > 1 || desc.sampleCount > 1 || desc.arrayLength > 1 || desc.depth > 1) {
        return nil;
    }
    if (desc.pixelFormat == MTLPixelFormatInvalid || nnv_is_bc_format(desc.pixelFormat)) {
        return nil;
    }
    const uint32_t bpp = nnv_caller_bytes_per_pixel(desc.pixelFormat);
    const NSUInteger bpr = [self requiredLinearTextureBytesPerRowForDescriptor:desc];
    const uint64_t rows = static_cast<uint64_t>(desc.height);
    if (bpp == 0u || bpr == 0u || rows == 0ULL || bpr < static_cast<NSUInteger>(bpp) * desc.width ||
        rows > static_cast<uint64_t>(UINT32_MAX) / static_cast<uint64_t>(bpr)) {
        return nil;
    }
    return [@{
        (id)kIOSurfaceWidth: @(desc.width),
        (id)kIOSurfaceHeight: @(desc.height),
        (id)kIOSurfaceBytesPerElement: @(bpp),
        (id)kIOSurfaceBytesPerRow: @(bpr),
        (id)kIOSurfaceAllocSize: @((uint64_t)bpr * rows),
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
    else if (pfmt == 'RGhA' || pfmt == 0x26773461U) mtlFmt = MTLPixelFormatRGBA16Float;
    else if (pfmt == 0x77343061U /* 'w40a' */) mtlFmt = (MTLPixelFormat)552;
    else if (pfmt == 0x77333072U /* 'w30r' */) mtlFmt = (MTLPixelFormat)554;
    else if (pfmt == 'L008') mtlFmt = MTLPixelFormatR8Unorm;
    else if (pfmt == '2C08') mtlFmt = MTLPixelFormatRG8Unorm;
    else if (pfmt == '&BGA') mtlFmt = MTLPixelFormatBGRA8Unorm;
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
    return {static_cast<NSUInteger>(nnv_compute_texture_heap_bytes(desc)), 4096U};
}
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    NSUInteger sz = static_cast<NSUInteger>(nnv_align_up(std::max<uint64_t>(length, 256ULL), 256ULL));
    return {sz, 256U};
}
- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor {
    NSUInteger reqSz = descriptor ? std::max<NSUInteger>(descriptor.size, kNnvPageSize16k) : kNnvPageSize16k;
    if (reqSz > kNnvMaxBufferBytes) return nil;
    NNVHeap *h = [[NNVHeap alloc] init];
    if (!h) return nil;
    h->_device = self;
    h->_state = nnv_state(self);
    h->_size = static_cast<NSUInteger>(nnv_align_up(reqSz, kNnvPageSize16k));
    h->_storageMode = descriptor ? descriptor.storageMode : MTLStorageModeShared;
    h->_cpuCacheMode = descriptor ? descriptor.cpuCacheMode : MTLCPUCacheModeDefaultCache;
    h->_hazardTrackingMode = descriptor ? descriptor.hazardTrackingMode : MTLHazardTrackingModeDefault;
    h->_resourceOptions = descriptor ? descriptor.resourceOptions : MTLResourceStorageModeShared;
    h->_type = descriptor ? descriptor.type : MTLHeapTypeAutomatic;
    if (h->_state && h->_state->_hw) {
        bool ok = false;
        os_unfair_lock_lock(&h->_state->_lock);
        [h->_state reapRetiredLocked];
        if (h->_size > kNnvLargeBoThreshold) {
            ok = [h->_state allocAndMapLargeBo:h->_size flags:kNnvMemCoherent out:&h->_bo outMmapPtr:&h->_mmapPtr outMmapLen:&h->_mmapLen];
        } else {
            ok = [h->_state allocAndMapBo:h->_size flags:kNnvMemCoherent needCpu:true out:&h->_bo];
            if (!ok && h->_size > (16ULL << 20U)) {
                ok = [h->_state allocAndMapLargeBo:h->_size flags:kNnvMemCoherent out:&h->_bo outMmapPtr:&h->_mmapPtr outMmapLen:&h->_mmapLen];
            }
        }
        os_unfair_lock_unlock(&h->_state->_lock);
        if (!ok) {
            return nil;
        }
    } else {
        void *p = mmap(nullptr, h->_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED || !p) return nil;
        h->_mmapPtr = p;
        h->_mmapLen = h->_size;
        h->_bo.cpuAddr = reinterpret_cast<uint64_t>(p);
        h->_bo.cpuSize = h->_size;
        h->_bo.bytes = h->_size;
        h->_bo.cpuMapped = true;
    }
    [h _initFreeList];
    return (id<MTLHeap>)h;
}

- (id<MTLLibrary>)_newLibraryFromMetallibNSData:(NSData *)data error:(NSError **)error {
    if (!data || data.length < 4u) {
        if (error) *error = nnv_make_error(-1, @"empty or invalid metallib data");
        return nil;
    }
    NSData *compactData = nnv_extract_air_mtlb_data(
        static_cast<const uint8_t *>(data.bytes), data.length, data);
    if (!compactData || compactData.length < 4u) {
        if (error) *error = nnv_make_error(-1, @"empty or invalid AIR metallib slice");
        return nil;
    }
    NmAirFunctionDesc *funcs = nullptr;
    uint32_t count = 0u;
    const NmAirStatus st = nm_nak_metallib_list_functions(
        static_cast<const uint8_t *>(compactData.bytes), compactData.length, 0, &funcs, &count);
    if (st != NM_AIR_OK || (count > 0u && !funcs)) {
        if (funcs) nm_nak_metallib_free_functions(funcs);
        if (error) {
            *error = nnv_make_library_error(
                MTLLibraryErrorUnsupported,
                [NSString stringWithFormat:@"nm_nak_metallib_list_functions failed (status=%d)", (int)st]);
        }
        return nil;
    }
    NNVLibrary *lib = [[NNVLibrary alloc] init];
    lib->_device = (id<MTLDevice>)self;
    lib->_state = nnv_state(self);
    lib->_data = compactData;
    lib->_functions = [[NSMutableDictionary alloc] initWithCapacity:count];
    NSMutableArray<NSString *> *extNames = [[NSMutableArray alloc] init];
    for (uint32_t i = 0u; i < count; ++i) {
        if (!funcs[i].name || !funcs[i].name[0]) continue;
        NSString *fnName = [NSString stringWithUTF8String:funcs[i].name];
        if (!fnName || fnName.length == 0u) continue;
        NNVFunction *fn = [[NNVFunction alloc] init];
        fn->_device = (id<MTLDevice>)self;
        fn->_state = lib->_state;
        fn->_parentLibrary = lib;
        fn->_name = fnName;
        fn->_metallibData = compactData;
        switch (funcs[i].stage) {
            case NM_AIR_STAGE_VERTEX:   fn->_functionType = MTLFunctionTypeVertex; break;
            case NM_AIR_STAGE_FRAGMENT: fn->_functionType = MTLFunctionTypeFragment; break;
            case NM_AIR_STAGE_COMPUTE:  fn->_functionType = MTLFunctionTypeKernel; break;
            case NM_AIR_STAGE_VISIBLE:  fn->_functionType = MTLFunctionTypeVisible; break;
            case NM_AIR_STAGE_EXTERN:
                fn->_functionType = MTLFunctionTypeVisible;
                [extNames addObject:fnName];
                break;
            default:                    fn->_functionType = MTLFunctionTypeVisible; break;
        }
        memcpy(fn->_bitCodeHash, funcs[i].sha256, sizeof(fn->_bitCodeHash));
        lib->_functions[fnName] = fn;
    }
    if (funcs) nm_nak_metallib_free_functions(funcs);
    lib->_externFunctionNames = [extNames copy];
    return lib;
}

- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
    if (!data) {
        if (error) *error = nnv_make_error(-1, @"dispatch_data_t is nil");
        return nil;
    }
    __block size_t segCount = 0u;
    __block const void *singlePtr = nullptr;
    __block size_t singleLen = 0u;
    dispatch_data_apply(data, ^bool(dispatch_data_t region, size_t offset, const void *ptr, size_t size) {
        (void)region; (void)offset;
        ++segCount;
        if (segCount == 1u) {
            singlePtr = ptr;
            singleLen = size;
            return true;
        }
        return false;
    });
    if (segCount == 1u && singlePtr && singleLen >= 4u) {
        NSData *compact = nnv_extract_air_mtlb_data(
            static_cast<const uint8_t *>(singlePtr), singleLen, (id)data);
        return [self _newLibraryFromMetallibNSData:compact error:error];
    }
    const void *mappedPtr = nullptr;
    size_t mappedSize = 0u;
    dispatch_data_t mapped = dispatch_data_create_map(data, &mappedPtr, &mappedSize);
    if (mapped && mappedPtr && mappedSize >= 4u) {
        NSData *compact = nnv_extract_air_mtlb_data(
            static_cast<const uint8_t *>(mappedPtr), mappedSize, (id)mapped);
        return [self _newLibraryFromMetallibNSData:compact error:error];
    }
    NSMutableData *buf = [[NSMutableData alloc] initWithCapacity:dispatch_data_get_size(data)];
    dispatch_data_apply(data, ^bool(dispatch_data_t region, size_t offset, const void *ptr, size_t size) {
        (void)region; (void)offset;
        if (ptr && size > 0) [buf appendBytes:ptr length:size];
        return true;
    });
    return [self _newLibraryFromMetallibNSData:buf error:error];
}

- (void)newLibraryWithData:(dispatch_data_t)data
         completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithData:data error:&err];
        if (completionHandler) completionHandler(lib, err);
    });
}

- (id<MTLLibrary>)newLibraryWithFile:(NSString *)filepath error:(NSError **)error {
    if (!filepath || filepath.length == 0u) {
        if (error) *error = nnv_make_error(-1, @"metallib filepath is empty");
        return nil;
    }
    NSData *d = [NSData dataWithContentsOfFile:filepath options:NSDataReadingMappedIfSafe error:error];
    if (!d) {
        d = nnv_mmap_read_file(filepath.UTF8String);
        if (d && error) *error = nil;
    }
    if (!d) return nil;
    return [self _newLibraryFromMetallibNSData:d error:error];
}

- (id<MTLLibrary>)newLibraryWithURL:(NSURL *)url error:(NSError **)error {
    if (!url) {
        if (error) *error = nnv_make_error(-1, @"metallib URL is nil");
        return nil;
    }
    NSData *d = [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:error];
    if (!d && url.isFileURL && url.path.length > 0u) {
        d = nnv_mmap_read_file(url.path.UTF8String);
        if (d && error) *error = nil;
    }
    if (!d) return nil;
    return [self _newLibraryFromMetallibNSData:d error:error];
}

- (id<MTLLibrary>)newDefaultLibrary {
    return [self newDefaultLibraryWithBundle:[NSBundle mainBundle] error:nil];
}

- (id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle error:(NSError **)error {
    NSURL *url = bundle ? [bundle URLForResource:@"default" withExtension:@"metallib"] : nil;
    if (!url) {
        if (error) *error = nnv_make_error(-1, @"default.metallib not found in bundle");
        return nil;
    }
    return [self newLibraryWithURL:url error:error];
}

- (id<MTLLibrary>)_nnvWrapAppleLibrary:(id)mtlLib sourceName:(const char *)srcName error:(NSError **)error {
    if (!mtlLib) return nil;
    if ([mtlLib isKindOfClass:[NNVLibrary class]]) return (id<MTLLibrary>)mtlLib;
    NSData *mtlbData = nil;
    SEL selContents = NSSelectorFromString(@"libraryDataContents");
    if ([mtlLib respondsToSelector:selContents]) {
        mtlbData = ((id (*)(id, SEL))objc_msgSend)(mtlLib, selContents);
    }
    if (![mtlbData isKindOfClass:[NSData class]] || mtlbData.length < 4u) {
        SEL selBitcode = NSSelectorFromString(@"bitcodeData");
        if ([mtlLib respondsToSelector:selBitcode]) {
            mtlbData = ((id (*)(id, SEL))objc_msgSend)(mtlLib, selBitcode);
        }
    }
    if (![mtlbData isKindOfClass:[NSData class]] || mtlbData.length < 4u) {
        os_log_error(nnv_log(), "%s: Apple library %s lacks extractable MTLB bytes",
                     srcName ?: "wrapAppleLibrary", class_getName(object_getClass(mtlLib)));
        if (error) {
            *error = nnv_make_library_error(MTLLibraryErrorUnsupported,
                                            @"MTLCompilerService returned library without extractable MTLB bytes");
        }
        return nil;
    }
    id<MTLLibrary> wrapped = [self _newLibraryFromMetallibNSData:mtlbData error:error];
    if ([wrapped isKindOfClass:[NNVLibrary class]]) {
        NNVLibrary *nvLib = (NNVLibrary *)wrapped;
        os_unfair_lock_lock(&nvLib->_appleLibLock);
        nvLib->_appleLibrary = mtlLib;
        os_unfair_lock_unlock(&nvLib->_appleLibLock);
    }
    return wrapped;
}

- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                               options:(MTLCompileOptions *)options
                                 error:(NSError **)error {
    if (!source || source.length == 0u) {
        if (error) *error = nnv_make_error(-1, @"MSL source string is empty");
        return nil;
    }
    NSData *srcUtf8 = nnv_msl_options_supported_inprocess(options)
        ? [source dataUsingEncoding:NSUTF8StringEncoding]
        : nil;
    if (srcUtf8 && srcUtf8.length > 0u) {
        NSString *cacheKeyArgs = nil;
        NSString *compileArgs = nnv_msl_compile_args(options, source, &cacheKeyArgs);
        uint8_t cacheDigest[CC_SHA256_DIGEST_LENGTH] = {0};
        BOOL metalNaming = NO;
        NSString *cachePath = nnv_msl_cache_path_and_digest(cacheKeyArgs, srcUtf8, cacheDigest, &metalNaming);
        if (!cachePath) {
            // Compute digest even when disk cache is disabled so in-memory MSL LRU cache still works.
            CC_SHA256_CTX ctx;
            CC_SHA256_Init(&ctx);
            static const char kTag[] = "nnv-msl-v2\0";
            CC_SHA256_Update(&ctx, kTag, (CC_LONG)sizeof(kTag));
            const std::string &osVer = nnv_kern_osversion();
            CC_SHA256_Update(&ctx, osVer.c_str(), (CC_LONG)(osVer.size() + 1u));
            if (cacheKeyArgs) {
                const char *a = cacheKeyArgs.UTF8String;
                if (a) CC_SHA256_Update(&ctx, a, (CC_LONG)(strlen(a) + 1));
            }
            CC_SHA256_Update(&ctx, srcUtf8.bytes, (CC_LONG)srcUtf8.length);
            CC_SHA256_Final(cacheDigest, &ctx);
        }
        if (NSData *ramMtlb = nnv_hot_msl_cache_lookup(cacheDigest)) {
            NSError *ramErr = nil;
            id<MTLLibrary> ramLib = [self _newLibraryFromMetallibNSData:ramMtlb error:&ramErr];
            if (ramLib) {
                return ramLib;
            }
        }
        if (cachePath.length > 0u) {
            NSData *cached = [NSData dataWithContentsOfFile:cachePath options:NSDataReadingMappedIfSafe error:nil];
            if (cached) {
                NSData *cachedMtlb = nil;
                if (metalNaming) {
                    constexpr NSUInteger kHdr = 4u + CC_SHA256_DIGEST_LENGTH;
                    const uint8_t *cb = static_cast<const uint8_t *>(cached.bytes);
                    if (cached.length >= kHdr + 4u &&
                        memcmp(cb, "NMML", 4) == 0 &&
                        memcmp(cb + 4, cacheDigest, CC_SHA256_DIGEST_LENGTH) == 0 &&
                        memcmp(cb + kHdr, "MTLB", 4) == 0) {
                        cachedMtlb = nnv_subdata_nocopy(cb + kHdr, cached.length - kHdr, cached);
                    }
                } else if (cached.length >= 4u && memcmp(cached.bytes, "MTLB", 4) == 0) {
                    cachedMtlb = cached;
                }
                NSError *cacheErr = nil;
                id<MTLLibrary> cachedLib = cachedMtlb
                    ? [self _newLibraryFromMetallibNSData:cachedMtlb error:&cacheErr]
                    : nil;
                if (cachedLib) {
                    nnv_hot_msl_cache_store(cacheDigest, cachedMtlb);
                    return cachedLib;
                }
                (void)unlink(cachePath.fileSystemRepresentation);
            }
        }
        NSString *warnings = nil;
        NSString *failure = nil;
        const char *optStr = compileArgs.UTF8String ?: "";
        const uint64_t sourceBytes = ((uint64_t)srcUtf8.length + 1ULL + 3ULL) & ~3ULL;
        const uint64_t optionBytes = (uint64_t)strlen(optStr) + 1ULL;
        std::vector<uint8_t> req((size_t)(16ULL + sourceBytes + optionBytes), 0u);
        memcpy(req.data(), &sourceBytes, 8);
        memcpy(req.data() + 8, &optionBytes, 8);
        memcpy(req.data() + 16, srcUtf8.bytes, srcUtf8.length);
        memcpy(req.data() + 16 + sourceBytes, optStr, (size_t)optionBytes);

        static std::atomic<bool> sPcmReady{false};
        static std::mutex sPcmInitLock;
        NSData *metallib = nil;
        if (!sPcmReady.load(std::memory_order_acquire)) {
            NSString *modDir = nnv_msl_modules_cache_dir();
            if (modDir.length == 0u) {
                sPcmReady.store(true, std::memory_order_release);
                metallib = nnv_mtlcompiler_codegen(13u, req, &warnings, &failure);
            } else {
                NSString *tsPath = [modDir stringByAppendingPathComponent:@"modules.timestamp"];
                if (access(tsPath.fileSystemRepresentation, R_OK) == 0) {
                    sPcmReady.store(true, std::memory_order_release);
                    metallib = nnv_mtlcompiler_codegen(13u, req, &warnings, &failure);
                } else {
                    std::unique_lock<std::mutex> pcmGuard(sPcmInitLock);
                    if (sPcmReady.load(std::memory_order_acquire)) {
                        pcmGuard.unlock();
                        metallib = nnv_mtlcompiler_codegen(13u, req, &warnings, &failure);
                    } else {
                        metallib = nnv_mtlcompiler_codegen(13u, req, &warnings, &failure);
                        sPcmReady.store(true, std::memory_order_release);
                    }
                }
            }
        } else {
            metallib = nnv_mtlcompiler_codegen(13u, req, &warnings, &failure);
        }

        if (metallib && metallib.length >= 4u) {
            id<MTLLibrary> lib = [self _newLibraryFromMetallibNSData:metallib error:error];
            if (lib) {
                if (warnings.length > 0u) {
                    nnv_klog("newLibraryWithSource warnings: %.180s", warnings.UTF8String ?: "");
                }
                if (memcmp(metallib.bytes, "MTLB", 4) == 0) {
                    nnv_hot_msl_cache_store(cacheDigest, metallib);
                }
                if (memcmp(metallib.bytes, "MTLB", 4) == 0 && cachePath.length > 0u) {
                    const char *finalFs = cachePath.fileSystemRepresentation;
                    if (metalNaming) {
                        NSString *tmpPath = [cachePath stringByAppendingString:@".tmp"];
                        const char *tmpFs = tmpPath.fileSystemRepresentation;
                        int fd = open(tmpFs, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
                        if (fd < 0 && errno == EEXIST) {
                            struct stat stTmp{};
                            if (stat(tmpFs, &stTmp) == 0 && (time(nullptr) - stTmp.st_mtime) > 30) {
                                (void)unlink(tmpFs);
                                fd = open(tmpFs, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
                            }
                        }
                        if (fd >= 0) {
                            uint8_t hdr[4 + CC_SHA256_DIGEST_LENGTH];
                            memcpy(hdr, "NMML", 4);
                            memcpy(hdr + 4, cacheDigest, CC_SHA256_DIGEST_LENGTH);
                            auto writeAll = [](int wfd, const uint8_t *p, size_t n) -> bool {
                                size_t off = 0;
                                while (off < n) {
                                    ssize_t r = write(wfd, p + off, n - off);
                                    if (r < 0) {
                                        if (errno == EINTR) continue;
                                        return false;
                                    }
                                    off += (size_t)r;
                                }
                                return true;
                            };
                            const bool ok = writeAll(fd, hdr, sizeof(hdr)) &&
                                            writeAll(fd, static_cast<const uint8_t *>(metallib.bytes), metallib.length);
                            const bool closed = (close(fd) == 0);
                            if (!ok || !closed || rename(tmpFs, finalFs) != 0) {
                                (void)unlink(tmpFs);
                            }
                        }
                    } else {
                        NSString *tmpFile = [NSString stringWithFormat:@"%@.tmp.%d.%u",
                                             cachePath, (int)getpid(), arc4random()];
                        if ([metallib writeToFile:tmpFile atomically:NO]) {
                            if (rename(tmpFile.fileSystemRepresentation, finalFs) != 0) {
                                (void)unlink(tmpFile.fileSystemRepresentation);
                            }
                        }
                    }
                }
                return lib;
            }
            return nil;
        }
        const BOOL serviceUnavailable =
            (failure && [failure containsString:@"codegen service unavailable"]);
        if (!serviceUnavailable) {
            os_log_error(nnv_log(), "newLibraryWithSource failed (in-process MTLCompiler): %{public}.240s",
                         failure.UTF8String ?: "unknown");
            if (error) {
                *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                                failure ?: @"MSL compilation failed");
            }
            return nil;
        }
    }

    Class superCls = nnv_device_superclass();
    if (!superCls || !class_respondsToSelector(superCls, @selector(newLibraryWithSource:options:error:))) {
        os_log_error(nnv_log(), "newLibraryWithSource failed: _MTLDevice online MSL compiler unavailable");
        if (error) *error = nnv_make_library_error(MTLLibraryErrorUnsupported, @"_MTLDevice online MSL compiler unavailable");
        return nil;
    }
    struct objc_super sup = { self, superCls };
    id mtlLib = CFBridgingRelease(
        ((void *(*)(struct objc_super *, SEL, NSString *, MTLCompileOptions *, NSError **))objc_msgSendSuper)(
            &sup, @selector(newLibraryWithSource:options:error:), source, options, error));
    if (!mtlLib) {
        os_log_error(nnv_log(), "newLibraryWithSource failed (super XPC): %{public}.240s",
                     (error && *error) ? ((*error).localizedDescription.UTF8String ?: "nil") : "nil");
        return nil;
    }
    return [self _nnvWrapAppleLibrary:mtlLib sourceName:"newLibraryWithSource:" error:error];
}

- (void)newLibraryWithSource:(NSString *)source
                     options:(MTLCompileOptions *)options
           completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithSource:source options:options error:&err];
        if (completionHandler) completionHandler(lib, err);
    });
}

- (NSData *)_nnvBitcodeForStitchedFunction:(NNVFunction *)cf
                            localAppleLibs:(NSMutableDictionary<NSValue *, id> *)localAppleLibs
                                     error:(NSError **)error {
    if (!cf || !cf->_metallibData || cf->_metallibData.length == 0u || !cf->_name || cf->_name.length == 0u) {
        if (error) {
            *error = nnv_make_library_error(
                MTLLibraryErrorCompileFailure,
                [NSString stringWithFormat:@"stitched function '%@' lacks extractable AIR bitcode",
                                           cf ? (cf->_name ?: @"") : @""]);
        }
        return nil;
    }
    os_unfair_lock_lock(&cf->_fcLock);
    NSData *cachedSpec = cf->_specializedBitcodeData;
    os_unfair_lock_unlock(&cf->_fcLock);
    if (cachedSpec && cachedSpec.length > 0u) {
        return cachedSpec;
    }

    [cf _ensureFunctionConstantMetadata];
    os_unfair_lock_lock(&cf->_fcLock);
    const BOOL hasDeclaredFC = (cf->_functionConstantsDictionary.count > 0u ||
                                cf->_declaredFcIndices.count > 0u);
    os_unfair_lock_unlock(&cf->_fcLock);
    const BOOL hasConstVals = (cf->_constantValues != nil);
    const BOOL hasRenamed = (cf->_specializedName && cf->_specializedName.length > 0u &&
                             ![cf->_specializedName isEqualToString:cf->_name]);
    if (hasConstVals || hasRenamed || hasDeclaredFC) {
        id appleLib = nil;
        NNVLibrary *parentLib = cf->_parentLibrary;
        if (parentLib) {
            os_unfair_lock_lock(&parentLib->_appleLibLock);
            appleLib = parentLib->_appleLibrary;
            os_unfair_lock_unlock(&parentLib->_appleLibLock);
        }
        NSValue *mtlbKey = [NSValue valueWithPointer:(__bridge const void *)cf->_metallibData];
        if (!appleLib && localAppleLibs) {
            appleLib = localAppleLibs[mtlbKey];
        }
        if (!appleLib) {
            Class superCls = nnv_device_superclass();
            SEL selNewData = @selector(newLibraryWithData:error:);
            if (superCls && class_respondsToSelector(superCls, selNewData)) {
                NSData *retainedMtlb = cf->_metallibData;
                dispatch_data_t dd = dispatch_data_create(
                    retainedMtlb.bytes, retainedMtlb.length,
                    dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0),
                    ^{ (void)retainedMtlb; });
                NSError *libErr = nil;
                struct objc_super sup = { self, superCls };
                appleLib = CFBridgingRelease(
                    ((void *(*)(struct objc_super *, SEL, dispatch_data_t, NSError **))objc_msgSendSuper)(
                        &sup, selNewData, dd, &libErr));
                if (!appleLib) {
                    nnv_klog("MTLCompiler stitch specialize: [super newLibraryWithData:] failed fn=%s err=%s",
                             cf->_name.UTF8String ?: "",
                             libErr ? (libErr.localizedDescription.UTF8String ?: "unknown") : "nil");
                } else {
                    if (parentLib) {
                        os_unfair_lock_lock(&parentLib->_appleLibLock);
                        if (!parentLib->_appleLibrary) {
                            parentLib->_appleLibrary = appleLib;
                        } else {
                            appleLib = parentLib->_appleLibrary;
                        }
                        os_unfair_lock_unlock(&parentLib->_appleLibLock);
                    }
                    if (localAppleLibs) {
                        localAppleLibs[mtlbKey] = appleLib;
                    }
                }
            }
        }
        if (appleLib) {
            MTLFunctionDescriptor *fdesc = [MTLFunctionDescriptor functionDescriptor];
            fdesc.name = cf->_name;
            fdesc.constantValues = cf->_constantValues ?: [[MTLFunctionConstantValues alloc] init];
            if (cf->_specializedName && cf->_specializedName.length > 0u) {
                fdesc.specializedName = cf->_specializedName;
            }
            fdesc.options = cf->_options;
            NSError *specErr = nil;
            id appleFn = [appleLib newFunctionWithDescriptor:fdesc error:&specErr];
            if (appleFn) {
                NSData *specBc = nil;
                SEL selBc = NSSelectorFromString(@"bitcodeData");
                if ([appleFn respondsToSelector:selBc]) {
                    specBc = ((id (*)(id, SEL))objc_msgSend)(appleFn, selBc);
                }
                if (![specBc isKindOfClass:[NSData class]] || specBc.length == 0u) {
                    SEL selBcInt = NSSelectorFromString(@"bitcodeDataInternal");
                    if ([appleFn respondsToSelector:selBcInt]) {
                        specBc = ((id (*)(id, SEL))objc_msgSend)(appleFn, selBcInt);
                    }
                }
                if ([specBc isKindOfClass:[NSData class]] && specBc.length > 0u) {
                    NSData *copied = [specBc copy];
                    os_unfair_lock_lock(&cf->_fcLock);
                    cf->_specializedBitcodeData = copied;
                    os_unfair_lock_unlock(&cf->_fcLock);
                    return copied;
                }
            }
        }
        if (hasConstVals || hasRenamed) {
            if (error) {
                *error = nnv_make_library_error(
                    MTLLibraryErrorCompileFailure,
                    [NSString stringWithFormat:@"stitched function '%@' specialization failed",
                                               cf->_specializedName ?: (cf->_name ?: @"")]);
            }
            return nil;
        }
    }

    NSData *bitcode = nnv_extract_function_bitcode(cf->_metallibData, cf->_name);
    if (!bitcode || bitcode.length == 0u) {
        if (error) {
            *error = nnv_make_library_error(
                MTLLibraryErrorCompileFailure,
                [NSString stringWithFormat:@"stitched function '%@' lacks extractable AIR bitcode",
                                           cf->_name ?: @""]);
        }
        return nil;
    }
    return bitcode;
}

- (id<MTLLibrary>)_nnvStitchWithMTLCompilerDag:(NSString *)dag
                                     functions:(NSArray<NNVFunction *> *)functions
                                         error:(NSError **)error {
    if (!dag || dag.length == 0u || !dag.UTF8String || !functions || functions.count == 0u) {
        if (error) *error = nnv_make_library_error(MTLLibraryErrorCompileFailure, @"stitch DAG or functions empty");
        return nil;
    }
    std::vector<uint8_t> request;
    auto pushWord = [&](uint32_t v) {
        const uint8_t *b = reinterpret_cast<const uint8_t *>(&v);
        request.insert(request.end(), b, b + 4);
    };
    const char *dagText = dag.UTF8String;
    pushWord(0x64616720u /* 'dag ' */);
    request.insert(request.end(), dagText, dagText + strlen(dagText) + 1);
    pushWord(0x6e756d66u /* 'numf' */);
    pushWord((uint32_t)functions.count);
    NSMutableDictionary<NSValue *, id> *localAppleLibs = [[NSMutableDictionary alloc] init];
    for (NNVFunction *cf in functions) {
        NSData *bitcode = [self _nnvBitcodeForStitchedFunction:cf
                                                localAppleLibs:localAppleLibs
                                                         error:error];
        if (!bitcode || bitcode.length == 0u) {
            return nil;
        }
        pushWord(0x62697463u /* 'bitc' */);
        pushWord((uint32_t)bitcode.length);
        const uint8_t *b = static_cast<const uint8_t *>(bitcode.bytes);
        request.insert(request.end(), b, b + bitcode.length);
    }
    // macOS 27 MTLCompilerObject::stitchFunctionDag trailing slots: 'nums', 'ptfm', 'arid'.
    pushWord(0x6e756d73u /* 'nums' */); pushWord(0u);
    pushWord(0x7074666du /* 'ptfm' */); pushWord(0u);
    pushWord(0x61726964u /* 'arid' */); pushWord(0u);

    NNVDeviceState *stitchSt = nnv_state(self);
    NSString *stitchCacheKey = nil;
    if (stitchSt && !request.empty()) {
        uint8_t digest[CC_SHA256_DIGEST_LENGTH]{};
        CC_SHA256(request.data(), (CC_LONG)request.size(), digest);
        char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
        for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
            snprintf(hex + i * 2, 3, "%02x", digest[i]);
        }
        stitchCacheKey = [NSString stringWithUTF8String:hex];
        os_unfair_lock_lock(&stitchSt->_lock);
        id<MTLLibrary> cached = stitchSt->_stitchedLibCache[stitchCacheKey];
        os_unfair_lock_unlock(&stitchSt->_lock);
        if (cached) {
            return cached;
        }
    }

    NSString *warnings = nil, *failure = nil;
    NSData *metallib = nnv_mtlcompiler_codegen(14u, request, &warnings, &failure);
    if (!metallib || metallib.length < 4u) {
        os_log_error(nnv_log(), "MTLCompiler stitch (req 14) failed fns=%lu err=%{public}s",
                     (unsigned long)functions.count, failure.UTF8String ?: "unknown");
        if (error) {
            *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                            failure ?: @"MTLCompiler stitch failed");
        }
        return nil;
    }
    if (const char *dumpStitchDir = getenv("NATIVE_METAL_DUMP_STITCH_DIR");
        dumpStitchDir && dumpStitchDir[0]) {
        static std::atomic<uint32_t> sStitchDumpSeq{0};
        uint32_t seq = sStitchDumpSeq.fetch_add(1u, std::memory_order_relaxed);
        NSString *p = [NSString stringWithFormat:@"%s/stitch_%03u.metallib", dumpStitchDir, seq];
        [metallib writeToFile:p atomically:NO];
    }
    id<MTLLibrary> lib = [self _newLibraryFromMetallibNSData:metallib error:error];
    if (lib && stitchSt && stitchCacheKey) {
        os_unfair_lock_lock(&stitchSt->_lock);
        if (!stitchSt->_stitchedLibCache) {
            stitchSt->_stitchedLibCache = [[NSMutableDictionary alloc] init];
        }
        if (stitchSt->_stitchedLibCache.count >= 64u) {
            [stitchSt->_stitchedLibCache removeAllObjects];
        }
        stitchSt->_stitchedLibCache[stitchCacheKey] = lib;
        os_unfair_lock_unlock(&stitchSt->_lock);
    }
    return lib;
}

- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                                             error:(NSError **)error {
    if (!descriptor || ![descriptor isKindOfClass:[MTLStitchedLibraryDescriptor class]]) {
        if (error) *error = nnv_make_library_error(MTLLibraryErrorCompileFailure, @"MTLStitchedLibraryDescriptor is nil or invalid");
        return nil;
    }
    NSArray<MTLFunctionStitchingGraph *> *graphs = descriptor.functionGraphs;
    if (!graphs || graphs.count == 0u) {
        if (error) *error = nnv_make_library_error(MTLLibraryErrorCompileFailure, @"MTLStitchedLibraryDescriptor has no functionGraphs");
        return nil;
    }
    NSArray<id<MTLFunction>> *rawFuncs = descriptor.functions ?: @[];
    NSMutableArray<NNVFunction *> *resolvedFuncs = [[NSMutableArray alloc] initWithCapacity:rawFuncs.count];
    BOOL allHaveMetallib = (rawFuncs.count > 0u);
    for (id item in rawFuncs) {
        if (![item isKindOfClass:[NNVFunction class]]) {
            if (error) {
                *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                                @"MTLStitchedLibraryDescriptor contains non-NativeNvidiaMetal function");
            }
            return nil;
        }
        NNVFunction *cf = (NNVFunction *)item;
        const BOOL hasBitcode = (cf->_metallibData && cf->_metallibData.length > 0u);
        const BOOL hasStitch = (cf->_isStitched && cf->_stitchData != nil && !cf->_stitchData->_nodes.empty());
        if ((!hasBitcode && !hasStitch) || !cf->_name || cf->_name.length == 0u) {
            if (error) {
                *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                                @"MTLStitchedLibraryDescriptor function lacks AIR metallib bitcode or stitch graph");
            }
            return nil;
        }
        if (!hasBitcode) allHaveMetallib = NO;
        [resolvedFuncs addObject:cf];
    }

    SEL selDag = NSSelectorFromString(@"newDagStringWithGraphs:");
    if (allHaveMetallib && [self respondsToSelector:selDag]) {
        NSString *dag = CFBridgingRelease(
            ((void *(*)(id, SEL, id))objc_msgSend)(self, selDag, graphs));
        if ([dag isKindOfClass:[NSString class]] && dag.length > 0u) {
            NSError *compilerErr = nil;
            id<MTLLibrary> stitchedLib = [self _nnvStitchWithMTLCompilerDag:dag
                                                                  functions:resolvedFuncs
                                                                      error:&compilerErr];
            if (stitchedLib) {
                return stitchedLib;
            }
            nnv_klog("newLibraryWithStitchedDescriptor: MTLCompiler fallback err=%s",
                     compilerErr.localizedDescription.UTF8String ?: "unknown");
        }
    }

    NNVLibrary *lib = [[NNVLibrary alloc] init];
    lib->_device = (id<MTLDevice>)self;
    lib->_state = nnv_state(self);
    lib->_functions = [[NSMutableDictionary alloc] initWithCapacity:graphs.count];
    for (MTLFunctionStitchingGraph *g in graphs) {
        uint8_t hash32[32]{};
        NNVStitchGraphData *gd = nnv_flatten_stitch_graph(g, resolvedFuncs, hash32, error);
        if (!gd) {
            nnv_klog("newLibraryWithStitchedDescriptor: flatten failed fn=%s err=%s",
                     g.functionName.UTF8String ?: "",
                     (error && *error) ? (*error).localizedDescription.UTF8String : "unknown");
            return nil;
        }
        NNVFunction *fn = [[NNVFunction alloc] init];
        fn->_device = (id<MTLDevice>)self;
        fn->_state = lib->_state;
        fn->_parentLibrary = lib;
        fn->_name = [gd->_symbolName copy];
        fn->_functionType = MTLFunctionTypeVisible;
        fn->_isStitched = YES;
        fn->_stitchData = gd;
        memcpy(fn->_bitCodeHash, hash32, sizeof(fn->_bitCodeHash));
        lib->_functions[fn->_name] = fn;
    }
    return lib;
}

- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                          destinationBinaryArchive:(id)binaryArchive
                                             error:(NSError **)error {
    (void)binaryArchive;
    return [self newLibraryWithStitchedDescriptor:descriptor error:error];
}

- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                destinationBinaryArchive:(id)binaryArchive
                       completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    (void)binaryArchive;
    [self newLibraryWithStitchedDescriptor:descriptor completionHandler:completionHandler];
}

- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                       completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithStitchedDescriptor:descriptor error:&err];
        if (completionHandler) completionHandler(lib, err);
    });
}

- (id<MTLLibrary>)newLibraryWithStitchedDescriptorSPI:(MTLStitchedLibraryDescriptor *)descriptor
                                                error:(NSError **)error {
    return [self newLibraryWithStitchedDescriptor:descriptor error:error];
}

- (id<MTLLibrary>)newLibraryWithDAG:(NSString *)dag
                          functions:(NSArray *)functions
                              error:(NSError **)error {
    NSMutableArray<NNVFunction *> *resolved = [[NSMutableArray alloc] initWithCapacity:functions.count];
    for (id item in (functions ?: @[])) {
        if (![item isKindOfClass:[NNVFunction class]]) {
            if (error) *error = nnv_make_library_error(MTLLibraryErrorCompileFailure, @"foreign function in newLibraryWithDAG");
            return nil;
        }
        [resolved addObject:(NNVFunction *)item];
    }
    return [self _nnvStitchWithMTLCompilerDag:dag functions:resolved error:error];
}

- (id<MTLLibrary>)newLibraryWithCIFilters:(NSArray *)imageFilterFunctions
                  imageFilterFunctionInfo:(const void *)functionInfo
                                    error:(NSError **)error {
    const auto *infos = static_cast<const NnvImageFilterFunctionInfoSPI *>(functionInfo);
    if (imageFilterFunctions.count == 0u || !infos) {
        if (error) {
            *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                            @"image filter linking needs functions and their infos");
        }
        return nil;
    }
    for (id item in imageFilterFunctions) {
        if (![item isKindOfClass:[NNVFunction class]]) {
            if (error) {
                *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                                @"image filter linking received a function from another device");
            }
            return nil;
        }
    }
    struct Linked {
        std::string name;
        uint32_t module;
        const NnvImageFilterFunctionInfoSPI *info;
    };
    std::vector<Linked> linked;
    linked.reserve(imageFilterFunctions.count);
    std::vector<NSData *> modules;
    size_t namesBytes = 0, infoBytes = 0;
    for (NSUInteger i = 0; i < imageFilterFunctions.count; ++i) {
        NNVFunction *fn = (NNVFunction *)imageFilterFunctions[i];
        const NnvImageFilterFunctionInfoSPI &info = infos[i];
        NSData *bitcode = nnv_extract_function_bitcode(fn->_metallibData, fn->_name);
        const char *name = fn->_name.UTF8String;
        if (!bitcode || bitcode.length == 0u || !name || name[0] == '\0') {
            if (error) {
                *error = nnv_make_library_error(
                    MTLLibraryErrorCompileFailure,
                    [NSString stringWithFormat:@"image filter function '%@' lacks extractable AIR bitcode",
                                               fn->_name ?: @""]);
            }
            return nil;
        }
        if (info.argumentCount > 4096u || (info.argumentCount > 0 && !info.arguments)) {
            if (error) {
                *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                                @"image filter function info has an invalid argument array");
            }
            return nil;
        }
        uint32_t module = 0;
        while (module < modules.size() && ![modules[module] isEqualToData:bitcode]) ++module;
        if (module == modules.size()) modules.push_back(bitcode);
        linked.push_back(Linked{std::string(name), module, &info});
        namesBytes += linked.back().name.size() + 1u;
        infoBytes += 12u + 12u * (size_t)info.argumentCount;
    }

    auto align8 = [](size_t n) -> size_t { return (n + 7u) & ~(size_t)7u; };
    const size_t infoAt = 0x14u + align8(namesBytes);
    const size_t tableAt = align8(infoAt + infoBytes);
    size_t total = tableAt + 8u * modules.size();
    for (NSData *m : modules) total += align8(m.length);
    if (total > UINT32_MAX) {
        if (error) {
            *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                            @"image filter functions do not fit one link request");
        }
        return nil;
    }
    std::vector<uint8_t> request(total, 0u);
    auto putU32 = [&](size_t at, uint32_t v) { memcpy(request.data() + at, &v, 4); };
    putU32(0x00u, (uint32_t)linked.size());
    putU32(0x04u, (uint32_t)infoAt);
    putU32(0x08u, (uint32_t)modules.size());
    putU32(0x0cu, (uint32_t)tableAt);
    size_t at = 0x14u;
    for (const Linked &l : linked) {
        memcpy(request.data() + at, l.name.c_str(), l.name.size() + 1u);
        at += l.name.size() + 1u;
    }
    at = infoAt;
    for (const Linked &l : linked) {
        putU32(at, l.info->earlyOut ? 1u : 0u);
        putU32(at + 4u, l.module);
        putU32(at + 8u, (uint32_t)l.info->argumentCount);
        at += 12u;
        for (uint64_t a = 0; a < l.info->argumentCount; ++a) {
            putU32(at, (uint32_t)l.info->arguments[a].type);
            putU32(at + 4u, (uint32_t)l.info->arguments[a].operands[0]);
            putU32(at + 8u, (uint32_t)l.info->arguments[a].operands[1]);
            at += 12u;
        }
    }
    size_t moduleAt = tableAt + 8u * modules.size();
    for (size_t m = 0; m < modules.size(); ++m) {
        putU32(tableAt + 8u * m, (uint32_t)moduleAt);
        putU32(tableAt + 8u * m + 4u, (uint32_t)modules[m].length);
        memcpy(request.data() + moduleAt, modules[m].bytes, modules[m].length);
        moduleAt += align8(modules[m].length);
    }

    NSString *warnings = nil, *failure = nil;
    NSData *metallib = nnv_mtlcompiler_codegen(5u, request, &warnings, &failure);
    if (!metallib || metallib.length < 4u) {
        os_log_error(nnv_log(), "MTLCompiler image filter link (req 5) failed fns=%lu err=%{public}s",
                     (unsigned long)linked.size(), failure.UTF8String ?: "unknown");
        if (error) {
            *error = nnv_make_library_error(MTLLibraryErrorCompileFailure,
                                            failure ?: @"MTLCompiler image filter link failed");
        }
        return nil;
    }
    return [self _newLibraryFromMetallibNSData:metallib error:error];
}

- (id<MTLLibrary>)newLibraryWithImageFilterFunctionsSPI:(NSArray *)imageFilterFunctions
                                imageFilterFunctionInfo:(const void *)functionInfo
                                                  error:(NSError **)error {
    return [self newLibraryWithCIFilters:imageFilterFunctions imageFilterFunctionInfo:functionInfo error:error];
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithImageFilterFunctionsSPI:(NSArray *)imageFilterFunctions
                                                          imageFilterFunctionInfo:(const void *)functionInfo
                                                                            error:(NSError **)error {
    id<MTLLibrary> lib = [self newLibraryWithImageFilterFunctionsSPI:imageFilterFunctions
                                             imageFilterFunctionInfo:functionInfo
                                                               error:error];
    if (!lib) return nil;
    id<MTLFunction> kernel = [lib newFunctionWithName:@"ciKernelMain"];
    if (!kernel) {
        if (error) {
            *error = nnv_make_library_error(MTLLibraryErrorFunctionNotFound,
                                            @"linked image filter library has no ciKernelMain");
        }
        return nil;
    }
    return [self newComputePipelineStateWithFunction:kernel error:error];
}

- (id<MTLLibrary>)newLibraryWithDescriptor:(id)descriptor error:(NSError **)error {
    if (!descriptor) {
        if (error) *error = nnv_make_error(-1, @"library descriptor is nil");
        return nil;
    }
    if ([descriptor isKindOfClass:[MTLStitchedLibraryDescriptor class]]) {
        return [self newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor error:error];
    }
    SEL sSource = NSSelectorFromString(@"source");
    if ([descriptor respondsToSelector:sSource]) {
        NSString *src = ((id (*)(id, SEL))objc_msgSend)(descriptor, sSource);
        if ([src isKindOfClass:[NSString class]] && src.length > 0u) {
            MTLCompileOptions *opts = nil;
            SEL sOpts = NSSelectorFromString(@"compileOptions");
            if ([descriptor respondsToSelector:sOpts]) {
                opts = ((id (*)(id, SEL))objc_msgSend)(descriptor, sOpts);
            } else if ([descriptor respondsToSelector:@selector(options)]) {
                opts = ((id (*)(id, SEL))objc_msgSend)(descriptor, @selector(options));
            }
            return [self newLibraryWithSource:src options:opts error:error];
        }
    }
    SEL sData = NSSelectorFromString(@"data");
    if ([descriptor respondsToSelector:sData]) {
        id d = ((id (*)(id, SEL))objc_msgSend)(descriptor, sData);
        if ([d isKindOfClass:[NSData class]]) {
            return [self _newLibraryFromMetallibNSData:(NSData *)d error:error];
        }
        if (d) {
            return [self newLibraryWithData:(dispatch_data_t)d error:error];
        }
    }
    SEL sUrl = NSSelectorFromString(@"URL");
    if ([descriptor respondsToSelector:sUrl]) {
        NSURL *u = ((id (*)(id, SEL))objc_msgSend)(descriptor, sUrl);
        if ([u isKindOfClass:[NSURL class]]) {
            return [self newLibraryWithURL:u error:error];
        }
    }
    SEL sPath = NSSelectorFromString(@"filePath");
    if ([descriptor respondsToSelector:sPath]) {
        NSString *fp = ((id (*)(id, SEL))objc_msgSend)(descriptor, sPath);
        if ([fp isKindOfClass:[NSString class]] && fp.length > 0u) {
            return [self newLibraryWithFile:fp error:error];
        }
    }
    if (error) {
        *error = nnv_make_library_error(MTLLibraryErrorUnsupported, @"unsupported MTLLibraryDescriptor variant");
    }
    return nil;
}

- (id<MTLLibrary>)newLibraryWithDescriptorSPI:(id)descriptor error:(NSError **)error {
    return [self newLibraryWithDescriptor:descriptor error:error];
}

- (void)newLibraryWithDescriptor:(id)descriptor
               completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithDescriptor:descriptor error:&err];
        if (completionHandler) completionHandler(lib, err);
    });
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor error:(NSError **)error {
    return [[NNVRenderPipelineState alloc] initWithState:nnv_state(self) descriptor:descriptor];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor options:(MTLPipelineOption)options reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection error:(NSError **)error {
    if (reflection) *reflection = nil;
    return [self newRenderPipelineStateWithDescriptor:descriptor error:error];
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTLRenderPipelineDescriptor *descCopy = [descriptor copy];
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy error:&err];
        if (completionHandler) completionHandler(pso, err);
    });
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor options:(MTLPipelineOption)options completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    MTLRenderPipelineDescriptor *descCopy = [descriptor copy];
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        MTLRenderPipelineReflection *refl = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy options:options reflection:&refl error:&err];
        if (completionHandler) completionHandler(pso, refl, err);
    });
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction error:(NSError **)error {
    return [[NNVComputePipelineState alloc] initWithState:nnv_state(self) function:computeFunction];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction options:(MTLPipelineOption)options reflection:(MTLAutoreleasedComputePipelineReflection *)reflection error:(NSError **)error {
    if (reflection) *reflection = nil;
    return [self newComputePipelineStateWithFunction:computeFunction error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor error:(NSError **)error {
    (void)error;
    return [[NNVComputePipelineState alloc] initWithState:nnv_state(self)
                                                 function:(descriptor ? descriptor.computeFunction : nil)
                                          linkedFunctions:(descriptor ? descriptor.linkedFunctions : nil)];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor options:(MTLPipelineOption)options reflection:(MTLAutoreleasedComputePipelineReflection *)reflection error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    return [self newComputePipelineStateWithDescriptor:descriptor error:error];
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction error:&err];
        if (completionHandler) completionHandler(pso, err);
    });
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction options:(MTLPipelineOption)options completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        MTLComputePipelineReflection *refl = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction options:options reflection:&refl error:&err];
        if (completionHandler) completionHandler(pso, refl, err);
    });
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    MTLComputePipelineDescriptor *descCopy = [descriptor copy];
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy error:&err];
        if (completionHandler) completionHandler(pso, err);
    });
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor options:(MTLPipelineOption)options completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    MTLComputePipelineDescriptor *descCopy = [descriptor copy];
    nnv_dispatch_async_compile(^{
        NSError *err = nil;
        MTLComputePipelineReflection *refl = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy options:options reflection:&refl error:&err];
        if (completionHandler) completionHandler(pso, refl, err);
    });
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
            // Public Metal protocols required by MPS (e.g. MPSCommandBufferImageCache checks conformsToProtocol:MTLCommandBuffer).
            {"NNVCommandQueue", "MTLCommandQueue"},
            {"NNVCommandBuffer", "MTLCommandBuffer"},
            {"NNVBuffer", "MTLResource"},
            {"NNVBuffer", "MTLBuffer"},
            {"NNVTexture", "MTLResource"},
            {"NNVTexture", "MTLTexture"},
            {"NNVHeap", "MTLHeap"},
            {"NNVRenderCommandEncoder", "MTLCommandEncoder"},
            {"NNVRenderCommandEncoder", "MTLRenderCommandEncoder"},
            {"NNVComputeCommandEncoder", "MTLCommandEncoder"},
            {"NNVComputeCommandEncoder", "MTLComputeCommandEncoder"},
            {"NNVBlitCommandEncoder", "MTLCommandEncoder"},
            {"NNVBlitCommandEncoder", "MTLBlitCommandEncoder"},
            {"NNVRenderPipelineState", "MTLRenderPipelineState"},
            {"NNVComputePipelineState", "MTLComputePipelineState"},
            {"NNVSamplerState", "MTLSamplerState"},
            {"NNVDepthStencilState", "MTLDepthStencilState"},
            {"NNVFence", "MTLFence"},
            {"NNVSharedEvent", "MTLEvent"},
            {"NNVSharedEvent", "MTLSharedEvent"},
            {"NNVLibrary", "MTLLibrary"},
            {"NNVFunction", "MTLFunction"},
            {"NNVResidencySet", "MTLResidencySet"},
            {"NNVArgumentEncoder", "MTLArgumentEncoder"},
            // Private Metal SPI protocols.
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
            {"NNVArgumentEncoder", "MTLArgumentEncoderSPI"},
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

static bool nnv_bootargs_has_token(const char *args, const char *token) {
    if (!args || !token || token[0] == '\0') return false;
    const size_t tlen = strlen(token);
    const char *p = args;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
        if (*p == '\0') break;
        const char *start = p;
        while (*p != '\0' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
        if (static_cast<size_t>(p - start) == tlen && memcmp(start, token, tlen) == 0) {
            return true;
        }
    }
    return false;
}

static void nnv_apply_default_ci_mps_env(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        char bootargs[2048] = {};
        size_t len = sizeof(bootargs) - 1u;
        bool disableMps = false;
        if (sysctlbyname("kern.bootargs", bootargs, &len, nullptr, 0) == 0 && len > 0u) {
            bootargs[std::min<size_t>(len, sizeof(bootargs) - 1u)] = '\0';
            disableMps = nnv_bootargs_has_token(bootargs, "ci-mps=0");
        }
        if (disableMps) {
            setenv("CI_ENABLE_MPS", "0", 0);
        }
    });
}

static void nnv_apply_default_ca_prefs(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        setenv("CA_DISABLE_FRAMEBUFFER_COMPRESSION", "1", 1);
        setenv("CA_DISPLAY_EDR_HEADROOM", "1", 1);
        setenv("CA_FP16_MIN_HEADROOM", "1e30", 1);
        setenv("CA_ALLOW_EDR_MIRRORING", "0", 1);
        CFPreferencesSetAppValue(CFSTR("CAEnableDeepFramebuffer"), kCFBooleanFalse, kCFPreferencesCurrentApplication);
        CFPreferencesSetAppValue(CFSTR("CAEnableFramebufferCompression"), kCFBooleanFalse, kCFPreferencesCurrentApplication);
        CFPreferencesSetAppValue(CFSTR("CAEnableIOSurfaceCompression"), kCFBooleanFalse, kCFPreferencesCurrentApplication);
    });
}

static void nnv_init_ws_ca_pacing_and_hooks(void) {
    char bootargs[2048] = {};
    size_t len = sizeof(bootargs) - 1u;
    if (sysctlbyname("kern.bootargs", bootargs, &len, nullptr, 0) == 0 && len > 0u) {
        bootargs[std::min<size_t>(len, sizeof(bootargs) - 1u)] = '\0';
    } else {
        bootargs[0] = '\0';
    }

    // 1. Default-enable CA_FORCE_TRIPLE_BUFFERED_LATENCY (aligned with upstream 5a3b1bf),
    // overridable via ca-triple-buffer=0 boot-arg or /tmp/nm_disable_triple_buf.
    const bool disableTriple = nnv_bootargs_has_token(bootargs, "ca-triple-buffer=0") ||
                               access("/tmp/nm_disable_triple_buf", F_OK) == 0;
    if (!disableTriple) {
        auto setOption = reinterpret_cast<void (*)(unsigned, bool)>(dlsym(RTLD_DEFAULT, "CASetDebugOption"));
        auto optionName = reinterpret_cast<const char *(*)(unsigned)>(dlsym(RTLD_DEFAULT, "CAGetDebugOptionEnvVariableName"));
        unsigned index = ~0u;
        for (unsigned i = 0; optionName && i < 1024; ++i) {
            const char *name = optionName(i);
            if (!name) break;
            if (strcmp(name, "CA_FORCE_TRIPLE_BUFFERED_LATENCY") == 0) {
                index = i;
                break;
            }
        }
        const bool ok = (setOption != nullptr && index != ~0u);
        if (ok) {
            setOption(index, true);
        }
        os_log(nnv_log(), "NativeNvidiaMetal: CA_FORCE_TRIPLE_BUFFERED_LATENCY %{public}s (idx=%u)",
               ok ? "enabled" : "not found", index);
    }

    // 2. WindowServer external-update async submit offload hooks (aligned with upstream 95d7462).
    // Overridable via ca-ws-async=0 boot-arg or NNV_WS_ASYNC=0 env var.
    const char *wsAsyncEnv = getenv("NNV_WS_ASYNC");
    const bool wsAsyncOn = !nnv_bootargs_has_token(bootargs, "ca-ws-async=0") &&
                           !(wsAsyncEnv && wsAsyncEnv[0] == '0');
    gNnvWsAsyncEnabled.store(wsAsyncOn, std::memory_order_release);

    Class display = objc_getClass("CAWindowServerDisplay");
    if (!display) return;
    static SEL beginSel = sel_registerName("beginExternalUpdate:usingSoftwareRenderer:");
    Method beginM = class_getInstanceMethod(display, beginSel);
    if (beginM && method_getNumberOfArguments(beginM) == 4) {
        static auto beginOriginal = reinterpret_cast<uint64_t (*)(id, SEL, void *, uint64_t)>(
            method_getImplementation(beginM));
        method_setImplementation(beginM, imp_implementationWithBlock(^uint64_t(id selfObj, void *update, uint64_t software) {
            gNnvWsInExternalUpdate.store(true, std::memory_order_release);
            return beginOriginal(selfObj, beginSel, update, software);
        }));
    }
    static SEL finishSel = sel_registerName("finishExternalUpdate:withFlags:debugInfo:");
    Method finishM = class_getInstanceMethod(display, finishSel);
    if (finishM && method_getNumberOfArguments(finishM) == 5) {
        static auto finishOriginal = reinterpret_cast<BOOL (*)(id, SEL, void *, uint32_t, uint64_t)>(
            method_getImplementation(finishM));
        method_setImplementation(finishM, imp_implementationWithBlock(^BOOL(id selfObj, void *update, uint32_t flags, uint64_t debugInfo) {
            nnv_ws_drain_pending_submits();
            gNnvWsInExternalUpdate.store(false, std::memory_order_release);
            return finishOriginal(selfObj, finishSel, update, flags, debugInfo);
        }));
        gNnvWsFinishHooked.store(true, std::memory_order_release);
        os_log(nnv_log(), "NativeNvidiaMetal: hooked CAWindowServerDisplay externalUpdate (wsAsync=%d)",
               wsAsyncOn ? 1 : 0);
    }
}

__attribute__((constructor)) static void nnv_ws_early_ca_prefs(void) {
    const char *pn = getprogname();
    if (pn && strcmp(pn, "WindowServer") == 0) {
        nnv_apply_default_ca_prefs();
        nnv_init_ws_ca_pacing_and_hooks();
    }
}

static bool nnv_is_headless_no_gpu_daemon(void) {
    const char *pn = getprogname();
    if (!pn) return false;
    return strcmp(pn, "linkd") == 0 ||
           strcmp(pn, "contextstored") == 0 ||
           strcmp(pn, "ContextStoreAgent") == 0 ||
           strcmp(pn, "siriinferenced") == 0 ||
           strcmp(pn, "siriknowledged") == 0 ||
           strcmp(pn, "mlhostd") == 0 ||
           strcmp(pn, "suggestd") == 0 ||
           strcmp(pn, "duetexpertd") == 0 ||
           strcmp(pn, "knowledge-agent") == 0 ||
           strcmp(pn, "biomesyncd") == 0;
}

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

    if (nnv_is_headless_no_gpu_daemon()) {
        return nil;
    }

    if (port == IO_OBJECT_NULL || !nnv_marker_present("NativeNvidiaMetal.publish")) {
        os_log(nnv_log(), "NativeNvidiaMetal: port=%u or publish marker missing, returning nil", port);
        return nil;
    }
    nnv_apply_default_ci_mps_env();
    NNVDeviceState *state = [[NNVDeviceState alloc] initWithAcceleratorPort:port];
    if (!state || !state->_hw) {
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
    nnv_apply_default_ca_prefs();
    nnv_fill_base_limits(deviceObj);
    [state warmBuiltinPipelinesAsync];
    nnv_klog("NNVMetalDevice init OK port=%u proc=%s pid=%d", port, getprogname() ?: "?", (int)getpid());
    os_log(nnv_log(), "NativeNvidiaMetal: returning NNVMetalDevice for port=%u", port);
    return (NativeNvidiaMetalDevice *)deviceObj;
}

@end

extern "C" id<MTLDevice> nm_nv_create_host_test_device(void) {
    nnv_apply_default_ci_mps_env();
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
    nnv_apply_default_ca_prefs();
    nnv_fill_base_limits(deviceObj);
    return (id<MTLDevice>)deviceObj;
}
