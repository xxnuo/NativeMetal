/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Zero-libLLVM, zero-m2v Apple AIR -> Mesa NIR -> NVIDIA NAK SASS compiler C ABI.
 * Supports Orin GA10B (0x17b, SM87) and Thor GB10B (0x1ab SM100, 0x1b0 SM120).
 * Safe for C11, C++20, ObjC++, and Rust bindgen/FFI. */
#ifndef NATIVE_METAL_NAK_PIPELINE_CABI_H
#define NATIVE_METAL_NAK_PIPELINE_CABI_H

#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/air_to_nir_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_NAK_CACHE_FORMAT_VERSION UINT32_C(3)
#define NM_NAK_CACHE_MAGIC          UINT32_C(0x4B4E4D4E) /* "NMNK" LE */
#define NM_NAK_MAX_SPH_DWORDS       UINT32_C(32)
#define NM_NAK_MAX_QMD_DWORDS       UINT32_C(96)
#define NM_NAK_CB0_MAX_BUF_SLOTS            UINT32_C(32)
#define NM_NAK_CB0_NUM_WG_OFFSET            UINT32_C(512)  /* vec3<u32> num_workgroups (dword 128..131) */
#define NM_NAK_CB0_TEX_OFFSET               UINT32_C(528)  /* 128 x u32 TIC indices (dword 132..259) */
#define NM_NAK_CB0_MAX_TEX_SLOTS            UINT32_C(128)
#define NM_NAK_CB0_FB_FETCH_OFFSET          UINT32_C(1040) /* 8 x u32 [[color(0..7)]] TIC indices (dword 260..267) */
#define NM_NAK_CB0_MAX_FB_FETCH_SLOTS       UINT32_C(8)
#define NM_NAK_CB0_SAMPLER_OFFSET           UINT32_C(1072) /* 16 x u32 runtime TSC (idx<<20) (dword 268..283) */
#define NM_NAK_CB0_INLINE_SAMPLER_OFFSET    UINT32_C(1136) /* 32 x u32 inline TSC (idx<<20) (dword 284..315) */
#define NM_NAK_CB0_MAX_INLINE_SAMPLER_SLOTS UINT32_C(32)
#define NM_NAK_CB0_WG_SIZE_OFFSET           UINT32_C(1264) /* vec3<u32> workgroup_size (dword 316..319) */
#define NM_NAK_CB0_IMAGEBLOCK_OFFSET        UINT32_C(1280) /* vec3<u32> [width, height, dyn_shared_base] (dword 320..323) */
#define NM_NAK_CB0_UAV_OFFSET               UINT32_C(1296) /* 128 x 16B writable pitch UAV descriptors (dword 324..835) */
#define NM_NAK_CB0_UAV_EXT_OFFSET           UINT32_C(3344) /* 128 x u32 writable UAV slice_pitch_bytes (dword 836..963) */
#define NM_NAK_CB0_SAMPLE_LOC_OFFSET        UINT32_C(3904) /* NAK sample locations/masks/printf (3904..4095) */
#define NM_NAK_CB0_ROOT_SIZE_BYTES          UINT32_C(4096)
#define NM_NAK_MAX_VARYING_LINKS    UINT32_C(32)

typedef struct NmNakVaryingLink {
    uint32_t location; /* 0..31 -> VARYING_SLOT_VAR0 + location */
    char     tag[64];  /* exact AIR stage_io_tag, e.g. "user(v_color)" */
} NmNakVaryingLink;

typedef struct NmNakCompiler NmNakCompiler;

typedef struct NmNakTargetInfo {
    uint32_t chip_id;
    uint32_t sm;
    uint32_t cls_gpfifo;
    uint32_t cls_eng3d;
    uint32_t cls_compute;
    uint32_t cls_copy;
    uint32_t max_warps_per_mp;
    uint32_t max_smem_per_wg_kb;
    uint32_t qmd_size_b;
    uint32_t sph_size_b; /* 80 for SPH v3 (SM < 73), 128 for SPH v4 (SM >= 73, incl. GA10B SM87 & GB10B) */
} NmNakTargetInfo;

typedef struct NmNakShaderMeta {
    uint32_t chip_id;
    uint32_t sm;
    uint32_t stage; /* NmAirShaderStage */
    uint32_t num_gprs;
    uint32_t num_control_barriers;
    uint32_t max_warps_per_sm;
    uint32_t num_instrs;
    uint32_t num_spills_to_mem;
    uint32_t num_fills_from_mem;
    uint32_t slm_size;
    uint32_t crs_size;
    uint32_t local_size[3];
    uint32_t smem_size;
    uint32_t writes_depth;
    uint32_t early_fragment_tests;
    uint32_t uses_sample_shading;
    uint32_t cb0_root_size;
    uint32_t sass_bytes;
    uint32_t sph_size_b;
    uint32_t sph_hdr[NM_NAK_MAX_SPH_DWORDS];
    uint32_t qmd_size_b;
    uint32_t qmd_template[NM_NAK_MAX_QMD_DWORDS];
    uint8_t  sass_sha256[32];
} NmNakShaderMeta;

typedef struct NmNakCompiledShader {
    uint8_t                *sass_bytes;
    size_t                  sass_byte_count;
    char                   *asm_utf8;
    size_t                  asm_bytes;
    char                   *nir_utf8;
    size_t                  nir_bytes;
    char                   *error_detail_utf8;
    NmNakShaderMeta         meta;
    NmAirBinding           *bindings;
    uint32_t                binding_count;
    NmAirIoSlot            *inputs;
    uint32_t                input_count;
    NmAirIoSlot            *outputs;
    uint32_t                output_count;
    NmAirFuncConstInfo     *func_constants;
    uint32_t                func_constant_count;
    NmAirInlineSamplerInfo *inline_samplers;
    uint32_t                inline_sampler_count;
} NmNakCompiledShader;

NmAirStatus nm_nak_target_info(uint32_t chip_id, NmNakTargetInfo *out_info);
NmAirStatus nm_nak_compiler_create(uint32_t chip_id, NmNakCompiler **out_compiler);
void        nm_nak_compiler_destroy(NmNakCompiler *compiler);
const char *nm_nak_compiler_revision(void);

NmAirStatus nm_nak_metallib_list_functions(const uint8_t *metallib_bytes,
                                           size_t metallib_size,
                                           int verify_sha256,
                                           NmAirFunctionDesc **out_funcs,
                                           uint32_t *out_count);
void        nm_nak_metallib_free_functions(NmAirFunctionDesc *funcs);

NmAirStatus nm_nak_metallib_list_function_constants(const uint8_t *metallib_bytes,
                                                    size_t metallib_size,
                                                    const char *function_name,
                                                    NmAirFuncConstInfo **out_fcs,
                                                    uint32_t *out_count);
void        nm_nak_metallib_free_function_constants(NmAirFuncConstInfo *fcs);

NmAirStatus nm_nak_metallib_inspect_argument_buffer(const uint8_t *metallib_bytes,
                                                    size_t metallib_size,
                                                    const char *function_name,
                                                    uint32_t buffer_index,
                                                    const NmAirFuncConstValue *func_constants,
                                                    uint32_t func_constant_count,
                                                    NmAirInspectedArgBuf *out_argbuf);
void        nm_nak_free_inspected_argument_buffer(NmAirInspectedArgBuf *argbuf);

/* Thread-safe for concurrent calls sharing a single live NmNakCompiler* (matching Mesa NAK's
 * immutable nak_compiler contract: each compile owns independent bitcode/NIR/NAK state while
 * glsl_type singleton tables and fc_cache are mutex-guarded).
 * Callers must keep `compiler` alive until all in-flight compile calls have returned. */
NmAirStatus nm_nak_compile(NmNakCompiler *compiler,
                           const NmAirCompileRequest *req,
                           NmNakCompiledShader *out_shader);

NmAirStatus nm_nak_compile_linked(NmNakCompiler *compiler,
                                  const NmAirCompileRequest *req,
                                  const NmNakVaryingLink *vs_out_varyings,
                                  uint32_t vs_out_varying_count,
                                  NmNakCompiledShader *out_shader);

/* Deep-copy an NmNakCompiledShader (SASS binary, optional asm/NIR/error text, and reflection
 * tables) so coalesced concurrent callers own independent buffers freed via nm_nak_shader_free(). */
NmAirStatus nm_nak_shader_clone(const NmNakCompiledShader *src,
                                NmNakCompiledShader *dst);

void        nm_nak_shader_free(NmNakCompiledShader *shader);

/* Atomic Format-v3 `.nmnak` binary pipeline cache (`<cache_dir>/<h01>/<h23>/<hex>.nmnak`). */
NmAirStatus      nm_nak_cache_compute_key(uint32_t chip_id,
                                          const NmAirCompileRequest *req,
                                          NmAirCacheKey *out_key);

NmAirStatus      nm_nak_cache_compute_key_linked(uint32_t chip_id,
                                                 const NmAirCompileRequest *req,
                                                 const NmNakVaryingLink *vs_out_varyings,
                                                 uint32_t vs_out_varying_count,
                                                 NmAirCacheKey *out_key);

NmAirCacheStatus nm_nak_cache_load(const char *cache_dir,
                                   uint32_t chip_id,
                                   const NmAirCacheKey *key,
                                   NmNakCompiledShader *out_shader);

NmAirCacheStatus nm_nak_cache_store(const char *cache_dir,
                                    const NmAirCacheKey *key,
                                    const NmNakCompiledShader *shader);

NmAirStatus      nm_nak_compile_cached(NmNakCompiler *compiler,
                                       const char *cache_dir,
                                       const NmAirCompileRequest *req,
                                       NmNakCompiledShader *out_shader,
                                       int *out_cache_hit);

NmAirStatus      nm_nak_compile_cached_linked(NmNakCompiler *compiler,
                                              const char *cache_dir,
                                              const NmAirCompileRequest *req,
                                              const NmNakVaryingLink *vs_out_varyings,
                                              uint32_t vs_out_varying_count,
                                              NmNakCompiledShader *out_shader,
                                              int *out_cache_hit);

/* Same as nm_nak_compile_cached_linked(), reusing a caller-precomputed key to avoid hashing twice. */
NmAirStatus      nm_nak_compile_cached_linked_with_key(NmNakCompiler *compiler,
                                                       const char *cache_dir,
                                                       const NmAirCompileRequest *req,
                                                       const NmNakVaryingLink *vs_out_varyings,
                                                       uint32_t vs_out_varying_count,
                                                       const NmAirCacheKey *precomputed_key,
                                                       NmNakCompiledShader *out_shader,
                                                       int *out_cache_hit);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_NAK_PIPELINE_CABI_H */
