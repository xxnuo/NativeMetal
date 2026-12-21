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
#define NM_NAK_CB0_MAX_BUF_SLOTS    UINT32_C(32)
#define NM_NAK_CB0_NUM_WG_OFFSET    UINT32_C(512) /* vec3<u32> num_workgroups */
#define NM_NAK_CB0_ROOT_SIZE_BYTES  UINT32_C(1024)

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

NmAirStatus nm_nak_compile(NmNakCompiler *compiler,
                           const NmAirCompileRequest *req,
                           NmNakCompiledShader *out_shader);

void        nm_nak_shader_free(NmNakCompiledShader *shader);

/* Atomic Format-v3 `.nmnak` binary pipeline cache (`<cache_dir>/<h01>/<h23>/<hex>.nmnak`). */
NmAirStatus      nm_nak_cache_compute_key(uint32_t chip_id,
                                          const NmAirCompileRequest *req,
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

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_NAK_PIPELINE_CABI_H */
