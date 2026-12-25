/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* C ABI between NativeNvidiaMetal.mm (arm64e ObjC++) and Rust native-nvidia-metal-ffi. */
#ifndef NATIVE_NVIDIA_METAL_FFI_H
#define NATIVE_NVIDIA_METAL_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NnvDeviceHandle NnvDeviceHandle;

typedef struct NnvCaps {
    uint32_t abi_version;
    uint32_t chip_id;
    uint32_t sm_version;
    uint32_t io_coherent;
    uint32_t class_gpfifo;
    uint32_t class_3d;
    uint32_t class_compute;
    uint32_t class_copy;
    uint32_t qmd_size_bytes;
    uint32_t sph_size_bytes;
    uint32_t num_gpc;
    uint32_t num_tpc_per_gpc;
    uint32_t page_table_levels;
    uint32_t big_page_size;
    uint64_t va_range_start;
    uint64_t va_range_end;
} NnvCaps;

typedef struct NnvMappedBo {
    uint32_t bo_handle;
    uint32_t reserved;
    uint64_t gpu_va;
    uint64_t bytes;
} NnvMappedBo;

typedef struct NnvChannel {
    uint32_t channel_handle;
    uint32_t hw_channel_id;
    uint32_t fence_slot;
    uint32_t reserved;
    uint64_t gpfifo_gpu_va;
    uint64_t userd_gpu_va;
} NnvChannel;

typedef struct NnvGpfifoEntry {
    uint32_t entry0;
    uint32_t entry1;
} NnvGpfifoEntry;

typedef struct NnvIosurfaceDesc {
    uint32_t surface_id;
    uint32_t width;
    uint32_t height;
    uint32_t bytes_per_row;
    uint32_t pixel_format;
    uint32_t reserved;
    uint64_t alloc_size;
} NnvIosurfaceDesc;

typedef struct NnvGopTransfer {
    uint64_t sequence;
    uint64_t bytes;
} NnvGopTransfer;

uint32_t nnv_ffi_abi_version(void);
NnvDeviceHandle *nnv_ffi_open(uint32_t accel_connect, uint32_t gop_connect, NnvCaps *out_caps);
void nnv_ffi_close(NnvDeviceHandle *dev);

int32_t nnv_ffi_alloc_bo(
    NnvDeviceHandle *dev,
    uint64_t size_bytes,
    uint32_t mem_flags,
    uint32_t align_bytes,
    uint32_t *out_handle,
    uint64_t *out_bytes,
    uint64_t *out_phys_hint);
int32_t nnv_ffi_free_bo(NnvDeviceHandle *dev, uint32_t bo_handle);
int32_t nnv_ffi_map_bo(
    NnvDeviceHandle *dev,
    uint32_t bo_handle,
    uint32_t page_size_bytes,
    uint64_t offset_bytes,
    uint64_t length_bytes,
    uint32_t map_flags,
    NnvMappedBo *out_mapped);
int32_t nnv_ffi_unmap_bo(NnvDeviceHandle *dev, uint64_t gpu_va, uint64_t length_bytes);
int32_t nnv_ffi_import_iosurface(
    NnvDeviceHandle *dev,
    const NnvIosurfaceDesc *desc,
    NnvMappedBo *out_mapped);

int32_t nnv_ffi_create_channel(
    NnvDeviceHandle *dev,
    uint32_t engine_class,
    uint32_t gpfifo_entries,
    uint32_t fence_slot,
    NnvChannel *out_ch);
int32_t nnv_ffi_destroy_channel(NnvDeviceHandle *dev, uint32_t channel_handle);
int32_t nnv_ffi_submit_gpfifo(
    NnvDeviceHandle *dev,
    uint32_t channel_handle,
    const NnvGpfifoEntry *entries,
    uint32_t entry_count,
    uint64_t fence_value,
    uint32_t *out_gp_put);
int32_t nnv_ffi_wait_fence(
    NnvDeviceHandle *dev,
    uint32_t fence_slot,
    uint64_t target_value,
    uint32_t timeout_ms,
    uint64_t *out_completed);
#define NNV_PRIO_LOW          0U
#define NNV_PRIO_MEDIUM       1U
#define NNV_PRIO_HIGH         2U
#define NNV_PRIO_ALL_CHANNELS 0xFFFFFFFFU

int32_t nnv_ffi_wait_sem(
    NnvDeviceHandle *dev,
    uint32_t bo_handle,
    uint64_t offset,
    uint64_t target,
    uint64_t timeout_ns);
int32_t nnv_ffi_set_priority(
    NnvDeviceHandle *dev,
    uint32_t channel_id,
    uint32_t priority,
    uint32_t timeslice_us,
    uint32_t *out_applied_priority,
    uint32_t *out_applied_timeslice_us);

int32_t nnv_ffi_encode_ce_copy_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint64_t src_va,
    uint64_t dst_va,
    uint32_t len_bytes,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_ce_fill_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint64_t dst_va,
    uint32_t len_bytes,
    uint32_t pattern,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
void nnv_ffi_encode_gpfifo_entry(
    uint64_t pb_gpu_va,
    uint32_t word_count,
    int32_t no_prefetch,
    NnvGpfifoEntry *out_entry);

#define NNV_SYNC_FLAG_FOR_GPU  1U
#define NNV_SYNC_FLAG_FOR_CPU  2U
#define NNV_SYNC_FLAG_CPU_ONLY 4U

int32_t nnv_ffi_map_bo_cpu(
    NnvDeviceHandle *dev,
    uint32_t bo_handle,
    uint64_t *out_cpu_addr,
    uint64_t *out_size);
int32_t nnv_ffi_unmap_bo_cpu(
    NnvDeviceHandle *dev,
    uint32_t bo_handle,
    uint64_t cpu_addr);
int32_t nnv_ffi_import_user_range(
    NnvDeviceHandle *dev,
    uint64_t user_addr,
    uint64_t size_bytes,
    uint32_t mem_flags,
    uint32_t page_size_bytes,
    NnvMappedBo *out_mapped);
int32_t nnv_ffi_sync_bo(
    NnvDeviceHandle *dev,
    uint32_t bo_handle,
    uint32_t sync_flags,
    uint64_t offset_bytes,
    uint64_t length_bytes);
void nnv_ffi_debug_log(NnvDeviceHandle *dev, const char *msg);

int32_t nnv_ffi_encode_3d_init(
    uint32_t *out_words,
    size_t max_words,
    uint32_t class_3d,
    uint32_t spa_major,
    uint32_t spa_minor,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_3d_clear_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint32_t class_3d,
    uint64_t rt_va,
    uint32_t pitch_bytes,
    uint32_t width,
    uint32_t height,
    uint32_t hw_fmt,
    float r,
    float g,
    float b,
    float a,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_3d_draw_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint32_t class_3d,
    uint64_t rt_va,
    uint32_t pitch_bytes,
    uint32_t width,
    uint32_t height,
    uint32_t hw_fmt,
    uint64_t vs_sph_va,
    uint32_t vs_gprs,
    uint64_t vs_cb0_va,
    uint32_t vs_cb0_size,
    uint64_t fs_sph_va,
    uint32_t fs_gprs,
    uint64_t fs_cb0_va,
    uint32_t fs_cb0_size,
    uint64_t vb_va,
    uint32_t vb_stride,
    uint64_t vb_size,
    uint32_t topology,
    uint32_t first_vertex,
    uint32_t vertex_count,
    int32_t do_clear,
    float clear_r,
    float clear_g,
    float clear_b,
    float clear_a,
    int32_t blend_enable,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
typedef struct NnvVertexStreamDesc {
    uint64_t va;
    uint64_t size_bytes;
    uint32_t stride;
    uint32_t divisor;
} NnvVertexStreamDesc;

typedef struct NnvVertexAttribDesc {
    uint32_t location;
    uint32_t packed_format;
} NnvVertexAttribDesc;

typedef struct NnvColorTargetDesc {
    uint64_t va;
    uint32_t pitch_bytes;
    uint32_t width;
    uint32_t height;
    uint32_t hw_fmt;
    uint32_t write_mask;
    int32_t do_clear;
    float clear_rgba[4];
    int32_t blend_enable;
    uint32_t blend_color_op;
    uint32_t blend_src_rgb;
    uint32_t blend_dst_rgb;
    uint32_t blend_alpha_op;
    uint32_t blend_src_a;
    uint32_t blend_dst_a;
    uint32_t is_blocklinear;
    uint32_t gob_h_log2;
    uint32_t gob_d_log2;
    uint32_t is_3d;
    uint32_t width_el;
    uint32_t height_aligned;
    uint32_t array_pitch_dwords;
    uint32_t layer_index;
} NnvColorTargetDesc;

typedef struct NnvStencilFaceDesc {
    uint32_t compare_func;
    uint32_t fail_op;
    uint32_t depth_fail_op;
    uint32_t depth_pass_op;
    uint32_t read_mask;
    uint32_t write_mask;
} NnvStencilFaceDesc;

typedef struct NnvDepthStencilDesc {
    uint32_t depth_test_enable;
    uint32_t depth_write_enable;
    uint32_t depth_compare_func;
    uint32_t stencil_test_enable;
    uint32_t two_sided_stencil;
    uint32_t stencil_ref_front;
    uint32_t stencil_ref_back;
    uint32_t depth_clip_mode;
    float depth_bias;
    float depth_bias_slope_scale;
    float depth_bias_clamp;
    uint32_t reserved;
    NnvStencilFaceDesc front_stencil;
    NnvStencilFaceDesc back_stencil;
} NnvDepthStencilDesc;

typedef struct NnvZtTargetDesc {
    uint64_t va;
    uint32_t width_el;
    uint32_t height;
    uint32_t hw_zt_fmt;
    uint32_t gob_h_log2;
    uint32_t array_pitch_dwords;
    uint32_t layer_index;
    int32_t do_clear_depth;
    int32_t do_clear_stencil;
    float clear_depth;
    uint32_t clear_stencil;
} NnvZtTargetDesc;

typedef struct NnvDraw3dParams {
    uint32_t class_3d;
    uint32_t hw_fmt;
    uint64_t rt_va;
    uint32_t pitch_bytes;
    uint32_t width;
    uint32_t height;
    uint32_t color_write_mask;
    float vp_x;
    float vp_y;
    float vp_w;
    float vp_h;
    float vp_znear;
    float vp_zfar;
    uint32_t sc_x;
    uint32_t sc_y;
    uint32_t sc_w;
    uint32_t sc_h;
    int32_t do_clear;
    float clear_rgba[4];
    int32_t blend_enable;
    uint32_t blend_color_op;
    uint32_t blend_src_rgb;
    uint32_t blend_dst_rgb;
    uint32_t blend_alpha_op;
    uint32_t blend_src_a;
    uint32_t blend_dst_a;
    uint64_t vs_sph_va;
    uint32_t vs_gprs;
    uint32_t vs_cb0_size;
    uint64_t vs_cb0_va;
    uint64_t fs_sph_va;
    uint32_t fs_gprs;
    uint32_t fs_cb0_size;
    uint64_t fs_cb0_va;
    uint32_t stream_count;
    uint32_t attrib_count;
    NnvVertexStreamDesc streams[32];
    NnvVertexAttribDesc attribs[16];
    uint32_t topology;
    int32_t is_indexed;
    uint64_t ib_va;
    uint32_t ib_size;
    uint32_t index_format;
    uint32_t first_elem;
    uint32_t elem_count;
    uint64_t sem_va;
    uint64_t sem_value;
    uint64_t zero_va;
    uint32_t vs_code_bytes;
    uint32_t fs_code_bytes;
    uint64_t slm_va;
    uint32_t slm_total_bytes;
    uint32_t slm_bytes_per_warp;
    uint32_t instance_count;
    int32_t base_vertex;
    uint32_t base_instance;
    uint32_t rt_count;
    uint32_t cull_mode;
    uint32_t front_face_ccw;
    uint32_t reserved_mrt;
    float blend_const[4];
    NnvColorTargetDesc rts[8];
    uint64_t tic_pool_va;
    uint64_t tsc_pool_va;
    uint32_t tic_max_index;
    uint32_t tsc_max_index;
    NnvDepthStencilDesc ds;
    NnvZtTargetDesc zt;
} NnvDraw3dParams;

typedef struct NnvCachedColorTarget {
    uint64_t va;
    uint32_t pitch_bytes;
    uint32_t width_el;
    uint32_t height;
    uint32_t height_aligned;
    uint32_t depth;
    uint32_t hw_fmt;
    uint32_t is_blocklinear;
    uint32_t is_3d;
    uint32_t gob_h_log2;
    uint32_t gob_d_log2;
    uint32_t array_pitch_dwords;
    uint32_t layer_index;
    uint32_t blend_eq[6];
    uint32_t write_mask;
    uint32_t flags;
} NnvCachedColorTarget;

typedef struct NnvCachedZtTarget {
    uint64_t va;
    uint32_t width_el;
    uint32_t height;
    uint32_t hw_zt_fmt;
    uint32_t gob_h_log2;
    uint32_t array_pitch_dwords;
    uint32_t layer_index;
} NnvCachedZtTarget;

typedef struct NnvCachedDepthStencil {
    uint32_t depth_test_enable;
    uint32_t depth_write_enable;
    uint32_t depth_compare_func;
    uint32_t stencil_test_enable;
    uint32_t two_sided_stencil;
    uint32_t stencil_ref_front;
    uint32_t stencil_ref_back;
    uint32_t valid;
    NnvStencilFaceDesc front_stencil;
    NnvStencilFaceDesc back_stencil;
} NnvCachedDepthStencil;

typedef struct NnvGrStateCache {
    uint32_t initialized;
    uint32_t class_3d;
    uint64_t tic_pool_va;
    uint64_t tsc_pool_va;
    uint32_t tic_max_index;
    uint32_t tsc_max_index;
    uint64_t tic_gen;
    uint64_t tsc_gen;
    uint64_t slm_va;
    uint64_t slm_total_bytes;
    uint32_t slm_bytes_per_warp;
    uint32_t reserved0;
    uint64_t zero_va;
    uint64_t vs_sph_va;
    uint32_t vs_gprs;
    uint32_t vs_code_bytes;
    uint64_t fs_sph_va;
    uint32_t fs_gprs;
    uint32_t fs_code_bytes;
    uint32_t blend_const[4];
    uint32_t blend_const_valid;
    uint32_t cull_mode;
    uint32_t front_face_ccw;
    uint32_t cull_valid;
    uint32_t depth_clip_mode;
    uint32_t depth_clip_valid;
    uint32_t depth_bias[3];
    uint32_t depth_bias_valid;
    uint32_t compute_since_3d;
    uint32_t reserved1;
    uint32_t active_rt_count;
    uint32_t ct_select;
    uint32_t ct_select_valid;
    uint32_t zt_select;
    uint32_t zt_select_valid;
    uint32_t zt_valid;
    uint32_t blend_per_target;
    uint32_t blend_per_target_valid;
    uint32_t single_ct_write_disabled;
    uint32_t surface_clip_valid;
    uint32_t surface_clip_w;
    uint32_t surface_clip_h;
    uint32_t viewport[6];
    uint32_t viewport_valid;
    uint32_t scissor_valid;
    uint32_t scissor[4];
    uint32_t stream_active_mask;
    uint32_t attrib_active_mask;
    uint32_t attribs[16];
    NnvCachedColorTarget rts[8];
    NnvCachedZtTarget zt;
    NnvCachedDepthStencil ds;
    NnvVertexStreamDesc streams[32];
    uint32_t compute_initialized;
    uint32_t class_compute;
    uint64_t compute_tic_pool_va;
    uint64_t compute_tsc_pool_va;
    uint32_t compute_tic_max_index;
    uint32_t compute_tsc_max_index;
    uint64_t compute_tic_gen;
    uint64_t compute_tsc_gen;
    uint64_t compute_slm_va;
    uint32_t compute_slm_bytes_per_tpc;
    uint32_t threed_since_compute;
} NnvGrStateCache;

int32_t nnv_ffi_encode_3d_draw_ex_stateful(
    uint32_t *out_words,
    size_t max_words,
    const NnvDraw3dParams *params,
    NnvGrStateCache *state_cache,
    uint64_t tic_gen,
    uint64_t tsc_gen,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_3d_draw_ex_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    const NnvDraw3dParams *params,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_gr_sem64_notify(
    uint32_t class_3d,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_words,
    uint32_t cap,
    uint32_t *out_count);
int32_t nnv_ffi_encode_gpfifo_sem_acq_geq_64(
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_words,
    uint32_t cap,
    uint32_t *out_count);
int32_t nnv_ffi_encode_ce_fill_2d_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint32_t class_copy,
    uint64_t dst_va,
    uint32_t dst_pitch,
    uint32_t width_pixels,
    uint32_t height_rows,
    uint32_t bytes_per_pixel,
    uint32_t const_a,
    uint32_t const_b,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_ce_copy_2d_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint32_t class_copy,
    uint64_t src_va,
    uint32_t src_pitch,
    uint64_t dst_va,
    uint32_t dst_pitch,
    uint32_t row_bytes,
    uint32_t rows,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_ce_copy_bl_pitch_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint32_t class_copy,
    uint64_t src_va,
    uint32_t src_pitch,
    int32_t src_is_bl,
    uint32_t src_height,
    uint64_t dst_va,
    uint32_t dst_pitch,
    int32_t dst_is_bl,
    uint32_t dst_height,
    uint32_t row_bytes,
    uint32_t rows,
    uint32_t gob_h_log2,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
typedef struct NnvCeBlCopyDesc {
    uint64_t src_va;
    uint32_t src_pitch;
    int32_t src_is_bl;
    uint32_t src_height;
    uint32_t _pad0;
    uint64_t dst_va;
    uint32_t dst_pitch;
    int32_t dst_is_bl;
    uint32_t dst_height;
    uint32_t row_bytes;
    uint32_t rows;
    uint32_t gob_h_log2;
    uint32_t dst_gob_h_log2_plus1;
    uint32_t src_origin_x_bytes;
    uint32_t src_origin_y;
    uint32_t dst_origin_x_bytes;
    uint32_t dst_origin_y;
} NnvCeBlCopyDesc;

int32_t nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint32_t class_copy,
    const NnvCeBlCopyDesc *descs,
    uint32_t count,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_3d_pass_barrier(
    uint32_t *out_words,
    size_t max_words,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_ce_obj_copy_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint32_t class_copy,
    uint64_t src_va,
    uint64_t dst_va,
    uint32_t len_bytes,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_ce_obj_fill_and_sem64(
    uint32_t *out_words,
    size_t max_words,
    uint32_t class_copy,
    uint64_t dst_va,
    uint32_t len_bytes,
    uint32_t pattern,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_word_count);
int32_t nnv_ffi_patch_and_encode_compute_qmd3_stateful(
    uint32_t *qmd_words_inout,
    uint64_t prog_va,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint64_t cb0_va,
    uint32_t cb0_size_bytes,
    uint64_t qmd_va,
    uint32_t class_compute,
    uint32_t class_3d,
    uint64_t slm_va,
    uint64_t slm_total_bytes,
    uint32_t slm_bytes_per_warp,
    uint32_t slm_bytes_per_tpc,
    uint64_t tic_pool_va,
    uint32_t tic_max_index,
    uint64_t tsc_pool_va,
    uint32_t tsc_max_index,
    uint64_t sem_va,
    uint64_t sem_value,
    NnvGrStateCache *state_cache,
    uint64_t tic_gen,
    uint64_t tsc_gen,
    uint32_t *out_words,
    size_t max_words,
    uint32_t *out_word_count);
int32_t nnv_ffi_patch_and_encode_compute_qmd3_ex(
    uint32_t *qmd_words_inout,
    uint64_t prog_va,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint64_t cb0_va,
    uint32_t cb0_size_bytes,
    uint64_t qmd_va,
    uint32_t class_compute,
    uint32_t class_3d,
    uint64_t slm_va,
    uint64_t slm_total_bytes,
    uint32_t slm_bytes_per_warp,
    uint32_t slm_bytes_per_tpc,
    uint64_t tic_pool_va,
    uint32_t tic_max_index,
    uint64_t tsc_pool_va,
    uint32_t tsc_max_index,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_words,
    size_t max_words,
    uint32_t *out_word_count);
int32_t nnv_ffi_encode_compute_barrier(
    uint32_t *out_words,
    size_t max_words,
    uint32_t *out_word_count);
int32_t nnv_ffi_patch_and_encode_compute_qmd3(
    uint32_t *qmd_words_inout,
    uint64_t prog_va,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint64_t cb0_va,
    uint32_t cb0_size_bytes,
    uint64_t qmd_va,
    uint32_t class_compute,
    uint64_t slm_va,
    uint32_t slm_bytes_per_tpc,
    uint64_t tic_pool_va,
    uint32_t tic_max_index,
    uint64_t tsc_pool_va,
    uint32_t tsc_max_index,
    uint64_t sem_va,
    uint64_t sem_value,
    uint32_t *out_words,
    size_t max_words,
    uint32_t *out_word_count);

#define NNV_TEX_KIND_1D_BUFFER   0U
#define NNV_TEX_KIND_2D_PITCH    1U
#define NNV_TEX_KIND_BLOCKLINEAR 2U

#define NNV_NV_TEX_TYPE_ONE_D          0U
#define NNV_NV_TEX_TYPE_TWO_D          1U
#define NNV_NV_TEX_TYPE_THREE_D        2U
#define NNV_NV_TEX_TYPE_CUBEMAP        3U
#define NNV_NV_TEX_TYPE_ONE_D_ARRAY    4U
#define NNV_NV_TEX_TYPE_TWO_D_ARRAY    5U
#define NNV_NV_TEX_TYPE_ONE_D_BUFFER   6U
#define NNV_NV_TEX_TYPE_TWO_D_NO_MIP   7U
#define NNV_NV_TEX_TYPE_CUBEMAP_ARRAY  8U

#define NNV_MEM_FLAG_PTE_KIND_SHIFT 8U
#define NNV_MEM_FLAG_PTE_KIND(k)    (((uint32_t)(k) & 0xFFU) << NNV_MEM_FLAG_PTE_KIND_SHIFT)
#define NNV_PTE_KIND_GENERIC_MEMORY 0x06U

typedef struct NnvTscParams {
    uint32_t addr_u;
    uint32_t addr_v;
    uint32_t addr_w;
    uint32_t min_filter;
    uint32_t mag_filter;
    uint32_t mip_filter;
    uint32_t max_anisotropy;
    uint32_t normalized_coords;
    uint32_t compare_enable;
    uint32_t compare_func;
    uint32_t border_color;
    uint32_t reserved;
    float    lod_min_clamp;
    float    lod_max_clamp;
} NnvTscParams;

typedef struct NnvTicParams {
    uint32_t class_3d;
    uint32_t mtl_pixel_format;
    uint32_t tex_kind;
    uint32_t nv_tex_type;
    uint64_t gpu_va;
    uint32_t pitch_bytes;
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_layers;
    uint32_t base_mip;
    uint32_t num_mips;
    uint32_t total_image_mips;
    uint32_t swizzle12;
    uint32_t sample_count;
    uint32_t gob_h_log2;
    uint32_t gob_d_log2;
} NnvTicParams;

int32_t nnv_ffi_encode_tsc(const NnvTscParams *params, uint32_t *out_words8);
int32_t nnv_ffi_encode_null_tic(uint32_t class_3d, uint64_t zero_page_va, uint32_t *out_words8);
int32_t nnv_ffi_encode_tic(const NnvTicParams *params, uint32_t *out_words8);
uint32_t nnv_ffi_choose_gob_h_log2(uint32_t height_rows, uint32_t max_log2);
uint64_t nnv_ffi_bl_mip_level_layout(
    uint32_t width_bytes,
    uint32_t height_rows,
    uint32_t depth_slices,
    uint32_t base_gob_h_log2,
    uint32_t base_gob_d_log2,
    uint32_t *out_mip_gob_h_log2,
    uint32_t *out_mip_gob_d_log2,
    uint32_t *out_w_gobs,
    uint32_t *out_h_gobs_aligned);
uint64_t nnv_ffi_gob_level_size_bytes(uint32_t width_bytes, uint32_t height_rows, uint32_t depth_slices);
int32_t nnv_ffi_pack_gob_turing_2d(
    const uint8_t *src_linear,
    uint32_t src_row_pitch,
    uint32_t width_bytes,
    uint32_t height_rows,
    uint8_t *dst_gob,
    size_t dst_bytes);

int32_t nnv_ffi_present_bgra8(
    NnvDeviceHandle *dev,
    uint64_t src_addr,
    uint32_t width,
    uint32_t height,
    uint32_t stride,
    NnvGopTransfer *out_xfer);
int32_t nnv_ffi_present_rgba16f(
    NnvDeviceHandle *dev,
    const uint8_t *rgba16f_ptr,
    size_t rgba16f_len,
    uint64_t src_addr,
    uint32_t width,
    uint32_t height,
    uint32_t stride_bytes,
    NnvGopTransfer *out_xfer);

typedef struct NnvGopCePresenter NnvGopCePresenter;
NnvGopCePresenter *nnv_ffi_try_start_gop_ce_presenter(
    uint32_t accel_connect,
    uint32_t gop_connect,
    uint32_t fence_slot);
void nnv_ffi_stop_gop_ce_presenter(NnvGopCePresenter *presenter);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_NVIDIA_METAL_FFI_H */
