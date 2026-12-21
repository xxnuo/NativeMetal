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

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_NVIDIA_METAL_FFI_H */
