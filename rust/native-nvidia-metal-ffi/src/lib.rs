// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Thin C FFI staticlib bridging `NativeNvidiaMetal.mm` (`arm64e`) to
//! `backend-xnu-nvidia` (`NativeNvidiaABI` v1 + `NativeGOPWire` v1) and `pushbuf-nvidia`.

#[cfg(any(target_os = "macos", target_os = "ios"))]
use core::slice;
use std::panic::{catch_unwind, AssertUnwindSafe};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use std::time::Duration;

use backend_xnu_nvidia::abi::{
    NativeNvidiaCaps, NativeNvidiaGpfifoEntry, NATIVE_NV_ABI_VERSION, NNV_ERR_INVALID_ARG,
    NNV_ERR_UNSUPPORTED, NNV_OK,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use backend_xnu_nvidia::abi::{NNV_ERR_HW_FAULT, NNV_ERR_TIMEOUT};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use backend_xnu_nvidia::transport::iokit::IoKitNvidiaTransport;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use backend_xnu_nvidia::transport::IosurfaceImportDesc;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use backend_xnu_nvidia::{NvidiaXnuDevice, XnuNvidiaError};
use pushbuf_nvidia::{ce, encode_gpfifo_entry, PushBuf};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NnvMappedBo {
    pub bo_handle: u32,
    pub reserved: u32,
    pub gpu_va: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NnvChannel {
    pub channel_handle: u32,
    pub hw_channel_id: u32,
    pub fence_slot: u32,
    pub reserved: u32,
    pub gpfifo_gpu_va: u64,
    pub userd_gpu_va: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NnvIosurfaceDesc {
    pub surface_id: u32,
    pub width: u32,
    pub height: u32,
    pub bytes_per_row: u32,
    pub pixel_format: u32,
    pub reserved: u32,
    pub alloc_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NnvGopTransfer {
    pub sequence: u64,
    pub bytes: u64,
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub struct NnvDeviceHandle {
    dev: NvidiaXnuDevice<IoKitNvidiaTransport>,
    bgra_scratch: Vec<u8>,
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub struct NnvDeviceHandle {
    _unused: u8,
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn map_err(err: XnuNvidiaError) -> i32 {
    match err {
        XnuNvidiaError::AbiStatus(s) => s,
        XnuNvidiaError::IoKit(_) => NNV_ERR_HW_FAULT,
        XnuNvidiaError::ShortReply { .. } => NNV_ERR_HW_FAULT,
        XnuNvidiaError::InvalidArgument(_) => NNV_ERR_INVALID_ARG,
        XnuNvidiaError::Unsupported(_) => NNV_ERR_UNSUPPORTED,
        XnuNvidiaError::Timeout => NNV_ERR_TIMEOUT,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_abi_version() -> u32 {
    NATIVE_NV_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_open(
    accel_connect: u32,
    gop_connect: u32,
    out_caps: *mut NativeNvidiaCaps,
) -> *mut NnvDeviceHandle {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            if accel_connect == 0 {
                return core::ptr::null_mut();
            }
            let transport = IoKitNvidiaTransport::new(accel_connect, gop_connect);
            let dev = match NvidiaXnuDevice::open(transport) {
                Ok(d) => d,
                Err(_) => return core::ptr::null_mut(),
            };
            if !out_caps.is_null() {
                unsafe {
                    out_caps.write(*dev.caps());
                }
            }
            Box::into_raw(Box::new(NnvDeviceHandle {
                dev,
                bgra_scratch: Vec::new(),
            }))
        }))
        .unwrap_or(core::ptr::null_mut())
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (accel_connect, gop_connect, out_caps);
        core::ptr::null_mut()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_close(dev: *mut NnvDeviceHandle) {
    if !dev.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(dev));
        }));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_alloc_bo(
    dev: *mut NnvDeviceHandle,
    size_bytes: u64,
    mem_flags: u32,
    align_bytes: u32,
    out_handle: *mut u32,
    out_bytes: *mut u64,
    out_phys_hint: *mut u64,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            match h.dev.alloc_bo(size_bytes, mem_flags, align_bytes) {
                Ok(resp) => {
                    unsafe {
                        if !out_handle.is_null() {
                            out_handle.write(resp.bo_handle);
                        }
                        if !out_bytes.is_null() {
                            out_bytes.write(resp.allocated_bytes);
                        }
                        if !out_phys_hint.is_null() {
                            out_phys_hint.write(resp.phys_addr_hint);
                        }
                    }
                    NNV_OK
                }
                Err(e) => map_err(e),
            }
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, size_bytes, mem_flags, align_bytes, out_handle, out_bytes, out_phys_hint);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_free_bo(dev: *mut NnvDeviceHandle, bo_handle: u32) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            h.dev.free_bo(bo_handle).map(|_| NNV_OK).unwrap_or_else(map_err)
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, bo_handle);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_map_bo(
    dev: *mut NnvDeviceHandle,
    bo_handle: u32,
    page_size_bytes: u32,
    offset_bytes: u64,
    length_bytes: u64,
    map_flags: u32,
    out_mapped: *mut NnvMappedBo,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let (Some(h), Some(out)) = (unsafe { dev.as_mut() }, unsafe { out_mapped.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            match h.dev.map_bo(bo_handle, page_size_bytes, offset_bytes, length_bytes, map_flags) {
                Ok(m) => {
                    *out = NnvMappedBo {
                        bo_handle: m.handle,
                        reserved: 0,
                        gpu_va: m.gpu_va,
                        bytes: m.bytes,
                    };
                    NNV_OK
                }
                Err(e) => map_err(e),
            }
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, bo_handle, page_size_bytes, offset_bytes, length_bytes, map_flags, out_mapped);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_unmap_bo(dev: *mut NnvDeviceHandle, gpu_va: u64, length_bytes: u64) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            h.dev.unmap_bo(gpu_va, length_bytes).map(|_| NNV_OK).unwrap_or_else(map_err)
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, gpu_va, length_bytes);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_import_iosurface(
    dev: *mut NnvDeviceHandle,
    desc: *const NnvIosurfaceDesc,
    out_mapped: *mut NnvMappedBo,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let (Some(h), Some(d), Some(out)) = (
                unsafe { dev.as_mut() },
                unsafe { desc.as_ref() },
                unsafe { out_mapped.as_mut() },
            ) else {
                return NNV_ERR_INVALID_ARG;
            };
            let imp = IosurfaceImportDesc {
                surface_id: d.surface_id,
                width: d.width,
                height: d.height,
                bytes_per_row: d.bytes_per_row,
                pixel_format: d.pixel_format,
                alloc_size: d.alloc_size,
            };
            match h.dev.import_and_map_iosurface(&imp) {
                Ok(m) => {
                    *out = NnvMappedBo {
                        bo_handle: m.handle,
                        reserved: 0,
                        gpu_va: m.gpu_va,
                        bytes: m.bytes,
                    };
                    NNV_OK
                }
                Err(e) => map_err(e),
            }
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, desc, out_mapped);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_create_channel(
    dev: *mut NnvDeviceHandle,
    engine_class: u32,
    gpfifo_entries: u32,
    fence_slot: u32,
    out_ch: *mut NnvChannel,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let (Some(h), Some(out)) = (unsafe { dev.as_mut() }, unsafe { out_ch.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            match h.dev.create_channel(engine_class, gpfifo_entries, fence_slot) {
                Ok(ch) => {
                    *out = NnvChannel {
                        channel_handle: ch.handle,
                        hw_channel_id: ch.hw_channel_id,
                        fence_slot: ch.fence_slot,
                        reserved: 0,
                        gpfifo_gpu_va: ch.gpfifo_gpu_va,
                        userd_gpu_va: ch.userd_gpu_va,
                    };
                    NNV_OK
                }
                Err(e) => map_err(e),
            }
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, engine_class, gpfifo_entries, fence_slot, out_ch);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_destroy_channel(dev: *mut NnvDeviceHandle, channel_handle: u32) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            h.dev.destroy_channel(channel_handle).map(|_| NNV_OK).unwrap_or_else(map_err)
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, channel_handle);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_submit_gpfifo(
    dev: *mut NnvDeviceHandle,
    channel_handle: u32,
    entries: *const NativeNvidiaGpfifoEntry,
    entry_count: u32,
    fence_value: u64,
    out_gp_put: *mut u32,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            if entries.is_null() || entry_count == 0 {
                return NNV_ERR_INVALID_ARG;
            }
            let list = unsafe { slice::from_raw_parts(entries, entry_count as usize) };
            match h.dev.submit_gpfifo_batch(channel_handle, list, fence_value) {
                Ok(resp) => {
                    if !out_gp_put.is_null() {
                        unsafe {
                            out_gp_put.write(resp.gp_put);
                        }
                    }
                    NNV_OK
                }
                Err(e) => map_err(e),
            }
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, channel_handle, entries, entry_count, fence_value, out_gp_put);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_wait_fence(
    dev: *mut NnvDeviceHandle,
    fence_slot: u32,
    target_value: u64,
    timeout_ms: u32,
    out_completed: *mut u64,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            match h.dev.wait_fence(fence_slot, target_value, Duration::from_millis(timeout_ms as u64)) {
                Ok(val) => {
                    if !out_completed.is_null() {
                        unsafe {
                            out_completed.write(val);
                        }
                    }
                    NNV_OK
                }
                Err(e) => map_err(e),
            }
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, fence_slot, target_value, timeout_ms, out_completed);
        NNV_ERR_UNSUPPORTED
    }
}

fn write_pb(pb: &PushBuf, out_words: *mut u32, max_words: usize, out_word_count: *mut u32) -> i32 {
    let words = pb.words();
    if words.len() > max_words {
        return NNV_ERR_INVALID_ARG;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(words.as_ptr(), out_words, words.len());
        if !out_word_count.is_null() {
            out_word_count.write(words.len() as u32);
        }
    }
    NNV_OK
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_ce_copy_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    src_va: u64,
    dst_va: u64,
    len_bytes: u32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || (sem_va & 7) != 0 {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    ce::copy_linear(&mut pb, src_va, dst_va, len_bytes, true);
    ce::semaphore_release_64(&mut pb, sem_va, sem_value);
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_ce_fill_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    dst_va: u64,
    len_bytes: u32,
    pattern: u32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || (len_bytes & 3) != 0 || (sem_va & 7) != 0 {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    ce::fill_u32(&mut pb, dst_va, len_bytes, pattern, true);
    ce::semaphore_release_64(&mut pb, sem_va, sem_value);
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_gpfifo_entry(
    pb_gpu_va: u64,
    word_count: u32,
    no_prefetch: i32,
    out_entry: *mut NativeNvidiaGpfifoEntry,
) {
    if out_entry.is_null() {
        return;
    }
    let (e0, e1) = encode_gpfifo_entry(pb_gpu_va, word_count, no_prefetch != 0);
    unsafe {
        out_entry.write(NativeNvidiaGpfifoEntry { entry0: e0, entry1: e1 });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_present_bgra8(
    dev: *mut NnvDeviceHandle,
    src_addr: u64,
    width: u32,
    height: u32,
    stride: u32,
    out_xfer: *mut NnvGopTransfer,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            match h.dev.present_bgra8(src_addr, width, height, stride) {
                Ok(xfer) => {
                    if !out_xfer.is_null() {
                        unsafe {
                            out_xfer.write(NnvGopTransfer {
                                sequence: xfer.sequence,
                                bytes: xfer.bytes,
                            });
                        }
                    }
                    NNV_OK
                }
                Err(e) => map_err(e),
            }
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, src_addr, width, height, stride, out_xfer);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_present_rgba16f(
    dev: *mut NnvDeviceHandle,
    rgba16f_ptr: *const u8,
    rgba16f_len: usize,
    src_addr: u64,
    width: u32,
    height: u32,
    stride_bytes: u32,
    out_xfer: *mut NnvGopTransfer,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            if rgba16f_ptr.is_null() && rgba16f_len > 0 {
                return NNV_ERR_INVALID_ARG;
            }
            let bytes = if rgba16f_len == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(rgba16f_ptr, rgba16f_len) }
            };
            match h.dev.present_rgba16f(
                bytes,
                src_addr,
                width,
                height,
                stride_bytes,
                &mut h.bgra_scratch,
            ) {
                Ok(xfer) => {
                    if !out_xfer.is_null() {
                        unsafe {
                            out_xfer.write(NnvGopTransfer {
                                sequence: xfer.sequence,
                                bytes: xfer.bytes,
                            });
                        }
                    }
                    NNV_OK
                }
                Err(e) => map_err(e),
            }
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, rgba16f_ptr, rgba16f_len, src_addr, width, height, stride_bytes, out_xfer);
        NNV_ERR_UNSUPPORTED
    }
}
