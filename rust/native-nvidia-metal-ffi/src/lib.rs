// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Thin C FFI staticlib bridging `NativeNvidiaMetal.mm` (`arm64e`) to
//! `backend-xnu-nvidia` (`NativeNvidiaABI` v1 + `NativeGOPWire` v1) and `pushbuf-nvidia`.

#[cfg(any(target_os = "macos", target_os = "ios"))]
use core::slice;
use std::panic::{catch_unwind, AssertUnwindSafe};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use std::sync::Arc;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use std::thread::{Builder, JoinHandle};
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
use pushbuf_nvidia::{ce, compute, encode_gpfifo_entry, g3d, gpfifo, tex, PushBuf, SUBCH_3D, SUBCH_COMPUTE, SUBCH_COPY};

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

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_wait_sem(
    dev: *mut NnvDeviceHandle,
    bo_handle: u32,
    offset: u64,
    target: u64,
    timeout_ns: u64,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            h.dev
                .wait_sem(bo_handle, offset, target, timeout_ns)
                .map(|_| NNV_OK)
                .unwrap_or_else(map_err)
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, bo_handle, offset, target, timeout_ns);
        NNV_ERR_UNSUPPORTED
    }
}

/// Set GPU scheduling priority for `channel_id` (`0xFFFF_FFFF` = all client channels + default).
/// Gracefully ignores `NNV_ERR_UNSUPPORTED` and other kernel errors on older kernels (returns `NNV_OK`).
#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_set_priority(
    dev: *mut NnvDeviceHandle,
    channel_id: u32,
    priority: u32,
    timeslice_us: u32,
    out_applied_priority: *mut u32,
    out_applied_timeslice_us: *mut u32,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            match h.dev.set_priority(channel_id, priority, timeslice_us) {
                Ok(resp) => {
                    unsafe {
                        if !out_applied_priority.is_null() {
                            out_applied_priority.write(resp.applied_priority);
                        }
                        if !out_applied_timeslice_us.is_null() {
                            out_applied_timeslice_us.write(resp.applied_timeslice_us);
                        }
                    }
                    NNV_OK
                }
                Err(_) => {
                    // Older kernels return NNV_ERR_UNSUPPORTED; degrade gracefully without failing.
                    unsafe {
                        if !out_applied_priority.is_null() {
                            out_applied_priority.write(priority);
                        }
                        if !out_applied_timeslice_us.is_null() {
                            out_applied_timeslice_us.write(timeslice_us);
                        }
                    }
                    NNV_OK
                }
            }
        }))
        .unwrap_or(NNV_OK)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        if dev.is_null() {
            return NNV_ERR_INVALID_ARG;
        }
        let _ = (channel_id, timeslice_us);
        unsafe {
            if !out_applied_priority.is_null() {
                out_applied_priority.write(priority);
            }
            if !out_applied_timeslice_us.is_null() {
                out_applied_timeslice_us.write(timeslice_us);
            }
        }
        NNV_OK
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
    ce::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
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
    ce::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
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
pub extern "C" fn nnv_ffi_map_bo_cpu(
    dev: *mut NnvDeviceHandle,
    bo_handle: u32,
    out_cpu_addr: *mut u64,
    out_size: *mut u64,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            match h.dev.map_bo_cpu(bo_handle) {
                Ok((addr, size)) => {
                    unsafe {
                        if !out_cpu_addr.is_null() {
                            out_cpu_addr.write(addr);
                        }
                        if !out_size.is_null() {
                            out_size.write(size);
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
        let _ = (dev, bo_handle, out_cpu_addr, out_size);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_unmap_bo_cpu(
    dev: *mut NnvDeviceHandle,
    bo_handle: u32,
    cpu_addr: u64,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            h.dev
                .unmap_bo_cpu(bo_handle, cpu_addr)
                .map(|_| NNV_OK)
                .unwrap_or_else(map_err)
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, bo_handle, cpu_addr);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_import_user_range(
    dev: *mut NnvDeviceHandle,
    user_addr: u64,
    size_bytes: u64,
    mem_flags: u32,
    page_size_bytes: u32,
    out_mapped: *mut NnvMappedBo,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let (Some(h), Some(out)) = (unsafe { dev.as_mut() }, unsafe { out_mapped.as_mut() })
            else {
                return NNV_ERR_INVALID_ARG;
            };
            match h
                .dev
                .import_user_range(user_addr, size_bytes, mem_flags, page_size_bytes)
            {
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
        let _ = (dev, user_addr, size_bytes, mem_flags, page_size_bytes, out_mapped);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_sync_bo(
    dev: *mut NnvDeviceHandle,
    bo_handle: u32,
    sync_flags: u32,
    offset_bytes: u64,
    length_bytes: u64,
) -> i32 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return NNV_ERR_INVALID_ARG;
            };
            h.dev
                .sync_bo(bo_handle, sync_flags, offset_bytes, length_bytes)
                .map(|_| NNV_OK)
                .unwrap_or_else(map_err)
        }))
        .unwrap_or(NNV_ERR_HW_FAULT)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, bo_handle, sync_flags, offset_bytes, length_bytes);
        NNV_ERR_UNSUPPORTED
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_debug_log(dev: *mut NnvDeviceHandle, msg: *const core::ffi::c_char) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let Some(h) = (unsafe { dev.as_mut() }) else {
                return;
            };
            if msg.is_null() {
                return;
            }
            let cstr = unsafe { core::ffi::CStr::from_ptr(msg) };
            let s = cstr.to_string_lossy();
            h.dev.debug_log(&s);
        }));
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dev, msg);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_3d_init(
    out_words: *mut u32,
    max_words: usize,
    class_3d: u32,
    spa_major: u32,
    spa_minor: u32,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_3D, class_3d);
    g3d::init_minimal_state(&mut pb, spa_major, spa_minor);
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_3d_clear_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    class_3d: u32,
    rt_va: u64,
    pitch_bytes: u32,
    width: u32,
    height: u32,
    hw_fmt: u32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || (sem_va & 7) != 0 || width == 0 || height == 0 {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_3D, class_3d);
    g3d::init_minimal_state(&mut pb, 8, 7);
    g3d::set_color_target_pitch_wh(&mut pb, 0, rt_va, pitch_bytes, width, height, hw_fmt);
    g3d::set_viewport_full(&mut pb, width, height);
    g3d::clear_color_target_rect(&mut pb, width, height, [r, g, b, a]);
    if sem_va != 0 {
        g3d::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_3d_draw_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    class_3d: u32,
    rt_va: u64,
    pitch_bytes: u32,
    width: u32,
    height: u32,
    hw_fmt: u32,
    vs_sph_va: u64,
    vs_gprs: u32,
    vs_cb0_va: u64,
    vs_cb0_size: u32,
    fs_sph_va: u64,
    fs_gprs: u32,
    fs_cb0_va: u64,
    fs_cb0_size: u32,
    vb_va: u64,
    vb_stride: u32,
    vb_size: u64,
    topology: u32,
    first_vertex: u32,
    vertex_count: u32,
    do_clear: i32,
    clear_r: f32,
    clear_g: f32,
    clear_b: f32,
    clear_a: f32,
    blend_enable: i32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || width == 0 || height == 0 || (sem_va != 0 && (sem_va & 7) != 0) {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_3D, class_3d);
    g3d::init_minimal_state(&mut pb, 8, 7);
    g3d::set_color_target_pitch_wh(&mut pb, 0, rt_va, pitch_bytes, width, height, hw_fmt);
    g3d::set_viewport_full(&mut pb, width, height);
    if blend_enable != 0 {
        g3d::set_blend_enabled(&mut pb, 0, true);
        // NVC797 OGL_SRC_ALPHA (0x4302), OGL_ONE_MINUS_SRC_ALPHA (0x4303), OGL_ONE (0x4001)
        g3d::set_blend_equations(&mut pb, 0x8006, 0x4302, 0x4303, 0x8006, 0x4001, 0x4303);
    }
    if do_clear != 0 {
        g3d::clear_color_target(&mut pb, [clear_r, clear_g, clear_b, clear_a]);
    }
    if vs_sph_va != 0 && fs_sph_va != 0 && vertex_count > 0 {
        g3d::bind_pipeline_shader(&mut pb, g3d::SHADER_SLOT_VS, vs_sph_va, vs_gprs);
        if vs_cb0_va != 0 && vs_cb0_size > 0 {
            g3d::bind_cbuf(&mut pb, g3d::BIND_GROUP_VS, 0, vs_cb0_va, vs_cb0_size);
        }
        g3d::bind_pipeline_shader(&mut pb, g3d::SHADER_SLOT_FS, fs_sph_va, fs_gprs);
        if fs_cb0_va != 0 && fs_cb0_size > 0 {
            g3d::bind_cbuf(&mut pb, g3d::BIND_GROUP_FS, 0, fs_cb0_va, fs_cb0_size);
        }
        if vb_va != 0 && vb_stride > 0 && vb_size > 0 {
            g3d::bind_vertex_stream_vec4(&mut pb, 0, vb_va, vb_stride);
            g3d::set_vertex_stream_size(&mut pb, 0, vb_size);
            g3d::set_vertex_attrib_f32x4(&mut pb, 0, 0, 0);
        }
        g3d::draw_arrays(&mut pb, topology, first_vertex, vertex_count);
    }
    if sem_va != 0 {
        g3d::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NnvVertexStreamDesc {
    pub va: u64,
    pub size_bytes: u64,
    pub stride: u32,
    pub divisor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NnvVertexAttribDesc {
    pub location: u32,
    pub packed_format: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NnvColorTargetDesc {
    pub va: u64,
    pub pitch_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub hw_fmt: u32,
    pub write_mask: u32,
    pub do_clear: i32,
    pub clear_rgba: [f32; 4],
    pub blend_enable: i32,
    pub blend_color_op: u32,
    pub blend_src_rgb: u32,
    pub blend_dst_rgb: u32,
    pub blend_alpha_op: u32,
    pub blend_src_a: u32,
    pub blend_dst_a: u32,
    pub is_blocklinear: u32,
    pub gob_h_log2: u32,
    pub gob_d_log2: u32,
    pub is_3d: u32,
    pub width_el: u32,
    pub height_aligned: u32,
    pub array_pitch_dwords: u32,
    pub layer_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NnvStencilFaceDesc {
    pub compare_func: u32,
    pub fail_op: u32,
    pub depth_fail_op: u32,
    pub depth_pass_op: u32,
    pub read_mask: u32,
    pub write_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NnvDepthStencilDesc {
    pub depth_test_enable: u32,
    pub depth_write_enable: u32,
    pub depth_compare_func: u32,
    pub stencil_test_enable: u32,
    pub two_sided_stencil: u32,
    pub stencil_ref_front: u32,
    pub stencil_ref_back: u32,
    pub depth_clip_mode: u32,
    pub depth_bias: f32,
    pub depth_bias_slope_scale: f32,
    pub depth_bias_clamp: f32,
    pub reserved: u32,
    pub front_stencil: NnvStencilFaceDesc,
    pub back_stencil: NnvStencilFaceDesc,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NnvZtTargetDesc {
    pub va: u64,
    pub width_el: u32,
    pub height: u32,
    pub hw_zt_fmt: u32,
    pub gob_h_log2: u32,
    pub array_pitch_dwords: u32,
    pub layer_index: u32,
    pub do_clear_depth: i32,
    pub do_clear_stencil: i32,
    pub clear_depth: f32,
    pub clear_stencil: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NnvDraw3dParams {
    pub class_3d: u32,
    pub hw_fmt: u32,
    pub rt_va: u64,
    pub pitch_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub color_write_mask: u32,
    pub vp_x: f32,
    pub vp_y: f32,
    pub vp_w: f32,
    pub vp_h: f32,
    pub vp_znear: f32,
    pub vp_zfar: f32,
    pub sc_x: u32,
    pub sc_y: u32,
    pub sc_w: u32,
    pub sc_h: u32,
    pub do_clear: i32,
    pub clear_rgba: [f32; 4],
    pub blend_enable: i32,
    pub blend_color_op: u32,
    pub blend_src_rgb: u32,
    pub blend_dst_rgb: u32,
    pub blend_alpha_op: u32,
    pub blend_src_a: u32,
    pub blend_dst_a: u32,
    pub vs_sph_va: u64,
    pub vs_gprs: u32,
    pub vs_cb0_size: u32,
    pub vs_cb0_va: u64,
    pub fs_sph_va: u64,
    pub fs_gprs: u32,
    pub fs_cb0_size: u32,
    pub fs_cb0_va: u64,
    pub stream_count: u32,
    pub attrib_count: u32,
    pub streams: [NnvVertexStreamDesc; 32],
    pub attribs: [NnvVertexAttribDesc; 16],
    pub topology: u32,
    pub is_indexed: i32,
    pub ib_va: u64,
    pub ib_size: u32,
    pub index_format: u32,
    pub first_elem: u32,
    pub elem_count: u32,
    pub sem_va: u64,
    pub sem_value: u64,
    pub zero_va: u64,
    pub vs_code_bytes: u32,
    pub fs_code_bytes: u32,
    pub slm_va: u64,
    pub slm_total_bytes: u32,
    pub slm_bytes_per_warp: u32,
    pub instance_count: u32,
    pub base_vertex: i32,
    pub base_instance: u32,
    pub rt_count: u32,
    pub cull_mode: u32,
    pub front_face_ccw: u32,
    pub reserved_mrt: u32,
    pub blend_const: [f32; 4],
    pub rts: [NnvColorTargetDesc; 8],
    pub tic_pool_va: u64,
    pub tsc_pool_va: u64,
    pub tic_max_index: u32,
    pub tsc_max_index: u32,
    pub ds: NnvDepthStencilDesc,
    pub zt: NnvZtTargetDesc,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NnvCachedColorTarget {
    pub va: u64,
    pub pitch_bytes: u32,
    pub width_el: u32,
    pub height: u32,
    pub height_aligned: u32,
    pub depth: u32,
    pub hw_fmt: u32,
    pub is_blocklinear: u32,
    pub is_3d: u32,
    pub gob_h_log2: u32,
    pub gob_d_log2: u32,
    pub array_pitch_dwords: u32,
    pub layer_index: u32,
    pub blend_eq: [u32; 6],
    pub write_mask: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NnvCachedZtTarget {
    pub va: u64,
    pub width_el: u32,
    pub height: u32,
    pub hw_zt_fmt: u32,
    pub gob_h_log2: u32,
    pub array_pitch_dwords: u32,
    pub layer_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NnvCachedDepthStencil {
    pub depth_test_enable: u32,
    pub depth_write_enable: u32,
    pub depth_compare_func: u32,
    pub stencil_test_enable: u32,
    pub two_sided_stencil: u32,
    pub stencil_ref_front: u32,
    pub stencil_ref_back: u32,
    pub valid: u32,
    pub front_stencil: NnvStencilFaceDesc,
    pub back_stencil: NnvStencilFaceDesc,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NnvGrStateCache {
    pub initialized: u32,
    pub class_3d: u32,
    pub tic_pool_va: u64,
    pub tsc_pool_va: u64,
    pub tic_max_index: u32,
    pub tsc_max_index: u32,
    pub tic_gen: u64,
    pub tsc_gen: u64,
    pub slm_va: u64,
    pub slm_total_bytes: u64,
    pub slm_bytes_per_warp: u32,
    pub reserved0: u32,
    pub zero_va: u64,
    pub vs_sph_va: u64,
    pub vs_gprs: u32,
    pub vs_code_bytes: u32,
    pub fs_sph_va: u64,
    pub fs_gprs: u32,
    pub fs_code_bytes: u32,
    pub blend_const: [u32; 4],
    pub blend_const_valid: u32,
    pub cull_mode: u32,
    pub front_face_ccw: u32,
    pub cull_valid: u32,
    pub depth_clip_mode: u32,
    pub depth_clip_valid: u32,
    pub depth_bias: [u32; 3],
    pub depth_bias_valid: u32,
    pub compute_since_3d: u32,
    pub reserved1: u32,
    pub active_rt_count: u32,
    pub ct_select: u32,
    pub ct_select_valid: u32,
    pub zt_select: u32,
    pub zt_select_valid: u32,
    pub zt_valid: u32,
    pub blend_per_target: u32,
    pub blend_per_target_valid: u32,
    pub single_ct_write_disabled: u32,
    pub surface_clip_valid: u32,
    pub surface_clip_w: u32,
    pub surface_clip_h: u32,
    pub viewport: [u32; 6],
    pub viewport_valid: u32,
    pub scissor_valid: u32,
    pub scissor: [u32; 4],
    pub stream_active_mask: u32,
    pub attrib_active_mask: u32,
    pub attribs: [u32; 16],
    pub rts: [NnvCachedColorTarget; 8],
    pub zt: NnvCachedZtTarget,
    pub ds: NnvCachedDepthStencil,
    pub streams: [NnvVertexStreamDesc; 32],
    pub compute_initialized: u32,
    pub class_compute: u32,
    pub compute_tic_pool_va: u64,
    pub compute_tsc_pool_va: u64,
    pub compute_tic_max_index: u32,
    pub compute_tsc_max_index: u32,
    pub compute_tic_gen: u64,
    pub compute_tsc_gen: u64,
    pub compute_slm_va: u64,
    pub compute_slm_bytes_per_tpc: u32,
    pub threed_since_compute: u32,
}

const RT_FLAG_TARGET_VALID: u32 = 1 << 0;
const RT_FLAG_ACTIVE: u32 = 1 << 1;
const RT_FLAG_WRITE_VALID: u32 = 1 << 2;
const RT_FLAG_BLEND_VALID: u32 = 1 << 3;
const RT_FLAG_BLEND_ENABLE: u32 = 1 << 4;
const RT_FLAG_BLEND_EQ_VALID: u32 = 1 << 5;

impl NnvGrStateCache {
    fn to_g3d(&self) -> g3d::GrBatchState {
        let mut rts = [g3d::CachedRtSlot::new(); 8];
        for (i, src) in self.rts.iter().enumerate() {
            rts[i] = g3d::CachedRtSlot {
                spec: g3d::ColorTargetSpec {
                    va: src.va,
                    pitch_bytes: src.pitch_bytes,
                    width_el: src.width_el,
                    height: src.height,
                    height_aligned: src.height_aligned,
                    depth: src.depth,
                    hw_fmt: src.hw_fmt,
                    is_blocklinear: src.is_blocklinear != 0,
                    is_3d: src.is_3d != 0,
                    gob_h_log2: src.gob_h_log2,
                    gob_d_log2: src.gob_d_log2,
                    array_pitch_dwords: src.array_pitch_dwords,
                    layer_index: src.layer_index,
                },
                blend_eq: src.blend_eq,
                write_mask: src.write_mask,
                target_valid: (src.flags & RT_FLAG_TARGET_VALID) != 0,
                active: (src.flags & RT_FLAG_ACTIVE) != 0,
                write_valid: (src.flags & RT_FLAG_WRITE_VALID) != 0,
                blend_valid: (src.flags & RT_FLAG_BLEND_VALID) != 0,
                blend_enable: (src.flags & RT_FLAG_BLEND_ENABLE) != 0,
                blend_eq_valid: (src.flags & RT_FLAG_BLEND_EQ_VALID) != 0,
            };
        }
        let mut streams = [g3d::VertexStreamSpec::new(); 32];
        for (i, s) in self.streams.iter().enumerate() {
            streams[i] = g3d::VertexStreamSpec {
                va: s.va,
                size_bytes: s.size_bytes,
                stride: s.stride,
                divisor: s.divisor,
            };
        }
        g3d::GrBatchState {
            initialized: self.initialized != 0,
            class_3d: self.class_3d,
            tic_pool_va: self.tic_pool_va,
            tsc_pool_va: self.tsc_pool_va,
            tic_max_index: self.tic_max_index,
            tsc_max_index: self.tsc_max_index,
            tic_gen: self.tic_gen,
            tsc_gen: self.tsc_gen,
            slm_va: self.slm_va,
            slm_total_bytes: self.slm_total_bytes,
            slm_bytes_per_warp: self.slm_bytes_per_warp,
            zero_va: self.zero_va,
            vs_sph_va: self.vs_sph_va,
            vs_gprs: self.vs_gprs,
            vs_code_bytes: self.vs_code_bytes,
            fs_sph_va: self.fs_sph_va,
            fs_gprs: self.fs_gprs,
            fs_code_bytes: self.fs_code_bytes,
            blend_const: self.blend_const,
            blend_const_valid: self.blend_const_valid != 0,
            cull_mode: self.cull_mode,
            front_face_ccw: self.front_face_ccw != 0,
            cull_valid: self.cull_valid != 0,
            depth_clip_mode: self.depth_clip_mode,
            depth_clip_valid: self.depth_clip_valid != 0,
            depth_bias: self.depth_bias,
            depth_bias_valid: self.depth_bias_valid != 0,
            compute_since_3d: self.compute_since_3d != 0,
            active_rt_count: self.active_rt_count,
            ct_select: self.ct_select,
            ct_select_valid: self.ct_select_valid != 0,
            zt_select: self.zt_select,
            zt_select_valid: self.zt_select_valid != 0,
            zt_valid: self.zt_valid != 0,
            zt: g3d::ZtTargetSpec {
                va: self.zt.va,
                width_el: self.zt.width_el,
                height: self.zt.height,
                hw_zt_fmt: self.zt.hw_zt_fmt,
                gob_h_log2: self.zt.gob_h_log2,
                array_pitch_dwords: self.zt.array_pitch_dwords,
                layer_index: self.zt.layer_index,
            },
            ds_valid: self.ds.valid != 0,
            ds: g3d::DepthStencilSpec {
                depth_test_enable: self.ds.depth_test_enable != 0,
                depth_write_enable: self.ds.depth_write_enable != 0,
                depth_compare_func: self.ds.depth_compare_func,
                stencil_test_enable: self.ds.stencil_test_enable != 0,
                two_sided_stencil: self.ds.two_sided_stencil != 0,
                stencil_ref_front: self.ds.stencil_ref_front,
                stencil_ref_back: self.ds.stencil_ref_back,
                front: g3d::StencilFaceState {
                    compare_func: self.ds.front_stencil.compare_func,
                    fail_op: self.ds.front_stencil.fail_op,
                    depth_fail_op: self.ds.front_stencil.depth_fail_op,
                    depth_pass_op: self.ds.front_stencil.depth_pass_op,
                    read_mask: self.ds.front_stencil.read_mask,
                    write_mask: self.ds.front_stencil.write_mask,
                },
                back: g3d::StencilFaceState {
                    compare_func: self.ds.back_stencil.compare_func,
                    fail_op: self.ds.back_stencil.fail_op,
                    depth_fail_op: self.ds.back_stencil.depth_fail_op,
                    depth_pass_op: self.ds.back_stencil.depth_pass_op,
                    read_mask: self.ds.back_stencil.read_mask,
                    write_mask: self.ds.back_stencil.write_mask,
                },
            },
            blend_per_target: self.blend_per_target != 0,
            blend_per_target_valid: self.blend_per_target_valid != 0,
            single_ct_write_disabled: self.single_ct_write_disabled != 0,
            surface_clip_valid: self.surface_clip_valid != 0,
            surface_clip_w: self.surface_clip_w,
            surface_clip_h: self.surface_clip_h,
            viewport_valid: self.viewport_valid != 0,
            viewport: self.viewport,
            scissor_valid: self.scissor_valid != 0,
            scissor: self.scissor,
            stream_active_mask: self.stream_active_mask,
            attrib_active_mask: self.attrib_active_mask,
            attribs: self.attribs,
            rts,
            streams,
            compute_initialized: self.compute_initialized != 0,
            class_compute: self.class_compute,
            compute_tic_pool_va: self.compute_tic_pool_va,
            compute_tsc_pool_va: self.compute_tsc_pool_va,
            compute_tic_max_index: self.compute_tic_max_index,
            compute_tsc_max_index: self.compute_tsc_max_index,
            compute_tic_gen: self.compute_tic_gen,
            compute_tsc_gen: self.compute_tsc_gen,
            compute_slm_va: self.compute_slm_va,
            compute_slm_bytes_per_tpc: self.compute_slm_bytes_per_tpc,
            threed_since_compute: self.threed_since_compute != 0,
        }
    }

    fn from_g3d(&mut self, s: &g3d::GrBatchState) {
        self.initialized = s.initialized as u32;
        self.class_3d = s.class_3d;
        self.tic_pool_va = s.tic_pool_va;
        self.tsc_pool_va = s.tsc_pool_va;
        self.tic_max_index = s.tic_max_index;
        self.tsc_max_index = s.tsc_max_index;
        self.tic_gen = s.tic_gen;
        self.tsc_gen = s.tsc_gen;
        self.slm_va = s.slm_va;
        self.slm_total_bytes = s.slm_total_bytes;
        self.slm_bytes_per_warp = s.slm_bytes_per_warp;
        self.zero_va = s.zero_va;
        self.vs_sph_va = s.vs_sph_va;
        self.vs_gprs = s.vs_gprs;
        self.vs_code_bytes = s.vs_code_bytes;
        self.fs_sph_va = s.fs_sph_va;
        self.fs_gprs = s.fs_gprs;
        self.fs_code_bytes = s.fs_code_bytes;
        self.blend_const = s.blend_const;
        self.blend_const_valid = s.blend_const_valid as u32;
        self.cull_mode = s.cull_mode;
        self.front_face_ccw = s.front_face_ccw as u32;
        self.cull_valid = s.cull_valid as u32;
        self.depth_clip_mode = s.depth_clip_mode;
        self.depth_clip_valid = s.depth_clip_valid as u32;
        self.depth_bias = s.depth_bias;
        self.depth_bias_valid = s.depth_bias_valid as u32;
        self.compute_since_3d = s.compute_since_3d as u32;
        self.active_rt_count = s.active_rt_count;
        self.ct_select = s.ct_select;
        self.ct_select_valid = s.ct_select_valid as u32;
        self.zt_select = s.zt_select;
        self.zt_select_valid = s.zt_select_valid as u32;
        self.zt_valid = s.zt_valid as u32;
        self.zt = NnvCachedZtTarget {
            va: s.zt.va,
            width_el: s.zt.width_el,
            height: s.zt.height,
            hw_zt_fmt: s.zt.hw_zt_fmt,
            gob_h_log2: s.zt.gob_h_log2,
            array_pitch_dwords: s.zt.array_pitch_dwords,
            layer_index: s.zt.layer_index,
        };
        self.ds = NnvCachedDepthStencil {
            depth_test_enable: s.ds.depth_test_enable as u32,
            depth_write_enable: s.ds.depth_write_enable as u32,
            depth_compare_func: s.ds.depth_compare_func,
            stencil_test_enable: s.ds.stencil_test_enable as u32,
            two_sided_stencil: s.ds.two_sided_stencil as u32,
            stencil_ref_front: s.ds.stencil_ref_front,
            stencil_ref_back: s.ds.stencil_ref_back,
            valid: s.ds_valid as u32,
            front_stencil: NnvStencilFaceDesc {
                compare_func: s.ds.front.compare_func,
                fail_op: s.ds.front.fail_op,
                depth_fail_op: s.ds.front.depth_fail_op,
                depth_pass_op: s.ds.front.depth_pass_op,
                read_mask: s.ds.front.read_mask,
                write_mask: s.ds.front.write_mask,
            },
            back_stencil: NnvStencilFaceDesc {
                compare_func: s.ds.back.compare_func,
                fail_op: s.ds.back.fail_op,
                depth_fail_op: s.ds.back.depth_fail_op,
                depth_pass_op: s.ds.back.depth_pass_op,
                read_mask: s.ds.back.read_mask,
                write_mask: s.ds.back.write_mask,
            },
        };
        self.blend_per_target = s.blend_per_target as u32;
        self.blend_per_target_valid = s.blend_per_target_valid as u32;
        self.single_ct_write_disabled = s.single_ct_write_disabled as u32;
        self.surface_clip_valid = s.surface_clip_valid as u32;
        self.surface_clip_w = s.surface_clip_w;
        self.surface_clip_h = s.surface_clip_h;
        self.viewport_valid = s.viewport_valid as u32;
        self.viewport = s.viewport;
        self.scissor_valid = s.scissor_valid as u32;
        self.scissor = s.scissor;
        self.stream_active_mask = s.stream_active_mask;
        self.attrib_active_mask = s.attrib_active_mask;
        self.attribs = s.attribs;
        for (i, slot) in s.rts.iter().enumerate() {
            let mut flags = 0u32;
            if slot.target_valid {
                flags |= RT_FLAG_TARGET_VALID;
            }
            if slot.active {
                flags |= RT_FLAG_ACTIVE;
            }
            if slot.write_valid {
                flags |= RT_FLAG_WRITE_VALID;
            }
            if slot.blend_valid {
                flags |= RT_FLAG_BLEND_VALID;
            }
            if slot.blend_enable {
                flags |= RT_FLAG_BLEND_ENABLE;
            }
            if slot.blend_eq_valid {
                flags |= RT_FLAG_BLEND_EQ_VALID;
            }
            self.rts[i] = NnvCachedColorTarget {
                va: slot.spec.va,
                pitch_bytes: slot.spec.pitch_bytes,
                width_el: slot.spec.width_el,
                height: slot.spec.height,
                height_aligned: slot.spec.height_aligned,
                depth: slot.spec.depth,
                hw_fmt: slot.spec.hw_fmt,
                is_blocklinear: slot.spec.is_blocklinear as u32,
                is_3d: slot.spec.is_3d as u32,
                gob_h_log2: slot.spec.gob_h_log2,
                gob_d_log2: slot.spec.gob_d_log2,
                array_pitch_dwords: slot.spec.array_pitch_dwords,
                layer_index: slot.spec.layer_index,
                blend_eq: slot.blend_eq,
                write_mask: slot.write_mask,
                flags,
            };
        }
        for (i, strm) in s.streams.iter().enumerate() {
            self.streams[i] = NnvVertexStreamDesc {
                va: strm.va,
                size_bytes: strm.size_bytes,
                stride: strm.stride,
                divisor: strm.divisor,
            };
        }
        self.compute_initialized = s.compute_initialized as u32;
        self.class_compute = s.class_compute;
        self.compute_tic_pool_va = s.compute_tic_pool_va;
        self.compute_tsc_pool_va = s.compute_tsc_pool_va;
        self.compute_tic_max_index = s.compute_tic_max_index;
        self.compute_tsc_max_index = s.compute_tsc_max_index;
        self.compute_tic_gen = s.compute_tic_gen;
        self.compute_tsc_gen = s.compute_tsc_gen;
        self.compute_slm_va = s.compute_slm_va;
        self.compute_slm_bytes_per_tpc = s.compute_slm_bytes_per_tpc;
        self.threed_since_compute = s.threed_since_compute as u32;
    }
}

fn state_cache_enabled_env() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NNV_NO_STATE_CACHE")
            .map(|v| v != "1")
            .unwrap_or(true)
    })
}

fn compute_wfi_enabled_env() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NNV_COMPUTE_WFI")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

fn color_target_desc_to_spec(rt: &NnvColorTargetDesc, fallback_w: u32, fallback_h: u32) -> g3d::ColorTargetSpec {
    let rw = if rt.width > 0 { rt.width } else { fallback_w };
    let rh = if rt.height > 0 { rt.height } else { fallback_h };
    if rt.is_blocklinear != 0 {
        g3d::ColorTargetSpec {
            va: rt.va,
            pitch_bytes: rt.pitch_bytes,
            width_el: if rt.width_el > 0 { rt.width_el } else { rw },
            height: rh,
            height_aligned: if rt.height_aligned > 0 { rt.height_aligned } else { rh },
            depth: if rt.is_3d > 1 {
                rt.is_3d.max(rt.layer_index + 1)
            } else {
                (rt.layer_index + 1).max(1)
            },
            hw_fmt: rt.hw_fmt,
            is_blocklinear: true,
            is_3d: rt.is_3d != 0,
            gob_h_log2: rt.gob_h_log2,
            gob_d_log2: rt.gob_d_log2,
            array_pitch_dwords: rt.array_pitch_dwords,
            layer_index: rt.layer_index,
        }
    } else {
        g3d::ColorTargetSpec {
            va: rt.va,
            pitch_bytes: rt.pitch_bytes,
            width_el: rw,
            height: rh,
            height_aligned: rh,
            depth: 1,
            hw_fmt: rt.hw_fmt,
            is_blocklinear: false,
            is_3d: false,
            gob_h_log2: 0,
            gob_d_log2: 0,
            array_pitch_dwords: 0,
            layer_index: 0,
        }
    }
}

fn encode_3d_draw_ex_inner(
    pb: &mut PushBuf,
    p: &NnvDraw3dParams,
    state: Option<&mut g3d::GrBatchState>,
    tic_gen: u64,
    tsc_gen: u64,
) {
    let use_cache = state.is_some();
    let mut local_state = g3d::GrBatchState::new();
    let st = match state {
        Some(s) => s,
        None => &mut local_state,
    };

    if use_cache {
        g3d::init_3d_cached(pb, st, p.class_3d);
    } else {
        pb.set_object(SUBCH_3D, p.class_3d);
        g3d::init_minimal_state(pb, 8, 7);
        st.reset_3d(p.class_3d);
    }
    let pools_bound = p.tic_pool_va != 0
        && p.tsc_pool_va != 0
        && (p.tic_pool_va & 0xFFF) == 0
        && (p.tsc_pool_va & 0xFFF) == 0;
    if pools_bound {
        if use_cache {
            g3d::bind_tex_pools_cached(
                pb,
                st,
                p.tic_pool_va,
                p.tic_max_index,
                tic_gen,
                p.tsc_pool_va,
                p.tsc_max_index,
                tsc_gen,
            );
        } else {
            g3d::bind_tex_pools(pb, p.tic_pool_va, p.tic_max_index, p.tsc_pool_va, p.tsc_max_index);
        }
    }
    if p.slm_va != 0 && p.slm_total_bytes > 0 {
        let slm_total = p.slm_total_bytes as u64;
        if !use_cache
            || st.slm_va != p.slm_va
            || st.slm_total_bytes != slm_total
            || st.slm_bytes_per_warp != p.slm_bytes_per_warp
        {
            g3d::set_shader_local_memory(pb, p.slm_va, slm_total, p.slm_bytes_per_warp);
            st.slm_va = p.slm_va;
            st.slm_total_bytes = slm_total;
            st.slm_bytes_per_warp = p.slm_bytes_per_warp;
            st.compute_slm_va = 0;
            st.compute_slm_bytes_per_tpc = 0;
        }
    }
    if p.zero_va != 0 && (!use_cache || st.zero_va != p.zero_va) {
        g3d::set_vertex_stream_substitute(pb, p.zero_va);
        st.zero_va = p.zero_va;
    }
    let bc_bits = [
        p.blend_const[0].to_bits(),
        p.blend_const[1].to_bits(),
        p.blend_const[2].to_bits(),
        p.blend_const[3].to_bits(),
    ];
    if !use_cache || !st.blend_const_valid || st.blend_const != bc_bits {
        g3d::set_blend_const(pb, p.blend_const);
        st.blend_const = bc_bits;
        st.blend_const_valid = true;
    }
    let ff_ccw = p.front_face_ccw != 0;
    if !use_cache || !st.cull_valid || st.cull_mode != p.cull_mode || st.front_face_ccw != ff_ccw {
        g3d::set_cull_and_winding(pb, p.cull_mode, ff_ccw);
        st.cull_mode = p.cull_mode;
        st.front_face_ccw = ff_ccw;
        st.cull_valid = true;
    }
    let has_zt = p.zt.va != 0 && p.zt.hw_zt_fmt != 0 && (p.zt.va & 511) == 0;
    if p.rt_count > 0 {
        let rt_cnt = (p.rt_count as usize).min(8);
        if use_cache {
            g3d::set_blend_per_target_enable_cached(pb, st, true);
            g3d::set_single_ct_write_control_cached(pb, st, false);
            if !has_zt {
                g3d::set_zt_target_cached(pb, st, None);
            }
            g3d::set_surface_clip_cached(pb, st, p.width, p.height);
            g3d::set_ct_select_cached(pb, st, g3d::ct_select_identity_val(rt_cnt as u32));
            let mut active_cnt = 0u32;
            for i in 0..8usize {
                if i < rt_cnt && p.rts[i].va != 0 && p.rts[i].hw_fmt != 0 {
                    active_cnt = (i as u32) + 1;
                    let rt = &p.rts[i];
                    let rw = if rt.width > 0 { rt.width } else { p.width };
                    let rh = if rt.height > 0 { rt.height } else { p.height };
                    let mask = rt.write_mask & 0xF;
                    let spec = color_target_desc_to_spec(rt, p.width, p.height);
                    g3d::set_color_target_ex_cached(pb, st, i as u32, &spec);
                    let ben = rt.blend_enable != 0;
                    let eq = [
                        if rt.blend_color_op != 0 { rt.blend_color_op } else { 0x8006 },
                        if rt.blend_src_rgb != 0 { rt.blend_src_rgb } else { 0x4001 },
                        if rt.blend_dst_rgb != 0 { rt.blend_dst_rgb } else { 0x4303 },
                        if rt.blend_alpha_op != 0 { rt.blend_alpha_op } else { 0x8006 },
                        if rt.blend_src_a != 0 { rt.blend_src_a } else { 0x4001 },
                        if rt.blend_dst_a != 0 { rt.blend_dst_a } else { 0x4303 },
                    ];
                    g3d::set_blend_rt_cached(pb, st, i as u32, ben, eq);
                    if rt.do_clear != 0 {
                        g3d::set_color_write_mask_cached(pb, st, i as u32, 0xF);
                        g3d::clear_color_target_rt(pb, i as u32, rw.min(p.width), rh.min(p.height), rt.clear_rgba);
                    }
                    g3d::set_color_write_mask_cached(pb, st, i as u32, mask);
                } else {
                    g3d::disable_color_target_slot_cached(pb, st, i as u32);
                }
            }
            st.active_rt_count = active_cnt;
        } else {
            g3d::set_blend_per_target_enable(pb, true);
            g3d::set_single_ct_write_control(pb, false);
            pb.mthd1(SUBCH_3D, g3d::SET_ZT_SELECT, 0);
            pb.mthd1(SUBCH_3D, g3d::SET_SURFACE_CLIP_HORIZONTAL, p.width << 16);
            pb.mthd1(SUBCH_3D, g3d::SET_SURFACE_CLIP_VERTICAL, p.height << 16);
            g3d::set_ct_select_identity(pb, rt_cnt as u32);
            for i in 0..8usize {
                if i < rt_cnt && p.rts[i].va != 0 && p.rts[i].hw_fmt != 0 {
                    let rt = &p.rts[i];
                    let rw = if rt.width > 0 { rt.width } else { p.width };
                    let rh = if rt.height > 0 { rt.height } else { p.height };
                    let mask = rt.write_mask & 0xF;
                    let spec = color_target_desc_to_spec(rt, p.width, p.height);
                    g3d::set_color_target_ex(pb, i as u32, &spec);
                    g3d::set_color_write_mask(pb, i as u32, mask);
                    let ben = rt.blend_enable != 0;
                    g3d::set_blend_enabled(pb, i as u32, ben);
                    if ben {
                        g3d::set_blend_equations_rt(
                            pb,
                            i as u32,
                            if rt.blend_color_op != 0 { rt.blend_color_op } else { 0x8006 },
                            if rt.blend_src_rgb != 0 { rt.blend_src_rgb } else { 0x4001 },
                            if rt.blend_dst_rgb != 0 { rt.blend_dst_rgb } else { 0x4303 },
                            if rt.blend_alpha_op != 0 { rt.blend_alpha_op } else { 0x8006 },
                            if rt.blend_src_a != 0 { rt.blend_src_a } else { 0x4001 },
                            if rt.blend_dst_a != 0 { rt.blend_dst_a } else { 0x4303 },
                        );
                    }
                    if rt.do_clear != 0 {
                        if mask != 0xF {
                            g3d::set_color_write_mask(pb, i as u32, 0xF);
                        }
                        g3d::clear_color_target_rt(pb, i as u32, rw.min(p.width), rh.min(p.height), rt.clear_rgba);
                        if mask != 0xF {
                            g3d::set_color_write_mask(pb, i as u32, mask);
                        }
                    }
                } else {
                    if i == 0 {
                        g3d::set_color_target_slot(pb, 0, 0, 0, 0, 0);
                    }
                    g3d::set_blend_enabled(pb, i as u32, false);
                }
            }
        }
    } else if p.rt_va != 0 {
        let mask0 = if p.color_write_mask == 0 { 0xF } else { p.color_write_mask & 0xF };
        for i in 1..8usize {
            g3d::disable_color_target_slot_cached(pb, st, i as u32);
        }
        g3d::set_color_target_pitch_wh(pb, 0, p.rt_va, p.pitch_bytes, p.width, p.height, p.hw_fmt);
        g3d::set_color_write_mask(pb, 0, mask0);
        if p.blend_enable != 0 {
            g3d::set_blend_enabled(pb, 0, true);
            g3d::set_blend_equations(
                pb,
                if p.blend_color_op != 0 { p.blend_color_op } else { 0x8006 },
                if p.blend_src_rgb != 0 { p.blend_src_rgb } else { 0x4001 },
                if p.blend_dst_rgb != 0 { p.blend_dst_rgb } else { 0x4303 },
                if p.blend_alpha_op != 0 { p.blend_alpha_op } else { 0x8006 },
                if p.blend_src_a != 0 { p.blend_src_a } else { 0x4001 },
                if p.blend_dst_a != 0 { p.blend_dst_a } else { 0x4303 },
            );
        } else {
            g3d::set_blend_enabled(pb, 0, false);
        }
        if p.do_clear != 0 {
            if mask0 != 0xF {
                g3d::set_color_write_mask(pb, 0, 0xF);
            }
            g3d::clear_color_target_rect(pb, p.width, p.height, p.clear_rgba);
            if mask0 != 0xF {
                g3d::set_color_write_mask(pb, 0, mask0);
            }
        }
        // Invalidate MRT/ZT/clip caches touched directly by legacy single-RT helpers.
        st.active_rt_count = 1;
        st.rts[0] = g3d::CachedRtSlot::new();
        st.rts[0].active = true;
        st.blend_per_target_valid = false;
        st.ct_select_valid = false;
        st.zt_select = 0;
        st.zt_select_valid = true;
        st.zt_valid = false;
        st.surface_clip_w = p.width;
        st.surface_clip_h = p.height;
        st.surface_clip_valid = true;
    } else {
        // Depth/stencil-only pass (no color attachment).
        if use_cache {
            for i in 0..8usize {
                g3d::disable_color_target_slot_cached(pb, st, i as u32);
            }
            st.active_rt_count = 0;
            if !has_zt {
                g3d::set_zt_target_cached(pb, st, None);
            }
            g3d::set_ct_select_cached(pb, st, 0);
            g3d::set_surface_clip_cached(pb, st, p.width, p.height);
        } else {
            g3d::set_color_target_slot(pb, 0, 0, 0, 0, 0);
            pb.mthd1(SUBCH_3D, g3d::SET_CT_SELECT, 0);
            pb.mthd1(SUBCH_3D, g3d::SET_SURFACE_CLIP_HORIZONTAL, p.width << 16);
            pb.mthd1(SUBCH_3D, g3d::SET_SURFACE_CLIP_VERTICAL, p.height << 16);
        }
    }
    if has_zt {
        let zt_spec = g3d::ZtTargetSpec {
            va: p.zt.va,
            width_el: if p.zt.width_el > 0 { p.zt.width_el } else { p.width },
            height: if p.zt.height > 0 { p.zt.height } else { p.height },
            hw_zt_fmt: p.zt.hw_zt_fmt,
            gob_h_log2: p.zt.gob_h_log2,
            array_pitch_dwords: p.zt.array_pitch_dwords,
            layer_index: p.zt.layer_index,
        };
        if use_cache {
            g3d::set_zt_target_cached(pb, st, Some(&zt_spec));
        } else {
            g3d::set_zt_target_blocklinear(
                pb,
                zt_spec.va,
                zt_spec.width_el,
                zt_spec.height,
                zt_spec.hw_zt_fmt,
                zt_spec.gob_h_log2,
                zt_spec.array_pitch_dwords,
                zt_spec.layer_index,
            );
        }
        if p.zt.do_clear_depth != 0 || p.zt.do_clear_stencil != 0 {
            let zw = zt_spec.width_el.min(p.width);
            let zh = zt_spec.height.min(p.height);
            g3d::clear_zt_target(
                pb,
                zw,
                zh,
                p.zt.do_clear_depth != 0,
                p.zt.clear_depth,
                p.zt.do_clear_stencil != 0,
                p.zt.clear_stencil,
            );
        }
        let ds_spec = g3d::DepthStencilSpec {
            depth_test_enable: p.ds.depth_test_enable != 0,
            depth_write_enable: p.ds.depth_write_enable != 0,
            depth_compare_func: p.ds.depth_compare_func,
            stencil_test_enable: p.ds.stencil_test_enable != 0,
            two_sided_stencil: p.ds.two_sided_stencil != 0,
            stencil_ref_front: p.ds.stencil_ref_front,
            stencil_ref_back: p.ds.stencil_ref_back,
            front: g3d::StencilFaceState {
                compare_func: p.ds.front_stencil.compare_func,
                fail_op: p.ds.front_stencil.fail_op,
                depth_fail_op: p.ds.front_stencil.depth_fail_op,
                depth_pass_op: p.ds.front_stencil.depth_pass_op,
                read_mask: p.ds.front_stencil.read_mask,
                write_mask: p.ds.front_stencil.write_mask,
            },
            back: g3d::StencilFaceState {
                compare_func: p.ds.back_stencil.compare_func,
                fail_op: p.ds.back_stencil.fail_op,
                depth_fail_op: p.ds.back_stencil.depth_fail_op,
                depth_pass_op: p.ds.back_stencil.depth_pass_op,
                read_mask: p.ds.back_stencil.read_mask,
                write_mask: p.ds.back_stencil.write_mask,
            },
        };
        if use_cache {
            g3d::set_depth_stencil_cached(pb, st, Some(&ds_spec));
        } else if ds_spec.depth_test_enable
            || ds_spec.depth_write_enable
            || ds_spec.stencil_test_enable
            || ds_spec.two_sided_stencil
        {
            g3d::set_depth_stencil_state(
                pb,
                ds_spec.depth_test_enable,
                ds_spec.depth_write_enable,
                ds_spec.depth_compare_func,
                ds_spec.stencil_test_enable,
                ds_spec.two_sided_stencil,
                ds_spec.stencil_ref_front,
                ds_spec.stencil_ref_back,
                ds_spec.front,
                ds_spec.back,
            );
        } else {
            pb.mthd1(SUBCH_3D, g3d::SET_DEPTH_WRITE, 0);
            pb.mthd1(SUBCH_3D, g3d::SET_TWO_SIDED_STENCIL_TEST, 0);
        }
    } else if use_cache {
        g3d::set_depth_stencil_cached(pb, st, None);
    }
    let vw = if p.vp_w > 0.0 { p.vp_w } else { p.width as f32 };
    let vh = if p.vp_h > 0.0 { p.vp_h } else { p.height as f32 };
    let zf = if p.vp_zfar > p.vp_znear { p.vp_zfar } else { 1.0 };
    if use_cache {
        g3d::set_viewport_cached(pb, st, p.vp_x, p.vp_y, vw, vh, p.vp_znear, zf);
    } else {
        g3d::set_viewport(pb, p.vp_x, p.vp_y, vw, vh, p.vp_znear, zf);
    }
    if !use_cache {
        if p.ds.depth_clip_mode != 0 {
            g3d::set_depth_clip_mode(pb, true);
        }
    } else if !st.depth_clip_valid || st.depth_clip_mode != p.ds.depth_clip_mode {
        if st.depth_clip_valid || p.ds.depth_clip_mode != 0 {
            g3d::set_depth_clip_mode(pb, p.ds.depth_clip_mode != 0);
        }
        st.depth_clip_mode = p.ds.depth_clip_mode;
        st.depth_clip_valid = true;
    }
    let bias_bits = [
        p.ds.depth_bias.to_bits(),
        p.ds.depth_bias_slope_scale.to_bits(),
        p.ds.depth_bias_clamp.to_bits(),
    ];
    let bias_nonzero = p.ds.depth_bias != 0.0 || p.ds.depth_bias_slope_scale != 0.0 || p.ds.depth_bias_clamp != 0.0;
    if !use_cache {
        if bias_nonzero {
            g3d::set_depth_bias(pb, p.ds.depth_bias, p.ds.depth_bias_slope_scale, p.ds.depth_bias_clamp);
        }
    } else if !st.depth_bias_valid || st.depth_bias != bias_bits {
        if st.depth_bias_valid || bias_nonzero {
            g3d::set_depth_bias(pb, p.ds.depth_bias, p.ds.depth_bias_slope_scale, p.ds.depth_bias_clamp);
        }
        st.depth_bias = bias_bits;
        st.depth_bias_valid = true;
    }
    let sw = if p.sc_w > 0 { p.sc_w } else { p.width };
    let sh = if p.sc_h > 0 { p.sc_h } else { p.height };
    if use_cache {
        g3d::set_scissor_cached(pb, st, p.sc_x, p.sc_y, sw, sh);
    } else {
        g3d::set_scissor(pb, p.sc_x, p.sc_y, sw, sh);
    }
    if p.vs_sph_va != 0 && p.fs_sph_va != 0 && p.elem_count > 0 {
        if st.compute_since_3d {
            pb.mthd1(
                SUBCH_3D,
                g3d::INVALIDATE_SHADER_CACHES_NO_WFI,
                (1 << 0) | (1 << 4) | (1 << 12),
            );
        }
        if !use_cache
            || st.vs_sph_va != p.vs_sph_va
            || st.vs_gprs != p.vs_gprs
            || st.vs_code_bytes != p.vs_code_bytes
        {
            g3d::bind_pipeline_shader_with_size(pb, g3d::SHADER_SLOT_VS, p.vs_sph_va, p.vs_gprs, p.vs_code_bytes);
            st.vs_sph_va = p.vs_sph_va;
            st.vs_gprs = p.vs_gprs;
            st.vs_code_bytes = p.vs_code_bytes;
        }
        if p.vs_cb0_va != 0 && p.vs_cb0_size > 0 {
            g3d::bind_cbuf(pb, g3d::BIND_GROUP_VS, 0, p.vs_cb0_va, p.vs_cb0_size);
        }
        if !use_cache
            || st.fs_sph_va != p.fs_sph_va
            || st.fs_gprs != p.fs_gprs
            || st.fs_code_bytes != p.fs_code_bytes
        {
            g3d::bind_pipeline_shader_with_size(pb, g3d::SHADER_SLOT_FS, p.fs_sph_va, p.fs_gprs, p.fs_code_bytes);
            st.fs_sph_va = p.fs_sph_va;
            st.fs_gprs = p.fs_gprs;
            st.fs_code_bytes = p.fs_code_bytes;
        }
        if p.fs_cb0_va != 0 && p.fs_cb0_size > 0 {
            g3d::bind_cbuf(pb, g3d::BIND_GROUP_FS, 0, p.fs_cb0_va, p.fs_cb0_size);
        }
        let sc = (p.stream_count as usize).min(p.streams.len());
        let ac = (p.attrib_count as usize).min(p.attribs.len());
        let sanitize_attrib_fmt = |packed_fmt: u32| -> u32 {
            if (packed_fmt & (1 << 6)) != 0 {
                return packed_fmt;
            }
            let sidx = (packed_fmt & 0x1F) as usize;
            if sidx >= sc
                || p.streams[sidx].va == 0
                || p.streams[sidx].size_bytes == 0
                || p.streams[sidx].stride == 0
            {
                g3d::VERTEX_ATTRIB_INACTIVE
            } else {
                packed_fmt
            }
        };
        if use_cache {
            let mut stream_specs = [g3d::VertexStreamSpec::new(); 32];
            for i in 0..sc {
                stream_specs[i] = g3d::VertexStreamSpec {
                    va: p.streams[i].va,
                    size_bytes: p.streams[i].size_bytes,
                    stride: p.streams[i].stride,
                    divisor: p.streams[i].divisor,
                };
            }
            g3d::bind_vertex_streams_cached(pb, st, &stream_specs[..sc]);
            let mut attrib_pairs = [(0u32, 0u32); 16];
            for i in 0..ac {
                attrib_pairs[i] = (p.attribs[i].location, sanitize_attrib_fmt(p.attribs[i].packed_format));
            }
            g3d::bind_vertex_attribs_cached(pb, st, &attrib_pairs[..ac]);
        } else {
            for i in 0..sc {
                let s = &p.streams[i];
                if s.va != 0 && s.stride > 0 && s.size_bytes > 0 {
                    g3d::bind_vertex_stream(pb, i as u32, s.va, s.stride, s.divisor);
                    g3d::set_vertex_stream_size(pb, i as u32, s.size_bytes);
                }
            }
            for i in 0..ac {
                let a = &p.attribs[i];
                if a.location < 16 {
                    g3d::set_vertex_attrib(pb, a.location, sanitize_attrib_fmt(a.packed_format));
                }
            }
        }
        let inst = if p.instance_count == 0 { 1 } else { p.instance_count };
        if p.is_indexed != 0 && p.ib_va != 0 && p.ib_size > 0 {
            g3d::draw_indexed_instanced(
                pb,
                p.topology,
                p.ib_va,
                p.ib_size,
                p.index_format,
                p.first_elem,
                p.elem_count,
                inst,
                p.base_vertex,
                p.base_instance,
            );
        } else {
            g3d::draw_arrays_instanced(
                pb,
                p.topology,
                p.first_elem,
                p.elem_count,
                inst,
                p.base_instance,
            );
        }
        if !use_cache {
            g3d::invalidate_shader_caches_wfi(pb);
        }
        if pools_bound {
            st.mark_3d_drawn();
        } else {
            st.threed_since_compute = true;
        }
    } else {
        st.threed_since_compute = true;
    }
    if p.sem_va != 0 {
        g3d::semaphore_release_64_notify(pb, p.sem_va, p.sem_value);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_3d_draw_ex_stateful(
    out_words: *mut u32,
    max_words: usize,
    params: *const NnvDraw3dParams,
    state_cache: *mut NnvGrStateCache,
    tic_gen: u64,
    tsc_gen: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || params.is_null() {
        return NNV_ERR_INVALID_ARG;
    }
    let p = unsafe { &*params };
    if p.width == 0 || p.height == 0 || (p.sem_va != 0 && (p.sem_va & 7) != 0) {
        return NNV_ERR_INVALID_ARG;
    }
    if p.rt_count > 0 {
        let rt_cnt = (p.rt_count as usize).min(8);
        for i in 0..rt_cnt {
            let rt = &p.rts[i];
            if rt.va != 0 && rt.hw_fmt != 0 && rt.is_blocklinear != 0 && (rt.va & 511) != 0 {
                return NNV_ERR_INVALID_ARG;
            }
        }
    }
    let mut pb = PushBuf::new();
    if !state_cache.is_null() && state_cache_enabled_env() {
        let sc = unsafe { &mut *state_cache };
        let mut st = sc.to_g3d();
        encode_3d_draw_ex_inner(&mut pb, p, Some(&mut st), tic_gen, tsc_gen);
        sc.from_g3d(&st);
    } else {
        encode_3d_draw_ex_inner(&mut pb, p, None, tic_gen, tsc_gen);
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_3d_draw_ex_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    params: *const NnvDraw3dParams,
    out_word_count: *mut u32,
) -> i32 {
    nnv_ffi_encode_3d_draw_ex_stateful(
        out_words,
        max_words,
        params,
        core::ptr::null_mut(),
        0,
        0,
        out_word_count,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_ce_fill_2d_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    class_copy: u32,
    dst_va: u64,
    dst_pitch: u32,
    width_pixels: u32,
    height_rows: u32,
    bytes_per_pixel: u32,
    const_a: u32,
    const_b: u32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null()
        || width_pixels == 0
        || height_rows == 0
        || !matches!(bytes_per_pixel, 1 | 2 | 4 | 8)
        || (sem_va != 0 && (sem_va & 7) != 0)
    {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_COPY, class_copy);
    ce::fill_2d(
        &mut pb,
        dst_va,
        dst_pitch,
        width_pixels,
        height_rows,
        bytes_per_pixel,
        const_a,
        const_b,
        true,
    );
    if sem_va != 0 {
        ce::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_ce_copy_2d_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    class_copy: u32,
    src_va: u64,
    src_pitch: u32,
    dst_va: u64,
    dst_pitch: u32,
    row_bytes: u32,
    rows: u32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || row_bytes == 0 || rows == 0 || (sem_va != 0 && (sem_va & 7) != 0) {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_COPY, class_copy);
    ce::copy_2d(&mut pb, src_va, src_pitch, dst_va, dst_pitch, row_bytes, rows, true);
    if sem_va != 0 {
        ce::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_ce_copy_bl_pitch_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    class_copy: u32,
    src_va: u64,
    src_pitch: u32,
    src_is_bl: i32,
    src_height: u32,
    dst_va: u64,
    dst_pitch: u32,
    dst_is_bl: i32,
    dst_height: u32,
    row_bytes: u32,
    rows: u32,
    gob_h_log2: u32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || row_bytes == 0 || rows == 0 || (sem_va != 0 && (sem_va & 7) != 0) {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_COPY, class_copy);
    ce::copy_2d_layout(
        &mut pb,
        src_va,
        src_pitch,
        src_is_bl != 0,
        src_height,
        dst_va,
        dst_pitch,
        dst_is_bl != 0,
        dst_height,
        row_bytes,
        rows,
        gob_h_log2,
        true,
    );
    if sem_va != 0 {
        ce::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NnvCeBlCopyDesc {
    pub src_va: u64,
    pub src_pitch: u32,
    pub src_is_bl: i32,
    pub src_height: u32,
    pub _pad0: u32,
    pub dst_va: u64,
    pub dst_pitch: u32,
    pub dst_is_bl: i32,
    pub dst_height: u32,
    pub row_bytes: u32,
    pub rows: u32,
    pub gob_h_log2: u32,
    pub dst_gob_h_log2_plus1: u32,
    pub src_origin_x_bytes: u32,
    pub src_origin_y: u32,
    pub dst_origin_x_bytes: u32,
    pub dst_origin_y: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    class_copy: u32,
    descs: *const NnvCeBlCopyDesc,
    count: u32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || descs.is_null() || count == 0 || (sem_va != 0 && (sem_va & 7) != 0) {
        return NNV_ERR_INVALID_ARG;
    }
    let slice = unsafe { core::slice::from_raw_parts(descs, count as usize) };
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_COPY, class_copy);
    for (idx, d) in slice.iter().enumerate() {
        if d.row_bytes == 0 || d.rows == 0 {
            return NNV_ERR_INVALID_ARG;
        }
        let is_last = idx + 1 == slice.len();
        let src_gob_h_log2 = d.gob_h_log2;
        let dst_gob_h_log2 = if d.dst_gob_h_log2_plus1 > 0 {
            d.dst_gob_h_log2_plus1 - 1
        } else {
            d.gob_h_log2
        };
        ce::copy_2d_layout_subrect(
            &mut pb,
            d.src_va,
            d.src_pitch,
            d.src_is_bl != 0,
            d.src_height,
            src_gob_h_log2,
            d.src_origin_x_bytes,
            d.src_origin_y,
            d.dst_va,
            d.dst_pitch,
            d.dst_is_bl != 0,
            d.dst_height,
            dst_gob_h_log2,
            d.dst_origin_x_bytes,
            d.dst_origin_y,
            d.row_bytes,
            d.rows,
            is_last,
        );
    }
    if sem_va != 0 {
        ce::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_3d_pass_barrier(
    out_words: *mut u32,
    max_words: usize,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    g3d::pass_barrier(&mut pb);
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_ce_obj_copy_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    class_copy: u32,
    src_va: u64,
    dst_va: u64,
    len_bytes: u32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || (sem_va != 0 && (sem_va & 7) != 0) {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_COPY, class_copy);
    ce::copy_linear(&mut pb, src_va, dst_va, len_bytes, true);
    if sem_va != 0 {
        ce::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_ce_obj_fill_and_sem64(
    out_words: *mut u32,
    max_words: usize,
    class_copy: u32,
    dst_va: u64,
    len_bytes: u32,
    pattern: u32,
    sem_va: u64,
    sem_value: u64,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() || (len_bytes & 3) != 0 || (sem_va != 0 && (sem_va & 7) != 0) {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_COPY, class_copy);
    ce::fill_u32(&mut pb, dst_va, len_bytes, pattern, true);
    if sem_va != 0 {
        ce::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[allow(clippy::too_many_arguments)]
fn encode_compute_qmd3_inner(
    pb: &mut PushBuf,
    qmd_va: u64,
    class_compute: u32,
    class_3d: u32,
    slm_va: u64,
    slm_total_bytes: u64,
    slm_bytes_per_warp: u32,
    slm_bytes_per_tpc: u32,
    tic_pool_va: u64,
    tic_max_index: u32,
    tsc_pool_va: u64,
    tsc_max_index: u32,
    sem_va: u64,
    state: Option<&mut g3d::GrBatchState>,
    tic_gen: u64,
    tsc_gen: u64,
) {
    let use_cache = state.is_some();
    let mut local_state = g3d::GrBatchState::new();
    let st = match state {
        Some(s) => s,
        None => &mut local_state,
    };

    if slm_va != 0
        && slm_bytes_per_tpc > 0
        && class_3d != 0
        && slm_total_bytes > 0
        && slm_bytes_per_warp > 0
    {
        let compute_slm_cached = use_cache
            && st.compute_slm_va == slm_va
            && st.compute_slm_bytes_per_tpc == slm_bytes_per_tpc;
        let threed_slm_cached = use_cache
            && st.slm_va == slm_va
            && st.slm_total_bytes == slm_total_bytes
            && st.slm_bytes_per_warp == slm_bytes_per_warp;
        if !compute_slm_cached && !threed_slm_cached {
            if !use_cache || !st.initialized || st.class_3d != class_3d {
                pb.set_object(SUBCH_3D, class_3d);
            }
            g3d::set_shader_local_memory(pb, slm_va, slm_total_bytes, slm_bytes_per_warp);
        }
    }
    if use_cache {
        compute::init_compute_cached(pb, st, class_compute);
    } else {
        pb.set_object(SUBCH_COMPUTE, class_compute);
        compute::init_compute(pb, 8, 7, 16);
    }
    if tic_pool_va != 0 && tsc_pool_va != 0 && (tic_pool_va & 0xFFF) == 0 && (tsc_pool_va & 0xFFF) == 0 {
        if use_cache {
            compute::bind_tex_pools_cached(
                pb,
                st,
                tic_pool_va,
                tic_max_index,
                tic_gen,
                tsc_pool_va,
                tsc_max_index,
                tsc_gen,
            );
        } else {
            compute::bind_tex_pools(pb, tic_pool_va, tic_max_index, tsc_pool_va, tsc_max_index);
        }
    }
    if slm_va != 0 && slm_bytes_per_tpc > 0 {
        if use_cache {
            compute::set_shader_local_memory_cached(pb, st, slm_va, slm_bytes_per_tpc);
        } else {
            compute::set_shader_local_memory(pb, slm_va, slm_bytes_per_tpc as u64);
        }
    }
    compute::dispatch_qmd_ex(pb, qmd_va, compute_wfi_enabled_env());
    st.mark_compute_dispatched();
    if sem_va != 0 {
        gpfifo::wfi(pb, SUBCH_COMPUTE, true);
        gpfifo::non_stall_interrupt(pb, SUBCH_COMPUTE);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_patch_and_encode_compute_qmd3_stateful(
    qmd_words_inout: *mut u32,
    prog_va: u64,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    cb0_va: u64,
    cb0_size_bytes: u32,
    qmd_va: u64,
    class_compute: u32,
    class_3d: u32,
    slm_va: u64,
    slm_total_bytes: u64,
    slm_bytes_per_warp: u32,
    slm_bytes_per_tpc: u32,
    tic_pool_va: u64,
    tic_max_index: u32,
    tsc_pool_va: u64,
    tsc_max_index: u32,
    sem_va: u64,
    sem_value: u64,
    state_cache: *mut NnvGrStateCache,
    tic_gen: u64,
    tsc_gen: u64,
    out_words: *mut u32,
    max_words: usize,
    out_word_count: *mut u32,
) -> i32 {
    if qmd_words_inout.is_null() || out_words.is_null() || (qmd_va & 0xFF) != 0 {
        return NNV_ERR_INVALID_ARG;
    }
    if (cb0_size_bytes & 0xF) != 0 || (sem_va != 0 && (sem_va & 7) != 0) {
        return NNV_ERR_INVALID_ARG;
    }
    let qmd = unsafe { &mut *(qmd_words_inout as *mut [u32; 64]) };
    let sem_opt = if sem_va != 0 { Some((sem_va, sem_value)) } else { None };
    compute::qmd3_patch_launch(
        qmd,
        prog_va,
        [grid_x.max(1), grid_y.max(1), grid_z.max(1)],
        cb0_va,
        cb0_size_bytes,
        sem_opt,
    );
    let mut pb = PushBuf::new();
    if !state_cache.is_null() && state_cache_enabled_env() {
        let sc = unsafe { &mut *state_cache };
        let mut st = sc.to_g3d();
        encode_compute_qmd3_inner(
            &mut pb,
            qmd_va,
            class_compute,
            class_3d,
            slm_va,
            slm_total_bytes,
            slm_bytes_per_warp,
            slm_bytes_per_tpc,
            tic_pool_va,
            tic_max_index,
            tsc_pool_va,
            tsc_max_index,
            sem_va,
            Some(&mut st),
            tic_gen,
            tsc_gen,
        );
        sc.from_g3d(&st);
    } else {
        encode_compute_qmd3_inner(
            &mut pb,
            qmd_va,
            class_compute,
            class_3d,
            slm_va,
            slm_total_bytes,
            slm_bytes_per_warp,
            slm_bytes_per_tpc,
            tic_pool_va,
            tic_max_index,
            tsc_pool_va,
            tsc_max_index,
            sem_va,
            None,
            0,
            0,
        );
    }
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_patch_and_encode_compute_qmd3_ex(
    qmd_words_inout: *mut u32,
    prog_va: u64,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    cb0_va: u64,
    cb0_size_bytes: u32,
    qmd_va: u64,
    class_compute: u32,
    class_3d: u32,
    slm_va: u64,
    slm_total_bytes: u64,
    slm_bytes_per_warp: u32,
    slm_bytes_per_tpc: u32,
    tic_pool_va: u64,
    tic_max_index: u32,
    tsc_pool_va: u64,
    tsc_max_index: u32,
    sem_va: u64,
    sem_value: u64,
    out_words: *mut u32,
    max_words: usize,
    out_word_count: *mut u32,
) -> i32 {
    nnv_ffi_patch_and_encode_compute_qmd3_stateful(
        qmd_words_inout,
        prog_va,
        grid_x,
        grid_y,
        grid_z,
        cb0_va,
        cb0_size_bytes,
        qmd_va,
        class_compute,
        class_3d,
        slm_va,
        slm_total_bytes,
        slm_bytes_per_warp,
        slm_bytes_per_tpc,
        tic_pool_va,
        tic_max_index,
        tsc_pool_va,
        tsc_max_index,
        sem_va,
        sem_value,
        core::ptr::null_mut(),
        0,
        0,
        out_words,
        max_words,
        out_word_count,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_compute_barrier(
    out_words: *mut u32,
    max_words: usize,
    out_word_count: *mut u32,
) -> i32 {
    if out_words.is_null() {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    compute::memory_barrier(&mut pb);
    write_pb(&pb, out_words, max_words, out_word_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_patch_and_encode_compute_qmd3(
    qmd_words_inout: *mut u32,
    prog_va: u64,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    cb0_va: u64,
    cb0_size_bytes: u32,
    qmd_va: u64,
    class_compute: u32,
    slm_va: u64,
    slm_bytes_per_tpc: u32,
    tic_pool_va: u64,
    tic_max_index: u32,
    tsc_pool_va: u64,
    tsc_max_index: u32,
    sem_va: u64,
    sem_value: u64,
    out_words: *mut u32,
    max_words: usize,
    out_word_count: *mut u32,
) -> i32 {
    nnv_ffi_patch_and_encode_compute_qmd3_ex(
        qmd_words_inout,
        prog_va,
        grid_x,
        grid_y,
        grid_z,
        cb0_va,
        cb0_size_bytes,
        qmd_va,
        class_compute,
        0,
        slm_va,
        0,
        0,
        slm_bytes_per_tpc,
        tic_pool_va,
        tic_max_index,
        tsc_pool_va,
        tsc_max_index,
        sem_va,
        sem_value,
        out_words,
        max_words,
        out_word_count,
    )
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NnvTscParams {
    pub addr_u: u32,
    pub addr_v: u32,
    pub addr_w: u32,
    pub min_filter: u32,
    pub mag_filter: u32,
    pub mip_filter: u32,
    pub max_anisotropy: u32,
    pub normalized_coords: u32,
    pub compare_enable: u32,
    pub compare_func: u32,
    pub border_color: u32,
    pub reserved: u32,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NnvTicParams {
    pub class_3d: u32,
    pub mtl_pixel_format: u32,
    pub tex_kind: u32,
    pub nv_tex_type: u32,
    pub gpu_va: u64,
    pub pitch_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub depth_or_layers: u32,
    pub base_mip: u32,
    pub num_mips: u32,
    pub total_image_mips: u32,
    pub swizzle12: u32,
    pub sample_count: u32,
    pub gob_h_log2: u32,
    pub gob_d_log2: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_tsc(params: *const NnvTscParams, out_words8: *mut u32) -> i32 {
    if params.is_null() || out_words8.is_null() {
        return NNV_ERR_INVALID_ARG;
    }
    let p = unsafe { &*params };
    let words = tex::encode_tsc(&tex::TscParams {
        addr_u: p.addr_u,
        addr_v: p.addr_v,
        addr_w: p.addr_w,
        min_filter: p.min_filter,
        mag_filter: p.mag_filter,
        mip_filter: p.mip_filter,
        max_anisotropy: p.max_anisotropy,
        normalized_coords: p.normalized_coords,
        compare_enable: p.compare_enable,
        compare_func: p.compare_func,
        border_color: p.border_color,
        lod_min_clamp: p.lod_min_clamp,
        lod_max_clamp: p.lod_max_clamp,
    });
    unsafe {
        core::ptr::copy_nonoverlapping(words.as_ptr(), out_words8, 8);
    }
    NNV_OK
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_null_tic(
    class_3d: u32,
    zero_page_va: u64,
    out_words8: *mut u32,
) -> i32 {
    if out_words8.is_null() || (zero_page_va & 511) != 0 {
        return NNV_ERR_INVALID_ARG;
    }
    let words = tex::encode_null_tic(class_3d, zero_page_va);
    unsafe {
        core::ptr::copy_nonoverlapping(words.as_ptr(), out_words8, 8);
    }
    NNV_OK
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_tic(params: *const NnvTicParams, out_words8: *mut u32) -> i32 {
    if params.is_null() || out_words8.is_null() {
        return NNV_ERR_INVALID_ARG;
    }
    let p = unsafe { &*params };
    if p.tex_kind == tex::TEX_KIND_2D_PITCH && ((p.gpu_va & 31) != 0 || (p.pitch_bytes & 31) != 0) {
        return NNV_ERR_INVALID_ARG;
    }
    if p.tex_kind == tex::TEX_KIND_BLOCKLINEAR && (p.gpu_va & 511) != 0 {
        return NNV_ERR_INVALID_ARG;
    }
    let words = tex::encode_tic(&tex::TicParams {
        class_3d: p.class_3d,
        mtl_pixel_format: p.mtl_pixel_format,
        tex_kind: p.tex_kind,
        nv_tex_type: p.nv_tex_type,
        gpu_va: p.gpu_va,
        pitch_bytes: p.pitch_bytes,
        width: p.width,
        height: p.height,
        depth_or_layers: p.depth_or_layers,
        base_mip: p.base_mip,
        num_mips: p.num_mips,
        total_image_mips: p.total_image_mips,
        swizzle12: p.swizzle12,
        sample_count: p.sample_count,
        gob_h_log2: p.gob_h_log2,
        gob_d_log2: p.gob_d_log2,
    });
    unsafe {
        core::ptr::copy_nonoverlapping(words.as_ptr(), out_words8, 8);
    }
    NNV_OK
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_choose_gob_h_log2(height_rows: u32, max_log2: u32) -> u32 {
    tex::choose_gob_h_log2(height_rows, max_log2)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_bl_mip_level_layout(
    width_bytes: u32,
    height_rows: u32,
    depth_slices: u32,
    base_gob_h_log2: u32,
    base_gob_d_log2: u32,
    out_mip_gob_h_log2: *mut u32,
    out_mip_gob_d_log2: *mut u32,
    out_w_gobs: *mut u32,
    out_h_gobs_aligned: *mut u32,
) -> u64 {
    let (mip_h, mip_d, wg, hg, bytes) = tex::bl_mip_level_layout(
        width_bytes,
        height_rows,
        depth_slices,
        base_gob_h_log2,
        base_gob_d_log2,
    );
    unsafe {
        if !out_mip_gob_h_log2.is_null() {
            out_mip_gob_h_log2.write(mip_h);
        }
        if !out_mip_gob_d_log2.is_null() {
            out_mip_gob_d_log2.write(mip_d);
        }
        if !out_w_gobs.is_null() {
            out_w_gobs.write(wg);
        }
        if !out_h_gobs_aligned.is_null() {
            out_h_gobs_aligned.write(hg);
        }
    }
    bytes
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_gob_level_size_bytes(
    width_bytes: u32,
    height_rows: u32,
    depth_slices: u32,
) -> u64 {
    tex::gob_level_size_bytes(width_bytes, height_rows, depth_slices)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_pack_gob_turing_2d(
    src_linear: *const u8,
    src_row_pitch: u32,
    width_bytes: u32,
    height_rows: u32,
    dst_gob: *mut u8,
    dst_bytes: usize,
) -> i32 {
    if src_linear.is_null() || dst_gob.is_null() || width_bytes == 0 || height_rows == 0 {
        return NNV_ERR_INVALID_ARG;
    }
    let pitch = src_row_pitch as usize;
    let wb = width_bytes as usize;
    let hr = height_rows as usize;
    if pitch < wb {
        return NNV_ERR_INVALID_ARG;
    }
    let need = tex::gob_level_size_bytes(width_bytes, height_rows, 1) as usize;
    if dst_bytes < need {
        return NNV_ERR_INVALID_ARG;
    }
    let src_len = (hr - 1) * pitch + wb;
    let src_slice = unsafe { core::slice::from_raw_parts(src_linear, src_len) };
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_gob, need) };
    tex::pack_gob_turing_2d(src_slice, pitch, wb, hr, dst_slice);
    NNV_OK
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

pub struct NnvGopCePresenter {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    stop: Arc<AtomicBool>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    thread: Option<JoinHandle<()>>,
}

/// Start a dedicated background CE (`0xC7B5`) GOP hand-off thread when `fb-gpu=1` is active.
/// Takes ownership of `accel_connect` and `gop_connect` (closed on failure or stop).
/// Returns null immediately when `fb-gpu=0` (`gop_handoff_mode` returns `NotReady`).
#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_try_start_gop_ce_presenter(
    accel_connect: u32,
    gop_connect: u32,
    fence_slot: u32,
) -> *mut NnvGopCePresenter {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(AssertUnwindSafe(|| {
            if accel_connect == 0 && gop_connect == 0 {
                return core::ptr::null_mut();
            }
            let transport = IoKitNvidiaTransport::new(accel_connect, gop_connect);
            let mut dev = match NvidiaXnuDevice::open(transport) {
                Ok(d) => d,
                Err(_) => return core::ptr::null_mut(),
            };
            let mut session = match dev.begin_gop_ce_session(fence_slot) {
                Ok(s) => s,
                Err(_) => return core::ptr::null_mut(),
            };
            let stop = Arc::new(AtomicBool::new(false));
            let thread_stop = Arc::clone(&stop);
            let handle = match Builder::new()
                .name("nnv-gop-ce".to_string())
                .spawn(move || {
                    let _ = dev.run_gop_ce_present_loop(
                        &mut session,
                        100,
                        Duration::from_millis(500),
                        &thread_stop,
                        None,
                    );
                    dev.end_gop_ce_session(session);
                }) {
                Ok(h) => h,
                Err(_) => return core::ptr::null_mut(), // closure drop closes presentConn; clientClose reclaims BOs/channel
            };
            Box::into_raw(Box::new(NnvGopCePresenter {
                stop,
                thread: Some(handle),
            }))
        }))
        .unwrap_or(core::ptr::null_mut())
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (accel_connect, gop_connect, fence_slot);
        core::ptr::null_mut()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_gr_sem64_notify(
    class_3d: u32,
    sem_va: u64,
    sem_value: u64,
    out_words: *mut u32,
    cap: u32,
    out_count: *mut u32,
) -> i32 {
    if out_words.is_null() || class_3d == 0 || sem_va == 0 || (sem_va & 7) != 0 {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    pb.set_object(SUBCH_3D, class_3d);
    g3d::semaphore_release_64_notify(&mut pb, sem_va, sem_value);
    write_pb(&pb, out_words, cap as usize, out_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_encode_gpfifo_sem_acq_geq_64(
    sem_va: u64,
    sem_value: u64,
    out_words: *mut u32,
    cap: u32,
    out_count: *mut u32,
) -> i32 {
    if out_words.is_null() || sem_va == 0 || (sem_va & 7) != 0 {
        return NNV_ERR_INVALID_ARG;
    }
    let mut pb = PushBuf::new();
    gpfifo::semaphore_acquire_geq_64(&mut pb, SUBCH_3D, sem_va, sem_value);
    write_pb(&pb, out_words, cap as usize, out_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn nnv_ffi_stop_gop_ce_presenter(presenter: *mut NnvGopCePresenter) {
    if !presenter.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            let mut p = Box::from_raw(presenter);
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            {
                p.stop.store(true, Ordering::Release);
                if let Some(h) = p.thread.take() {
                    let _ = h.join();
                }
            }
            let _ = &mut p;
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_gr_sem64_notify_and_gpfifo_acq_geq_64() {
        let mut words = [0u32; 32];
        let mut count = 0u32;
        assert_eq!(
            nnv_ffi_encode_gr_sem64_notify(0xC797, 0x1_0000_0000, 42, words.as_mut_ptr(), 32, &mut count),
            NNV_OK
        );
        // set_object (2) + set_reference (2) + 2x report_sem (12) + single trailing WFI (2) + notify (2) = 20
        assert_eq!(count, 20);
        assert_eq!(words[1], 0xC797);

        let mut acq = [0u32; 16];
        let mut acq_cnt = 0u32;
        assert_eq!(
            nnv_ffi_encode_gpfifo_sem_acq_geq_64(0x1_0000_0040, 99, acq.as_mut_ptr(), 16, &mut acq_cnt),
            NNV_OK
        );
        assert_eq!(acq_cnt, 6);
        assert_eq!(acq[1], 0x0000_0040);
        assert_eq!(acq[2], 0x1);
        assert_eq!(acq[3], 99);
        assert_eq!(acq[4], 0);
        assert_eq!(acq[5], gpfifo::SEM_OP_ACQ_STRICT_GEQ | gpfifo::SEM_PAYLOAD_SIZE_64BIT);

        // Unaligned VA rejected
        assert_eq!(
            nnv_ffi_encode_gpfifo_sem_acq_geq_64(0x1_0000_0004, 1, acq.as_mut_ptr(), 16, &mut acq_cnt),
            NNV_ERR_INVALID_ARG
        );
    }

    #[test]
    fn draw_ex_stateful_skips_redundant_init_and_invalidates() {
        let mut p: NnvDraw3dParams = unsafe { core::mem::zeroed() };
        p.class_3d = 0xC797;
        p.width = 64;
        p.height = 64;
        p.rt_count = 1;
        p.rts[0].va = 0x2_0000_0000;
        p.rts[0].pitch_bytes = 256;
        p.rts[0].width = 64;
        p.rts[0].height = 64;
        p.rts[0].hw_fmt = 0xCF;
        p.rts[0].write_mask = 0xF;
        p.vs_sph_va = 0x3_0000_0000;
        p.vs_gprs = 16;
        p.vs_code_bytes = 512;
        p.fs_sph_va = 0x3_0000_1000;
        p.fs_gprs = 24;
        p.fs_code_bytes = 768;
        p.topology = g3d::BEGIN_OP_TRIANGLES;
        p.elem_count = 3;
        p.tic_pool_va = 0x4_0000_0000;
        p.tic_max_index = 1023;
        p.tsc_pool_va = 0x4_0010_0000;
        p.tsc_max_index = 127;

        let mut cache = NnvGrStateCache::default();
        let mut w1 = [0u32; 1024];
        let mut c1 = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(w1.as_mut_ptr(), w1.len(), &p, &mut cache, 1, 1, &mut c1),
            NNV_OK
        );
        let s1 = &w1[..c1 as usize];
        let hdr_inval_wfi = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_SHADER_CACHES, 1);
        let hdr_set_obj = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, 0x0000, 1);
        let hdr_tic_pool = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_TEX_HEADER_POOL_A, 3);
        let hdr_tic_inv = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 1);
        let hdr_tsc_inv = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_SAMPLER_CACHE_NO_WFI, 1);
        let hdr_vs = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_PIPELINE_SHADER_BASE + g3d::SHADER_SLOT_VS * 64, 1);
        let hdr_fs = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_PIPELINE_SHADER_BASE + g3d::SHADER_SLOT_FS * 64, 1);
        assert!(s1.contains(&hdr_set_obj));
        assert_eq!(s1.iter().filter(|&&w| w == hdr_inval_wfi).count(), 1); // only in init_minimal_state, not trailing
        assert!(s1.contains(&hdr_tic_pool));
        assert!(s1.contains(&hdr_vs));
        assert!(s1.contains(&hdr_fs));

        // Second draw with identical state skips init, WFI, pools, invalidates, and shader binds.
        let mut w2 = [0u32; 1024];
        let mut c2 = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(w2.as_mut_ptr(), w2.len(), &p, &mut cache, 1, 1, &mut c2),
            NNV_OK
        );
        let s2 = &w2[..c2 as usize];
        assert!(c2 < c1, "cached draw ({c2}) should be much smaller than initial draw ({c1})");
        assert!(!s2.contains(&hdr_set_obj));
        assert!(!s2.contains(&hdr_inval_wfi));
        assert!(!s2.contains(&hdr_tic_pool));
        assert!(!s2.contains(&hdr_tic_inv));
        assert!(!s2.contains(&hdr_tsc_inv));
        assert!(!s2.contains(&hdr_vs));
        assert!(!s2.contains(&hdr_fs));

        // Third draw changes only FS and tic_gen -> updates FS + TIC cache only.
        p.fs_sph_va = 0x3_0000_2000;
        let mut w3 = [0u32; 1024];
        let mut c3 = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(w3.as_mut_ptr(), w3.len(), &p, &mut cache, 2, 1, &mut c3),
            NNV_OK
        );
        let s3 = &w3[..c3 as usize];
        assert!(!s3.contains(&hdr_set_obj));
        assert!(!s3.contains(&hdr_inval_wfi));
        assert!(!s3.contains(&hdr_tic_pool));
        assert!(s3.contains(&hdr_tic_inv));
        assert!(!s3.contains(&hdr_tsc_inv));
        assert!(!s3.contains(&hdr_vs));
        assert!(s3.contains(&hdr_fs));
    }

    #[test]
    fn compute_qmd3_ex_omits_wfi_without_sem_and_barrier_encodes_wfi() {
        let mut qmd = [0u32; 64];
        let mut words = [0u32; 128];
        let mut count = 0u32;
        assert_eq!(
            nnv_ffi_patch_and_encode_compute_qmd3_ex(
                qmd.as_mut_ptr(),
                0x2_0000_0000,
                4,
                1,
                1,
                0x2_0001_0000,
                4096,
                0x2_0002_0000,
                0xC7C0,
                0xC797,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                words.as_mut_ptr(),
                words.len(),
                &mut count,
            ),
            NNV_OK
        );
        let slice = &words[..count as usize];
        let hdr_wfi = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COMPUTE, compute::WAIT_FOR_IDLE, 1);
        assert!(!slice.contains(&hdr_wfi));

        let mut bar = [0u32; 8];
        let mut bcnt = 0u32;
        assert_eq!(nnv_ffi_encode_compute_barrier(bar.as_mut_ptr(), bar.len(), &mut bcnt), NNV_OK);
        assert_eq!(bcnt, 4);
        assert_eq!(bar[0], hdr_wfi);
        assert_eq!(bar[1], 0);
    }

    #[test]
    fn set_priority_ffi_null_guard_and_graceful_fallback() {
        assert_eq!(
            nnv_ffi_set_priority(core::ptr::null_mut(), 0xFFFF_FFFF, 2, 0, core::ptr::null_mut(), core::ptr::null_mut()),
            NNV_ERR_INVALID_ARG
        );
        let mut dummy = NnvDeviceHandle { _unused: 0 };
        let mut applied_p = 0u32;
        let mut applied_t = 0u32;
        assert_eq!(
            nnv_ffi_set_priority(&mut dummy, 0xFFFF_FFFF, 2, 500, &mut applied_p, &mut applied_t),
            NNV_OK
        );
        assert_eq!(applied_p, 2);
        assert_eq!(applied_t, 500);
    }

    #[test]
    fn draw_ex_clear_temporarily_enables_full_write_mask_and_restores() {
        let mut p: NnvDraw3dParams = unsafe { core::mem::zeroed() };
        p.class_3d = 0xC797;
        p.width = 64;
        p.height = 64;
        p.rt_count = 1;
        p.rts[0].va = 0x2_0000_0000;
        p.rts[0].pitch_bytes = 256;
        p.rts[0].width = 64;
        p.rts[0].height = 64;
        p.rts[0].hw_fmt = 0xCF;
        p.rts[0].write_mask = 0x7; // RGB only (no alpha)
        p.rts[0].do_clear = 1;
        p.rts[0].clear_rgba = [0.1, 0.2, 0.3, 1.0];

        let mut words = [0u32; 512];
        let mut count = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_and_sem64(words.as_mut_ptr(), words.len(), &p, &mut count),
            NNV_OK
        );
        let slice = &words[..count as usize];
        let hdr_ct_write0 = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_CT_WRITE_BASE, 1);
        let hdr_clear = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::CLEAR_SURFACE, 1);
        let full_mask = 1 | (1 << 4) | (1 << 8) | (1 << 12);
        let rgb_mask = 1 | (1 << 4) | (1 << 8);
        let mut masks = Vec::new();
        let mut clear_pos = None;
        for i in 0..slice.len().saturating_sub(1) {
            if slice[i] == hdr_ct_write0 {
                masks.push((i, slice[i + 1]));
            }
            if slice[i] == hdr_clear {
                clear_pos = Some(i);
            }
        }
        let cpos = clear_pos.expect("expected CLEAR_SURFACE");
        assert!(masks.iter().any(|&(pos, val)| pos < cpos && val == full_mask));
        assert!(masks.iter().any(|&(pos, val)| pos > cpos && val == rgb_mask));
    }

    #[test]
    fn ffi_struct_layout_and_zero_init_compat() {
        let zeroed: NnvGrStateCache = unsafe { core::mem::zeroed() };
        assert_eq!(zeroed, NnvGrStateCache::default());
        assert_eq!(core::mem::size_of::<NnvCachedColorTarget>(), 88);
        assert_eq!(core::mem::size_of::<NnvCachedZtTarget>(), 32);
        assert_eq!(core::mem::size_of::<NnvCachedDepthStencil>(), 80);
        assert_eq!(core::mem::size_of::<NnvGrStateCache>(), 1992);
        assert_eq!(core::mem::align_of::<NnvGrStateCache>(), 8);
        assert_eq!(core::mem::size_of::<NnvColorTargetDesc>(), 112);
        assert_eq!(core::mem::size_of::<NnvCeBlCopyDesc>(), 80);
        let st = zeroed.to_g3d();
        let mut rt = NnvGrStateCache::default();
        rt.from_g3d(&st);
        assert_eq!(rt, zeroed);
    }

    #[test]
    fn ffi_blocklinear_color_target_and_gob_layout_helpers() {
        assert_eq!(nnv_ffi_choose_gob_h_log2(1080, 4), 4);
        assert_eq!(nnv_ffi_choose_gob_h_log2(64, 4), 3);
        assert_eq!(nnv_ffi_choose_gob_h_log2(8, 4), 0);

        let mut mip_h = 0u32;
        let mut mip_d = 0u32;
        let mut wg = 0u32;
        let mut hg = 0u32;
        let bytes = nnv_ffi_bl_mip_level_layout(1024, 100, 1, 4, 0, &mut mip_h, &mut mip_d, &mut wg, &mut hg);
        assert_eq!((mip_h, mip_d, wg, hg, bytes), (4, 0, 16, 16, 131_072));
        assert_eq!(
            nnv_ffi_bl_mip_level_layout(512, 50, 1, 4, 0, core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut()),
            32_768
        );

        let mut p: NnvDraw3dParams = unsafe { core::mem::zeroed() };
        p.class_3d = 0xC797;
        p.width = 250;
        p.height = 100;
        p.rt_count = 1;
        p.rts[0].va = 0x2_0000_0200;
        p.rts[0].width = 250;
        p.rts[0].height = 100;
        p.rts[0].hw_fmt = g3d::FMT_RGBA8_UNORM;
        p.rts[0].write_mask = 0xF;
        p.rts[0].is_blocklinear = 1;
        p.rts[0].gob_h_log2 = 4;
        p.rts[0].gob_d_log2 = 0;
        p.rts[0].is_3d = 0;
        p.rts[0].width_el = 256;
        p.rts[0].height_aligned = 128;
        p.rts[0].array_pitch_dwords = 131_072 >> 2;
        p.rts[0].layer_index = 2;

        let mut cache = NnvGrStateCache::default();
        let mut words = [0u32; 512];
        let mut count = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(words.as_mut_ptr(), words.len(), &p, &mut cache, 1, 1, &mut count),
            NNV_OK
        );
        let s = &words[..count as usize];
        let rt0_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_COLOR_TARGET_A_BASE, 9);
        let pos = s.iter().position(|&w| w == rt0_hdr).expect("expected SET_COLOR_TARGET(0)");
        assert_eq!(s[pos + 1], 2);
        assert_eq!(s[pos + 2], 0x0000_0200);
        assert_eq!(s[pos + 3], 256); // width_el
        assert_eq!(s[pos + 4], 128); // height_aligned
        assert_eq!(s[pos + 5], g3d::FMT_RGBA8_UNORM);
        assert_eq!(s[pos + 6], 4 << 4); // MEMORY_LAYOUT_BLOCKLINEAR (bit 12 = 0), gob_h_log2 = 4
        assert_eq!(s[pos + 7], 3); // layer_index + 1
        assert_eq!(s[pos + 8], 131_072 >> 2);
        assert_eq!(s[pos + 9], 2);

        // Unaligned blocklinear VA must return NNV_ERR_INVALID_ARG.
        p.rts[0].va = 0x2_0000_0100;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(words.as_mut_ptr(), words.len(), &p, &mut cache, 1, 1, &mut count),
            NNV_ERR_INVALID_ARG
        );
    }

    #[test]
    fn ffi_ce_subrect_bl_copy_and_legacy_zero_init_fallback() {
        // Legacy zero-initialized desc with dst_gob_h_log2_plus1 == 0 falls back to gob_h_log2.
        let mut legacy = NnvCeBlCopyDesc::default();
        legacy.src_va = 0x1_0000_0000;
        legacy.src_pitch = 1024;
        legacy.src_is_bl = 1;
        legacy.src_height = 128;
        legacy.dst_va = 0x2_0000_0000;
        legacy.dst_pitch = 1024;
        legacy.dst_is_bl = 1;
        legacy.dst_height = 128;
        legacy.row_bytes = 512;
        legacy.rows = 64;
        legacy.gob_h_log2 = 3;

        let mut words = [0u32; 128];
        let mut count = 0u32;
        assert_eq!(
            nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                words.as_mut_ptr(),
                words.len(),
                0xC7B5,
                &legacy,
                1,
                0,
                0,
                &mut count,
            ),
            NNV_OK
        );
        let s = &words[..count as usize];
        let src_blk_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COPY, ce::SET_SRC_BLOCK_SIZE, 5);
        let dst_blk_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COPY, ce::SET_DST_BLOCK_SIZE, 5);
        assert!(s.windows(2).any(|w| w[0] == src_blk_hdr && w[1] == ((3 << 4) | (ce::GOB_HEIGHT_FERMI_8 << 12))));
        assert!(s.windows(2).any(|w| w[0] == dst_blk_hdr && w[1] == ((3 << 4) | (ce::GOB_HEIGHT_FERMI_8 << 12))));

        // Subrect copy with independent src gob_h_log2=4 and dst_gob_h_log2_plus1=2 (dst_gob_h_log2=1) + origins.
        let mut sub = legacy;
        sub.gob_h_log2 = 4;
        sub.dst_gob_h_log2_plus1 = 2; // dst_gob_h_log2 = 1
        sub.src_origin_x_bytes = 64;
        sub.src_origin_y = 24;
        sub.dst_origin_x_bytes = 128;
        sub.dst_origin_y = 8;

        let mut words2 = [0u32; 128];
        let mut count2 = 0u32;
        assert_eq!(
            nnv_ffi_encode_ce_copy_bl_pitch_batch_and_sem64(
                words2.as_mut_ptr(),
                words2.len(),
                0xC7B5,
                &sub,
                1,
                0,
                0,
                &mut count2,
            ),
            NNV_OK
        );
        let s2 = &words2[..count2 as usize];
        let src_org_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COPY, ce::SRC_ORIGIN_X, 2);
        let dst_org_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COPY, ce::DST_ORIGIN_X, 2);
        assert!(s2.windows(2).any(|w| w[0] == src_blk_hdr && w[1] == ((4 << 4) | (ce::GOB_HEIGHT_FERMI_8 << 12))));
        assert!(s2.windows(2).any(|w| w[0] == dst_blk_hdr && w[1] == ((1 << 4) | (ce::GOB_HEIGHT_FERMI_8 << 12))));
        assert!(s2.windows(3).any(|w| w[0] == src_org_hdr && w[1] == 64 && w[2] == 24));
        assert!(s2.windows(3).any(|w| w[0] == dst_org_hdr && w[1] == 128 && w[2] == 8));
    }

    #[test]
    fn ffi_stateful_3d_full_dirty_skip_and_attrib_deactivation() {
        let mut p: NnvDraw3dParams = unsafe { core::mem::zeroed() };
        p.class_3d = 0xC797;
        p.width = 128;
        p.height = 128;
        p.rt_count = 1;
        p.rts[0].va = 0x2_0000_0000;
        p.rts[0].width = 128;
        p.rts[0].height = 128;
        p.rts[0].hw_fmt = g3d::FMT_BGRA8_UNORM;
        p.rts[0].write_mask = 0xF;
        p.rts[0].is_blocklinear = 1;
        p.rts[0].gob_h_log2 = 4;
        p.rts[0].width_el = 128;
        p.rts[0].height_aligned = 128;
        p.rts[0].blend_enable = 1;
        p.zt.va = 0x2_1000_0000;
        p.zt.width_el = 128;
        p.zt.height = 128;
        p.zt.hw_zt_fmt = g3d::ZT_FMT_ZF32;
        p.zt.gob_h_log2 = 4;
        p.ds.depth_test_enable = 1;
        p.ds.depth_write_enable = 1;
        p.ds.depth_compare_func = 1;
        p.vs_sph_va = 0x3_0000_0000;
        p.vs_gprs = 16;
        p.vs_code_bytes = 512;
        p.fs_sph_va = 0x3_0000_1000;
        p.fs_gprs = 16;
        p.fs_code_bytes = 512;
        p.stream_count = 2;
        p.streams[0] = NnvVertexStreamDesc { va: 0x5_0000_0000, size_bytes: 4096, stride: 16, divisor: 0 };
        p.streams[1] = NnvVertexStreamDesc { va: 0x5_0001_0000, size_bytes: 4096, stride: 16, divisor: 0 };
        p.attrib_count = 4;
        p.attribs[0] = NnvVertexAttribDesc { location: 0, packed_format: 0x3820_0000 };
        p.attribs[1] = NnvVertexAttribDesc { location: 1, packed_format: 0x3820_0080 };
        p.attribs[2] = NnvVertexAttribDesc { location: 2, packed_format: 0x3820_0001 };
        p.attribs[3] = NnvVertexAttribDesc { location: 3, packed_format: 0x3820_0081 };
        p.topology = g3d::BEGIN_OP_TRIANGLES;
        p.elem_count = 6;

        let mut cache = NnvGrStateCache::default();
        let mut w1 = [0u32; 1024];
        let mut c1 = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(w1.as_mut_ptr(), w1.len(), &p, &mut cache, 1, 1, &mut c1),
            NNV_OK
        );
        // Slots 1..7 were disabled once inside init_minimal_state (full 9-dword NVK null target), NOT re-disabled by draw loop.
        let s1 = &w1[..c1 as usize];
        for slot in 1..8u32 {
            let dis_hdr9 = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_COLOR_TARGET_A_BASE + slot * 64, 9);
            assert_eq!(s1.iter().filter(|&&w| w == dis_hdr9).count(), 1);
        }

        // 2nd draw in same pass with identical state: emits ONLY the draw_arrays_instanced words (17 dwords)!
        let mut w2 = [0u32; 1024];
        let mut c2 = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(w2.as_mut_ptr(), w2.len(), &p, &mut cache, 1, 1, &mut c2),
            NNV_OK
        );
        assert!(c1 > 200);
        assert!(c2 <= 20, "expected <= 20 dwords for identical 2nd draw, got {c2} (c1={c1})");
        let s2 = &w2[..c2 as usize];
        for slot in 0..8u32 {
            let rt_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_COLOR_TARGET_A_BASE + slot * 64, 9);
            let dis_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_COLOR_TARGET_A_BASE + slot * 64 + 0x10, 1);
            assert!(!s2.contains(&rt_hdr));
            assert!(!s2.contains(&dis_hdr));
        }

        // 3rd draw switches to 1 stream & 2 attribs {0, 1}: deactivates stream 1 and attribs 2 & 3.
        p.stream_count = 1;
        p.attrib_count = 2;
        let mut w3 = [0u32; 1024];
        let mut c3 = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(w3.as_mut_ptr(), w3.len(), &p, &mut cache, 1, 1, &mut c3),
            NNV_OK
        );
        let s3 = &w3[..c3 as usize];
        let attr0_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_ATTRIBUTE_A_BASE, 1);
        let attr2_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_ATTRIBUTE_A_BASE + 2 * 4, 1);
        let attr3_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_ATTRIBUTE_A_BASE + 3 * 4, 1);
        let strm1_dis = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_STREAM_A_FORMAT_BASE + 16, 1);
        let strm1_sz = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, 0x0600 + 8, 2);
        assert!(!s3.contains(&attr0_hdr));
        assert!(s3.windows(2).any(|w| w[0] == attr2_hdr && w[1] == g3d::VERTEX_ATTRIB_INACTIVE));
        assert!(s3.windows(2).any(|w| w[0] == attr3_hdr && w[1] == g3d::VERTEX_ATTRIB_INACTIVE));
        assert!(s3.windows(2).any(|w| w[0] == strm1_dis && w[1] == 0));
        assert!(s3.windows(3).any(|w| w[0] == strm1_sz && w[1] == 0 && w[2] == 0));
    }

    #[test]
    fn ffi_compute_qmd3_stateful_skips_init_and_tic_invalidate() {
        let mut qmd = [0u32; 64];
        let mut cache = NnvGrStateCache::default();
        let mut w1 = [0u32; 128];
        let mut c1 = 0u32;
        assert_eq!(
            nnv_ffi_patch_and_encode_compute_qmd3_stateful(
                qmd.as_mut_ptr(),
                0x2_0000_0000,
                8,
                1,
                1,
                0x2_0001_0000,
                4096,
                0x2_0002_0000,
                0xC7C0,
                0xC797,
                0x2_0010_0000,
                0x40_0000,
                0x1000,
                0x2_0000,
                0x4_0000_0000,
                1023,
                0x4_0010_0000,
                127,
                0,
                0,
                &mut cache,
                1,
                1,
                w1.as_mut_ptr(),
                w1.len(),
                &mut c1,
            ),
            NNV_OK
        );
        let s1 = &w1[..c1 as usize];
        let hdr_set_obj = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COMPUTE, 0x0000, 1);
        let hdr_smem_win = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COMPUTE, compute::SET_SHADER_SHARED_MEMORY_WINDOW_A, 2);
        let hdr_tic_pool = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COMPUTE, compute::SET_TEX_HEADER_POOL_A, 3);
        let hdr_tic_inv = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COMPUTE, compute::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 1);
        let hdr_tsc_inv = pushbuf_nvidia::mthd_hdr_inc(SUBCH_COMPUTE, compute::INVALIDATE_SAMPLER_CACHE_NO_WFI, 1);
        assert!(s1.contains(&hdr_set_obj));
        assert!(s1.contains(&hdr_smem_win));
        assert!(s1.contains(&hdr_tic_pool));
        assert!(s1.contains(&hdr_tic_inv));
        assert!(s1.contains(&hdr_tsc_inv));
        assert_eq!(cache.compute_initialized, 1);
        assert_eq!(cache.compute_tic_gen, 1);
        assert_eq!(cache.compute_tsc_gen, 1);

        // 2nd dispatch with unchanged pools, SLM, and generations skips init_compute & invalidates!
        let mut w2 = [0u32; 128];
        let mut c2 = 0u32;
        assert_eq!(
            nnv_ffi_patch_and_encode_compute_qmd3_stateful(
                qmd.as_mut_ptr(),
                0x2_0000_0000,
                16,
                1,
                1,
                0x2_0001_1000,
                4096,
                0x2_0002_0100,
                0xC7C0,
                0xC797,
                0x2_0010_0000,
                0x40_0000,
                0x1000,
                0x2_0000,
                0x4_0000_0000,
                1023,
                0x4_0010_0000,
                127,
                0,
                0,
                &mut cache,
                1,
                1,
                w2.as_mut_ptr(),
                w2.len(),
                &mut c2,
            ),
            NNV_OK
        );
        let s2 = &w2[..c2 as usize];
        assert_eq!(c2, 5, "expected 5 dwords for cached compute QMD dispatch, got {c2}");
        assert!(!s2.contains(&hdr_set_obj));
        assert!(!s2.contains(&hdr_smem_win));
        assert!(!s2.contains(&hdr_tic_pool));
        assert!(!s2.contains(&hdr_tic_inv));
        assert!(!s2.contains(&hdr_tsc_inv));

        // 3rd dispatch bumps tic_gen -> emits TIC invalidates only, still no init_compute or TSC invalidate.
        let mut w3 = [0u32; 128];
        let mut c3 = 0u32;
        assert_eq!(
            nnv_ffi_patch_and_encode_compute_qmd3_stateful(
                qmd.as_mut_ptr(),
                0x2_0000_0000,
                16,
                1,
                1,
                0x2_0001_2000,
                4096,
                0x2_0002_0200,
                0xC7C0,
                0xC797,
                0x2_0010_0000,
                0x40_0000,
                0x1000,
                0x2_0000,
                0x4_0000_0000,
                1023,
                0x4_0010_0000,
                127,
                0,
                0,
                &mut cache,
                2,
                1,
                w3.as_mut_ptr(),
                w3.len(),
                &mut c3,
            ),
            NNV_OK
        );
        let s3 = &w3[..c3 as usize];
        assert!(!s3.contains(&hdr_set_obj));
        assert!(!s3.contains(&hdr_smem_win));
        assert!(!s3.contains(&hdr_tic_pool));
        assert!(s3.contains(&hdr_tic_inv));
        assert!(!s3.contains(&hdr_tsc_inv));
    }

    #[test]
    fn ffi_compute_to_3d_interop_preserves_flag_across_clears_and_resyncs_slm_and_shader_caches() {
        let mut qmd = [0u32; 64];
        let mut cache = NnvGrStateCache::default();
        let mut wc = [0u32; 256];
        let mut cc = 0u32;
        assert_eq!(
            nnv_ffi_patch_and_encode_compute_qmd3_stateful(
                qmd.as_mut_ptr(),
                0x2_0000_0000,
                8,
                1,
                1,
                0x2_0001_0000,
                4096,
                0x2_0002_0000,
                0xC7C0,
                0xC797,
                0x2_0010_0000,
                0x40_0000,
                0x1000,
                0x2_0000,
                0x4_0000_0000,
                1023,
                0x4_0010_0000,
                127,
                0,
                0,
                &mut cache,
                1,
                1,
                wc.as_mut_ptr(),
                wc.len(),
                &mut cc,
            ),
            NNV_OK
        );
        // Compute dispatch MUST clear cached 3D slm_va and mark compute_since_3d = 1.
        assert_eq!(cache.compute_since_3d, 1);
        assert_eq!(cache.slm_va, 0);

        // Pretend 3D was already initialized on the channel with matching pools/gens so only
        // compute_since_3d triggers cache invalidations.
        cache.initialized = 1;
        cache.class_3d = 0xC797;
        cache.tic_pool_va = 0x4_0000_0000;
        cache.tic_max_index = 1023;
        cache.tic_gen = 1;
        cache.tsc_pool_va = 0x4_0010_0000;
        cache.tsc_max_index = 127;
        cache.tsc_gen = 1;

        // Clear-only 3D call (preClr/clrP/cp with tic_pool_va == 0, elem_count == 0) MUST NOT clear compute_since_3d!
        let mut clr: NnvDraw3dParams = unsafe { core::mem::zeroed() };
        clr.class_3d = 0xC797;
        clr.width = 64;
        clr.height = 64;
        clr.rt_count = 1;
        clr.rts[0].va = 0x2_0000_0000;
        clr.rts[0].pitch_bytes = 256;
        clr.rts[0].width = 64;
        clr.rts[0].height = 64;
        clr.rts[0].hw_fmt = g3d::FMT_BGRA8_UNORM;
        clr.rts[0].write_mask = 0xF;
        clr.rts[0].do_clear = 1;

        let mut w_clr = [0u32; 2048];
        let mut c_clr = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(w_clr.as_mut_ptr(), w_clr.len(), &clr, &mut cache, 1, 1, &mut c_clr),
            NNV_OK
        );
        assert_eq!(cache.compute_since_3d, 1, "clear-only pass must preserve compute_since_3d");

        // Real 3D draw with pools bound: emits 3D SLM re-sync, TIC/TSC invalidation, and
        // INVALIDATE_SHADER_CACHES_NO_WFI ((1<<0)|(1<<4)|(1<<12)), then clears compute_since_3d = 0.
        let mut p = clr;
        p.rts[0].do_clear = 0;
        p.tic_pool_va = 0x4_0000_0000;
        p.tic_max_index = 1023;
        p.tsc_pool_va = 0x4_0010_0000;
        p.tsc_max_index = 127;
        p.slm_va = 0x2_0010_0000;
        p.slm_total_bytes = 0x40_0000;
        p.slm_bytes_per_warp = 0x1000;
        p.vs_sph_va = 0x3_0000_0000;
        p.vs_gprs = 16;
        p.vs_code_bytes = 256;
        p.fs_sph_va = 0x3_0000_1000;
        p.fs_gprs = 16;
        p.fs_code_bytes = 256;
        p.topology = g3d::BEGIN_OP_TRIANGLES;
        p.elem_count = 3;

        let mut w_draw = [0u32; 2048];
        let mut c_draw = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(w_draw.as_mut_ptr(), w_draw.len(), &p, &mut cache, 1, 1, &mut c_draw),
            NNV_OK
        );
        let sd = &w_draw[..c_draw as usize];
        let hdr_slm = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_SHADER_LOCAL_MEMORY_A, 5);
        let hdr_tic_inv = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 1);
        let hdr_tsc_inv = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_SAMPLER_CACHE_NO_WFI, 1);
        let hdr_sh_inv = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_SHADER_CACHES_NO_WFI, 1);
        assert!(sd.contains(&hdr_slm), "3D draw after compute must re-emit 3D SLM");
        assert!(sd.contains(&hdr_tic_inv), "3D draw after compute must invalidate TIC");
        assert!(sd.contains(&hdr_tsc_inv), "3D draw after compute must invalidate TSC");
        assert!(
            sd.windows(2).any(|w| w[0] == hdr_sh_inv && w[1] == ((1 << 0) | (1 << 4) | (1 << 12))),
            "3D draw after compute must emit INVALIDATE_SHADER_CACHES_NO_WFI"
        );
        assert_eq!(cache.compute_since_3d, 0);
        assert_eq!(cache.slm_va, 0x2_0010_0000);
    }

    #[test]
    fn ffi_seeded_batch_worst_case_reset_and_unbound_stream_attrib_guard() {
        let mut cache = NnvGrStateCache::default();
        cache.initialized = 1;
        cache.class_3d = 0xC797;
        cache.slm_va = 0;
        cache.depth_bias_valid = 1;
        cache.depth_bias = [0xFFFF_FFFF; 3];
        for i in 0..8 {
            cache.rts[i].flags = RT_FLAG_ACTIVE;
        }
        cache.stream_active_mask = 0xFFFF_FFFF;
        for i in 0..32 {
            cache.streams[i].va = u64::MAX;
        }
        cache.attrib_active_mask = 0xFFFF;
        cache.attribs = [0xFFFF_FFFF; 16];

        let mut p: NnvDraw3dParams = unsafe { core::mem::zeroed() };
        p.class_3d = 0xC797;
        p.width = 128;
        p.height = 128;
        p.rt_count = 1;
        p.rts[0].va = 0x2_0000_0000;
        p.rts[0].pitch_bytes = 512;
        p.rts[0].width = 128;
        p.rts[0].height = 128;
        p.rts[0].hw_fmt = g3d::FMT_BGRA8_UNORM;
        p.rts[0].write_mask = 0xF;
        p.slm_va = 0x2_0010_0000;
        p.slm_total_bytes = 0x40_0000;
        p.slm_bytes_per_warp = 0x1000;
        p.vs_sph_va = 0x3_0000_0000;
        p.vs_gprs = 16;
        p.vs_code_bytes = 256;
        p.fs_sph_va = 0x3_0000_1000;
        p.fs_gprs = 16;
        p.fs_code_bytes = 256;
        // Stream 0 valid, stream 1 unbound (va == 0), stream 2 out of stream_count range.
        p.stream_count = 2;
        p.streams[0] = NnvVertexStreamDesc {
            va: 0x5_0000_0000,
            size_bytes: 1024,
            stride: 16,
            divisor: 0,
        };
        p.streams[1] = NnvVertexStreamDesc {
            va: 0,
            size_bytes: 0,
            stride: 16,
            divisor: 0,
        };
        p.attrib_count = 3;
        p.attribs[0] = NnvVertexAttribDesc { location: 0, packed_format: 0x3820_0000 }; // stream 0 (active)
        p.attribs[1] = NnvVertexAttribDesc { location: 1, packed_format: 0x3820_0001 }; // stream 1 (unbound -> inactive!)
        p.attribs[2] = NnvVertexAttribDesc { location: 2, packed_format: 0x3820_0005 }; // stream 5 (out-of-range -> inactive!)
        p.topology = g3d::BEGIN_OP_TRIANGLES;
        p.elem_count = 3;

        let mut words = [0u32; 2048];
        let mut count = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(words.as_mut_ptr(), words.len(), &p, &mut cache, 1, 1, &mut count),
            NNV_OK
        );
        assert!(count < 700, "seeded batch first draw count {count} must fit easily inside 2048-dword buffer");
        let s = &words[..count as usize];

        // Unused RT slots 1..7 get full 9-dword NVK null color target reset.
        for slot in 1..8u32 {
            let hdr9 = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_COLOR_TARGET_A_BASE + slot * 64, 9);
            let pos = s.iter().position(|&w| w == hdr9).expect("expected 9-dword null RT disable");
            assert_eq!(&s[pos + 1..pos + 10], &[0, 0, 64, 0, 0, g3d::MEMORY_LAYOUT_BLOCKLINEAR, 1, 0, 0]);
        }

        // Depth bias reset to 0.0 despite p.ds.depth_bias == 0.0 because depth_bias_valid was seeded to 1 with sentinel.
        let hdr_db = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_DEPTH_BIAS, 1);
        assert!(s.windows(2).any(|w| w[0] == hdr_db && w[1] == 0));

        // Attrib 0 stays active, while attribs 1 and 2 referencing unbound streams 1 and 5 are masked to VERTEX_ATTRIB_INACTIVE.
        let attr0_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_ATTRIBUTE_A_BASE, 1);
        let attr1_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_ATTRIBUTE_A_BASE + 4, 1);
        let attr2_hdr = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_ATTRIBUTE_A_BASE + 8, 1);
        assert!(s.windows(2).any(|w| w[0] == attr0_hdr && w[1] == 0x3820_0000));
        assert!(s.windows(2).any(|w| w[0] == attr1_hdr && w[1] == g3d::VERTEX_ATTRIB_INACTIVE));
        assert!(s.windows(2).any(|w| w[0] == attr2_hdr && w[1] == g3d::VERTEX_ATTRIB_INACTIVE));
        assert_eq!(cache.attrib_active_mask, 1);
        assert_eq!(cache.stream_active_mask, 1);
    }

    #[test]
    fn ffi_surface_clip_clamps_clear_rects_for_mrt_and_zt() {
        let mut p: NnvDraw3dParams = unsafe { core::mem::zeroed() };
        p.class_3d = 0xC797;
        // Clamped surface clip (minimum across attachments: 64x48)
        p.width = 64;
        p.height = 48;
        p.rt_count = 2;
        p.rts[0].va = 0x2_0000_0000;
        p.rts[0].pitch_bytes = 256;
        p.rts[0].width = 64;
        p.rts[0].height = 48;
        p.rts[0].hw_fmt = g3d::FMT_BGRA8_UNORM;
        p.rts[0].write_mask = 0xF;
        p.rts[0].do_clear = 1;
        // RT1 larger than clamped pass clip: clear rect must clamp to 64x48!
        p.rts[1].va = 0x2_0010_0000;
        p.rts[1].pitch_bytes = 512;
        p.rts[1].width = 128;
        p.rts[1].height = 96;
        p.rts[1].hw_fmt = g3d::FMT_BGRA8_UNORM;
        p.rts[1].write_mask = 0xF;
        p.rts[1].do_clear = 1;
        // ZT larger than clamped pass clip: clear rect must clamp to 64x48!
        p.zt.va = 0x2_0020_0000;
        p.zt.width_el = 128;
        p.zt.height = 96;
        p.zt.hw_zt_fmt = g3d::ZT_FMT_ZF32;
        p.zt.do_clear_depth = 1;
        p.zt.clear_depth = 1.0;

        let mut cache = NnvGrStateCache::default();
        let mut words = [0u32; 2048];
        let mut count = 0u32;
        assert_eq!(
            nnv_ffi_encode_3d_draw_ex_stateful(words.as_mut_ptr(), words.len(), &p, &mut cache, 1, 1, &mut count),
            NNV_OK
        );
        let s = &words[..count as usize];
        let hdr_clr_rect = pushbuf_nvidia::mthd_hdr_inc(SUBCH_3D, 0x0d6c, 2);
        let rect_count = s
            .windows(3)
            .filter(|w| {
                if w[0] == hdr_clr_rect {
                    assert!(w[1] <= (64 << 16), "clear rect width {:#x} exceeded surface clip", w[1]);
                    assert!(w[2] <= (48 << 16), "clear rect height {:#x} exceeded surface clip", w[2]);
                    true
                } else {
                    false
                }
            })
            .count();
        assert_eq!(rect_count, 3);
    }
}
