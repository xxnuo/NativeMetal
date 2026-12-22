// SPDX-License-Identifier: BSD-2-Clause-Patent
//! macOS/XNU userspace NVIDIA GPU backend (`NativeNvidiaABI` v1 + `pushbuf-nvidia` + `NativeGOPWire` v1).

pub mod abi;
pub mod transport;

use core::ptr::read_volatile;
use core::sync::atomic::{fence, Ordering};
use std::fmt;
use std::time::{Duration, Instant};

use pushbuf_nvidia::{encode_gpfifo_entry, NvClassTable, PushBuf};

use crate::abi::*;
use crate::transport::{IosurfaceImportDesc, NvidiaXnuTransport};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XnuNvidiaError {
    AbiStatus(i32),
    IoKit(i32),
    ShortReply { expected: usize, got: usize },
    InvalidArgument(&'static str),
    Unsupported(&'static str),
    Timeout,
}

impl fmt::Display for XnuNvidiaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbiStatus(s) => write!(f, "NativeNvidiaABI status {s}"),
            Self::IoKit(kr) => write!(f, "IOKit return {kr:#x}"),
            Self::ShortReply { expected, got } => {
                write!(f, "short reply: expected {expected}B, got {got}B")
            }
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Self::Timeout => write!(f, "fence wait timed out"),
        }
    }
}

impl std::error::Error for XnuNvidiaError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedBo {
    pub handle: u32,
    pub gpu_va: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuChannel {
    pub handle: u32,
    pub hw_channel_id: u32,
    pub fence_slot: u32,
    pub gpfifo_gpu_va: u64,
    pub userd_gpu_va: u64,
}

pub struct NvidiaXnuDevice<T: NvidiaXnuTransport> {
    transport: T,
    caps: NativeNvidiaCaps,
    classes: NvClassTable,
    fence_page: Option<*const NativeNvidiaFencePage>,
}

impl<T: NvidiaXnuTransport> Drop for NvidiaXnuDevice<T> {
    fn drop(&mut self) {
        if let Some(fp) = self.fence_page.take() {
            self.transport.unmap_fence_page(fp);
        }
    }
}

impl<T: NvidiaXnuTransport> NvidiaXnuDevice<T> {
    pub fn open(mut transport: T) -> Result<Self, XnuNvidiaError> {
        let mut caps = NativeNvidiaCaps::default();
        let got = transport.call_struct_method(NNV_SEL_QUERY_CAPS, &[], as_bytes_mut(&mut caps))?;
        if got < core::mem::size_of::<NativeNvidiaCaps>() {
            return Err(XnuNvidiaError::ShortReply {
                expected: core::mem::size_of::<NativeNvidiaCaps>(),
                got,
            });
        }
        if caps.abi_version != NATIVE_NV_ABI_VERSION {
            return Err(XnuNvidiaError::AbiStatus(NNV_ERR_VERSION_MISMATCH));
        }
        let classes = NvClassTable::for_chip(caps.chip_id)
            .ok_or(XnuNvidiaError::Unsupported("unsupported NVIDIA chip_id"))?;
        let fence_page = transport.map_fence_page();
        Ok(Self {
            transport,
            caps,
            classes,
            fence_page,
        })
    }

    pub fn caps(&self) -> &NativeNvidiaCaps {
        &self.caps
    }

    pub fn classes(&self) -> NvClassTable {
        self.classes
    }

    pub fn alloc_bo(&mut self, size_bytes: u64, mem_flags: u32, align_bytes: u32) -> Result<NativeNvidiaAllocBoResp, XnuNvidiaError> {
        let req = NativeNvidiaAllocBoReq {
            hdr: NativeNvidiaHeader::new(NNV_SEL_ALLOC_BO, core::mem::size_of::<NativeNvidiaAllocBoReq>()),
            size_bytes,
            mem_flags,
            align_bytes,
        };
        let mut resp = NativeNvidiaAllocBoResp::default();
        let got = self.transport.call_struct_method(NNV_SEL_ALLOC_BO, as_bytes(&req), as_bytes_mut(&mut resp))?;
        if got < core::mem::size_of::<NativeNvidiaAllocBoResp>() {
            return Err(XnuNvidiaError::ShortReply { expected: core::mem::size_of::<NativeNvidiaAllocBoResp>(), got });
        }
        if resp.status != NNV_OK {
            return Err(XnuNvidiaError::AbiStatus(resp.status));
        }
        Ok(resp)
    }

    pub fn free_bo(&mut self, bo_handle: u32) -> Result<(), XnuNvidiaError> {
        let req = NativeNvidiaFreeBoReq {
            hdr: NativeNvidiaHeader::new(NNV_SEL_FREE_BO, core::mem::size_of::<NativeNvidiaFreeBoReq>()),
            bo_handle,
            reserved: 0,
        };
        let _ = self.transport.call_struct_method(NNV_SEL_FREE_BO, as_bytes(&req), &mut [])?;
        Ok(())
    }

    pub fn map_bo(
        &mut self,
        bo_handle: u32,
        page_size_bytes: u32,
        offset_bytes: u64,
        length_bytes: u64,
        map_flags: u32,
    ) -> Result<MappedBo, XnuNvidiaError> {
        let req = NativeNvidiaMapBoReq {
            hdr: NativeNvidiaHeader::new(NNV_SEL_MAP_BO, core::mem::size_of::<NativeNvidiaMapBoReq>()),
            bo_handle,
            page_size_bytes,
            requested_gpu_va: 0,
            offset_bytes,
            length_bytes,
            map_flags,
            reserved: 0,
        };
        let mut resp = NativeNvidiaMapBoResp::default();
        let got = self.transport.call_struct_method(NNV_SEL_MAP_BO, as_bytes(&req), as_bytes_mut(&mut resp))?;
        if got < core::mem::size_of::<NativeNvidiaMapBoResp>() {
            return Err(XnuNvidiaError::ShortReply { expected: core::mem::size_of::<NativeNvidiaMapBoResp>(), got });
        }
        if resp.status != NNV_OK {
            return Err(XnuNvidiaError::AbiStatus(resp.status));
        }
        Ok(MappedBo {
            handle: bo_handle,
            gpu_va: resp.gpu_va,
            bytes: resp.mapped_bytes,
        })
    }

    pub fn unmap_bo(&mut self, gpu_va: u64, length_bytes: u64) -> Result<(), XnuNvidiaError> {
        let req = NativeNvidiaUnmapBoReq {
            hdr: NativeNvidiaHeader::new(NNV_SEL_UNMAP_BO, core::mem::size_of::<NativeNvidiaUnmapBoReq>()),
            gpu_va,
            length_bytes,
        };
        let _ = self.transport.call_struct_method(NNV_SEL_UNMAP_BO, as_bytes(&req), &mut [])?;
        Ok(())
    }

    pub fn map_bo_cpu(&mut self, bo_handle: u32) -> Result<(u64, u64), XnuNvidiaError> {
        self.transport.map_bo_cpu(bo_handle)
    }

    pub fn unmap_bo_cpu(&mut self, bo_handle: u32, addr: u64) -> Result<(), XnuNvidiaError> {
        self.transport.unmap_bo_cpu(bo_handle, addr)
    }

    pub fn import_user_range(
        &mut self,
        user_addr: u64,
        size_bytes: u64,
        mem_flags: u32,
        page_size_bytes: u32,
    ) -> Result<MappedBo, XnuNvidiaError> {
        if user_addr == 0 || size_bytes == 0 {
            return Err(XnuNvidiaError::InvalidArgument("empty user range"));
        }
        let req = NativeNvidiaImportUserRangeReq {
            hdr: NativeNvidiaHeader::new(
                NNV_SEL_IMPORT_USER_RANGE,
                core::mem::size_of::<NativeNvidiaImportUserRangeReq>(),
            ),
            user_addr,
            size_bytes,
            mem_flags,
            page_size_bytes,
        };
        let mut resp = NativeNvidiaImportUserRangeResp::default();
        let got = self.transport.call_struct_method(
            NNV_SEL_IMPORT_USER_RANGE,
            as_bytes(&req),
            as_bytes_mut(&mut resp),
        )?;
        if got < core::mem::size_of::<NativeNvidiaImportUserRangeResp>() {
            return Err(XnuNvidiaError::ShortReply {
                expected: core::mem::size_of::<NativeNvidiaImportUserRangeResp>(),
                got,
            });
        }
        if resp.status != NNV_OK {
            return Err(XnuNvidiaError::AbiStatus(resp.status));
        }
        Ok(MappedBo {
            handle: resp.bo_handle,
            gpu_va: resp.gpu_va,
            bytes: resp.mapped_bytes,
        })
    }

    pub fn sync_bo(
        &mut self,
        bo_handle: u32,
        sync_flags: u32,
        offset_bytes: u64,
        length_bytes: u64,
    ) -> Result<(), XnuNvidiaError> {
        let req = NativeNvidiaSyncBoReq {
            hdr: NativeNvidiaHeader::new(
                NNV_SEL_SYNC_BO,
                core::mem::size_of::<NativeNvidiaSyncBoReq>(),
            ),
            bo_handle,
            sync_flags,
            offset_bytes,
            length_bytes,
        };
        let mut resp = NativeNvidiaSyncBoResp::default();
        let got = self.transport.call_struct_method(
            NNV_SEL_SYNC_BO,
            as_bytes(&req),
            as_bytes_mut(&mut resp),
        )?;
        if got < core::mem::size_of::<NativeNvidiaSyncBoResp>() {
            return Err(XnuNvidiaError::ShortReply {
                expected: core::mem::size_of::<NativeNvidiaSyncBoResp>(),
                got,
            });
        }
        if resp.status != NNV_OK {
            return Err(XnuNvidiaError::AbiStatus(resp.status));
        }
        Ok(())
    }

    pub fn debug_log(&mut self, msg: &str) {
        let mut req = NativeNvidiaDebugLogReq {
            hdr: NativeNvidiaHeader::new(
                NNV_SEL_DEBUG_LOG,
                core::mem::size_of::<NativeNvidiaDebugLogReq>(),
            ),
            message: [0u8; 240],
        };
        let bytes = msg.as_bytes();
        let n = bytes.len().min(239);
        req.message[..n].copy_from_slice(&bytes[..n]);
        let _ = self
            .transport
            .call_struct_method(NNV_SEL_DEBUG_LOG, as_bytes(&req), &mut []);
    }

    pub fn import_and_map_iosurface(
        &mut self,
        desc: &IosurfaceImportDesc,
    ) -> Result<MappedBo, XnuNvidiaError> {
        let handle = self.transport.import_iosurface(desc)?;
        let len = desc.alloc_size.max((desc.bytes_per_row as u64) * (desc.height as u64));
        self.map_bo(
            handle,
            NNV_PAGE_SIZE_16K_XNU,
            0,
            len,
            NNV_MEM_FLAG_COHERENT | NNV_MEM_FLAG_USER_VISIBLE,
        )
    }

    pub fn create_channel(
        &mut self,
        engine_class: u32,
        gpfifo_entries: u32,
        fence_slot: u32,
    ) -> Result<GpuChannel, XnuNvidiaError> {
        if fence_slot as usize >= NATIVE_NV_FENCE_SLOTS {
            return Err(XnuNvidiaError::InvalidArgument("fence_slot out of range"));
        }
        let req = NativeNvidiaCreateChannelReq {
            hdr: NativeNvidiaHeader::new(
                NNV_SEL_CREATE_CHANNEL,
                core::mem::size_of::<NativeNvidiaCreateChannelReq>(),
            ),
            engine_class,
            gpfifo_entries,
            fence_slot,
            reserved: 0,
        };
        let mut resp = NativeNvidiaCreateChannelResp::default();
        let got = self.transport.call_struct_method(
            NNV_SEL_CREATE_CHANNEL,
            as_bytes(&req),
            as_bytes_mut(&mut resp),
        )?;
        if got < core::mem::size_of::<NativeNvidiaCreateChannelResp>() {
            return Err(XnuNvidiaError::ShortReply {
                expected: core::mem::size_of::<NativeNvidiaCreateChannelResp>(),
                got,
            });
        }
        if resp.status != NNV_OK {
            return Err(XnuNvidiaError::AbiStatus(resp.status));
        }
        Ok(GpuChannel {
            handle: resp.channel_handle,
            hw_channel_id: resp.hw_channel_id,
            fence_slot: resp.fence_slot,
            gpfifo_gpu_va: resp.gpfifo_gpu_va,
            userd_gpu_va: resp.userd_gpu_va,
        })
    }

    pub fn destroy_channel(&mut self, channel_handle: u32) -> Result<(), XnuNvidiaError> {
        let req = NativeNvidiaDestroyChannelReq {
            hdr: NativeNvidiaHeader::new(
                NNV_SEL_DESTROY_CHANNEL,
                core::mem::size_of::<NativeNvidiaDestroyChannelReq>(),
            ),
            channel_handle,
            reserved: 0,
        };
        let _ = self.transport.call_struct_method(NNV_SEL_DESTROY_CHANNEL, as_bytes(&req), &mut [])?;
        Ok(())
    }

    pub fn submit_pushbuf(
        &mut self,
        channel: &GpuChannel,
        pb_gpu_va: u64,
        pb: &PushBuf,
        fence_value: u64,
    ) -> Result<NativeNvidiaSubmitResp, XnuNvidiaError> {
        if pb.len_dwords() == 0 {
            return Err(XnuNvidiaError::InvalidArgument("empty pushbuffer"));
        }
        let (e0, e1) = encode_gpfifo_entry(pb_gpu_va, pb.len_dwords() as u32, false);
        self.submit_gpfifo_batch(
            channel.handle,
            &[NativeNvidiaGpfifoEntry { entry0: e0, entry1: e1 }],
            fence_value,
        )
    }

    pub fn submit_gpfifo_batch(
        &mut self,
        channel_handle: u32,
        entries: &[NativeNvidiaGpfifoEntry],
        fence_value: u64,
    ) -> Result<NativeNvidiaSubmitResp, XnuNvidiaError> {
        if entries.is_empty() || entries.len() > NATIVE_NV_MAX_GPFIFO_BATCH {
            return Err(XnuNvidiaError::InvalidArgument("GPFIFO batch size out of range"));
        }
        let mut req = NativeNvidiaSubmitReq::default();
        req.channel_handle = channel_handle;
        req.entry_count = entries.len() as u32;
        req.fence_value = fence_value;
        req.entries[..entries.len()].copy_from_slice(entries);
        let mut resp = NativeNvidiaSubmitResp::default();
        let got = self.transport.call_struct_method(
            NNV_SEL_SUBMIT_GPFIFO,
            as_bytes(&req),
            as_bytes_mut(&mut resp),
        )?;
        if got < core::mem::size_of::<NativeNvidiaSubmitResp>() {
            return Err(XnuNvidiaError::ShortReply {
                expected: core::mem::size_of::<NativeNvidiaSubmitResp>(),
                got,
            });
        }
        if resp.status != NNV_OK {
            return Err(XnuNvidiaError::AbiStatus(resp.status));
        }
        Ok(resp)
    }

    /// Fast-path shared fence page poll with kernel `NNV_SEL_WAIT_FENCE` fallback.
    pub fn wait_fence(
        &mut self,
        fence_slot: u32,
        target_value: u64,
        timeout: Duration,
    ) -> Result<u64, XnuNvidiaError> {
        if fence_slot as usize >= NATIVE_NV_FENCE_SLOTS {
            return Err(XnuNvidiaError::InvalidArgument("fence_slot out of range"));
        }
        if let Some(fp) = self.fence_page {
            let deadline = Instant::now() + timeout;
            loop {
                fence(Ordering::Acquire);
                let magic = unsafe { read_volatile(&(*fp).magic) };
                if magic == NATIVE_NV_FENCE_MAGIC {
                    let completed = unsafe { read_volatile(&(*fp).completed[fence_slot as usize]) };
                    if completed >= target_value {
                        return Ok(completed);
                    }
                }
                if Instant::now() >= deadline {
                    break;
                }
                core::hint::spin_loop();
            }
        }
        let req = NativeNvidiaWaitFenceReq {
            hdr: NativeNvidiaHeader::new(
                NNV_SEL_WAIT_FENCE,
                core::mem::size_of::<NativeNvidiaWaitFenceReq>(),
            ),
            fence_slot,
            timeout_ms: timeout.as_millis().min(u32::MAX as u128) as u32,
            target_value,
        };
        let mut resp = NativeNvidiaWaitFenceResp::default();
        let got = self.transport.call_struct_method(
            NNV_SEL_WAIT_FENCE,
            as_bytes(&req),
            as_bytes_mut(&mut resp),
        )?;
        if got < core::mem::size_of::<NativeNvidiaWaitFenceResp>() {
            return Err(XnuNvidiaError::ShortReply {
                expected: core::mem::size_of::<NativeNvidiaWaitFenceResp>(),
                got,
            });
        }
        if resp.status == NNV_ERR_TIMEOUT {
            return Err(XnuNvidiaError::Timeout);
        }
        if resp.status != NNV_OK {
            return Err(XnuNvidiaError::AbiStatus(resp.status));
        }
        Ok(resp.completed_value)
    }

    /// Present a `BGRA8Unorm` frame via `NativeGOPWire` v1.
    pub fn present_bgra8(
        &mut self,
        src_addr: u64,
        width: u32,
        height: u32,
        stride: u32,
    ) -> Result<NgpTransfer, XnuNvidiaError> {
        let req = NgpPresent {
            address: src_addr,
            bytes: (stride as u64) * (height as u64),
            width,
            height,
            stride,
            format: NGP_BGRX8888,
        };
        self.transport.gop_present(&req)
    }

    /// Present an `RGBA16Float` buffer via `NativeGOPWire` v1 (`RGBA16F` direct or `BGRA8` fallback).
    pub fn present_rgba16f(
        &mut self,
        rgba16f_bytes: &[u8],
        src_addr: u64,
        width: u32,
        height: u32,
        stride_bytes: u32,
        bgra_scratch: &mut Vec<u8>,
    ) -> Result<NgpTransfer, XnuNvidiaError> {
        let mode = self.transport.gop_query_mode()?;
        if mode.format == NGP_RGBA16F_LINEAR || mode.format == NGP_RGBA16F_ENCODED {
            let req = NgpPresent {
                address: src_addr,
                bytes: (stride_bytes as u64) * (height as u64),
                width,
                height,
                stride: stride_bytes,
                format: mode.format,
            };
            return self.transport.gop_present(&req);
        }
        let dst_stride = width.checked_mul(4).ok_or(XnuNvidiaError::InvalidArgument("width overflow"))?;
        convert_rgba16f_to_bgra8(rgba16f_bytes, width, height, stride_bytes, bgra_scratch)?;
        self.present_bgra8(bgra_scratch.as_ptr() as u64, width, height, dst_stride)
    }
}

/// IEEE 754 binary16 -> f32 conversion (no libm / no LLVM).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal binary16 -> normalized binary32.
            let mut m = mant;
            let mut e = 113u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Convert linear `RGBA16Float` image into tightly packed `BGRX8888` scanout pixels.
pub fn convert_rgba16f_to_bgra8(
    src: &[u8],
    width: u32,
    height: u32,
    src_stride: u32,
    dst: &mut Vec<u8>,
) -> Result<(), XnuNvidiaError> {
    let row_bytes = (width as usize)
        .checked_mul(8)
        .ok_or(XnuNvidiaError::InvalidArgument("row overflow"))?;
    if (src_stride as usize) < row_bytes {
        return Err(XnuNvidiaError::InvalidArgument("src_stride smaller than width * 8"));
    }
    let need_src = (src_stride as usize)
        .checked_mul(height as usize)
        .ok_or(XnuNvidiaError::InvalidArgument("src size overflow"))?;
    if src.len() < need_src {
        return Err(XnuNvidiaError::InvalidArgument("src buffer truncated"));
    }
    let dst_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(XnuNvidiaError::InvalidArgument("dst size overflow"))?;
    dst.resize(dst_len, 0);
    for y in 0..height as usize {
        let srow = &src[y * src_stride as usize..y * src_stride as usize + row_bytes];
        let drow = &mut dst[y * width as usize * 4..(y + 1) * width as usize * 4];
        for x in 0..width as usize {
            let off = x * 8;
            let r = f16_to_f32(u16::from_le_bytes([srow[off], srow[off + 1]]));
            let g = f16_to_f32(u16::from_le_bytes([srow[off + 2], srow[off + 3]]));
            let b = f16_to_f32(u16::from_le_bytes([srow[off + 4], srow[off + 5]]));
            let a = f16_to_f32(u16::from_le_bytes([srow[off + 6], srow[off + 7]]));
            let doff = x * 4;
            drow[doff] = linear_to_srgb_u8(b);
            drow[doff + 1] = linear_to_srgb_u8(g);
            drow[doff + 2] = linear_to_srgb_u8(r);
            drow[doff + 3] = (if a.is_nan() { 1.0 } else { a.clamp(0.0, 1.0) } * 255.0 + 0.5) as u8;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pushbuf_nvidia::ce;

    struct MockTransport {
        caps: NativeNvidiaCaps,
        next_handle: u32,
        next_va: u64,
        gop_format: u32,
        last_present: Option<NgpPresent>,
        fence_box: Box<NativeNvidiaFencePage>,
    }

    impl MockTransport {
        fn new(gop_format: u32) -> Self {
            let caps = NativeNvidiaCaps {
                abi_version: NATIVE_NV_ABI_VERSION,
                chip_id: NATIVE_NV_CHIP_GA10B,
                sm_version: 87,
                io_coherent: 1,
                class_gpfifo: 0xC76F,
                class_3d: 0xC797,
                class_compute: 0xC7C0,
                class_copy: 0xC7B5,
                qmd_size_bytes: 256,
                sph_size_bytes: 128,
                num_gpc: 2,
                num_tpc_per_gpc: 4,
                page_table_levels: 5,
                big_page_size: 65536,
                va_range_start: 0x1_0000_0000,
                va_range_end: 0x20_0000_0000,
            };
            let mut fence_box = Box::new(NativeNvidiaFencePage {
                magic: NATIVE_NV_FENCE_MAGIC,
                abi_version: NATIVE_NV_ABI_VERSION,
                fault_count: 0,
                last_fault_code: 0,
                last_fault_va: 0,
                reserved: [0; 5],
                completed: [0; NATIVE_NV_FENCE_SLOTS],
                timestamps: [0; NATIVE_NV_FENCE_SLOTS],
                pad: [0; 4096 - 64 - (NATIVE_NV_FENCE_SLOTS * 16)],
            });
            fence_box.completed[2] = 77;
            Self {
                caps,
                next_handle: 1,
                next_va: 0x1_0000_0000,
                gop_format,
                last_present: None,
                fence_box,
            }
        }
    }

    impl NvidiaXnuTransport for MockTransport {
        fn call_struct_method(
            &mut self,
            selector: u32,
            _input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuNvidiaError> {
            match selector {
                NNV_SEL_QUERY_CAPS => {
                    let b = as_bytes(&self.caps);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_ALLOC_BO => {
                    let h = self.next_handle;
                    self.next_handle += 1;
                    let r = NativeNvidiaAllocBoResp { status: 0, bo_handle: h, allocated_bytes: 16384, phys_addr_hint: 0x9000_0000 };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_MAP_BO => {
                    let va = self.next_va;
                    self.next_va += 16384;
                    let r = NativeNvidiaMapBoResp { status: 0, reserved: 0, gpu_va: va, mapped_bytes: 16384 };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_CREATE_CHANNEL => {
                    let r = NativeNvidiaCreateChannelResp {
                        status: 0,
                        channel_handle: 9,
                        hw_channel_id: 0,
                        fence_slot: 2,
                        gpfifo_gpu_va: 0x1_0010_0000,
                        userd_gpu_va: 0x1_0010_4000,
                    };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_SUBMIT_GPFIFO => {
                    let r = NativeNvidiaSubmitResp { status: 0, gp_put: 1, submitted_fence: 77 };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_WAIT_FENCE => {
                    let r = NativeNvidiaWaitFenceResp { status: 0, reserved: 0, completed_value: 77 };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_FREE_BO | NNV_SEL_UNMAP_BO | NNV_SEL_DESTROY_CHANNEL => Ok(0),
                _ => Err(XnuNvidiaError::Unsupported("unknown selector")),
            }
        }

        fn map_fence_page(&mut self) -> Option<*const NativeNvidiaFencePage> {
            Some(self.fence_box.as_ref() as *const NativeNvidiaFencePage)
        }

        fn import_iosurface(&mut self, _desc: &IosurfaceImportDesc) -> Result<u32, XnuNvidiaError> {
            let h = self.next_handle;
            self.next_handle += 1;
            Ok(h)
        }

        fn gop_present(&mut self, req: &NgpPresent) -> Result<NgpTransfer, XnuNvidiaError> {
            self.last_present = Some(*req);
            Ok(NgpTransfer { sequence: 1, bytes: req.bytes })
        }

        fn gop_query_mode(&mut self) -> Result<NgpMode, XnuNvidiaError> {
            Ok(NgpMode {
                version: NGP_VERSION,
                format: self.gop_format,
                width: 2,
                height: 1,
                stride: if self.gop_format == NGP_BGRX8888 { 8 } else { 16 },
                bytes: 16,
            })
        }
    }

    #[test]
    fn roundtrip_channel_submit_fence_and_present() {
        let mut dev = NvidiaXnuDevice::open(MockTransport::new(NGP_BGRX8888)).unwrap();
        assert_eq!(dev.classes().compute, 0xC7C0);
        assert_eq!(dev.caps().sph_size_bytes, 128);

        let surf = dev
            .import_and_map_iosurface(&IosurfaceImportDesc {
                surface_id: 42,
                width: 2,
                height: 1,
                bytes_per_row: 16,
                pixel_format: 0x52474861,
                alloc_size: 16384,
            })
            .unwrap();
        assert_eq!(surf.gpu_va, 0x1_0000_0000);

        let ch = dev.create_channel(dev.classes().copy, 64, 2).unwrap();
        let mut pb = PushBuf::new();
        ce::copy_linear(&mut pb, surf.gpu_va, surf.gpu_va + 4096, 256, true);
        ce::semaphore_release_64(&mut pb, surf.gpu_va + 8192, 0xDECA_FBAD_1234_5678);
        let s = dev.submit_pushbuf(&ch, surf.gpu_va, &pb, 77).unwrap();
        assert_eq!(s.gp_put, 1);
        assert_eq!(dev.wait_fence(2, 77, Duration::from_millis(50)).unwrap(), 77);

        // RGBA16F (0.25, 0.75, 0.5, 1.0) -> fallback BGRX8888 conversion
        let half_vals: [u16; 8] = [0x3400, 0x3A00, 0x3800, 0x3C00, 0x0000, 0x3C00, 0x0000, 0x3C00];
        let mut src = Vec::with_capacity(16);
        for h in half_vals {
            src.extend_from_slice(&h.to_le_bytes());
        }
        let mut bgra = Vec::new();
        let xfer = dev.present_rgba16f(&src, 0xdead_0000, 2, 1, 16, &mut bgra).unwrap();
        assert_eq!(xfer.bytes, 8);
        assert_eq!(dev.transport.last_present.unwrap().format, NGP_BGRX8888);
        assert_eq!(bgra.len(), 8);
        // Pixel 0: linear(0.25, 0.75, 0.5, 1.0) -> sRGB BGRA ~(188, 225, 137, 255)
        assert!(bgra[0] > 180 && bgra[1] > 215 && bgra[2] > 125 && bgra[3] == 255);
        // Pixel 1: linear(0, 1, 0, 1) -> BGRA(0, 255, 0, 255)
        assert_eq!(&bgra[4..8], &[0, 255, 0, 255]);

        dev.destroy_channel(ch.handle).unwrap();
        dev.unmap_bo(surf.gpu_va, surf.bytes).unwrap();
        dev.free_bo(surf.handle).unwrap();
    }
}
