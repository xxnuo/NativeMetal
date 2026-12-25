// SPDX-License-Identifier: BSD-2-Clause-Patent
//! macOS/XNU userspace NVIDIA GPU backend (`NativeNvidiaABI` v1 + `pushbuf-nvidia` + `NativeGOPWire` v1).

pub mod abi;
pub mod transport;

use core::ptr::read_volatile;
use core::sync::atomic::{fence, AtomicBool, Ordering};
use std::fmt;
use std::time::{Duration, Instant};

use pushbuf_nvidia::{ce, encode_gpfifo_entry, NvClassTable, PushBuf, SUBCH_COPY};

use crate::abi::*;
use crate::transport::{IosurfaceImportDesc, NvidiaXnuTransport};

const K_IO_RETURN_TIMEOUT: i32 = 0xe000_02d6_u32 as i32;
const K_IO_RETURN_ERROR: u32 = 0xe000_02bc;
const K_IO_RETURN_BAD_ARGUMENT: u32 = 0xe000_02c2;
const K_IO_RETURN_UNSUPPORTED: u32 = 0xe000_02c7;
const GOP_CE_IMPORT_CACHE_CAP: usize = 4;
const GOP_CE_PB_BO_BYTES: u64 = 16 * 1024;
const GOP_CE_PB_SEM_OFFSET: u64 = GOP_CE_PB_BO_BYTES - 16;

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

/// `NativeNvidiaCaps.ioCoherent` bit: kernel elides CPU cache maintenance (Tegra234 dma-coherent GA10B).
pub const NNV_CAPS_IOCOH_NO_CPU_CMO: u32 = 1 << 1;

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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GopCePresentStats {
    pub presented: u64,
    pub timeouts: u64,
    pub failed: u64,
    pub last_sequence: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GopCeCachedImport {
    id: u32,
    address: u64,
    bytes: u64,
    last_use: u64,
    mapped: MappedBo,
}

/// Active `fb-gpu=1` Copy Engine (`0xC7B5`) GOP scanout presentation session.
pub struct GopCeSession {
    mode: NgpMode,
    scanout_cpu_addr: u64,
    scanout_bo: MappedBo,
    ce_channel: GpuChannel,
    pb_bo: MappedBo,
    pb_cpu_addr: u64,
    fence_value: u64,
    use_counter: u64,
    imports: Vec<GopCeCachedImport>,
}

impl GopCeSession {
    pub fn mode(&self) -> &NgpMode {
        &self.mode
    }

    pub fn scanout_gpu_va(&self) -> u64 {
        self.scanout_bo.gpu_va
    }

    pub fn ce_channel(&self) -> &GpuChannel {
        &self.ce_channel
    }

    pub fn cached_import_count(&self) -> usize {
        self.imports.len()
    }
}

pub struct NvidiaXnuDevice<T: NvidiaXnuTransport> {
    transport: T,
    caps: NativeNvidiaCaps,
    classes: NvClassTable,
    fence_page: Option<*const NativeNvidiaFencePage>,
}

// `fence_page` is a process-mapped read-only hardware status page owned exclusively by `self`,
// matching `IoKitNvidiaTransport`'s existing `Send` invariant.
unsafe impl<T: NvidiaXnuTransport> Send for NvidiaXnuDevice<T> {}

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

    pub fn import_gop_scanout(&mut self, size_bytes: u64) -> Result<MappedBo, XnuNvidiaError> {
        if size_bytes == 0 || (size_bytes & 0xFFF) != 0 {
            return Err(XnuNvidiaError::InvalidArgument("invalid GOP scanout size"));
        }
        let req = NativeNvidiaImportUserRangeReq {
            hdr: NativeNvidiaHeader::new(
                NNV_SEL_IMPORT_USER_RANGE,
                core::mem::size_of::<NativeNvidiaImportUserRangeReq>(),
            ),
            user_addr: 0,
            size_bytes,
            // Map GOP scanout as SYSMEM_NCOH + VOLATILE (no COHERENT) so GA10B CE writes
            // bypass Tegra234 SCF straight to DRAM where non-coherent NVDisplay ISO scans out.
            mem_flags: NNV_MEM_FLAG_VOLATILE | NNV_MEM_FLAG_GOP_SCANOUT,
            page_size_bytes: NNV_PAGE_SIZE_4K,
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
        // Kernel reports NNV_CAPS_IOCOH_NO_CPU_CMO when GA10B dma-coherency makes CPU
        // dc civac redundant: CPU_ONLY syncs are then pure no-ops, so skip the IOConnect call.
        if (sync_flags & NNV_SYNC_FLAG_CPU_ONLY) != 0
            && (self.caps.io_coherent & NNV_CAPS_IOCOH_NO_CPU_CMO) != 0
        {
            core::sync::atomic::fence(Ordering::SeqCst);
            return Ok(());
        }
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

    /// Set scheduling priority (and optional timeslice in microseconds, 0 = kernel default)
    /// for a channel or all channels (`0xFFFF_FFFF`) of this client.
    pub fn set_priority(
        &mut self,
        channel_id: u32,
        priority: u32,
        timeslice_us: u32,
    ) -> Result<NativeNvidiaSetPriorityResp, XnuNvidiaError> {
        let req = NativeNvidiaSetPriorityReq {
            hdr: NativeNvidiaHeader::new(
                NNV_SEL_SET_PRIORITY,
                core::mem::size_of::<NativeNvidiaSetPriorityReq>(),
            ),
            channel_id,
            priority,
            timeslice_us,
            reserved: 0,
        };
        let mut resp = NativeNvidiaSetPriorityResp {
            status: 0,
            applied_priority: 0,
            applied_timeslice_us: 0,
            reserved: 0,
        };
        let got = self.transport.call_struct_method(
            NNV_SEL_SET_PRIORITY,
            as_bytes(&req),
            as_bytes_mut(&mut resp),
        )?;
        if got < core::mem::size_of::<NativeNvidiaSetPriorityResp>() {
            return Err(XnuNvidiaError::ShortReply {
                expected: core::mem::size_of::<NativeNvidiaSetPriorityResp>(),
                got,
            });
        }
        if resp.status != NNV_OK {
            return Err(XnuNvidiaError::AbiStatus(resp.status));
        }
        Ok(resp)
    }

    /// Block in the kernel via GA10B non-stall IRQ until the 64-bit semaphore at
    /// `(bo_handle, offset_bytes)` reaches `target_value` or `timeout_ns` expires.
    /// Returns `Err(XnuNvidiaError::AbiStatus(NNV_ERR_UNSUPPORTED))` when disabled
    /// (e.g. `nvidia-gpu-irqwait=0` or storm-masked) so callers fall back to polling.
    pub fn wait_sem(
        &mut self,
        bo_handle: u32,
        offset_bytes: u64,
        target_value: u64,
        timeout_ns: u64,
    ) -> Result<u64, XnuNvidiaError> {
        if bo_handle == 0 || (offset_bytes & 7) != 0 {
            return Err(XnuNvidiaError::InvalidArgument("invalid wait_sem bo_handle or alignment"));
        }
        let req = NativeNvidiaWaitSemReq {
            hdr: NativeNvidiaHeader::new(
                NNV_SEL_WAIT_SEM,
                core::mem::size_of::<NativeNvidiaWaitSemReq>(),
            ),
            bo_handle,
            reserved: 0,
            offset_bytes,
            target_value,
            timeout_ns,
        };
        let mut resp = NativeNvidiaWaitSemResp::default();
        let got = self.transport.call_struct_method(
            NNV_SEL_WAIT_SEM,
            as_bytes(&req),
            as_bytes_mut(&mut resp),
        )?;
        if got < core::mem::size_of::<NativeNvidiaWaitSemResp>() {
            return Err(XnuNvidiaError::ShortReply {
                expected: core::mem::size_of::<NativeNvidiaWaitSemResp>(),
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

    /// Initialize a persistent CE (`0xC7B5`) hand-off session for `fb-gpu=1` scanout.
    pub fn begin_gop_ce_session(&mut self, fence_slot: u32) -> Result<GopCeSession, XnuNvidiaError> {
        let mode = self.transport.gop_handoff_mode()?;
        let row_bytes = mode
            .width
            .checked_mul(4)
            .ok_or(XnuNvidiaError::InvalidArgument("GOP width overflow"))?;
        if mode.width == 0
            || mode.height == 0
            || mode.width > u32::MAX as u64
            || mode.height > u32::MAX as u64
            || mode.stride > u32::MAX as u64
            || mode.stride < row_bytes
            || (mode.bytes & 0xFFF) != 0
            || mode.bytes == 0
        {
            return Err(XnuNvidiaError::InvalidArgument("invalid GOP mode geometry"));
        }
        let need_dst = (mode.height - 1)
            .checked_mul(mode.stride)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or(XnuNvidiaError::InvalidArgument("GOP mode size overflow"))?;
        if need_dst > mode.bytes {
            return Err(XnuNvidiaError::InvalidArgument("GOP mode bytes smaller than frame"));
        }

        // Prefer kernel-direct GOP scanout import (NNV_MEM_FLAG_GOP_SCANOUT, user_addr=0)
        // so XNU imports the IODeviceMemory directly without bouncing through a userspace
        // VM range or creating a cacheable alias; fall back to userspace mapping for mocks/older kernels.
        let (scanout_addr, scanout_bo) = match self.import_gop_scanout(mode.bytes) {
            Ok(bo) => (0u64, bo),
            Err(_) => {
                let (addr, scanout_size) = self.transport.gop_map_scanout()?;
                if (addr & 0xFFF) != 0 || scanout_size < mode.bytes {
                    let _ = self.transport.gop_unmap_scanout(addr);
                    return Err(XnuNvidiaError::InvalidArgument(
                        "GOP scanout mapping misaligned or too small",
                    ));
                }
                let bo = match self.import_user_range(
                    addr,
                    mode.bytes,
                    NNV_MEM_FLAG_COHERENT | NNV_MEM_FLAG_USER_VISIBLE,
                    NNV_PAGE_SIZE_4K,
                ) {
                    Ok(bo) => bo,
                    Err(e) => {
                        let _ = self.transport.gop_unmap_scanout(addr);
                        return Err(e);
                    }
                };
                (addr, bo)
            }
        };

        let pb_alloc = match self.alloc_bo(
            GOP_CE_PB_BO_BYTES,
            NNV_MEM_FLAG_COHERENT | NNV_MEM_FLAG_USER_VISIBLE | NNV_MEM_FLAG_VOLATILE,
            NNV_PAGE_SIZE_4K,
        ) {
            Ok(a) => a,
            Err(e) => {
                let _ = self.unmap_bo(scanout_bo.gpu_va, scanout_bo.bytes);
                let _ = self.free_bo(scanout_bo.handle);
                if scanout_addr != 0 {
                    let _ = self.transport.gop_unmap_scanout(scanout_addr);
                }
                return Err(e);
            }
        };
        let pb_bo = match self.map_bo(
            pb_alloc.bo_handle,
            NNV_PAGE_SIZE_4K,
            0,
            GOP_CE_PB_BO_BYTES,
            NNV_MEM_FLAG_COHERENT | NNV_MEM_FLAG_USER_VISIBLE | NNV_MEM_FLAG_VOLATILE,
        ) {
            Ok(m) => m,
            Err(e) => {
                let _ = self.free_bo(pb_alloc.bo_handle);
                let _ = self.unmap_bo(scanout_bo.gpu_va, scanout_bo.bytes);
                let _ = self.free_bo(scanout_bo.handle);
                if scanout_addr != 0 {
                    let _ = self.transport.gop_unmap_scanout(scanout_addr);
                }
                return Err(e);
            }
        };
        let (pb_cpu_addr, pb_cpu_size) = match self.map_bo_cpu(pb_bo.handle) {
            Ok(m) if m.0 != 0 && m.1 >= GOP_CE_PB_BO_BYTES => m,
            Ok((addr, _)) => {
                let _ = self.unmap_bo_cpu(pb_bo.handle, addr);
                let _ = self.unmap_bo(pb_bo.gpu_va, pb_bo.bytes);
                let _ = self.free_bo(pb_bo.handle);
                let _ = self.unmap_bo(scanout_bo.gpu_va, scanout_bo.bytes);
                let _ = self.free_bo(scanout_bo.handle);
                if scanout_addr != 0 {
                    let _ = self.transport.gop_unmap_scanout(scanout_addr);
                }
                return Err(XnuNvidiaError::InvalidArgument("CE pushbuf CPU map too small"));
            }
            Err(e) => {
                let _ = self.unmap_bo(pb_bo.gpu_va, pb_bo.bytes);
                let _ = self.free_bo(pb_bo.handle);
                let _ = self.unmap_bo(scanout_bo.gpu_va, scanout_bo.bytes);
                let _ = self.free_bo(scanout_bo.handle);
                if scanout_addr != 0 {
                    let _ = self.transport.gop_unmap_scanout(scanout_addr);
                }
                return Err(e);
            }
        };
        let _ = pb_cpu_size;
        unsafe {
            core::ptr::write_volatile((pb_cpu_addr + GOP_CE_PB_SEM_OFFSET) as *mut u64, 0u64);
        }
        let _ = self.sync_bo(
            pb_bo.handle,
            NNV_SYNC_FLAG_FOR_GPU | NNV_SYNC_FLAG_CPU_ONLY,
            GOP_CE_PB_SEM_OFFSET,
            64,
        );

        let ce_channel = match self.create_channel(self.classes.copy, 64, fence_slot) {
            Ok(ch) => ch,
            Err(e) => {
                let _ = self.unmap_bo_cpu(pb_bo.handle, pb_cpu_addr);
                let _ = self.unmap_bo(pb_bo.gpu_va, pb_bo.bytes);
                let _ = self.free_bo(pb_bo.handle);
                let _ = self.unmap_bo(scanout_bo.gpu_va, scanout_bo.bytes);
                let _ = self.free_bo(scanout_bo.handle);
                if scanout_addr != 0 {
                    let _ = self.transport.gop_unmap_scanout(scanout_addr);
                }
                return Err(e);
            }
        };

        Ok(GopCeSession {
            mode,
            scanout_cpu_addr: scanout_addr,
            scanout_bo,
            ce_channel,
            pb_bo,
            pb_cpu_addr,
            fence_value: 0,
            use_counter: 0,
            imports: Vec::with_capacity(GOP_CE_IMPORT_CACHE_CAP),
        })
    }

    fn resolve_swap_import(
        &mut self,
        session: &mut GopCeSession,
        swap: &NgpSwap,
    ) -> Result<MappedBo, XnuNvidiaError> {
        session.use_counter = session.use_counter.wrapping_add(1);
        let stamp = session.use_counter;
        if swap.reserved != 0 {
            if let Some(entry) = session.imports.iter_mut().find(|e| {
                e.id == swap.reserved && e.address == swap.address && e.bytes == swap.bytes
            }) {
                entry.last_use = stamp;
                return Ok(entry.mapped);
            }
        }
        let mapped = self.import_user_range(
            swap.address,
            swap.bytes,
            NNV_MEM_FLAG_COHERENT | NNV_MEM_FLAG_USER_VISIBLE,
            NNV_PAGE_SIZE_4K,
        )?;
        if swap.reserved != 0 {
            if session.imports.len() >= GOP_CE_IMPORT_CACHE_CAP {
                if let Some((idx, _)) = session
                    .imports
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.last_use)
                {
                    let victim = session.imports.swap_remove(idx);
                    let _ = self.unmap_bo(victim.mapped.gpu_va, victim.mapped.bytes);
                    let _ = self.free_bo(victim.mapped.handle);
                }
            }
            session.imports.push(GopCeCachedImport {
                id: swap.reserved,
                address: swap.address,
                bytes: swap.bytes,
                last_use: stamp,
                mapped,
            });
        }
        Ok(mapped)
    }

    fn execute_gop_ce_swap(
        &mut self,
        session: &mut GopCeSession,
        swap: &NgpSwap,
        wait_timeout: Duration,
    ) -> Result<(), u32> {
        if swap.sequence == 0 {
            return Err(K_IO_RETURN_BAD_ARGUMENT);
        }
        if swap.format != NGP_BGRX8888 {
            return Err(K_IO_RETURN_UNSUPPORTED);
        }
        if swap.width as u64 != session.mode.width
            || swap.height as u64 != session.mode.height
            || swap.width == 0
            || swap.height == 0
        {
            return Err(K_IO_RETURN_BAD_ARGUMENT);
        }
        let row_bytes = swap.width.checked_mul(4).ok_or(K_IO_RETURN_BAD_ARGUMENT)?;
        if swap.stride < row_bytes as u64
            || swap.stride > u32::MAX as u64
            || (swap.address & 0xFFF) != 0
            || (swap.bytes & 0xFFF) != 0
            || swap.bytes == 0
        {
            return Err(K_IO_RETURN_BAD_ARGUMENT);
        }
        let need_src = (swap.height as u64 - 1)
            .checked_mul(swap.stride)
            .and_then(|v| v.checked_add(row_bytes as u64))
            .ok_or(K_IO_RETURN_BAD_ARGUMENT)?;
        if need_src > swap.bytes {
            return Err(K_IO_RETURN_BAD_ARGUMENT);
        }

        let src_bo = self
            .resolve_swap_import(session, swap)
            .map_err(|_| K_IO_RETURN_ERROR)?;
        let res = (|| -> Result<(), XnuNvidiaError> {
            let inband_l2 = (self.caps.io_coherent & NNV_CAPS_IOCOH_NO_CPU_CMO) != 0;
            let t0 = Instant::now();
            if !inband_l2 {
                self.sync_bo(src_bo.handle, NNV_SYNC_FLAG_FOR_GPU, 0, 0)?;
            }
            let t_src = Instant::now();
            session.fence_value = session.fence_value.wrapping_add(1).max(1);
            let fv = session.fence_value;

            let mut pb = PushBuf::with_capacity(64);
            pb.set_object(SUBCH_COPY, self.classes.copy);
            if inband_l2 {
                pushbuf_nvidia::gpfifo::l2_sysmem_invalidate(&mut pb, SUBCH_COPY);
            }
            if swap.stride == session.mode.stride && row_bytes as u64 == session.mode.stride {
                let total = row_bytes
                    .checked_mul(swap.height)
                    .ok_or(XnuNvidiaError::InvalidArgument("linear copy size overflow"))?;
                ce::copy_linear(&mut pb, src_bo.gpu_va, session.scanout_bo.gpu_va, total, true);
            } else {
                ce::copy_2d(
                    &mut pb,
                    src_bo.gpu_va,
                    swap.stride as u32,
                    session.scanout_bo.gpu_va,
                    session.mode.stride as u32,
                    row_bytes,
                    swap.height,
                    true,
                );
            }
            ce::semaphore_release_64_notify(&mut pb, session.pb_bo.gpu_va + GOP_CE_PB_SEM_OFFSET, fv);

            let words = pb.words();
            let pb_bytes = (words.len() as u64) * 4;
            if pb_bytes > GOP_CE_PB_SEM_OFFSET {
                return Err(XnuNvidiaError::InvalidArgument("CE pushbuf overflow"));
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    words.as_ptr(),
                    session.pb_cpu_addr as *mut u32,
                    words.len(),
                );
            }
            let pb_sync_len = (pb_bytes + 63) & !63;
            self.sync_bo(
                session.pb_bo.handle,
                NNV_SYNC_FLAG_FOR_GPU | NNV_SYNC_FLAG_CPU_ONLY,
                0,
                pb_sync_len,
            )?;
            self.submit_pushbuf(&session.ce_channel, session.pb_bo.gpu_va, &pb, fv)?;
            // Poll the actual CE 64-bit release semaphore in pb_bo (PTE.VOL=1, SYSMEMBAR)
            // instead of the kernel fence_page (which is never updated by CE hardware).
            let sem_ptr = (session.pb_cpu_addr + GOP_CE_PB_SEM_OFFSET) as *const u64;
            // Brief spin for ultra-short blits, then GA10B nonstall-IRQ kernel sleep (fallback poll).
            let mut deadline: Option<Instant> = None;
            let mut polls: u32 = 0;
            let mut completed = false;
            let mut tried_irq = false;
            loop {
                let _ = self.sync_bo(
                    session.pb_bo.handle,
                    NNV_SYNC_FLAG_FOR_CPU | NNV_SYNC_FLAG_CPU_ONLY,
                    GOP_CE_PB_SEM_OFFSET,
                    64,
                );
                fence(Ordering::Acquire);
                let got = unsafe { read_volatile(sem_ptr) };
                if got >= fv {
                    completed = true;
                    break;
                }
                polls = polls.saturating_add(1);
                if polls == 9 && !tried_irq {
                    tried_irq = true;
                    let timeout_ns = wait_timeout.as_nanos().min(u64::MAX as u128) as u64;
                    match self.wait_sem(session.pb_bo.handle, GOP_CE_PB_SEM_OFFSET, fv, timeout_ns) {
                        Ok(_) => {
                            completed = true;
                            break;
                        }
                        Err(XnuNvidiaError::Timeout) => break,
                        Err(_) => {} // Unsupported / interrupted -> fall back to polling loop
                    }
                }
                if polls > 16 {
                    let now = Instant::now();
                    match deadline {
                        None => deadline = Some(now + wait_timeout),
                        Some(d) if now >= d => break,
                        Some(_) => {}
                    }
                }
                if polls <= 16 {
                    for _ in 0..16 {
                        core::hint::spin_loop();
                    }
                } else if polls <= 64 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_micros(100));
                }
            }
            if !completed {
                return Err(XnuNvidiaError::Timeout);
            }
            let t_ce = Instant::now();
            // Tegra234 NVDisplay ISO is non-coherent and reads DRAM directly, so always flush
            // GA10B L2 dirty lines + FB flush (~10 us) after CE write regardless of inband_l2.
            let _ = self.sync_bo(session.scanout_bo.handle, NNV_SYNC_FLAG_FOR_CPU, 0, 0);
            let t_l2 = Instant::now();
            if fv == 1 || (fv % 120) == 0 {
                let msg = format!(
                    "fb-gpu CE swap #{} total={}us src={}us ce={}us l2={}us",
                    fv,
                    t_l2.duration_since(t0).as_micros(),
                    t_src.duration_since(t0).as_micros(),
                    t_ce.duration_since(t_src).as_micros(),
                    t_l2.duration_since(t_ce).as_micros(),
                );
                self.debug_log(&msg);
            }
            Ok(())
        })();

        if swap.reserved == 0 {
            let _ = self.unmap_bo(src_bo.gpu_va, src_bo.bytes);
            let _ = self.free_bo(src_bo.handle);
        }
        res.map_err(|_| K_IO_RETURN_ERROR)
    }

    /// Wait for one `fb-gpu=1` swap, blit via CE (`0xC7B5`), and always complete the swap.
    /// Returns `Ok(true)` when a swap was received and completed, `Ok(false)` on wait timeout.
    pub fn gop_ce_present_once(
        &mut self,
        session: &mut GopCeSession,
        timeout_ms: u64,
        wait_timeout: Duration,
        stats: &mut GopCePresentStats,
    ) -> Result<bool, XnuNvidiaError> {
        let swap = match self.transport.gop_wait_swap(timeout_ms) {
            Ok(s) => s,
            Err(XnuNvidiaError::Timeout) | Err(XnuNvidiaError::IoKit(K_IO_RETURN_TIMEOUT)) => {
                stats.timeouts += 1;
                return Ok(false);
            }
            Err(e) => return Err(e),
        };
        let status = match self.execute_gop_ce_swap(session, &swap, wait_timeout) {
            Ok(()) => {
                stats.presented += 1;
                0
            }
            Err(code) => {
                stats.failed += 1;
                code
            }
        };
        stats.last_sequence = swap.sequence;
        self.transport.gop_complete_swap(swap.sequence, status)?;
        Ok(true)
    }

    /// Run the `fb-gpu=1` CE present loop until `stop` is set or `max_frames` swaps are processed.
    pub fn run_gop_ce_present_loop(
        &mut self,
        session: &mut GopCeSession,
        timeout_ms: u64,
        wait_timeout: Duration,
        stop: &AtomicBool,
        max_frames: Option<u64>,
    ) -> Result<GopCePresentStats, XnuNvidiaError> {
        let mut stats = GopCePresentStats::default();
        while !stop.load(Ordering::Acquire) {
            if let Some(limit) = max_frames {
                if stats.presented + stats.failed >= limit {
                    break;
                }
            }
            let _ = self.gop_ce_present_once(session, timeout_ms, wait_timeout, &mut stats)?;
        }
        Ok(stats)
    }

    /// Release cached imports, pushbuffer BO, CE channel, and scanout mapping for a session.
    pub fn end_gop_ce_session(&mut self, session: GopCeSession) {
        for entry in session.imports {
            let _ = self.unmap_bo(entry.mapped.gpu_va, entry.mapped.bytes);
            let _ = self.free_bo(entry.mapped.handle);
        }
        let _ = self.destroy_channel(session.ce_channel.handle);
        let _ = self.unmap_bo_cpu(session.pb_bo.handle, session.pb_cpu_addr);
        let _ = self.unmap_bo(session.pb_bo.gpu_va, session.pb_bo.bytes);
        let _ = self.free_bo(session.pb_bo.handle);
        let _ = self.unmap_bo(session.scanout_bo.gpu_va, session.scanout_bo.bytes);
        let _ = self.free_bo(session.scanout_bo.handle);
        if session.scanout_cpu_addr != 0 {
            let _ = self.transport.gop_unmap_scanout(session.scanout_cpu_addr);
        }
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
            input: &[u8],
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
                    let mut req = NativeNvidiaAllocBoReq::default();
                    if input.len() >= core::mem::size_of::<NativeNvidiaAllocBoReq>() {
                        as_bytes_mut(&mut req).copy_from_slice(&input[..core::mem::size_of::<NativeNvidiaAllocBoReq>()]);
                    }
                    let sz = if req.size_bytes > 0 { req.size_bytes } else { 16384 };
                    let r = NativeNvidiaAllocBoResp { status: 0, bo_handle: h, allocated_bytes: sz, phys_addr_hint: 0x9000_0000 };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_MAP_BO => {
                    let mut req = NativeNvidiaMapBoReq::default();
                    if input.len() >= core::mem::size_of::<NativeNvidiaMapBoReq>() {
                        as_bytes_mut(&mut req).copy_from_slice(&input[..core::mem::size_of::<NativeNvidiaMapBoReq>()]);
                    }
                    let sz = if req.length_bytes > 0 { req.length_bytes } else { 16384 };
                    let va = self.next_va;
                    self.next_va += sz;
                    let r = NativeNvidiaMapBoResp { status: 0, reserved: 0, gpu_va: va, mapped_bytes: sz };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_IMPORT_USER_RANGE => {
                    let mut req = NativeNvidiaImportUserRangeReq::default();
                    if input.len() >= core::mem::size_of::<NativeNvidiaImportUserRangeReq>() {
                        as_bytes_mut(&mut req).copy_from_slice(&input[..core::mem::size_of::<NativeNvidiaImportUserRangeReq>()]);
                    }
                    let h = self.next_handle;
                    self.next_handle += 1;
                    let va = self.next_va;
                    self.next_va += req.size_bytes;
                    let r = NativeNvidiaImportUserRangeResp {
                        status: 0,
                        bo_handle: h,
                        gpu_va: va,
                        mapped_bytes: req.size_bytes,
                    };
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
                NNV_SEL_WAIT_SEM => {
                    let req = unsafe { core::ptr::read_unaligned(input.as_ptr().cast::<NativeNvidiaWaitSemReq>()) };
                    let (status, completed_value) = match req.target_value {
                        999 => (NNV_ERR_TIMEOUT, 0),
                        888 => (NNV_ERR_UNSUPPORTED, 0),
                        v => (NNV_OK, v),
                    };
                    let r = NativeNvidiaWaitSemResp { status, reserved: 0, completed_value };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_SET_PRIORITY => {
                    assert_eq!(input.len(), 32);
                    let req = unsafe { core::ptr::read_unaligned(input.as_ptr().cast::<NativeNvidiaSetPriorityReq>()) };
                    assert_eq!(req.hdr.selector, NNV_SEL_SET_PRIORITY);
                    assert_eq!(req.hdr.struct_size, 32);
                    let r = if req.priority > NNV_PRIO_HIGH {
                        NativeNvidiaSetPriorityResp {
                            status: NNV_ERR_UNSUPPORTED,
                            applied_priority: 0,
                            applied_timeslice_us: 0,
                            reserved: 0,
                        }
                    } else {
                        NativeNvidiaSetPriorityResp {
                            status: NNV_OK,
                            applied_priority: req.priority,
                            applied_timeslice_us: if req.timeslice_us == 0 { 1000 } else { req.timeslice_us },
                            reserved: 0,
                        }
                    };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_FREE_BO | NNV_SEL_UNMAP_BO | NNV_SEL_DESTROY_CHANNEL | NNV_SEL_DEBUG_LOG => Ok(0),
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

    struct CeHandoffMock {
        fence_box: Box<NativeNvidiaFencePage>,
        pb_mem: Box<[u8; 16384]>,
        scanout_mem: Box<[u8]>,
        io_coherent: u32,
        next_handle: u32,
        next_va: u64,
        swaps: std::collections::VecDeque<NgpSwap>,
        completed: Vec<(u64, u32)>,
        submitted_dwords: Vec<Vec<u32>>,
        imports: u32,
        direct_gop_imports: u32,
        scanout_mem_flags: Option<u32>,
        syncs: u32,
        sync_for_cpu: u32,
    }

    impl CeHandoffMock {
        fn new() -> Self {
            Self::with_io_coherent(1)
        }

        fn with_io_coherent(io_coherent: u32) -> Self {
            let mut fence_box: Box<NativeNvidiaFencePage> = Box::new(unsafe { core::mem::zeroed() });
            fence_box.magic = NATIVE_NV_FENCE_MAGIC;
            fence_box.abi_version = NATIVE_NV_ABI_VERSION;
            Self {
                fence_box,
                pb_mem: Box::new([0u8; 16384]),
                scanout_mem: vec![0u8; 0x870000].into_boxed_slice(),
                io_coherent,
                next_handle: 1,
                next_va: 0x1_0000_0000,
                swaps: std::collections::VecDeque::new(),
                completed: Vec::new(),
                submitted_dwords: Vec::new(),
                imports: 0,
                direct_gop_imports: 0,
                scanout_mem_flags: None,
                syncs: 0,
                sync_for_cpu: 0,
            }
        }
    }

    impl NvidiaXnuTransport for CeHandoffMock {
        fn call_struct_method(
            &mut self,
            selector: u32,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuNvidiaError> {
            match selector {
                NNV_SEL_QUERY_CAPS => {
                    let c = NativeNvidiaCaps {
                        abi_version: NATIVE_NV_ABI_VERSION,
                        chip_id: NATIVE_NV_CHIP_GA10B,
                        sm_version: 87,
                        io_coherent: self.io_coherent,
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
                    let b = as_bytes(&c);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_ALLOC_BO => {
                    let h = self.next_handle;
                    self.next_handle += 1;
                    let r = NativeNvidiaAllocBoResp {
                        status: 0,
                        bo_handle: h,
                        allocated_bytes: 16384,
                        phys_addr_hint: 0x2_0000_0000,
                    };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_MAP_BO => {
                    let va = self.next_va;
                    self.next_va += 0x100_0000;
                    let r = NativeNvidiaMapBoResp {
                        status: 0,
                        reserved: 0,
                        gpu_va: va,
                        mapped_bytes: 16384,
                    };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_IMPORT_USER_RANGE => {
                    self.imports += 1;
                    let req = unsafe { core::ptr::read_unaligned(input.as_ptr().cast::<NativeNvidiaImportUserRangeReq>()) };
                    if (req.mem_flags & NNV_MEM_FLAG_GOP_SCANOUT) != 0 && req.user_addr == 0 {
                        self.direct_gop_imports += 1;
                        self.scanout_mem_flags = Some(req.mem_flags);
                    }
                    let h = self.next_handle;
                    self.next_handle += 1;
                    let va = self.next_va;
                    self.next_va += 0x100_0000;
                    let r = NativeNvidiaImportUserRangeResp {
                        status: NNV_OK,
                        bo_handle: h,
                        gpu_va: va,
                        mapped_bytes: req.size_bytes,
                    };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_SYNC_BO => {
                    self.syncs += 1;
                    let req = unsafe { core::ptr::read_unaligned(input.as_ptr().cast::<NativeNvidiaSyncBoReq>()) };
                    if (req.sync_flags & NNV_SYNC_FLAG_FOR_CPU) != 0
                        && (req.sync_flags & NNV_SYNC_FLAG_CPU_ONLY) == 0
                    {
                        self.sync_for_cpu += 1;
                    }
                    let r = NativeNvidiaSyncBoResp { status: 0, reserved: 0 };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_CREATE_CHANNEL => {
                    let req = unsafe { core::ptr::read_unaligned(input.as_ptr().cast::<NativeNvidiaCreateChannelReq>()) };
                    assert_eq!(req.engine_class, 0xC7B5);
                    let r = NativeNvidiaCreateChannelResp {
                        status: 0,
                        channel_handle: 9,
                        hw_channel_id: 2,
                        fence_slot: req.fence_slot,
                        gpfifo_gpu_va: 0x3_0000_0000,
                        userd_gpu_va: 0x3_0001_0000,
                    };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_SUBMIT_GPFIFO => {
                    let req = unsafe { core::ptr::read_unaligned(input.as_ptr().cast::<NativeNvidiaSubmitReq>()) };
                    let dwords_cnt = ((req.entries[0].entry1 >> 10) & 0x1F_FFFF) as usize;
                    let ptr = self.pb_mem.as_ptr().cast::<u32>();
                    let slice = unsafe { core::slice::from_raw_parts(ptr, dwords_cnt) };
                    self.submitted_dwords.push(slice.to_vec());
                    self.fence_box.completed[59] = req.fence_value;
                    unsafe {
                        let sem_ptr = self
                            .pb_mem
                            .as_mut_ptr()
                            .add(GOP_CE_PB_SEM_OFFSET as usize)
                            .cast::<u64>();
                        core::ptr::write_volatile(sem_ptr, req.fence_value);
                    }
                    let r = NativeNvidiaSubmitResp {
                        status: 0,
                        gp_put: self.submitted_dwords.len() as u32,
                        submitted_fence: req.fence_value,
                    };
                    let b = as_bytes(&r);
                    output[..b.len()].copy_from_slice(b);
                    Ok(b.len())
                }
                NNV_SEL_FREE_BO | NNV_SEL_UNMAP_BO | NNV_SEL_DESTROY_CHANNEL | NNV_SEL_DEBUG_LOG => Ok(0),
                _ => Err(XnuNvidiaError::Unsupported("unexpected selector")),
            }
        }

        fn map_fence_page(&mut self) -> Option<*const NativeNvidiaFencePage> {
            Some(self.fence_box.as_ref() as *const NativeNvidiaFencePage)
        }

        fn map_bo_cpu(&mut self, _bo_handle: u32) -> Result<(u64, u64), XnuNvidiaError> {
            Ok((self.pb_mem.as_mut_ptr() as u64, self.pb_mem.len() as u64))
        }

        fn import_iosurface(&mut self, _desc: &IosurfaceImportDesc) -> Result<u32, XnuNvidiaError> {
            Err(XnuNvidiaError::Unsupported("unused"))
        }

        fn gop_present(&mut self, _req: &NgpPresent) -> Result<NgpTransfer, XnuNvidiaError> {
            Err(XnuNvidiaError::Unsupported("unused"))
        }

        fn gop_query_mode(&mut self) -> Result<NgpMode, XnuNvidiaError> {
            Ok(NgpMode {
                version: NGP_VERSION,
                format: NGP_BGRX8888,
                width: 1920,
                height: 1080,
                stride: 8192,
                bytes: 0x870000,
            })
        }

        fn gop_map_scanout(&mut self) -> Result<(u64, u64), XnuNvidiaError> {
            // Ensure 4 KiB alignment in host heap by rounding up into scanout_mem.
            let raw = self.scanout_mem.as_mut_ptr() as u64;
            assert!(self.scanout_mem.len() == 0x870000);
            Ok((raw & !0xFFF, 0x870000))
        }

        fn gop_wait_swap(&mut self, _timeout_ms: u64) -> Result<NgpSwap, XnuNvidiaError> {
            self.swaps.pop_front().ok_or(XnuNvidiaError::Timeout)
        }

        fn gop_complete_swap(&mut self, sequence: u64, status: u32) -> Result<(), XnuNvidiaError> {
            self.completed.push((sequence, status));
            Ok(())
        }
    }

    #[test]
    fn gop_ce_present_loop_strided_cache_and_fallback() {
        let mut dev = NvidiaXnuDevice::open(CeHandoffMock::new()).unwrap();
        let mut session = dev.begin_gop_ce_session(59).unwrap();
        assert_eq!(session.mode().stride, 8192);
        assert_eq!(dev.transport.imports, 1); // scanout imported once
        assert_eq!(dev.transport.direct_gop_imports, 1); // used kernel-direct GOP_SCANOUT import

        // Swap 1: 1920x1080 BGRA, src stride 7680 -> dst stride 8192 (uses CE copy_2d)
        dev.transport.swaps.push_back(NgpSwap {
            sequence: 1,
            address: 0x5_0000_0000,
            bytes: 0x7EC000, // 8306688 (4K aligned)
            stride: 7680,
            width: 1920,
            height: 1080,
            format: NGP_BGRX8888,
            reserved: 7,
        });
        // Swap 2: same surface id 7 (hits import cache, zero new import)
        dev.transport.swaps.push_back(NgpSwap {
            sequence: 2,
            address: 0x5_0000_0000,
            bytes: 0x7EC000,
            stride: 7680,
            width: 1920,
            height: 1080,
            format: NGP_BGRX8888,
            reserved: 7,
        });
        // Swap 3: RGBA16F unsupported by direct CE copy -> completes with kIOReturnUnsupported
        dev.transport.swaps.push_back(NgpSwap {
            sequence: 3,
            address: 0x6_0000_0000,
            bytes: 0xFD8000,
            stride: 15360,
            width: 1920,
            height: 1080,
            format: NGP_RGBA16F_ENCODED,
            reserved: 8,
        });

        let stop = AtomicBool::new(false);
        let stats = dev
            .run_gop_ce_present_loop(&mut session, 16, Duration::from_millis(50), &stop, Some(3))
            .unwrap();
        assert_eq!(stats.presented, 2);
        assert_eq!(stats.failed, 1);
        assert_eq!(stats.last_sequence, 3);
        assert_eq!(dev.transport.imports, 2); // scanout + cached id 7
        assert_eq!(dev.transport.sync_for_cpu, 2); // L2 flushed after each presented CE swap
        assert_eq!(session.cached_import_count(), 1);
        assert_eq!(
            dev.transport.completed,
            vec![(1, 0), (2, 0), (3, K_IO_RETURN_UNSUPPORTED)]
        );
        // Verify 2D copy pushbuf encodes src_pitch=7680, dst_pitch=8192, row_bytes=7680, rows=1080
        let pb0 = &dev.transport.submitted_dwords[0];
        assert!(pb0.windows(4).any(|w| w == [7680, 8192, 7680, 1080]));
        // Verify LAUNCH_DMA includes MULTI_LINE_ENABLE (1<<9) | SRC_PITCH | DST_PITCH | FLUSH | NON_PIPELINED
        assert!(pb0.contains(&(ce::XFER_NON_PIPELINED | ce::SRC_PITCH | ce::DST_PITCH | ce::MULTI_LINE_ENABLE | ce::FLUSH_ENABLE)));

        // Idle wait returns Ok(false) and increments timeouts
        let mut idle_stats = GopCePresentStats::default();
        assert!(!dev
            .gop_ce_present_once(&mut session, 16, Duration::from_millis(10), &mut idle_stats)
            .unwrap());
        assert_eq!(idle_stats.timeouts, 1);

        dev.end_gop_ce_session(session);
    }

    #[test]
    fn gop_ce_swap_flushes_l2_and_uses_ncoh_with_no_cpu_cmo() {
        let mut dev = NvidiaXnuDevice::open(CeHandoffMock::with_io_coherent(
            1 | NNV_CAPS_IOCOH_NO_CPU_CMO,
        ))
        .unwrap();
        let mut session = dev.begin_gop_ce_session(59).unwrap();
        assert_eq!(
            dev.transport.scanout_mem_flags,
            Some(NNV_MEM_FLAG_VOLATILE | NNV_MEM_FLAG_GOP_SCANOUT)
        );
        dev.transport.swaps.push_back(NgpSwap {
            sequence: 1,
            address: 0x5_0000_0000,
            bytes: 0x7EC000,
            stride: 7680,
            width: 1920,
            height: 1080,
            format: NGP_BGRX8888,
            reserved: 7,
        });
        let mut stats = GopCePresentStats::default();
        assert!(dev
            .gop_ce_present_once(&mut session, 16, Duration::from_millis(50), &mut stats)
            .unwrap());
        assert_eq!(stats.presented, 1);
        assert_eq!(dev.transport.sync_for_cpu, 1);
        dev.end_gop_ce_session(session);
    }

    #[test]
    fn wait_sem_ok_timeout_unsupported_and_alignment() {
        let mut dev = NvidiaXnuDevice::open(MockTransport::new(NGP_BGRX8888)).unwrap();
        assert_eq!(dev.wait_sem(1, 0, 55, 5_000_000).unwrap(), 55);
        assert!(matches!(dev.wait_sem(1, 8, 999, 1_000_000), Err(XnuNvidiaError::Timeout)));
        assert!(matches!(
            dev.wait_sem(1, 8, 888, 1_000_000),
            Err(XnuNvidiaError::AbiStatus(NNV_ERR_UNSUPPORTED))
        ));
        assert!(matches!(
            dev.wait_sem(0, 0, 1, 1_000_000),
            Err(XnuNvidiaError::InvalidArgument(_))
        ));
        assert!(matches!(
            dev.wait_sem(1, 4, 1, 1_000_000),
            Err(XnuNvidiaError::InvalidArgument(_))
        ));
    }

    #[test]
    fn multi_gb_alloc_map_and_import_64bit_sizes() {
        let mut dev = NvidiaXnuDevice::open(MockTransport::new(NGP_BGRX8888)).unwrap();
        let sz_16g: u64 = 16u64 << 30;
        let bo = dev.alloc_bo(sz_16g, NNV_MEM_FLAG_COHERENT, NNV_PAGE_SIZE_4K).unwrap();
        assert_eq!(bo.allocated_bytes, sz_16g);
        let mapped = dev
            .map_bo(bo.bo_handle, NNV_PAGE_SIZE_64K, 0, sz_16g, NNV_MEM_FLAG_COHERENT)
            .unwrap();
        assert_eq!(mapped.bytes, sz_16g);
        dev.unmap_bo(mapped.gpu_va, sz_16g).unwrap();
        dev.free_bo(bo.bo_handle).unwrap();

        let sz_32g: u64 = 32u64 << 30;
        assert!(sz_32g <= NATIVE_NV_MAX_BO_BYTES);
        let imp = dev
            .import_user_range(0x10_0000_0000, sz_32g, NNV_MEM_FLAG_COHERENT, NNV_PAGE_SIZE_64K)
            .unwrap();
        assert_eq!(imp.bytes, sz_32g);
        dev.free_bo(imp.handle).unwrap();
    }

    #[test]
    fn set_priority_abi_encoding_and_unsupported() {
        assert_eq!(core::mem::size_of::<NativeNvidiaSetPriorityReq>(), 32);
        assert_eq!(core::mem::size_of::<NativeNvidiaSetPriorityResp>(), 16);
        let mut dev = NvidiaXnuDevice::open(MockTransport::new(NGP_BGRX8888)).unwrap();
        let resp = dev.set_priority(0xFFFF_FFFF, NNV_PRIO_HIGH, 0).unwrap();
        assert_eq!(resp.status, NNV_OK);
        assert_eq!(resp.applied_priority, NNV_PRIO_HIGH);
        assert_eq!(resp.applied_timeslice_us, 1000);
        let resp2 = dev.set_priority(7, NNV_PRIO_LOW, 250).unwrap();
        assert_eq!(resp2.applied_priority, NNV_PRIO_LOW);
        assert_eq!(resp2.applied_timeslice_us, 250);
        assert!(matches!(
            dev.set_priority(0xFFFF_FFFF, 99, 0),
            Err(XnuNvidiaError::AbiStatus(NNV_ERR_UNSUPPORTED))
        ));
    }
}
