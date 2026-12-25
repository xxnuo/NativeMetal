// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Exact `#[repr(C)]` Rust bindings for `UniXNU-nvidia-gpu/include/NativeNvidiaABI.h` v1
//! and `NativeGOPWire.h` v1 with compile-time layout proofs.

use core::mem::size_of;

pub const NATIVE_NV_ABI_VERSION: u32 = 1;
pub const NATIVE_NV_MIG_MAX_BYTES: usize = 4080;
pub const NATIVE_NV_MAX_GPFIFO_BATCH: usize = 128;
pub const NATIVE_NV_MAX_MAP_PAGES: usize = 256;
pub const NATIVE_NV_MAX_BO_BYTES: u64 = 48u64 << 30;
pub const NATIVE_NV_FENCE_SLOTS: usize = 64;
pub const NATIVE_NV_FENCE_MAGIC: u32 = 0x4E46_564E; // "NVFN"

pub const NATIVE_NV_CHIP_GA10B: u32 = 0x0000_017b;
pub const NATIVE_NV_CHIP_GB10B_SM100: u32 = 0x0000_01ab;
pub const NATIVE_NV_CHIP_GB10B_SM120: u32 = 0x0000_01b0;

pub const NNV_SEL_QUERY_CAPS: u32 = 0;
pub const NNV_SEL_ALLOC_BO: u32 = 1;
pub const NNV_SEL_FREE_BO: u32 = 2;
pub const NNV_SEL_MAP_BO: u32 = 3;
pub const NNV_SEL_UNMAP_BO: u32 = 4;
pub const NNV_SEL_CREATE_CHANNEL: u32 = 5;
pub const NNV_SEL_DESTROY_CHANNEL: u32 = 6;
pub const NNV_SEL_SUBMIT_GPFIFO: u32 = 7;
pub const NNV_SEL_WAIT_FENCE: u32 = 8;
pub const NNV_SEL_IMPORT_USER_RANGE: u32 = 9;
pub const NNV_SEL_SYNC_BO: u32 = 10;
pub const NNV_SEL_DEBUG_LOG: u32 = 11;
pub const NNV_SEL_WAIT_SEM: u32 = 12;
pub const NNV_SEL_SET_PRIORITY: u32 = 13;

pub const NNV_PRIO_LOW: u32 = 0;
pub const NNV_PRIO_MEDIUM: u32 = 1;
pub const NNV_PRIO_HIGH: u32 = 2;

pub const NATIVE_NV_OPEN_TYPE_METAL: u32 = 0x4E56;
pub const NATIVE_NV_BO_MEM_TYPE_FLAG: u32 = 0x8000_0000;

pub const NNV_SYNC_FLAG_FOR_GPU: u32 = 1 << 0;
pub const NNV_SYNC_FLAG_FOR_CPU: u32 = 1 << 1;
pub const NNV_SYNC_FLAG_CPU_ONLY: u32 = 1 << 2;

pub const NNV_OK: i32 = 0;
pub const NNV_ERR_INVALID_ARG: i32 = -1;
pub const NNV_ERR_NO_MEMORY: i32 = -2;
pub const NNV_ERR_NOT_FOUND: i32 = -3;
pub const NNV_ERR_BUSY: i32 = -4;
pub const NNV_ERR_TIMEOUT: i32 = -5;
pub const NNV_ERR_HW_FAULT: i32 = -6;
pub const NNV_ERR_VERSION_MISMATCH: i32 = -7;
pub const NNV_ERR_UNSUPPORTED: i32 = -8;

pub const NNV_MEM_FLAG_COHERENT: u32 = 1 << 0;
pub const NNV_MEM_FLAG_READ_ONLY: u32 = 1 << 1;
pub const NNV_MEM_FLAG_BIG_PAGE_64K: u32 = 1 << 2;
pub const NNV_MEM_FLAG_VOLATILE: u32 = 1 << 3;
pub const NNV_MEM_FLAG_PRIVILEGED: u32 = 1 << 4;
pub const NNV_MEM_FLAG_USER_VISIBLE: u32 = 1 << 5;
pub const NNV_MEM_FLAG_GOP_SCANOUT: u32 = 1 << 6;

pub const NNV_PAGE_SIZE_4K: u32 = 4096;
pub const NNV_PAGE_SIZE_16K_XNU: u32 = 16384;
pub const NNV_PAGE_SIZE_64K: u32 = 65536;
pub const NNV_PAGE_SIZE_2M: u32 = 2 * 1024 * 1024;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaHeader {
    pub abi_version: u32,
    pub selector: u32,
    pub struct_size: u32,
    pub flags: u32,
}

impl NativeNvidiaHeader {
    pub const fn new(selector: u32, struct_size: usize) -> Self {
        Self {
            abi_version: NATIVE_NV_ABI_VERSION,
            selector,
            struct_size: struct_size as u32,
            flags: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaCaps {
    pub abi_version: u32,
    pub chip_id: u32,
    pub sm_version: u32,
    pub io_coherent: u32,
    pub class_gpfifo: u32,
    pub class_3d: u32,
    pub class_compute: u32,
    pub class_copy: u32,
    pub qmd_size_bytes: u32,
    pub sph_size_bytes: u32,
    pub num_gpc: u32,
    pub num_tpc_per_gpc: u32,
    pub page_table_levels: u32,
    pub big_page_size: u32,
    pub va_range_start: u64,
    pub va_range_end: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaAllocBoReq {
    pub hdr: NativeNvidiaHeader,
    pub size_bytes: u64,
    pub mem_flags: u32,
    pub align_bytes: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaAllocBoResp {
    pub status: i32,
    pub bo_handle: u32,
    pub allocated_bytes: u64,
    pub phys_addr_hint: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaFreeBoReq {
    pub hdr: NativeNvidiaHeader,
    pub bo_handle: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaMapBoReq {
    pub hdr: NativeNvidiaHeader,
    pub bo_handle: u32,
    pub page_size_bytes: u32,
    pub requested_gpu_va: u64,
    pub offset_bytes: u64,
    pub length_bytes: u64,
    pub map_flags: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaMapBoResp {
    pub status: i32,
    pub reserved: u32,
    pub gpu_va: u64,
    pub mapped_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaUnmapBoReq {
    pub hdr: NativeNvidiaHeader,
    pub gpu_va: u64,
    pub length_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaCreateChannelReq {
    pub hdr: NativeNvidiaHeader,
    pub engine_class: u32,
    pub gpfifo_entries: u32,
    pub fence_slot: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaCreateChannelResp {
    pub status: i32,
    pub channel_handle: u32,
    pub hw_channel_id: u32,
    pub fence_slot: u32,
    pub gpfifo_gpu_va: u64,
    pub userd_gpu_va: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaDestroyChannelReq {
    pub hdr: NativeNvidiaHeader,
    pub channel_handle: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaGpfifoEntry {
    pub entry0: u32,
    pub entry1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaSubmitReq {
    pub hdr: NativeNvidiaHeader,
    pub channel_handle: u32,
    pub entry_count: u32,
    pub fence_value: u64,
    pub submit_flags: u32,
    pub reserved: u32,
    pub entries: [NativeNvidiaGpfifoEntry; NATIVE_NV_MAX_GPFIFO_BATCH],
}

impl Default for NativeNvidiaSubmitReq {
    fn default() -> Self {
        Self {
            hdr: NativeNvidiaHeader::new(NNV_SEL_SUBMIT_GPFIFO, size_of::<Self>()),
            channel_handle: 0,
            entry_count: 0,
            fence_value: 0,
            submit_flags: 0,
            reserved: 0,
            entries: [NativeNvidiaGpfifoEntry::default(); NATIVE_NV_MAX_GPFIFO_BATCH],
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaSubmitResp {
    pub status: i32,
    pub gp_put: u32,
    pub submitted_fence: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaWaitFenceReq {
    pub hdr: NativeNvidiaHeader,
    pub fence_slot: u32,
    pub timeout_ms: u32,
    pub target_value: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaWaitFenceResp {
    pub status: i32,
    pub reserved: u32,
    pub completed_value: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaImportUserRangeReq {
    pub hdr: NativeNvidiaHeader,
    pub user_addr: u64,
    pub size_bytes: u64,
    pub mem_flags: u32,
    pub page_size_bytes: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaImportUserRangeResp {
    pub status: i32,
    pub bo_handle: u32,
    pub gpu_va: u64,
    pub mapped_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaSyncBoReq {
    pub hdr: NativeNvidiaHeader,
    pub bo_handle: u32,
    pub sync_flags: u32,
    pub offset_bytes: u64,
    pub length_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaSyncBoResp {
    pub status: i32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NativeNvidiaDebugLogReq {
    pub hdr: NativeNvidiaHeader,
    pub message: [u8; 240],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaWaitSemReq {
    pub hdr: NativeNvidiaHeader,
    pub bo_handle: u32,
    pub reserved: u32,
    pub offset_bytes: u64,
    pub target_value: u64,
    pub timeout_ns: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeNvidiaWaitSemResp {
    pub status: i32,
    pub reserved: u32,
    pub completed_value: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeNvidiaSetPriorityReq {
    pub hdr: NativeNvidiaHeader,
    pub channel_id: u32,      // 0xFFFF_FFFF = all channels of client + default for new channels
    pub priority: u32,
    pub timeslice_us: u32,    // 0 = kernel default for priority
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeNvidiaSetPriorityResp {
    pub status: i32,
    pub applied_priority: u32,
    pub applied_timeslice_us: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NativeNvidiaFencePage {
    pub magic: u32,
    pub abi_version: u32,
    pub fault_count: u32,
    pub last_fault_code: u32,
    pub last_fault_va: u64,
    pub reserved: [u64; 5],
    pub completed: [u64; NATIVE_NV_FENCE_SLOTS],
    pub timestamps: [u64; NATIVE_NV_FENCE_SLOTS],
    pub pad: [u8; 4096 - 64 - (NATIVE_NV_FENCE_SLOTS * 16)],
}

// ---- NativeGOPWire.h v1 ----
pub const NGP_VERSION: u32 = 1;
pub const NGP_BGRX8888: u32 = 1;
pub const NGP_RGBA16F_LINEAR: u32 = 2;
pub const NGP_RGBA16F_ENCODED: u32 = 3;

pub const NGP_METHOD_MODE: u32 = 0;
pub const NGP_METHOD_PRESENT: u32 = 1;
pub const NGP_METHOD_WAIT_SWAP: u32 = 2;
pub const NGP_METHOD_COMPLETE_SWAP: u32 = 3;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpMode {
    pub version: u32,
    pub format: u32,
    pub width: u64,
    pub height: u64,
    pub stride: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpPresent {
    pub address: u64,
    pub bytes: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpTransfer {
    pub sequence: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpWait {
    pub timeout_ms: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpSwap {
    pub sequence: u64,
    pub address: u64,
    pub bytes: u64,
    pub stride: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpComplete {
    pub sequence: u64,
    pub status: u32,
    pub reserved: u32,
}

#[inline]
pub fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }
}

#[inline]
pub fn as_bytes_mut<T: Copy>(v: &mut T) -> &mut [u8] {
    unsafe { core::slice::from_raw_parts_mut((v as *mut T).cast::<u8>(), size_of::<T>()) }
}

const _: () = {
    assert!(size_of::<NativeNvidiaHeader>() == 16);
    assert!(size_of::<NativeNvidiaCaps>() == 72);
    assert!(size_of::<NativeNvidiaAllocBoReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaMapBoReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaCreateChannelReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaSubmitReq>() == 1064);
    assert!(size_of::<NativeNvidiaSubmitReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaWaitFenceReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaImportUserRangeReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaSyncBoReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaDebugLogReq>() == 256);
    assert!(size_of::<NativeNvidiaDebugLogReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaWaitSemReq>() == 48);
    assert!(size_of::<NativeNvidiaWaitSemReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaWaitSemResp>() == 16);
    assert!(size_of::<NativeNvidiaWaitSemResp>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaSetPriorityReq>() == 32);
    assert!(size_of::<NativeNvidiaSetPriorityReq>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaSetPriorityResp>() == 16);
    assert!(size_of::<NativeNvidiaSetPriorityResp>() <= NATIVE_NV_MIG_MAX_BYTES);
    assert!(size_of::<NativeNvidiaFencePage>() == 4096);
    assert!(size_of::<NgpMode>() == 40);
    assert!(size_of::<NgpPresent>() == 32);
    assert!(size_of::<NgpTransfer>() == 16);
    assert!(size_of::<NgpWait>() == 8);
    assert!(size_of::<NgpSwap>() == 48);
    assert!(size_of::<NgpComplete>() == 16);
};
