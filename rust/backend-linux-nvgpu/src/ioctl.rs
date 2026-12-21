// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Exact Orin L4T (`nvgpu.h`, `nvgpu-ctrl.h`, `nvgpu-as.h`, `nvmap.h`) ioctl ABI.
//! Verified directly via C `sizeof`/`offsetof`/ioctl-value probe against live Orin UAPI headers.

pub const NVMAP_HEAP_IOVMM: u32 = 1 << 30;
pub const NVMAP_HANDLE_WRITE_COMBINE: u32 = 1;
pub const NVMAP_HANDLE_INNER_CACHEABLE: u32 = 2;

pub const NVMAP_IOC_CREATE: u64 = 0xc008_4e00;
pub const NVMAP_IOC_ALLOC: u64 = 0x4020_4e03;
pub const NVMAP_IOC_FREE: u64 = 0x0000_4e04;
pub const NVMAP_IOC_GET_FD: u64 = 0xc008_4e0f;

pub const NVGPU_GPU_IOCTL_GET_CHARACTERISTICS: u64 = 0xc010_4705;
pub const NVGPU_GPU_IOCTL_ALLOC_AS: u64 = 0xc040_4708;
pub const NVGPU_GPU_IOCTL_OPEN_TSG: u64 = 0xc018_4709;
pub const NVGPU_GPU_IOCTL_OPEN_CHANNEL: u64 = 0xc004_470b;

pub const NVGPU_AS_IOCTL_BIND_CHANNEL: u64 = 0xc004_4101;
pub const NVGPU_AS_IOCTL_MAP_BUFFER_EX: u64 = 0xc028_4107;
pub const NVGPU_AS_IOCTL_UNMAP_BUFFER: u64 = 0xc008_4105;

pub const NVGPU_TSG_IOCTL_BIND_CHANNEL_EX: u64 = 0xc018_540b;

pub const NVGPU_IOCTL_CHANNEL_ALLOC_OBJ_CTX: u64 = 0xc010_486c;
pub const NVGPU_IOCTL_CHANNEL_SETUP_BIND: u64 = 0xc068_4880;
pub const NVGPU_IOCTL_CHANNEL_SUBMIT_GPFIFO: u64 = 0xc018_486b;
pub const NVGPU_IOCTL_CHANNEL_ENABLE: u64 = 0x0000_4871;
pub const NVGPU_IOCTL_CHANNEL_DISABLE: u64 = 0x0000_4872;
pub const NVGPU_IOCTL_CHANNEL_SET_TIMEOUT: u64 = 0x4004_480b;

pub const NVGPU_GPU_IOCTL_ALLOC_AS_FLAGS_UNIFIED_VA: u32 = 1 << 1;
pub const NVGPU_AS_MAP_BUFFER_FLAGS_CACHEABLE: u32 = 1 << 2;
pub const NVGPU_AS_MAP_BUFFER_FLAGS_SYSTEM_COHERENT: u32 = 1 << 9;
pub const NVGPU_SUBMIT_GPFIFO_FLAGS_HW_FORMAT: u32 = 1 << 2;
pub const NVGPU_SUBMIT_GPFIFO_FLAGS_FENCE_GET: u32 = 1 << 1;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvmapCreateHandle {
    pub size_or_fd: u32,
    pub handle: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvmapAllocHandle {
    pub handle: u32,
    pub heap_mask: u32,
    pub flags: u32,
    pub align: u32,
    pub numa_nid: i32,
    pub _pad: u32,
    pub va: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuGpuGetCharacteristics {
    pub buf_size: u64,
    pub buf_addr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvgpuGpuCharacteristicsBuf {
    pub raw: [u8; 344],
}

impl Default for NvgpuGpuCharacteristicsBuf {
    fn default() -> Self {
        Self { raw: [0u8; 344] }
    }
}

impl NvgpuGpuCharacteristicsBuf {
    pub fn u32_at(&self, off: usize) -> u32 {
        u32::from_ne_bytes([self.raw[off], self.raw[off + 1], self.raw[off + 2], self.raw[off + 3]])
    }
    pub fn u64_at(&self, off: usize) -> u64 {
        u64::from_ne_bytes([
            self.raw[off], self.raw[off + 1], self.raw[off + 2], self.raw[off + 3],
            self.raw[off + 4], self.raw[off + 5], self.raw[off + 6], self.raw[off + 7],
        ])
    }
    pub fn arch(&self) -> u32 { self.u32_at(0) }
    pub fn impl_id(&self) -> u32 { self.u32_at(4) }
    pub fn rev(&self) -> u32 { self.u32_at(8) }
    pub fn num_gpc(&self) -> u32 { self.u32_at(12) }
    pub fn num_tpc_per_gpc(&self) -> u32 { self.u32_at(40) }
    pub fn big_page_size(&self) -> u32 { self.u32_at(48) }
    pub fn flags(&self) -> u64 { self.u64_at(72) }
    pub fn threed_class(&self) -> u32 { self.u32_at(84) }
    pub fn compute_class(&self) -> u32 { self.u32_at(88) }
    pub fn gpfifo_class(&self) -> u32 { self.u32_at(92) }
    pub fn dma_copy_class(&self) -> u32 { self.u32_at(100) }
    pub fn chipname(&self) -> String {
        let slice = &self.raw[168..176];
        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        String::from_utf8_lossy(&slice[..end]).into_owned()
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuAllocAsArgs {
    pub big_page_size: u32,
    pub as_fd: i32,
    pub flags: u32,
    pub reserved: u32,
    pub va_range_start: u64,
    pub va_range_end: u64,
    pub va_range_split: u64,
    pub padding: [u32; 6],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuGpuOpenTsgArgs {
    pub tsg_fd: u32,
    pub flags: u32,
    pub share_token: [u8; 16],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuGpuOpenChannelArgs {
    pub runlist_id_or_fd: i32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuAsBindChannelArgs {
    pub channel_fd: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuAsMapBufferExArgs {
    pub flags: u32,
    pub compr_kind: i16,
    pub incompr_kind: i16,
    pub dmabuf_fd: u32,
    pub page_size: u32,
    pub buffer_offset: u64,
    pub mapping_size: u64,
    pub offset: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuAsUnmapBufferArgs {
    pub offset: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuTsgBindChannelExArgs {
    pub channel_fd: i32,
    pub subcontext_id: u32,
    pub reserved: [u8; 16],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuAllocObjCtxArgs {
    pub class_num: u32,
    pub flags: u32,
    pub obj_id: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuChannelSetupBindArgs {
    pub num_gpfifo_entries: u32,
    pub num_inflight_jobs: u32,
    pub flags: u32,
    pub userd_dmabuf_fd: i32,
    pub gpfifo_dmabuf_fd: i32,
    pub work_submit_token: u32,
    pub userd_dmabuf_offset: u64,
    pub gpfifo_dmabuf_offset: u64,
    pub gpfifo_gpu_va: u64,
    pub userd_gpu_va: u64,
    pub usermode_mmio_gpu_va: u64,
    pub hw_channel_id: u32,
    pub _pad: u32,
    pub reserved: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuGpfifoEntry {
    pub entry0: u32,
    pub entry1: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuFence {
    pub id: u32,
    pub value: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NvgpuSubmitGpfifoArgs {
    pub gpfifo: u64,
    pub num_entries: u32,
    pub flags: u32,
    pub fence: NvgpuFence,
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn uapi_struct_sizes_match_orin_headers() {
        assert_eq!(size_of::<NvmapCreateHandle>(), 8);
        assert_eq!(size_of::<NvmapAllocHandle>(), 32);
        assert_eq!(size_of::<NvgpuGpuGetCharacteristics>(), 16);
        assert_eq!(size_of::<NvgpuAllocAsArgs>(), 64);
        assert_eq!(size_of::<NvgpuGpuOpenTsgArgs>(), 24);
        assert_eq!(size_of::<NvgpuGpuOpenChannelArgs>(), 4);
        assert_eq!(size_of::<NvgpuAsBindChannelArgs>(), 4);
        assert_eq!(size_of::<NvgpuAsMapBufferExArgs>(), 40);
        assert_eq!(size_of::<NvgpuAsUnmapBufferArgs>(), 8);
        assert_eq!(size_of::<NvgpuTsgBindChannelExArgs>(), 24);
        assert_eq!(size_of::<NvgpuAllocObjCtxArgs>(), 16);
        assert_eq!(size_of::<NvgpuChannelSetupBindArgs>(), 104);
        assert_eq!(size_of::<NvgpuSubmitGpfifoArgs>(), 24);
        assert_eq!(offset_of!(NvgpuAsMapBufferExArgs, offset), 32);
        assert_eq!(offset_of!(NvgpuChannelSetupBindArgs, hw_channel_id), 64);
    }
}
