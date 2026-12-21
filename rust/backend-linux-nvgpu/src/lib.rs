// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Linux Orin `GA10B` (`nvmap` + `nvhost-*-gpu`) userspace backend.
//!
//! Targets live L4T `/dev/nvmap` + `/dev/nvhost-ctrl-gpu` using exact ioctl layouts
//! verified against Orin `jetson_39.2.2_GA` UAPI headers (`src/ioctl.rs`).

pub mod ioctl;

use std::ffi::CStr;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::io::{AsRawFd, FromRawFd, RawFd};
use std::ptr;
use std::sync::atomic::{fence, Ordering};
use std::time::{Duration, Instant};

use pushbuf_nvidia::{encode_gpfifo_entry, NvClassTable, PushBuf};

use crate::ioctl::*;

pub const DEFAULT_NVMAP_NODE: &str = "/dev/nvmap";
pub const DEFAULT_NVGPU_CTRL_NODE: &str = "/dev/nvhost-ctrl-gpu";

const O_RDWR_C: i32 = 2;
const PROT_READ_WRITE: i32 = 1 | 2;
const MAP_SHARED_C: i32 = 1;
const MAP_FAILED_PTR: *mut u8 = !0usize as *mut u8;

unsafe extern "C" {
    fn ioctl(fd: i32, request: u64, ...) -> i32;
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn close(fd: i32) -> i32;
}

fn sys_ioctl<T>(fd: RawFd, req: u64, arg: &mut T) -> io::Result<()> {
    let rc = unsafe { ioctl(fd, req, arg as *mut T) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn sys_ioctl_none(fd: RawFd, req: u64) -> io::Result<()> {
    let rc = unsafe { ioctl(fd, req) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct NvgpuCharacteristics {
    pub arch: u32,
    pub impl_id: u32,
    pub rev: u32,
    pub num_gpc: u32,
    pub num_tpc_per_gpc: u32,
    pub big_page_size: u32,
    pub flags: u64,
    pub threed_class: u32,
    pub compute_class: u32,
    pub gpfifo_class: u32,
    pub dma_copy_class: u32,
    pub chipname: String,
}

#[derive(Debug)]
pub struct NvgpuBo {
    nvmap_fd: RawFd,
    as_fd: RawFd,
    handle: u32,
    dmabuf_fd: RawFd,
    pub size: usize,
    pub gpu_va: u64,
    pub cpu_ptr: *mut u8,
}

unsafe impl Send for NvgpuBo {}

impl NvgpuBo {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.cpu_ptr, self.size) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.cpu_ptr, self.size) }
    }

    pub fn write_bytes(&mut self, offset: usize, data: &[u8]) {
        assert!(offset + data.len() <= self.size);
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), self.cpu_ptr.add(offset), data.len());
        }
    }

    pub fn write_u32_slice(&mut self, offset: usize, data: &[u32]) {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.write_bytes(offset, bytes);
    }

    pub fn read_u64_volatile(&self, offset: usize) -> u64 {
        assert!(offset + 8 <= self.size);
        fence(Ordering::Acquire);
        unsafe { ptr::read_volatile(self.cpu_ptr.add(offset) as *const u64) }
    }

    pub fn read_u32_volatile(&self, offset: usize) -> u32 {
        assert!(offset + 4 <= self.size);
        fence(Ordering::Acquire);
        unsafe { ptr::read_volatile(self.cpu_ptr.add(offset) as *const u32) }
    }

    pub fn write_u64_volatile(&mut self, offset: usize, val: u64) {
        assert!(offset + 8 <= self.size);
        unsafe { ptr::write_volatile(self.cpu_ptr.add(offset) as *mut u64, val) };
        fence(Ordering::Release);
    }
}

impl Drop for NvgpuBo {
    fn drop(&mut self) {
        if self.gpu_va != 0 {
            let mut unmap = NvgpuAsUnmapBufferArgs { offset: self.gpu_va };
            let _ = sys_ioctl(self.as_fd, NVGPU_AS_IOCTL_UNMAP_BUFFER, &mut unmap);
        }
        if !self.cpu_ptr.is_null() && self.cpu_ptr != MAP_FAILED_PTR {
            unsafe {
                let _ = munmap(self.cpu_ptr, self.size);
            }
        }
        if self.dmabuf_fd >= 0 {
            unsafe {
                let _ = close(self.dmabuf_fd);
            }
        }
        if self.handle != 0 {
            unsafe {
                let _ = ioctl(self.nvmap_fd, NVMAP_IOC_FREE, self.handle as usize);
            }
        }
    }
}

pub struct NvgpuChannel {
    ch_fd: File,
    pub hw_channel_id: u32,
}

impl NvgpuChannel {
    pub fn raw_fd(&self) -> RawFd {
        self.ch_fd.as_raw_fd()
    }

    pub fn alloc_obj_ctx(&self, class_num: u32) -> io::Result<()> {
        let mut args = NvgpuAllocObjCtxArgs {
            class_num,
            flags: 0,
            obj_id: 0,
        };
        sys_ioctl(self.ch_fd.as_raw_fd(), NVGPU_IOCTL_CHANNEL_ALLOC_OBJ_CTX, &mut args)
    }

    pub fn submit_pushbuf(&self, pb_va: u64, pb_dwords: u32) -> io::Result<NvgpuFence> {
        let (entry0, entry1) = encode_gpfifo_entry(pb_va, pb_dwords, false);
        let entry = NvgpuGpfifoEntry { entry0, entry1 };
        let mut args = NvgpuSubmitGpfifoArgs {
            gpfifo: (&entry as *const NvgpuGpfifoEntry) as u64,
            num_entries: 1,
            flags: NVGPU_SUBMIT_GPFIFO_FLAGS_HW_FORMAT,
            fence: NvgpuFence::default(),
        };
        sys_ioctl(self.ch_fd.as_raw_fd(), NVGPU_IOCTL_CHANNEL_SUBMIT_GPFIFO, &mut args)?;
        Ok(args.fence)
    }

    pub fn submit_and_wait_sem64(
        &self,
        pb_bo: &mut NvgpuBo,
        pb: &PushBuf,
        sem_bo: &mut NvgpuBo,
        sem_off: usize,
        expected: u64,
        timeout: Duration,
    ) -> io::Result<()> {
        let words = pb.words();
        assert!(words.len() * 4 <= pb_bo.size, "pushbuffer exceeds BO size");
        pb_bo.write_u32_slice(0, words);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("dsb sy", options(nostack, preserves_flags));
        }
        fence(Ordering::SeqCst);
        let _ = self.submit_pushbuf(pb_bo.gpu_va, words.len() as u32)?;

        let deadline = Instant::now() + timeout;
        loop {
            let got = sem_bo.read_u64_volatile(sem_off);
            if got == expected {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("GPU semaphore timeout: expected=0x{expected:016x} got=0x{got:016x}"),
                ));
            }
            std::thread::yield_now();
        }
    }

    pub fn submit_and_wait_sem32(
        &self,
        pb_bo: &mut NvgpuBo,
        pb: &PushBuf,
        sem_bo: &mut NvgpuBo,
        sem_off: usize,
        expected: u32,
        timeout: Duration,
    ) -> io::Result<()> {
        let words = pb.words();
        assert!(words.len() * 4 <= pb_bo.size, "pushbuffer exceeds BO size");
        pb_bo.write_u32_slice(0, words);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("dsb sy", options(nostack, preserves_flags));
        }
        fence(Ordering::SeqCst);
        let _ = self.submit_pushbuf(pb_bo.gpu_va, words.len() as u32)?;

        let deadline = Instant::now() + timeout;
        loop {
            let got = sem_bo.read_u32_volatile(sem_off);
            if got == expected {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("GPU semaphore32 timeout: expected=0x{expected:08x} got=0x{got:08x}"),
                ));
            }
            std::thread::yield_now();
        }
    }
}

impl Drop for NvgpuChannel {
    fn drop(&mut self) {
        let _ = sys_ioctl_none(self.ch_fd.as_raw_fd(), NVGPU_IOCTL_CHANNEL_DISABLE);
    }
}

pub struct NvgpuSession {
    nvmap_fd: File,
    ctrl_fd: File,
    as_fd: File,
    tsg_fd: File,
    pub chars: NvgpuCharacteristics,
    pub classes: NvClassTable,
}

impl NvgpuSession {
    pub fn open_default() -> io::Result<Self> {
        Self::open(DEFAULT_NVMAP_NODE, DEFAULT_NVGPU_CTRL_NODE)
    }

    pub fn open(nvmap_path: &str, ctrl_path: &str) -> io::Result<Self> {
        let nvmap_fd = OpenOptions::new().read(true).open(nvmap_path)?;
        let ctrl_fd = OpenOptions::new().read(true).write(true).open(ctrl_path)?;

        let mut cbuf = NvgpuGpuCharacteristicsBuf::default();
        let mut gc = NvgpuGpuGetCharacteristics {
            buf_size: cbuf.raw.len() as u64,
            buf_addr: cbuf.raw.as_mut_ptr() as u64,
        };
        sys_ioctl(ctrl_fd.as_raw_fd(), NVGPU_GPU_IOCTL_GET_CHARACTERISTICS, &mut gc)
            .map_err(|e| io::Error::new(e.kind(), format!("GET_CHARACTERISTICS: {e}")))?;

        let chars = NvgpuCharacteristics {
            arch: cbuf.arch(),
            impl_id: cbuf.impl_id(),
            rev: cbuf.rev(),
            num_gpc: cbuf.num_gpc(),
            num_tpc_per_gpc: cbuf.num_tpc_per_gpc(),
            big_page_size: cbuf.big_page_size(),
            flags: cbuf.flags(),
            threed_class: cbuf.threed_class(),
            compute_class: cbuf.compute_class(),
            gpfifo_class: cbuf.gpfifo_class(),
            dma_copy_class: cbuf.dma_copy_class(),
            chipname: cbuf.chipname(),
        };

        let mut as_args = NvgpuAllocAsArgs {
            big_page_size: 0,
            flags: NVGPU_GPU_IOCTL_ALLOC_AS_FLAGS_UNIFIED_VA,
            va_range_start: 0x0000_0001_0000_0000,
            va_range_end: 0x0000_0020_0000_0000,
            va_range_split: 0,
            ..Default::default()
        };
        if let Err(e1) = sys_ioctl(ctrl_fd.as_raw_fd(), NVGPU_GPU_IOCTL_ALLOC_AS, &mut as_args) {
            as_args = NvgpuAllocAsArgs {
                big_page_size: 65536,
                flags: NVGPU_GPU_IOCTL_ALLOC_AS_FLAGS_UNIFIED_VA,
                va_range_start: 0x0000_0001_0000_0000,
                va_range_end: 0x0000_0020_0000_0000,
                va_range_split: 0,
                ..Default::default()
            };
            sys_ioctl(ctrl_fd.as_raw_fd(), NVGPU_GPU_IOCTL_ALLOC_AS, &mut as_args)
                .map_err(|e2| io::Error::new(e2.kind(), format!("ALLOC_AS(bp0={e1}, bp64k={e2})")))?;
        }
        let as_fd = unsafe { File::from_raw_fd(as_args.as_fd) };

        let mut tsg_args = NvgpuGpuOpenTsgArgs::default();
        sys_ioctl(ctrl_fd.as_raw_fd(), NVGPU_GPU_IOCTL_OPEN_TSG, &mut tsg_args)
            .map_err(|e| io::Error::new(e.kind(), format!("OPEN_TSG: {e}")))?;
        let tsg_fd = unsafe { File::from_raw_fd(tsg_args.tsg_fd as RawFd) };

        let classes = NvClassTable {
            chip_id: 0x0000_017b,
            sm: 87,
            gpfifo: chars.gpfifo_class,
            eng3d: chars.threed_class,
            compute: chars.compute_class,
            copy: chars.dma_copy_class,
            qmd_size_b: 256,
            sph_size_b: 128,
        };

        Ok(Self {
            nvmap_fd,
            ctrl_fd,
            as_fd,
            tsg_fd,
            chars,
            classes,
        })
    }

    pub fn open_channel(&self, num_gpfifo_entries: u32, obj_class: u32) -> io::Result<NvgpuChannel> {
        let mut ch_args = NvgpuGpuOpenChannelArgs { runlist_id_or_fd: -1 };
        sys_ioctl(self.ctrl_fd.as_raw_fd(), NVGPU_GPU_IOCTL_OPEN_CHANNEL, &mut ch_args)?;
        let ch_fd = unsafe { File::from_raw_fd(ch_args.runlist_id_or_fd) };

        let mut bind_as = NvgpuAsBindChannelArgs {
            channel_fd: ch_fd.as_raw_fd() as u32,
        };
        sys_ioctl(self.as_fd.as_raw_fd(), NVGPU_AS_IOCTL_BIND_CHANNEL, &mut bind_as)?;

        let mut bind_tsg = NvgpuTsgBindChannelExArgs {
            channel_fd: ch_fd.as_raw_fd(),
            subcontext_id: 0,
            reserved: [0u8; 16],
        };
        sys_ioctl(self.tsg_fd.as_raw_fd(), NVGPU_TSG_IOCTL_BIND_CHANNEL_EX, &mut bind_tsg)?;

        let mut setup = NvgpuChannelSetupBindArgs {
            num_gpfifo_entries,
            num_inflight_jobs: 0,
            flags: 0,
            userd_dmabuf_fd: -1,
            gpfifo_dmabuf_fd: -1,
            ..Default::default()
        };
        sys_ioctl(ch_fd.as_raw_fd(), NVGPU_IOCTL_CHANNEL_SETUP_BIND, &mut setup)?;

        let mut to: u32 = 10_000;
        let _ = sys_ioctl(ch_fd.as_raw_fd(), NVGPU_IOCTL_CHANNEL_SET_TIMEOUT, &mut to);

        let ch = NvgpuChannel {
            ch_fd,
            hw_channel_id: setup.hw_channel_id,
        };
        if obj_class != 0 {
            ch.alloc_obj_ctx(obj_class)?;
        }
        let _ = sys_ioctl_none(ch.raw_fd(), NVGPU_IOCTL_CHANNEL_ENABLE);
        Ok(ch)
    }

    pub fn alloc_bo(&self, req_size: usize, _coherent: bool) -> io::Result<NvgpuBo> {
        let size = (req_size.max(4096) + 4095) & !4095;
        let mut create = NvmapCreateHandle {
            size_or_fd: size as u32,
            handle: 0,
        };
        sys_ioctl(self.nvmap_fd.as_raw_fd(), NVMAP_IOC_CREATE, &mut create)
            .map_err(|e| io::Error::new(e.kind(), format!("NVMAP_IOC_CREATE: {e}")))?;
        let handle = create.handle;

        let mut alloc = NvmapAllocHandle {
            handle,
            heap_mask: NVMAP_HEAP_IOVMM,
            // Use WRITE_COMBINE + GPU flags=0 in Linux userspace because L4T nvmap
            // INNER_CACHEABLE+0x204 requires explicit NVMAP_IOC_CACHE maintenance for
            // CPU visibility; live DT (/proc/device-tree/bus@0/gpu@17000000/dma-coherent)
            // confirms Orin GA10B hardware itself is IO-coherent.
            flags: NVMAP_HANDLE_WRITE_COMBINE,
            align: 4096,
            numa_nid: 0,
            _pad: 0,
            va: 0,
        };
        if let Err(e) = sys_ioctl(self.nvmap_fd.as_raw_fd(), NVMAP_IOC_ALLOC, &mut alloc) {
            unsafe {
                let _ = ioctl(self.nvmap_fd.as_raw_fd(), NVMAP_IOC_FREE, handle as usize);
            }
            return Err(io::Error::new(e.kind(), format!("NVMAP_IOC_ALLOC: {e}")));
        }

        let mut get_fd = NvmapCreateHandle {
            size_or_fd: 0,
            handle,
        };
        // NVMAP_IOC_GET_FD takes handle at offset 4 (`op.handle`) and returns fd at offset 0 (`op.fd`).
        let rc = unsafe {
            ioctl(self.nvmap_fd.as_raw_fd(), NVMAP_IOC_GET_FD, &mut get_fd as *mut NvmapCreateHandle)
        };
        if rc < 0 {
            let e = io::Error::last_os_error();
            unsafe {
                let _ = ioctl(self.nvmap_fd.as_raw_fd(), NVMAP_IOC_FREE, handle as usize);
            }
            return Err(io::Error::new(e.kind(), format!("NVMAP_IOC_GET_FD: {e}")));
        }
        let dmabuf_fd = get_fd.size_or_fd as RawFd;

        let cpu_ptr = unsafe { mmap(ptr::null_mut(), size, PROT_READ_WRITE, MAP_SHARED_C, dmabuf_fd, 0) };
        if cpu_ptr == MAP_FAILED_PTR {
            let e = io::Error::last_os_error();
            unsafe {
                let _ = close(dmabuf_fd);
                let _ = ioctl(self.nvmap_fd.as_raw_fd(), NVMAP_IOC_FREE, handle as usize);
            }
            return Err(io::Error::new(e.kind(), format!("mmap(dmabuf): {e}")));
        }
        unsafe {
            ptr::write_bytes(cpu_ptr, 0, size);
        }

        let mut map = NvgpuAsMapBufferExArgs {
            flags: 0,
            compr_kind: -1,
            incompr_kind: 0,
            dmabuf_fd: dmabuf_fd as u32,
            page_size: 4096,
            buffer_offset: 0,
            mapping_size: 0,
            offset: 0,
        };
        if let Err(e1) = sys_ioctl(self.as_fd.as_raw_fd(), NVGPU_AS_IOCTL_MAP_BUFFER_EX, &mut map) {
            // Retry with default flags=0 if coherent flags rejected on this heap.
            map.flags = 0;
            map.compr_kind = -1;
            map.incompr_kind = 0;
            map.page_size = 4096;
            map.mapping_size = 0;
            map.offset = 0;
            if let Err(e2) = sys_ioctl(self.as_fd.as_raw_fd(), NVGPU_AS_IOCTL_MAP_BUFFER_EX, &mut map) {
                unsafe {
                    let _ = munmap(cpu_ptr, size);
                    let _ = close(dmabuf_fd);
                    let _ = ioctl(self.nvmap_fd.as_raw_fd(), NVMAP_IOC_FREE, handle as usize);
                }
                return Err(io::Error::new(e2.kind(), format!("MAP_BUFFER_EX(coh={e1}, plain={e2})")));
            }
        }

        Ok(NvgpuBo {
            nvmap_fd: self.nvmap_fd.as_raw_fd(),
            as_fd: self.as_fd.as_raw_fd(),
            handle,
            dmabuf_fd,
            size,
            gpu_va: map.offset,
            cpu_ptr,
        })
    }
}

pub fn _unused_marker(_: &CStr) -> i32 {
    O_RDWR_C
}
