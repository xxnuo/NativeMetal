// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Transport abstraction for `NativeNvidiaABI` v1 + `IOSurface` import + `NativeGOPWire` v1.

use crate::abi::*;
use crate::XnuNvidiaError;

pub const NATIVE_NV_FENCE_MEM_TYPE: u32 = 0x4E46_564E; // 'NVFN'

/// Metadata needed to import an `IOSurface` backing allocation as a GPU BO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IosurfaceImportDesc {
    pub surface_id: u32,
    pub width: u32,
    pub height: u32,
    pub bytes_per_row: u32,
    pub pixel_format: u32,
    pub alloc_size: u64,
}

pub trait NvidiaXnuTransport: Send {
    fn call_struct_method(
        &mut self,
        selector: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuNvidiaError>;

    /// Optional read-only shared fence page (`NativeNvidiaFencePage`).
    fn map_fence_page(&mut self) -> Option<*const NativeNvidiaFencePage> {
        None
    }

    fn unmap_fence_page(&mut self, _ptr: *const NativeNvidiaFencePage) {}

    /// Map a kernel-allocated BO into userspace CPU address space (uncached coherent).
    fn map_bo_cpu(&mut self, _bo_handle: u32) -> Result<(u64, u64), XnuNvidiaError> {
        Err(XnuNvidiaError::Unsupported("CPU BO mapping unavailable"))
    }

    /// Unmap a previously mapped BO CPU region.
    fn unmap_bo_cpu(&mut self, _bo_handle: u32, _addr: u64) -> Result<(), XnuNvidiaError> {
        Ok(())
    }

    /// Import an `IOSurface` backing handle into the accelerator's BO namespace.
    fn import_iosurface(&mut self, desc: &IosurfaceImportDesc) -> Result<u32, XnuNvidiaError>;

    /// Submit a `NativeGOPWire` v1 present call to `NativeGOPPresenter` / `NativeLegacyDisplay`.
    fn gop_present(&mut self, req: &NgpPresent) -> Result<NgpTransfer, XnuNvidiaError>;

    /// Query active GOP scanout mode (`NGP_METHOD_MODE`).
    fn gop_query_mode(&mut self) -> Result<NgpMode, XnuNvidiaError>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod iokit {
    use super::*;

    pub type KernReturn = i32;
    pub type MachPort = u32;
    pub type IoConnect = MachPort;
    pub type MachVmAddress = u64;
    pub type MachVmSize = u64;

    const KERN_SUCCESS: KernReturn = 0;
    const K_IO_MAP_ANYWHERE: u32 = 1;

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn mach_task_self() -> MachPort;
        fn IOServiceClose(connect: IoConnect) -> KernReturn;
        fn IOConnectCallStructMethod(
            connection: IoConnect,
            selector: u32,
            input_struct: *const u8,
            input_struct_cnt: usize,
            output_struct: *mut u8,
            output_struct_cnt: *mut usize,
        ) -> KernReturn;
        fn IOConnectMapMemory64(
            connect: IoConnect,
            memory_type: u32,
            into_task: MachPort,
            at_address: *mut MachVmAddress,
            of_size: *mut MachVmSize,
            options: u32,
        ) -> KernReturn;
        fn IOConnectUnmapMemory64(
            connect: IoConnect,
            memory_type: u32,
            from_task: MachPort,
            at_address: MachVmAddress,
        ) -> KernReturn;
    }

    pub struct IoKitNvidiaTransport {
        accel_connect: IoConnect,
        gop_connect: IoConnect,
        fence_ptr: Option<*const NativeNvidiaFencePage>,
    }

    unsafe impl Send for IoKitNvidiaTransport {}

    impl IoKitNvidiaTransport {
        pub fn new(accel_connect: IoConnect, gop_connect: IoConnect) -> Self {
            Self {
                accel_connect,
                gop_connect,
                fence_ptr: None,
            }
        }
    }

    impl Drop for IoKitNvidiaTransport {
        fn drop(&mut self) {
            if let Some(p) = self.fence_ptr.take() {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.accel_connect,
                        NATIVE_NV_FENCE_MEM_TYPE,
                        mach_task_self(),
                        p as MachVmAddress,
                    );
                }
            }
            if self.gop_connect != 0 {
                unsafe {
                    let _ = IOServiceClose(self.gop_connect);
                }
            }
            if self.accel_connect != 0 {
                unsafe {
                    let _ = IOServiceClose(self.accel_connect);
                }
            }
        }
    }

    impl NvidiaXnuTransport for IoKitNvidiaTransport {
        fn call_struct_method(
            &mut self,
            selector: u32,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuNvidiaError> {
            let mut out_len = output.len();
            let kr = unsafe {
                IOConnectCallStructMethod(
                    self.accel_connect,
                    selector,
                    if input.is_empty() { core::ptr::null() } else { input.as_ptr() },
                    input.len(),
                    if output.is_empty() { core::ptr::null_mut() } else { output.as_mut_ptr() },
                    if output.is_empty() { core::ptr::null_mut() } else { &mut out_len },
                )
            };
            if kr != KERN_SUCCESS {
                return Err(XnuNvidiaError::IoKit(kr));
            }
            Ok(out_len)
        }

        fn map_fence_page(&mut self) -> Option<*const NativeNvidiaFencePage> {
            if let Some(p) = self.fence_ptr {
                return Some(p);
            }
            let mut addr: MachVmAddress = 0;
            let mut size: MachVmSize = 0;
            let kr = unsafe {
                IOConnectMapMemory64(
                    self.accel_connect,
                    NATIVE_NV_FENCE_MEM_TYPE,
                    mach_task_self(),
                    &mut addr,
                    &mut size,
                    K_IO_MAP_ANYWHERE,
                )
            };
            if kr == KERN_SUCCESS && addr != 0 && size >= 4096 {
                let p = addr as *const NativeNvidiaFencePage;
                self.fence_ptr = Some(p);
                Some(p)
            } else {
                None
            }
        }

        fn unmap_fence_page(&mut self, ptr: *const NativeNvidiaFencePage) {
            if self.fence_ptr == Some(ptr) {
                self.fence_ptr = None;
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.accel_connect,
                        NATIVE_NV_FENCE_MEM_TYPE,
                        mach_task_self(),
                        ptr as MachVmAddress,
                    );
                }
            }
        }

        fn map_bo_cpu(&mut self, bo_handle: u32) -> Result<(u64, u64), XnuNvidiaError> {
            if bo_handle == 0 || (bo_handle & NATIVE_NV_BO_MEM_TYPE_FLAG) != 0 {
                return Err(XnuNvidiaError::InvalidArgument("invalid bo_handle for CPU map"));
            }
            let mem_type = NATIVE_NV_BO_MEM_TYPE_FLAG | bo_handle;
            let mut addr: MachVmAddress = 0;
            let mut size: MachVmSize = 0;
            let kr = unsafe {
                IOConnectMapMemory64(
                    self.accel_connect,
                    mem_type,
                    mach_task_self(),
                    &mut addr,
                    &mut size,
                    K_IO_MAP_ANYWHERE,
                )
            };
            if kr != KERN_SUCCESS || addr == 0 || size == 0 {
                return Err(XnuNvidiaError::IoKit(kr));
            }
            Ok((addr, size))
        }

        fn unmap_bo_cpu(&mut self, bo_handle: u32, addr: u64) -> Result<(), XnuNvidiaError> {
            if bo_handle == 0 || addr == 0 {
                return Ok(());
            }
            let mem_type = NATIVE_NV_BO_MEM_TYPE_FLAG | bo_handle;
            let kr = unsafe {
                IOConnectUnmapMemory64(
                    self.accel_connect,
                    mem_type,
                    mach_task_self(),
                    addr as MachVmAddress,
                )
            };
            if kr != KERN_SUCCESS {
                return Err(XnuNvidiaError::IoKit(kr));
            }
            Ok(())
        }

        fn import_iosurface(&mut self, desc: &IosurfaceImportDesc) -> Result<u32, XnuNvidiaError> {
            // Allocate a matching coherent/user-visible BO until kernel IOSurface direct import selector lands.
            let req = NativeNvidiaAllocBoReq {
                hdr: NativeNvidiaHeader {
                    abi_version: NATIVE_NV_ABI_VERSION,
                    selector: NNV_SEL_ALLOC_BO,
                    struct_size: core::mem::size_of::<NativeNvidiaAllocBoReq>() as u32,
                    flags: desc.surface_id,
                },
                size_bytes: desc.alloc_size.max((desc.bytes_per_row as u64) * (desc.height as u64)),
                mem_flags: NNV_MEM_FLAG_COHERENT | NNV_MEM_FLAG_USER_VISIBLE,
                align_bytes: NNV_PAGE_SIZE_16K_XNU,
            };
            let mut resp = NativeNvidiaAllocBoResp::default();
            let _ = self.call_struct_method(NNV_SEL_ALLOC_BO, as_bytes(&req), as_bytes_mut(&mut resp))?;
            if resp.status != NNV_OK {
                return Err(XnuNvidiaError::AbiStatus(resp.status));
            }
            Ok(resp.bo_handle)
        }

        fn gop_present(&mut self, req: &NgpPresent) -> Result<NgpTransfer, XnuNvidiaError> {
            if self.gop_connect == 0 {
                return Err(XnuNvidiaError::Unsupported("GOP connect unavailable"));
            }
            let mut xfer = NgpTransfer::default();
            let mut out_len = core::mem::size_of::<NgpTransfer>();
            let kr = unsafe {
                IOConnectCallStructMethod(
                    self.gop_connect,
                    NGP_METHOD_PRESENT,
                    as_bytes(req).as_ptr(),
                    core::mem::size_of::<NgpPresent>(),
                    as_bytes_mut(&mut xfer).as_mut_ptr(),
                    &mut out_len,
                )
            };
            if kr != KERN_SUCCESS {
                return Err(XnuNvidiaError::IoKit(kr));
            }
            Ok(xfer)
        }

        fn gop_query_mode(&mut self) -> Result<NgpMode, XnuNvidiaError> {
            if self.gop_connect == 0 {
                return Err(XnuNvidiaError::Unsupported("GOP connect unavailable"));
            }
            let mut mode = NgpMode::default();
            let mut out_len = core::mem::size_of::<NgpMode>();
            let kr = unsafe {
                IOConnectCallStructMethod(
                    self.gop_connect,
                    NGP_METHOD_MODE,
                    core::ptr::null(),
                    0,
                    as_bytes_mut(&mut mode).as_mut_ptr(),
                    &mut out_len,
                )
            };
            if kr != KERN_SUCCESS {
                return Err(XnuNvidiaError::IoKit(kr));
            }
            Ok(mode)
        }
    }
}
