// SPDX-License-Identifier: BSD-2-Clause-Patent
// macOS 27 arm64e NativeNvidiaMetal.bundle principal class.
// Zero libLLVM, zero libdrm, zero libelf, zero zstd, zero Vulkan/Turnip, zero metal2vulkan.
// Release hygiene: zero @synchronized, zero C++/ObjC exceptions, zero _objc_msgSend$ stubs.

#import <Foundation/Foundation.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <os/lock.h>
#include <os/log.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "air_to_nir/nak_pipeline_cabi.h"
#include "native_nvidia_metal_ffi.h"

#if TARGET_OS_OSX
// +[IOGPUMetalDevice registerAcceleratorService:] requires MetalPluginClassName
// to subclass IOGPUMetalDevice.
@interface IOGPUMetalDevice : NSObject
@end
@interface NativeNvidiaMetalDevice : IOGPUMetalDevice
#else
@interface _MTLDevice : NSObject
@end
@interface NativeNvidiaMetalDevice : _MTLDevice
#endif
- (id)initWithAcceleratorPort:(unsigned)port;
- (unsigned)acceleratorPort;
- (void)_setAcceleratorService:(id)service;
- (void)_setDeviceWrapper:(id)wrapper;
- (id)_deviceWrapper;
- (NSString *)name;
- (uint64_t)registryID;
- (BOOL)isBuiltIn;
- (BOOL)hasUnifiedMemory;
- (BOOL)isLowPower;
- (BOOL)isHeadless;
- (BOOL)isRemovable;
- (uint64_t)recommendedMaxWorkingSetSize;
- (NSUInteger)maxThreadgroupMemoryLength;
- (NSUInteger)maxBufferLength;
- (int32_t)compileMetallibBytes:(const void *)bytes
                         length:(size_t)length
                      entryName:(const char *)entryName
                       cacheHit:(BOOL *)outCacheHit
                      sassBytes:(size_t *)outSassBytes;
- (int32_t)presentBGRA8AtAddress:(uint64_t)addr
                           width:(uint32_t)width
                          height:(uint32_t)height
                          stride:(uint32_t)stride;
- (int32_t)presentRGBA16FBytes:(const uint8_t *)bytes
                        length:(size_t)length
                       address:(uint64_t)addr
                         width:(uint32_t)width
                        height:(uint32_t)height
                        stride:(uint32_t)stride;
@end

namespace {

static bool markerPresentBesideBundle(const char *markerName) {
    Dl_info info = {};
    if (!dladdr(reinterpret_cast<const void *>(&markerPresentBesideBundle), &info) || !info.dli_fname) {
        return false;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s", info.dli_fname);
    char *bundle = strstr(path, "/NativeNvidiaMetal.bundle/");
    if (!bundle) {
        return false;
    }
    snprintf(bundle + 1, sizeof(path) - static_cast<size_t>(bundle + 1 - path), "%s", markerName);
    return access(path, R_OK) == 0;
}

static io_connect_t openOptionalGopConnect() {
    io_service_t svc = IOServiceGetMatchingService(
        kIOMainPortDefault, IOServiceMatching("NativeLegacyDisplay"));
    if (svc == IO_OBJECT_NULL) {
        return IO_OBJECT_NULL;
    }
    io_connect_t conn = IO_OBJECT_NULL;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
    IOObjectRelease(svc);
    return (kr == KERN_SUCCESS) ? conn : IO_OBJECT_NULL;
}

static const char *resolveCacheDir(char *buf, size_t cap) {
    const char *env = getenv("NATIVE_NV_CACHE_DIR");
    if (env && env[0]) {
        snprintf(buf, cap, "%s", env);
        return buf;
    }
    const char *tmp = getenv("TMPDIR");
    if (tmp && tmp[0]) {
        snprintf(buf, cap, "%s/NativeNvidiaMetal.nmnak-cache", tmp);
        return buf;
    }
    snprintf(buf, cap, "/Library/Caches/NativeNvidiaMetal");
    return buf;
}

} // namespace

@implementation NativeNvidiaMetalDevice {
    os_unfair_lock _lock;
    unsigned _acceleratorPort;
    uint64_t _registryID;
    id _acceleratorService;
    __weak id _deviceWrapper;
    NnvDeviceHandle *_device;
    NmNakCompiler *_compiler;
    NnvCaps _caps;
    char _cacheDir[512];
}

- (id)initWithAcceleratorPort:(unsigned)port {
    if (!markerPresentBesideBundle("NativeNvidiaMetal.publish")) {
        os_log(OS_LOG_DEFAULT, "NativeNvidiaMetal: publish marker missing, returning nil");
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _lock = OS_UNFAIR_LOCK_INIT;
    _acceleratorPort = port;
    _device = nullptr;
    _compiler = nullptr;
    memset(&_caps, 0, sizeof(_caps));
    _cacheDir[0] = '\0';
    resolveCacheDir(_cacheDir, sizeof(_cacheDir));

    if (port != IO_OBJECT_NULL) {
        IORegistryEntryGetRegistryEntryID(port, &_registryID);
        io_connect_t accelConn = IO_OBJECT_NULL;
        kern_return_t kr = IOServiceOpen(port, mach_task_self(), 0, &accelConn);
        if (kr == KERN_SUCCESS && accelConn != IO_OBJECT_NULL) {
            io_connect_t gopConn = openOptionalGopConnect();
            _device = nnv_ffi_open(accelConn, gopConn, &_caps);
            if (!_device) {
                if (gopConn != IO_OBJECT_NULL) IOServiceClose(gopConn);
                IOServiceClose(accelConn);
            }
        }
    }

    uint32_t chipId = _caps.chip_id ? _caps.chip_id : NM_AIR_CHIP_NVIDIA_GA10B;
    NmAirStatus st = nm_nak_compiler_create(chipId, &_compiler);
    if (st != NM_AIR_OK || !_compiler) {
        os_log_error(OS_LOG_DEFAULT, "NativeNvidiaMetal: nm_nak_compiler_create(0x%x) failed (%d)", chipId, (int)st);
        if (_device) {
            nnv_ffi_close(_device);
            _device = nullptr;
        }
        return nil;
    }
    os_log(OS_LOG_DEFAULT,
           "NativeNvidiaMetal: initialized chip=0x%x sm=%u qmd=%u sph=%u connected=%d cache=%{public}s",
           chipId, _caps.sm_version, _caps.qmd_size_bytes, _caps.sph_size_bytes,
           _device != nullptr ? 1 : 0, _cacheDir);
    return self;
}

- (void)dealloc {
    if (_compiler) {
        nm_nak_compiler_destroy(_compiler);
        _compiler = nullptr;
    }
    if (_device) {
        nnv_ffi_close(_device);
        _device = nullptr;
    }
}

- (unsigned)acceleratorPort { return _acceleratorPort; }
- (void)_setAcceleratorService:(id)service {
    os_unfair_lock_lock(&_lock);
    _acceleratorService = service;
    os_unfair_lock_unlock(&_lock);
}
- (void)_setDeviceWrapper:(id)wrapper {
    os_unfair_lock_lock(&_lock);
    _deviceWrapper = wrapper;
    os_unfair_lock_unlock(&_lock);
}
- (id)_deviceWrapper {
    os_unfair_lock_lock(&_lock);
    id w = _deviceWrapper;
    os_unfair_lock_unlock(&_lock);
    return w ? w : self;
}

- (NSString *)name {
    if (_caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B || _caps.chip_id == NM_AIR_CHIP_NVIDIA_GB10B_120) {
        return @"NVIDIA GB10B (NativeMetal NAK)";
    }
    return @"NVIDIA Orin GA10B (NativeMetal NAK)";
}

- (uint64_t)registryID { return _registryID; }
- (BOOL)isBuiltIn { return YES; }
- (BOOL)hasUnifiedMemory { return YES; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }
- (uint64_t)recommendedMaxWorkingSetSize {
    return NSProcessInfo.processInfo.physicalMemory / 3ULL * 2ULL;
}
- (NSUInteger)maxThreadgroupMemoryLength { return 49152U; }
- (NSUInteger)maxBufferLength { return 256ULL * 1024ULL * 1024ULL; }

- (int32_t)compileMetallibBytes:(const void *)bytes
                         length:(size_t)length
                      entryName:(const char *)entryName
                       cacheHit:(BOOL *)outCacheHit
                      sassBytes:(size_t *)outSassBytes {
    if (!bytes || length == 0) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    os_unfair_lock_lock(&_lock);
    if (!_compiler) {
        os_unfair_lock_unlock(&_lock);
        return NM_AIR_ERR_BACKEND_UNAVAILABLE;
    }
    NmAirCompileRequest req;
    memset(&req, 0, sizeof(req));
    req.metallib_bytes = static_cast<const uint8_t *>(bytes);
    req.metallib_size = length;
    req.function_name = entryName;
    NmNakCompiledShader out;
    memset(&out, 0, sizeof(out));
    int hit = 0;
    NmAirStatus st = nm_nak_compile_cached(_compiler, _cacheDir, &req, &out, &hit);
    os_unfair_lock_unlock(&_lock);
    if (st == NM_AIR_OK) {
        if (outCacheHit) *outCacheHit = hit ? YES : NO;
        if (outSassBytes) *outSassBytes = out.sass_byte_count;
    }
    nm_nak_shader_free(&out);
    return static_cast<int32_t>(st);
}

- (int32_t)presentBGRA8AtAddress:(uint64_t)addr
                           width:(uint32_t)width
                          height:(uint32_t)height
                          stride:(uint32_t)stride {
    os_unfair_lock_lock(&_lock);
    NnvDeviceHandle *dev = _device;
    if (!dev) {
        os_unfair_lock_unlock(&_lock);
        return -8; // NNV_ERR_UNSUPPORTED
    }
    NnvGopTransfer xfer = {};
    int32_t rc = nnv_ffi_present_bgra8(dev, addr, width, height, stride, &xfer);
    os_unfair_lock_unlock(&_lock);
    return rc;
}

- (int32_t)presentRGBA16FBytes:(const uint8_t *)bytes
                        length:(size_t)length
                       address:(uint64_t)addr
                         width:(uint32_t)width
                        height:(uint32_t)height
                        stride:(uint32_t)stride {
    os_unfair_lock_lock(&_lock);
    NnvDeviceHandle *dev = _device;
    if (!dev) {
        os_unfair_lock_unlock(&_lock);
        return -8; // NNV_ERR_UNSUPPORTED
    }
    NnvGopTransfer xfer = {};
    int32_t rc = nnv_ffi_present_rgba16f(dev, bytes, length, addr, width, height, stride, &xfer);
    os_unfair_lock_unlock(&_lock);
    return rc;
}

@end
