#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build pinned Mesa 85fda3b36405 static NIR + NAK libraries for macOS arm64e (zero LLVM/libdrm/Vulkan)."""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys


STUB_XF86DRM = """\
#pragma once
#include <stdint.h>
#define DRM_BUS_PCI 0
typedef struct _drmPciBusInfo {
    uint16_t domain;
    uint8_t bus;
    uint8_t dev;
    uint8_t func;
} drmPciBusInfo, *drmPciBusInfoPtr;
typedef struct _drmPciDeviceInfo {
    uint16_t vendor_id;
    uint16_t device_id;
    uint16_t subvendor_id;
    uint16_t subdevice_id;
    uint8_t revision_id;
} drmPciDeviceInfo, *drmPciDeviceInfoPtr;
typedef struct _drmDevice {
    int bustype;
    union { drmPciBusInfoPtr pci; } businfo;
    union { drmPciDeviceInfoPtr pci; } deviceinfo;
} drmDevice, *drmDevicePtr;
"""

TARGETS = [
    "src/compiler/nir/libnir.a",
    "src/compiler/libcompiler.a",
    "src/compiler/rust/libcompiler_bindings.a",
    "src/compiler/rust/libcompiler_c_helpers.a",
    "src/nouveau/headers/libnvidia_headers_c.a",
    "src/nouveau/compiler/libnak.a",
    "src/nouveau/compiler/libnak_rs.a",
    "src/util/blake3/libblake3.a",
    "src/util/libmesa_util.a",
    "src/util/libmesa_util_simd.a",
    "src/c11/impl/libmesa_util_c11.a",
]


def ensure_arm64e_rust_sysroot(stub_dir: pathlib.Path, env: dict[str, str], macos_min: str) -> pathlib.Path:
    """Build a minimal arm64e-apple-darwin rustlib sysroot via -Z build-std=std,panic_unwind."""
    sysroot_dir = stub_dir / "rust-sysroot"
    target_lib_dir = sysroot_dir / "lib" / "rustlib" / "arm64e-apple-darwin" / "lib"
    stamp = sysroot_dir / ".ready"
    if stamp.is_file() and any(target_lib_dir.glob("libstd-*.rlib")):
        return sysroot_dir

    host_sysroot = pathlib.Path(
        subprocess.check_output(["rustc", "--print", "sysroot"], text=True, env=env).strip()
    )
    crate_dir = stub_dir / "arm64e-sysroot-crate"
    (crate_dir / "src").mkdir(parents=True, exist_ok=True)
    (crate_dir / "Cargo.toml").write_text(
        '[package]\n'
        'name = "arm64e_sysroot_seed"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n'
        '[lib]\n'
        'crate-type = ["rlib"]\n'
    )
    (crate_dir / "src" / "lib.rs").write_text("pub fn _seed() {}\n")

    build_env = env.copy()
    build_env["RUSTC_BOOTSTRAP"] = "1"
    build_env["MACOSX_DEPLOYMENT_TARGET"] = macos_min
    target_dir = stub_dir / "arm64e-sysroot-target"
    cmd = [
        "cargo", "build", "--release",
        "-Z", "build-std=std,panic_unwind",
        "--target", "arm64e-apple-darwin",
        "--manifest-path", str(crate_dir / "Cargo.toml"),
        "--target-dir", str(target_dir),
    ]
    print("RUN:", " ".join(cmd))
    subprocess.check_call(cmd, env=build_env)

    if sysroot_dir.exists():
        shutil.rmtree(sysroot_dir)
    host_lib = sysroot_dir / "lib" / "rustlib"
    host_lib.mkdir(parents=True, exist_ok=True)
    # Link host target libs + toolchain host metadata from the active rustc sysroot.
    for entry in (host_sysroot / "lib" / "rustlib").iterdir():
        if entry.name == "arm64e-apple-darwin":
            continue
        (host_lib / entry.name).symlink_to(entry)
    target_lib_dir.mkdir(parents=True, exist_ok=True)
    deps_dir = target_dir / "arm64e-apple-darwin" / "release" / "deps"
    for item in deps_dir.iterdir():
        if item.suffix in (".rlib", ".rmeta", ".dylib", ".so") and not item.name.startswith("libarm64e_sysroot_seed"):
            (target_lib_dir / item.name).symlink_to(item)
    stamp.write_text("ok\n")
    return sysroot_dir


def write_arm64e_cross_files(stub_dir: pathlib.Path, bin_dir: pathlib.Path, sysroot_dir: pathlib.Path, macos_min: str) -> pathlib.Path:
    """Emit a rustc-arm64e wrapper and Meson cross-file so libnak_rs.a builds as arm64e."""
    rustc_real = shutil.which("rustc") or str(pathlib.Path.home() / ".cargo" / "bin" / "rustc")
    wrapper = bin_dir / "rustc-arm64e"
    wrapper.write_text(
        f"#!/bin/sh\n"
        f"is_host=0\n"
        f"prev=''\n"
        f"for arg in \"$@\"; do\n"
        f"  case \"$arg\" in\n"
        f"    --version|-V|-vV|--crate-type=proc-macro) is_host=1 ;;\n"
        f"    proc-macro) if [ \"$prev\" = \"--crate-type\" ]; then is_host=1; fi ;;\n"
        f"  esac\n"
        f"  prev=\"$arg\"\n"
        f"done\n"
        f"if [ \"$is_host\" = \"1\" ]; then\n"
        f"  exec {rustc_real} \"$@\"\n"
        f"fi\n"
        f"exec {rustc_real} --sysroot {sysroot_dir} --target arm64e-apple-darwin \"$@\"\n"
    )
    wrapper.chmod(0o755)

    cross_file = stub_dir / "meson-arm64e.cross"
    flags = f"['-arch', 'arm64e', '-mmacosx-version-min={macos_min}']"
    cross_file.write_text(
        "[binaries]\n"
        "c = 'clang'\n"
        "cpp = 'clang++'\n"
        "objc = 'clang'\n"
        "objcpp = 'clang++'\n"
        f"rust = ['{wrapper}']\n"
        "ar = 'ar'\n"
        "strip = 'strip'\n"
        "pkg-config = 'pkg-config'\n"
        "\n"
        "[built-in options]\n"
        f"c_args = {flags}\n"
        f"cpp_args = {flags}\n"
        f"objc_args = {flags}\n"
        f"objcpp_args = {flags}\n"
        f"c_link_args = {flags}\n"
        f"cpp_link_args = {flags}\n"
        "\n"
        "[host_machine]\n"
        "system = 'darwin'\n"
        "cpu_family = 'aarch64'\n"
        "cpu = 'aarch64'\n"
        "endian = 'little'\n"
    )
    return cross_file


def apply_uma_weakstore_patch(mesa_src: pathlib.Path) -> None:
    """Relax plain non-coherent/non-volatile global stores in NAK from strong.gpu to weak STG.E.

    On UMA (shared system RAM), strong.gpu global stores incur ~70-100 ns extra latency per
    threadgroup. Coherent/volatile stores stay strong.gpu, and setting NVMTL_NAK_STRONG_STORES=1
    at runtime restores strong.gpu globally.
    """
    from_nir = mesa_src / "src" / "nouveau" / "compiler" / "nak" / "from_nir.rs"
    if not from_nir.is_file():
        return
    text = from_nir.read_text()
    marker = "NVMTL_NAK_STRONG_STORES"
    if marker in text:
        return
    old = """            nir_intrinsic_store_global_nv => {
                let data = self.get_src(&srcs[0]);
                let size_B =
                    (srcs[0].bit_size() / 8) * srcs[0].num_components();
                assert!(u32::from(size_B) <= intrin.align());
                let access = MemAccess {
                    mem_type: MemType::from_size(size_B, false),
                    space: MemSpace::Global(MemAddrType::A64),
                    order: MemOrder::Strong(MemScope::GPU),"""
    new = """            nir_intrinsic_store_global_nv => {
                let data = self.get_src(&srcs[0]);
                let size_B =
                    (srcs[0].bit_size() / 8) * srcs[0].num_components();
                assert!(u32::from(size_B) <= intrin.align());
                static STRONG_STORES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let strong_stores = *STRONG_STORES.get_or_init(|| {
                    std::env::var_os("NVMTL_NAK_STRONG_STORES").is_some_and(|v| v != "0")
                });
                let store_order = if !strong_stores
                    && (intrin.access() & (ACCESS_COHERENT | ACCESS_VOLATILE)) == 0
                {
                    MemOrder::Weak
                } else {
                    MemOrder::Strong(MemScope::GPU)
                };
                let access = MemAccess {
                    mem_type: MemType::from_size(size_B, false),
                    space: MemSpace::Global(MemAddrType::A64),
                    order: store_order,"""
    if text.count(old) != 1:
        raise SystemExit(f"unable to apply UMA weakstore patch to {from_nir} (matches={text.count(old)})")
    from_nir.write_text(text.replace(old, new, 1))
    print(f"PATCHED: UMA weakstore (STG.E) in {from_nir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesa-src", type=pathlib.Path, required=True)
    parser.add_argument("--build-dir", type=pathlib.Path, required=True)
    parser.add_argument("--stub-dir", type=pathlib.Path, required=True)
    parser.add_argument("--meson", type=str, default="meson")
    parser.add_argument("--ninja", type=str, default="ninja")
    parser.add_argument("--macos-min", type=str, default="27.0")
    parser.add_argument("--arch", choices=["arm64", "arm64e"], default="arm64")
    parser.add_argument("--no-weakstore", action="store_true", help="Skip UMA weakstore STG.E patch")
    args = parser.parse_args()

    mesa_src = args.mesa_src.resolve()
    if not args.no_weakstore:
        apply_uma_weakstore_patch(mesa_src)
    build_dir = args.build_dir.resolve()
    stub_dir = args.stub_dir.resolve()
    pc_dir = stub_dir / "pkgconfig"
    bin_dir = stub_dir / "bin"
    pc_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)

    (stub_dir / "xf86drm.h").write_text(STUB_XF86DRM)
    (pc_dir / "libdrm.pc").write_text(
        f"prefix={stub_dir}\n"
        f"includedir={stub_dir}\n"
        "Name: libdrm\n"
        "Description: Header-only stub for offline NAK compiler build (no libdrm linkage)\n"
        "Version: 2.4.125\n"
        f"Cflags: -I{stub_dir}\n"
        "Libs:\n"
    )
    (pc_dir / "libelf.pc").write_text(
        f"prefix={stub_dir}\n"
        f"includedir={stub_dir}\n"
        "Name: libelf\n"
        "Description: Header-only stub for offline NAK compiler build (no libelf linkage)\n"
        "Version: 0.191\n"
        f"Cflags: -I{stub_dir}\n"
        "Libs:\n"
    )
    for prog in ("mesa_clc", "vtn_bindgen2"):
        p = bin_dir / prog
        p.write_text("#!/bin/sh\necho 'stub: unexpected call to " + prog + "' >&2\nexit 1\n")
        p.chmod(0o755)

    env = os.environ.copy()
    env["PKG_CONFIG_PATH"] = f"{pc_dir}:{env.get('PKG_CONFIG_PATH', '')}".rstrip(":")
    env["BINDGEN_EXTRA_CLANG_ARGS"] = f"-I{stub_dir}"
    env["PATH"] = f"{bin_dir}:/opt/homebrew/bin:{pathlib.Path.home() / '.cargo/bin'}:{env.get('PATH', '')}"

    flags = f"-arch {args.arch} -mmacosx-version-min={args.macos_min}"
    cross_args: list[str] = []
    if args.arch == "arm64e":
        sysroot_dir = ensure_arm64e_rust_sysroot(stub_dir, env, args.macos_min)
        cross_file = write_arm64e_cross_files(stub_dir, bin_dir, sysroot_dir, args.macos_min)
        cross_args = ["--cross-file", str(cross_file)]
    if not (build_dir / "build.ninja").is_file():
        cmd = [
            args.meson, "setup", str(build_dir), str(mesa_src),
            *cross_args,
            "--buildtype=release",
            "-Ddefault_library=static",
            "-Dplatforms=",
            "-Dgallium-drivers=",
            "-Dvulkan-drivers=nouveau",
            "-Dglx=disabled",
            "-Degl=disabled",
            "-Dgbm=disabled",
            "-Dopengl=false",
            "-Dgles1=disabled",
            "-Dgles2=disabled",
            "-Dllvm=disabled",
            "-Dzstd=disabled",
            "-Dmesa-clc=system",
            "-Dshader-cache=disabled",
            "-Dshared-glapi=disabled",
            "-Dvideo-codecs=",
            "-Dbuild-tests=false",
            "-Dtools=",
            "-Dvalgrind=disabled",
            "-Dlibunwind=disabled",
            "-Dperfetto=false",
            "-Dexpat=disabled",
        ]
        if not cross_args:
            cmd += [f"-Dc_args={flags}", f"-Dcpp_args={flags}"]
        print("RUN:", " ".join(cmd))
        subprocess.check_call(cmd, env=env)

    cmd = [args.ninja, "-C", str(build_dir), *TARGETS]
    print("RUN:", " ".join(cmd))
    subprocess.check_call(cmd, env=env)

    missing = [t for t in TARGETS if not (build_dir / t).is_file()]
    if missing:
        raise SystemExit(f"missing built targets: {', '.join(missing)}")
    print(f"OK: built {len(TARGETS)} static NAK+NIR archives in {build_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
