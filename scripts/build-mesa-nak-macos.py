#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build pinned Mesa 85fda3b36405 static NIR + NAK libraries for macOS arm64e (zero LLVM/libdrm/Vulkan)."""

from __future__ import annotations

import argparse
import os
import pathlib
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesa-src", type=pathlib.Path, required=True)
    parser.add_argument("--build-dir", type=pathlib.Path, required=True)
    parser.add_argument("--stub-dir", type=pathlib.Path, required=True)
    parser.add_argument("--meson", type=str, default="meson")
    parser.add_argument("--ninja", type=str, default="ninja")
    parser.add_argument("--macos-min", type=str, default="27.0")
    parser.add_argument("--arch", choices=["arm64", "arm64e"], default="arm64")
    args = parser.parse_args()

    mesa_src = args.mesa_src.resolve()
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
    if not (build_dir / "build.ninja").is_file():
        cmd = [
            args.meson, "setup", str(build_dir), str(mesa_src),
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
            f"-Dc_args={flags}",
            f"-Dcpp_args={flags}",
        ]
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
