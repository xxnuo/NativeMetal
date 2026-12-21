#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Build & audit standalone arm64e NativeNvidiaMetal.bundle (macOS 27, < 32 MiB).

Zero libLLVM, zero libdrm runtime, zero libelf runtime, zero zstd, zero Vulkan/Turnip, zero m2v.
Reuses mainline RustPacBoundary.c, PAC_RENAMES, and UniXNU/scripts/rust-pac-rewrite.py.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import plistlib
import re
import shutil
import subprocess
import sys

PAC_RENAMES = {
    "_pthread_create": "_nmb_pac_pthread_create",
    "__tlv_atexit": "_nmb_pac_tlv_atexit",
    "_atexit": "_nmb_pac_atexit",
    "___cxa_atexit": "_nmb_pac_cxa_atexit",
    "__dyld_register_func_for_add_image": "_nmb_pac_dyld_register_func_for_add_image",
    "__Unwind_Backtrace": "_nmb_pac_Unwind_Backtrace",
    "_dlsym": "_nmb_pac_dlsym",
}

MESA_NAK_ARCHIVES = (
    "src/nouveau/compiler/libnak.a",
    "src/nouveau/compiler/libnak_rs.a",
    "src/nouveau/headers/libnvidia_headers_c.a",
    "src/compiler/nir/libnir.a",
    "src/compiler/libcompiler.a",
    "src/compiler/rust/libcompiler_bindings.a",
    "src/compiler/rust/libcompiler_c_helpers.a",
    "src/util/blake3/libblake3.a",
    "src/util/libmesa_util.a",
    "src/util/libmesa_util_simd.a",
    "src/c11/impl/libmesa_util_c11.a",
)

AIR_NAK_SRCS = (
    "air_metadata.cpp",
    "air_to_nir.cpp",
    "bitcode_reader.cpp",
    "mtlb_parser.cpp",
    "nak_pipeline.cpp",
)

FORBIDDEN_DYLIB_PATTERNS = (
    "libllvm",
    "libdrm",
    "libelf",
    "libzstd",
    "libvulkan",
    "metal2vulkan",
    "freedreno",
    "turnip",
    "m2v",
)

OBJC_SYNC_SYMBOLS = frozenset(("_objc_sync_enter", "_objc_sync_exit"))
CXX_OBJC_PERSONALITY_SYMBOLS = frozenset(("___gxx_personality_v0", "___objc_personality_v0"))
MAX_BUNDLE_BYTES = 32 * 1024 * 1024


def capture(cmd: list[str], env: dict[str, str] | None = None) -> str:
    return subprocess.check_output(cmd, text=True, env=env).strip()


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def find_llvm_objcopy() -> str:
    for cand in (
        shutil.which("llvm-objcopy"),
        "/opt/homebrew/opt/llvm@22/bin/llvm-objcopy",
        "/opt/homebrew/opt/llvm/bin/llvm-objcopy",
        "/usr/local/opt/llvm@22/bin/llvm-objcopy",
        "/usr/local/opt/llvm/bin/llvm-objcopy",
    ):
        if cand and pathlib.Path(cand).is_file():
            return cand
    raise SystemExit("llvm-objcopy not found")


def run_pac_rewrite(pac_rewriter: pathlib.Path, exe: pathlib.Path, link_map: pathlib.Path, archive_name: str) -> None:
    """Run UniXNU rust-pac-rewrite.py, adding strict T4 proof for leaf Display::fmt vtable tail-calls."""
    spec = importlib.util.spec_from_file_location("rust_pac_rewrite", str(pac_rewriter))
    if spec is None or spec.loader is None:
        raise SystemExit(f"Unable to load {pac_rewriter}")
    rpr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rpr)

    orig_verify_tail = rpr.verify_tail_call_br
    active_text_sections = []

    def is_safe_after_entry_load(data, cur, w, reg, sym_start, sym_end, vmaddr, fileoff):
        if (w & 0xFC000000) == 0x14000000:  # B
            return True
        if (w & 0xFF000010) == 0x54000000:  # B.cond
            return True
        if (w & 0x7E000000) == 0x34000000:  # CBZ/CBNZ
            return True
        if (w & 0x7E000000) == 0x36000000:  # TBZ/TBNZ
            return True
        if (w & 0x3F80001F) == 0x3100001F or (w & 0x3F20001F) == 0x2B00001F:  # CMP/CMN
            return True
        if (w & 0x7F80001F) == 0x7200001F or (w & 0x7F20001F) == 0x6A00001F:  # TST
            return True
        if (w & 0xFFFFFC1F) == 0xD61F0000:
            br_reg = (w >> 5) & 31
            if br_reg == reg:  # earlier arm's br reg
                return True
            if rpr.verify_jump_table_br(data, cur, br_reg, sym_start, sym_end, vmaddr, fileoff, active_text_sections):
                return True
            return False
        return rpr.is_definitely_non_writing(w, reg)

    def verify_tail_with_leaf_entry_load(data, pc, reg, sym_start, sym_name, vmaddr, fileoff, max_lookback=32):
        reason = orig_verify_tail(data, pc, reg, sym_start, sym_name, vmaddr, fileoff, max_lookback)
        if reason is not None:
            return reason
        # T4a: Leaf match arms loading fnptr into `reg` once in entry block before any branch,
        # never clobbering `reg` and making zero BL/BLR calls before `pc`.
        loaded_at = None
        cur = sym_start
        while cur < pc:
            w = rpr.read_word(data, cur, vmaddr, fileoff)
            if loaded_at is None:
                if rpr.is_ctrl_barrier(w):
                    break
                if rpr.is_64bit_ptr_load(w, reg):
                    loaded_at = cur
                elif not rpr.is_definitely_non_writing(w, reg):
                    break
            else:
                if (w & 0xFC000000) == 0x94000000 or (w & 0xFFFFFC1F) == 0xD63F0000:  # BL / BLR
                    loaded_at = None
                    break
                if not is_safe_after_entry_load(data, cur, w, reg, sym_start, pc, vmaddr, fileoff):
                    loaded_at = None
                    break
            cur += 4
        if loaded_at is not None:
            return "leaf_entry_ptr_load"
        # T4b: Jump-table arm that loads fnptr into `reg` and tests a flag (`tbz`/`cbz`/`b.cond`)
        # before `br reg` (e.g. nak_rs::ir::AtomOp::fmt). Ensure zero writes/calls intervene, and
        # if reached via an earlier forward conditional branch inside a leaf Display::fmt, every
        # `reg` assignment preceding `pc` is a 64-bit load (zero BL/BLR).
        cur = pc - 4
        steps = 0
        while cur >= sym_start and steps < max_lookback:
            w = rpr.read_word(data, cur, vmaddr, fileoff)
            if (w & 0xFC000000) == 0x94000000 or (w & 0xFFFFFC1F) == 0xD63F0000:
                break
            if rpr.is_64bit_ptr_load(w, reg):
                return "arm_ptr_load"
            if (w & 0xFF000010) == 0x54000000 or (w & 0x7E000000) in (0x34000000, 0x36000000):
                cur -= 4
                steps += 1
                continue
            if (w & 0x3F80001F) == 0x3100001F or (w & 0x3F20001F) == 0x2B00001F:
                cur -= 4
                steps += 1
                continue
            if (w & 0xFC000000) == 0x14000000 or (w & 0xFFFFFC1F) == 0xD61F0000:
                break
            if not rpr.is_definitely_non_writing(w, reg):
                break
            cur -= 4
            steps += 1
        # T4c: Target of a conditional branch inside a leaf Display::fmt thunk where every write
        # to `reg` in [sym_start, pc) is a 64-bit load and the function makes zero BL/BLR calls.
        if "3fmt7Display3fmt" in sym_name:
            saw_load = False
            ok = True
            c = sym_start
            while c < pc:
                w = rpr.read_word(data, c, vmaddr, fileoff)
                if (w & 0xFC000000) == 0x94000000 or (w & 0xFFFFFC1F) == 0xD63F0000:
                    ok = False
                    break
                if rpr.is_64bit_ptr_load(w, reg):
                    saw_load = True
                elif not is_safe_after_entry_load(data, c, w, reg, sym_start, pc, vmaddr, fileoff):
                    ok = False
                    break
                c += 4
            if ok and saw_load:
                return "display_fmt_leaf_load"
        return None

    rpr.verify_tail_call_br = verify_tail_with_leaf_entry_load
    data = bytearray(exe.read_bytes())
    map_text = link_map.read_text(errors="replace")
    files, lo, hi, symbols = rpr.parse_link_map(map_text, archive_name)
    vmaddr, fileoff, text_sections, data_in_code = rpr.parse_macho_text(data)
    active_text_sections.extend(text_sections)
    counts = rpr.rewrite_image_bytes(data, symbols, files, lo, hi, vmaddr, fileoff, text_sections, data_in_code)
    audit = rpr.audit_no_rewritten_jump_tables(data, symbols, files, lo, hi, vmaddr, fileoff, text_sections, data_in_code)
    if (audit["preserved_jt"] != counts["jump_table"]
            or audit["rewritten_br"] != counts["br"]
            or audit["rewritten_blr"] != counts["blr"]):
        raise SystemExit(f"PAC audit mismatch for {archive_name}: counts={counts} audit={audit}")
    exe.write_bytes(data)
    print(
        f"PASS ({archive_name}): {counts['blr']} blr, {counts['br']} br (tail-calls), "
        f"{counts['jump_table']} jump-table br preserved ({len(files)} objects)",
        flush=True,
    )


def audit_macho(exe: pathlib.Path, otool: str, nm_tool: str, lipo: str) -> dict:
    run([lipo, "-verify_arch", "arm64e", str(exe)])
    header = exe.read_bytes()[:16]
    magic = int.from_bytes(header[0:4], "little")
    cputype = int.from_bytes(header[4:8], "little")
    subtype = int.from_bytes(header[8:12], "little") & 0xFFFFFF
    if (magic, cputype, subtype) != (0xFEEDFACF, 0x100000C, 2):
        raise SystemExit(f"Executable is not arm64e Mach-O: {exe}")

    deps = [ln.strip().split(" ", 1)[0] for ln in capture([otool, "-L", str(exe)]).splitlines()[1:] if ln.strip()]
    bad_deps = [
        d for d in deps
        if any(tok in d.lower() for tok in FORBIDDEN_DYLIB_PATTERNS)
        or not (d.startswith("/System/Library/") or d.startswith("/usr/lib/"))
    ]
    if bad_deps:
        raise SystemExit(f"Forbidden dylib linkage: {bad_deps}")

    load_cmds = capture([otool, "-l", str(exe)])
    has_objc_stubs = bool(re.search(r"^\s*sectname\s+__objc_stubs\s*$", load_cmds, re.M))
    undef_syms = {ln.strip().split()[-1] for ln in capture([nm_tool, "-u", str(exe)]).splitlines() if ln.strip()}
    all_syms = {ln.strip().split()[-1] for ln in capture([nm_tool, str(exe)]).splitlines() if ln.strip()}

    sync_imports = sorted(s for s in undef_syms if s in OBJC_SYNC_SYMBOLS)
    personality_imports = sorted(s for s in undef_syms if s in CXX_OBJC_PERSONALITY_SYMBOLS)
    stub_syms = sorted(s for s in (undef_syms | all_syms) if s.startswith("_objc_msgSend$"))

    if sync_imports:
        raise SystemExit(f"Forbidden @synchronized imports: {sync_imports}")
    if personality_imports:
        raise SystemExit(f"Forbidden C++/ObjC exception personality imports: {personality_imports}")
    if has_objc_stubs or stub_syms:
        raise SystemExit(f"Forbidden _objc_msgSend$ stubs (__objc_stubs={has_objc_stubs}): {stub_syms[:10]}")

    return {
        "dylibs": deps,
        "objc_sync_imports": 0,
        "objc_msgsend_stubs": 0,
        "cxx_objc_personality_imports": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True, help="NativeMetal repo root")
    parser.add_argument("--mesa-src", type=pathlib.Path, required=True, help="Pinned Mesa 85fda3b36405 source")
    parser.add_argument("--mesa-build", type=pathlib.Path, required=True, help="arm64e Mesa NAK+NIR build dir")
    parser.add_argument("--pac-rewriter", type=pathlib.Path, required=True, help="UniXNU/scripts/rust-pac-rewrite.py")
    parser.add_argument("--work", type=pathlib.Path, required=True, help="Scratch build directory")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Output NativeNvidiaMetal.bundle path")
    parser.add_argument("--pagesize", type=int, choices=(4096, 16384), default=4096)
    args = parser.parse_args()

    source = args.source.resolve()
    mesa_src = args.mesa_src.resolve()
    mesa_build = args.mesa_build.resolve()
    pac_rewriter = args.pac_rewriter.resolve()
    work = args.work.resolve()
    out_bundle = args.out.resolve()

    if not pac_rewriter.is_file():
        raise SystemExit(f"Missing rust-pac-rewrite.py: {pac_rewriter}")
    objcopy = find_llvm_objcopy()
    sdk = capture(["xcrun", "--sdk", "macosx", "--show-sdk-path"])
    clang = capture(["xcrun", "--sdk", "macosx", "--find", "clang"])
    clangxx = capture(["xcrun", "--sdk", "macosx", "--find", "clang++"])
    ar = capture(["xcrun", "--sdk", "macosx", "--find", "ar"])
    strip = capture(["xcrun", "--sdk", "macosx", "--find", "strip"])
    otool = capture(["xcrun", "--sdk", "macosx", "--find", "otool"])
    nm_tool = capture(["xcrun", "--sdk", "macosx", "--find", "nm"])
    lipo = capture(["xcrun", "--sdk", "macosx", "--find", "lipo"])
    cargo = shutil.which("cargo") or str(pathlib.Path.home() / ".cargo/bin/cargo")

    mesa_archives = []
    for rel in MESA_NAK_ARCHIVES:
        p = mesa_build / rel
        if not p.is_file():
            raise SystemExit(f"Missing arm64e Mesa archive: {p}")
        info = capture([lipo, "-info", str(p)])
        if "arm64e" not in info:
            raise SystemExit(f"Mesa archive is not arm64e: {p} ({info})")
        mesa_archives.append(p)

    work.mkdir(parents=True, exist_ok=True)
    obj_dir = work / "objs"
    if obj_dir.exists():
        shutil.rmtree(obj_dir)
    obj_dir.mkdir(parents=True)

    # 1. Build Rust arm64e staticlib (`native-nvidia-metal-ffi`) with -Z build-std=std,panic_unwind.
    cargo_env = os.environ.copy()
    cargo_env["RUSTC_BOOTSTRAP"] = "1"
    cargo_env["SDKROOT"] = sdk
    cargo_env["MACOSX_DEPLOYMENT_TARGET"] = "27.0"
    cargo_target = work / "cargo-target"
    run([
        cargo, "build", "--release",
        "-Z", "build-std=std,panic_unwind",
        "--target", "arm64e-apple-darwin",
        "--manifest-path", str(source / "Cargo.toml"),
        "-p", "native-nvidia-metal-ffi",
        "--target-dir", str(cargo_target),
    ], env=cargo_env)
    rust_lib = cargo_target / "arm64e-apple-darwin/release/libnative_nvidia_metal_ffi.a"
    if not rust_lib.is_file():
        raise SystemExit(f"Expected Rust staticlib missing: {rust_lib}")

    # 2. Rename C callback imports in Rust staticlibs to PAC wrappers.
    rename_args = [f"--redefine-sym={a}={b}" for a, b in PAC_RENAMES.items()]
    rust_lib_pac = work / "libnative_nvidia_metal_ffi_pac.a"
    run([objcopy, *rename_args, str(rust_lib), str(rust_lib_pac)])
    nak_rs_pac = work / "libnak_rs_pac.a"
    run([objcopy, *rename_args, str(mesa_build / "src/nouveau/compiler/libnak_rs.a"), str(nak_rs_pac)])
    link_archives = [nak_rs_pac if p.name == "libnak_rs.a" else p for p in mesa_archives]

    # 3. Compile RustPacBoundary.c and air-to-nir (NAK only, no ir3, no libLLVM, no HAVE_ENDIAN_H).
    base_flags = ["-target", "arm64e-apple-macos27.0", "-isysroot", sdk]
    c_flags = [
        *base_flags, "-O3", "-DNDEBUG",
        "-fno-exceptions", "-fno-unwind-tables", "-fno-asynchronous-unwind-tables",
        "-fno-stack-protector",
    ]
    cxx_flags = [
        *base_flags, "-O3", "-DNDEBUG",
        "-fno-exceptions", "-fno-cxx-exceptions",
        "-fno-unwind-tables", "-fno-asynchronous-unwind-tables",
        "-fno-rtti", "-fno-stack-protector",
        "-fvisibility-inlines-hidden",
    ]
    objcxx_flags = [
        *cxx_flags,
        "-fno-objc-exceptions", "-fno-objc-arc-exceptions",
        "-fno-objc-msgsend-selector-stubs",
    ]

    pac_c = source / "objc/NativeAdrenoMetalV2/RustPacBoundary.c"
    pac_obj = obj_dir / "RustPacBoundary.o"
    run([clang, *c_flags, "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", str(pac_c), "-o", str(pac_obj)])

    air_dir = source / "cpp/air-to-nir"
    mesa_defs = [
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1",
        "-DMESA_DEBUG=0",
        "-DNM_AIR_HAS_MESA=1",
        "-DNM_AIR_NO_IR3=1",
        "-DNM_AIR_HAS_NAK=1",
        "-DUTIL_ARCH_LITTLE_ENDIAN=1",
        "-DUTIL_ARCH_BIG_ENDIAN=0",
        "-DHAVE_PTHREAD=1",
        "-DHAVE_TIMESPEC_GET=1",
        "-DHAVE_STRUCT_TIMESPEC=1",
    ]
    mesa_inc = [
        "-isystem", str(mesa_src / "include"),
        "-isystem", str(mesa_src / "src"),
        "-isystem", str(mesa_src / "src/compiler"),
        "-isystem", str(mesa_src / "src/compiler/nir"),
        "-isystem", str(mesa_src / "src/nouveau/headers"),
        "-isystem", str(mesa_src / "src/nouveau/compiler"),
        "-isystem", str(mesa_build / "src"),
        "-isystem", str(mesa_build / "src/compiler"),
        "-isystem", str(mesa_build / "src/compiler/nir"),
        "-isystem", str(mesa_build / "src/nouveau/headers"),
        "-isystem", str(mesa_build / "src/nouveau/compiler"),
    ]
    air_objs = []
    for name in AIR_NAK_SRCS:
        src = air_dir / "src" / name
        obj = obj_dir / f"air_{src.stem}.o"
        run([
            clangxx, *cxx_flags, "-std=c++20",
            *mesa_defs,
            "-I", str(source / "schema/include"),
            "-I", str(air_dir / "include"),
            "-I", str(air_dir / "src"),
            *mesa_inc,
            "-c", str(src), "-o", str(obj),
        ])
        air_objs.append(str(obj))
    air_lib = work / "libair_to_nak.a"
    air_lib.unlink(missing_ok=True)
    run([ar, "rcs", str(air_lib), *air_objs])

    # 4. Link arm64e MH_BUNDLE.
    if out_bundle.exists():
        shutil.rmtree(out_bundle)
    contents_dir = out_bundle / "Contents"
    macos_dir = contents_dir / "MacOS"
    res_dir = contents_dir / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    exe = macos_dir / "NativeNvidiaMetal"
    link_map = work / "NativeNvidiaMetal.map"
    mm_src = source / "objc/NativeNvidiaMetal/NativeNvidiaMetal.mm"

    run([
        clangxx, *objcxx_flags, "-std=c++20", "-fobjc-arc", "-Wno-deprecated-declarations", "-bundle",
        "-I", str(source / "objc/NativeNvidiaMetal"),
        "-I", str(air_dir / "include"),
        "-x", "objective-c++", str(mm_src),
        "-x", "none",
        str(pac_obj), str(rust_lib_pac), str(air_lib),
        *[str(a) for a in link_archives],
        "-Wl,-dead_strip", f"-Wl,-map,{link_map}",
        "-lobjc", "-lz",
        "-framework", "Foundation",
        "-framework", "Metal",
        "-framework", "IOSurface",
        "-framework", "IOKit",
        "-F", f"{sdk}/System/Library/PrivateFrameworks",
        "-framework", "IOGPU",
        "-o", str(exe),
    ])

    # 5. Rewrite indirect branches in linked Rust arm64e archives BEFORE strip & codesign.
    run_pac_rewrite(pac_rewriter, exe, link_map, rust_lib_pac.name)
    map_text = link_map.read_text(errors="ignore")
    if nak_rs_pac.name in map_text:
        run_pac_rewrite(pac_rewriter, exe, link_map, nak_rs_pac.name)
    audit_macho(exe, otool, nm_tool, lipo)
    run([strip, "-x", str(exe)])

    # 6. Info.plist + publish marker + strict audit + size check + 4 KiB-page ad-hoc codesign.
    plist_doc = {
        "CFBundleIdentifier": "org.unixnu.NativeNvidiaMetal",
        "CFBundleExecutable": "NativeNvidiaMetal",
        "CFBundlePackageType": "BNDL",
        "CFBundleVersion": "1",
        "CFBundleShortVersionString": "1",
        "NSPrincipalClass": "NativeNvidiaMetalDevice",
        "LSMinimumSystemVersion": "27.0",
    }
    (contents_dir / "Info.plist").write_bytes(plistlib.dumps(plist_doc, fmt=plistlib.FMT_XML))
    hygiene = audit_macho(exe, otool, nm_tool, lipo)

    total_bytes = sum(p.stat().st_size for p in out_bundle.rglob("*") if p.is_file())
    if total_bytes >= MAX_BUNDLE_BYTES:
        raise SystemExit(f"Bundle exceeds 32 MiB limit: {total_bytes} bytes")

    (res_dir / "gpu-build.json").write_text(json.dumps({
        "backend": "native_nvidia_nak",
        "driver": "NativeNvidiaMetal",
        "arch": "arm64e",
        "mesa_compiler_commit": "85fda3b36405bcaea8bffc64aa4f2651dc90770d",
        "llvm_runtime": False,
        "libdrm_runtime": False,
        "libelf_runtime": False,
        "zstd_runtime": False,
        "vulkan_runtime": False,
        "m2v_runtime": False,
        "bundle_bytes": total_bytes,
        "unsigned_executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "linked_dylibs": hygiene["dylibs"],
        "page_size": args.pagesize,
    }, indent=2) + "\n")

    publish_marker = out_bundle.parent / "NativeNvidiaMetal.publish"
    publish_marker.write_text("publish\n")

    codesign = "/usr/bin/codesign"
    run([codesign, "--force", "--sign", "-", "--pagesize", str(args.pagesize),
         "--identifier", "org.unixnu.NativeNvidiaMetal", str(out_bundle)])
    run([codesign, "--verify", "--strict", str(out_bundle)])
    sig = subprocess.run(
        [codesign, "--display", "--verbose=4", str(out_bundle)],
        check=True, capture_output=True, text=True,
    ).stderr
    if not re.search(rf"^Page size={args.pagesize}$", sig, re.M):
        raise SystemExit(f"Signature does not use {args.pagesize}-byte pages")
    cdhash = re.search(r"^CDHash=([0-9a-f]{40})$", sig, re.M)
    receipt = {
        **hygiene,
        "bundle_bytes": total_bytes,
        "cdhash": cdhash.group(1) if cdhash else "unknown",
        "signed_executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "publish_marker": str(publish_marker),
    }
    (out_bundle.parent / "bundle-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PASS - {out_bundle} ({total_bytes / (1024*1024):.2f} MiB, CDHash={receipt['cdhash']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
