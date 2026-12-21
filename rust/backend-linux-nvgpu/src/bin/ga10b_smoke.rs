// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Live Orin GA10B silicon smoke tests:
//! 1. `test_ga10b_copy_fence`: NVC7B5 DMA copy + pattern fill + 64-bit semaphore (`0xdecafbad12345678`)
//! 2. `test_ga10b_compute_air`: Metal Compute AIR -> NAK SM87 SASS -> NVC7C0 QMD v03.00 -> GA10B
//! 3. `test_ga10b_render_3d_air`: Metal VS+FS AIR -> NAK SM87 SPH+SASS -> NVC797 -> BGRA8 & RGBA16F

use std::env;
use std::fs;
use std::path::Path;
use std::time::Duration;

use backend_linux_nvgpu::NvgpuSession;
use pushbuf_nvidia::{ce, compute, g3d, gpfifo, PushBuf, SUBCH_3D, SUBCH_COMPUTE, SUBCH_COPY};

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut mm = m;
            let mut ee = -14i32;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            mm &= 0x3FF;
            (s << 31) | (((ee + 127) as u32) << 23) | (mm << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xFF << 23) | (m << 13)
    } else {
        (s << 31) | (((e - 15 + 127) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn load_u32_vec(path: &Path) -> Vec<u32> {
    let bytes = fs::read(path).expect("read binary fixture");
    assert_eq!(bytes.len() % 4, 0, "fixture must be 4B aligned: {}", path.display());
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: {} <nak-fixture-dir> [--test copy|compute|3d|all]", args[0]);
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let filter = if args.len() >= 4 && args[2] == "--test" {
        args[3].as_str()
    } else {
        "all"
    };
    let run_copy = filter == "all" || filter == "copy";
    let run_compute = filter == "all" || filter == "compute";
    let run_3d = filter == "all" || filter == "3d";
    let timeout = Duration::from_secs(5);

    let sess = NvgpuSession::open_default().expect("open /dev/nvmap + /dev/nvhost-ctrl-gpu");
    println!(
        "GA10B: chip={} arch=0x{:x} impl=0x{:x} rev=0x{:x} gpc={} tpc/gpc={} big_page={} 3d=0x{:x} comp=0x{:x} copy=0x{:x} gpfifo=0x{:x} flags=0x{:x}",
        sess.chars.chipname,
        sess.chars.arch,
        sess.chars.impl_id,
        sess.chars.rev,
        sess.chars.num_gpc,
        sess.chars.num_tpc_per_gpc,
        sess.chars.big_page_size,
        sess.chars.threed_class,
        sess.chars.compute_class,
        sess.chars.dma_copy_class,
        sess.chars.gpfifo_class,
        sess.chars.flags
    );

    // ==================== Test 1: NVC7B5 copy/fill + 64-bit semaphore ====================
    if run_copy {
        let ch = sess.open_channel(1024, sess.classes.copy).expect("open CE channel");
        let mut pb_bo = sess.alloc_bo(65536, true).expect("alloc pb");
        let mut sem_bo = sess.alloc_bo(4096, true).expect("alloc sem");
        let mut src_bo = sess.alloc_bo(65536, true).expect("alloc src");
        let dst_bo = sess.alloc_bo(65536, true).expect("alloc dst");
        let fill_bo = sess.alloc_bo(65536, true).expect("alloc fill");

        let mut src_pat = vec![0u32; 4096];
        for (i, w) in src_pat.iter_mut().enumerate() {
            *w = 0xA500_0000u32 ^ (i as u32).wrapping_mul(0x0101_0001);
        }
        src_bo.write_u32_slice(0, &src_pat);
        sem_bo.write_u64_volatile(0, 0);

        let sentinel: u64 = 0xdecafbad_12345678;
        let mut pb = PushBuf::with_capacity(64);
        gpfifo::semaphore_release_64(&mut pb, SUBCH_3D, sem_bo.gpu_va + 32, 0x1111_2222_3333_4444, false);
        pb.set_object(SUBCH_COPY, sess.classes.copy);
        gpfifo::semaphore_release_64(&mut pb, SUBCH_3D, sem_bo.gpu_va + 40, 0x5555_6666_7777_8888, false);
        ce::copy_linear(&mut pb, src_bo.gpu_va, dst_bo.gpu_va, 16384, true);
        ce::fill_u32(&mut pb, fill_bo.gpu_va, 4096, 0x5A5A_C3C3, true);
        ce::semaphore_release_64(&mut pb, sem_bo.gpu_va, sentinel);

        if let Err(e) = ch.submit_and_wait_sem64(&mut pb_bo, &pb, &mut sem_bo, 0, sentinel, timeout) {
            let d0 = dst_bo.read_u32_volatile(0);
            let f0 = fill_bo.read_u32_volatile(0);
            let s0 = sem_bo.read_u64_volatile(0);
            let h1 = sem_bo.read_u64_volatile(32);
            let h2 = sem_bo.read_u64_volatile(40);
            panic!("test_ga10b_copy_fence submit/wait: {e} | ch={} pb_va=0x{:x} h1=0x{h1:016x} h2=0x{h2:016x} dst[0]=0x{d0:08x} fill[0]=0x{f0:08x} sem=0x{s0:016x}", ch.hw_channel_id, pb_bo.gpu_va);
        }

        let dst_bytes = dst_bo.as_slice();
        for i in 0..4096usize {
            let got = u32::from_le_bytes([
                dst_bytes[i * 4],
                dst_bytes[i * 4 + 1],
                dst_bytes[i * 4 + 2],
                dst_bytes[i * 4 + 3],
            ]);
            assert_eq!(got, src_pat[i], "copy mismatch at word {i}");
        }
        let fill_bytes = fill_bo.as_slice();
        for i in 0..1024usize {
            let got = u32::from_le_bytes([
                fill_bytes[i * 4],
                fill_bytes[i * 4 + 1],
                fill_bytes[i * 4 + 2],
                fill_bytes[i * 4 + 3],
            ]);
            assert_eq!(got, 0x5A5A_C3C3, "fill mismatch at word {i}");
        }
        println!("[PASS] test_ga10b_copy_fence: 16KiB copy + 4KiB fill + sem64=0x{sentinel:016x} (ch={})", ch.hw_channel_id);
    }

    // ==================== Test 2: Metal Compute AIR -> NAK SM87 -> NVC7C0 QMD ====================
    if run_compute {
        let sass = fs::read(dir.join("vec_add_cs.sass")).expect("read vec_add_cs.sass");
        let qmd_raw = load_u32_vec(&dir.join("vec_add_cs.qmd"));
        let mut qmd = [0u32; 64];
        qmd.copy_from_slice(&qmd_raw[..64]);

        let ch = sess.open_channel(1024, sess.classes.compute).expect("open compute channel");
        let mut pb_bo = sess.alloc_bo(65536, true).expect("alloc pb");
        let mut sem_bo = sess.alloc_bo(4096, true).expect("alloc sem");
        let mut code_bo = sess.alloc_bo(65536, true).expect("alloc code");
        let mut qmd_bo = sess.alloc_bo(4096, true).expect("alloc qmd");
        let mut cb0_bo = sess.alloc_bo(4096, true).expect("alloc cb0");
        let mut in_bo = sess.alloc_bo(16384, true).expect("alloc in");
        let out_bo = sess.alloc_bo(16384, true).expect("alloc out");

        code_bo.write_bytes(0, &sass);
        let n_elems: usize = 1024;
        let mut in_vals = vec![0u32; n_elems];
        for i in 0..n_elems {
            in_vals[i] = (i as f32).to_bits();
        }
        in_bo.write_u32_slice(0, &in_vals);

        // cb0 root descriptor table: slot 0 = in_bo, slot 1 = out_bo
        let mut cb0 = vec![0u32; 256];
        cb0[0] = in_bo.gpu_va as u32;
        cb0[1] = (in_bo.gpu_va >> 32) as u32;
        cb0[2] = (n_elems * 4) as u32;
        cb0[4] = out_bo.gpu_va as u32;
        cb0[5] = (out_bo.gpu_va >> 32) as u32;
        cb0[6] = (n_elems * 4) as u32;
        cb0_bo.write_u32_slice(0, &cb0);

        let cs_sem: u64 = 0xc0ffee00_00001024;
        sem_bo.write_u64_volatile(0, 0);
        // 1024 threads / 32 per CTA = 32 CTAs
        compute::qmd3_patch_launch(
            &mut qmd,
            code_bo.gpu_va,
            [32, 1, 1],
            cb0_bo.gpu_va,
            1024,
            Some((sem_bo.gpu_va, cs_sem)),
        );
        qmd_bo.write_u32_slice(0, &qmd);

        let mut pb = PushBuf::with_capacity(96);
        gpfifo::semaphore_release_64(&mut pb, SUBCH_3D, sem_bo.gpu_va + 32, 0xAAAA_BBBB_CCCC_DDDD, false);
        pb.set_object(SUBCH_COMPUTE, sess.classes.compute);
        compute::semaphore_release_32(&mut pb, sem_bo.gpu_va + 16, 0x0000_0001);
        compute::init_compute(&mut pb, 8, 7, 16);
        compute::semaphore_release_32(&mut pb, sem_bo.gpu_va + 16, 0x0000_0002);
        pb.mthd1(SUBCH_COMPUTE, compute::INVALIDATE_SHADER_CACHES_NO_WFI, (1 << 0) | (1 << 4) | (1 << 12));
        compute::semaphore_release_32(&mut pb, sem_bo.gpu_va + 16, 0x0000_0003);
        pb.mthd1(SUBCH_COMPUTE, compute::SEND_PCAS_A, (qmd_bo.gpu_va >> 8) as u32);
        pb.immd(SUBCH_COMPUTE, compute::SEND_SIGNALING_PCAS2_B, compute::PCAS2_INVALIDATE_COPY_SCHEDULE);
        compute::semaphore_release_32(&mut pb, sem_bo.gpu_va + 16, 0x0000_0004);
        pb.mthd1(SUBCH_COMPUTE, compute::WAIT_FOR_IDLE, 0);
        compute::semaphore_release_32(&mut pb, sem_bo.gpu_va + 16, 0xCAFE_BABE);

        let wait_res = ch.submit_and_wait_sem64(&mut pb_bo, &pb, &mut sem_bo, 0, cs_sem, timeout);
        if let Err(e) = wait_res {
            let h1 = sem_bo.read_u64_volatile(32);
            let eng_sem = sem_bo.read_u32_volatile(16);
            let out_bytes = out_bo.as_slice();
            let first4: Vec<f32> = (0..4)
                .map(|i| f32::from_le_bytes([out_bytes[i * 4], out_bytes[i * 4 + 1], out_bytes[i * 4 + 2], out_bytes[i * 4 + 3]]))
                .collect();
            panic!("test_ga10b_compute_air failed: {e} | h1=0x{h1:016x} eng_sem=0x{eng_sem:08x} out[0..4]={first4:?} qmd_w18=0x{:08x} qmd_w19=0x{:08x}", qmd[18], qmd[19]);
        }

        let out_bytes = out_bo.as_slice();
        let mut ok_count = 0usize;
        for i in 0..n_elems {
            let got = f32::from_le_bytes([
                out_bytes[i * 4],
                out_bytes[i * 4 + 1],
                out_bytes[i * 4 + 2],
                out_bytes[i * 4 + 3],
            ]);
            let exp = (i as f32) * 2.0 + 1.0;
            if (got - exp).abs() < 1e-4 {
                ok_count += 1;
            } else if i < 8 {
                eprintln!("compute mismatch[{i}]: got={got} exp={exp}");
            }
        }
        assert_eq!(ok_count, n_elems, "compute matched {ok_count}/{n_elems}");
        println!("[PASS] test_ga10b_compute_air: {ok_count}/{n_elems} match (out[i]=in[i]*2+1, QMD v03.00, ch={})", ch.hw_channel_id);
    }

    // ==================== Test 3: Metal 3D VS+FS AIR -> NAK SM87 -> NVC797 (BGRA8 & RGBA16F) ====================
    if run_3d {
        let vs_sph = fs::read(dir.join("tri_vs.sph")).expect("read tri_vs.sph");
        let vs_sass = fs::read(dir.join("tri_vs.sass")).expect("read tri_vs.sass");
        let fs_sph = fs::read(dir.join("tri_fs.sph")).expect("read tri_fs.sph");
        let fs_sass = fs::read(dir.join("tri_fs.sass")).expect("read tri_fs.sass");

        let mut pb_bo = sess.alloc_bo(65536, true).expect("alloc pb");
        let mut sem_bo = sess.alloc_bo(4096, true).expect("alloc sem");
        let mut prog_bo = sess.alloc_bo(65536, true).expect("alloc prog");
        let mut vb_bo = sess.alloc_bo(4096, true).expect("alloc vb");
        let ch = sess.open_channel(1024, sess.classes.eng3d).expect("open 3D channel");

        // SPHV4 (SM >= 73) is 128 bytes (32 dwords); pad 80B fixture headers if needed.
        let vs_off = 0usize;
        let fs_off = 0x1000usize;
        let sph_bytes = sess.classes.sph_size_b as usize;
        assert!(vs_sph.len() <= sph_bytes && fs_sph.len() <= sph_bytes);
        prog_bo.write_bytes(vs_off, &vs_sph);
        prog_bo.write_bytes(vs_off + sph_bytes, &vs_sass);
        prog_bo.write_bytes(fs_off, &fs_sph);
        prog_bo.write_bytes(fs_off + sph_bytes, &fs_sass);

        // Fullscreen triangle (3 vertices * 2 vec4<f32> = 96 bytes): pos(xyzw), color(rgba)
        let verts: [f32; 24] = [
            -1.0, -1.0, 0.0, 1.0,  0.25, 0.75, 0.50, 1.0,
             3.0, -1.0, 0.0, 1.0,  0.25, 0.75, 0.50, 1.0,
            -1.0,  3.0, 0.0, 1.0,  0.25, 0.75, 0.50, 1.0,
        ];
        let vwords: Vec<u32> = verts.iter().map(|v| v.to_bits()).collect();
        vb_bo.write_u32_slice(0, &vwords);

        let w = 64u32;
        let h = 64u32;

        for (label, hw_fmt, bpp, sem_val) in [
            ("BGRA8Unorm", g3d::FMT_BGRA8_UNORM, 4u32, 0x3d00_0001u32),
            ("RGBA16Float", g3d::FMT_RGBA16F, 8u32, 0x3d00_0002u32),
        ] {
            let pitch = w * bpp;
            let rt_bo = sess.alloc_bo((pitch * h) as usize, true).expect("alloc rt");
            sem_bo.write_u64_volatile(0, 0);

            let mut pb = PushBuf::with_capacity(128);
            pb.set_object(SUBCH_3D, sess.classes.eng3d);
            g3d::init_minimal_state(&mut pb, 8, 7);
            pb.mthd1(SUBCH_3D, 0x0d68, 0x3FFF); // SET_STATISTICS_COUNTER: enable all
            pb.mthd1(SUBCH_3D, 0x194c, 0); // SET_WINDOW_CLIP_ENABLE = FALSE
            pb.mthd1(SUBCH_3D, 0x1510, 0); // SET_USER_CLIP_ENABLE = 0
            pb.mthd1(SUBCH_3D, 0x1940, 0); // SET_USER_CLIP_OP = 0
            pb.mthd1(SUBCH_3D, 0x0740, 0); // SET_RASTER_INPUT = stream 0
            pb.mthd1(SUBCH_3D, 0x1948, 0); // SET_PRIMITIVE_TOPOLOGY_CONTROL = USE_TOPOLOGY_IN_BEGIN
            pb.mthd1(SUBCH_3D, 0x12d4, 0x1d01); // SET_SHADE_MODE = OGL_SMOOTH
            pb.mthd1(SUBCH_3D, 0x1968, 0); // SET_ZCULL = DISABLE
            pb.mthd1(SUBCH_3D, 0x1590, 0x3f); // SET_ACTIVE_ZCULL_REGION = disabled
            pb.mthd1(SUBCH_3D, 0x196c, 0); // SET_ZCULL_BOUNDS = 0
            pb.mthd1(SUBCH_3D, 0x0210, 0); // SET_API_MANDATED_EARLY_Z = FALSE
            pb.mthd1(SUBCH_3D, 0x0f1c, 0); // SET_POST_Z_PS_IMASK = FALSE
            pb.mthd1(SUBCH_3D, 0x02cc, 0); // SET_VARIABLE_PIXEL_RATE_SHADING_TABLE_SELECT = const 0
            pb.mthd1(SUBCH_3D, 0x02d0, 0x3f); // SET_ROOT_TABLE_PREFETCH
            pb.inc(SUBCH_3D, 0x0360, &[0x2016_4010, 0x20]); // SET_SUBTILING_PERF_KNOB_A/B
            pb.mthd1(SUBCH_3D, 0x0f90, 1); // SET_SINGLE_CT_WRITE_CONTROL = TRUE
            pb.mthd1(SUBCH_3D, 0x135c, 0); // SET_SINGLE_ROP_CONTROL = FALSE
            pb.mthd1(SUBCH_3D, 0x0300, 0); // SET_PS_OUTPUT_SAMPLE_MASK_USAGE = FALSE
            pb.mthd1(SUBCH_3D, 0x113c, 0); // SET_FILL_VIA_TRIANGLE = DISABLED
            pb.mthd1(SUBCH_3D, 0x02ec, 0); // SET_RASTER_BOUNDING_BOX = BBOX
            pb.mthd1(SUBCH_3D, 0x1558, 1); // SET_RENDER_ENABLE_C = TRUE
            pb.mthd1(SUBCH_3D, 0x077c, 0xFF00_0000); // SET_SHADER_LOCAL_MEMORY_WINDOW
            pb.inc(SUBCH_3D, 0x0f84, &[(vb_bo.gpu_va >> 32) as u32, vb_bo.gpu_va as u32]);
            pb.mthd1(SUBCH_3D, 0x15d0, 0); // SET_ANTI_ALIAS = 1X1
            pb.inc(SUBCH_3D, 0x11e0, &[0x8888_8888; 4]); // SET_ANTI_ALIAS_SAMPLE_POSITIONS = center
            pb.inc(SUBCH_3D, 0x0fbc, &[0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF]); // SET_SAMPLE_MASK_X0_Y0..X1_Y1
            pb.mthd1(SUBCH_3D, 0x197c, 0); // SET_CLIP_ID_TEST = FALSE
            pb.mthd1(SUBCH_3D, 0x0754, 1); // SET_HYBRID_ANTI_ALIAS_CONTROL = 1 pass
            pb.mthd1(SUBCH_3D, 0x1138, 1); // SET_POST_PS_INITIAL_COVERAGE = TRUE
            pb.mthd1(SUBCH_3D, 0x153c, 0); // SET_ANTI_ALIAS_ALPHA_CONTROL = 0
            pb.mthd1(SUBCH_3D, 0x1534, 1); // SET_ANTI_ALIAS_ENABLE = TRUE
            pb.mthd1(SUBCH_3D, 0x0dac, 0x1b02); // SET_FRONT_POLYGON_MODE = FILL
            pb.mthd1(SUBCH_3D, 0x0db0, 0x1b02); // SET_BACK_POLYGON_MODE = FILL
            pb.mthd1(SUBCH_3D, 0x1514, 1); // SET_ZPASS_PIXEL_COUNT = TRUE
            g3d::set_color_target_pitch(&mut pb, 0, rt_bo.gpu_va, pitch, h, hw_fmt);
            pb.mthd1(SUBCH_3D, g3d::SET_SURFACE_CLIP_HORIZONTAL, w << 16);
            g3d::set_viewport_full(&mut pb, w, h);
            pb.mthd1(SUBCH_3D, g3d::SET_SCISSOR_ENABLE_BASE, 0);
            pb.mthd1(SUBCH_3D, g3d::SET_VIEWPORT_CLIP_CONTROL, 1 | (1 << 3) | (1 << 4) | (2 << 16));
            g3d::clear_color_target(&mut pb, [0.0, 0.0, 0.0, 1.0]);
            g3d::bind_pipeline_shader(&mut pb, g3d::SHADER_SLOT_VS, prog_bo.gpu_va + vs_off as u64, 24);
            g3d::bind_pipeline_shader(&mut pb, g3d::SHADER_SLOT_FS, prog_bo.gpu_va + fs_off as u64, 24);
            g3d::bind_vertex_stream_vec4(&mut pb, 0, vb_bo.gpu_va, 32);
            g3d::set_vertex_stream_size(&mut pb, 0, 96);
            g3d::set_vertex_attrib_f32x4(&mut pb, 0, 0, 0);
            g3d::set_vertex_attrib_f32x4(&mut pb, 1, 0, 16);
            g3d::draw_arrays(&mut pb, g3d::BEGIN_OP_TRIANGLES, 0, 3);
            pb.mthd1(SUBCH_3D, 0x0110, 0); // WFI
            g3d::semaphore_release_32(&mut pb, sem_bo.gpu_va, sem_val);

            ch.submit_and_wait_sem32(&mut pb_bo, &pb, &mut sem_bo, 0, sem_val, timeout)
                .unwrap_or_else(|e| panic!("test_ga10b_render_3d_air {label} failed: {e}"));

            let raw = rt_bo.as_slice();
            let mut lit = 0usize;
            if bpp == 4 {
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let o = y * pitch as usize + x * 4;
                        let (b, g, r, a) = (raw[o], raw[o + 1], raw[o + 2], raw[o + 3]);
                        if r > 0 || g > 0 || b > 0 {
                            lit += 1;
                        }
                        if x == 32 && y == 32 {
                            println!("  BGRA8 center(32,32) = rgba({r},{g},{b},{a})");
                        }
                    }
                }
            } else {
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let o = y * pitch as usize + x * 8;
                        let r = f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]));
                        let g = f16_to_f32(u16::from_le_bytes([raw[o + 2], raw[o + 3]]));
                        let b = f16_to_f32(u16::from_le_bytes([raw[o + 4], raw[o + 5]]));
                        let a = f16_to_f32(u16::from_le_bytes([raw[o + 6], raw[o + 7]]));
                        if r > 0.0 || g > 0.0 || b > 0.0 {
                            lit += 1;
                        }
                        if x == 32 && y == 32 {
                            println!("  RGBA16F center(32,32) = rgba({r:.3},{g:.3},{b:.3},{a:.3})");
                        }
                    }
                }
            }
            assert!(lit > 0, "{label}: expected lit > 0, got 0");
            println!("[PASS] test_ga10b_render_3d_air {label} 64x64: lit={lit}/{} (ch={})", w * h, ch.hw_channel_id);
        }
    }

    println!("ALL GA10B SILICON TESTS PASSED");
}
