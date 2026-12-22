// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Authentic NVIDIA GPFIFO pushbuffer method stream encoder derived from pinned
//! Mesa `85fda3b36405` `src/nouveau/headers/nvidia/classes/`.
//!
//! Covers:
//! - `NVC56F`/`NVC66F`/`NVC76F`/`NVCA6F` GPFIFO host & method headers
//! - `NVC6B5`/`NVC7B5`/`NVCAB5` Copy Engine (linear copy, pattern fill, 64-bit semaphore)
//! - `NVC6C0`/`NVC7C0`/`NVCDC0`/`NVCEC0` Compute Engine & QMD v03.00 patcher
//! - `NVC697`/`NVC797`/`NVCD97`/`NVCE97` 3D Engine (color target, viewport, shaders, clear, draw, semaphore)
//! - Cross-generation class dispatch for Orin `GA10B` (`0x17b`, SM87) and Thor `GB10B` (`0x1ab` SM100, `0x1b0` SM120)

pub const SUBCH_3D: u32 = 0;
pub const SUBCH_COMPUTE: u32 = 1;
pub const SUBCH_I2M: u32 = 2;
pub const SUBCH_2D: u32 = 3;
pub const SUBCH_COPY: u32 = 4;

// Hardware chip IDs matching NativeMetal `air_to_nir_cabi.h`
pub const CHIP_GA10B: u32 = 0x0000_017b;
pub const CHIP_GB10B_SM100: u32 = 0x0000_01ab;
pub const CHIP_GB10B_SM120: u32 = 0x0000_01b0;

// Hardware classes (`linux-nvgpu/include/nvgpu/class.h` & `open-gpu-kernel-modules/g_allclasses.h`)
pub const AMPERE_A: u32 = 0xC697;
pub const AMPERE_B: u32 = 0xC797;
pub const AMPERE_COMPUTE_A: u32 = 0xC6C0;
pub const AMPERE_COMPUTE_B: u32 = 0xC7C0;
pub const AMPERE_DMA_COPY_A: u32 = 0xC6B5;
pub const AMPERE_DMA_COPY_B: u32 = 0xC7B5;
pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xC56F;
pub const AMPERE_CHANNEL_GPFIFO_B: u32 = 0xC76F;

pub const BLACKWELL_A: u32 = 0xCD97;
pub const BLACKWELL_B: u32 = 0xCE97;
pub const BLACKWELL_COMPUTE_A: u32 = 0xCDC0;
pub const BLACKWELL_COMPUTE_B: u32 = 0xCEC0;
pub const BLACKWELL_DMA_COPY_B: u32 = 0xCAB5;
pub const BLACKWELL_CHANNEL_GPFIFO_B: u32 = 0xCA6F;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvClassTable {
    pub chip_id: u32,
    pub sm: u32,
    pub gpfifo: u32,
    pub eng3d: u32,
    pub compute: u32,
    pub copy: u32,
    pub qmd_size_b: u32,
    pub sph_size_b: u32,
}

impl NvClassTable {
    pub const fn ampere_a() -> Self {
        Self {
            chip_id: 0x0000_0170,
            sm: 80,
            gpfifo: AMPERE_CHANNEL_GPFIFO_A,
            eng3d: AMPERE_A,
            compute: AMPERE_COMPUTE_A,
            copy: AMPERE_DMA_COPY_A,
            qmd_size_b: 256,
            sph_size_b: 128, // SPHV4 (sm >= 73)
        }
    }

    pub const fn ga10b() -> Self {
        Self {
            chip_id: CHIP_GA10B,
            sm: 87,
            gpfifo: AMPERE_CHANNEL_GPFIFO_B,
            eng3d: AMPERE_B,
            compute: AMPERE_COMPUTE_B,
            copy: AMPERE_DMA_COPY_B,
            qmd_size_b: 256,
            sph_size_b: 128, // SPHV4 (sm >= 73)
        }
    }

    pub const fn gb10b_sm100() -> Self {
        Self {
            chip_id: CHIP_GB10B_SM100,
            sm: 100,
            gpfifo: BLACKWELL_CHANNEL_GPFIFO_B,
            eng3d: BLACKWELL_A,
            compute: BLACKWELL_COMPUTE_A,
            copy: BLACKWELL_DMA_COPY_B,
            qmd_size_b: 384,
            sph_size_b: 128,
        }
    }

    pub const fn gb10b_sm120() -> Self {
        Self {
            chip_id: CHIP_GB10B_SM120,
            sm: 120,
            gpfifo: BLACKWELL_CHANNEL_GPFIFO_B,
            eng3d: BLACKWELL_B,
            compute: BLACKWELL_COMPUTE_B,
            copy: BLACKWELL_DMA_COPY_B,
            qmd_size_b: 384,
            sph_size_b: 128,
        }
    }

    pub const fn for_chip(chip_id: u32) -> Option<Self> {
        match chip_id {
            0x0000_0170 => Some(Self::ampere_a()),
            CHIP_GA10B => Some(Self::ga10b()),
            CHIP_GB10B_SM100 => Some(Self::gb10b_sm100()),
            CHIP_GB10B_SM120 => Some(Self::gb10b_sm120()),
            _ => None,
        }
    }
}

/// `NV906F_DMA_SEC_OP_*` method header encodings (`cl906f.h`).
#[inline]
pub const fn mthd_hdr_inc(subch: u32, mthd: u32, count: u32) -> u32 {
    (1u32 << 29) | ((count & 0x1FFF) << 16) | ((subch & 0x7) << 13) | ((mthd >> 2) & 0x0FFF)
}

#[inline]
pub const fn mthd_hdr_non_inc(subch: u32, mthd: u32, count: u32) -> u32 {
    (3u32 << 29) | ((count & 0x1FFF) << 16) | ((subch & 0x7) << 13) | ((mthd >> 2) & 0x0FFF)
}

#[inline]
pub const fn mthd_hdr_immd(subch: u32, mthd: u32, val13: u32) -> u32 {
    (4u32 << 29) | ((val13 & 0x1FFF) << 16) | ((subch & 0x7) << 13) | ((mthd >> 2) & 0x0FFF)
}

#[inline]
pub const fn mthd_hdr_one_inc(subch: u32, mthd: u32, count: u32) -> u32 {
    (5u32 << 29) | ((count & 0x1FFF) << 16) | ((subch & 0x7) << 13) | ((mthd >> 2) & 0x0FFF)
}

/// `NVC56F_GP_ENTRY0`/`GP_ENTRY1` 64-bit GPFIFO entry (`clc56f.h`).
#[inline]
pub const fn encode_gpfifo_entry(pb_va: u64, pb_dwords: u32, sync_wait: bool) -> (u32, u32) {
    let entry0 = (pb_va as u32) & 0xFFFF_FFFC;
    let hi = ((pb_va >> 32) as u32) & 0xFF;
    let len_bits = (pb_dwords & 0x001F_FFFF) << 10;
    let sync_bit = if sync_wait { 1u32 << 31 } else { 0 };
    (entry0, hi | len_bits | sync_bit)
}

/// Bounded NVIDIA pushbuffer command stream builder.
#[derive(Debug, Clone, Default)]
pub struct PushBuf {
    words: Vec<u32>,
}

impl PushBuf {
    pub fn new() -> Self {
        Self { words: Vec::new() }
    }

    pub fn with_capacity(dwords: usize) -> Self {
        Self { words: Vec::with_capacity(dwords) }
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn into_words(self) -> Vec<u32> {
        self.words
    }

    pub fn len_dwords(&self) -> usize {
        self.words.len()
    }

    pub fn inc(&mut self, subch: u32, mthd: u32, data: &[u32]) {
        assert!(!data.is_empty() && data.len() <= 0x1FFF);
        self.words.push(mthd_hdr_inc(subch, mthd, data.len() as u32));
        self.words.extend_from_slice(data);
    }

    pub fn mthd1(&mut self, subch: u32, mthd: u32, val: u32) {
        self.words.push(mthd_hdr_inc(subch, mthd, 1));
        self.words.push(val);
    }

    pub fn non_inc(&mut self, subch: u32, mthd: u32, data: &[u32]) {
        assert!(!data.is_empty() && data.len() <= 0x1FFF);
        self.words.push(mthd_hdr_non_inc(subch, mthd, data.len() as u32));
        self.words.extend_from_slice(data);
    }

    pub fn one_inc(&mut self, subch: u32, mthd: u32, data: &[u32]) {
        assert!(!data.is_empty() && data.len() <= 0x1FFF);
        self.words.push(mthd_hdr_one_inc(subch, mthd, data.len() as u32));
        self.words.extend_from_slice(data);
    }

    pub fn immd(&mut self, subch: u32, mthd: u32, val13: u32) {
        self.words.push(mthd_hdr_immd(subch, mthd, val13));
    }

    pub fn set_object(&mut self, subch: u32, class_id: u32) {
        self.mthd1(subch, 0x0000, class_id);
    }

    pub fn nop(&mut self, count: usize) {
        for _ in 0..count {
            self.words.push(0);
        }
    }
}

/// `NVC56F`/`NVC66F`/`NVC76F` GPFIFO host methods (`clc56f.h`).
pub mod gpfifo {
    use super::*;
    pub const SEM_ADDR_LO: u32 = 0x005c;
    pub const SEM_ADDR_HI: u32 = 0x0060;
    pub const SEM_PAYLOAD_LO: u32 = 0x0064;
    pub const SEM_PAYLOAD_HI: u32 = 0x0068;
    pub const SEM_EXECUTE: u32 = 0x006c;
    pub const WFI: u32 = 0x0078;

    pub const SEM_OP_ACQUIRE: u32 = 0;
    pub const SEM_OP_RELEASE: u32 = 1;
    pub const SEM_OP_ACQ_STRICT_GEQ: u32 = 2;
    pub const SEM_RELEASE_WFI_EN: u32 = 1 << 20;
    pub const SEM_PAYLOAD_SIZE_64BIT: u32 = 1 << 24;

    pub fn semaphore_release_64(pb: &mut PushBuf, subch: u32, va: u64, payload: u64, wfi: bool) {
        assert_eq!(va & 7, 0, "64-bit semaphore VA must be 8B aligned");
        pb.inc(
            subch,
            SEM_ADDR_LO,
            &[
                va as u32,
                (va >> 32) as u32,
                payload as u32,
                (payload >> 32) as u32,
                SEM_OP_RELEASE | SEM_PAYLOAD_SIZE_64BIT | if wfi { SEM_RELEASE_WFI_EN } else { 0 },
            ],
        );
    }

    pub fn semaphore_acquire_geq_64(pb: &mut PushBuf, subch: u32, va: u64, payload: u64) {
        assert_eq!(va & 7, 0, "64-bit semaphore VA must be 8B aligned");
        pb.inc(
            subch,
            SEM_ADDR_LO,
            &[
                va as u32,
                (va >> 32) as u32,
                payload as u32,
                (payload >> 32) as u32,
                SEM_OP_ACQ_STRICT_GEQ | SEM_PAYLOAD_SIZE_64BIT,
            ],
        );
    }
}

/// `NVC6B5`/`NVC7B5`/`NVCAB5` Copy Engine (`clc6b5.h`).
pub mod ce {
    use super::*;
    pub const SET_SEMAPHORE_A: u32 = 0x0240;
    pub const SET_SEMAPHORE_B: u32 = 0x0244;
    pub const SET_SEMAPHORE_PAYLOAD: u32 = 0x0248;
    pub const LAUNCH_DMA: u32 = 0x0300;
    pub const OFFSET_IN_UPPER: u32 = 0x0400;
    pub const OFFSET_IN_LOWER: u32 = 0x0404;
    pub const OFFSET_OUT_UPPER: u32 = 0x0408;
    pub const OFFSET_OUT_LOWER: u32 = 0x040c;
    pub const PITCH_IN: u32 = 0x0410;
    pub const PITCH_OUT: u32 = 0x0414;
    pub const LINE_LENGTH_IN: u32 = 0x0418;
    pub const LINE_COUNT: u32 = 0x041c;
    pub const SET_REMAP_CONST_A: u32 = 0x0700;
    pub const SET_REMAP_CONST_B: u32 = 0x0704;
    pub const SET_REMAP_COMPONENTS: u32 = 0x0708;

    pub const XFER_NONE: u32 = 0;
    pub const XFER_NON_PIPELINED: u32 = 2;
    pub const FLUSH_ENABLE: u32 = 1 << 2;
    pub const SEM_NONE: u32 = 0 << 3;
    pub const SEM_RELEASE_ONE_WORD: u32 = 1 << 3;
    pub const SRC_PITCH: u32 = 1 << 7;
    pub const DST_PITCH: u32 = 1 << 8;
    pub const REMAP_ENABLE: u32 = 1 << 10;

    /// Linear DMA copy (`src_va` -> `dst_va`, `len_bytes`).
    pub fn copy_linear(pb: &mut PushBuf, src_va: u64, dst_va: u64, len_bytes: u32, flush: bool) {
        pb.inc(
            SUBCH_COPY,
            OFFSET_IN_UPPER,
            &[
                (src_va >> 32) as u32,
                src_va as u32,
                (dst_va >> 32) as u32,
                dst_va as u32,
                len_bytes,
                len_bytes,
                len_bytes,
                1,
            ],
        );
        let dma = XFER_NON_PIPELINED | SRC_PITCH | DST_PITCH | if flush { FLUSH_ENABLE } else { 0 };
        pb.mthd1(SUBCH_COPY, LAUNCH_DMA, dma);
    }

    /// 2D strided pitch-linear DMA rectangle copy (`MULTI_LINE_ENABLE`).
    pub fn copy_2d(
        pb: &mut PushBuf,
        src_va: u64,
        src_pitch: u32,
        dst_va: u64,
        dst_pitch: u32,
        row_bytes: u32,
        rows: u32,
        flush: bool,
    ) {
        const MULTI_LINE_ENABLE: u32 = 1 << 9;
        pb.inc(
            SUBCH_COPY,
            OFFSET_IN_UPPER,
            &[
                (src_va >> 32) as u32,
                src_va as u32,
                (dst_va >> 32) as u32,
                dst_va as u32,
                src_pitch,
                dst_pitch,
                row_bytes,
                rows,
            ],
        );
        let dma = XFER_NON_PIPELINED
            | SRC_PITCH
            | DST_PITCH
            | MULTI_LINE_ENABLE
            | if flush { FLUSH_ENABLE } else { 0 };
        pb.mthd1(SUBCH_COPY, LAUNCH_DMA, dma);
    }

    /// 32-bit constant pattern fill via CE REMAP_CONST_A (`len_bytes` must be multiple of 4).
    pub fn fill_u32(pb: &mut PushBuf, dst_va: u64, len_bytes: u32, pattern: u32, flush: bool) {
        assert_eq!(len_bytes & 3, 0, "fill_u32 length must be multiple of 4");
        let count_words = len_bytes / 4;
        pb.mthd1(SUBCH_COPY, SET_REMAP_CONST_A, pattern);
        // DST_X = CONST_A (4), DST_Y/Z/W = NO_WRITE (6), COMPONENT_SIZE = FOUR (3), NUM_DST=1 (0)
        let remap = 4u32 | (6u32 << 4) | (6u32 << 8) | (6u32 << 12) | (3u32 << 16);
        pb.mthd1(SUBCH_COPY, SET_REMAP_COMPONENTS, remap);
        pb.inc(
            SUBCH_COPY,
            OFFSET_OUT_UPPER,
            &[
                (dst_va >> 32) as u32,
                dst_va as u32,
                len_bytes,
                len_bytes,
                count_words,
                1,
            ],
        );
        let dma = XFER_NON_PIPELINED
            | SRC_PITCH
            | DST_PITCH
            | REMAP_ENABLE
            | if flush { FLUSH_ENABLE } else { 0 };
        pb.mthd1(SUBCH_COPY, LAUNCH_DMA, dma);
    }

    /// 2D strided constant-pattern remap fill (`bytes_per_pixel` in {1, 2, 4, 8}).
    pub fn fill_2d(
        pb: &mut PushBuf,
        dst_va: u64,
        dst_pitch: u32,
        width_pixels: u32,
        height_rows: u32,
        bytes_per_pixel: u32,
        const_a: u32,
        const_b: u32,
        flush: bool,
    ) {
        const MULTI_LINE_ENABLE: u32 = 1 << 9;
        let (remap, emit_b, ca) = match bytes_per_pixel {
            1 => (
                4u32 | (6u32 << 4) | (6u32 << 8) | (6u32 << 12) | (0u32 << 16) | (0u32 << 24),
                false,
                const_a & 0xFF,
            ),
            2 => (
                4u32 | (6u32 << 4) | (6u32 << 8) | (6u32 << 12) | (1u32 << 16) | (0u32 << 24),
                false,
                const_a & 0xFFFF,
            ),
            4 => (
                4u32 | (4u32 << 4) | (4u32 << 8) | (4u32 << 12) | (3u32 << 16) | (0u32 << 24),
                false,
                const_a,
            ),
            8 => (
                4u32 | (5u32 << 4) | (6u32 << 8) | (6u32 << 12) | (3u32 << 16) | (1u32 << 24),
                true,
                const_a,
            ),
            _ => panic!("fill_2d unsupported bytes_per_pixel: {bytes_per_pixel}"),
        };
        if emit_b {
            pb.inc(SUBCH_COPY, SET_REMAP_CONST_A, &[ca, const_b]);
        } else {
            pb.mthd1(SUBCH_COPY, SET_REMAP_CONST_A, ca);
        }
        pb.mthd1(SUBCH_COPY, SET_REMAP_COMPONENTS, remap);
        pb.inc(
            SUBCH_COPY,
            OFFSET_OUT_UPPER,
            &[
                (dst_va >> 32) as u32,
                dst_va as u32,
                dst_pitch,
                dst_pitch,
                width_pixels,
                height_rows,
            ],
        );
        let dma = XFER_NON_PIPELINED
            | SRC_PITCH
            | DST_PITCH
            | if height_rows > 1 { MULTI_LINE_ENABLE } else { 0 }
            | REMAP_ENABLE
            | if flush { FLUSH_ENABLE } else { 0 };
        pb.mthd1(SUBCH_COPY, LAUNCH_DMA, dma);
    }

    /// Release a 32-bit CE semaphore payload with FLUSH_ENABLE (call twice for 64-bit fence).
    pub fn semaphore_release_32(pb: &mut PushBuf, sem_va: u64, value: u32) {
        pb.inc(
            SUBCH_COPY,
            SET_SEMAPHORE_A,
            &[(sem_va >> 32) as u32, sem_va as u32, value],
        );
        pb.mthd1(SUBCH_COPY, LAUNCH_DMA, XFER_NONE | FLUSH_ENABLE | SEM_RELEASE_ONE_WORD);
    }

    /// Release a 64-bit fence value across two consecutive 32-bit flushed CE releases.
    pub fn semaphore_release_64(pb: &mut PushBuf, sem_va: u64, value: u64) {
        assert_eq!(sem_va & 7, 0);
        semaphore_release_32(pb, sem_va + 4, (value >> 32) as u32);
        semaphore_release_32(pb, sem_va, value as u32);
    }
}

/// `NVC6C0`/`NVC7C0` Compute Engine & QMD v03.00 (`clc6c0.h`, `clc6c0qmd.h`).
pub mod compute {
    use super::*;
    pub const WAIT_FOR_IDLE: u32 = 0x0110;
    pub const SET_CWD_REF_COUNTER: u32 = 0x0248;
    pub const SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02a0;
    pub const SEND_PCAS_A: u32 = 0x02b4;
    pub const SEND_SIGNALING_PCAS_B: u32 = 0x02bc;
    pub const SEND_SIGNALING_PCAS2_B: u32 = 0x02c0;
    pub const SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u32 = 0x02e4;
    pub const SET_SPA_VERSION: u32 = 0x0310;
    pub const SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
    pub const SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07b0;
    pub const INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;
    // Ampere NVC7C0 (`clc7c0.h`) report semaphore block (`0x0158..0x0168`).
    pub const SET_REPORT_SEMAPHORE_PAYLOAD_LOWER: u32 = 0x0158;
    pub const SET_REPORT_SEMAPHORE_PAYLOAD_UPPER: u32 = 0x015c;
    pub const SET_REPORT_SEMAPHORE_ADDRESS_LOWER: u32 = 0x0160;
    pub const SET_REPORT_SEMAPHORE_ADDRESS_UPPER: u32 = 0x0164;
    pub const REPORT_SEMAPHORE_EXECUTE: u32 = 0x0168;

    pub const PCAS2_INVALIDATE_COPY_SCHEDULE: u32 = 3;

    #[inline]
    fn set_bits(words: &mut [u32], lo: usize, hi: usize, val: u32) {
        let mut bit = lo;
        let mut rem = val;
        while bit <= hi {
            let w = bit / 32;
            let b = bit % 32;
            let take = (hi - bit + 1).min(32 - b);
            let mask = if take == 32 { u32::MAX } else { (1u32 << take) - 1 };
            words[w] = (words[w] & !(mask << b)) | ((rem & mask) << b);
            rem = if take == 32 { 0 } else { rem >> take };
            bit += take;
        }
    }

    #[inline]
    pub fn get_bits(words: &[u32], lo: usize, hi: usize) -> u32 {
        let mut bit = lo;
        let mut out = 0u32;
        let mut shift = 0usize;
        while bit <= hi {
            let w = bit / 32;
            let b = bit % 32;
            let take = (hi - bit + 1).min(32 - b);
            let mask = if take == 32 { u32::MAX } else { (1u32 << take) - 1 };
            out |= ((words[w] >> b) & mask) << shift;
            shift += take;
            bit += take;
        }
        out
    }

    /// Patch a QMD v03.00 template (64 dwords = 256 bytes, `clc6c0qmd.h`) for live launch.
    pub fn qmd3_patch_launch(
        qmd: &mut [u32; 64],
        prog_va: u64,
        grid: [u32; 3],
        cb0_va: u64,
        cb0_size_bytes: u32,
        release_sem_va: Option<(u64, u64)>,
    ) {
        assert_eq!(cb0_size_bytes & 0xF, 0, "QMD cbuf size must be 16B aligned");
        set_bits(qmd, 1536, 1567, prog_va as u32);
        set_bits(qmd, 1568, 1584, (prog_va >> 32) as u32);

        set_bits(qmd, 384, 415, grid[0]);
        set_bits(qmd, 416, 431, grid[1]);
        set_bits(qmd, 448, 463, grid[2]);

        set_bits(qmd, 640, 640, 1); // CONSTANT_BUFFER_VALID(0)
        set_bits(qmd, 1024, 1055, cb0_va as u32);
        set_bits(qmd, 1056, 1072, (cb0_va >> 32) as u32);
        set_bits(qmd, 1075, 1087, cb0_size_bytes >> 4);

        if let Some((sem_va, sem_val)) = release_sem_va {
            assert_eq!(sem_va & 7, 0);
            set_bits(qmd, 768, 799, sem_va as u32);
            set_bits(qmd, 800, 807, (sem_va >> 32) as u32);
            set_bits(qmd, 819, 819, 1); // FE_SYSMEMBAR
            set_bits(qmd, 823, 823, 1); // RELEASE0_ENABLE
            set_bits(qmd, 829, 829, 1); // PAYLOAD64B
            set_bits(qmd, 830, 831, 2); // STRUCTURE_SIZE = TWO_WORDS
            set_bits(qmd, 832, 863, sem_val as u32);
            set_bits(qmd, 864, 895, (sem_val >> 32) as u32);
        }
    }

    pub fn init_compute(pb: &mut PushBuf, _spa_major: u32, _spa_minor: u32, _max_sm_count: u32) {
        // Match Mesa NAK hw_runner.rs exactly for Volta+/Ampere NVC7C0.
        pb.inc(SUBCH_COMPUTE, SET_SHADER_SHARED_MEMORY_WINDOW_A, &[0, 0xFE00_0000]);
        pb.inc(SUBCH_COMPUTE, SET_SHADER_LOCAL_MEMORY_WINDOW_A, &[0, 0xFF00_0000]);
        pb.immd(SUBCH_COMPUTE, 0x0298, 0); // INVALIDATE_SKED_CACHES
    }

    pub fn set_shader_local_memory(pb: &mut PushBuf, slm_va: u64, slm_bytes_per_tpc: u64) {
        pb.inc(SUBCH_COMPUTE, SET_SHADER_LOCAL_MEMORY_A, &[(slm_va >> 32) as u32, slm_va as u32]);
        pb.inc(
            SUBCH_COMPUTE,
            SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
            &[(slm_bytes_per_tpc >> 32) as u32, slm_bytes_per_tpc as u32, 0xff],
        );
    }

    pub fn dispatch_qmd(pb: &mut PushBuf, qmd_va: u64) {
        assert_eq!(qmd_va & 0xFF, 0, "QMD address must be 256B aligned");
        pb.mthd1(SUBCH_COMPUTE, INVALIDATE_SHADER_CACHES_NO_WFI, (1 << 0) | (1 << 4) | (1 << 12));
        pb.mthd1(SUBCH_COMPUTE, SEND_PCAS_A, (qmd_va >> 8) as u32);
        pb.immd(SUBCH_COMPUTE, SEND_SIGNALING_PCAS2_B, PCAS2_INVALIDATE_COPY_SCHEDULE);
        pb.mthd1(SUBCH_COMPUTE, WAIT_FOR_IDLE, 0);
    }

    pub fn semaphore_release_32(pb: &mut PushBuf, sem_va: u64, value: u32) {
        // NVC7C0_REPORT_SEMAPHORE_EXECUTE: OPERATION=RELEASE(0), AWAKEN=0 (asserting AWAKEN
        // raises GR_INTR=0x2 and stalls GR0 FE on GA10B), STRUCTURE_SIZE=ONE_WORD(1<<3).
        pb.inc(
            SUBCH_COMPUTE,
            SET_REPORT_SEMAPHORE_PAYLOAD_LOWER,
            &[value, 0, sem_va as u32, (sem_va >> 32) as u32, 1 << 3],
        );
    }
}

/// `NVC697`/`NVC797` 3D Engine (`clc697.h`).
pub mod g3d {
    use super::*;
    pub const SET_SPA_VERSION: u32 = 0x0310;
    pub const SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
    pub const SET_COLOR_TARGET_A_BASE: u32 = 0x0800;
    pub const SET_VIEWPORT_SCALE_X_BASE: u32 = 0x0a00;
    pub const SET_VIEWPORT_CLIP_H_BASE: u32 = 0x0c00;
    pub const SET_VERTEX_ARRAY_START: u32 = 0x0d74;
    pub const SET_COLOR_CLEAR_VALUE_BASE: u32 = 0x0d80;
    pub const INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x0da4;
    pub const SET_SCISSOR_ENABLE_BASE: u32 = 0x0e00;
    pub const SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0ff4;
    pub const SET_SURFACE_CLIP_VERTICAL: u32 = 0x0ff8;
    pub const SET_VERTEX_ATTRIBUTE_A_BASE: u32 = 0x1160;
    pub const SET_CT_SELECT: u32 = 0x121c;
    pub const SET_DEPTH_TEST: u32 = 0x12cc;
    pub const SET_ALPHA_TEST: u32 = 0x12ec;
    pub const SET_STENCIL_TEST: u32 = 0x1380;
    pub const SET_SHADER_EXCEPTIONS: u32 = 0x1528;
    pub const SET_ANTI_ALIAS_ENABLE: u32 = 0x1534;
    pub const SET_ZT_SELECT: u32 = 0x1538;
    pub const END: u32 = 0x1614;
    pub const BEGIN: u32 = 0x1618;
    pub const SET_VIEWPORT_SCALE_OFFSET: u32 = 0x192c;
    pub const SET_VIEWPORT_CLIP_CONTROL: u32 = 0x193c;
    pub const CLEAR_SURFACE: u32 = 0x19d0;
    pub const SET_CT_WRITE_BASE: u32 = 0x1a00;
    // Ampere NVC797 (`clc797.h`) report semaphore block (`0x0158..0x0168`).
    pub const SET_REPORT_SEMAPHORE_PAYLOAD_LOWER: u32 = 0x0158;
    pub const SET_REPORT_SEMAPHORE_PAYLOAD_UPPER: u32 = 0x015c;
    pub const SET_REPORT_SEMAPHORE_ADDRESS_LOWER: u32 = 0x0160;
    pub const SET_REPORT_SEMAPHORE_ADDRESS_UPPER: u32 = 0x0164;
    pub const REPORT_SEMAPHORE_EXECUTE: u32 = 0x0168;
    pub const SET_VERTEX_STREAM_A_FORMAT_BASE: u32 = 0x1c00;
    pub const SET_PIPELINE_SHADER_BASE: u32 = 0x2000;
    pub const SET_CONSTANT_BUFFER_SELECTOR_A: u32 = 0x2380;
    pub const BIND_GROUP_CONSTANT_BUFFER_BASE: u32 = 0x2410;

    pub const FMT_BGRA8_UNORM: u32 = 0xCF; // NVC697_SET_COLOR_TARGET_FORMAT_V_A8R8G8B8
    pub const FMT_RGBA8_UNORM: u32 = 0xD5; // NVC697_SET_COLOR_TARGET_FORMAT_V_A8B8G8R8
    pub const FMT_RGBA16F: u32 = 0xCA; // NVC697_SET_COLOR_TARGET_FORMAT_V_RF16_GF16_BF16_AF16

    pub const SHADER_SLOT_VS: u32 = 1; // VERTEX_B
    pub const SHADER_SLOT_FS: u32 = 5; // PIXEL
    pub const BIND_GROUP_VS: u32 = 0;
    pub const BIND_GROUP_FS: u32 = 4;

    pub const BEGIN_OP_TRIANGLES: u32 = 4;
    pub const DRAW_VERTEX_ARRAY_BEGIN_END_A: u32 = 0x0270;
    pub const SET_INSTANCE_COUNT: u32 = 0x0220;

    pub fn set_color_target_pitch(
        pb: &mut PushBuf,
        rt_idx: u32,
        va: u64,
        pitch_bytes: u32,
        height: u32,
        hw_fmt: u32,
    ) {
        set_color_target_pitch_wh(pb, rt_idx, va, pitch_bytes, pitch_bytes / 4, height, hw_fmt);
    }

    pub fn set_color_target_pitch_wh(
        pb: &mut PushBuf,
        rt_idx: u32,
        va: u64,
        pitch_bytes: u32,
        width: u32,
        height: u32,
        hw_fmt: u32,
    ) {
        let base = SET_COLOR_TARGET_A_BASE + rt_idx * 64;
        pb.inc(
            SUBCH_3D,
            base,
            &[
                (va >> 32) as u32,
                va as u32,
                pitch_bytes,
                height,
                hw_fmt,
                1 << 12, // MEMORY_LAYOUT_PITCH
                1,       // THIRD_DIMENSION
                0,       // ARRAY_PITCH
                0,       // SET_COLOR_TARGET_LAYER (0x0820)
            ],
        );
        pb.mthd1(SUBCH_3D, 0x19e0 + rt_idx * 4, 0); // SET_COLOR_COMPRESSION = ENABLE_FALSE
        pb.mthd1(SUBCH_3D, SET_CT_SELECT, 1 | (rt_idx << 4));
        pb.mthd1(SUBCH_3D, SET_CT_WRITE_BASE + rt_idx * 4, 1 | (1 << 4) | (1 << 8) | (1 << 12));
        pb.mthd1(SUBCH_3D, SET_ZT_SELECT, 0);
        pb.mthd1(SUBCH_3D, SET_SURFACE_CLIP_HORIZONTAL, width << 16);
        pb.mthd1(SUBCH_3D, SET_SURFACE_CLIP_VERTICAL, height << 16);
    }

    pub fn set_viewport_full(pb: &mut PushBuf, width: u32, height: u32) {
        let hw = (width as f32) * 0.5;
        let hh = (height as f32) * 0.5;
        pb.mthd1(SUBCH_3D, SET_VIEWPORT_SCALE_OFFSET, 1);
        pb.inc(
            SUBCH_3D,
            SET_VIEWPORT_SCALE_X_BASE,
            &[
                hw.to_bits(),
                hh.to_bits(),
                0.5f32.to_bits(),
                hw.to_bits(),
                hh.to_bits(),
                0.5f32.to_bits(),
            ],
        );
        pb.inc(
            SUBCH_3D,
            SET_VIEWPORT_CLIP_H_BASE,
            &[
                width << 16,
                height << 16,
                0.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
        );
        pb.mthd1(SUBCH_3D, SET_VIEWPORT_CLIP_CONTROL, 1 | (2 << 16));
        pb.inc(SUBCH_3D, SET_SCISSOR_ENABLE_BASE, &[1, width << 16, height << 16]);
    }

    pub fn init_minimal_state(pb: &mut PushBuf, spa_major: u32, spa_minor: u32) {
        pb.mthd1(SUBCH_3D, SET_SPA_VERSION, (spa_major << 8) | spa_minor);
        // Never emit SW/firmware method 0x1528 (SET_SHADER_EXCEPTIONS): GA10B raises GR_INTR=0x10 and halts FE.
        pb.mthd1(SUBCH_3D, 0x0360, 0x2016_4010); // SET_SUBTILING_PERF_KNOB_A
        pb.mthd1(SUBCH_3D, 0x0364, 0x20); // SET_SUBTILING_PERF_KNOB_B
        pb.mthd1(SUBCH_3D, 0x0754, 0x1); // SET_HYBRID_ANTI_ALIAS_CONTROL = PASSES=1, CENTROID=PER_FRAGMENT
        pb.mthd1(SUBCH_3D, 0x15d0, 0); // SET_ANTI_ALIAS = SAMPLES_MODE_1X1
        pb.mthd1(SUBCH_3D, 0x153c, 0); // SET_ANTI_ALIAS_ALPHA_CONTROL = DISABLE
        pb.mthd1(SUBCH_3D, SET_ANTI_ALIAS_ENABLE, 1);
        pb.mthd1(SUBCH_3D, 0x1590, 0x3f); // SET_ACTIVE_ZCULL_REGION = 0x3f
        pb.mthd1(SUBCH_3D, 0x194c, 0); // SET_WINDOW_CLIP_ENABLE = FALSE
        pb.mthd1(SUBCH_3D, 0x1944, 0); // SET_RENDER_ENABLE_OVERRIDE = USE_RENDER_ENABLE
        pb.mthd1(SUBCH_3D, 0x1138, 1); // SET_POST_PS_INITIAL_COVERAGE = TRUE
        pb.mthd1(SUBCH_3D, 0x11f0, 0); // SET_OFFSET_RENDER_TARGET_INDEX = FALSE
        pb.mthd1(SUBCH_3D, 0x0300, 0x3); // SET_PS_OUTPUT_SAMPLE_MASK_USAGE = ENABLE | QUALIFY_BY_AA
        pb.inc(
            SUBCH_3D,
            0x0280, // SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(0..12)
            &[
                0xa23eb139, 0xfb72ea61, 0xd950c843, 0x88fac4e5, 0x1ab3e1b6, 0xa98fedc2,
                0x2107654b, 0xe0539773, 0x698badcf, 0x71032547, 0xdef05397, 0x56789abc,
                0x00001234,
            ],
        );
        pb.mthd1(SUBCH_3D, 0x02cc, 0x2); // SET_VARIABLE_PIXEL_RATE_SHADING_TABLE_SELECT = FROM_CONSTANT
        pb.mthd1(SUBCH_3D, 0x1450, 0x8 | (96 << 16)); // SET_PS_WARP_WATERMARKS
        pb.mthd1(SUBCH_3D, 0x1454, 0x80 | (0x1000 << 16)); // SET_PS_REGISTER_WATERMARKS
        pb.mthd1(SUBCH_3D, 0x0f90, 1); // SET_SINGLE_CT_WRITE_CONTROL = TRUE
        pb.mthd1(SUBCH_3D, 0x135c, 0); // SET_SINGLE_ROP_CONTROL = FALSE
        pb.mthd1(SUBCH_3D, 0x12d4, 0x1d01); // SET_SHADE_MODE = OGL_SMOOTH
        pb.mthd1(SUBCH_3D, 0x13a8, 0); // SET_PS_SATURATE = FALSE
        pb.mthd1(SUBCH_3D, 0x2600, 1); // SET_COLOR_CLAMP = TRUE
        pb.mthd1(SUBCH_3D, 0x15cc, 0); // SET_RT_LAYER = 0
        pb.mthd1(SUBCH_3D, 0x0210, 0); // SET_API_MANDATED_EARLY_Z = FALSE
        pb.mthd1(SUBCH_3D, 0x0f1c, 0); // SET_POST_Z_PS_IMASK = FALSE
        pb.mthd1(SUBCH_3D, 0x196c, 0); // SET_ZCULL_BOUNDS = FALSE
        pb.mthd1(SUBCH_3D, 0x1510, 0); // SET_USER_CLIP_ENABLE = 0
        pb.mthd1(SUBCH_3D, 0x1518, 1.0f32.to_bits()); // SET_POINT_SIZE = 1.0
        pb.mthd1(SUBCH_3D, 0x1910, 1); // SET_ATTRIBUTE_POINT_SIZE = ENABLE_TRUE
        pb.mthd1(SUBCH_3D, 0x1520, 1); // SET_POINT_SPRITE = ENABLE_TRUE
        pb.mthd1(SUBCH_3D, 0x1604, 1 << 2); // SET_POINT_SPRITE_SELECT = RMODE_ZERO | ORIGIN_TOP
        pb.mthd1(SUBCH_3D, 0x037c, 1); // SET_RASTER_ENABLE = TRUE
        pb.mthd1(SUBCH_3D, 0x1918, 0); // OGL_SET_CULL = DISABLE
        pb.mthd1(SUBCH_3D, 0x0fac, 1); // SET_CT_MRT_ENABLE = TRUE
        pb.mthd1(SUBCH_3D, 0x13ac, 0); // SET_WINDOW_ORIGIN = UPPER_LEFT
        pb.inc(SUBCH_3D, 0x0df8, &[0, 0]); // SET_WINDOW_OFFSET_X/Y = 0
        pb.mthd1(SUBCH_3D, 0x15e4, 1); // SET_EDGE_FLAG = TRUE
        pb.mthd1(SUBCH_3D, 0x12e4, 0); // SET_BLEND_STATE_PER_TARGET = FALSE
        pb.mthd1(SUBCH_3D, 0x1360, 0); // SET_BLEND_ENABLE(0) = FALSE
        pb.mthd1(SUBCH_3D, 0x19c4, 0); // SET_LOGIC_OP = FALSE
        pb.mthd1(SUBCH_3D, 0x1924, 0); // SET_VIEWPORT_PIXEL = HALF_INTEGERS
        pb.mthd1(SUBCH_3D, SET_DEPTH_TEST, 0);
        pb.mthd1(SUBCH_3D, SET_ALPHA_TEST, 0);
        pb.mthd1(SUBCH_3D, SET_STENCIL_TEST, 0);
        for slot in [0u32, 2, 3, 4] {
            pb.mthd1(SUBCH_3D, SET_PIPELINE_SHADER_BASE + slot * 64, slot << 4);
        }
        // Reset inactive vertex attributes (SOURCE_INACTIVE | R32_G32_B32_A32 | NUM_FLOAT) and all 32 streams.
        for attr in 0u32..16u32 {
            pb.mthd1(SUBCH_3D, SET_VERTEX_ATTRIBUTE_A_BASE + attr * 4, 0x3820_0040);
        }
        for stream in 0u32..32u32 {
            pb.mthd1(SUBCH_3D, SET_VERTEX_STREAM_A_FORMAT_BASE + stream * 16, 0);
        }
        pb.mthd1(SUBCH_3D, 0x1644, 0); // SET_DA_PRIMITIVE_RESTART = FALSE
        pb.mthd1(SUBCH_3D, 0x1118, 0); // SET_VERTEX_ID_BASE = 0
        pb.mthd1(SUBCH_3D, 0x1434, 0); // SET_GLOBAL_BASE_VERTEX_INDEX = 0
        pb.mthd1(SUBCH_3D, 0x133c, 1); // SET_BLEND_SEPARATE_FOR_ALPHA = TRUE
        pb.mthd1(SUBCH_3D, 0x077c, 0xFF00_0000); // SET_SHADER_LOCAL_MEMORY_WINDOW
        pb.mthd1(SUBCH_3D, 0x030c, 0); // SET_RENDER_ENABLE_CONTROL = FALSE
        pb.mthd1(SUBCH_3D, 0x1558, 1); // SET_RENDER_ENABLE_C = MODE_TRUE
        pb.mthd1(SUBCH_3D, 0x114c, 0); // SET_MESH_CONTROL = FALSE
        pb.mthd1(SUBCH_3D, 0x1948, 0); // SET_PRIMITIVE_TOPOLOGY_CONTROL = USE_TOPOLOGY_IN_BEGIN_METHODS
        pb.inc(SUBCH_3D, 0x19e0, &[0; 8]); // SET_COLOR_COMPRESSION(0..7) = ENABLE_FALSE
        pb.mthd1(SUBCH_3D, 0x19cc, 0); // SET_Z_COMPRESSION = ENABLE_FALSE
        for rt in 1u32..8u32 {
            pb.mthd1(SUBCH_3D, SET_COLOR_TARGET_A_BASE + rt * 64 + 0x10, 0); // DISABLED
        }
        // SET_L2_CACHE_CONTROL_FOR_ROP_* = POLICY_EVICT_NORMAL (1 << 4 = 0x10)
        pb.mthd1(SUBCH_3D, 0x0218, 0x10);
        pb.mthd1(SUBCH_3D, 0x10fc, 0x10);
        pb.mthd1(SUBCH_3D, 0x1290, 0x10);
        pb.mthd1(SUBCH_3D, 0x12d8, 0x10);
        pb.mthd1(SUBCH_3D, 0x12dc, 0x10);
        pb.mthd1(SUBCH_3D, 0x164c, 1 << 12); // SET_DA_OUTPUT = VERTEX_ID_USES_ARRAY_START_TRUE
        pb.mthd1(SUBCH_3D, 0x1438, 0); // SET_GLOBAL_BASE_INSTANCE_INDEX = 0
        for i in 0u32..16u32 {
            pb.mthd1(SUBCH_3D, 0x2a00 + i * 16, 0); // SET_VARIABLE_PIXEL_RATE_SHADING_CONTROL(i) = FALSE
        }
        pb.mthd1(SUBCH_3D, INVALIDATE_SHADER_CACHES_NO_WFI, (1 << 0) | (1 << 4) | (1 << 12));
    }

    pub fn set_shader_local_memory(pb: &mut PushBuf, slm_va: u64, slm_total_bytes: u64, slm_bytes_per_warp: u32) {
        pb.inc(
            SUBCH_3D,
            SET_SHADER_LOCAL_MEMORY_A,
            &[
                (slm_va >> 32) as u32,
                slm_va as u32,
                (slm_total_bytes >> 32) as u32,
                slm_total_bytes as u32,
                slm_bytes_per_warp,
            ],
        );
    }

    pub fn set_vertex_stream_substitute(pb: &mut PushBuf, zero_va: u64) {
        pb.inc(SUBCH_3D, 0x0f84, &[(zero_va >> 32) as u32, zero_va as u32]);
    }

    pub fn set_vertex_stream_size(pb: &mut PushBuf, stream: u32, size_bytes: u64) {
        let base = 0x0600 + stream * 8; // NVC797_SET_VERTEX_STREAM_SIZE_A/B
        pb.inc(SUBCH_3D, base, &[(size_bytes >> 32) as u32, size_bytes as u32]);
    }

    pub fn clear_color_target(pb: &mut PushBuf, rgba: [f32; 4]) {
        pb.inc(
            SUBCH_3D,
            SET_COLOR_CLEAR_VALUE_BASE,
            &[
                rgba[0].to_bits(),
                rgba[1].to_bits(),
                rgba[2].to_bits(),
                rgba[3].to_bits(),
            ],
        );
        // R|G|B|A enable bits = 2..5
        pb.mthd1(SUBCH_3D, CLEAR_SURFACE, (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5));
    }

    pub fn clear_color_target_rect(pb: &mut PushBuf, width: u32, height: u32, rgba: [f32; 4]) {
        pb.mthd1(SUBCH_3D, 0x194c, 0); // SET_WINDOW_CLIP_ENABLE = FALSE
        pb.mthd1(SUBCH_3D, 0x1944, 1); // SET_RENDER_ENABLE_OVERRIDE = MODE_ALWAYS_RENDER
        pb.mthd1(SUBCH_3D, 0x10f8, 1 << 4); // SET_CLEAR_SURFACE_CONTROL = USE_CLEAR_RECT_TRUE
        pb.inc(SUBCH_3D, 0x0d6c, &[width << 16, height << 16]); // SET_CLEAR_RECT_HORIZONTAL/VERTICAL
        clear_color_target(pb, rgba);
        pb.mthd1(SUBCH_3D, 0x1944, 0); // SET_RENDER_ENABLE_OVERRIDE = MODE_USE_RENDER_ENABLE
    }

    pub fn bind_pipeline_shader(pb: &mut PushBuf, slot: u32, sph_plus_sass_va: u64, num_gprs: u32) {
        bind_pipeline_shader_with_size(pb, slot, sph_plus_sass_va, num_gprs, 256);
    }

    pub fn bind_pipeline_shader_with_size(
        pb: &mut PushBuf,
        slot: u32,
        sph_plus_sass_va: u64,
        num_gprs: u32,
        code_bytes: u32,
    ) {
        let base = SET_PIPELINE_SHADER_BASE + slot * 64;
        pb.mthd1(SUBCH_3D, base, 1 | (slot << 4));
        pb.mthd1(SUBCH_3D, base + 0x0c, num_gprs & 0x1FF);
        let group = if slot == SHADER_SLOT_FS { BIND_GROUP_FS } else { BIND_GROUP_VS };
        pb.mthd1(SUBCH_3D, base + 0x10, group); // SET_PIPELINE_BINDING
        pb.inc(SUBCH_3D, base + 0x14, &[(sph_plus_sass_va >> 32) as u32, sph_plus_sass_va as u32]);
        let blocks = ((code_bytes.max(256) + 255) / 256).min(127);
        pb.mthd1(SUBCH_3D, base + 0x1c, blocks); // SET_PIPELINE_PROGRAM_PREFETCH
    }

    pub fn bind_cbuf(pb: &mut PushBuf, group: u32, cbuf_idx: u32, va: u64, size_bytes: u32) {
        pb.inc(
            SUBCH_3D,
            SET_CONSTANT_BUFFER_SELECTOR_A,
            &[size_bytes, (va >> 32) as u32, va as u32],
        );
        pb.mthd1(
            SUBCH_3D,
            BIND_GROUP_CONSTANT_BUFFER_BASE + group * 32,
            1 | ((cbuf_idx & 0x1F) << 4),
        );
    }

    pub fn bind_vertex_stream_vec4(pb: &mut PushBuf, stream: u32, va: u64, stride_bytes: u32) {
        bind_vertex_stream(pb, stream, va, stride_bytes, 0);
    }

    pub fn bind_vertex_stream(
        pb: &mut PushBuf,
        stream: u32,
        va: u64,
        stride_bytes: u32,
        divisor: u32,
    ) {
        let base = SET_VERTEX_STREAM_A_FORMAT_BASE + stream * 16;
        pb.inc(
            SUBCH_3D,
            base,
            &[
                (stride_bytes & 0xFFF) | (1 << 12),
                (va >> 32) as u32,
                va as u32,
                divisor,
            ],
        );
    }

    pub fn set_vertex_attrib(pb: &mut PushBuf, attr_idx: u32, packed_format: u32) {
        pb.mthd1(SUBCH_3D, SET_VERTEX_ATTRIBUTE_A_BASE + attr_idx * 4, packed_format);
    }

    pub fn set_vertex_attrib_f32x4(pb: &mut PushBuf, attr_idx: u32, stream: u32, offset_bytes: u32) {
        // R32_G32_B32_A32 = 1, NUM_FLOAT = 7
        let val = (stream & 0x1F) | ((offset_bytes & 0x3FFF) << 7) | (1u32 << 21) | (7u32 << 27);
        set_vertex_attrib(pb, attr_idx, val);
    }

    pub fn draw_arrays_instanced(
        pb: &mut PushBuf,
        topology: u32,
        first_vertex: u32,
        vertex_count: u32,
        instance_count: u32,
        base_instance: u32,
    ) {
        pb.mthd1(SUBCH_3D, 0x1434, 0); // SET_GLOBAL_BASE_VERTEX_INDEX = 0
        pb.mthd1(SUBCH_3D, 0x1118, 0); // SET_VERTEX_ID_BASE = 0 (SET_DA_OUTPUT adds first_vertex)
        pb.mthd1(SUBCH_3D, 0x1438, base_instance); // SET_GLOBAL_BASE_INSTANCE_INDEX
        pb.mthd1(SUBCH_3D, SET_INSTANCE_COUNT, instance_count.max(1));
        pb.mthd1(SUBCH_3D, BEGIN, (topology & 0xFFFF) | (1u32 << 31)); // INSTANCE_ITERATE_ENABLE_TRUE
        pb.inc(SUBCH_3D, SET_VERTEX_ARRAY_START, &[first_vertex, vertex_count]);
        pb.mthd1(SUBCH_3D, END, 0);
    }

    pub fn draw_arrays(pb: &mut PushBuf, topology: u32, first_vertex: u32, vertex_count: u32) {
        draw_arrays_instanced(pb, topology, first_vertex, vertex_count, 1, 0);
    }

    pub fn set_scissor(pb: &mut PushBuf, x: u32, y: u32, width: u32, height: u32) {
        let x2 = x.saturating_add(width);
        let y2 = y.saturating_add(height);
        pb.inc(
            SUBCH_3D,
            SET_SCISSOR_ENABLE_BASE,
            &[1, x | (x2 << 16), y | (y2 << 16)],
        );
    }

    pub fn set_viewport(pb: &mut PushBuf, x: f32, y: f32, width: f32, height: f32, znear: f32, zfar: f32) {
        let hw = width * 0.5;
        let hh = height * 0.5;
        let dz = zfar - znear;
        let ox = x + hw;
        let oy = y + hh;
        let oz = znear;
        pb.mthd1(SUBCH_3D, SET_VIEWPORT_SCALE_OFFSET, 1);
        pb.inc(
            SUBCH_3D,
            SET_VIEWPORT_SCALE_X_BASE,
            &[
                hw.to_bits(),
                (-hh).to_bits(), // Metal NDC Y-up -> UPPER_LEFT window origin
                dz.to_bits(),
                ox.to_bits(),
                oy.to_bits(),
                oz.to_bits(),
            ],
        );
        let cx0 = x.max(0.0) as u32;
        let cx1 = (x + width).max(0.0).ceil() as u32;
        let cy0 = y.max(0.0) as u32;
        let cy1 = (y + height).max(0.0).ceil() as u32;
        let cw = cx1.saturating_sub(cx0);
        let ch = cy1.saturating_sub(cy0);
        pb.inc(
            SUBCH_3D,
            SET_VIEWPORT_CLIP_H_BASE,
            &[(cx0 & 0xFFFF) | (cw << 16), (cy0 & 0xFFFF) | (ch << 16), znear.to_bits(), zfar.to_bits()],
        );
        // MIN_Z_ZERO_MAX_Z_ONE_TRUE (1) | PIXEL_MIN_Z_CLAMP (1<<3) | PIXEL_MAX_Z_CLAMP (1<<4)
        pb.mthd1(SUBCH_3D, SET_VIEWPORT_CLIP_CONTROL, 1 | (1 << 3) | (1 << 4));
    }

    pub fn set_blend_enabled(pb: &mut PushBuf, rt_idx: u32, enabled: bool) {
        pb.mthd1(SUBCH_3D, 0x1360 + rt_idx * 4, if enabled { 1 } else { 0 });
    }

    pub fn set_blend_equations(
        pb: &mut PushBuf,
        color_op: u32,
        src_rgb: u32,
        dst_rgb: u32,
        alpha_op: u32,
        src_a: u32,
        dst_a: u32,
    ) {
        pb.mthd1(SUBCH_3D, 0x12e4, 0); // SET_BLEND_STATE_PER_TARGET = FALSE
        pb.mthd1(SUBCH_3D, 0x133c, 1); // SET_BLEND_SEPARATE_FOR_ALPHA = TRUE
        pb.inc(
            SUBCH_3D,
            0x1340, // SET_BLEND_COLOR_OP .. SET_BLEND_ALPHA_SOURCE_COEFF (skip 0x1354 SET_GLOBAL_COLOR_KEY)
            &[color_op, src_rgb, dst_rgb, alpha_op, src_a],
        );
        pb.mthd1(SUBCH_3D, 0x1358, dst_a); // SET_BLEND_ALPHA_DEST_COEFF
    }

    pub fn set_color_write_mask(pb: &mut PushBuf, rt_idx: u32, mask: u32) {
        let r = if (mask & 0x1) != 0 { 1 } else { 0 };
        let g = if (mask & 0x2) != 0 { 1 << 4 } else { 0 };
        let b = if (mask & 0x4) != 0 { 1 << 8 } else { 0 };
        let a = if (mask & 0x8) != 0 { 1 << 12 } else { 0 };
        pb.mthd1(SUBCH_3D, SET_CT_WRITE_BASE + rt_idx * 4, r | g | b | a);
    }

    pub fn draw_indexed_instanced(
        pb: &mut PushBuf,
        topology: u32,
        ib_va: u64,
        ib_size_bytes: u32,
        index_format: u32, // 1 = U16, 2 = U32
        first_index: u32,
        index_count: u32,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        // Turing+/Ampere NVC797 indexed draw (`clc797.h`): SET_INDEX_BUFFER_A/B (0x17c8),
        // SET_INDEX_BUFFER_SIZE_A/B (0x0238), SET_INDEX_BUFFER_E (0x17d8),
        // SET_INDEX_BUFFER_F (0x17dc) + DRAW_INDEX_BUFFER (0x17e0).
        let bv = base_vertex as u32;
        pb.mthd1(SUBCH_3D, 0x1434, bv); // SET_GLOBAL_BASE_VERTEX_INDEX
        pb.mthd1(SUBCH_3D, 0x1118, bv); // SET_VERTEX_ID_BASE
        pb.mthd1(SUBCH_3D, 0x1438, base_instance); // SET_GLOBAL_BASE_INSTANCE_INDEX
        pb.inc(SUBCH_3D, 0x17c8, &[(ib_va >> 32) as u32, ib_va as u32]);
        pb.inc(SUBCH_3D, 0x0238, &[0, ib_size_bytes]);
        pb.mthd1(SUBCH_3D, 0x17d8, index_format);
        pb.mthd1(SUBCH_3D, SET_INSTANCE_COUNT, instance_count.max(1));
        pb.mthd1(SUBCH_3D, BEGIN, (topology & 0xFFFF) | (1u32 << 31)); // INSTANCE_ITERATE_ENABLE_TRUE
        pb.inc(SUBCH_3D, 0x17dc, &[first_index, index_count]);
        pb.mthd1(SUBCH_3D, END, 0);
    }

    pub fn draw_indexed(
        pb: &mut PushBuf,
        topology: u32,
        ib_va: u64,
        ib_size_bytes: u32,
        index_format: u32, // 1 = U16, 2 = U32
        index_count: u32,
    ) {
        draw_indexed_instanced(pb, topology, ib_va, ib_size_bytes, index_format, 0, index_count, 1, 0, 0);
    }

    pub fn semaphore_release_32(pb: &mut PushBuf, sem_va: u64, value: u32) {
        // NVC797_REPORT_SEMAPHORE_EXECUTE: OPERATION=RELEASE(0), PIPELINE_LOCATION=ALL(0xF<<2),
        // AWAKEN=0 (asserting bit 6 raises GR_INTR=0x2 and stalls GR0 FE on GA10B),
        // STRUCTURE_SIZE=ONE_WORD(1<<13) -> 0x203C.
        pb.inc(
            SUBCH_3D,
            SET_REPORT_SEMAPHORE_PAYLOAD_LOWER,
            &[
                value,
                0,
                sem_va as u32,
                (sem_va >> 32) as u32,
                (0xF << 2) | (1 << 13),
            ],
        );
    }

    pub fn semaphore_release_64(pb: &mut PushBuf, sem_va: u64, value: u64) {
        assert_eq!(sem_va & 7, 0);
        semaphore_release_32(pb, sem_va + 4, (value >> 32) as u32);
        semaphore_release_32(pb, sem_va, value as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_table_dispatch() {
        let ga = NvClassTable::for_chip(CHIP_GA10B).unwrap();
        assert_eq!((ga.sm, ga.eng3d, ga.compute, ga.copy, ga.gpfifo), (87, 0xC797, 0xC7C0, 0xC7B5, 0xC76F));
        let gb100 = NvClassTable::for_chip(CHIP_GB10B_SM100).unwrap();
        assert_eq!((gb100.sm, gb100.eng3d, gb100.compute, gb100.copy, gb100.gpfifo), (100, 0xCD97, 0xCDC0, 0xCAB5, 0xCA6F));
        let gb120 = NvClassTable::for_chip(CHIP_GB10B_SM120).unwrap();
        assert_eq!((gb120.sm, gb120.eng3d, gb120.compute, gb120.copy, gb120.gpfifo), (120, 0xCE97, 0xCEC0, 0xCAB5, 0xCA6F));
        assert!(NvClassTable::for_chip(0x1234).is_none());
    }

    #[test]
    fn gpfifo_headers_and_ce_encoding() {
        let h = mthd_hdr_inc(SUBCH_COPY, ce::OFFSET_IN_UPPER, 8);
        assert_eq!(h >> 29, 1);
        assert_eq!((h >> 16) & 0x1FFF, 8);
        assert_eq!((h >> 13) & 0x7, SUBCH_COPY);
        assert_eq!((h & 0xFFF) << 2, ce::OFFSET_IN_UPPER);

        let (e0, e1) = encode_gpfifo_entry(0x0000_0021_0000_1000, 64, true);
        assert_eq!(e0, 0x0000_1000);
        assert_eq!(e1 & 0xFF, 0x21);
        assert_eq!((e1 >> 10) & 0x001F_FFFF, 64);
        assert_eq!(e1 >> 31, 1);

        let mut pb = PushBuf::new();
        pb.set_object(SUBCH_COPY, NvClassTable::ga10b().copy);
        ce::copy_linear(&mut pb, 0x1000_0000, 0x2000_0000, 4096, true);
        ce::fill_u32(&mut pb, 0x2000_0000, 256, 0xDEAD_BEEF, true);
        ce::fill_2d(&mut pb, 0x2000_0000, 7680, 1920, 128, 4, 0xFF00_1122, 0, true);
        ce::fill_2d(&mut pb, 0x2000_0000, 1024, 64, 32, 8, 0x3C00_3C00, 0x3C00_3C00, true);
        ce::semaphore_release_64(&mut pb, 0x3000_0000, 0x0123_4567_89AB_CDEF);
        assert!(pb.len_dwords() >= 50);
    }

    #[test]
    fn qmd3_and_3d_encoding() {
        let mut qmd = [0u32; 64];
        compute::qmd3_patch_launch(
            &mut qmd,
            0x0000_0002_0000_1000,
            [4, 2, 1],
            0x0000_0002_0000_2000,
            1024,
            Some((0x0000_0002_0000_3000, 0x1122_3344_5566_7788)),
        );
        assert_eq!(compute::get_bits(&qmd, 384, 415), 4);
        assert_eq!(compute::get_bits(&qmd, 416, 431), 2);
        assert_eq!(compute::get_bits(&qmd, 448, 463), 1);
        assert_eq!(compute::get_bits(&qmd, 1536, 1567), 0x0000_1000);
        assert_eq!(compute::get_bits(&qmd, 1568, 1584), 2);
        assert_eq!(compute::get_bits(&qmd, 640, 640), 1);
        assert_eq!(compute::get_bits(&qmd, 1075, 1087), 1024 >> 4);
        assert_eq!(compute::get_bits(&qmd, 832, 863), 0x5566_7788);
        assert_eq!(compute::get_bits(&qmd, 864, 895), 0x1122_3344);

        let mut pb = PushBuf::new();
        let cls = NvClassTable::ga10b();
        pb.set_object(SUBCH_3D, cls.eng3d);
        g3d::init_minimal_state(&mut pb, 8, 7);
        g3d::set_color_target_pitch(&mut pb, 0, 0x4000_0000, 256, 64, g3d::FMT_BGRA8_UNORM);
        g3d::set_viewport_full(&mut pb, 64, 64);
        g3d::clear_color_target(&mut pb, [0.0, 0.0, 0.0, 1.0]);
        g3d::bind_pipeline_shader(&mut pb, g3d::SHADER_SLOT_VS, 0x5000_0000, 16);
        g3d::bind_pipeline_shader(&mut pb, g3d::SHADER_SLOT_FS, 0x5000_1000, 16);
        g3d::bind_cbuf(&mut pb, g3d::BIND_GROUP_VS, 0, 0x5000_2000, 1024);
        g3d::draw_arrays(&mut pb, g3d::BEGIN_OP_TRIANGLES, 0, 3);
        g3d::semaphore_release_32(&mut pb, 0x3000_0000, 42);
        assert!(pb.len_dwords() > 50);
    }

    #[test]
    fn viewport_clip_and_instanced_draw_encoding() {
        let mut pb = PushBuf::new();
        g3d::set_viewport(&mut pb, 10.0, 20.0, 100.0, 200.0, 0.0, 1.0);
        let w = pb.words();
        let clip_hdr = mthd_hdr_inc(SUBCH_3D, g3d::SET_VIEWPORT_CLIP_H_BASE, 4);
        let idx = w.iter().position(|&x| x == clip_hdr).unwrap();
        assert_eq!(w[idx + 1], 10 | (100 << 16));
        assert_eq!(w[idx + 2], 20 | (200 << 16));

        let mut pb2 = PushBuf::new();
        g3d::draw_indexed_instanced(&mut pb2, g3d::BEGIN_OP_TRIANGLES, 0x1000_0000, 24, 1, 2, 6, 4, 12, 7);
        let w2 = pb2.words();
        assert!(w2.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, 0x1434, 1) && s[1] == 12));
        assert!(w2.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, 0x1118, 1) && s[1] == 12));
        assert!(w2.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, 0x1438, 1) && s[1] == 7));
        assert!(w2.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_INSTANCE_COUNT, 1) && s[1] == 4));
        assert!(w2.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::BEGIN, 1) && s[1] == (g3d::BEGIN_OP_TRIANGLES | (1 << 31))));
        assert!(w2.windows(3).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, 0x17dc, 2) && s[1] == 2 && s[2] == 6));
    }
}
