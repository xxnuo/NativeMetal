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

/// Bounded NVIDIA pushbuffer command stream builder with zero-allocation inline
/// storage for typical draw/compute/CE pushbuffers (falls back to heap `Vec` only
/// above 512 dwords).
#[derive(Clone)]
pub struct PushBuf {
    inline: [u32; 512],
    inline_len: usize,
    spill: Option<Vec<u32>>,
}

impl core::fmt::Debug for PushBuf {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PushBuf").field("words", &self.words()).finish()
    }
}

impl Default for PushBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl PushBuf {
    #[inline]
    pub fn new() -> Self {
        Self {
            inline: [0u32; 512],
            inline_len: 0,
            spill: None,
        }
    }

    #[inline]
    pub fn with_capacity(dwords: usize) -> Self {
        if dwords <= 512 {
            Self::new()
        } else {
            Self {
                inline: [0u32; 512],
                inline_len: 0,
                spill: Some(Vec::with_capacity(dwords)),
            }
        }
    }

    #[inline]
    fn push_word(&mut self, w: u32) {
        if let Some(ref mut v) = self.spill {
            v.push(w);
            return;
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = w;
            self.inline_len += 1;
        } else {
            let mut v = Vec::with_capacity(self.inline.len() * 2);
            v.extend_from_slice(&self.inline[..self.inline_len]);
            v.push(w);
            self.spill = Some(v);
        }
    }

    #[inline]
    fn extend_words(&mut self, data: &[u32]) {
        if let Some(ref mut v) = self.spill {
            v.extend_from_slice(data);
            return;
        }
        let end = self.inline_len + data.len();
        if end <= self.inline.len() {
            self.inline[self.inline_len..end].copy_from_slice(data);
            self.inline_len = end;
        } else {
            let mut v = Vec::with_capacity(end.max(self.inline.len() * 2));
            v.extend_from_slice(&self.inline[..self.inline_len]);
            v.extend_from_slice(data);
            self.spill = Some(v);
        }
    }

    #[inline]
    pub fn words(&self) -> &[u32] {
        match self.spill {
            Some(ref v) => v.as_slice(),
            None => &self.inline[..self.inline_len],
        }
    }

    pub fn into_words(self) -> Vec<u32> {
        match self.spill {
            Some(v) => v,
            None => self.inline[..self.inline_len].to_vec(),
        }
    }

    #[inline]
    pub fn len_dwords(&self) -> usize {
        match self.spill {
            Some(ref v) => v.len(),
            None => self.inline_len,
        }
    }

    #[inline]
    pub fn inc(&mut self, subch: u32, mthd: u32, data: &[u32]) {
        assert!(!data.is_empty() && data.len() <= 0x1FFF);
        self.push_word(mthd_hdr_inc(subch, mthd, data.len() as u32));
        self.extend_words(data);
    }

    #[inline]
    pub fn mthd1(&mut self, subch: u32, mthd: u32, val: u32) {
        self.push_word(mthd_hdr_inc(subch, mthd, 1));
        self.push_word(val);
    }

    #[inline]
    pub fn non_inc(&mut self, subch: u32, mthd: u32, data: &[u32]) {
        assert!(!data.is_empty() && data.len() <= 0x1FFF);
        self.push_word(mthd_hdr_non_inc(subch, mthd, data.len() as u32));
        self.extend_words(data);
    }

    #[inline]
    pub fn one_inc(&mut self, subch: u32, mthd: u32, data: &[u32]) {
        assert!(!data.is_empty() && data.len() <= 0x1FFF);
        self.push_word(mthd_hdr_one_inc(subch, mthd, data.len() as u32));
        self.extend_words(data);
    }

    #[inline]
    pub fn immd(&mut self, subch: u32, mthd: u32, val13: u32) {
        self.push_word(mthd_hdr_immd(subch, mthd, val13));
    }

    #[inline]
    pub fn set_object(&mut self, subch: u32, class_id: u32) {
        self.mthd1(subch, 0x0000, class_id);
    }

    pub fn nop(&mut self, count: usize) {
        for _ in 0..count {
            self.push_word(0);
        }
    }
}

/// `NVC56F`/`NVC66F`/`NVC76F` GPFIFO host methods (`clc56f.h`).
pub mod gpfifo {
    use super::*;
    pub const NON_STALL_INTERRUPT: u32 = 0x0020;
    pub const MEM_OP_A: u32 = 0x0028;
    pub const MEM_OP_B: u32 = 0x002c;
    pub const MEM_OP_C: u32 = 0x0030;
    pub const MEM_OP_D: u32 = 0x0034;
    pub const SET_REFERENCE: u32 = 0x0050;
    pub const SEM_ADDR_LO: u32 = 0x005c;
    pub const MEM_OP_D_OP_SHIFT: u32 = 27;
    pub const MEM_OP_MEMBAR: u32 = 0x05;
    pub const MEM_OP_L2_SYSMEM_INVALIDATE: u32 = 0x0e;
    pub const SEM_ADDR_HI: u32 = 0x0060;
    pub const SEM_PAYLOAD_LO: u32 = 0x0064;
    pub const SEM_PAYLOAD_HI: u32 = 0x0068;
    pub const SEM_EXECUTE: u32 = 0x006c;
    pub const WFI: u32 = 0x0078;

    pub const WFI_SCOPE_CURRENT: u32 = 0;
    pub const WFI_SCOPE_ALL: u32 = 1;

    pub const SEM_OP_ACQUIRE: u32 = 0;
    pub const SEM_OP_RELEASE: u32 = 1;
    pub const SEM_OP_ACQ_STRICT_GEQ: u32 = 2;
    pub const SEM_RELEASE_WFI_EN: u32 = 1 << 20;
    pub const SEM_PAYLOAD_SIZE_64BIT: u32 = 1 << 24;

    /// Wait for engine idle (`NVC56F_WFI`, method `0x0078`).
    pub fn wfi(pb: &mut PushBuf, subch: u32, scope_all: bool) {
        pb.mthd1(subch, WFI, if scope_all { WFI_SCOPE_ALL } else { WFI_SCOPE_CURRENT });
    }

    /// Raise engine non-stalling notify interrupt (`NVC56F_NON_STALL_INTERRUPT`, method `0x0020`).
    pub fn non_stall_interrupt(pb: &mut PushBuf, subch: u32) {
        pb.mthd1(subch, NON_STALL_INTERRUPT, 0);
    }

    /// Emit `NVC56F_SET_REFERENCE` (method `0x0050`): WFI + SYS_MEMBAR on pre-Hopper/Ampere (`nvk`).
    pub fn set_reference(pb: &mut PushBuf, subch: u32, val: u32) {
        pb.mthd1(subch, SET_REFERENCE, val);
    }

    /// Emit `NVC56F_MEM_OP_A..D` (`0x0028..0x0034`).
    pub fn mem_op(pb: &mut PushBuf, subch: u32, op: u32) {
        pb.inc(subch, MEM_OP_A, &[0, 0, 0, op << MEM_OP_D_OP_SHIFT]);
    }

    /// In-band GPU L2 sysmem clean-line invalidate (`NVC76F_MEM_OP_D_OPERATION_L2_SYSMEM_INVALIDATE`).
    pub fn l2_sysmem_invalidate(pb: &mut PushBuf, subch: u32) {
        mem_op(pb, subch, MEM_OP_L2_SYSMEM_INVALIDATE);
    }

    pub fn semaphore_release_64_ex(
        pb: &mut PushBuf,
        subch: u32,
        va: u64,
        payload: u64,
        wfi: bool,
        notify: bool,
    ) {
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
        if notify {
            non_stall_interrupt(pb, subch);
        }
    }

    pub fn semaphore_release_64(pb: &mut PushBuf, subch: u32, va: u64, payload: u64, wfi: bool) {
        semaphore_release_64_ex(pb, subch, va, payload, wfi, false);
    }

    /// Release 64-bit host semaphore and emit `NON_STALL_INTERRUPT` to wake kernel waiters.
    pub fn semaphore_release_64_notify(pb: &mut PushBuf, subch: u32, va: u64, payload: u64, wfi: bool) {
        semaphore_release_64_ex(pb, subch, va, payload, wfi, true);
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
    pub const INTERRUPT_TYPE_NON_BLOCKING: u32 = 2 << 5;
    pub const SRC_PITCH: u32 = 1 << 7;
    pub const DST_PITCH: u32 = 1 << 8;
    pub const MULTI_LINE_ENABLE: u32 = 1 << 9;
    pub const REMAP_ENABLE: u32 = 1 << 10;

    pub const SET_DST_BLOCK_SIZE: u32 = 0x070c;
    pub const SET_SRC_BLOCK_SIZE: u32 = 0x0728;
    pub const SRC_ORIGIN_X: u32 = 0x0744;
    pub const SRC_ORIGIN_Y: u32 = 0x0748;
    pub const DST_ORIGIN_X: u32 = 0x074c;
    pub const DST_ORIGIN_Y: u32 = 0x0750;
    pub const GOB_HEIGHT_FERMI_8: u32 = 1;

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

    /// 2D subrect DMA copy supporting independent src/dst Turing/Ampere blocklinear GOB
    /// heights (`src_gob_h_log2`, `dst_gob_h_log2`) and byte/row origins (`clc7b5.h`).
    #[allow(clippy::too_many_arguments)]
    pub fn copy_2d_layout_subrect(
        pb: &mut PushBuf,
        src_va: u64,
        src_pitch: u32,
        src_is_bl: bool,
        src_height: u32,
        src_gob_h_log2: u32,
        src_origin_x_bytes: u32,
        src_origin_y: u32,
        dst_va: u64,
        dst_pitch: u32,
        dst_is_bl: bool,
        dst_height: u32,
        dst_gob_h_log2: u32,
        dst_origin_x_bytes: u32,
        dst_origin_y: u32,
        row_bytes: u32,
        rows: u32,
        flush: bool,
    ) {
        let eff_src_va = if src_is_bl {
            src_va
        } else {
            src_va
                .saturating_add((src_origin_y as u64).saturating_mul(src_pitch as u64))
                .saturating_add(src_origin_x_bytes as u64)
        };
        let eff_dst_va = if dst_is_bl {
            dst_va
        } else {
            dst_va
                .saturating_add((dst_origin_y as u64).saturating_mul(dst_pitch as u64))
                .saturating_add(dst_origin_x_bytes as u64)
        };
        pb.inc(
            SUBCH_COPY,
            OFFSET_IN_UPPER,
            &[
                (eff_src_va >> 32) as u32,
                eff_src_va as u32,
                (eff_dst_va >> 32) as u32,
                eff_dst_va as u32,
                src_pitch,
                dst_pitch,
                row_bytes,
                rows,
            ],
        );
        if src_is_bl {
            let src_block_size = ((src_gob_h_log2 & 0xF) << 4) | (GOB_HEIGHT_FERMI_8 << 12);
            let src_w = src_pitch.max(src_origin_x_bytes.saturating_add(row_bytes));
            let src_h = src_height.max(src_origin_y.saturating_add(rows));
            pb.inc(
                SUBCH_COPY,
                SET_SRC_BLOCK_SIZE,
                &[src_block_size, src_w, src_h, 1, 0],
            );
            pb.inc(SUBCH_COPY, SRC_ORIGIN_X, &[src_origin_x_bytes, src_origin_y]);
        }
        if dst_is_bl {
            let dst_block_size = ((dst_gob_h_log2 & 0xF) << 4) | (GOB_HEIGHT_FERMI_8 << 12);
            let dst_w = dst_pitch.max(dst_origin_x_bytes.saturating_add(row_bytes));
            let dst_h = dst_height.max(dst_origin_y.saturating_add(rows));
            pb.inc(
                SUBCH_COPY,
                SET_DST_BLOCK_SIZE,
                &[dst_block_size, dst_w, dst_h, 1, 0],
            );
            pb.inc(SUBCH_COPY, DST_ORIGIN_X, &[dst_origin_x_bytes, dst_origin_y]);
        }
        let dma = XFER_NON_PIPELINED
            | if src_is_bl { 0 } else { SRC_PITCH }
            | if dst_is_bl { 0 } else { DST_PITCH }
            | MULTI_LINE_ENABLE
            | if flush { FLUSH_ENABLE } else { 0 };
        pb.mthd1(SUBCH_COPY, LAUNCH_DMA, dma);
    }

    /// 2D DMA copy supporting pitch <-> Turing/Ampere blocklinear GOB layout (`clc7b5.h`).
    #[allow(clippy::too_many_arguments)]
    pub fn copy_2d_layout(
        pb: &mut PushBuf,
        src_va: u64,
        src_pitch: u32,
        src_is_bl: bool,
        src_height: u32,
        dst_va: u64,
        dst_pitch: u32,
        dst_is_bl: bool,
        dst_height: u32,
        row_bytes: u32,
        rows: u32,
        gob_h_log2: u32,
        flush: bool,
    ) {
        copy_2d_layout_subrect(
            pb,
            src_va,
            src_pitch,
            src_is_bl,
            src_height,
            gob_h_log2,
            0,
            0,
            dst_va,
            dst_pitch,
            dst_is_bl,
            dst_height,
            gob_h_log2,
            0,
            0,
            row_bytes,
            rows,
            flush,
        );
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

    /// Release 64-bit CE semaphore, then host WFI + `NON_STALL_INTERRUPT` to wake kernel waiters.
    pub fn semaphore_release_64_notify(pb: &mut PushBuf, sem_va: u64, value: u64) {
        gpfifo::set_reference(pb, SUBCH_COPY, 0);
        semaphore_release_64(pb, sem_va, value);
        gpfifo::wfi(pb, SUBCH_COPY, true);
        gpfifo::non_stall_interrupt(pb, SUBCH_COPY);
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
    pub const INVALIDATE_SHADER_CACHES: u32 = 0x021c;
    pub const SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
    pub const SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07b0;
    pub const INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI: u32 = 0x0244;
    pub const INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI: u32 = 0x1288;
    pub const INVALIDATE_SAMPLER_CACHE_NO_WFI: u32 = 0x1424;
    pub const SET_TEX_SAMPLER_POOL_A: u32 = 0x155c;
    pub const SET_TEX_HEADER_POOL_A: u32 = 0x1574;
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

    pub fn dispatch_qmd_ex(pb: &mut PushBuf, qmd_va: u64, wait_for_idle: bool) {
        assert_eq!(qmd_va & 0xFF, 0, "QMD address must be 256B aligned");
        pb.mthd1(SUBCH_COMPUTE, INVALIDATE_SHADER_CACHES_NO_WFI, (1 << 0) | (1 << 4) | (1 << 12));
        pb.mthd1(SUBCH_COMPUTE, SEND_PCAS_A, (qmd_va >> 8) as u32);
        pb.immd(SUBCH_COMPUTE, SEND_SIGNALING_PCAS2_B, PCAS2_INVALIDATE_COPY_SCHEDULE);
        if wait_for_idle {
            pb.mthd1(SUBCH_COMPUTE, WAIT_FOR_IDLE, 0);
        }
    }

    pub fn dispatch_qmd(pb: &mut PushBuf, qmd_va: u64) {
        dispatch_qmd_ex(pb, qmd_va, false);
    }

    pub fn memory_barrier(pb: &mut PushBuf) {
        pb.mthd1(SUBCH_COMPUTE, WAIT_FOR_IDLE, 0);
        pb.mthd1(SUBCH_COMPUTE, INVALIDATE_SHADER_CACHES_NO_WFI, (1 << 0) | (1 << 4) | (1 << 12));
    }

    pub use super::g3d::GrBatchState;

    pub fn init_compute_cached(pb: &mut PushBuf, state: &mut GrBatchState, class_compute: u32) {
        if !state.compute_initialized || state.class_compute != class_compute {
            pb.set_object(SUBCH_COMPUTE, class_compute);
            init_compute(pb, 8, 7, 16);
            state.compute_initialized = true;
            state.class_compute = class_compute;
            state.compute_tic_pool_va = 0;
            state.compute_tsc_pool_va = 0;
            state.compute_tic_max_index = 0;
            state.compute_tsc_max_index = 0;
            state.compute_tic_gen = 0;
            state.compute_tsc_gen = 0;
            state.compute_slm_va = 0;
            state.compute_slm_bytes_per_tpc = 0;
        }
    }

    pub fn invalidate_tic_cache_no_wfi(pb: &mut PushBuf) {
        pb.mthd1(SUBCH_COMPUTE, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 0);
        pb.mthd1(SUBCH_COMPUTE, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0);
    }

    pub fn invalidate_tsc_cache_no_wfi(pb: &mut PushBuf) {
        pb.mthd1(SUBCH_COMPUTE, INVALIDATE_SAMPLER_CACHE_NO_WFI, 0);
    }

    /// Bind TIC/TSC pools on `SUBCH_COMPUTE` only when the pool base/limit changed, and
    /// invalidate only the cache whose generation counter advanced since the previous dispatch.
    pub fn bind_tex_pools_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        tic_pool_va: u64,
        max_tic_idx: u32,
        tic_gen: u64,
        tsc_pool_va: u64,
        max_tsc_idx: u32,
        tsc_gen: u64,
    ) {
        assert_eq!(tic_pool_va & 0xFFF, 0, "TIC pool VA must be 4K aligned");
        assert_eq!(tsc_pool_va & 0xFFF, 0, "TSC pool VA must be 4K aligned");
        let tic_pool_changed =
            state.compute_tic_pool_va != tic_pool_va || state.compute_tic_max_index != max_tic_idx;
        let tsc_pool_changed =
            state.compute_tsc_pool_va != tsc_pool_va || state.compute_tsc_max_index != max_tsc_idx;
        let tic_dirty = tic_pool_changed || state.compute_tic_gen != tic_gen;
        let tsc_dirty = tsc_pool_changed || state.compute_tsc_gen != tsc_gen;
        if tic_pool_changed {
            pb.inc(
                SUBCH_COMPUTE,
                SET_TEX_HEADER_POOL_A,
                &[(tic_pool_va >> 32) as u32, tic_pool_va as u32, max_tic_idx],
            );
            state.compute_tic_pool_va = tic_pool_va;
            state.compute_tic_max_index = max_tic_idx;
        }
        if tic_dirty {
            invalidate_tic_cache_no_wfi(pb);
            state.compute_tic_gen = tic_gen;
        } else if state.threed_since_compute {
            pb.mthd1(SUBCH_COMPUTE, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0);
        }
        if tsc_pool_changed {
            pb.inc(
                SUBCH_COMPUTE,
                SET_TEX_SAMPLER_POOL_A,
                &[(tsc_pool_va >> 32) as u32, tsc_pool_va as u32, max_tsc_idx],
            );
            state.compute_tsc_pool_va = tsc_pool_va;
            state.compute_tsc_max_index = max_tsc_idx;
        }
        if tsc_dirty {
            invalidate_tsc_cache_no_wfi(pb);
            state.compute_tsc_gen = tsc_gen;
        }
    }

    pub fn set_shader_local_memory_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        slm_va: u64,
        slm_bytes_per_tpc: u32,
    ) {
        if state.compute_slm_va != slm_va || state.compute_slm_bytes_per_tpc != slm_bytes_per_tpc {
            set_shader_local_memory(pb, slm_va, slm_bytes_per_tpc as u64);
            state.compute_slm_va = slm_va;
            state.compute_slm_bytes_per_tpc = slm_bytes_per_tpc;
        }
    }

    pub fn bind_tex_pools(
        pb: &mut PushBuf,
        tic_pool_va: u64,
        max_tic_idx: u32,
        tsc_pool_va: u64,
        max_tsc_idx: u32,
    ) {
        assert_eq!(tic_pool_va & 0xFFF, 0, "TIC pool VA must be 4K aligned");
        assert_eq!(tsc_pool_va & 0xFFF, 0, "TSC pool VA must be 4K aligned");
        pb.inc(
            SUBCH_COMPUTE,
            SET_TEX_HEADER_POOL_A,
            &[(tic_pool_va >> 32) as u32, tic_pool_va as u32, max_tic_idx],
        );
        pb.mthd1(SUBCH_COMPUTE, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 0);
        pb.mthd1(SUBCH_COMPUTE, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0);
        pb.inc(
            SUBCH_COMPUTE,
            SET_TEX_SAMPLER_POOL_A,
            &[(tsc_pool_va >> 32) as u32, tsc_pool_va as u32, max_tsc_idx],
        );
        pb.mthd1(SUBCH_COMPUTE, INVALIDATE_SAMPLER_CACHE_NO_WFI, 0);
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
    pub const WAIT_FOR_IDLE: u32 = 0x0110;
    pub const SET_SPA_VERSION: u32 = 0x0310;
    pub const INVALIDATE_SHADER_CACHES: u32 = 0x021c;
    pub const SET_SHADER_LOCAL_MEMORY_A: u32 = 0x0790;
    pub const SET_COLOR_TARGET_A_BASE: u32 = 0x0800;
    pub const SET_VIEWPORT_SCALE_X_BASE: u32 = 0x0a00;
    pub const SET_VIEWPORT_CLIP_H_BASE: u32 = 0x0c00;
    pub const SET_CLEAR_RECT_HORIZONTAL: u32 = 0x0d6c;
    pub const SET_VERTEX_ARRAY_START: u32 = 0x0d74;
    pub const SET_COLOR_CLEAR_VALUE_BASE: u32 = 0x0d80;
    pub const SET_Z_CLEAR_VALUE: u32 = 0x0d90;
    pub const SET_STENCIL_CLEAR_VALUE: u32 = 0x0da0;
    pub const INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x0da4;
    pub const SET_SCISSOR_ENABLE_BASE: u32 = 0x0e00;
    pub const SET_BACK_STENCIL_FUNC_REF: u32 = 0x0f54;
    pub const SET_BACK_STENCIL_MASK: u32 = 0x0f58;
    pub const SET_BACK_STENCIL_FUNC_MASK: u32 = 0x0f5c;
    pub const SET_ZT_A: u32 = 0x0fe0;
    pub const SET_ZT_FORMAT: u32 = 0x0fe8;
    pub const SET_ZT_BLOCK_SIZE: u32 = 0x0fec;
    pub const SET_ZT_ARRAY_PITCH: u32 = 0x0ff0;
    pub const SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0ff4;
    pub const SET_SURFACE_CLIP_VERTICAL: u32 = 0x0ff8;
    pub const SET_CLEAR_SURFACE_CONTROL: u32 = 0x10f8;
    pub const SET_DEPTH_BIAS_CONTROL: u32 = 0x1110;
    pub const SET_STENCIL_COMPRESSION: u32 = 0x111c;
    pub const SET_VERTEX_ATTRIBUTE_A_BASE: u32 = 0x1160;
    pub const SET_ZT_SPARSE: u32 = 0x1208;
    pub const SET_CT_SELECT: u32 = 0x121c;
    pub const SET_ZT_SIZE_A: u32 = 0x1228;
    pub const SET_ZT_SIZE_B: u32 = 0x122c;
    pub const SET_ZT_SIZE_C: u32 = 0x1230;
    pub const SET_SAMPLER_BINDING: u32 = 0x1234;
    pub const INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI: u32 = 0x1288;
    pub const SET_DEPTH_TEST: u32 = 0x12cc;
    pub const SET_DEPTH_WRITE: u32 = 0x12e8;
    pub const SET_ALPHA_TEST: u32 = 0x12ec;
    pub const SET_DEPTH_FUNC: u32 = 0x130c;
    pub const INVALIDATE_SAMPLER_CACHE_NO_WFI: u32 = 0x1424;
    pub const INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI: u32 = 0x1428;
    pub const SET_TEX_SAMPLER_POOL_A: u32 = 0x155c;
    pub const SET_SLOPE_SCALE_DEPTH_BIAS: u32 = 0x156c;
    pub const SET_TEX_HEADER_POOL_A: u32 = 0x1574;
    pub const SET_TWO_SIDED_STENCIL_TEST: u32 = 0x1594;
    pub const SET_BACK_STENCIL_OP_FAIL: u32 = 0x1598;
    pub const SET_BACK_STENCIL_OP_ZFAIL: u32 = 0x159c;
    pub const SET_BACK_STENCIL_OP_ZPASS: u32 = 0x15a0;
    pub const SET_BACK_STENCIL_FUNC: u32 = 0x15a4;
    pub const SET_DEPTH_BIAS: u32 = 0x15bc;
    pub const SET_BLEND_CONST_RED: u32 = 0x131c;
    pub const SET_BLEND_STATE_PER_TARGET: u32 = 0x12e4;
    pub const SET_BLEND_PER_TARGET_BASE: u32 = 0x1e00;
    pub const OGL_SET_CULL: u32 = 0x1918;
    pub const OGL_SET_FRONT_FACE: u32 = 0x191c;
    pub const OGL_SET_CULL_FACE: u32 = 0x1920;
    pub const FRONT_FACE_CW: u32 = 0x0900;
    pub const FRONT_FACE_CCW: u32 = 0x0901;
    pub const CULL_FACE_FRONT: u32 = 0x0404;
    pub const CULL_FACE_BACK: u32 = 0x0405;
    pub const SET_STENCIL_TEST: u32 = 0x1380;
    pub const SET_STENCIL_OP_FAIL: u32 = 0x1384;
    pub const SET_STENCIL_OP_ZFAIL: u32 = 0x1388;
    pub const SET_STENCIL_OP_ZPASS: u32 = 0x138c;
    pub const SET_STENCIL_FUNC: u32 = 0x1390;
    pub const SET_STENCIL_FUNC_REF: u32 = 0x1394;
    pub const SET_STENCIL_FUNC_MASK: u32 = 0x1398;
    pub const SET_STENCIL_MASK: u32 = 0x139c;
    pub const SET_SHADER_EXCEPTIONS: u32 = 0x1528;
    pub const SET_ANTI_ALIAS_ENABLE: u32 = 0x1534;
    pub const SET_ZT_SELECT: u32 = 0x1538;
    pub const SET_ZT_LAYER: u32 = 0x179c;
    pub const SET_DEPTH_BIAS_CLAMP: u32 = 0x187c;
    pub const END: u32 = 0x1614;
    pub const BEGIN: u32 = 0x1618;
    pub const SET_VIEWPORT_SCALE_OFFSET: u32 = 0x192c;
    pub const SET_VIEWPORT_CLIP_CONTROL: u32 = 0x193c;
    pub const SET_Z_COMPRESSION: u32 = 0x19cc;
    pub const CLEAR_SURFACE: u32 = 0x19d0;
    pub const SET_CT_WRITE_BASE: u32 = 0x1a00;

    pub const CLEAR_SURFACE_Z: u32 = 1 << 0;
    pub const CLEAR_SURFACE_STENCIL: u32 = 1 << 1;

    pub const ZT_FMT_ZF32: u32 = 0x0A;
    pub const ZT_FMT_Z16: u32 = 0x13;
    pub const ZT_FMT_Z24S8: u32 = 0x14;
    pub const ZT_FMT_X8Z24: u32 = 0x15;
    pub const ZT_FMT_S8Z24: u32 = 0x16;
    pub const ZT_FMT_S8: u32 = 0x17;
    pub const ZT_FMT_ZF32_X24S8: u32 = 0x19;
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

    pub const SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY: u32 = 0x0de8;
    pub const SET_SINGLE_CT_WRITE_CONTROL: u32 = 0x0f90;
    pub const SET_DA_PRIMITIVE_RESTART: u32 = 0x1644;
    pub const SET_DA_PRIMITIVE_RESTART_INDEX: u32 = 0x1648;

    pub const BEGIN_OP_LINE_STRIP: u32 = 3;
    pub const BEGIN_OP_TRIANGLES: u32 = 4;
    pub const BEGIN_OP_TRIANGLE_STRIP: u32 = 5;
    pub const DRAW_VERTEX_ARRAY_BEGIN_END_A: u32 = 0x0270;
    pub const SET_INSTANCE_COUNT: u32 = 0x0220;

    pub const MEMORY_LAYOUT_BLOCKLINEAR: u32 = 0;
    pub const MEMORY_LAYOUT_PITCH: u32 = 1 << 12;
    pub const THIRD_DIM_DEFINES_DEPTH_SIZE: u32 = 1 << 16;
    pub const VERTEX_ATTRIB_INACTIVE: u32 = 0x3820_0040;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ColorTargetSpec {
        pub va: u64,
        pub pitch_bytes: u32,
        pub width_el: u32,
        pub height: u32,
        pub height_aligned: u32,
        pub depth: u32,
        pub hw_fmt: u32,
        pub is_blocklinear: bool,
        pub is_3d: bool,
        pub gob_h_log2: u32,
        pub gob_d_log2: u32,
        pub array_pitch_dwords: u32,
        pub layer_index: u32,
    }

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

    pub fn invalidate_shader_caches_wfi(pb: &mut PushBuf) {
        // NVC797_INVALIDATE_SHADER_CACHES: INSTRUCTION(0) | FLUSH_DATA(2) | DATA(4) | CONSTANT(12)
        pb.mthd1(SUBCH_3D, INVALIDATE_SHADER_CACHES, (1 << 0) | (1 << 2) | (1 << 4) | (1 << 12));
    }

    /// In-band render-pass boundary barrier within a single GR pushbuffer:
    /// drains ROP/shader writes to L2 (`WAIT_FOR_IDLE` + `INVALIDATE_SHADER_CACHES` flush/data)
    /// and invalidates L1 texture data cache (`INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI`) so a
    /// subsequent render pass can sample the previous pass's render target without a GPFIFO flush.
    pub fn pass_barrier(pb: &mut PushBuf) {
        pb.mthd1(SUBCH_3D, WAIT_FOR_IDLE, 0);
        pb.mthd1(SUBCH_3D, INVALIDATE_SHADER_CACHES, (1 << 2) | (1 << 4));
        pb.mthd1(SUBCH_3D, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0);
    }

    pub fn set_color_target_ex(pb: &mut PushBuf, rt_idx: u32, spec: &ColorTargetSpec) {
        let base = SET_COLOR_TARGET_A_BASE + rt_idx * 64;
        if spec.va == 0 || spec.hw_fmt == 0 {
            pb.inc(
                SUBCH_3D,
                base,
                &[0, 0, 64, 0, 0, MEMORY_LAYOUT_BLOCKLINEAR, 1, 0, 0],
            );
            pb.mthd1(SUBCH_3D, 0x19e0 + rt_idx * 4, 0); // SET_COLOR_COMPRESSION = DISABLE
            pb.mthd1(SUBCH_3D, SET_CT_WRITE_BASE + rt_idx * 4, 0);
            return;
        }
        if spec.is_blocklinear {
            assert_eq!(spec.va & 511, 0, "Color target blocklinear VA must be 512B aligned");
            let memory = MEMORY_LAYOUT_BLOCKLINEAR
                | ((spec.gob_h_log2 & 0xF) << 4)
                | ((spec.gob_d_log2 & 0xF) << 8)
                | if spec.is_3d { THIRD_DIM_DEFINES_DEPTH_SIZE } else { 0 };
            let third_dim = if spec.is_3d {
                spec.depth.max(1)
            } else {
                spec.layer_index + 1
            };
            pb.inc(
                SUBCH_3D,
                base,
                &[
                    (spec.va >> 32) as u32,
                    spec.va as u32,
                    spec.width_el,
                    spec.height_aligned,
                    spec.hw_fmt,
                    memory,
                    third_dim,
                    spec.array_pitch_dwords,
                    spec.layer_index,
                ],
            );
        } else {
            pb.inc(
                SUBCH_3D,
                base,
                &[
                    (spec.va >> 32) as u32,
                    spec.va as u32,
                    spec.pitch_bytes,
                    spec.height,
                    spec.hw_fmt,
                    MEMORY_LAYOUT_PITCH,
                    1,
                    0,
                    0,
                ],
            );
        }
        pb.mthd1(SUBCH_3D, 0x19e0 + rt_idx * 4, 0); // SET_COLOR_COMPRESSION = ENABLE_FALSE
    }

    pub fn set_color_target_slot(
        pb: &mut PushBuf,
        rt_idx: u32,
        va: u64,
        pitch_bytes: u32,
        height: u32,
        hw_fmt: u32,
    ) {
        let spec = ColorTargetSpec {
            va,
            pitch_bytes,
            width_el: 0,
            height,
            height_aligned: height,
            depth: 1,
            hw_fmt,
            is_blocklinear: false,
            is_3d: false,
            gob_h_log2: 0,
            gob_d_log2: 0,
            array_pitch_dwords: 0,
            layer_index: 0,
        };
        set_color_target_ex(pb, rt_idx, &spec);
    }

    pub fn set_ct_select_identity(pb: &mut PushBuf, target_count: u32) {
        let cnt = target_count.clamp(1, 8);
        let sel = cnt
            | (0 << 4)
            | (1 << 7)
            | (2 << 10)
            | (3 << 13)
            | (4 << 16)
            | (5 << 19)
            | (6 << 22)
            | (7 << 25);
        pb.mthd1(SUBCH_3D, SET_CT_SELECT, sel);
    }

    pub fn set_blend_per_target_enable(pb: &mut PushBuf, enabled: bool) {
        pb.mthd1(SUBCH_3D, SET_BLEND_STATE_PER_TARGET, if enabled { 1 } else { 0 });
    }

    pub fn set_blend_equations_rt(
        pb: &mut PushBuf,
        rt_idx: u32,
        color_op: u32,
        src_rgb: u32,
        dst_rgb: u32,
        alpha_op: u32,
        src_a: u32,
        dst_a: u32,
    ) {
        // NVC797_SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA(j)..ALPHA_DEST_COEFF(j): 7 consecutive dwords at 0x1e00 + j*32.
        pb.inc(
            SUBCH_3D,
            SET_BLEND_PER_TARGET_BASE + rt_idx * 32,
            &[1, color_op, src_rgb, dst_rgb, alpha_op, src_a, dst_a],
        );
    }

    pub fn set_depth_bias(pb: &mut PushBuf, bias: f32, slope_scale: f32, clamp: f32) {
        pb.mthd1(SUBCH_3D, SET_DEPTH_BIAS_CONTROL, 1); // DEPTH_FORMAT_DEPENDENT_TRUE
        pb.mthd1(SUBCH_3D, SET_DEPTH_BIAS, bias.to_bits());
        pb.mthd1(SUBCH_3D, SET_SLOPE_SCALE_DEPTH_BIAS, slope_scale.to_bits());
        pb.mthd1(SUBCH_3D, SET_DEPTH_BIAS_CLAMP, clamp.to_bits());
    }

    /// Configure `SET_VIEWPORT_CLIP_CONTROL` (`0x193c`) for Metal depth clip vs clamp (`nvk_cmd_draw.c:2978`).
    pub fn set_depth_clip_mode(pb: &mut PushBuf, clamp: bool) {
        let val = if clamp {
            // Z_CLIP_RANGE_MIN_Z_MAX_Z (1<<16) | PIXEL_MIN_Z_CLAMP (1<<3) | PIXEL_MAX_Z_CLAMP (1<<4)
            // | GEOMETRY_CLIP_FRUSTUM_XY_CLIP (2<<11)
            (1 << 16) | (1 << 3) | (1 << 4) | (2 << 11)
        } else {
            // Boot #57 default: MIN_Z_ZERO_MAX_Z_ONE_TRUE | PIXEL_MIN_Z_CLAMP | PIXEL_MAX_Z_CLAMP
            1 | (1 << 3) | (1 << 4)
        };
        pb.mthd1(SUBCH_3D, SET_VIEWPORT_CLIP_CONTROL, val);
    }

    /// Bind a blocklinear GOB-laid-out ZT depth/stencil target (`clc797.h`, `nvk_cmd_draw.c:1404`).
    pub fn set_zt_target_blocklinear(
        pb: &mut PushBuf,
        va: u64,
        width_el: u32,
        height: u32,
        hw_zt_fmt: u32,
        gob_h_log2: u32,
        array_pitch_dwords: u32,
        layer_index: u32,
    ) {
        if va == 0 || hw_zt_fmt == 0 {
            pb.mthd1(SUBCH_3D, SET_ZT_SELECT, 0);
            return;
        }
        assert_eq!(va & 511, 0, "ZT blocklinear VA must be 512B aligned");
        let block_size = (gob_h_log2 & 0xF) << 4; // WIDTH_ONE_GOB(0) | HEIGHT(y_log2) | DEPTH_ONE_GOB(0)
        pb.inc(
            SUBCH_3D,
            SET_ZT_A,
            &[
                (va >> 32) as u32,
                va as u32,
                hw_zt_fmt & 0x1F,
                block_size,
                array_pitch_dwords,
            ],
        );
        pb.mthd1(SUBCH_3D, SET_ZT_SELECT, 1);
        pb.inc(
            SUBCH_3D,
            SET_ZT_SIZE_A,
            &[
                width_el.max(1),
                height.max(1),
                (layer_index + 1) & 0xFFFF, // CONTROL_THIRD_DIMENSION_DEFINES_ARRAY_SIZE = 0
            ],
        );
        pb.mthd1(SUBCH_3D, SET_ZT_LAYER, layer_index & 0xFFFF);
        pb.mthd1(SUBCH_3D, SET_Z_COMPRESSION, 0);
        pb.mthd1(SUBCH_3D, SET_ZT_SPARSE, 0);
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct StencilFaceState {
        pub compare_func: u32, // MTLCompareFunction 0..7
        pub fail_op: u32,      // MTLStencilOperation 0..7
        pub depth_fail_op: u32,
        pub depth_pass_op: u32,
        pub read_mask: u32,
        pub write_mask: u32,
    }

    #[inline]
    pub const fn compare_func_ogl(mtl_cmp: u32) -> u32 {
        0x200 | (mtl_cmp & 7)
    }

    #[inline]
    pub const fn stencil_op_d3d(mtl_op: u32) -> u32 {
        (mtl_op & 7) + 1
    }

    /// Emit depth test/write/func and single- or two-sided stencil state (`clc797.h`, `nvk_cmd_draw.c:3848`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_depth_stencil_state(
        pb: &mut PushBuf,
        depth_test_enable: bool,
        depth_write_enable: bool,
        depth_compare_func: u32,
        stencil_test_enable: bool,
        two_sided_stencil: bool,
        stencil_ref_front: u32,
        stencil_ref_back: u32,
        front: StencilFaceState,
        back: StencilFaceState,
    ) {
        pb.mthd1(SUBCH_3D, SET_DEPTH_TEST, if depth_test_enable { 1 } else { 0 });
        pb.mthd1(SUBCH_3D, SET_DEPTH_WRITE, if depth_write_enable { 1 } else { 0 });
        pb.mthd1(SUBCH_3D, SET_DEPTH_FUNC, compare_func_ogl(depth_compare_func));
        pb.mthd1(SUBCH_3D, SET_STENCIL_TEST, if stencil_test_enable { 1 } else { 0 });
        pb.mthd1(SUBCH_3D, SET_TWO_SIDED_STENCIL_TEST, if two_sided_stencil { 1 } else { 0 });
        pb.inc(
            SUBCH_3D,
            SET_STENCIL_OP_FAIL,
            &[
                stencil_op_d3d(front.fail_op),
                stencil_op_d3d(front.depth_fail_op),
                stencil_op_d3d(front.depth_pass_op),
                compare_func_ogl(front.compare_func),
                stencil_ref_front & 0xFF,
                front.read_mask & 0xFF,
                front.write_mask & 0xFF,
            ],
        );
        let eff_back = if two_sided_stencil { back } else { front };
        let eff_back_ref = if two_sided_stencil { stencil_ref_back } else { stencil_ref_front };
        pb.inc(
            SUBCH_3D,
            SET_BACK_STENCIL_OP_FAIL,
            &[
                stencil_op_d3d(eff_back.fail_op),
                stencil_op_d3d(eff_back.depth_fail_op),
                stencil_op_d3d(eff_back.depth_pass_op),
                compare_func_ogl(eff_back.compare_func),
            ],
        );
        // Note exact clc797 order: 0x0f54 REF, 0x0f58 WRITE_MASK, 0x0f5c FUNC_MASK (read mask).
        pb.inc(
            SUBCH_3D,
            SET_BACK_STENCIL_FUNC_REF,
            &[
                eff_back_ref & 0xFF,
                eff_back.write_mask & 0xFF,
                eff_back.read_mask & 0xFF,
            ],
        );
    }

    pub fn clear_zt_target(
        pb: &mut PushBuf,
        width: u32,
        height: u32,
        clear_depth: bool,
        z_value: f32,
        clear_stencil: bool,
        stencil_value: u32,
    ) {
        if !clear_depth && !clear_stencil {
            return;
        }
        pb.mthd1(SUBCH_3D, 0x194c, 0); // SET_WINDOW_CLIP_ENABLE = FALSE
        pb.mthd1(SUBCH_3D, 0x1944, 1); // SET_RENDER_ENABLE_OVERRIDE = MODE_ALWAYS_RENDER
        pb.mthd1(SUBCH_3D, SET_CLEAR_SURFACE_CONTROL, 1 << 4); // USE_CLEAR_RECT_TRUE
        pb.inc(SUBCH_3D, SET_CLEAR_RECT_HORIZONTAL, &[width << 16, height << 16]);
        let mut mask = 0u32;
        if clear_depth {
            pb.mthd1(SUBCH_3D, SET_Z_CLEAR_VALUE, z_value.to_bits());
            mask |= CLEAR_SURFACE_Z;
        }
        if clear_stencil {
            pb.mthd1(SUBCH_3D, SET_STENCIL_CLEAR_VALUE, stencil_value & 0xFF);
            mask |= CLEAR_SURFACE_STENCIL;
        }
        pb.mthd1(SUBCH_3D, CLEAR_SURFACE, mask);
        pb.mthd1(SUBCH_3D, 0x1944, 0); // SET_RENDER_ENABLE_OVERRIDE = MODE_USE_RENDER_ENABLE
    }

    pub fn set_blend_const(pb: &mut PushBuf, rgba: [f32; 4]) {
        pb.inc(
            SUBCH_3D,
            SET_BLEND_CONST_RED,
            &[
                rgba[0].to_bits(),
                rgba[1].to_bits(),
                rgba[2].to_bits(),
                rgba[3].to_bits(),
            ],
        );
    }

    pub fn set_cull_and_winding(pb: &mut PushBuf, cull_mode: u32, front_face_ccw: bool) {
        // Metal uses Y-up NDC with scale_y < 0 on UPPER_LEFT window origin, which flips signed
        // window-space area relative to Vulkan (nvk_cmd_draw.c:2853).
        let hw_ff = if front_face_ccw { FRONT_FACE_CW } else { FRONT_FACE_CCW };
        pb.mthd1(SUBCH_3D, OGL_SET_FRONT_FACE, hw_ff);
        match cull_mode {
            1 => {
                pb.mthd1(SUBCH_3D, OGL_SET_CULL, 1);
                pb.mthd1(SUBCH_3D, OGL_SET_CULL_FACE, CULL_FACE_FRONT);
            }
            2 => {
                pb.mthd1(SUBCH_3D, OGL_SET_CULL, 1);
                pb.mthd1(SUBCH_3D, OGL_SET_CULL_FACE, CULL_FACE_BACK);
            }
            _ => {
                pb.mthd1(SUBCH_3D, OGL_SET_CULL, 0);
            }
        }
    }

    pub fn clear_color_target_rt(pb: &mut PushBuf, rt_idx: u32, width: u32, height: u32, rgba: [f32; 4]) {
        pb.mthd1(SUBCH_3D, 0x194c, 0); // SET_WINDOW_CLIP_ENABLE = FALSE
        pb.mthd1(SUBCH_3D, 0x1944, 1); // SET_RENDER_ENABLE_OVERRIDE = MODE_ALWAYS_RENDER
        pb.mthd1(SUBCH_3D, 0x10f8, 1 << 4); // SET_CLEAR_SURFACE_CONTROL = USE_CLEAR_RECT_TRUE
        pb.inc(SUBCH_3D, 0x0d6c, &[width << 16, height << 16]); // SET_CLEAR_RECT_HORIZONTAL/VERTICAL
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
        pb.mthd1(
            SUBCH_3D,
            CLEAR_SURFACE,
            (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | ((rt_idx & 0xF) << 6),
        );
        pb.mthd1(SUBCH_3D, 0x1944, 0); // SET_RENDER_ENABLE_OVERRIDE = MODE_USE_RENDER_ENABLE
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
        g3d::invalidate_shader_caches_wfi(pb);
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
        pb.mthd1(SUBCH_3D, SET_SINGLE_CT_WRITE_CONTROL, 0); // FALSE: independent SET_CT_WRITE(0..7)
        pb.mthd1(SUBCH_3D, SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY, 0);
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
        pb.inc(SUBCH_3D, SET_VERTEX_ATTRIBUTE_A_BASE, &[0x3820_0040; 16]);
        for stream in 0u32..32u32 {
            pb.mthd1(SUBCH_3D, SET_VERTEX_STREAM_A_FORMAT_BASE + stream * 16, 0);
        }
        pb.inc(SUBCH_3D, 0x0600, &[0; 64]); // SET_VERTEX_STREAM_SIZE_A/B(0..31) = 0
        pb.mthd1(SUBCH_3D, SET_DA_PRIMITIVE_RESTART, 0); // SET_DA_PRIMITIVE_RESTART = FALSE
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
            pb.inc(
                SUBCH_3D,
                SET_COLOR_TARGET_A_BASE + rt * 64,
                &[0, 0, 64, 0, 0, MEMORY_LAYOUT_BLOCKLINEAR, 1, 0, 0],
            );
        }
        pb.inc(SUBCH_3D, SET_CT_WRITE_BASE + 4, &[0; 7]); // SET_CT_WRITE(1..7) = 0
        // SET_L2_CACHE_CONTROL_FOR_ROP_* = POLICY_EVICT_NORMAL (1 << 4 = 0x10)
        pb.mthd1(SUBCH_3D, 0x0218, 0x10);
        pb.mthd1(SUBCH_3D, 0x10fc, 0x10);
        pb.mthd1(SUBCH_3D, 0x1290, 0x10);
        pb.mthd1(SUBCH_3D, 0x12d8, 0x10);
        pb.mthd1(SUBCH_3D, 0x12dc, 0x10);
        pb.mthd1(SUBCH_3D, 0x164c, 1 << 12); // SET_DA_OUTPUT = VERTEX_ID_USES_ARRAY_START_TRUE
        pb.mthd1(SUBCH_3D, 0x1438, 0); // SET_GLOBAL_BASE_INSTANCE_INDEX = 0
        pb.mthd1(SUBCH_3D, SET_SAMPLER_BINDING, 0); // V_INDEPENDENTLY
        for i in 0u32..16u32 {
            pb.mthd1(SUBCH_3D, 0x2a00 + i * 16, 0); // SET_VARIABLE_PIXEL_RATE_SHADING_CONTROL(i) = FALSE
        }
        pb.mthd1(SUBCH_3D, INVALIDATE_SHADER_CACHES_NO_WFI, (1 << 0) | (1 << 4) | (1 << 12));
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct CachedRtSlot {
        pub spec: ColorTargetSpec,
        pub blend_eq: [u32; 6],
        pub write_mask: u32,
        pub target_valid: bool,
        pub active: bool,
        pub write_valid: bool,
        pub blend_valid: bool,
        pub blend_enable: bool,
        pub blend_eq_valid: bool,
    }

    impl CachedRtSlot {
        pub const fn new() -> Self {
            Self {
                spec: ColorTargetSpec {
                    va: 0,
                    pitch_bytes: 0,
                    width_el: 0,
                    height: 0,
                    height_aligned: 0,
                    depth: 0,
                    hw_fmt: 0,
                    is_blocklinear: false,
                    is_3d: false,
                    gob_h_log2: 0,
                    gob_d_log2: 0,
                    array_pitch_dwords: 0,
                    layer_index: 0,
                },
                blend_eq: [0; 6],
                write_mask: 0,
                target_valid: false,
                active: false,
                write_valid: false,
                blend_valid: false,
                blend_enable: false,
                blend_eq_valid: false,
            }
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ZtTargetSpec {
        pub va: u64,
        pub width_el: u32,
        pub height: u32,
        pub hw_zt_fmt: u32,
        pub gob_h_log2: u32,
        pub array_pitch_dwords: u32,
        pub layer_index: u32,
    }

    impl ZtTargetSpec {
        pub const fn new() -> Self {
            Self {
                va: 0,
                width_el: 0,
                height: 0,
                hw_zt_fmt: 0,
                gob_h_log2: 0,
                array_pitch_dwords: 0,
                layer_index: 0,
            }
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DepthStencilSpec {
        pub depth_test_enable: bool,
        pub depth_write_enable: bool,
        pub depth_compare_func: u32,
        pub stencil_test_enable: bool,
        pub two_sided_stencil: bool,
        pub stencil_ref_front: u32,
        pub stencil_ref_back: u32,
        pub front: StencilFaceState,
        pub back: StencilFaceState,
    }

    impl DepthStencilSpec {
        pub const fn new() -> Self {
            Self {
                depth_test_enable: false,
                depth_write_enable: false,
                depth_compare_func: 0,
                stencil_test_enable: false,
                two_sided_stencil: false,
                stencil_ref_front: 0,
                stencil_ref_back: 0,
                front: StencilFaceState {
                    compare_func: 0,
                    fail_op: 0,
                    depth_fail_op: 0,
                    depth_pass_op: 0,
                    read_mask: 0,
                    write_mask: 0,
                },
                back: StencilFaceState {
                    compare_func: 0,
                    fail_op: 0,
                    depth_fail_op: 0,
                    depth_pass_op: 0,
                    read_mask: 0,
                    write_mask: 0,
                },
            }
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct VertexStreamSpec {
        pub va: u64,
        pub size_bytes: u64,
        pub stride: u32,
        pub divisor: u32,
    }

    impl VertexStreamSpec {
        pub const fn new() -> Self {
            Self {
                va: 0,
                size_bytes: 0,
                stride: 0,
                divisor: 0,
            }
        }
    }

    /// Per-batch 3D + Compute register dirty tracker to skip redundant `init_minimal_state`,
    /// `init_compute`, `INVALIDATE_SHADER_CACHES`, shader binds, TIC/TSC cache invalidates,
    /// and unchanged RT/Blend/ZT/DS/Viewport/Scissor/SurfaceClip/VertexStream/VertexAttrib state.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct GrBatchState {
        pub initialized: bool,
        pub class_3d: u32,
        pub tic_pool_va: u64,
        pub tsc_pool_va: u64,
        pub tic_max_index: u32,
        pub tsc_max_index: u32,
        pub tic_gen: u64,
        pub tsc_gen: u64,
        pub slm_va: u64,
        pub slm_total_bytes: u64,
        pub slm_bytes_per_warp: u32,
        pub zero_va: u64,
        pub vs_sph_va: u64,
        pub vs_gprs: u32,
        pub vs_code_bytes: u32,
        pub fs_sph_va: u64,
        pub fs_gprs: u32,
        pub fs_code_bytes: u32,
        pub blend_const: [u32; 4],
        pub blend_const_valid: bool,
        pub cull_mode: u32,
        pub front_face_ccw: bool,
        pub cull_valid: bool,
        pub depth_clip_mode: u32,
        pub depth_clip_valid: bool,
        pub depth_bias: [u32; 3],
        pub depth_bias_valid: bool,
        pub compute_since_3d: bool,
        pub active_rt_count: u32,
        pub ct_select: u32,
        pub ct_select_valid: bool,
        pub zt_select: u32,
        pub zt_select_valid: bool,
        pub zt_valid: bool,
        pub zt: ZtTargetSpec,
        pub ds_valid: bool,
        pub ds: DepthStencilSpec,
        pub blend_per_target: bool,
        pub blend_per_target_valid: bool,
        pub single_ct_write_disabled: bool,
        pub surface_clip_valid: bool,
        pub surface_clip_w: u32,
        pub surface_clip_h: u32,
        pub viewport_valid: bool,
        pub viewport: [u32; 6],
        pub scissor_valid: bool,
        pub scissor: [u32; 4],
        pub stream_active_mask: u32,
        pub attrib_active_mask: u32,
        pub attribs: [u32; 16],
        pub rts: [CachedRtSlot; 8],
        pub streams: [VertexStreamSpec; 32],
        pub compute_initialized: bool,
        pub class_compute: u32,
        pub compute_tic_pool_va: u64,
        pub compute_tsc_pool_va: u64,
        pub compute_tic_max_index: u32,
        pub compute_tsc_max_index: u32,
        pub compute_tic_gen: u64,
        pub compute_tsc_gen: u64,
        pub compute_slm_va: u64,
        pub compute_slm_bytes_per_tpc: u32,
        pub threed_since_compute: bool,
    }

    impl GrBatchState {
        pub const fn new() -> Self {
            Self {
                initialized: false,
                class_3d: 0,
                tic_pool_va: 0,
                tsc_pool_va: 0,
                tic_max_index: 0,
                tsc_max_index: 0,
                tic_gen: 0,
                tsc_gen: 0,
                slm_va: 0,
                slm_total_bytes: 0,
                slm_bytes_per_warp: 0,
                zero_va: 0,
                vs_sph_va: 0,
                vs_gprs: 0,
                vs_code_bytes: 0,
                fs_sph_va: 0,
                fs_gprs: 0,
                fs_code_bytes: 0,
                blend_const: [0; 4],
                blend_const_valid: false,
                cull_mode: 0,
                front_face_ccw: false,
                cull_valid: false,
                depth_clip_mode: 0,
                depth_clip_valid: false,
                depth_bias: [0; 3],
                depth_bias_valid: false,
                compute_since_3d: false,
                active_rt_count: 0,
                ct_select: 0,
                ct_select_valid: false,
                zt_select: 0,
                zt_select_valid: false,
                zt_valid: false,
                zt: ZtTargetSpec::new(),
                ds_valid: false,
                ds: DepthStencilSpec::new(),
                blend_per_target: false,
                blend_per_target_valid: false,
                single_ct_write_disabled: false,
                surface_clip_valid: false,
                surface_clip_w: 0,
                surface_clip_h: 0,
                viewport_valid: false,
                viewport: [0; 6],
                scissor_valid: false,
                scissor: [0; 4],
                stream_active_mask: 0,
                attrib_active_mask: 0,
                attribs: [0; 16],
                rts: [CachedRtSlot::new(); 8],
                streams: [VertexStreamSpec::new(); 32],
                compute_initialized: false,
                class_compute: 0,
                compute_tic_pool_va: 0,
                compute_tsc_pool_va: 0,
                compute_tic_max_index: 0,
                compute_tsc_max_index: 0,
                compute_tic_gen: 0,
                compute_tsc_gen: 0,
                compute_slm_va: 0,
                compute_slm_bytes_per_tpc: 0,
                threed_since_compute: false,
            }
        }

        pub fn reset(&mut self) {
            *self = Self::new();
        }

        /// Reset only 3D subchannel state after `init_minimal_state` while preserving active
        /// `SUBCH_COMPUTE` initialization and texture/sampler pool cache tracking.
        pub fn reset_3d(&mut self, class_3d: u32) {
            let compute_initialized = self.compute_initialized;
            let class_compute = self.class_compute;
            let compute_tic_pool_va = self.compute_tic_pool_va;
            let compute_tsc_pool_va = self.compute_tsc_pool_va;
            let compute_tic_max_index = self.compute_tic_max_index;
            let compute_tsc_max_index = self.compute_tsc_max_index;
            let compute_tic_gen = self.compute_tic_gen;
            let compute_tsc_gen = self.compute_tsc_gen;
            let compute_slm_va = self.compute_slm_va;
            let compute_slm_bytes_per_tpc = self.compute_slm_bytes_per_tpc;
            let compute_since_3d = self.compute_since_3d;
            *self = Self::new();
            self.initialized = true;
            self.class_3d = class_3d;
            self.single_ct_write_disabled = true;
            self.blend_per_target = false;
            self.blend_per_target_valid = true;
            self.compute_initialized = compute_initialized;
            self.class_compute = class_compute;
            self.compute_tic_pool_va = compute_tic_pool_va;
            self.compute_tsc_pool_va = compute_tsc_pool_va;
            self.compute_tic_max_index = compute_tic_max_index;
            self.compute_tsc_max_index = compute_tsc_max_index;
            self.compute_tic_gen = compute_tic_gen;
            self.compute_tsc_gen = compute_tsc_gen;
            self.compute_slm_va = compute_slm_va;
            self.compute_slm_bytes_per_tpc = compute_slm_bytes_per_tpc;
            self.compute_since_3d = compute_since_3d;
        }

        pub fn mark_compute_dispatched(&mut self) {
            self.compute_since_3d = true;
            self.threed_since_compute = false;
            // Compute shares SLM window/base configuration with 3D; force re-check on return to 3D.
            self.slm_va = 0;
            self.slm_total_bytes = 0;
            self.slm_bytes_per_warp = 0;
        }

        pub fn mark_3d_drawn(&mut self) {
            self.compute_since_3d = false;
            self.threed_since_compute = true;
        }
    }

    pub fn init_3d_cached(pb: &mut PushBuf, state: &mut GrBatchState, class_3d: u32) {
        if !state.initialized || state.class_3d != class_3d {
            pb.set_object(SUBCH_3D, class_3d);
            init_minimal_state(pb, 8, 7);
            state.reset_3d(class_3d);
        }
    }

    pub fn set_surface_clip_cached(pb: &mut PushBuf, state: &mut GrBatchState, width: u32, height: u32) {
        if !state.surface_clip_valid || state.surface_clip_w != width || state.surface_clip_h != height {
            pb.mthd1(SUBCH_3D, SET_SURFACE_CLIP_HORIZONTAL, width << 16);
            pb.mthd1(SUBCH_3D, SET_SURFACE_CLIP_VERTICAL, height << 16);
            state.surface_clip_valid = true;
            state.surface_clip_w = width;
            state.surface_clip_h = height;
        }
    }

    #[inline]
    pub const fn ct_select_identity_val(target_count: u32) -> u32 {
        let cnt = if target_count < 1 {
            1
        } else if target_count > 8 {
            8
        } else {
            target_count
        };
        cnt | (0 << 4)
            | (1 << 7)
            | (2 << 10)
            | (3 << 13)
            | (4 << 16)
            | (5 << 19)
            | (6 << 22)
            | (7 << 25)
    }

    pub fn set_ct_select_cached(pb: &mut PushBuf, state: &mut GrBatchState, sel: u32) {
        if !state.ct_select_valid || state.ct_select != sel {
            pb.mthd1(SUBCH_3D, SET_CT_SELECT, sel);
            state.ct_select = sel;
            state.ct_select_valid = true;
        }
    }

    pub fn set_blend_per_target_enable_cached(pb: &mut PushBuf, state: &mut GrBatchState, enabled: bool) {
        if !state.blend_per_target_valid || state.blend_per_target != enabled {
            set_blend_per_target_enable(pb, enabled);
            state.blend_per_target = enabled;
            state.blend_per_target_valid = true;
        }
    }

    pub fn set_single_ct_write_control_cached(pb: &mut PushBuf, state: &mut GrBatchState, enabled: bool) {
        let want_disabled = !enabled;
        if state.single_ct_write_disabled != want_disabled {
            set_single_ct_write_control(pb, enabled);
            state.single_ct_write_disabled = want_disabled;
        }
    }

    pub fn set_color_target_ex_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        rt_idx: u32,
        spec: &ColorTargetSpec,
    ) {
        let i = rt_idx as usize;
        if spec.va == 0 || spec.hw_fmt == 0 {
            disable_color_target_slot_cached(pb, state, rt_idx);
            return;
        }
        let slot = &mut state.rts[i];
        if !slot.target_valid || !slot.active || slot.spec != *spec {
            set_color_target_ex(pb, rt_idx, spec);
            slot.spec = *spec;
            slot.target_valid = true;
            slot.active = true;
        }
    }

    pub fn disable_color_target_slot_cached(pb: &mut PushBuf, state: &mut GrBatchState, rt_idx: u32) {
        let i = rt_idx as usize;
        let slot = &mut state.rts[i];
        // Slots 1..7 are disabled by init_minimal_state; only emit disable if previously active
        // (or for slot 0 when slot 0 has never been initialized).
        let need_disable = slot.active || (i == 0 && !slot.target_valid);
        if need_disable {
            set_color_target_slot(pb, rt_idx, 0, 0, 0, 0);
            slot.spec = ColorTargetSpec::default();
            slot.target_valid = true;
            slot.active = false;
            slot.write_mask = 0;
            slot.write_valid = true;
            if !slot.blend_valid || slot.blend_enable {
                set_blend_enabled(pb, rt_idx, false);
                slot.blend_enable = false;
                slot.blend_valid = true;
            }
        }
    }

    pub fn set_color_write_mask_cached(pb: &mut PushBuf, state: &mut GrBatchState, rt_idx: u32, mask: u32) {
        let m = mask & 0xF;
        let slot = &mut state.rts[rt_idx as usize];
        if !slot.write_valid || slot.write_mask != m {
            set_color_write_mask(pb, rt_idx, m);
            slot.write_mask = m;
            slot.write_valid = true;
        }
    }

    pub fn set_blend_rt_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        rt_idx: u32,
        enabled: bool,
        eq: [u32; 6],
    ) {
        let slot = &mut state.rts[rt_idx as usize];
        if !slot.blend_valid || slot.blend_enable != enabled {
            set_blend_enabled(pb, rt_idx, enabled);
            slot.blend_enable = enabled;
            slot.blend_valid = true;
        }
        if enabled && (!slot.blend_eq_valid || slot.blend_eq != eq) {
            set_blend_equations_rt(pb, rt_idx, eq[0], eq[1], eq[2], eq[3], eq[4], eq[5]);
            slot.blend_eq = eq;
            slot.blend_eq_valid = true;
        }
    }

    pub fn set_zt_target_cached(pb: &mut PushBuf, state: &mut GrBatchState, zt: Option<&ZtTargetSpec>) {
        match zt {
            Some(spec) if spec.va != 0 && spec.hw_zt_fmt != 0 => {
                if !state.zt_valid || !state.zt_select_valid || state.zt_select != 1 || state.zt != *spec {
                    set_zt_target_blocklinear(
                        pb,
                        spec.va,
                        spec.width_el,
                        spec.height,
                        spec.hw_zt_fmt,
                        spec.gob_h_log2,
                        spec.array_pitch_dwords,
                        spec.layer_index,
                    );
                    state.zt = *spec;
                    state.zt_valid = true;
                    state.zt_select = 1;
                    state.zt_select_valid = true;
                }
            }
            _ => {
                if !state.zt_select_valid || state.zt_select != 0 {
                    pb.mthd1(SUBCH_3D, SET_ZT_SELECT, 0);
                    state.zt_select = 0;
                    state.zt_select_valid = true;
                    state.zt_valid = false;
                }
            }
        }
    }

    pub fn set_depth_stencil_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        ds: Option<&DepthStencilSpec>,
    ) {
        let disabled = DepthStencilSpec::new();
        let target = ds.unwrap_or(&disabled);
        let any_en = target.depth_test_enable
            || target.depth_write_enable
            || target.stencil_test_enable
            || target.two_sided_stencil;
        if !any_en {
            if !state.ds_valid {
                if ds.is_some() {
                    pb.mthd1(SUBCH_3D, SET_DEPTH_WRITE, 0);
                    pb.mthd1(SUBCH_3D, SET_TWO_SIDED_STENCIL_TEST, 0);
                    state.ds = disabled;
                    state.ds_valid = true;
                }
            } else if state.ds != disabled {
                if state.ds.depth_test_enable {
                    pb.mthd1(SUBCH_3D, SET_DEPTH_TEST, 0);
                }
                if state.ds.depth_write_enable {
                    pb.mthd1(SUBCH_3D, SET_DEPTH_WRITE, 0);
                }
                if state.ds.stencil_test_enable {
                    pb.mthd1(SUBCH_3D, SET_STENCIL_TEST, 0);
                }
                if state.ds.two_sided_stencil {
                    pb.mthd1(SUBCH_3D, SET_TWO_SIDED_STENCIL_TEST, 0);
                }
                state.ds = disabled;
            }
        } else if !state.ds_valid || state.ds != *target {
            set_depth_stencil_state(
                pb,
                target.depth_test_enable,
                target.depth_write_enable,
                target.depth_compare_func,
                target.stencil_test_enable,
                target.two_sided_stencil,
                target.stencil_ref_front,
                target.stencil_ref_back,
                target.front,
                target.back,
            );
            state.ds = *target;
            state.ds_valid = true;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_viewport_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        znear: f32,
        zfar: f32,
    ) {
        let bits = [
            x.to_bits(),
            y.to_bits(),
            width.to_bits(),
            height.to_bits(),
            znear.to_bits(),
            zfar.to_bits(),
        ];
        if !state.viewport_valid || state.viewport != bits {
            set_viewport(pb, x, y, width, height, znear, zfar);
            state.viewport = bits;
            state.viewport_valid = true;
            // set_viewport writes SET_VIEWPORT_CLIP_CONTROL to default clip mode (0).
            state.depth_clip_mode = 0;
            state.depth_clip_valid = true;
        }
    }

    pub fn set_scissor_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) {
        let rect = [x, y, width, height];
        if !state.scissor_valid || state.scissor != rect {
            set_scissor(pb, x, y, width, height);
            state.scissor = rect;
            state.scissor_valid = true;
        }
    }

    pub fn bind_vertex_streams_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        streams: &[VertexStreamSpec],
    ) {
        let sc = streams.len().min(32);
        for i in 0..32usize {
            let bit = 1u32 << i;
            let active = i < sc && streams[i].va != 0 && streams[i].stride > 0 && streams[i].size_bytes > 0;
            if active {
                let s = streams[i];
                if (state.stream_active_mask & bit) == 0 || state.streams[i] != s {
                    bind_vertex_stream(pb, i as u32, s.va, s.stride, s.divisor);
                    set_vertex_stream_size(pb, i as u32, s.size_bytes);
                    state.streams[i] = s;
                    state.stream_active_mask |= bit;
                }
            } else if (state.stream_active_mask & bit) != 0 {
                pb.mthd1(SUBCH_3D, SET_VERTEX_STREAM_A_FORMAT_BASE + (i as u32) * 16, 0);
                set_vertex_stream_size(pb, i as u32, 0);
                state.streams[i] = VertexStreamSpec::new();
                state.stream_active_mask &= !bit;
            }
        }
    }

    /// Update vertex attributes `(location, packed_format)` and explicitly emit
    /// `VERTEX_ATTRIB_INACTIVE` (`SOURCE_INACTIVE`) for any previously-active attribute
    /// that is no longer present in `attribs`.
    pub fn bind_vertex_attribs_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        attribs: &[(u32, u32)],
    ) {
        let mut desired = [VERTEX_ATTRIB_INACTIVE; 16];
        for &(loc, packed_fmt) in attribs {
            if loc < 16 {
                desired[loc as usize] = packed_fmt;
            }
        }
        for (loc, &want) in desired.iter().enumerate() {
            let bit = 1u32 << loc;
            let cur = if (state.attrib_active_mask & bit) != 0 {
                state.attribs[loc]
            } else {
                VERTEX_ATTRIB_INACTIVE
            };
            if cur != want {
                set_vertex_attrib(pb, loc as u32, want);
                if want == VERTEX_ATTRIB_INACTIVE {
                    state.attrib_active_mask &= !bit;
                    state.attribs[loc] = 0;
                } else {
                    state.attrib_active_mask |= bit;
                    state.attribs[loc] = want;
                }
            }
        }
    }

    pub fn invalidate_tic_cache_no_wfi(pb: &mut PushBuf) {
        pb.mthd1(SUBCH_3D, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 0);
        pb.mthd1(SUBCH_3D, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0);
    }

    pub fn invalidate_tsc_cache_no_wfi(pb: &mut PushBuf) {
        pb.mthd1(SUBCH_3D, INVALIDATE_SAMPLER_CACHE_NO_WFI, 0);
    }

    /// Bind TIC/TSC pools only when the pool base/limit changed, and invalidate only the
    /// cache whose generation counter actually advanced since the previous draw in the batch.
    pub fn bind_tex_pools_cached(
        pb: &mut PushBuf,
        state: &mut GrBatchState,
        tic_pool_va: u64,
        max_tic_idx: u32,
        tic_gen: u64,
        tsc_pool_va: u64,
        max_tsc_idx: u32,
        tsc_gen: u64,
    ) {
        assert_eq!(tic_pool_va & 0xFFF, 0, "TIC pool VA must be 4K aligned");
        assert_eq!(tsc_pool_va & 0xFFF, 0, "TSC pool VA must be 4K aligned");
        let tic_pool_changed = state.tic_pool_va != tic_pool_va || state.tic_max_index != max_tic_idx;
        let tsc_pool_changed = state.tsc_pool_va != tsc_pool_va || state.tsc_max_index != max_tsc_idx;
        let tic_dirty = tic_pool_changed || state.tic_gen != tic_gen || state.compute_since_3d;
        let tsc_dirty = tsc_pool_changed || state.tsc_gen != tsc_gen || state.compute_since_3d;
        if tic_pool_changed {
            pb.inc(
                SUBCH_3D,
                SET_TEX_HEADER_POOL_A,
                &[(tic_pool_va >> 32) as u32, tic_pool_va as u32, max_tic_idx],
            );
            state.tic_pool_va = tic_pool_va;
            state.tic_max_index = max_tic_idx;
        }
        if tic_dirty {
            invalidate_tic_cache_no_wfi(pb);
            state.tic_gen = tic_gen;
        }
        if tsc_pool_changed {
            pb.inc(
                SUBCH_3D,
                SET_TEX_SAMPLER_POOL_A,
                &[(tsc_pool_va >> 32) as u32, tsc_pool_va as u32, max_tsc_idx],
            );
            state.tsc_pool_va = tsc_pool_va;
            state.tsc_max_index = max_tsc_idx;
        }
        if tsc_dirty {
            invalidate_tsc_cache_no_wfi(pb);
            state.tsc_gen = tsc_gen;
        }
    }

    pub fn bind_tex_pools(
        pb: &mut PushBuf,
        tic_pool_va: u64,
        max_tic_idx: u32,
        tsc_pool_va: u64,
        max_tsc_idx: u32,
    ) {
        assert_eq!(tic_pool_va & 0xFFF, 0, "TIC pool VA must be 4K aligned");
        assert_eq!(tsc_pool_va & 0xFFF, 0, "TSC pool VA must be 4K aligned");
        pb.inc(
            SUBCH_3D,
            SET_TEX_HEADER_POOL_A,
            &[(tic_pool_va >> 32) as u32, tic_pool_va as u32, max_tic_idx],
        );
        pb.mthd1(SUBCH_3D, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 0);
        pb.inc(
            SUBCH_3D,
            SET_TEX_SAMPLER_POOL_A,
            &[(tsc_pool_va >> 32) as u32, tsc_pool_va as u32, max_tsc_idx],
        );
        pb.mthd1(SUBCH_3D, INVALIDATE_SAMPLER_CACHE_NO_WFI, 0);
        pb.mthd1(SUBCH_3D, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, 0);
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

    pub fn set_single_ct_write_control(pb: &mut PushBuf, enabled: bool) {
        pb.mthd1(SUBCH_3D, SET_SINGLE_CT_WRITE_CONTROL, if enabled { 1 } else { 0 });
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
        pb.mthd1(SUBCH_3D, SET_DA_PRIMITIVE_RESTART, 0);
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
        let restart_en = if (topology & 0xFFFF) == BEGIN_OP_LINE_STRIP
            || (topology & 0xFFFF) == BEGIN_OP_TRIANGLE_STRIP
        {
            1u32
        } else {
            0u32
        };
        let restart_idx = if index_format == 1 { 0xFFFFu32 } else { 0xFFFF_FFFFu32 };
        pb.mthd1(SUBCH_3D, SET_DA_PRIMITIVE_RESTART, restart_en);
        pb.mthd1(SUBCH_3D, SET_DA_PRIMITIVE_RESTART_INDEX, restart_idx);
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

    /// Release 64-bit 3D semaphore, then host WFI + `NON_STALL_INTERRUPT` to wake kernel waiters.
    /// `NVC56F_SET_REFERENCE` already acts as WFI + SYS_MEMBAR on Ampere (`nvk`), so a single
    /// trailing `WFI(SCOPE_ALL)` suffices to ensure the 64-bit semaphore write lands before the IRQ.
    pub fn semaphore_release_64_notify(pb: &mut PushBuf, sem_va: u64, value: u64) {
        gpfifo::set_reference(pb, SUBCH_3D, 0);
        semaphore_release_64(pb, sem_va, value);
        gpfifo::wfi(pb, SUBCH_3D, true);
        gpfifo::non_stall_interrupt(pb, SUBCH_3D);
    }
}

/// Hardware TMU descriptor encoders (`TIC` & `TSC`) and `TuringColor2D` GOB packer.
/// Bitfields match pinned Mesa `85fda3b36405` `clb097tex.h`, `clc097tex.h`, `clcb97tex.h`,
/// `clb197tex.h`, `nil/descriptor.rs`, and `nil/copy.rs`.
pub mod tex {
    pub const HOPPER_A: u32 = 0xCB97;

    pub const TEX_KIND_1D_BUFFER: u32 = 0;
    pub const TEX_KIND_2D_PITCH: u32 = 1;
    pub const TEX_KIND_BLOCKLINEAR: u32 = 2;

    pub const NV_TEX_TYPE_ONE_D: u32 = 0;
    pub const NV_TEX_TYPE_TWO_D: u32 = 1;
    pub const NV_TEX_TYPE_THREE_D: u32 = 2;
    pub const NV_TEX_TYPE_CUBEMAP: u32 = 3;
    pub const NV_TEX_TYPE_ONE_D_ARRAY: u32 = 4;
    pub const NV_TEX_TYPE_TWO_D_ARRAY: u32 = 5;
    pub const NV_TEX_TYPE_ONE_D_BUFFER: u32 = 6;
    pub const NV_TEX_TYPE_TWO_D_NO_MIPMAP: u32 = 7;
    pub const NV_TEX_TYPE_CUBEMAP_ARRAY: u32 = 8;

    // Shared NVB097/NVCB97 TEXHEAD_BL_COMPONENTS_SIZES_* codes.
    const COMP_R32_G32_B32_A32: u32 = 0x01;
    const COMP_R16_G16_B16_A16: u32 = 0x03;
    const COMP_R32_G32: u32 = 0x04;
    const COMP_R32_B24G8: u32 = 0x05;
    const COMP_A8B8G8R8: u32 = 0x08;
    const COMP_A2B10G10R10: u32 = 0x09;
    const COMP_R16_G16: u32 = 0x0c;
    const COMP_G8R24: u32 = 0x0d;
    const COMP_R32: u32 = 0x0f;
    const COMP_BC6H_SF16: u32 = 0x10;
    const COMP_BC6H_UF16: u32 = 0x11;
    const COMP_A4B4G4R4: u32 = 0x12;
    const COMP_A5B5G5R1: u32 = 0x13;
    const COMP_A1B5G5R5: u32 = 0x14;
    const COMP_B5G6R5: u32 = 0x15;
    const COMP_BC7U: u32 = 0x17;
    const COMP_G8R8: u32 = 0x18;
    const COMP_R16: u32 = 0x1b;
    const COMP_R8: u32 = 0x1d;
    const COMP_E5B9G9R9: u32 = 0x20;
    const COMP_BF10GF11RF11: u32 = 0x21;
    const COMP_DXT1: u32 = 0x24;
    const COMP_DXT23: u32 = 0x25;
    const COMP_DXT45: u32 = 0x26;
    const COMP_DXN1: u32 = 0x27;
    const COMP_DXN2: u32 = 0x28;
    const COMP_S8Z24: u32 = 0x2b;
    const COMP_ZF32: u32 = 0x2f;
    const COMP_ZF32_X24S8: u32 = 0x30;
    const COMP_Z16: u32 = 0x3a;

    // Shared TEXHEAD source codes.
    const SRC_ZERO: u32 = 0;
    const SRC_R: u32 = 2;
    const SRC_G: u32 = 3;
    const SRC_B: u32 = 4;
    const SRC_A: u32 = 5;
    const SRC_ONE_INT: u32 = 6;
    const SRC_ONE_FLOAT: u32 = 7;

    // NVB097 per-component data types.
    const B097_SNORM: u32 = 1;
    const B097_UNORM: u32 = 2;
    const B097_SINT: u32 = 3;
    const B097_UINT: u32 = 4;
    const B097_FLOAT: u32 = 7;

    // NVCB97 unified V2 data types.
    const CB97_UNORM: u32 = 0;
    const CB97_SNORM: u32 = 1;
    const CB97_FLOAT: u32 = 2;
    const CB97_UINT: u32 = 6;
    const CB97_SINT: u32 = 7;
    const CB97_ZS: u32 = 8;
    const CB97_ZFS: u32 = 10;

    #[inline]
    pub fn set_bits(words: &mut [u32; 8], lo: usize, hi_incl: usize, val: u64) {
        let mut bit = lo;
        let mut rem = val;
        while bit <= hi_incl {
            let w = bit / 32;
            let b = bit % 32;
            let take = (hi_incl - bit + 1).min(32 - b);
            let mask = if take == 32 { u32::MAX } else { (1u32 << take) - 1 };
            words[w] = (words[w] & !(mask << b)) | (((rem as u32) & mask) << b);
            rem = if take == 32 { 0 } else { rem >> take };
            bit += take;
        }
    }

    #[inline]
    pub fn get_bits(words: &[u32; 8], lo: usize, hi_incl: usize) -> u64 {
        let mut bit = lo;
        let mut out = 0u64;
        let mut shift = 0usize;
        while bit <= hi_incl {
            let w = bit / 32;
            let b = bit % 32;
            let take = (hi_incl - bit + 1).min(32 - b);
            let mask = if take == 32 { u32::MAX } else { (1u32 << take) - 1 };
            out |= (((words[w] >> b) & mask) as u64) << shift;
            shift += take;
            bit += take;
        }
        out
    }

    #[derive(Clone, Copy, Debug)]
    pub struct TscParams {
        pub addr_u: u32,
        pub addr_v: u32,
        pub addr_w: u32,
        pub min_filter: u32,
        pub mag_filter: u32,
        pub mip_filter: u32,
        pub max_anisotropy: u32,
        pub normalized_coords: u32,
        pub compare_enable: u32,
        pub compare_func: u32,
        pub border_color: u32,
        pub lod_min_clamp: f32,
        pub lod_max_clamp: f32,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct TicParams {
        pub class_3d: u32,
        pub mtl_pixel_format: u32,
        pub tex_kind: u32,
        pub nv_tex_type: u32,
        pub gpu_va: u64,
        pub pitch_bytes: u32,
        pub width: u32,
        pub height: u32,
        pub depth_or_layers: u32,
        pub base_mip: u32,
        pub num_mips: u32,
        pub total_image_mips: u32,
        pub swizzle12: u32,
        pub sample_count: u32,
        pub gob_h_log2: u32,
        pub gob_d_log2: u32,
    }

    #[derive(Clone, Copy)]
    struct FmtInfo {
        comp: u32,
        b097_ty: [u32; 4],
        cb97_ty: u32,
        src: [u32; 4],
        is_srgb: bool,
        is_int: bool,
        is_depth: bool,
    }

    const fn same_ty(comp: u32, bty: u32, cty: u32, src: [u32; 4], srgb: bool, is_int: bool) -> FmtInfo {
        FmtInfo { comp, b097_ty: [bty, bty, bty, bty], cb97_ty: cty, src, is_srgb: srgb, is_int, is_depth: false }
    }

    fn mtl_format_info(mtl_fmt: u32) -> FmtInfo {
        let rgba_f = [SRC_R, SRC_G, SRC_B, SRC_A];
        let bgra_f = [SRC_B, SRC_G, SRC_R, SRC_A];
        let r001_f = [SRC_R, SRC_ZERO, SRC_ZERO, SRC_ONE_FLOAT];
        let r001_i = [SRC_R, SRC_ZERO, SRC_ZERO, SRC_ONE_INT];
        let rg01_f = [SRC_R, SRC_G, SRC_ZERO, SRC_ONE_FLOAT];
        let rg01_i = [SRC_R, SRC_G, SRC_ZERO, SRC_ONE_INT];
        let rgb1_f = [SRC_R, SRC_G, SRC_B, SRC_ONE_FLOAT];
        let rgb1_i = [SRC_R, SRC_G, SRC_B, SRC_ONE_INT];
        match mtl_fmt {
            // A8Unorm
            1 => same_ty(COMP_R8, B097_UNORM, CB97_UNORM, [SRC_ZERO, SRC_ZERO, SRC_ZERO, SRC_R], false, false),
            // R8
            10 => same_ty(COMP_R8, B097_UNORM, CB97_UNORM, r001_f, false, false),
            11 => same_ty(COMP_R8, B097_UNORM, CB97_UNORM, r001_f, true, false),
            12 => same_ty(COMP_R8, B097_SNORM, CB97_SNORM, r001_f, false, false),
            13 => same_ty(COMP_R8, B097_UINT, CB97_UINT, r001_i, false, true),
            14 => same_ty(COMP_R8, B097_SINT, CB97_SINT, r001_i, false, true),
            // R16
            20 => same_ty(COMP_R16, B097_UNORM, CB97_UNORM, r001_f, false, false),
            22 => same_ty(COMP_R16, B097_SNORM, CB97_SNORM, r001_f, false, false),
            23 => same_ty(COMP_R16, B097_UINT, CB97_UINT, r001_i, false, true),
            24 => same_ty(COMP_R16, B097_SINT, CB97_SINT, r001_i, false, true),
            25 => same_ty(COMP_R16, B097_FLOAT, CB97_FLOAT, r001_f, false, false),
            // RG8
            30 => same_ty(COMP_G8R8, B097_UNORM, CB97_UNORM, rg01_f, false, false),
            31 => same_ty(COMP_G8R8, B097_UNORM, CB97_UNORM, rg01_f, true, false),
            32 => same_ty(COMP_G8R8, B097_SNORM, CB97_SNORM, rg01_f, false, false),
            33 => same_ty(COMP_G8R8, B097_UINT, CB97_UINT, rg01_i, false, true),
            34 => same_ty(COMP_G8R8, B097_SINT, CB97_SINT, rg01_i, false, true),
            // Packed 16-bit
            40 => same_ty(COMP_B5G6R5, B097_UNORM, CB97_UNORM, [SRC_B, SRC_G, SRC_R, SRC_ONE_FLOAT], false, false),
            41 => same_ty(COMP_A5B5G5R1, B097_UNORM, CB97_UNORM, [SRC_A, SRC_B, SRC_G, SRC_R], false, false),
            42 => same_ty(COMP_A4B4G4R4, B097_UNORM, CB97_UNORM, [SRC_A, SRC_B, SRC_G, SRC_R], false, false),
            43 => same_ty(COMP_A1B5G5R5, B097_UNORM, CB97_UNORM, bgra_f, false, false),
            // R32
            53 => same_ty(COMP_R32, B097_UINT, CB97_UINT, r001_i, false, true),
            54 => same_ty(COMP_R32, B097_SINT, CB97_SINT, r001_i, false, true),
            55 => same_ty(COMP_R32, B097_FLOAT, CB97_FLOAT, r001_f, false, false),
            // RG16
            60 => same_ty(COMP_R16_G16, B097_UNORM, CB97_UNORM, rg01_f, false, false),
            62 => same_ty(COMP_R16_G16, B097_SNORM, CB97_SNORM, rg01_f, false, false),
            63 => same_ty(COMP_R16_G16, B097_UINT, CB97_UINT, rg01_i, false, true),
            64 => same_ty(COMP_R16_G16, B097_SINT, CB97_SINT, rg01_i, false, true),
            65 => same_ty(COMP_R16_G16, B097_FLOAT, CB97_FLOAT, rg01_f, false, false),
            // RGBA8
            70 => same_ty(COMP_A8B8G8R8, B097_UNORM, CB97_UNORM, rgba_f, false, false),
            71 => same_ty(COMP_A8B8G8R8, B097_UNORM, CB97_UNORM, rgba_f, true, false),
            72 => same_ty(COMP_A8B8G8R8, B097_SNORM, CB97_SNORM, rgba_f, false, false),
            73 => same_ty(COMP_A8B8G8R8, B097_UINT, CB97_UINT, rgba_f, false, true),
            74 => same_ty(COMP_A8B8G8R8, B097_SINT, CB97_SINT, rgba_f, false, true),
            // BGRA8
            80 => same_ty(COMP_A8B8G8R8, B097_UNORM, CB97_UNORM, bgra_f, false, false),
            81 => same_ty(COMP_A8B8G8R8, B097_UNORM, CB97_UNORM, bgra_f, true, false),
            // Packed 32-bit
            90 => same_ty(COMP_A2B10G10R10, B097_UNORM, CB97_UNORM, rgba_f, false, false),
            91 => same_ty(COMP_A2B10G10R10, B097_UINT, CB97_UINT, rgba_f, false, true),
            92 => same_ty(COMP_BF10GF11RF11, B097_FLOAT, CB97_FLOAT, rgb1_f, false, false),
            93 => same_ty(COMP_E5B9G9R9, B097_FLOAT, CB97_FLOAT, rgb1_f, false, false),
            94 => same_ty(COMP_A2B10G10R10, B097_UNORM, CB97_UNORM, bgra_f, false, false),
            // RG32
            103 => same_ty(COMP_R32_G32, B097_UINT, CB97_UINT, rg01_i, false, true),
            104 => same_ty(COMP_R32_G32, B097_SINT, CB97_SINT, rg01_i, false, true),
            105 => same_ty(COMP_R32_G32, B097_FLOAT, CB97_FLOAT, rg01_f, false, false),
            // RGBA16
            110 => same_ty(COMP_R16_G16_B16_A16, B097_UNORM, CB97_UNORM, rgba_f, false, false),
            112 => same_ty(COMP_R16_G16_B16_A16, B097_SNORM, CB97_SNORM, rgba_f, false, false),
            113 => same_ty(COMP_R16_G16_B16_A16, B097_UINT, CB97_UINT, rgba_f, false, true),
            114 => same_ty(COMP_R16_G16_B16_A16, B097_SINT, CB97_SINT, rgba_f, false, true),
            115 => same_ty(COMP_R16_G16_B16_A16, B097_FLOAT, CB97_FLOAT, rgba_f, false, false),
            // RGBA32
            123 => same_ty(COMP_R32_G32_B32_A32, B097_UINT, CB97_UINT, rgba_f, false, true),
            124 => same_ty(COMP_R32_G32_B32_A32, B097_SINT, CB97_SINT, rgba_f, false, true),
            125 => same_ty(COMP_R32_G32_B32_A32, B097_FLOAT, CB97_FLOAT, rgba_f, false, false),
            // BC1..BC7
            130 => same_ty(COMP_DXT1, B097_UNORM, CB97_UNORM, rgba_f, false, false),
            131 => same_ty(COMP_DXT1, B097_UNORM, CB97_UNORM, rgba_f, true, false),
            132 => same_ty(COMP_DXT23, B097_UNORM, CB97_UNORM, rgba_f, false, false),
            133 => same_ty(COMP_DXT23, B097_UNORM, CB97_UNORM, rgba_f, true, false),
            134 => same_ty(COMP_DXT45, B097_UNORM, CB97_UNORM, rgba_f, false, false),
            135 => same_ty(COMP_DXT45, B097_UNORM, CB97_UNORM, rgba_f, true, false),
            140 => same_ty(COMP_DXN1, B097_UNORM, CB97_UNORM, r001_f, false, false),
            141 => same_ty(COMP_DXN1, B097_SNORM, CB97_SNORM, r001_f, false, false),
            142 => same_ty(COMP_DXN2, B097_UNORM, CB97_UNORM, rg01_f, false, false),
            143 => same_ty(COMP_DXN2, B097_SNORM, CB97_SNORM, rg01_f, false, false),
            150 => same_ty(COMP_BC6H_SF16, B097_FLOAT, CB97_FLOAT, rgb1_f, false, false),
            151 => same_ty(COMP_BC6H_UF16, B097_FLOAT, CB97_FLOAT, rgb1_f, false, false),
            152 => same_ty(COMP_BC7U, B097_UNORM, CB97_UNORM, rgba_f, false, false),
            153 => same_ty(COMP_BC7U, B097_UNORM, CB97_UNORM, rgba_f, true, false),
            // Depth / Stencil
            250 => FmtInfo { comp: COMP_Z16, b097_ty: [B097_UNORM; 4], cb97_ty: CB97_UNORM, src: r001_f, is_srgb: false, is_int: false, is_depth: true },
            252 => FmtInfo { comp: COMP_ZF32, b097_ty: [B097_FLOAT; 4], cb97_ty: CB97_FLOAT, src: r001_f, is_srgb: false, is_int: false, is_depth: true },
            253 => same_ty(COMP_R8, B097_UINT, CB97_UINT, r001_i, false, true),
            255 => FmtInfo { comp: COMP_S8Z24, b097_ty: [B097_UNORM, B097_UINT, B097_UNORM, B097_UNORM], cb97_ty: CB97_ZS, src: r001_f, is_srgb: false, is_int: false, is_depth: true },
            260 => FmtInfo { comp: COMP_ZF32_X24S8, b097_ty: [B097_FLOAT, B097_UINT, B097_FLOAT, B097_FLOAT], cb97_ty: CB97_ZFS, src: r001_f, is_srgb: false, is_int: false, is_depth: true },
            261 => same_ty(COMP_G8R24, B097_UINT, CB97_UINT, [SRC_G, SRC_ZERO, SRC_ZERO, SRC_ONE_INT], false, true),
            262 => same_ty(COMP_R32_B24G8, B097_UINT, CB97_UINT, [SRC_G, SRC_ZERO, SRC_ZERO, SRC_ONE_INT], false, true),
            // Apple internal 4-channel padded RGB formats (RGBA storage, alpha forced to 1).
            300 => same_ty(COMP_A8B8G8R8, B097_UNORM, CB97_UNORM, rgb1_f, false, false),
            301 => same_ty(COMP_A8B8G8R8, B097_UNORM, CB97_UNORM, rgb1_f, true, false),
            302 => same_ty(COMP_A8B8G8R8, B097_SNORM, CB97_SNORM, rgb1_f, false, false),
            303 => same_ty(COMP_A8B8G8R8, B097_UINT, CB97_UINT, rgb1_i, false, true),
            304 => same_ty(COMP_A8B8G8R8, B097_SINT, CB97_SINT, rgb1_i, false, true),
            313 => same_ty(COMP_R16_G16_B16_A16, B097_UINT, CB97_UINT, rgb1_i, false, true),
            314 => same_ty(COMP_R16_G16_B16_A16, B097_SINT, CB97_SINT, rgb1_i, false, true),
            315 => same_ty(COMP_R16_G16_B16_A16, B097_FLOAT, CB97_FLOAT, rgb1_f, false, false),
            323 => same_ty(COMP_R32_G32_B32_A32, B097_UINT, CB97_UINT, rgb1_i, false, true),
            324 => same_ty(COMP_R32_G32_B32_A32, B097_SINT, CB97_SINT, rgb1_i, false, true),
            325 => same_ty(COMP_R32_G32_B32_A32, B097_FLOAT, CB97_FLOAT, rgb1_f, false, false),
            // Extended-range XR10 (552..555) are physically backed by linear RGBA16Float
            // (0-ULP bit-exact range [-0.753, +1.251]); BGR10_XR (554/555) forces alpha=1.0.
            // 550/551 (RGB10A8_2P_XR10) keep legacy 10-bit A2B10G10R10 plane-0 mapping.
            552 | 553 => same_ty(COMP_R16_G16_B16_A16, B097_FLOAT, CB97_FLOAT, rgba_f, false, false),
            554 | 555 => same_ty(COMP_R16_G16_B16_A16, B097_FLOAT, CB97_FLOAT, rgb1_f, false, false),
            550 | 551 => same_ty(COMP_A2B10G10R10, B097_UNORM, CB97_UNORM, bgra_f, false, false),
            _ => same_ty(COMP_A8B8G8R8, B097_UNORM, CB97_UNORM, bgra_f, false, false),
        }
    }

    fn compose_swizzle(fmt: &FmtInfo, swiz12: u32) -> [u32; 4] {
        let s = if swiz12 == 0 { 0x688 } else { swiz12 & 0xFFF };
        let one = if fmt.is_int { SRC_ONE_INT } else { SRC_ONE_FLOAT };
        let mut out = [SRC_ZERO; 4];
        for i in 0..4usize {
            let code = (s >> (i * 3)) & 7;
            out[i] = match code {
                0..=3 => {
                    let b = fmt.src[code as usize];
                    if b == SRC_ONE_FLOAT || b == SRC_ONE_INT { one } else { b }
                }
                4 => SRC_ZERO,
                5 => one,
                _ => fmt.src[i],
            };
        }
        out
    }

    fn map_mtl_addr(mode: u32) -> u32 {
        match mode {
            0 => 2, // ClampToEdge -> CLAMP_TO_EDGE
            1 => 5, // MirrorClampToEdge -> MIRROR_ONCE_CLAMP_TO_EDGE
            2 => 0, // Repeat -> WRAP
            3 => 1, // MirrorRepeat -> MIRROR
            4 => 3, // ClampToZero -> BORDER (forced transparent black)
            5 => 3, // ClampToBorderColor -> BORDER
            _ => 2,
        }
    }

    fn map_max_aniso(aniso: u32) -> u32 {
        if aniso <= 1 { 0 }
        else if aniso <= 2 { 1 }
        else if aniso <= 4 { 2 }
        else if aniso <= 6 { 3 }
        else if aniso <= 8 { 4 }
        else if aniso <= 10 { 5 }
        else if aniso <= 12 { 6 }
        else { 7 }
    }

    fn map_ms_count(samples: u32) -> u32 {
        match samples {
            2 => 1, // 2x1
            4 => 3, // 2x2
            8 => 5, // 4x2
            16 => 6, // 4x4
            _ => 0, // 1x1
        }
    }

    pub fn encode_tsc(p: &TscParams) -> [u32; 8] {
        let mut w = [0u32; 8];
        let au = map_mtl_addr(p.addr_u);
        let av = map_mtl_addr(p.addr_v);
        let aw = map_mtl_addr(p.addr_w);
        set_bits(&mut w, 0, 2, au as u64);
        set_bits(&mut w, 3, 5, av as u64);
        set_bits(&mut w, 6, 8, aw as u64);
        if p.compare_enable != 0 {
            set_bits(&mut w, 9, 9, 1);
            set_bits(&mut w, 10, 12, (p.compare_func & 7) as u64);
        }
        set_bits(&mut w, 13, 13, 1); // S_R_G_B_CONVERSION
        let aniso_hw = map_max_aniso(p.max_anisotropy);
        set_bits(&mut w, 20, 22, aniso_hw as u64);

        let mag = if p.mag_filter != 0 { 2u32 } else { 1u32 };
        let min = if p.max_anisotropy > 1 && p.min_filter != 0 && p.mip_filter == 2 {
            3u32 // MIN_ANISO
        } else if p.min_filter != 0 {
            2u32
        } else {
            1u32
        };
        let mip = match p.mip_filter {
            1 => 2u32, // MIP_POINT
            2 => 3u32, // MIP_LINEAR
            _ => 1u32, // MIP_NONE
        };
        set_bits(&mut w, 32, 34, mag as u64);
        set_bits(&mut w, 36, 37, min as u64);
        set_bits(&mut w, 38, 39, mip as u64);
        set_bits(&mut w, 40, 41, 2); // AUTO_SPAN_SEAM
        set_bits(&mut w, 57, 57, if p.normalized_coords != 0 { 0 } else { 1 });

        let min_lod = (p.lod_min_clamp.clamp(0.0, 15.996) * 256.0).round() as u32 & 0xFFF;
        let max_lod = (p.lod_max_clamp.clamp(0.0, 15.996) * 256.0).round() as u32 & 0xFFF;
        set_bits(&mut w, 64, 75, min_lod as u64);
        set_bits(&mut w, 76, 87, max_lod as u64);

        let force_zero = p.addr_u == 4 || p.addr_v == 4 || p.addr_w == 4;
        let border_rgba: [f32; 4] = if force_zero || p.border_color == 0 {
            [0.0, 0.0, 0.0, 0.0]
        } else if p.border_color == 1 {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };
        let sr = if border_rgba[0] > 0.5 { 0xFFu64 } else { 0u64 };
        let sg = if border_rgba[1] > 0.5 { 0xFFu64 } else { 0u64 };
        let sb = if border_rgba[2] > 0.5 { 0xFFu64 } else { 0u64 };
        set_bits(&mut w, 88, 95, sr);
        set_bits(&mut w, 108, 115, sg);
        set_bits(&mut w, 116, 123, sb);
        w[4] = border_rgba[0].to_bits();
        w[5] = border_rgba[1].to_bits();
        w[6] = border_rgba[2].to_bits();
        w[7] = border_rgba[3].to_bits();
        w
    }

    pub fn encode_null_tic(class_3d: u32, zero_page_va: u64) -> [u32; 8] {
        let mut w = [0u32; 8];
        if class_3d >= HOPPER_A {
            set_bits(&mut w, 9, 31, (zero_page_va >> 9) & 0x7F_FFFF);
            set_bits(&mut w, 32, 56, (zero_page_va >> 32) & 0x1FF_FFFF);
            set_bits(&mut w, 96, 98, SRC_ZERO as u64);
            set_bits(&mut w, 99, 101, SRC_ZERO as u64);
            set_bits(&mut w, 102, 104, SRC_ZERO as u64);
            set_bits(&mut w, 105, 107, SRC_ZERO as u64);
            set_bits(&mut w, 108, 111, CB97_UNORM as u64);
            set_bits(&mut w, 112, 118, COMP_R8 as u64);
            set_bits(&mut w, 124, 127, 3); // SELECT_BLOCKLINEAR_V2
            set_bits(&mut w, 145, 145, 1); // NORMALIZED_COORDS
            set_bits(&mut w, 150, 153, NV_TEX_TYPE_TWO_D_ARRAY as u64);
            set_bits(&mut w, 156, 156, 1); // BORDER_SOURCE = BORDER_COLOR
            set_bits(&mut w, 224, 227, 1); // RES_VIEW_MIN_MIP_LEVEL = 1
            set_bits(&mut w, 228, 231, 0); // RES_VIEW_MAX_MIP_LEVEL = 0
            set_bits(&mut w, 248, 255, 0x80);
        } else {
            set_bits(&mut w, 0, 6, COMP_R8 as u64);
            set_bits(&mut w, 7, 9, B097_UNORM as u64);
            set_bits(&mut w, 10, 12, B097_UNORM as u64);
            set_bits(&mut w, 13, 15, B097_UNORM as u64);
            set_bits(&mut w, 16, 18, B097_UNORM as u64);
            set_bits(&mut w, 41, 63, (zero_page_va >> 9) & 0x7F_FFFF);
            set_bits(&mut w, 64, 79, (zero_page_va >> 32) & 0xFFFF);
            set_bits(&mut w, 85, 87, 3); // SELECT_BLOCKLINEAR
            set_bits(&mut w, 144, 146, 4); // RESERVED4A
            set_bits(&mut w, 151, 154, NV_TEX_TYPE_TWO_D_ARRAY as u64);
            set_bits(&mut w, 157, 159, 7); // BORDER_SAMPLER_COLOR
            set_bits(&mut w, 191, 191, 1); // NORMALIZED_COORDS
            set_bits(&mut w, 224, 227, 1); // RES_VIEW_MIN_MIP_LEVEL = 1
            set_bits(&mut w, 228, 231, 0); // RES_VIEW_MAX_MIP_LEVEL = 0
            set_bits(&mut w, 248, 255, 0x80); // RESERVED7Y
        }
        w
    }

    pub fn encode_tic(p: &TicParams) -> [u32; 8] {
        let mut w = [0u32; 8];
        let fmt = mtl_format_info(p.mtl_pixel_format);
        let src = compose_swizzle(&fmt, p.swizzle12);
        let width = p.width.max(1);
        let height = p.height.max(1);
        let depth = p.depth_or_layers.max(1);
        let total_mips = p.total_image_mips.max(1);
        let base_mip = p.base_mip.min(total_mips - 1);
        let num_mips = p.num_mips.max(1).min(total_mips - base_mip);

        if p.class_3d >= HOPPER_A {
            set_bits(&mut w, 96, 98, src[0] as u64);
            set_bits(&mut w, 99, 101, src[1] as u64);
            set_bits(&mut w, 102, 104, src[2] as u64);
            set_bits(&mut w, 105, 107, src[3] as u64);
            set_bits(&mut w, 108, 111, fmt.cb97_ty as u64);
            set_bits(&mut w, 112, 118, fmt.comp as u64);
            if p.tex_kind == TEX_KIND_1D_BUFFER {
                set_bits(&mut w, 0, 31, p.gpu_va & 0xFFFF_FFFF);
                set_bits(&mut w, 32, 63, (p.gpu_va >> 32) & 0xFFFF_FFFF);
                set_bits(&mut w, 64, 95, (width - 1) as u64);
                set_bits(&mut w, 124, 127, 5); // SELECT_ONE_D_RAW_TYPED
                return w;
            }
            if p.tex_kind == TEX_KIND_2D_PITCH {
                set_bits(&mut w, 5, 31, (p.gpu_va >> 5) & 0x07FF_FFFF);
                set_bits(&mut w, 32, 56, (p.gpu_va >> 32) & 0x1FF_FFFF);
                set_bits(&mut w, 64, 80, (p.pitch_bytes >> 5) as u64 & 0x1_FFFF);
                set_bits(&mut w, 81, 81, 1); // LOD_ANISO_QUALITY2
                set_bits(&mut w, 82, 82, 1); // LOD_ANISO_QUALITY
                set_bits(&mut w, 83, 83, 1); // LOD_ISO_QUALITY
                set_bits(&mut w, 91, 91, if fmt.is_depth { 1 } else { 0 });
                set_bits(&mut w, 92, 95, 0); // MAX_MIP_LEVEL = 0
                set_bits(&mut w, 124, 127, 2); // SELECT_PITCH_V2
                set_bits(&mut w, 150, 153, NV_TEX_TYPE_TWO_D_NO_MIPMAP as u64);
            } else {
                set_bits(&mut w, 9, 31, (p.gpu_va >> 9) & 0x7F_FFFF);
                set_bits(&mut w, 32, 56, (p.gpu_va >> 32) & 0x1FF_FFFF);
                set_bits(&mut w, 67, 69, (p.gob_h_log2 & 7) as u64);
                set_bits(&mut w, 70, 72, (p.gob_d_log2 & 7) as u64);
                set_bits(&mut w, 80, 80, 1); // LOD_ANISO_QUALITY2
                set_bits(&mut w, 81, 81, 1); // LOD_ANISO_QUALITY
                set_bits(&mut w, 82, 82, 1); // LOD_ISO_QUALITY
                set_bits(&mut w, 91, 91, if fmt.is_depth { 1 } else { 0 });
                let max_mip = if p.nv_tex_type != NV_TEX_TYPE_THREE_D && depth == 1 && base_mip == 0 && num_mips == 1 {
                    0
                } else {
                    total_mips - 1
                };
                set_bits(&mut w, 92, 95, (max_mip & 0xF) as u64);
                set_bits(&mut w, 124, 127, 3); // SELECT_BLOCKLINEAR_V2
                set_bits(&mut w, 150, 153, (p.nv_tex_type & 0xF) as u64);
                set_bits(&mut w, 177, 191, ((depth - 1) & 0x7FFF) as u64);
            }
            set_bits(&mut w, 128, 144, ((width - 1) & 0x1_FFFF) as u64);
            set_bits(&mut w, 145, 145, 1); // NORMALIZED_COORDS
            set_bits(&mut w, 149, 149, if fmt.is_srgb { 1 } else { 0 });
            set_bits(&mut w, 156, 156, 1); // BORDER_SOURCE = BORDER_COLOR
            set_bits(&mut w, 160, 176, ((height - 1) & 0x1_FFFF) as u64);
            set_bits(&mut w, 215, 216, 2); // ANISO_FINE_SPREAD_FUNC = TWO
            set_bits(&mut w, 217, 218, 1); // ANISO_COARSE_SPREAD_FUNC = ONE
            set_bits(&mut w, 224, 227, (base_mip & 0xF) as u64);
            set_bits(&mut w, 228, 231, ((base_mip + num_mips - 1) & 0xF) as u64);
            set_bits(&mut w, 232, 235, map_ms_count(p.sample_count) as u64);
            return w;
        }

        // GA10B / Maxwell..Ada (NVB097 / NVC097)
        set_bits(&mut w, 0, 6, fmt.comp as u64);
        set_bits(&mut w, 7, 9, fmt.b097_ty[0] as u64);
        set_bits(&mut w, 10, 12, fmt.b097_ty[1] as u64);
        set_bits(&mut w, 13, 15, fmt.b097_ty[2] as u64);
        set_bits(&mut w, 16, 18, fmt.b097_ty[3] as u64);
        set_bits(&mut w, 19, 21, src[0] as u64);
        set_bits(&mut w, 22, 24, src[1] as u64);
        set_bits(&mut w, 25, 27, src[2] as u64);
        set_bits(&mut w, 28, 30, src[3] as u64);

        if p.tex_kind == TEX_KIND_1D_BUFFER {
            let wm1 = width - 1;
            set_bits(&mut w, 32, 63, p.gpu_va & 0xFFFF_FFFF);
            set_bits(&mut w, 64, 79, (p.gpu_va >> 32) & 0xFFFF);
            set_bits(&mut w, 85, 87, 0); // SELECT_ONE_D_BUFFER
            set_bits(&mut w, 96, 111, (wm1 >> 16) as u64);
            set_bits(&mut w, 128, 143, (wm1 & 0xFFFF) as u64);
            set_bits(&mut w, 151, 154, NV_TEX_TYPE_ONE_D_BUFFER as u64);
            return w;
        }

        if p.tex_kind == TEX_KIND_2D_PITCH {
            set_bits(&mut w, 37, 63, (p.gpu_va >> 5) & 0x07FF_FFFF);
            set_bits(&mut w, 64, 79, (p.gpu_va >> 32) & 0xFFFF);
            set_bits(&mut w, 85, 87, 2); // SELECT_PITCH
            set_bits(&mut w, 96, 111, (p.pitch_bytes >> 5) as u64 & 0xFFFF);
            set_bits(&mut w, 124, 127, 0); // MAX_MIP_LEVEL = 0
            set_bits(&mut w, 151, 154, NV_TEX_TYPE_TWO_D_NO_MIPMAP as u64);
            set_bits(&mut w, 176, 189, 0); // DEPTH_MINUS_ONE = 0
        } else {
            set_bits(&mut w, 41, 63, (p.gpu_va >> 9) & 0x7F_FFFF);
            set_bits(&mut w, 64, 79, (p.gpu_va >> 32) & 0xFFFF);
            set_bits(&mut w, 85, 87, 3); // SELECT_BLOCKLINEAR
            set_bits(&mut w, 99, 101, (p.gob_h_log2 & 7) as u64);
            set_bits(&mut w, 102, 104, (p.gob_d_log2 & 7) as u64);
            let max_mip = if p.nv_tex_type != NV_TEX_TYPE_THREE_D && depth == 1 && base_mip == 0 && num_mips == 1 {
                0
            } else {
                total_mips - 1
            };
            set_bits(&mut w, 124, 127, (max_mip & 0xF) as u64);
            set_bits(&mut w, 145, 145, (((depth - 1) >> 14) & 1) as u64);
            set_bits(&mut w, 151, 154, (p.nv_tex_type & 0xF) as u64);
            set_bits(&mut w, 176, 189, ((depth - 1) & 0x3FFF) as u64);
        }
        set_bits(&mut w, 112, 112, 1); // LOD_ANISO_QUALITY2
        set_bits(&mut w, 113, 113, 1); // LOD_ANISO_QUALITY
        set_bits(&mut w, 114, 114, 1); // LOD_ISO_QUALITY
        set_bits(&mut w, 123, 123, if fmt.is_depth { 1 } else { 0 });
        set_bits(&mut w, 128, 143, ((width - 1) & 0xFFFF) as u64);
        set_bits(&mut w, 146, 146, (((height - 1) >> 16) & 1) as u64);
        set_bits(&mut w, 150, 150, if fmt.is_srgb { 1 } else { 0 });
        set_bits(&mut w, 157, 159, 7); // BORDER_SAMPLER_COLOR
        set_bits(&mut w, 160, 175, ((height - 1) & 0xFFFF) as u64);
        set_bits(&mut w, 191, 191, 1); // NORMALIZED_COORDS
        set_bits(&mut w, 215, 216, 2); // ANISO_FINE_SPREAD_FUNC = TWO
        set_bits(&mut w, 217, 218, 1); // ANISO_COARSE_SPREAD_FUNC = ONE
        set_bits(&mut w, 224, 227, (base_mip & 0xF) as u64);
        set_bits(&mut w, 228, 231, ((base_mip + num_mips - 1) & 0xF) as u64);
        set_bits(&mut w, 232, 235, map_ms_count(p.sample_count) as u64);
        w
    }

    /// Choose Turing/Ampere block-linear GOB height exponent (`0..=4`, i.e., `1..=16` GOBs =
    /// `8..=128` rows) for an image or mip level of `height_rows` rows, clamped to `max_log2`.
    #[inline]
    pub const fn choose_gob_h_log2(height_rows: u32, max_log2: u32) -> u32 {
        let mut h = if max_log2 > 4 { 4 } else { max_log2 };
        let h_gobs = ((height_rows as u64 + 7) / 8) as u32;
        while h > 0 && h_gobs <= (1u32 << (h - 1)) {
            h -= 1;
        }
        h
    }

    /// Choose Turing/Ampere block-linear GOB depth exponent (`0..=4`, i.e., `1..=16` slices)
    /// for a 3D mip level of `depth_slices` slices, clamped to `max_log2`.
    #[inline]
    pub const fn choose_gob_d_log2(depth_slices: u32, max_log2: u32) -> u32 {
        let mut d = if max_log2 > 4 { 4 } else { max_log2 };
        while d > 0 && depth_slices <= (1u32 << (d - 1)) {
            d -= 1;
        }
        d
    }

    /// Compute Turing/Ampere block-linear layout for a single mip level given its logical
    /// dimensions (`width_bytes`, `height_rows`, `depth_slices`) and mip-0 block-size exponents
    /// (`base_gob_h_log2`, `base_gob_d_log2`).
    ///
    /// Returns `(mip_gob_h_log2, mip_gob_d_log2, w_gobs, h_gobs_aligned, level_bytes)`.
    #[inline]
    pub const fn bl_mip_level_layout(
        width_bytes: u32,
        height_rows: u32,
        depth_slices: u32,
        base_gob_h_log2: u32,
        base_gob_d_log2: u32,
    ) -> (u32, u32, u32, u32, u64) {
        if width_bytes == 0 || height_rows == 0 {
            return (0, 0, 0, 0, 0);
        }
        let d_raw = if depth_slices == 0 { 1 } else { depth_slices };
        let mip_gob_h_log2 = choose_gob_h_log2(height_rows, base_gob_h_log2);
        let mip_gob_d_log2 = choose_gob_d_log2(d_raw, base_gob_d_log2);
        let w_gobs = ((width_bytes as u64 + 63) / 64) as u32;
        let h_gobs_raw = ((height_rows as u64 + 7) / 8) as u32;
        let block_h = 1u32 << mip_gob_h_log2;
        let h_gobs_aligned = (h_gobs_raw + block_h - 1) & !(block_h - 1);
        let block_d = 1u64 << mip_gob_d_log2;
        let d_gobs_aligned = ((d_raw as u64) + block_d - 1) & !(block_d - 1);
        let level_bytes = (w_gobs as u64) * (h_gobs_aligned as u64) * d_gobs_aligned * 512;
        (mip_gob_h_log2, mip_gob_d_log2, w_gobs, h_gobs_aligned, level_bytes)
    }

    #[inline]
    pub fn gob_level_size_bytes(width_bytes: u32, height_rows: u32, depth_slices: u32) -> u64 {
        let wg = ((width_bytes as u64) + 63) / 64;
        let hg = ((height_rows as u64) + 7) / 8;
        wg * hg * (depth_slices.max(1) as u64) * 512
    }

    #[inline]
    pub fn turing_gob_byte_offset(lx: u32, ly: u32) -> usize {
        (((lx >> 5) << 8)
            | ((ly & 4) << 5)
            | ((lx & 16) << 2)
            | ((ly & 3) << 4)
            | (lx & 15)) as usize
    }

    pub fn pack_gob_turing_2d(
        src: &[u8],
        src_row_pitch: usize,
        width_bytes: usize,
        height_rows: usize,
        dst: &mut [u8],
    ) {
        let wg = (width_bytes + 63) / 64;
        let hg = (height_rows + 7) / 8;
        let needed = wg * hg * 512;
        assert!(dst.len() >= needed);
        dst[..needed].fill(0);
        for y in 0..height_rows {
            let src_row = &src[y * src_row_pitch .. y * src_row_pitch + width_bytes];
            let gy = (y / 8) * wg;
            let ly = (y & 7) as u32;
            let mut xb = 0usize;
            while xb < width_bytes {
                let take = (width_bytes - xb).min(16);
                let gob_idx = gy + (xb / 64);
                let lx = (xb & 63) as u32;
                let off = gob_idx * 512 + turing_gob_byte_offset(lx, ly);
                dst[off .. off + take].copy_from_slice(&src_row[xb .. xb + take]);
                xb += 16;
            }
        }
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
        let w = pb.words();
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_SINGLE_CT_WRITE_CONTROL, 1) && s[1] == 0));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY, 1) && s[1] == 0));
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
        assert!(w2.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_DA_PRIMITIVE_RESTART, 1) && s[1] == 0));
        assert!(w2.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::BEGIN, 1) && s[1] == (g3d::BEGIN_OP_TRIANGLES | (1 << 31))));
        assert!(w2.windows(3).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, 0x17dc, 2) && s[1] == 2 && s[2] == 6));

        let mut pb3 = PushBuf::new();
        g3d::draw_indexed_instanced(&mut pb3, g3d::BEGIN_OP_TRIANGLE_STRIP, 0x1000_0000, 16, 1, 0, 4, 1, 0, 0);
        let w3 = pb3.words();
        assert!(w3.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_DA_PRIMITIVE_RESTART, 1) && s[1] == 1));
        assert!(w3.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_DA_PRIMITIVE_RESTART_INDEX, 1) && s[1] == 0xFFFF));

        let mut pb4 = PushBuf::new();
        g3d::draw_arrays_instanced(&mut pb4, g3d::BEGIN_OP_TRIANGLE_STRIP, 0, 4, 1, 0);
        let w4 = pb4.words();
        assert!(w4.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_DA_PRIMITIVE_RESTART, 1) && s[1] == 0));
    }

    #[test]
    fn mrt_per_target_blend_and_cache_flush_encoding() {
        let mut pb = PushBuf::new();
        g3d::invalidate_shader_caches_wfi(&mut pb);
        g3d::set_color_target_slot(&mut pb, 0, 0, 0, 0, 0);
        g3d::set_color_target_slot(&mut pb, 1, 0x4000_0000, 512, 64, 0xDE);
        g3d::set_ct_select_identity(&mut pb, 2);
        g3d::set_blend_per_target_enable(&mut pb, true);
        g3d::set_blend_enabled(&mut pb, 1, true);
        g3d::set_blend_equations_rt(&mut pb, 1, 0x8006, 0x4001, 0x4303, 0x8006, 0x4001, 0x4303);
        g3d::set_blend_const(&mut pb, [0.1, 0.2, 0.3, 0.4]);
        g3d::set_cull_and_winding(&mut pb, 2, true);
        g3d::clear_color_target_rt(&mut pb, 1, 64, 64, [0.0, 0.0, 0.0, 1.0]);
        let w = pb.words();
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_SHADER_CACHES, 1)
            && s[1] == ((1 << 0) | (1 << 2) | (1 << 4) | (1 << 12))));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_CT_SELECT, 1)
            && (s[1] & 0xF) == 2 && ((s[1] >> 7) & 0x7) == 1));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_BLEND_STATE_PER_TARGET, 1) && s[1] == 1));
        assert!(w.windows(8).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_BLEND_PER_TARGET_BASE + 32, 7)
            && s[1] == 1 && s[2] == 0x8006 && s[4] == 0x4303));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::OGL_SET_FRONT_FACE, 1) && s[1] == g3d::FRONT_FACE_CW));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::CLEAR_SURFACE, 1) && ((s[1] >> 6) & 0xF) == 1));
    }

    #[test]
    fn tmu_pools_tsc_tic_and_gob_packing() {
        let mut pb = PushBuf::new();
        g3d::bind_tex_pools(&mut pb, 0x1000_0000, 65535, 0x1020_0000, 4095);
        assert!(pb.words().windows(4).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, 0x1574, 3) && s[2] == 0x1000_0000 && s[3] == 65535));
        assert!(pb.words().windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, 0x1428, 1) && s[1] == 0));
        assert!(pb.words().windows(4).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, 0x155c, 3) && s[2] == 0x1020_0000 && s[3] == 4095));
        assert!(pb.words().windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, 0x1424, 1) && s[1] == 0));

        let mut pbc = PushBuf::new();
        compute::bind_tex_pools(&mut pbc, 0x1000_0000, 65535, 0x1020_0000, 4095);
        assert!(pbc.words().windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_COMPUTE, 0x0244, 1) && s[1] == 0));
        assert!(pbc.words().windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_COMPUTE, 0x1288, 1) && s[1] == 0));

        let tsc = tex::encode_tsc(&tex::TscParams {
            addr_u: 4, // ClampToZero -> BORDER(3) + transparent black
            addr_v: 2, // Repeat -> WRAP(0)
            addr_w: 0, // ClampToEdge -> 2
            min_filter: 1,
            mag_filter: 1,
            mip_filter: 2,
            max_anisotropy: 4,
            normalized_coords: 1,
            compare_enable: 1,
            compare_func: 3, // LessEqual
            border_color: 2, // overridden by ClampToZero!
            lod_min_clamp: 0.5,
            lod_max_clamp: 10.0,
        });
        assert_eq!(tex::get_bits(&tsc, 0, 2), 3);
        assert_eq!(tex::get_bits(&tsc, 3, 5), 0);
        assert_eq!(tex::get_bits(&tsc, 6, 8), 2);
        assert_eq!(tex::get_bits(&tsc, 9, 9), 1);
        assert_eq!(tex::get_bits(&tsc, 10, 12), 3);
        assert_eq!(tex::get_bits(&tsc, 20, 22), 2); // 4x
        assert_eq!(tex::get_bits(&tsc, 32, 34), 2); // MAG_LINEAR
        assert_eq!(tex::get_bits(&tsc, 36, 37), 3); // MIN_ANISO
        assert_eq!(tex::get_bits(&tsc, 38, 39), 3); // MIP_LINEAR
        assert_eq!(tex::get_bits(&tsc, 57, 57), 0); // normalized
        assert_eq!(tex::get_bits(&tsc, 64, 75), 128);
        assert_eq!(tex::get_bits(&tsc, 76, 87), 2560);
        assert_eq!(tsc[4..8], [0, 0, 0, 0]);

        let null_ga = tex::encode_null_tic(AMPERE_B, 0x2000_0000);
        assert_eq!(tex::get_bits(&null_ga, 0, 6), 0x1d);
        assert_eq!(tex::get_bits(&null_ga, 19, 30), 0);
        assert_eq!(tex::get_bits(&null_ga, 85, 87), 3);
        assert_eq!(tex::get_bits(&null_ga, 151, 154), 5);
        assert_eq!(tex::get_bits(&null_ga, 224, 227), 1);
        assert_eq!(tex::get_bits(&null_ga, 248, 255), 0x80);

        let tic_rrrr = tex::encode_tic(&tex::TicParams {
            class_3d: AMPERE_B,
            mtl_pixel_format: 10, // R8Unorm
            tex_kind: tex::TEX_KIND_2D_PITCH,
            nv_tex_type: tex::NV_TEX_TYPE_TWO_D_NO_MIPMAP,
            gpu_va: 0x0000_0002_3456_0020,
            pitch_bytes: 256,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            base_mip: 0,
            num_mips: 1,
            total_image_mips: 1,
            swizzle12: 0x1000, // {Red, Red, Red, Red} with sentinel bit 12
            sample_count: 1,
            gob_h_log2: 0,
            gob_d_log2: 0,
        });
        assert_eq!(tex::get_bits(&tic_rrrr, 19, 21), 2); // SRC_R
        assert_eq!(tex::get_bits(&tic_rrrr, 22, 24), 2); // SRC_R
        assert_eq!(tex::get_bits(&tic_rrrr, 25, 27), 2); // SRC_R
        assert_eq!(tex::get_bits(&tic_rrrr, 28, 30), 2); // SRC_R

        let tic_pitch = tex::encode_tic(&tex::TicParams {
            class_3d: AMPERE_B,
            mtl_pixel_format: 81, // BGRA8Unorm_sRGB
            tex_kind: tex::TEX_KIND_2D_PITCH,
            nv_tex_type: tex::NV_TEX_TYPE_TWO_D_NO_MIPMAP,
            gpu_va: 0x0000_0002_3456_0020,
            pitch_bytes: 7680,
            width: 1920,
            height: 1080,
            depth_or_layers: 1,
            base_mip: 0,
            num_mips: 1,
            total_image_mips: 1,
            swizzle12: 0x688,
            sample_count: 1,
            gob_h_log2: 0,
            gob_d_log2: 0,
        });
        assert_eq!(tex::get_bits(&tic_pitch, 0, 6), 0x08);
        assert_eq!(tex::get_bits(&tic_pitch, 19, 21), 4); // B
        assert_eq!(tex::get_bits(&tic_pitch, 22, 24), 3); // G
        assert_eq!(tex::get_bits(&tic_pitch, 25, 27), 2); // R
        assert_eq!(tex::get_bits(&tic_pitch, 28, 30), 5); // A
        assert_eq!(tex::get_bits(&tic_pitch, 37, 63), 0x3456_0020 >> 5);
        assert_eq!(tex::get_bits(&tic_pitch, 64, 79), 2);
        assert_eq!(tex::get_bits(&tic_pitch, 85, 87), 2); // SELECT_PITCH
        assert_eq!(tex::get_bits(&tic_pitch, 96, 111), 7680 >> 5);
        assert_eq!(tex::get_bits(&tic_pitch, 128, 143), 1919);
        assert_eq!(tex::get_bits(&tic_pitch, 150, 150), 1); // sRGB
        assert_eq!(tex::get_bits(&tic_pitch, 151, 154), 7);
        assert_eq!(tex::get_bits(&tic_pitch, 160, 175), 1079);

        let tic_bl_gb = tex::encode_tic(&tex::TicParams {
            class_3d: BLACKWELL_A,
            mtl_pixel_format: 70, // RGBA8Unorm
            tex_kind: tex::TEX_KIND_BLOCKLINEAR,
            nv_tex_type: tex::NV_TEX_TYPE_TWO_D_ARRAY,
            gpu_va: 0x0000_0001_0000_0200,
            pitch_bytes: 0,
            width: 64,
            height: 32,
            depth_or_layers: 8,
            base_mip: 0,
            num_mips: 3,
            total_image_mips: 3,
            swizzle12: 0x688,
            sample_count: 1,
            gob_h_log2: 0,
            gob_d_log2: 0,
        });
        assert_eq!(tex::get_bits(&tic_bl_gb, 124, 127), 3); // SELECT_BLOCKLINEAR_V2
        assert_eq!(tex::get_bits(&tic_bl_gb, 112, 118), 0x08);
        assert_eq!(tex::get_bits(&tic_bl_gb, 108, 111), 0); // UNORM
        assert_eq!(tex::get_bits(&tic_bl_gb, 128, 144), 63);
        assert_eq!(tex::get_bits(&tic_bl_gb, 160, 176), 31);
        assert_eq!(tex::get_bits(&tic_bl_gb, 177, 191), 7);
        assert_eq!(tex::get_bits(&tic_bl_gb, 228, 231), 2);

        // Verify Extended XR10 (552..555) TIC encoding uses RGBA16Float with alpha=1.0 for BGR10_XR (554/555).
        let tic_bgra10_xr = tex::encode_tic(&tex::TicParams {
            class_3d: AMPERE_B,
            mtl_pixel_format: 552, // BGRA10_XR
            tex_kind: tex::TEX_KIND_2D_PITCH,
            nv_tex_type: tex::NV_TEX_TYPE_TWO_D_NO_MIPMAP,
            gpu_va: 0x0000_0001_0000_0080,
            pitch_bytes: 1024,
            width: 128,
            height: 64,
            depth_or_layers: 1,
            base_mip: 0,
            num_mips: 1,
            total_image_mips: 1,
            swizzle12: 0x1688,
            sample_count: 1,
            gob_h_log2: 0,
            gob_d_log2: 0,
        });
        assert_eq!(tex::get_bits(&tic_bgra10_xr, 0, 6), 0x03); // COMP_R16_G16_B16_A16
        assert_eq!(tex::get_bits(&tic_bgra10_xr, 7, 9), 7); // B097_FLOAT
        assert_eq!(tex::get_bits(&tic_bgra10_xr, 19, 21), 2); // SRC_R
        assert_eq!(tex::get_bits(&tic_bgra10_xr, 22, 24), 3); // SRC_G
        assert_eq!(tex::get_bits(&tic_bgra10_xr, 25, 27), 4); // SRC_B
        assert_eq!(tex::get_bits(&tic_bgra10_xr, 28, 30), 5); // SRC_A

        let tic_bgr10_xr_srgb = tex::encode_tic(&tex::TicParams {
            class_3d: AMPERE_B,
            mtl_pixel_format: 555, // BGR10_XR_sRGB
            tex_kind: tex::TEX_KIND_2D_PITCH,
            nv_tex_type: tex::NV_TEX_TYPE_TWO_D_NO_MIPMAP,
            gpu_va: 0x0000_0001_0000_0080,
            pitch_bytes: 1024,
            width: 128,
            height: 64,
            depth_or_layers: 1,
            base_mip: 0,
            num_mips: 1,
            total_image_mips: 1,
            swizzle12: 0x1688,
            sample_count: 1,
            gob_h_log2: 0,
            gob_d_log2: 0,
        });
        assert_eq!(tex::get_bits(&tic_bgr10_xr_srgb, 0, 6), 0x03); // COMP_R16_G16_B16_A16
        assert_eq!(tex::get_bits(&tic_bgr10_xr_srgb, 7, 9), 7); // B097_FLOAT
        assert_eq!(tex::get_bits(&tic_bgr10_xr_srgb, 19, 21), 2); // SRC_R
        assert_eq!(tex::get_bits(&tic_bgr10_xr_srgb, 22, 24), 3); // SRC_G
        assert_eq!(tex::get_bits(&tic_bgr10_xr_srgb, 25, 27), 4); // SRC_B
        assert_eq!(tex::get_bits(&tic_bgr10_xr_srgb, 28, 30), 7); // SRC_ONE_FLOAT
        assert_eq!(tex::get_bits(&tic_bgr10_xr_srgb, 150, 150), 0); // linear FP16 backing

        // Verify TuringColor2D GOB round-trip across a 96x12 byte image (2x2 GOBs = 2048 bytes).
        let (wb, h) = (96usize, 12usize);
        let src: Vec<u8> = (0..(wb * h)).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let mut gob = vec![0xAAu8; tex::gob_level_size_bytes(wb as u32, h as u32, 1) as usize];
        tex::pack_gob_turing_2d(&src, wb, wb, h, &mut gob);
        assert_eq!(gob.len(), 2048);
        for y in 0..h {
            for x in 0..wb {
                let gidx = (y / 8) * 2 + (x / 64);
                let off = gidx * 512 + tex::turing_gob_byte_offset((x & 63) as u32, (y & 7) as u32);
                assert_eq!(gob[off], src[y * wb + x], "mismatch at ({x},{y})");
            }
        }
    }

    #[test]
    fn zt_depth_two_sided_stencil_clear_and_ce_bl_encoding() {
        let mut pb = PushBuf::new();
        g3d::set_zt_target_blocklinear(
            &mut pb,
            0x5000_0000,
            256,
            128,
            g3d::ZT_FMT_ZF32_X24S8,
            0,
            (256 * 8 * 128) >> 2,
            0,
        );
        g3d::set_depth_stencil_state(
            &mut pb,
            true,
            true,
            1, // Less -> 0x201
            true,
            true,
            0x5A,
            0xA5,
            g3d::StencilFaceState {
                compare_func: 2,  // Equal -> 0x202
                fail_op: 0,       // Keep -> 1
                depth_fail_op: 2, // Replace -> 3
                depth_pass_op: 3, // IncrementClamp -> 4
                read_mask: 0x0F,
                write_mask: 0xFF,
            },
            g3d::StencilFaceState {
                compare_func: 5,  // NotEqual -> 0x205
                fail_op: 1,       // Zero -> 2
                depth_fail_op: 5, // Invert -> 6
                depth_pass_op: 6, // IncrementWrap -> 7
                read_mask: 0x3C,
                write_mask: 0xF0,
            },
        );
        g3d::set_depth_clip_mode(&mut pb, true);
        g3d::set_depth_bias(&mut pb, 1.0, 2.0, 0.5);
        g3d::clear_zt_target(&mut pb, 256, 128, true, 1.0, true, 0x33);

        let w = pb.words();
        assert!(w.windows(6).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_ZT_A, 5)
            && s[1] == 0
            && s[2] == 0x5000_0000
            && s[3] == g3d::ZT_FMT_ZF32_X24S8
            && s[4] == 0
            && s[5] == ((256 * 8 * 128) >> 2)));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_ZT_SELECT, 1) && s[1] == 1));
        assert!(w.windows(4).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_ZT_SIZE_A, 3)
            && s[1] == 256 && s[2] == 128 && s[3] == 1));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_DEPTH_TEST, 1) && s[1] == 1));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_DEPTH_WRITE, 1) && s[1] == 1));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_DEPTH_FUNC, 1) && s[1] == 0x201));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_STENCIL_TEST, 1) && s[1] == 1));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_TWO_SIDED_STENCIL_TEST, 1) && s[1] == 1));
        assert!(w.windows(8).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_STENCIL_OP_FAIL, 7)
            && s[1] == 1 && s[2] == 3 && s[3] == 4 && s[4] == 0x202
            && s[5] == 0x5A && s[6] == 0x0F && s[7] == 0xFF));
        assert!(w.windows(5).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_BACK_STENCIL_OP_FAIL, 4)
            && s[1] == 2 && s[2] == 6 && s[3] == 7 && s[4] == 0x205));
        assert!(w.windows(4).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_BACK_STENCIL_FUNC_REF, 3)
            && s[1] == 0xA5 && s[2] == 0xF0 && s[3] == 0x3C));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_VIEWPORT_CLIP_CONTROL, 1)
            && s[1] == ((1 << 16) | (1 << 3) | (1 << 4) | (2 << 11))));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_Z_CLEAR_VALUE, 1)
            && s[1] == 1.0f32.to_bits()));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::SET_STENCIL_CLEAR_VALUE, 1)
            && s[1] == 0x33));
        assert!(w.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_3D, g3d::CLEAR_SURFACE, 1)
            && s[1] == (g3d::CLEAR_SURFACE_Z | g3d::CLEAR_SURFACE_STENCIL)));

        let mut pb_ce = PushBuf::new();
        pb_ce.set_object(SUBCH_COPY, AMPERE_DMA_COPY_B);
        ce::copy_2d_layout(
            &mut pb_ce,
            0x1000_0000,
            1024,
            false,
            128,
            0x2000_0000,
            1024,
            true,
            128,
            1024,
            128,
            0,
            true,
        );
        let cw = pb_ce.words();
        assert!(cw.windows(6).any(|s| s[0] == mthd_hdr_inc(SUBCH_COPY, ce::SET_DST_BLOCK_SIZE, 5)
            && s[1] == (ce::GOB_HEIGHT_FERMI_8 << 12)
            && s[2] == 1024 && s[3] == 128 && s[4] == 1 && s[5] == 0));
        assert!(cw.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_COPY, ce::LAUNCH_DMA, 1)
            && s[1] == (ce::XFER_NON_PIPELINED | ce::SRC_PITCH | ce::MULTI_LINE_ENABLE | ce::FLUSH_ENABLE)));
    }

    #[test]
    fn non_stall_interrupt_and_notify_release_encoding() {
        let mut pb = PushBuf::new();
        gpfifo::semaphore_release_64_notify(&mut pb, SUBCH_3D, 0x1_0000_0008, 0x1122_3344_5566_7788, true);
        let w = pb.words();
        assert_eq!(w.len(), 8);
        assert_eq!(w[0], mthd_hdr_inc(SUBCH_3D, gpfifo::SEM_ADDR_LO, 5));
        assert_eq!(w[5], gpfifo::SEM_OP_RELEASE | gpfifo::SEM_PAYLOAD_SIZE_64BIT | gpfifo::SEM_RELEASE_WFI_EN);
        // Exact NVC56F_NON_STALL_INTERRUPT header for subch 0: 0x20010008.
        assert_eq!(w[6], 0x2001_0008);
        assert_eq!(w[7], 0);

        let mut pb_plain = PushBuf::new();
        gpfifo::semaphore_release_64(&mut pb_plain, SUBCH_3D, 0x1_0000_0008, 0x1122_3344_5566_7788, true);
        assert_eq!(pb_plain.words().len(), 6);

        let mut pb_ce = PushBuf::new();
        ce::semaphore_release_64_notify(&mut pb_ce, 0x2_0000_0010, 42);
        let cw = pb_ce.words();
        assert_eq!(cw.len(), 18);
        assert_eq!(cw[0], mthd_hdr_inc(SUBCH_COPY, gpfifo::SET_REFERENCE, 1));
        assert_eq!(cw[1], 0);
        assert_eq!(cw[14], mthd_hdr_inc(SUBCH_COPY, gpfifo::WFI, 1));
        assert_eq!(cw[15], gpfifo::WFI_SCOPE_ALL);
        assert_eq!(cw[16], mthd_hdr_inc(SUBCH_COPY, gpfifo::NON_STALL_INTERRUPT, 1));
        assert_eq!(cw[17], 0);

        let mut pb_3d = PushBuf::new();
        g3d::semaphore_release_64_notify(&mut pb_3d, 0x2_0000_0020, 99);
        let gw = pb_3d.words();
        assert_eq!(gw.len(), 18);
        assert_eq!(gw[0], mthd_hdr_inc(SUBCH_3D, gpfifo::SET_REFERENCE, 1));
        assert_eq!(gw[1], 0);
        assert_eq!(gw[14], mthd_hdr_inc(SUBCH_3D, gpfifo::WFI, 1));
        assert_eq!(gw[15], gpfifo::WFI_SCOPE_ALL);
        assert_eq!(gw[16], 0x2001_0008);
        assert_eq!(gw[17], 0);

        let mut pb_inval = PushBuf::new();
        gpfifo::l2_sysmem_invalidate(&mut pb_inval, SUBCH_3D);
        let iw = pb_inval.words();
        assert_eq!(iw, &[mthd_hdr_inc(SUBCH_3D, gpfifo::MEM_OP_A, 4), 0, 0, 0, gpfifo::MEM_OP_L2_SYSMEM_INVALIDATE << 27]);
    }

    #[test]
    fn compute_dispatch_omits_wfi_by_default() {
        let mut pb_fast = PushBuf::new();
        compute::dispatch_qmd(&mut pb_fast, 0x1_0000_0100);
        let fw = pb_fast.words();
        assert!(!fw.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_COMPUTE, compute::WAIT_FOR_IDLE, 1)));

        let mut pb_wfi = PushBuf::new();
        compute::dispatch_qmd_ex(&mut pb_wfi, 0x1_0000_0100, true);
        let ww = pb_wfi.words();
        assert!(ww.windows(2).any(|s| s[0] == mthd_hdr_inc(SUBCH_COMPUTE, compute::WAIT_FOR_IDLE, 1) && s[1] == 0));

        let mut pb_bar = PushBuf::new();
        compute::memory_barrier(&mut pb_bar);
        let bw = pb_bar.words();
        assert_eq!(bw[0], mthd_hdr_inc(SUBCH_COMPUTE, compute::WAIT_FOR_IDLE, 1));
        assert_eq!(bw[1], 0);
        assert_eq!(bw[2], mthd_hdr_inc(SUBCH_COMPUTE, compute::INVALIDATE_SHADER_CACHES_NO_WFI, 1));
    }

    #[test]
    fn gr_batch_state_tex_pool_dirty_tracking() {
        let mut st = g3d::GrBatchState::new();
        let mut pb1 = PushBuf::new();
        g3d::bind_tex_pools_cached(&mut pb1, &mut st, 0x1000_0000, 1023, 1, 0x1020_0000, 127, 1);
        assert!(pb1.words().iter().any(|&w| w == mthd_hdr_inc(SUBCH_3D, g3d::SET_TEX_HEADER_POOL_A, 3)));
        assert!(pb1.words().iter().any(|&w| w == mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 1)));
        assert!(pb1.words().iter().any(|&w| w == mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_SAMPLER_CACHE_NO_WFI, 1)));

        // Unchanged pools & generations emit nothing.
        let mut pb2 = PushBuf::new();
        g3d::bind_tex_pools_cached(&mut pb2, &mut st, 0x1000_0000, 1023, 1, 0x1020_0000, 127, 1);
        assert!(pb2.words().is_empty());

        // Only TIC generation changed -> only TIC/data cache invalidated, no pool rebind, no TSC invalidation.
        let mut pb3 = PushBuf::new();
        g3d::bind_tex_pools_cached(&mut pb3, &mut st, 0x1000_0000, 1023, 2, 0x1020_0000, 127, 1);
        assert!(!pb3.words().iter().any(|&w| w == mthd_hdr_inc(SUBCH_3D, g3d::SET_TEX_HEADER_POOL_A, 3)));
        assert!(pb3.words().iter().any(|&w| w == mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 1)));
        assert!(!pb3.words().iter().any(|&w| w == mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_SAMPLER_CACHE_NO_WFI, 1)));

        // Only TSC generation changed -> only sampler cache invalidated.
        let mut pb4 = PushBuf::new();
        g3d::bind_tex_pools_cached(&mut pb4, &mut st, 0x1000_0000, 1023, 2, 0x1020_0000, 127, 2);
        assert!(!pb4.words().iter().any(|&w| w == mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, 1)));
        assert!(pb4.words().iter().any(|&w| w == mthd_hdr_inc(SUBCH_3D, g3d::INVALIDATE_SAMPLER_CACHE_NO_WFI, 1)));
    }

    #[test]
    fn blocklinear_color_target_ex_encoding() {
        let mut pb = PushBuf::new();
        let spec_2d_arr = g3d::ColorTargetSpec {
            va: 0x0000_0003_4000_0200,
            pitch_bytes: 0,
            width_el: 272,
            height: 100,
            height_aligned: 128,
            depth: 1,
            hw_fmt: g3d::FMT_RGBA16F,
            is_blocklinear: true,
            is_3d: false,
            gob_h_log2: 4,
            gob_d_log2: 0,
            array_pitch_dwords: 0x8800,
            layer_index: 5,
        };
        g3d::set_color_target_ex(&mut pb, 2, &spec_2d_arr);
        let w = pb.words();
        let base2 = g3d::SET_COLOR_TARGET_A_BASE + 2 * 64;
        assert_eq!(w[0], mthd_hdr_inc(SUBCH_3D, base2, 9));
        assert_eq!(w[1], 3);
        assert_eq!(w[2], 0x4000_0200);
        assert_eq!(w[3], 272); // width_el
        assert_eq!(w[4], 128); // height_aligned
        assert_eq!(w[5], g3d::FMT_RGBA16F);
        assert_eq!(w[6] & (1 << 12), g3d::MEMORY_LAYOUT_BLOCKLINEAR);
        assert_eq!(w[6], 4 << 4);
        assert_eq!(w[7], 6); // layer_index + 1
        assert_eq!(w[8], 0x8800);
        assert_eq!(w[9], 5);

        let mut pb_3d = PushBuf::new();
        let spec_3d = g3d::ColorTargetSpec {
            va: 0x0000_0001_8000_0000,
            pitch_bytes: 0,
            width_el: 64,
            height: 32,
            height_aligned: 32,
            depth: 16,
            hw_fmt: g3d::FMT_RGBA8_UNORM,
            is_blocklinear: true,
            is_3d: true,
            gob_h_log2: 2,
            gob_d_log2: 1,
            array_pitch_dwords: 0,
            layer_index: 7,
        };
        g3d::set_color_target_ex(&mut pb_3d, 0, &spec_3d);
        let w3 = pb_3d.words();
        assert_eq!(w3[6], (2 << 4) | (1 << 8) | g3d::THIRD_DIM_DEFINES_DEPTH_SIZE);
        assert_eq!(w3[7], 16);
        assert_eq!(w3[9], 7);
    }

    #[test]
    fn multi_mip_gob_layout_calculation() {
        assert_eq!(tex::choose_gob_h_log2(1080, 4), 4);
        assert_eq!(tex::choose_gob_h_log2(128, 4), 4);
        assert_eq!(tex::choose_gob_h_log2(65, 4), 4);
        assert_eq!(tex::choose_gob_h_log2(64, 4), 3);
        assert_eq!(tex::choose_gob_h_log2(33, 4), 3);
        assert_eq!(tex::choose_gob_h_log2(32, 4), 2);
        assert_eq!(tex::choose_gob_h_log2(16, 4), 1);
        assert_eq!(tex::choose_gob_h_log2(8, 4), 0);
        assert_eq!(tex::choose_gob_h_log2(1, 4), 0);
        assert_eq!(tex::choose_gob_h_log2(256, 2), 2);

        // 256x100 RGBA8 (1024 B x 100 rows): base gob_h_log2 = 4 (16 GOBs = 128 rows)
        let base_h = tex::choose_gob_h_log2(100, 4);
        assert_eq!(base_h, 4);
        // Mip 0: 1024 B x 100 rows -> 16 x 16 GOBs = 131072 B
        assert_eq!(tex::bl_mip_level_layout(1024, 100, 1, base_h, 0), (4, 0, 16, 16, 131_072));
        // Mip 1: 512 B x 50 rows (7 GOBs raw -> gob_h=3 -> 8 GOBs) = 8 x 8 x 512 = 32768 B
        assert_eq!(tex::bl_mip_level_layout(512, 50, 1, base_h, 0), (3, 0, 8, 8, 32_768));
        // Mip 2: 256 B x 25 rows (4 GOBs raw -> gob_h=2 -> 4 GOBs) = 4 x 4 x 512 = 8192 B
        assert_eq!(tex::bl_mip_level_layout(256, 25, 1, base_h, 0), (2, 0, 4, 4, 8_192));
        // Mip 3: 128 B x 12 rows (2 GOBs raw -> gob_h=1 -> 2 GOBs) = 2 x 2 x 512 = 2048 B
        assert_eq!(tex::bl_mip_level_layout(128, 12, 1, base_h, 0), (1, 0, 2, 2, 2_048));
        // Mip 4: 64 B x 6 rows (1 GOB raw -> gob_h=0 -> 1 GOB) = 1 x 1 x 512 = 512 B
        assert_eq!(tex::bl_mip_level_layout(64, 6, 1, base_h, 0), (0, 0, 1, 1, 512));

        // 3D texture mip with depth shrinking: 64B x 32 rows x 6 slices, base (2, 3)
        // depth=6 <= 4 is false, 6 <= 8 is true -> mip_gob_d_log2 = 3 (8 slices aligned)
        assert_eq!(tex::bl_mip_level_layout(64, 32, 6, 2, 3), (2, 3, 1, 4, 1 * 4 * 8 * 512));
        // Next 3D mip: 32B x 16 rows x 3 slices -> mip_gob_h=1 (2 GOBs), mip_gob_d=2 (4 slices)
        assert_eq!(tex::bl_mip_level_layout(32, 16, 3, 2, 3), (1, 2, 1, 2, 1 * 2 * 4 * 512));
    }

    #[test]
    fn ce_subrect_bl_copy_independent_gob_and_origins() {
        let mut pb = PushBuf::new();
        ce::copy_2d_layout_subrect(
            &mut pb,
            0x0000_0001_1000_0000,
            1024,
            true,
            256,
            4, // src_gob_h_log2 = 4
            128,
            32,
            0x0000_0002_2000_0000,
            512,
            true,
            64,
            2, // dst_gob_h_log2 = 2
            64,
            16,
            256,
            24,
            true,
        );
        let w = pb.words();
        let src_blk_hdr = mthd_hdr_inc(SUBCH_COPY, ce::SET_SRC_BLOCK_SIZE, 5);
        let dst_blk_hdr = mthd_hdr_inc(SUBCH_COPY, ce::SET_DST_BLOCK_SIZE, 5);
        let src_org_hdr = mthd_hdr_inc(SUBCH_COPY, ce::SRC_ORIGIN_X, 2);
        let dst_org_hdr = mthd_hdr_inc(SUBCH_COPY, ce::DST_ORIGIN_X, 2);
        assert!(w.windows(6).any(|s| s[0] == src_blk_hdr
            && s[1] == ((4 << 4) | (ce::GOB_HEIGHT_FERMI_8 << 12))
            && s[2] == 1024
            && s[3] == 256));
        assert!(w.windows(3).any(|s| s[0] == src_org_hdr && s[1] == 128 && s[2] == 32));
        assert!(w.windows(6).any(|s| s[0] == dst_blk_hdr
            && s[1] == ((2 << 4) | (ce::GOB_HEIGHT_FERMI_8 << 12))
            && s[2] == 512
            && s[3] == 64));
        assert!(w.windows(3).any(|s| s[0] == dst_org_hdr && s[1] == 64 && s[2] == 16));
    }

    #[test]
    fn gr_batch_state_full_dirty_skip_rt_slots_and_attrib_deactivation() {
        let mut st = g3d::GrBatchState::new();
        let mut pb1 = PushBuf::new();
        g3d::init_3d_cached(&mut pb1, &mut st, AMPERE_B);
        let init_len = pb1.len_dwords();

        let rt0 = g3d::ColorTargetSpec {
            va: 0x2000_0000,
            pitch_bytes: 0,
            width_el: 64,
            height: 64,
            height_aligned: 64,
            depth: 1,
            hw_fmt: g3d::FMT_BGRA8_UNORM,
            is_blocklinear: true,
            is_3d: false,
            gob_h_log2: 3,
            gob_d_log2: 0,
            array_pitch_dwords: 0,
            layer_index: 0,
        };
        g3d::set_surface_clip_cached(&mut pb1, &mut st, 64, 64);
        g3d::set_ct_select_cached(&mut pb1, &mut st, g3d::ct_select_identity_val(1));
        g3d::set_color_target_ex_cached(&mut pb1, &mut st, 0, &rt0);
        for slot in 1..8u32 {
            g3d::disable_color_target_slot_cached(&mut pb1, &mut st, slot);
        }
        g3d::set_color_write_mask_cached(&mut pb1, &mut st, 0, 0xF);
        g3d::set_blend_rt_cached(&mut pb1, &mut st, 0, false, [0; 6]);
        g3d::set_viewport_cached(&mut pb1, &mut st, 0.0, 0.0, 64.0, 64.0, 0.0, 1.0);
        g3d::set_scissor_cached(&mut pb1, &mut st, 0, 0, 64, 64);
        let streams = [g3d::VertexStreamSpec {
            va: 0x3000_0000,
            size_bytes: 1024,
            stride: 32,
            divisor: 0,
        }];
        g3d::bind_vertex_streams_cached(&mut pb1, &mut st, &streams);
        let attribs4 = [(0, 0x3820_0000), (1, 0x3820_0400), (2, 0x3820_0800), (3, 0x3820_0C00)];
        g3d::bind_vertex_attribs_cached(&mut pb1, &mut st, &attribs4);

        // Verify post-init Draw 1 did NOT re-disable already-inactive RT slots 1..7.
        let post_init = &pb1.words()[init_len..];
        for slot in 1..8u32 {
            let dis_hdr9 = mthd_hdr_inc(SUBCH_3D, g3d::SET_COLOR_TARGET_A_BASE + slot * 64, 9);
            let dis_hdr1 = mthd_hdr_inc(SUBCH_3D, g3d::SET_COLOR_TARGET_A_BASE + slot * 64 + 0x10, 1);
            assert!(!post_init.contains(&dis_hdr9), "slot {slot} should not be re-disabled (9-dw)");
            assert!(!post_init.contains(&dis_hdr1), "slot {slot} should not be re-disabled (1-dw)");
        }

        // Draw 2 with identical state emits ZERO state dwords!
        let mut pb2 = PushBuf::new();
        g3d::init_3d_cached(&mut pb2, &mut st, AMPERE_B);
        g3d::set_surface_clip_cached(&mut pb2, &mut st, 64, 64);
        g3d::set_ct_select_cached(&mut pb2, &mut st, g3d::ct_select_identity_val(1));
        g3d::set_color_target_ex_cached(&mut pb2, &mut st, 0, &rt0);
        for slot in 1..8u32 {
            g3d::disable_color_target_slot_cached(&mut pb2, &mut st, slot);
        }
        g3d::set_color_write_mask_cached(&mut pb2, &mut st, 0, 0xF);
        g3d::set_blend_rt_cached(&mut pb2, &mut st, 0, false, [0; 6]);
        g3d::set_viewport_cached(&mut pb2, &mut st, 0.0, 0.0, 64.0, 64.0, 0.0, 1.0);
        g3d::set_scissor_cached(&mut pb2, &mut st, 0, 0, 64, 64);
        g3d::bind_vertex_streams_cached(&mut pb2, &mut st, &streams);
        g3d::bind_vertex_attribs_cached(&mut pb2, &mut st, &attribs4);
        assert_eq!(pb2.len_dwords(), 0);

        // Draw 3 switches to a 2-attrib PSO {0, 1}: emits SOURCE_INACTIVE ONLY for attribs 2 & 3.
        let mut pb3 = PushBuf::new();
        g3d::bind_vertex_attribs_cached(&mut pb3, &mut st, &attribs4[..2]);
        assert_eq!(
            pb3.words(),
            &[
                mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_ATTRIBUTE_A_BASE + 2 * 4, 1),
                g3d::VERTEX_ATTRIB_INACTIVE,
                mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_ATTRIBUTE_A_BASE + 3 * 4, 1),
                g3d::VERTEX_ATTRIB_INACTIVE,
            ]
        );
    }

    #[test]
    fn null_color_target_emits_full_nvk_9dword_reset_and_stream_disable_clears_size() {
        let mut pb = PushBuf::new();
        let null_spec = g3d::ColorTargetSpec::default();
        g3d::set_color_target_ex(&mut pb, 3, &null_spec);
        let base3 = g3d::SET_COLOR_TARGET_A_BASE + 3 * 64;
        assert_eq!(
            pb.words(),
            &[
                mthd_hdr_inc(SUBCH_3D, base3, 9),
                0,
                0,
                64,
                0,
                0,
                g3d::MEMORY_LAYOUT_BLOCKLINEAR,
                1,
                0,
                0,
                mthd_hdr_inc(SUBCH_3D, 0x19e0 + 3 * 4, 1),
                0,
                mthd_hdr_inc(SUBCH_3D, g3d::SET_CT_WRITE_BASE + 3 * 4, 1),
                0,
            ]
        );

        // Verify bind_vertex_streams_cached disables both stream format AND stream size.
        let mut st = g3d::GrBatchState::new();
        let mut pb_s1 = PushBuf::new();
        let two_streams = [
            g3d::VertexStreamSpec {
                va: 0x3000_0000,
                size_bytes: 512,
                stride: 16,
                divisor: 0,
            },
            g3d::VertexStreamSpec {
                va: 0x3001_0000,
                size_bytes: 1024,
                stride: 32,
                divisor: 1,
            },
        ];
        g3d::bind_vertex_streams_cached(&mut pb_s1, &mut st, &two_streams);
        assert_eq!(st.stream_active_mask, 0b11);

        let mut pb_s2 = PushBuf::new();
        g3d::bind_vertex_streams_cached(&mut pb_s2, &mut st, &two_streams[..1]);
        assert_eq!(st.stream_active_mask, 0b01);
        assert_eq!(
            pb_s2.words(),
            &[
                mthd_hdr_inc(SUBCH_3D, g3d::SET_VERTEX_STREAM_A_FORMAT_BASE + 16, 1),
                0,
                mthd_hdr_inc(SUBCH_3D, 0x0600 + 8, 2),
                0,
                0,
            ]
        );
    }
}
