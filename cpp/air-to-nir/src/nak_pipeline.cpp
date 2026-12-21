// SPDX-License-Identifier: BSD-2-Clause-Patent
// Zero-libLLVM, zero-m2v Apple AIR -> Mesa NIR -> NVIDIA NAK SASS compiler & .nmnak v3 cache.
#include "air_to_nir/nak_pipeline_cabi.h"
#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir/mtlb_parser.hpp"
#include "air_to_nir_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef NM_AIR_HAS_NAK
extern "C" {
#include "nouveau/compiler/nak.h"
#include "nouveau/headers/nv_device_info.h"

/* Satisfy libnak.a's sample-info / printf cbuf layout symbols without pulling in libnvk.a. */
const struct nak_constant_offset_info nak_const_offsets_base = {
    .sample_info_cb = 0,
    .sample_locations_offset = 544,
    .sample_masks_offset = 576,
    .printf_cb = 0,
    .printf_buffer_offset = 608,
};
const struct nak_constant_offset_info nak_const_offsets_turing_graphics = {
    .sample_info_cb = 0,
    .sample_locations_offset = 544,
    .sample_masks_offset = 576,
    .printf_cb = 0,
    .printf_buffer_offset = 608,
};
}
#endif

struct NmNakCompiler {
    uint32_t chip_id = 0;
#ifdef NM_AIR_HAS_NAK
    struct nv_device_info dev{};
    struct nak_compiler *nak = nullptr;
    NmNakTargetInfo target{};
#endif
};

namespace {

constexpr const char *kNakRevision =
    "air-to-nak-v1+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr size_t kMaxNakCacheBytes = 64u * 1024u * 1024u;
std::atomic<uint64_t> g_nak_tmp_seq{1};

char *dup_cstr(const std::string &s, size_t *out_len = nullptr) {
    if (s.empty()) {
        if (out_len) *out_len = 0;
        return nullptr;
    }
    char *p = static_cast<char *>(std::malloc(s.size() + 1u));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    if (out_len) *out_len = s.size();
    return p;
}

template <typename T>
T *dup_vec(const std::vector<T> &v, uint32_t *out_count, bool &oom) {
    if (v.empty()) {
        if (out_count) *out_count = 0;
        return nullptr;
    }
    T *p = static_cast<T *>(std::malloc(v.size() * sizeof(T)));
    if (!p) {
        oom = true;
        if (out_count) *out_count = 0;
        return nullptr;
    }
    std::memcpy(p, v.data(), v.size() * sizeof(T));
    if (out_count) *out_count = static_cast<uint32_t>(v.size());
    return p;
}

void put_u32(std::vector<uint8_t> &b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void put_u64(std::vector<uint8_t> &b, uint64_t v) {
    put_u32(b, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    put_u32(b, static_cast<uint32_t>(v >> 32));
}

void put_bytes(std::vector<uint8_t> &b, const void *p, size_t n) {
    if (n == 0) return;
    const auto *s = static_cast<const uint8_t *>(p);
    b.insert(b.end(), s, s + n);
}

void put_lstr(std::vector<uint8_t> &b, const std::string &s) {
    put_u32(b, static_cast<uint32_t>(s.size()));
    put_bytes(b, s.data(), s.size());
}

struct Reader {
    const uint8_t *data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    bool need(size_t n) const { return n <= size && pos <= size - n; }
    bool get_u32(uint32_t &v) {
        if (!need(4)) return false;
        v = static_cast<uint32_t>(data[pos]) |
            (static_cast<uint32_t>(data[pos + 1]) << 8) |
            (static_cast<uint32_t>(data[pos + 2]) << 16) |
            (static_cast<uint32_t>(data[pos + 3]) << 24);
        pos += 4;
        return true;
    }
    bool get_bytes(void *dst, size_t n) {
        if (!need(n)) return false;
        if (n > 0) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }
};

void key_to_hex(const uint8_t bytes[32], char hex[65]) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (size_t i = 0; i < 32u; ++i) {
        hex[i * 2u] = kHex[(bytes[i] >> 4) & 0xFu];
        hex[i * 2u + 1u] = kHex[bytes[i] & 0xFu];
    }
    hex[64] = '\0';
}

bool mkdir_p(const std::string &dir) {
    if (dir.empty()) return false;
    std::string cur;
    cur.reserve(dir.size());
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && i > 0) {
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
    }
    if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
    return true;
}

bool write_all(int fd, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool fill_nv_device_info(uint32_t chip_id,
#ifdef NM_AIR_HAS_NAK
                         struct nv_device_info *dev_out,
#endif
                         NmNakTargetInfo *info_out) {
#ifdef NM_AIR_HAS_NAK
    struct nv_device_info dev{};
    dev.type = NV_DEVICE_TYPE_SOC;
    dev.chipset = static_cast<uint16_t>(chip_id);
#endif
    NmNakTargetInfo info{};
    info.chip_id = chip_id;

    switch (chip_id) {
        case NM_AIR_CHIP_NVIDIA_GA10B: {
            static constexpr uint16_t kGa10bSmem[] = {0, 8, 16, 32, 64, 100, 132, 164};
            info.sm = 87;
            info.cls_gpfifo = 0xC76F;
            info.cls_eng3d = 0xC797;
            info.cls_compute = 0xC7C0;
            info.cls_copy = 0xC7B5;
            info.max_warps_per_mp = 48;
            info.max_smem_per_wg_kb = 164;
            info.qmd_size_b = 256;
            info.sph_size_b = 128; // SPHV4 (sm >= 73): 32 dwords per Mesa nak/sph.rs
#ifdef NM_AIR_HAS_NAK
            dev.device_id = 0x017b;
            std::snprintf(dev.device_name, sizeof(dev.device_name), "GA10B");
            std::snprintf(dev.chipset_name, sizeof(dev.chipset_name), "GA10B");
            dev.gpc_count = 2;
            dev.tpc_count = 8;
            dev.mp_per_tpc = 2;
            dev.sm_smem_size_count = 8;
            std::memcpy(dev.sm_smem_sizes_kB, kGa10bSmem, sizeof(kGa10bSmem));
#endif
            break;
        }
        case NM_AIR_CHIP_NVIDIA_GB10B: {
            static constexpr uint16_t kGb100Smem[] = {0, 8, 16, 32, 64, 100, 132, 164, 196, 228};
            info.sm = 100;
            info.cls_gpfifo = 0xCA6F;
            info.cls_eng3d = 0xCD97;
            info.cls_compute = 0xCDC0;
            info.cls_copy = 0xCAB5;
            info.max_warps_per_mp = 64;
            info.max_smem_per_wg_kb = 228;
            info.qmd_size_b = 384;
            info.sph_size_b = 128;
#ifdef NM_AIR_HAS_NAK
            dev.device_id = 0x2b00;
            std::snprintf(dev.device_name, sizeof(dev.device_name), "GB10B");
            std::snprintf(dev.chipset_name, sizeof(dev.chipset_name), "GB10B");
            dev.gpc_count = 4;
            dev.tpc_count = 10;
            dev.mp_per_tpc = 2;
            dev.sm_smem_size_count = 10;
            std::memcpy(dev.sm_smem_sizes_kB, kGb100Smem, sizeof(kGb100Smem));
#endif
            break;
        }
        case NM_AIR_CHIP_NVIDIA_GB10B_120: {
            static constexpr uint16_t kGb120Smem[] = {0, 8, 16, 32, 64, 100};
            info.sm = 120;
            info.cls_gpfifo = 0xCA6F;
            info.cls_eng3d = 0xCE97;
            info.cls_compute = 0xCEC0;
            info.cls_copy = 0xCAB5;
            info.max_warps_per_mp = 48;
            info.max_smem_per_wg_kb = 100;
            info.qmd_size_b = 384;
            info.sph_size_b = 128;
#ifdef NM_AIR_HAS_NAK
            dev.device_id = 0x2b00;
            std::snprintf(dev.device_name, sizeof(dev.device_name), "GB10B-SM120");
            std::snprintf(dev.chipset_name, sizeof(dev.chipset_name), "GB10B");
            dev.gpc_count = 4;
            dev.tpc_count = 10;
            dev.mp_per_tpc = 2;
            dev.sm_smem_size_count = 6;
            std::memcpy(dev.sm_smem_sizes_kB, kGb120Smem, sizeof(kGb120Smem));
#endif
            break;
        }
        default:
            return false;
    }

#ifdef NM_AIR_HAS_NAK
    dev.sm = static_cast<uint8_t>(info.sm);
    dev.max_warps_per_mp = static_cast<uint8_t>(info.max_warps_per_mp);
    dev.cls_gpfifo = static_cast<uint16_t>(info.cls_gpfifo);
    dev.cls_eng3d = static_cast<uint16_t>(info.cls_eng3d);
    dev.cls_compute = static_cast<uint16_t>(info.cls_compute);
    dev.cls_copy = static_cast<uint16_t>(info.cls_copy);
    dev.max_smem_per_wg_kB = static_cast<uint16_t>(info.max_smem_per_wg_kb);
    if (dev_out) *dev_out = dev;
#endif
    if (info_out) *info_out = info;
    return true;
}

#ifdef NM_AIR_HAS_NAK
std::string nir_to_string(nir_shader *s) {
    char *buf = nullptr;
    size_t len = 0;
    FILE *f = open_memstream(&buf, &len);
    if (!f) return {};
    nir_print_shader(s, f);
    std::fclose(f);
    std::string out(buf ? buf : "", len);
    std::free(buf);
    return out;
}

nir_def *load_cb0_buf_addr(nir_builder *b, nir_def *slot_u32) {
    nir_def *c0 = nir_imm_int(b, 0);
    nir_def *slot_off = nir_imul_imm(b, slot_u32, 16);
    struct _nir_ldc_nv_indices lidx{};
    lidx.align_mul = 16;
    lidx.align_offset = 0;
    nir_def *pair = _nir_build_ldc_nv(b, 2, 32, c0, slot_off, lidx);
    return nir_pack_64_2x32(b, pair);
}

bool lower_air_desc_intr(nir_builder *b, nir_intrinsic_instr *intr, void *) {
    b->cursor = nir_before_instr(&intr->instr);

    switch (intr->intrinsic) {
        case nir_intrinsic_load_ubo: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *off = intr->src[1].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, off));
            struct _nir_load_global_indices idx{};
            idx.access = static_cast<enum gl_access_qualifier>(
                nir_intrinsic_access(intr) | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            idx.align_mul = std::max(1u, nir_intrinsic_align_mul(intr));
            idx.align_offset = nir_intrinsic_align_offset(intr);
            nir_def *val = _nir_build_load_global(
                b, intr->def.num_components, intr->def.bit_size, addr, idx);
            nir_def_rewrite_uses(&intr->def, val);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_load_ssbo: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *off = intr->src[1].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, off));
            struct _nir_load_global_indices idx{};
            idx.access = nir_intrinsic_access(intr);
            idx.align_mul = std::max(1u, nir_intrinsic_align_mul(intr));
            idx.align_offset = nir_intrinsic_align_offset(intr);
            nir_def *val = _nir_build_load_global(
                b, intr->def.num_components, intr->def.bit_size, addr, idx);
            nir_def_rewrite_uses(&intr->def, val);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_store_ssbo: {
            nir_def *val = intr->src[0].ssa;
            nir_def *slot = intr->src[1].ssa;
            nir_def *off = intr->src[2].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, off));
            struct _nir_store_global_indices idx{};
            idx.write_mask = nir_intrinsic_write_mask(intr);
            idx.access = nir_intrinsic_access(intr);
            idx.align_mul = std::max(1u, nir_intrinsic_align_mul(intr));
            idx.align_offset = nir_intrinsic_align_offset(intr);
            _nir_build_store_global(b, val, addr, idx);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_ssbo_atomic: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *off = intr->src[1].ssa;
            nir_def *data = intr->src[2].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, off));
            struct _nir_global_atomic_indices idx{};
            idx.atomic_op = nir_intrinsic_atomic_op(intr);
            nir_def *val = _nir_build_global_atomic(b, intr->def.bit_size, addr, data, idx);
            nir_def_rewrite_uses(&intr->def, val);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_ssbo_atomic_swap: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *off = intr->src[1].ssa;
            nir_def *cmp = intr->src[2].ssa;
            nir_def *data = intr->src[3].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, off));
            struct _nir_global_atomic_swap_indices idx{};
            idx.atomic_op = nir_intrinsic_atomic_op(intr);
            nir_def *val = _nir_build_global_atomic_swap(
                b, intr->def.bit_size, addr, cmp, data, idx);
            nir_def_rewrite_uses(&intr->def, val);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_get_ssbo_size: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *c0 = nir_imm_int(b, 0);
            nir_def *sz_off = nir_iadd_imm(b, nir_imul_imm(b, slot, 16), 8);
            struct _nir_ldc_nv_indices lidx{};
            lidx.align_mul = 4;
            lidx.align_offset = 0;
            nir_def *val = _nir_build_ldc_nv(b, 1, 32, c0, sz_off, lidx);
            nir_def_rewrite_uses(&intr->def, val);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_load_num_workgroups: {
            nir_def *c0 = nir_imm_int(b, 0);
            nir_def *off = nir_imm_int(b, static_cast<int>(NM_NAK_CB0_NUM_WG_OFFSET));
            struct _nir_ldc_nv_indices lidx{};
            lidx.align_mul = 16;
            lidx.align_offset = 0;
            nir_def *val = _nir_build_ldc_nv(b, 3, 32, c0, off, lidx);
            nir_def_rewrite_uses(&intr->def, val);
            nir_instr_remove(&intr->instr);
            return true;
        }
        default:
            return false;
    }
}

bool lower_air_descriptors_to_nak(nir_shader *nir) {
    return nir_shader_intrinsics_pass(
        nir, lower_air_desc_intr, nir_metadata_control_flow, nullptr);
}
#endif

void serialize_meta(std::vector<uint8_t> &b, const NmNakShaderMeta &m) {
    put_u32(b, m.chip_id);
    put_u32(b, m.sm);
    put_u32(b, m.stage);
    put_u32(b, m.num_gprs);
    put_u32(b, m.num_control_barriers);
    put_u32(b, m.max_warps_per_sm);
    put_u32(b, m.num_instrs);
    put_u32(b, m.num_spills_to_mem);
    put_u32(b, m.num_fills_from_mem);
    put_u32(b, m.slm_size);
    put_u32(b, m.crs_size);
    put_u32(b, m.local_size[0]);
    put_u32(b, m.local_size[1]);
    put_u32(b, m.local_size[2]);
    put_u32(b, m.smem_size);
    put_u32(b, m.writes_depth);
    put_u32(b, m.early_fragment_tests);
    put_u32(b, m.uses_sample_shading);
    put_u32(b, m.cb0_root_size);
    put_u32(b, m.sass_bytes);
    put_u32(b, m.sph_size_b);
    for (uint32_t i = 0; i < NM_NAK_MAX_SPH_DWORDS; ++i) put_u32(b, m.sph_hdr[i]);
    put_u32(b, m.qmd_size_b);
    for (uint32_t i = 0; i < NM_NAK_MAX_QMD_DWORDS; ++i) put_u32(b, m.qmd_template[i]);
    put_bytes(b, m.sass_sha256, 32);
}

bool deserialize_meta(Reader &rd, NmNakShaderMeta &m) {
    bool ok =
        rd.get_u32(m.chip_id) && rd.get_u32(m.sm) && rd.get_u32(m.stage) &&
        rd.get_u32(m.num_gprs) && rd.get_u32(m.num_control_barriers) &&
        rd.get_u32(m.max_warps_per_sm) && rd.get_u32(m.num_instrs) &&
        rd.get_u32(m.num_spills_to_mem) && rd.get_u32(m.num_fills_from_mem) &&
        rd.get_u32(m.slm_size) && rd.get_u32(m.crs_size) &&
        rd.get_u32(m.local_size[0]) && rd.get_u32(m.local_size[1]) &&
        rd.get_u32(m.local_size[2]) && rd.get_u32(m.smem_size) &&
        rd.get_u32(m.writes_depth) && rd.get_u32(m.early_fragment_tests) &&
        rd.get_u32(m.uses_sample_shading) && rd.get_u32(m.cb0_root_size) &&
        rd.get_u32(m.sass_bytes) && rd.get_u32(m.sph_size_b);
    if (!ok) return false;
    for (uint32_t i = 0; i < NM_NAK_MAX_SPH_DWORDS; ++i) {
        if (!rd.get_u32(m.sph_hdr[i])) return false;
    }
    if (!rd.get_u32(m.qmd_size_b)) return false;
    for (uint32_t i = 0; i < NM_NAK_MAX_QMD_DWORDS; ++i) {
        if (!rd.get_u32(m.qmd_template[i])) return false;
    }
    return rd.get_bytes(m.sass_sha256, 32);
}

std::string cache_subdir(const std::string &dir, const NmAirCacheKey &key) {
    char s0[3] = {key.hex[0], key.hex[1], '\0'};
    char s1[3] = {key.hex[2], key.hex[3], '\0'};
    return dir + "/" + s0 + "/" + s1;
}

std::string cache_path(const std::string &dir, const NmAirCacheKey &key) {
    return cache_subdir(dir, key) + "/" + std::string(key.hex) + ".nmnak";
}

} // namespace

#ifdef NM_AIR_HAS_NAK
namespace nm::air {
NmAirStatus compile_air_module_to_nak(NmNakCompiler *compiler,
                                      const AirModule &mod,
                                      const AirEntryPointMeta &entry,
                                      const LoweringOptions &lopts,
                                      NmNakCompiledShader *out_shader) {
    if (!compiler || !compiler->nak || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_shader, 0, sizeof(*out_shader));
    if (entry.stage != AirStage::Vertex &&
        entry.stage != AirStage::Fragment &&
        entry.stage != AirStage::Compute) {
        out_shader->error_detail_utf8 = dup_cstr("unsupported AIR stage for NAK compilation");
        return NM_AIR_ERR_UNSUPPORTED_STAGE;
    }

    NirBuildOutput built = lower_air_to_nir_opts(
        nak_nir_options(compiler->nak), mod, entry, lopts);
    if (built.status != NM_AIR_OK || !built.nir) {
        out_shader->error_detail_utf8 = dup_cstr(built.error_detail);
        if (built.nir) ralloc_free(built.nir);
        return built.status != NM_AIR_OK ? built.status : NM_AIR_ERR_NIR_LOWERING_FAILED;
    }

    nir_shader *nir = built.nir;
    if (entry.stage == AirStage::Compute) {
        for (int i = 0; i < 3; ++i) {
            if (nir->info.workgroup_size[i] == 0) {
                nir->info.workgroup_size[i] =
                    lopts.local_size_override[i] ? lopts.local_size_override[i] : 1u;
            }
        }
    }

    nak_preprocess_nir(nir, compiler->nak);
    lower_air_descriptors_to_nak(nir);
    NIR_PASS(_, nir, nir_opt_constant_folding);
    NIR_PASS(_, nir, nir_opt_dce);
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

    std::string nir_text;
    if (lopts.capture_nir) nir_text = nir_to_string(nir);

    struct nak_fs_key fs_key{};
    fs_key.uses_underestimate = true;
    const struct nak_fs_key *fs_key_ptr =
        (entry.stage == AirStage::Fragment) ? &fs_key : nullptr;

    struct nak_shader_bin *bin = nak_compile_shader(
        nir, lopts.capture_disasm, compiler->nak, static_cast<nir_variable_mode>(0),
        fs_key_ptr, false);
    ralloc_free(nir);

    if (!bin || !bin->code || bin->code_size == 0) {
        if (bin) nak_shader_bin_destroy(bin);
        out_shader->error_detail_utf8 = dup_cstr("nak_compile_shader failed");
        return NM_AIR_ERR_IR3_COMPILE_FAILED;
    }

    NmNakShaderMeta &m = out_shader->meta;
    m.chip_id = compiler->chip_id;
    m.sm = bin->info.sm;
    m.stage = (entry.stage == AirStage::Vertex)     ? NM_AIR_STAGE_VERTEX
              : (entry.stage == AirStage::Fragment) ? NM_AIR_STAGE_FRAGMENT
                                                    : NM_AIR_STAGE_COMPUTE;
    m.num_gprs = bin->info.num_gprs;
    m.num_control_barriers = bin->info.num_control_barriers;
    m.max_warps_per_sm = bin->info.max_warps_per_sm;
    m.num_instrs = bin->info.num_instrs;
    m.num_spills_to_mem = bin->info.num_spills_to_mem;
    m.num_fills_from_mem = bin->info.num_fills_from_mem;
    m.slm_size = bin->info.slm_size;
    m.crs_size = bin->info.crs_size;
    m.cb0_root_size = NM_NAK_CB0_ROOT_SIZE_BYTES;
    m.sass_bytes = bin->code_size;
    std::memcpy(m.sph_hdr, bin->info.hdr, sizeof(m.sph_hdr));
    m.sph_size_b = (m.stage == NM_AIR_STAGE_COMPUTE) ? 0u : compiler->target.sph_size_b;

    if (m.stage == NM_AIR_STAGE_COMPUTE) {
        m.local_size[0] = bin->info.cs.local_size[0];
        m.local_size[1] = bin->info.cs.local_size[1];
        m.local_size[2] = bin->info.cs.local_size[2];
        m.smem_size = bin->info.cs.smem_size;

        struct nak_qmd_info qinfo{};
        qinfo.addr = 0;
        qinfo.smem_size = m.smem_size;
        qinfo.global_size[0] = 1;
        qinfo.global_size[1] = 1;
        qinfo.global_size[2] = 1;
        qinfo.num_cbufs = 1;
        qinfo.cbufs[0].index = 0;
        qinfo.cbufs[0].size = NM_NAK_CB0_ROOT_SIZE_BYTES;
        qinfo.cbufs[0].addr = 0;

        m.qmd_size_b = nak_qmd_size_B(&compiler->dev);
        nak_fill_qmd(&compiler->dev, &bin->info, &qinfo, m.qmd_template, m.qmd_size_b);
    } else if (m.stage == NM_AIR_STAGE_FRAGMENT) {
        m.writes_depth = bin->info.fs.writes_depth ? 1u : 0u;
        m.early_fragment_tests = bin->info.fs.early_fragment_tests ? 1u : 0u;
        m.uses_sample_shading = bin->info.fs.uses_sample_shading ? 1u : 0u;
    }

    out_shader->sass_bytes = static_cast<uint8_t *>(std::malloc(bin->code_size));
    if (!out_shader->sass_bytes) {
        nak_shader_bin_destroy(bin);
        out_shader->error_detail_utf8 = dup_cstr("OOM allocating SASS output");
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    std::memcpy(out_shader->sass_bytes, bin->code, bin->code_size);
    out_shader->sass_byte_count = bin->code_size;
    sha256_bytes(out_shader->sass_bytes, out_shader->sass_byte_count, m.sass_sha256);

    if (lopts.capture_disasm && bin->asm_str) {
        out_shader->asm_utf8 = dup_cstr(bin->asm_str, &out_shader->asm_bytes);
    }
    if (!nir_text.empty()) {
        out_shader->nir_utf8 = dup_cstr(nir_text, &out_shader->nir_bytes);
    }
    nak_shader_bin_destroy(bin);

    bool oom = false;
    out_shader->bindings = dup_vec(built.meta.bindings, &out_shader->binding_count, oom);
    out_shader->inputs = dup_vec(built.meta.inputs, &out_shader->input_count, oom);
    out_shader->outputs = dup_vec(built.meta.outputs, &out_shader->output_count, oom);
    out_shader->func_constants = dup_vec(built.meta.func_constants, &out_shader->func_constant_count, oom);
    out_shader->inline_samplers = dup_vec(built.meta.inline_samplers, &out_shader->inline_sampler_count, oom);
    if (oom) {
        nm_nak_shader_free(out_shader);
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    return NM_AIR_OK;
}
} // namespace nm::air
#endif

extern "C" {

NmAirStatus nm_nak_target_info(uint32_t chip_id, NmNakTargetInfo *out_info) {
    if (!out_info) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_info, 0, sizeof(*out_info));
#ifdef NM_AIR_HAS_NAK
    struct nv_device_info dev{};
    if (!fill_nv_device_info(chip_id, &dev, out_info)) {
        return NM_AIR_ERR_UNSUPPORTED_CHIP;
    }
#else
    if (!fill_nv_device_info(chip_id, out_info)) {
        return NM_AIR_ERR_UNSUPPORTED_CHIP;
    }
#endif
    return NM_AIR_OK;
}

NmAirStatus nm_nak_compiler_create(uint32_t chip_id, NmNakCompiler **out_compiler) {
    if (!out_compiler) return NM_AIR_ERR_INVALID_ARGUMENT;
    *out_compiler = nullptr;
#ifndef NM_AIR_HAS_NAK
    (void)chip_id;
    return NM_AIR_ERR_BACKEND_UNAVAILABLE;
#else
    auto *ctx = new (std::nothrow) NmNakCompiler();
    if (!ctx) return NM_AIR_ERR_OUT_OF_MEMORY;
    ctx->chip_id = chip_id;
    if (!fill_nv_device_info(chip_id, &ctx->dev, &ctx->target)) {
        delete ctx;
        return NM_AIR_ERR_UNSUPPORTED_CHIP;
    }
    ctx->nak = nak_compiler_create(&ctx->dev);
    if (!ctx->nak) {
        delete ctx;
        return NM_AIR_ERR_BACKEND_UNAVAILABLE;
    }
    ctx->target.qmd_size_b = nak_qmd_size_B(&ctx->dev);
    glsl_type_singleton_init_or_ref();
    *out_compiler = ctx;
    return NM_AIR_OK;
#endif
}

void nm_nak_compiler_destroy(NmNakCompiler *compiler) {
    if (!compiler) return;
#ifdef NM_AIR_HAS_NAK
    glsl_type_singleton_decref();
    if (compiler->nak) nak_compiler_destroy(compiler->nak);
#endif
    delete compiler;
}

const char *nm_nak_compiler_revision(void) {
    return kNakRevision;
}

void nm_nak_shader_free(NmNakCompiledShader *shader) {
    if (!shader) return;
    std::free(shader->sass_bytes);
    std::free(shader->asm_utf8);
    std::free(shader->nir_utf8);
    std::free(shader->error_detail_utf8);
    std::free(shader->bindings);
    std::free(shader->inputs);
    std::free(shader->outputs);
    std::free(shader->func_constants);
    std::free(shader->inline_samplers);
    std::memset(shader, 0, sizeof(*shader));
}

NmAirStatus nm_nak_compile(NmNakCompiler *compiler,
                           const NmAirCompileRequest *req,
                           NmNakCompiledShader *out_shader) {
    if (!compiler || !req || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_shader, 0, sizeof(*out_shader));
#ifndef NM_AIR_HAS_NAK
    out_shader->error_detail_utf8 = dup_cstr("air-to-nir compiled without NM_AIR_HAS_NAK");
    return NM_AIR_ERR_BACKEND_UNAVAILABLE;
#else
    if (!compiler->nak) return NM_AIR_ERR_BACKEND_UNAVAILABLE;
    if (req->missing_linked_function_count > 0) {
        out_shader->error_detail_utf8 = dup_cstr("missing linked function(s)");
        return NM_AIR_ERR_MISSING_LINKED_FUNCTION;
    }

    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    nm::air::MtlbArchive arc;
    std::string target_fn = req->function_name ? req->function_name : "";
    std::string err;

    if (req->metallib_bytes && req->metallib_size > 0) {
        const bool verify_sha = (req->flags & NM_AIR_FLAG_VERIFY_MTLB_SHA) != 0;
        if (!nm::air::parse_mtlb(req->metallib_bytes, req->metallib_size, verify_sha, arc, err)) {
            out_shader->error_detail_utf8 = dup_cstr(err);
            return NM_AIR_ERR_INVALID_MTLB;
        }
        const nm::air::MtlbFunctionEntry *fe = nullptr;
        if (!target_fn.empty()) {
            fe = arc.find_function(target_fn);
        } else if (arc.functions.size() == 1u) {
            fe = &arc.functions[0];
            target_fn = fe->name;
        }
        if (!fe || !fe->has_bitcode || !fe->bitcode_ptr || fe->bitcode_size == 0) {
            out_shader->error_detail_utf8 = dup_cstr("function not found in metallib: " + target_fn);
            return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        }
        if ((req->flags & NM_AIR_FLAG_VERIFY_MTLB_SHA) != 0 && fe->wrapper_ptr && fe->wrapper_size > 0) {
            uint8_t digest[32]{};
            nm::air::sha256_bytes(fe->wrapper_ptr, fe->wrapper_size, digest);
            if (std::memcmp(digest, fe->sha256, 32) != 0) {
                out_shader->error_detail_utf8 = dup_cstr("MTLB per-function SHA-256 mismatch");
                return NM_AIR_ERR_INVALID_MTLB;
            }
        }
        bc_ptr = fe->bitcode_ptr;
        bc_size = fe->bitcode_size;
    } else if (req->bitcode_bytes && req->bitcode_size > 0) {
        bc_ptr = req->bitcode_bytes;
        bc_size = req->bitcode_size;
    } else {
        out_shader->error_detail_utf8 = dup_cstr("neither metallib_bytes nor bitcode_bytes supplied");
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    nm::air::AirModule mod;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err) ||
        !nm::air::parse_air_metadata(mod, err)) {
        out_shader->error_detail_utf8 = dup_cstr(err);
        return NM_AIR_ERR_INVALID_BITCODE;
    }

    const nm::air::AirEntryPointMeta *entry = nullptr;
    for (const auto &ep : mod.entries) {
        if (target_fn.empty() || ep.func_name == target_fn) {
            entry = &ep;
            break;
        }
    }
    if (!entry && target_fn.empty() && mod.entries.size() == 1u) {
        entry = &mod.entries[0];
    }
    if (!entry) {
        out_shader->error_detail_utf8 = dup_cstr("AIR entry metadata not found for: " + target_fn);
        return NM_AIR_ERR_FUNCTION_NOT_FOUND;
    }
    if (entry->stage != nm::air::AirStage::Vertex &&
        entry->stage != nm::air::AirStage::Fragment &&
        entry->stage != nm::air::AirStage::Compute) {
        out_shader->error_detail_utf8 = dup_cstr("unsupported AIR stage for NAK compilation");
        return NM_AIR_ERR_UNSUPPORTED_STAGE;
    }

    nm::air::LoweringOptions lopts;
    lopts.allow_fp16 = (req->flags & NM_AIR_FLAG_ALLOW_FP16) != 0;
    lopts.bindless = false; /* NAK uses cb0 root descriptor table + global loads/stores */
    lopts.capture_disasm = (req->flags & NM_AIR_FLAG_CAPTURE_DISASM) != 0;
    lopts.capture_nir = (req->flags & NM_AIR_FLAG_CAPTURE_NIR) != 0;
    for (int i = 0; i < 3; ++i) lopts.local_size_override[i] = req->local_size_override[i];
    if (req->func_constants && req->func_constant_count > 0) {
        for (uint32_t i = 0; i < req->func_constant_count; ++i) {
            nm::air::FuncConstBinding fb;
            fb.index = req->func_constants[i].index;
            fb.type = req->func_constants[i].type;
            fb.size = req->func_constants[i].size;
            std::memcpy(fb.data, req->func_constants[i].data, sizeof(fb.data));
            lopts.func_constants[fb.index] = fb;
        }
    }

    return nm::air::compile_air_module_to_nak(compiler, mod, *entry, lopts, out_shader);
#endif
}

NmAirStatus nm_nak_cache_compute_key(uint32_t chip_id,
                                     const NmAirCompileRequest *req,
                                     NmAirCacheKey *out_key) {
    if (!req || !out_key) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_key, 0, sizeof(*out_key));
    if (!fill_nv_device_info(chip_id,
#ifdef NM_AIR_HAS_NAK
                             nullptr,
#endif
                             nullptr)) {
        return NM_AIR_ERR_UNSUPPORTED_CHIP;
    }

    std::vector<uint8_t> buf;
    buf.reserve(512);
    put_u32(buf, NM_NAK_CACHE_MAGIC);
    put_u32(buf, NM_NAK_CACHE_FORMAT_VERSION);
    put_u32(buf, NM_AIR_CABI_VERSION);
    put_u32(buf, chip_id);
    put_lstr(buf, nm_nak_compiler_revision());
    const uint32_t sem_flags = req->flags & ~(NM_AIR_FLAG_CAPTURE_DISASM | NM_AIR_FLAG_CAPTURE_NIR | NM_AIR_FLAG_VERIFY_MTLB_SHA);
    put_u32(buf, sem_flags);
    put_u32(buf, req->local_size_override[0]);
    put_u32(buf, req->local_size_override[1]);
    put_u32(buf, req->local_size_override[2]);
    put_lstr(buf, req->function_name ? req->function_name : "");

    uint8_t payload_sha[32]{};
    if (req->metallib_bytes && req->metallib_size > 0) {
        put_u32(buf, 1u);
        put_u64(buf, req->metallib_size);
        nm::air::sha256_bytes(req->metallib_bytes, req->metallib_size, payload_sha);
    } else if (req->bitcode_bytes && req->bitcode_size > 0) {
        put_u32(buf, 2u);
        put_u64(buf, req->bitcode_size);
        nm::air::sha256_bytes(req->bitcode_bytes, req->bitcode_size, payload_sha);
    } else {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    put_bytes(buf, payload_sha, 32);

    std::vector<NmAirFuncConstValue> fcs;
    for (uint32_t i = 0; i < req->func_constant_count; ++i) {
        if (!req->func_constants) return NM_AIR_ERR_INVALID_ARGUMENT;
        fcs.push_back(req->func_constants[i]);
    }
    std::sort(fcs.begin(), fcs.end(), [](const auto &a, const auto &b) {
        return a.index < b.index;
    });
    put_u32(buf, static_cast<uint32_t>(fcs.size()));
    for (const auto &fc : fcs) {
        put_u32(buf, fc.index);
        put_u32(buf, fc.type);
        put_u32(buf, fc.size);
        put_bytes(buf, fc.data, std::min<size_t>(fc.size, sizeof(fc.data)));
    }

    nm::air::sha256_bytes(buf.data(), buf.size(), out_key->bytes);
    key_to_hex(out_key->bytes, out_key->hex);
    return NM_AIR_OK;
}

NmAirCacheStatus nm_nak_cache_store(const char *cache_dir,
                                    const NmAirCacheKey *key,
                                    const NmNakCompiledShader *shader) {
    if (!cache_dir || !cache_dir[0] || !key || !shader ||
        !shader->sass_bytes || shader->sass_byte_count == 0) {
        return NM_AIR_CACHE_ERR_INVALID;
    }
    if (shader->sass_byte_count > kMaxNakCacheBytes) return NM_AIR_CACHE_ERR_INVALID;

    const std::string rev = nm_nak_compiler_revision();
    std::vector<uint8_t> payload;
    payload.reserve(1024u + shader->sass_byte_count);
    put_bytes(payload, rev.data(), rev.size());
    serialize_meta(payload, shader->meta);
    put_bytes(payload, shader->sass_bytes, shader->sass_byte_count);
    if (shader->binding_count) {
        put_bytes(payload, shader->bindings, shader->binding_count * sizeof(NmAirBinding));
    }
    if (shader->input_count) {
        put_bytes(payload, shader->inputs, shader->input_count * sizeof(NmAirIoSlot));
    }
    if (shader->output_count) {
        put_bytes(payload, shader->outputs, shader->output_count * sizeof(NmAirIoSlot));
    }
    if (shader->func_constant_count) {
        put_bytes(payload, shader->func_constants, shader->func_constant_count * sizeof(NmAirFuncConstInfo));
    }
    if (shader->inline_sampler_count) {
        put_bytes(payload, shader->inline_samplers, shader->inline_sampler_count * sizeof(NmAirInlineSamplerInfo));
    }

    if (payload.size() + 128u > kMaxNakCacheBytes) return NM_AIR_CACHE_ERR_INVALID;

    std::vector<uint8_t> file_buf;
    file_buf.reserve(128u + payload.size());
    put_u32(file_buf, NM_NAK_CACHE_MAGIC);
    put_u32(file_buf, NM_NAK_CACHE_FORMAT_VERSION);
    put_u32(file_buf, NM_AIR_CABI_VERSION);
    put_u32(file_buf, shader->meta.chip_id);
    put_u32(file_buf, static_cast<uint32_t>(payload.size()));
    put_u32(file_buf, static_cast<uint32_t>(rev.size()));
    put_u32(file_buf, static_cast<uint32_t>(shader->sass_byte_count));
    put_u32(file_buf, shader->binding_count);
    put_u32(file_buf, shader->input_count);
    put_u32(file_buf, shader->output_count);
    put_u32(file_buf, shader->func_constant_count);
    put_u32(file_buf, shader->inline_sampler_count);
    put_u32(file_buf, 0u);
    put_u32(file_buf, 0u);
    put_u32(file_buf, 0u);
    put_u32(file_buf, 0u);
    put_bytes(file_buf, key->bytes, 32);

    uint8_t digest[32]{};
    if (!nm::air::sha256_bytes_two_part(file_buf.data(), 96, payload.data(), payload.size(), digest)) {
        return NM_AIR_CACHE_ERR_IO;
    }
    put_bytes(file_buf, digest, 32);
    put_bytes(file_buf, payload.data(), payload.size());

    const std::string sub = cache_subdir(cache_dir, *key);
    if (!mkdir_p(sub)) return NM_AIR_CACHE_ERR_IO;
    const std::string final_path = cache_path(cache_dir, *key);
    const uint64_t seq = g_nak_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp_path =
        final_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return NM_AIR_CACHE_ERR_IO;
    const bool ok = write_all(fd, file_buf.data(), file_buf.size()) && (::fsync(fd) == 0);
    const bool closed = (::close(fd) == 0);
    if (!ok || !closed) {
        (void)::unlink(tmp_path.c_str());
        return NM_AIR_CACHE_ERR_IO;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        return NM_AIR_CACHE_ERR_IO;
    }
    const int dfd = ::open(sub.c_str(), O_RDONLY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        (void)::close(dfd);
    }
    return NM_AIR_CACHE_STORED;
}

NmAirCacheStatus nm_nak_cache_load(const char *cache_dir,
                                   uint32_t chip_id,
                                   const NmAirCacheKey *key,
                                   NmNakCompiledShader *out_shader) {
    if (!cache_dir || !cache_dir[0] || !key || !out_shader) {
        return NM_AIR_CACHE_ERR_INVALID;
    }
    std::memset(out_shader, 0, sizeof(*out_shader));
    const std::string path = cache_path(cache_dir, *key);
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return (errno == ENOENT) ? NM_AIR_CACHE_MISS : NM_AIR_CACHE_ERR_IO;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 128 || static_cast<size_t>(st.st_size) > kMaxNakCacheBytes) {
        ::close(fd);
        return NM_AIR_CACHE_ERR_CORRUPT;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(st.st_size));
    size_t got = 0;
    while (got < raw.size()) {
        const ssize_t n = ::read(fd, raw.data() + got, raw.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return NM_AIR_CACHE_ERR_IO;
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    if (got != raw.size()) return NM_AIR_CACHE_ERR_CORRUPT;

    Reader rd{raw.data(), raw.size(), 0};
    uint32_t magic = 0, fmt_ver = 0, cabi_ver = 0, file_chip = 0;
    uint32_t payload_bytes = 0, rev_len = 0, sass_len = 0;
    uint32_t n_bind = 0, n_in = 0, n_out = 0, n_fc = 0, n_ismp = 0;
    uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    uint8_t file_key[32]{}, file_sha[32]{};
    const bool hdr_ok =
        rd.get_u32(magic) && rd.get_u32(fmt_ver) && rd.get_u32(cabi_ver) && rd.get_u32(file_chip) &&
        rd.get_u32(payload_bytes) && rd.get_u32(rev_len) && rd.get_u32(sass_len) &&
        rd.get_u32(n_bind) && rd.get_u32(n_in) && rd.get_u32(n_out) &&
        rd.get_u32(n_fc) && rd.get_u32(n_ismp) &&
        rd.get_u32(r0) && rd.get_u32(r1) && rd.get_u32(r2) && rd.get_u32(r3) &&
        rd.get_bytes(file_key, 32) && rd.get_bytes(file_sha, 32);
    if (!hdr_ok || magic != NM_NAK_CACHE_MAGIC || rd.pos != 128) return NM_AIR_CACHE_ERR_CORRUPT;
    if (fmt_ver != NM_NAK_CACHE_FORMAT_VERSION || cabi_ver != NM_AIR_CABI_VERSION || file_chip != chip_id) {
        return NM_AIR_CACHE_ERR_MISMATCH;
    }
    if (std::memcmp(file_key, key->bytes, 32) != 0) return NM_AIR_CACHE_ERR_MISMATCH;
    if ((r0 | r1 | r2 | r3) != 0u || payload_bytes != raw.size() - 128u ||
        sass_len == 0 || sass_len > payload_bytes || rev_len > 1024u) {
        return NM_AIR_CACHE_ERR_CORRUPT;
    }

    uint8_t calc_sha[32]{};
    if (!nm::air::sha256_bytes_two_part(raw.data(), 96, raw.data() + 128, payload_bytes, calc_sha) ||
        std::memcmp(calc_sha, file_sha, 32) != 0) {
        return NM_AIR_CACHE_ERR_CORRUPT;
    }

    std::string file_rev(rev_len, '\0');
    if (!rd.get_bytes(file_rev.data(), rev_len)) return NM_AIR_CACHE_ERR_CORRUPT;
    if (file_rev != nm_nak_compiler_revision()) return NM_AIR_CACHE_ERR_MISMATCH;

    if (!deserialize_meta(rd, out_shader->meta) ||
        out_shader->meta.chip_id != chip_id ||
        out_shader->meta.sass_bytes != sass_len) {
        nm_nak_shader_free(out_shader);
        return NM_AIR_CACHE_ERR_CORRUPT;
    }

    out_shader->sass_bytes = static_cast<uint8_t *>(std::malloc(sass_len));
    if (!out_shader->sass_bytes) return NM_AIR_CACHE_ERR_OOM;
    out_shader->sass_byte_count = sass_len;
    if (!rd.get_bytes(out_shader->sass_bytes, sass_len)) {
        nm_nak_shader_free(out_shader);
        return NM_AIR_CACHE_ERR_CORRUPT;
    }

    auto read_arr = [&]<typename T>(T *&ptr, uint32_t &out_cnt, uint32_t cnt, uint32_t cap) -> NmAirCacheStatus {
        if (cnt > cap) return NM_AIR_CACHE_ERR_CORRUPT;
        out_cnt = cnt;
        if (cnt == 0) { ptr = nullptr; return NM_AIR_CACHE_HIT; }
        ptr = static_cast<T *>(std::calloc(cnt, sizeof(T)));
        if (!ptr) return NM_AIR_CACHE_ERR_OOM;
        return rd.get_bytes(ptr, cnt * sizeof(T)) ? NM_AIR_CACHE_HIT : NM_AIR_CACHE_ERR_CORRUPT;
    };

    NmAirCacheStatus cst = NM_AIR_CACHE_HIT;
    if ((cst = read_arr(out_shader->bindings, out_shader->binding_count, n_bind, 4096)) != NM_AIR_CACHE_HIT ||
        (cst = read_arr(out_shader->inputs, out_shader->input_count, n_in, 1024)) != NM_AIR_CACHE_HIT ||
        (cst = read_arr(out_shader->outputs, out_shader->output_count, n_out, 1024)) != NM_AIR_CACHE_HIT ||
        (cst = read_arr(out_shader->func_constants, out_shader->func_constant_count, n_fc, 4096)) != NM_AIR_CACHE_HIT ||
        (cst = read_arr(out_shader->inline_samplers, out_shader->inline_sampler_count, n_ismp, 256)) != NM_AIR_CACHE_HIT ||
        rd.pos != raw.size()) {
        nm_nak_shader_free(out_shader);
        return (cst != NM_AIR_CACHE_HIT) ? cst : NM_AIR_CACHE_ERR_CORRUPT;
    }
    return NM_AIR_CACHE_HIT;
}

NmAirStatus nm_nak_compile_cached(NmNakCompiler *compiler,
                                  const char *cache_dir,
                                  const NmAirCompileRequest *req,
                                  NmNakCompiledShader *out_shader,
                                  int *out_cache_hit) {
    if (out_cache_hit) *out_cache_hit = 0;
    if (!compiler || !req || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    const bool bypass = (req->flags & (NM_AIR_FLAG_CAPTURE_DISASM | NM_AIR_FLAG_CAPTURE_NIR)) != 0;
    NmAirCacheKey key{};
    const bool have_key = cache_dir && cache_dir[0] && !bypass &&
                          nm_nak_cache_compute_key(compiler->chip_id, req, &key) == NM_AIR_OK;
    if (have_key && nm_nak_cache_load(cache_dir, compiler->chip_id, &key, out_shader) == NM_AIR_CACHE_HIT) {
        if (out_cache_hit) *out_cache_hit = 1;
        return NM_AIR_OK;
    }
    const NmAirStatus st = nm_nak_compile(compiler, req, out_shader);
    if (st == NM_AIR_OK && have_key) {
        (void)nm_nak_cache_store(cache_dir, &key, out_shader);
    }
    return st;
}

} // extern "C"
