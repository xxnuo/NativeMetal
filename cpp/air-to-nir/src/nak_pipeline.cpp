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
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef NM_AIR_HAS_NAK
#include "nouveau/compiler/nak.h"
#include "nouveau/headers/nv_device_info.h"

extern "C" {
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

extern "C" {
NmAirStatus nm_nak_metallib_list_functions(const uint8_t *metallib_bytes,
                                           size_t metallib_size,
                                           int verify_sha256,
                                           NmAirFunctionDesc **out_funcs,
                                           uint32_t *out_count) {
    if (!metallib_bytes || metallib_size == 0 || !out_funcs || !out_count) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    *out_funcs = nullptr;
    *out_count = 0;

    nm::air::MtlbArchive arc;
    std::string err;
    if (!nm::air::parse_mtlb(metallib_bytes, metallib_size, verify_sha256 != 0, arc, err)) {
        return NM_AIR_ERR_INVALID_MTLB;
    }
    if (arc.functions.empty()) return NM_AIR_OK;
    if (arc.functions.size() > SIZE_MAX / sizeof(NmAirFunctionDesc)) {
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    const size_t arr_bytes = arc.functions.size() * sizeof(NmAirFunctionDesc);
    size_t str_bytes = 0;
    for (const auto &f : arc.functions) {
        if (f.name.size() >= SIZE_MAX - str_bytes) return NM_AIR_ERR_OUT_OF_MEMORY;
        str_bytes += f.name.size() + 1u;
    }
    if (str_bytes > SIZE_MAX - arr_bytes) return NM_AIR_ERR_OUT_OF_MEMORY;
    auto *raw = static_cast<uint8_t *>(std::calloc(1u, arr_bytes + str_bytes));
    if (!raw) return NM_AIR_ERR_OUT_OF_MEMORY;

    auto *arr = reinterpret_cast<NmAirFunctionDesc *>(raw);
    char *str_dst = reinterpret_cast<char *>(raw + arr_bytes);
    for (size_t i = 0; i < arc.functions.size(); ++i) {
        const auto &f = arc.functions[i];
        std::memcpy(str_dst, f.name.data(), f.name.size());
        str_dst[f.name.size()] = '\0';
        arr[i].name = str_dst;
        str_dst += f.name.size() + 1u;
        arr[i].stage = f.type;
        arr[i].air_major = f.air_major;
        arr[i].air_minor = f.air_minor;
        arr[i].lang_major = f.lang_major;
        arr[i].lang_minor = f.lang_minor;
        arr[i].bitcode_size = f.bitcode_size;
        std::memcpy(arr[i].sha256, f.sha256, 32);
    }
    *out_funcs = arr;
    *out_count = static_cast<uint32_t>(arc.functions.size());
    return NM_AIR_OK;
}

void nm_nak_metallib_free_functions(NmAirFunctionDesc *funcs) {
    std::free(funcs);
}

NmAirStatus nm_nak_metallib_list_function_constants(const uint8_t *metallib_bytes,
                                                    size_t metallib_size,
                                                    const char *function_name,
                                                    NmAirFuncConstInfo **out_fcs,
                                                    uint32_t *out_count) {
    if (!metallib_bytes || metallib_size == 0 || !out_fcs || !out_count) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    *out_fcs = nullptr;
    *out_count = 0;

    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    nm::air::MtlbArchive arc;
    std::string err;

    if (nm::air::parse_mtlb(metallib_bytes, metallib_size, false, arc, err)) {
        const nm::air::MtlbFunctionEntry *fe = nullptr;
        if (function_name && function_name[0] != '\0') {
            fe = arc.find_function(function_name);
        } else if (arc.functions.size() == 1) {
            fe = &arc.functions[0];
        }
        if (!fe) return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        if (!fe->has_bitcode || !fe->bitcode_ptr || fe->bitcode_size == 0) {
            return NM_AIR_ERR_INVALID_BITCODE;
        }
        bc_ptr = fe->bitcode_ptr;
        bc_size = fe->bitcode_size;
    } else if (!nm::air::unwrap_bitcode(metallib_bytes, metallib_size, bc_ptr, bc_size, err)) {
        return NM_AIR_ERR_INVALID_MTLB;
    }

    struct FcListCache {
        std::mutex mu;
        std::unordered_map<std::string, std::vector<NmAirFuncConstInfo>> map;
    };
    static FcListCache &fc_cache = *new FcListCache();
    uint8_t bc_digest[32]{};
    nm::air::sha256_bytes(bc_ptr, bc_size, bc_digest);
    std::string fc_key;
    fc_key.reserve(32u + sizeof(size_t) + 64u);
    fc_key.append(reinterpret_cast<const char *>(bc_digest), 32u);
    fc_key.append(reinterpret_cast<const char *>(&bc_size), sizeof(bc_size));
    if (function_name) fc_key.append(function_name);
    {
        std::lock_guard<std::mutex> lk(fc_cache.mu);
        auto it = fc_cache.map.find(fc_key);
        if (it != fc_cache.map.end()) {
            const auto &vec = it->second;
            if (vec.empty()) return NM_AIR_OK;
            auto *cached_arr = static_cast<NmAirFuncConstInfo *>(
                std::calloc(vec.size(), sizeof(NmAirFuncConstInfo)));
            if (!cached_arr) return NM_AIR_ERR_OUT_OF_MEMORY;
            std::memcpy(cached_arr, vec.data(), vec.size() * sizeof(NmAirFuncConstInfo));
            *out_fcs = cached_arr;
            *out_count = static_cast<uint32_t>(vec.size());
            return NM_AIR_OK;
        }
    }

    nm::air::AirModule mod;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err)) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }
    if (!nm::air::parse_air_metadata(mod, err)) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }

    std::vector<NmAirFuncConstInfo> built(mod.func_constants.size());
    for (size_t i = 0; i < mod.func_constants.size(); ++i) {
        const auto &fc = mod.func_constants[i];
        built[i].index = fc.index;
        built[i].type = nm::air::encode_air_fc_type_str(fc.type_name);
        built[i].required = fc.required ? 1u : 0u;
        built[i].specialized = 0u;
        std::snprintf(built[i].name, sizeof(built[i].name), "%s", fc.user_name.c_str());
    }
    {
        std::lock_guard<std::mutex> lk(fc_cache.mu);
        if (fc_cache.map.size() >= 512u) fc_cache.map.clear();
        fc_cache.map.emplace(std::move(fc_key), built);
    }
    if (built.empty()) {
        return NM_AIR_OK;
    }
    auto *arr = static_cast<NmAirFuncConstInfo *>(
        std::calloc(built.size(), sizeof(NmAirFuncConstInfo)));
    if (!arr) return NM_AIR_ERR_OUT_OF_MEMORY;
    std::memcpy(arr, built.data(), built.size() * sizeof(NmAirFuncConstInfo));
    *out_fcs = arr;
    *out_count = static_cast<uint32_t>(built.size());
    return NM_AIR_OK;
}

void nm_nak_metallib_free_function_constants(NmAirFuncConstInfo *fcs) {
    std::free(fcs);
}
}

struct NmNakCompiler {
    uint32_t chip_id = 0;
#ifdef NM_AIR_HAS_NAK
    struct nv_device_info dev{};
    struct nak_compiler *nak = nullptr;
    nir_shader_compiler_options nir_opts_gfx{};
    nir_shader_compiler_options nir_opts_cs{};
    NmNakTargetInfo target{};
#endif
};

namespace {

constexpr const char *kNakRevision =
    "air-to-nak-v12+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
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
    nir_def *clamped = nir_iand_imm(b, slot_u32, static_cast<int>(NM_NAK_CB0_MAX_BUF_SLOTS - 1u));
    nir_def *slot_off = nir_imul_imm(b, clamped, 16);
    struct _nir_ldc_nv_indices lidx{};
    lidx.align_mul = 16;
    lidx.align_offset = 0;
    nir_def *pair = _nir_build_ldc_nv(b, 2, 32, c0, slot_off, lidx);
    return nir_pack_64_2x32(b, pair);
}

static nir_def *load_cb0_buf_size(nir_builder *b, nir_def *slot_u32) {
    nir_def *c0 = nir_imm_int(b, 0);
    nir_def *clamped = nir_iand_imm(b, slot_u32, static_cast<int>(NM_NAK_CB0_MAX_BUF_SLOTS - 1u));
    nir_def *sz_off = nir_iadd_imm(b, nir_imul_imm(b, clamped, 16), 8);
    struct _nir_ldc_nv_indices lidx{};
    lidx.align_mul = 4;
    lidx.align_offset = 0;
    return _nir_build_ldc_nv(b, 1, 32, c0, sz_off, lidx);
}

static nir_def *load_cb0_tex_desc(nir_builder *b, nir_def *slot_u32) {
    nir_def *c0 = nir_imm_int(b, 0);
    nir_def *is_fbf = nir_uge_imm(b, slot_u32, 192);
    nir_def *fbf_idx = nir_iand_imm(b, nir_iadd_imm(b, slot_u32, -192),
                                    static_cast<int>(NM_NAK_CB0_MAX_FB_FETCH_SLOTS - 1u));
    nir_def *fbf_off = nir_iadd_imm(b, nir_imul_imm(b, fbf_idx, 16),
                                    static_cast<int>(NM_NAK_CB0_FB_FETCH_OFFSET));
    nir_def *tex_idx = nir_umin(b, slot_u32, nir_imm_int(b, static_cast<int>(NM_NAK_CB0_MAX_TEX_SLOTS - 1u)));
    nir_def *tex_off = nir_iadd_imm(b, nir_imul_imm(b, tex_idx, 16),
                                    static_cast<int>(NM_NAK_CB0_TEX_OFFSET));
    nir_def *off = nir_bcsel(b, is_fbf, fbf_off, tex_off);
    struct _nir_ldc_nv_indices lidx{};
    lidx.align_mul = 16;
    lidx.align_offset = 0;
    return _nir_build_ldc_nv(b, 4, 32, c0, off, lidx);
}

static nir_def *load_cb0_sampler_flags(nir_builder *b, nir_def *smp_slot_u32) {
    nir_def *c0 = nir_imm_int(b, 0);
    nir_def *off = nir_iadd_imm(b, nir_imul_imm(b, nir_iand_imm(b, smp_slot_u32, 15), 4),
                                static_cast<int>(NM_NAK_CB0_SAMPLER_OFFSET));
    struct _nir_ldc_nv_indices lidx{};
    lidx.align_mul = 4;
    lidx.align_offset = 0;
    return _nir_build_ldc_nv(b, 1, 32, c0, off, lidx);
}

static void pack_and_store_pitch_pixel(nir_builder *b,
                                       nir_def *addr,
                                       nir_def *fmt_code,
                                       nir_def *rgba_f32) {
    nir_def *r = nir_channel(b, rgba_f32, 0);
    nir_def *g = nir_channel(b, rgba_f32, 1);
    nir_def *bl = nir_channel(b, rgba_f32, 2);
    nir_def *a = nir_channel(b, rgba_f32, 3);

    auto to_unorm = [&](nir_def *c, double scale) {
        return nir_f2u32(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_fsat(b, c), scale), 0.5));
    };
    nir_def *u8_r = nir_iand_imm(b, to_unorm(r, 255.0), 0xFF);
    nir_def *u8_g = nir_iand_imm(b, to_unorm(g, 255.0), 0xFF);
    nir_def *u8_b = nir_iand_imm(b, to_unorm(bl, 255.0), 0xFF);
    nir_def *u8_a = nir_iand_imm(b, to_unorm(a, 255.0), 0xFF);

    nir_def *p_bgra = nir_ior(
        b, nir_ior(b, u8_b, nir_ishl_imm(b, u8_g, 8)),
        nir_ior(b, nir_ishl_imm(b, u8_r, 16), nir_ishl_imm(b, u8_a, 24)));
    nir_def *p_rgba = nir_ior(
        b, nir_ior(b, u8_r, nir_ishl_imm(b, u8_g, 8)),
        nir_ior(b, nir_ishl_imm(b, u8_b, 16), nir_ishl_imm(b, u8_a, 24)));
    nir_def *r10 = nir_iand_imm(b, to_unorm(r, 1023.0), 0x3FF);
    nir_def *g10 = nir_iand_imm(b, to_unorm(g, 1023.0), 0x3FF);
    nir_def *b10 = nir_iand_imm(b, to_unorm(bl, 1023.0), 0x3FF);
    nir_def *a2  = nir_iand_imm(b, to_unorm(a, 3.0), 0x3);
    nir_def *p_bgr10 = nir_ior(
        b, nir_ior(b, b10, nir_ishl_imm(b, g10, 10)),
        nir_ior(b, nir_ishl_imm(b, r10, 20), nir_ishl_imm(b, a2, 30)));
    nir_def *p32 = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 1), p_rgba,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 6), p_bgr10, p_bgra));

    nir_push_if(b, nir_ieq_imm(b, fmt_code, 2));
    {
        nir_def *lo = nir_pack_half_2x16_split(b, r, g);
        nir_def *hi = nir_pack_half_2x16_split(b, bl, a);
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x3;
        sidx.align_mul = 8;
        sidx.align_offset = 0;
        _nir_build_store_global(b, nir_vec2(b, lo, hi), addr, sidx);
    }
    nir_push_else(b, nullptr);
    nir_push_if(b, nir_ieq_imm(b, fmt_code, 7));
    {
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0xF;
        sidx.align_mul = 16;
        sidx.align_offset = 0;
        _nir_build_store_global(b, nir_vec4(b, r, g, bl, a), addr, sidx);
    }
    nir_push_else(b, nullptr);
    nir_push_if(b, nir_ior(b, nir_ieq_imm(b, fmt_code, 3), nir_ieq_imm(b, fmt_code, 4)));
    {
        nir_def *b8 = nir_u2u8(b, nir_bcsel(b, nir_ieq_imm(b, fmt_code, 4), u8_a, u8_r));
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x1;
        sidx.align_mul = 1;
        sidx.align_offset = 0;
        _nir_build_store_global(b, b8, addr, sidx);
    }
    nir_push_else(b, nullptr);
    nir_push_if(b, nir_ieq_imm(b, fmt_code, 5));
    {
        nir_def *b16 = nir_u2u16(b, nir_ior(b, u8_r, nir_ishl_imm(b, u8_g, 8)));
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x1;
        sidx.align_mul = 2;
        sidx.align_offset = 0;
        _nir_build_store_global(b, b16, addr, sidx);
    }
    nir_push_else(b, nullptr);
    {
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x1;
        sidx.align_mul = 4;
        sidx.align_offset = 0;
        _nir_build_store_global(b, p32, addr, sidx);
    }
    nir_pop_if(b, nullptr);
    nir_pop_if(b, nullptr);
    nir_pop_if(b, nullptr);
    nir_pop_if(b, nullptr);
}

bool lower_air_desc_intr(nir_builder *b, nir_intrinsic_instr *intr, void *) {
    b->cursor = nir_before_instr(&intr->instr);

    switch (intr->intrinsic) {
        case nir_intrinsic_load_ubo: {
            if (nir_src_is_const(intr->src[0]) && nir_src_as_uint(intr->src[0]) == 31u &&
                nir_src_is_const(intr->src[1])) {
                const uint32_t ubo_off = static_cast<uint32_t>(nir_src_as_uint(intr->src[1]));
                if (ubo_off >= 384u && ubo_off < 400u) {
                    nir_def *c0 = nir_imm_int(b, 0);
                    nir_def *cb_off = nir_imm_int(
                        b, static_cast<int>(NM_NAK_CB0_IMAGEBLOCK_OFFSET + (ubo_off - 384u)));
                    struct _nir_ldc_nv_indices lidx{};
                    lidx.align_mul = 4;
                    lidx.align_offset = 0;
                    nir_def *val = _nir_build_ldc_nv(
                        b, intr->def.num_components, intr->def.bit_size, c0, cb_off, lidx);
                    nir_def_rewrite_uses(&intr->def, val);
                    nir_instr_remove(&intr->instr);
                    return true;
                }
            }
            nir_def *slot = intr->src[0].ssa;
            nir_def *off = intr->src[1].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *sz = load_cb0_buf_size(b, slot);
            const unsigned byte_len = std::max(1u, (intr->def.bit_size / 8u) * intr->def.num_components);
            nir_def *in_bounds = nir_iand(
                b, nir_uge_imm(b, sz, static_cast<int>(byte_len)),
                nir_uge(b, nir_iadd_imm(b, sz, -static_cast<int>(byte_len)), off));
            nir_def *safe_off = nir_bcsel(b, in_bounds, off, nir_imm_int(b, 0));
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, safe_off));
            struct _nir_load_global_indices idx{};
            idx.access = static_cast<enum gl_access_qualifier>(
                (nir_intrinsic_access(intr) & ~ACCESS_CAN_REORDER) | ACCESS_NON_WRITEABLE);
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
            nir_def *sz = load_cb0_buf_size(b, slot);
            const unsigned byte_len = std::max(1u, (intr->def.bit_size / 8u) * intr->def.num_components);
            nir_def *in_bounds = nir_iand(
                b, nir_uge_imm(b, sz, static_cast<int>(byte_len)),
                nir_uge(b, nir_iadd_imm(b, sz, -static_cast<int>(byte_len)), off));
            nir_def *safe_off = nir_bcsel(b, in_bounds, off, nir_imm_int(b, 0));
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, safe_off));
            struct _nir_load_global_indices idx{};
            idx.access = static_cast<enum gl_access_qualifier>(
                nir_intrinsic_access(intr) & ~ACCESS_CAN_REORDER);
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
            nir_def *sz = load_cb0_buf_size(b, slot);
            const unsigned byte_len = std::max(1u, (val->bit_size / 8u) * val->num_components);
            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, base, 0),
                nir_iand(b, nir_uge_imm(b, sz, static_cast<int>(byte_len)),
                         nir_uge(b, nir_iadd_imm(b, sz, -static_cast<int>(byte_len)), off)));
            nir_push_if(b, in_bounds);
            {
                nir_def *addr = nir_iadd(b, base, nir_u2u64(b, off));
                struct _nir_store_global_indices idx{};
                idx.write_mask = nir_intrinsic_write_mask(intr);
                idx.access = nir_intrinsic_access(intr);
                idx.align_mul = std::max(1u, nir_intrinsic_align_mul(intr));
                idx.align_offset = nir_intrinsic_align_offset(intr);
                _nir_build_store_global(b, val, addr, idx);
            }
            nir_pop_if(b, nullptr);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_ssbo_atomic: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *off = intr->src[1].ssa;
            nir_def *data = intr->src[2].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *sz = load_cb0_buf_size(b, slot);
            const unsigned byte_len = std::max(1u, intr->def.bit_size / 8u);
            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, base, 0),
                nir_iand(b, nir_uge_imm(b, sz, static_cast<int>(byte_len)),
                         nir_uge(b, nir_iadd_imm(b, sz, -static_cast<int>(byte_len)), off)));
            nir_variable *res_var = nir_local_variable_create(
                b->impl, glsl_uintN_t_type(intr->def.bit_size), "ssbo_atom_res");
            nir_store_var(b, res_var, nir_imm_zero(b, 1, intr->def.bit_size), 0x1);
            nir_push_if(b, in_bounds);
            {
                nir_def *addr = nir_iadd(b, base, nir_u2u64(b, off));
                struct _nir_global_atomic_indices idx{};
                idx.atomic_op = nir_intrinsic_atomic_op(intr);
                nir_def *val = _nir_build_global_atomic(b, intr->def.bit_size, addr, data, idx);
                nir_store_var(b, res_var, val, 0x1);
            }
            nir_pop_if(b, nullptr);
            nir_def_rewrite_uses(&intr->def, nir_load_var(b, res_var));
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_ssbo_atomic_swap: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *off = intr->src[1].ssa;
            nir_def *cmp = intr->src[2].ssa;
            nir_def *data = intr->src[3].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *sz = load_cb0_buf_size(b, slot);
            const unsigned byte_len = std::max(1u, intr->def.bit_size / 8u);
            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, base, 0),
                nir_iand(b, nir_uge_imm(b, sz, static_cast<int>(byte_len)),
                         nir_uge(b, nir_iadd_imm(b, sz, -static_cast<int>(byte_len)), off)));
            nir_variable *res_var = nir_local_variable_create(
                b->impl, glsl_uintN_t_type(intr->def.bit_size), "ssbo_atom_swap_res");
            nir_store_var(b, res_var, nir_imm_zero(b, 1, intr->def.bit_size), 0x1);
            nir_push_if(b, in_bounds);
            {
                nir_def *addr = nir_iadd(b, base, nir_u2u64(b, off));
                struct _nir_global_atomic_swap_indices idx{};
                idx.atomic_op = nir_intrinsic_atomic_op(intr);
                nir_def *val = _nir_build_global_atomic_swap(
                    b, intr->def.bit_size, addr, cmp, data, idx);
                nir_store_var(b, res_var, val, 0x1);
            }
            nir_pop_if(b, nullptr);
            nir_def_rewrite_uses(&intr->def, nir_load_var(b, res_var));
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
        case nir_intrinsic_load_input:
        case nir_intrinsic_load_interpolated_input: {
            if (nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PNTC) {
                return false;
            }
            nir_def *pc = nir_load_point_coord(b);
            if (intr->def.bit_size == 16) pc = nir_f2f16(b, pc);
            pc = nir_trim_vector(b, pc, intr->def.num_components);
            nir_def_rewrite_uses(&intr->def, pc);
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
        case nir_intrinsic_load_workgroup_size: {
            nir_def *c0 = nir_imm_int(b, 0);
            nir_def *off = nir_imm_int(b, static_cast<int>(NM_NAK_CB0_WG_SIZE_OFFSET));
            struct _nir_ldc_nv_indices lidx{};
            lidx.align_mul = 16;
            lidx.align_offset = 0;
            nir_def *val = _nir_build_ldc_nv(b, 3, 32, c0, off, lidx);
            if (intr->def.bit_size != 32) val = nir_u2uN(b, val, intr->def.bit_size);
            val = nir_trim_vector(b, val, intr->def.num_components);
            nir_def_rewrite_uses(&intr->def, val);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_load_num_subgroups: {
            if (!b->shader->info.workgroup_size_variable) return false;
            nir_def *c0 = nir_imm_int(b, 0);
            nir_def *off = nir_imm_int(b, static_cast<int>(NM_NAK_CB0_WG_SIZE_OFFSET));
            struct _nir_ldc_nv_indices lidx{};
            lidx.align_mul = 16;
            lidx.align_offset = 0;
            nir_def *wgs = _nir_build_ldc_nv(b, 3, 32, c0, off, lidx);
            nir_def *total = nir_imul(
                b, nir_imul(b, nir_channel(b, wgs, 0), nir_channel(b, wgs, 1)),
                nir_channel(b, wgs, 2));
            nir_def *num_sg = nir_ushr_imm(b, nir_iadd_imm(b, total, 31), 5);
            if (intr->def.bit_size != 32) num_sg = nir_u2uN(b, num_sg, intr->def.bit_size);
            nir_def_rewrite_uses(&intr->def, num_sg);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_load_subgroup_id: {
            if (!b->shader->info.workgroup_size_variable) return false;
            nir_def *c0 = nir_imm_int(b, 0);
            nir_def *off = nir_imm_int(b, static_cast<int>(NM_NAK_CB0_WG_SIZE_OFFSET));
            struct _nir_ldc_nv_indices lidx{};
            lidx.align_mul = 16;
            lidx.align_offset = 0;
            nir_def *wgs = _nir_build_ldc_nv(b, 3, 32, c0, off, lidx);
            nir_def *lid = nir_load_local_invocation_id(b);
            nir_def *wx = nir_channel(b, wgs, 0);
            nir_def *wy = nir_channel(b, wgs, 1);
            nir_def *flat = nir_iadd(
                b, nir_channel(b, lid, 0),
                nir_iadd(b, nir_imul(b, nir_channel(b, lid, 1), wx),
                         nir_imul(b, nir_channel(b, lid, 2), nir_imul(b, wx, wy))));
            nir_def *sg_id = nir_ushr_imm(b, flat, 5);
            if (intr->def.bit_size != 32) sg_id = nir_u2uN(b, sg_id, intr->def.bit_size);
            nir_def_rewrite_uses(&intr->def, sg_id);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_image_store: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *coord = intr->src[1].ssa;
            nir_def *raw_val = intr->src[3].ssa;
            nir_alu_type src_type = nir_intrinsic_src_type(intr);
            nir_def *desc = load_cb0_tex_desc(b, slot);
            nir_def *va = nir_pack_64_2x32(b, nir_channels(b, desc, 0x3));
            nir_def *w2 = nir_channel(b, desc, 2);
            nir_def *w3 = nir_channel(b, desc, 3);
            nir_def *width = nir_iand_imm(b, w2, 0xFFFF);
            nir_def *height = nir_iand_imm(b, nir_ushr_imm(b, w2, 16), 0xFFFF);
            nir_def *pitch = nir_iand_imm(b, w3, 0xFFFFF);
            nir_def *fmt_code = nir_iand_imm(b, nir_ushr_imm(b, w3, 20), 0x3F);

            nir_def *cx = nir_channel(b, coord, 0);
            nir_def *cy = (coord->num_components > 1)
                              ? nir_channel(b, coord, 1)
                              : nir_imm_zero(b, 1, coord->bit_size);
            nir_def *px = (cx->bit_size == 32) ? cx : nir_u2u32(b, cx);
            nir_def *py = (cy->bit_size == 32) ? cy : nir_u2u32(b, cy);

            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, va, 0),
                nir_iand(b, nir_ult(b, px, width), nir_ult(b, py, height)));
            nir_push_if(b, in_bounds);
            {
                nir_def *fv = raw_val;
                nir_alu_type base_ty = nir_alu_type_get_base_type(src_type);
                if (base_ty == nir_type_uint) {
                    if (fv->bit_size != 32) fv = nir_u2u32(b, fv);
                    fv = nir_fmul_imm(b, nir_u2f32(b, fv), 1.0 / 255.0);
                } else if (base_ty == nir_type_int) {
                    if (fv->bit_size != 32) fv = nir_i2i32(b, fv);
                    fv = nir_fmul_imm(b, nir_i2f32(b, fv), 1.0 / 255.0);
                } else if (fv->bit_size == 16) {
                    fv = nir_f2f32(b, fv);
                } else if (fv->bit_size != 32) {
                    fv = nir_f2f32(b, fv);
                }
                nir_def *zero = nir_imm_float(b, 0.0f);
                nir_def *one = nir_imm_float(b, 1.0f);
                nir_def *c0 = (fv->num_components > 0) ? nir_channel(b, fv, 0) : zero;
                nir_def *c1 = (fv->num_components > 1) ? nir_channel(b, fv, 1) : zero;
                nir_def *c2 = (fv->num_components > 2) ? nir_channel(b, fv, 2) : zero;
                nir_def *c3 = (fv->num_components > 3) ? nir_channel(b, fv, 3) : one;
                nir_def *rgba_f32 = nir_vec4(b, c0, c1, c2, c3);

                nir_def *is_f16 = nir_ieq_imm(b, fmt_code, 2);
                nir_def *is_f32 = nir_ieq_imm(b, fmt_code, 7);
                nir_def *is_1b = nir_ior(b, nir_ieq_imm(b, fmt_code, 3), nir_ieq_imm(b, fmt_code, 4));
                nir_def *bpp = nir_bcsel(b, is_f32, nir_imm_int(b, 16),
                               nir_bcsel(b, is_f16, nir_imm_int(b, 8),
                               nir_bcsel(b, is_1b, nir_imm_int(b, 1),
                               nir_bcsel(b, nir_ieq_imm(b, fmt_code, 5), nir_imm_int(b, 2),
                                         nir_imm_int(b, 4)))));
                nir_def *byte_off = nir_iadd(b, nir_imul(b, py, pitch), nir_imul(b, px, bpp));
                nir_def *addr = nir_iadd(b, va, nir_u2u64(b, byte_off));
                pack_and_store_pitch_pixel(b, addr, fmt_code, rgba_f32);
            }
            nir_pop_if(b, nullptr);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_image_atomic:
        case nir_intrinsic_image_atomic_swap: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *coord = intr->src[1].ssa;
            nir_def *desc = load_cb0_tex_desc(b, slot);
            nir_def *va = nir_pack_64_2x32(b, nir_channels(b, desc, 0x3));
            nir_def *w2 = nir_channel(b, desc, 2);
            nir_def *w3 = nir_channel(b, desc, 3);
            nir_def *width = nir_iand_imm(b, w2, 0xFFFF);
            nir_def *height = nir_iand_imm(b, nir_ushr_imm(b, w2, 16), 0xFFFF);
            nir_def *pitch = nir_iand_imm(b, w3, 0xFFFFF);

            nir_def *cx = nir_channel(b, coord, 0);
            nir_def *cy = (coord->num_components > 1)
                              ? nir_channel(b, coord, 1)
                              : nir_imm_zero(b, 1, coord->bit_size);
            nir_def *px = (cx->bit_size == 32) ? cx : nir_u2u32(b, cx);
            nir_def *py = (cy->bit_size == 32) ? cy : nir_u2u32(b, cy);
            const unsigned bpp_val = std::max(1u, intr->def.bit_size / 8u);
            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, va, 0),
                nir_iand(b, nir_ult(b, px, width), nir_ult(b, py, height)));

            nir_variable *res_var = nir_local_variable_create(
                b->impl, glsl_uintN_t_type(intr->def.bit_size), "img_atom_res");
            nir_store_var(b, res_var, nir_imm_zero(b, 1, intr->def.bit_size), 0x1);
            nir_push_if(b, in_bounds);
            {
                nir_def *byte_off = nir_iadd(b, nir_imul(b, py, pitch),
                                             nir_imul_imm(b, px, static_cast<int>(bpp_val)));
                nir_def *addr = nir_iadd(b, va, nir_u2u64(b, byte_off));
                nir_def *old_val = nullptr;
                if (intr->intrinsic == nir_intrinsic_image_atomic_swap) {
                    struct _nir_global_atomic_swap_indices aidx{};
                    aidx.atomic_op = nir_intrinsic_atomic_op(intr);
                    old_val = _nir_build_global_atomic_swap(
                        b, intr->def.bit_size, addr, intr->src[3].ssa, intr->src[4].ssa, aidx);
                } else {
                    struct _nir_global_atomic_indices aidx{};
                    aidx.atomic_op = nir_intrinsic_atomic_op(intr);
                    old_val = _nir_build_global_atomic(
                        b, intr->def.bit_size, addr, intr->src[3].ssa, aidx);
                }
                nir_store_var(b, res_var, old_val, 0x1);
            }
            nir_pop_if(b, nullptr);
            nir_def_rewrite_uses(&intr->def, nir_load_var(b, res_var));
            nir_instr_remove(&intr->instr);
            return true;
        }
        default:
            return false;
    }
}

static nir_def *unpack_pitch_pixel(nir_builder *b, nir_def *addr, nir_def *fmt_code) {
    struct _nir_load_global_indices lidx16{};
    lidx16.access = ACCESS_NON_WRITEABLE;
    lidx16.align_mul = 16;
    lidx16.align_offset = 0;

    // 100% branchless single LDG.128: every GMMU BO & imported IOSurface is 4K-page aligned at
    // both ends, so (addr & ~15) never crosses a 4K page boundary for any in-bounds pixel address.
    nir_def *addr16 = nir_iand_imm(b, addr, ~static_cast<int64_t>(15));
    nir_def *lo4 = nir_u2u32(b, nir_iand_imm(b, addr, 15));
    nir_def *v4 = _nir_build_load_global(b, 4, 32, addr16, lidx16);

    nir_def *c0 = nir_channel(b, v4, 0);
    nir_def *c1 = nir_channel(b, v4, 1);
    nir_def *c2 = nir_channel(b, v4, 2);
    nir_def *c3 = nir_channel(b, v4, 3);

    nir_def *bit2 = nir_test_mask(b, lo4, 4);
    nir_def *bit3 = nir_test_mask(b, lo4, 8);
    nir_def *w_lo = nir_bcsel(b, bit2, c1, c0);
    nir_def *w_hi = nir_bcsel(b, bit2, c3, c2);
    nir_def *w32 = nir_bcsel(b, bit3, w_hi, w_lo);
    nir_def *byte_sh = nir_imul_imm(b, nir_iand_imm(b, lo4, 3), 8);
    nir_def *p32 = nir_ushr(b, w32, byte_sh);

    nir_def *b0 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, p32, 0xFF)), 1.0 / 255.0);
    nir_def *b1 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, p32, 8), 0xFF)), 1.0 / 255.0);
    nir_def *b2 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, p32, 16), 0xFF)), 1.0 / 255.0);
    nir_def *b3 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, p32, 24), 0xFF)), 1.0 / 255.0);
    nir_def *bgra = nir_vec4(b, b2, b1, b0, b3);
    nir_def *rgba = nir_vec4(b, b0, b1, b2, b3);
    nir_def *r8   = nir_vec4(b, b0, nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f), nir_imm_float(b, 1.0f));
    nir_def *a8   = nir_vec4(b, nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f), b0);
    nir_def *rg8  = nir_vec4(b, b0, b1, nir_imm_float(b, 0.0f), nir_imm_float(b, 1.0f));
    nir_def *r10  = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, p32, 0x3FF)), 1.0 / 1023.0);
    nir_def *g10  = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, p32, 10), 0x3FF)), 1.0 / 1023.0);
    nir_def *b10  = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, p32, 20), 0x3FF)), 1.0 / 1023.0);
    nir_def *a2   = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, p32, 30), 0x3)), 1.0 / 3.0);
    nir_def *bgr10 = nir_vec4(b, b10, g10, r10, a2);

    // Format 2: RGBA16Float (8B pair selected by bit 3 of byte offset).
    nir_def *h0 = nir_bcsel(b, bit3, c2, c0);
    nir_def *h1 = nir_bcsel(b, bit3, c3, c1);
    nir_def *rg = nir_unpack_half_2x16(b, h0);
    nir_def *ba = nir_unpack_half_2x16(b, h1);
    nir_def *f16_rgba = nir_vec4(b, nir_channel(b, rg, 0), nir_channel(b, rg, 1),
                                    nir_channel(b, ba, 0), nir_channel(b, ba, 1));

    // Format 7: RGBA32Float (v4 directly).
    nir_def *res = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 1), rgba, bgra);
    res = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 2), f16_rgba, res);
    res = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 3), r8, res);
    res = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 4), a8, res);
    res = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 5), rg8, res);
    res = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 6), bgr10, res);
    res = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 7), v4, res);
    return res;
}

static bool lower_air_tex_to_nak(nir_builder *b, nir_instr *instr, void *cb_data) {
    if (instr->type != nir_instr_type_tex) return false;
    const auto *refl_meta = static_cast<const nm::air::LoweredReflectionMeta *>(cb_data);
    nir_tex_instr *tex = nir_instr_as_tex(instr);
    b->cursor = nir_before_instr(instr);

    nir_def *slot = nir_imm_int(b, static_cast<int>(tex->texture_index));
    for (unsigned i = 0; i < tex->num_srcs; ++i) {
        if (tex->src[i].src_type == nir_tex_src_texture_offset) {
            slot = nir_iadd(b, slot, tex->src[i].src.ssa);
        }
    }
    nir_def *desc = load_cb0_tex_desc(b, slot);
    nir_def *va = nir_pack_64_2x32(b, nir_channels(b, desc, 0x3));
    nir_def *w2 = nir_channel(b, desc, 2);
    nir_def *w3 = nir_channel(b, desc, 3);
    nir_def *width = nir_iand_imm(b, w2, 0xFFFF);
    nir_def *height = nir_iand_imm(b, nir_ushr_imm(b, w2, 16), 0xFFFF);
    nir_def *pitch = nir_iand_imm(b, w3, 0xFFFFF);
    nir_def *fmt_code = nir_iand_imm(b, nir_ushr_imm(b, w3, 20), 0x3F);
    nir_def *flags = nir_iand_imm(b, nir_ushr_imm(b, w3, 26), 0x3F);

    if (tex->op == nir_texop_txs) {
        nir_def *sz = nir_vec3(b, width, height, nir_imm_int(b, 1));
        nir_def *out = nir_trim_vector(b, sz, tex->def.num_components);
        nir_def_rewrite_uses(&tex->def, out);
        nir_instr_remove(instr);
        return true;
    }
    if (tex->op == nir_texop_lod) {
        nir_def *z = nir_imm_zero(b, tex->def.num_components, tex->def.bit_size);
        nir_def_rewrite_uses(&tex->def, z);
        nir_instr_remove(instr);
        return true;
    }

    nir_def *coord = nullptr;
    for (unsigned i = 0; i < tex->num_srcs; ++i) {
        if (tex->src[i].src_type == nir_tex_src_coord) {
            coord = tex->src[i].src.ssa;
            break;
        }
    }
    if (!coord) {
        nir_def *z = nir_imm_zero(b, tex->def.num_components, tex->def.bit_size);
        nir_def_rewrite_uses(&tex->def, z);
        nir_instr_remove(instr);
        return true;
    }

    nir_def *has_va = nir_ine_imm(b, va, 0);
    nir_def *has_dim = nir_iand(b, nir_ine_imm(b, width, 0), nir_ine_imm(b, height, 0));
    nir_variable *res_var = nir_local_variable_create(b->impl, glsl_vec4_type(), "tex_res");
    nir_store_var(b, res_var, nir_imm_vec4(b, 0.0f, 0.0f, 0.0f, 0.0f), 0xF);

    nir_push_if(b, nir_iand(b, has_va, has_dim));
    {
        nir_def *u = nir_channel(b, coord, 0);
        nir_def *v = (coord->num_components > 1) ? nir_channel(b, coord, 1) : nir_imm_zero(b, 1, coord->bit_size);
        nir_def *px = nullptr;
        nir_def *py = nullptr;
        if (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) {
            px = (u->bit_size == 32) ? u : nir_u2u32(b, u);
            py = (v->bit_size == 32) ? v : nir_u2u32(b, v);
        } else {
            nir_def *fu = (u->bit_size == 16) ? nir_f2f32(b, u) : u;
            nir_def *fv = (v->bit_size == 16) ? nir_f2f32(b, v) : v;
            nir_def *is_unnorm = nullptr;
            if (tex->sampler_index >= 16u && refl_meta &&
                (tex->sampler_index - 16u) < refl_meta->inline_samplers.size()) {
                const auto &si = refl_meta->inline_samplers[tex->sampler_index - 16u];
                is_unnorm = nir_imm_bool(b, si.unnormalized_coords != 0u);
            } else {
                nir_def *smp_slot = nir_imm_int(b, static_cast<int>(tex->sampler_index & 15u));
                for (unsigned i = 0; i < tex->num_srcs; ++i) {
                    if (tex->src[i].src_type == nir_tex_src_sampler_offset) {
                        smp_slot = nir_iadd(b, smp_slot, tex->src[i].src.ssa);
                    }
                }
                nir_def *smp_word = load_cb0_sampler_flags(b, smp_slot);
                nir_def *has_smp_word = nir_test_mask(b, smp_word, 0x80000000u);
                nir_def *eff_flags = nir_bcsel(b, has_smp_word, smp_word, flags);
                is_unnorm = nir_test_mask(b, eff_flags, 1);
            }
            nir_def *sx = nir_bcsel(b, is_unnorm, fu, nir_fmul(b, fu, nir_u2f32(b, width)));
            nir_def *sy = nir_bcsel(b, is_unnorm, fv, nir_fmul(b, fv, nir_u2f32(b, height)));
            px = nir_f2i32(b, nir_ffloor(b, sx));
            py = nir_f2i32(b, nir_ffloor(b, sy));
        }
        nir_def *max_x = nir_iadd_imm(b, width, -1);
        nir_def *max_y = nir_iadd_imm(b, height, -1);
        px = nir_imin(b, nir_imax(b, px, nir_imm_int(b, 0)), max_x);
        py = nir_imin(b, nir_imax(b, py, nir_imm_int(b, 0)), max_y);

        nir_def *is_f16 = nir_ieq_imm(b, fmt_code, 2);
        nir_def *is_f32 = nir_ieq_imm(b, fmt_code, 7);
        nir_def *is_1b = nir_ior(b, nir_ieq_imm(b, fmt_code, 3), nir_ieq_imm(b, fmt_code, 4));
        nir_def *bpp = nir_bcsel(b, is_f32, nir_imm_int(b, 16),
                       nir_bcsel(b, is_f16, nir_imm_int(b, 8),
                       nir_bcsel(b, is_1b, nir_imm_int(b, 1),
                       nir_bcsel(b, nir_ieq_imm(b, fmt_code, 5), nir_imm_int(b, 2),
                                 nir_imm_int(b, 4)))));
        nir_def *byte_off = nir_iadd(b, nir_imul(b, py, pitch), nir_imul(b, px, bpp));
        nir_def *addr = nir_iadd(b, va, nir_u2u64(b, byte_off));
        nir_store_var(b, res_var, unpack_pitch_pixel(b, addr, fmt_code), 0xF);
    }
    nir_pop_if(b, nullptr);

    nir_def *color = nir_load_var(b, res_var);
    if (tex->def.bit_size == 16) {
        color = nir_f2f16(b, color);
    } else if (nir_alu_type_get_base_type(tex->dest_type) == nir_type_uint) {
        color = nir_f2u32(b, nir_fmul_imm(b, color, 255.0));
        if (tex->def.bit_size != 32) color = nir_u2uN(b, color, tex->def.bit_size);
    } else if (nir_alu_type_get_base_type(tex->dest_type) == nir_type_int) {
        color = nir_f2i32(b, nir_fmul_imm(b, color, 255.0));
        if (tex->def.bit_size != 32) color = nir_i2iN(b, color, tex->def.bit_size);
    }
    nir_def *final_def = nir_trim_vector(b, color, tex->def.num_components);
    nir_def_rewrite_uses(&tex->def, final_def);
    nir_instr_remove(instr);
    return true;
}

bool lower_air_descriptors_to_nak(nir_shader *nir, const nm::air::LoweredReflectionMeta *refl_meta) {
    bool a = nir_shader_intrinsics_pass(
        nir, lower_air_desc_intr, nir_metadata_none, nullptr);
    bool b = nir_shader_instructions_pass(
        nir, lower_air_tex_to_nak, nir_metadata_none, const_cast<nm::air::LoweredReflectionMeta *>(refl_meta));
    return a || b;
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

    const nir_shader_compiler_options *nir_opts =
        (entry.stage == AirStage::Compute) ? &compiler->nir_opts_cs : &compiler->nir_opts_gfx;
    NirBuildOutput built = lower_air_to_nir_opts(nir_opts, mod, entry, lopts);
    if (built.status != NM_AIR_OK || !built.nir) {
        out_shader->error_detail_utf8 = dup_cstr(built.error_detail);
        if (built.nir) ralloc_free(built.nir);
        return built.status != NM_AIR_OK ? built.status : NM_AIR_ERR_NIR_LOWERING_FAILED;
    }

    nir_shader *nir = built.nir;
    if (entry.stage == AirStage::Compute &&
        (lopts.local_size_override[0] || lopts.local_size_override[1] || lopts.local_size_override[2])) {
        for (int i = 0; i < 3; ++i) {
            nir->info.workgroup_size[i] =
                lopts.local_size_override[i] ? lopts.local_size_override[i] : 1u;
        }
        nir->info.workgroup_size_variable = false;
    }

    NIR_PASS(_, nir, nir_lower_continue_constructs);
    NIR_PASS(_, nir, nir_lower_global_vars_to_local);
    NIR_PASS(_, nir, nir_opt_deref);
    NIR_PASS(_, nir, nir_split_var_copies);
    NIR_PASS(_, nir, nir_lower_var_copies);
    NIR_PASS(_, nir, nir_lower_vars_to_ssa);
    NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, nullptr);
    if (entry.stage == AirStage::Compute) {
        nir_lower_compute_system_values_options cs_opts{};
        cs_opts.lower_local_invocation_index = true;
        NIR_PASS(_, nir, nir_lower_compute_system_values, &cs_opts);
    }
    NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
    lower_air_descriptors_to_nak(nir, &built.meta);
    bool was_var_wgs = false;
    if (entry.stage == AirStage::Compute) {
        was_var_wgs = nir->info.workgroup_size_variable;
        if (nir->info.workgroup_size_variable || nir->info.workgroup_size[0] == 0) {
            nir->info.workgroup_size[0] = 16;
            nir->info.workgroup_size[1] = 4;
            nir->info.workgroup_size[2] = 1;
            nir->info.workgroup_size_variable = false;
        }
    }
    nak_preprocess_nir(nir, compiler->nak);
    NIR_PASS(_, nir, nir_opt_constant_folding);
    NIR_PASS(_, nir, nir_opt_dce);
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

    const uint64_t inputs_read = nir->info.inputs_read;
    const uint64_t outputs_written = nir->info.outputs_written;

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

    built.meta.inputs.clear();
    if (entry.stage == AirStage::Vertex) {
        for (uint32_t loc = 0; loc < 32u; ++loc) {
            const uint32_t slot_id = VERT_ATTRIB_GENERIC0 + loc;
            const bool active = ((slot_id < 64u) && (inputs_read & BITFIELD64_BIT(slot_id))) ||
                                built.meta.input_compmask_by_slot.count(slot_id) ||
                                built.meta.input_name_by_slot.count(slot_id);
            if (!active) continue;
            NmAirIoSlot s{};
            s.location = loc;
            s.slot = slot_id;
            auto mit = built.meta.input_compmask_by_slot.find(slot_id);
            s.compmask = (mit != built.meta.input_compmask_by_slot.end() && mit->second) ? mit->second : 0xFu;
            if (auto nit = built.meta.input_name_by_slot.find(slot_id); nit != built.meta.input_name_by_slot.end()) {
                std::snprintf(s.name, sizeof(s.name), "%s", nit->second.c_str());
            }
            built.meta.inputs.push_back(s);
        }
    } else if (entry.stage == AirStage::Fragment) {
        for (uint32_t loc = 0; loc < 32u; ++loc) {
            const uint32_t slot_id = VARYING_SLOT_VAR0 + loc;
            const bool active = ((slot_id < 64u) && (inputs_read & BITFIELD64_BIT(slot_id))) ||
                                built.meta.input_compmask_by_slot.count(slot_id) ||
                                built.meta.input_name_by_slot.count(slot_id);
            if (!active) continue;
            NmAirIoSlot s{};
            s.location = loc;
            s.slot = slot_id;
            auto mit = built.meta.input_compmask_by_slot.find(slot_id);
            s.compmask = (mit != built.meta.input_compmask_by_slot.end() && mit->second) ? mit->second : 0xFu;
            auto iit = built.meta.input_interp_by_slot.find(slot_id);
            s.interp_mode = (iit != built.meta.input_interp_by_slot.end()) ? iit->second : 0u;
            s.flat = (s.interp_mode == 1u) ? 1u : 0u;
            s.bary = (s.interp_mode != 1u) ? 1u : 0u;
            if (auto nit = built.meta.input_name_by_slot.find(slot_id); nit != built.meta.input_name_by_slot.end()) {
                std::snprintf(s.name, sizeof(s.name), "%s", nit->second.c_str());
            }
            built.meta.inputs.push_back(s);
        }
    }

    built.meta.outputs.clear();
    {
        std::vector<uint32_t> out_slots;
        out_slots.reserve(built.meta.output_compmask_by_slot.size() + 8u);
        for (const auto &kv : built.meta.output_compmask_by_slot) out_slots.push_back(kv.first);
        for (const auto &kv : built.meta.output_name_by_slot) out_slots.push_back(kv.first);
        for (uint32_t bit = 0; bit < 64u; ++bit) {
            if (outputs_written & BITFIELD64_BIT(bit)) out_slots.push_back(bit);
        }
        std::sort(out_slots.begin(), out_slots.end());
        out_slots.erase(std::unique(out_slots.begin(), out_slots.end()), out_slots.end());
        for (uint32_t slot_id : out_slots) {
            NmAirIoSlot s{};
            s.slot = slot_id;
            auto mit = built.meta.output_compmask_by_slot.find(slot_id);
            if (mit != built.meta.output_compmask_by_slot.end() && mit->second != 0u) {
                s.compmask = mit->second;
            } else if (slot_id == VARYING_SLOT_PSIZ || slot_id == VARYING_SLOT_LAYER ||
                       slot_id == VARYING_SLOT_VIEWPORT || slot_id == FRAG_RESULT_DEPTH ||
                       slot_id == FRAG_RESULT_SAMPLE_MASK || slot_id == FRAG_RESULT_STENCIL) {
                s.compmask = 0x1u;
            } else {
                s.compmask = 0xFu;
            }
            if (entry.stage == AirStage::Vertex && slot_id >= VARYING_SLOT_VAR0) {
                s.location = slot_id - VARYING_SLOT_VAR0;
            } else if (entry.stage == AirStage::Fragment && slot_id >= FRAG_RESULT_DATA0) {
                s.location = slot_id - FRAG_RESULT_DATA0;
            }
            if (auto nit = built.meta.output_name_by_slot.find(slot_id); nit != built.meta.output_name_by_slot.end()) {
                std::snprintf(s.name, sizeof(s.name), "%s", nit->second.c_str());
            }
            built.meta.outputs.push_back(s);
        }
    }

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
        if (was_var_wgs) {
            m.local_size[0] = 0;
            m.local_size[1] = 0;
            m.local_size[2] = 0;
        } else {
            m.local_size[0] = bin->info.cs.local_size[0];
            m.local_size[1] = bin->info.cs.local_size[1];
            m.local_size[2] = bin->info.cs.local_size[2];
        }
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
    ctx->nir_opts_gfx = *nak_nir_options(ctx->nak);
    ctx->nir_opts_gfx.max_unroll_iterations = 4u;
    ctx->nir_opts_gfx.max_unroll_iterations_aggressive = 4u;
    ctx->nir_opts_cs = *nak_nir_options(ctx->nak);
    ctx->nir_opts_cs.max_unroll_iterations = 8u;
    ctx->nir_opts_cs.max_unroll_iterations_aggressive = 8u;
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
    return nm_nak_compile_linked(compiler, req, nullptr, 0u, out_shader);
}

NmAirStatus nm_nak_compile_linked(NmNakCompiler *compiler,
                                  const NmAirCompileRequest *req,
                                  const NmNakVaryingLink *vs_out_varyings,
                                  uint32_t vs_out_varying_count,
                                  NmNakCompiledShader *out_shader) {
    if (!compiler || !req || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    if (vs_out_varying_count > 0u && !vs_out_varyings) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_shader, 0, sizeof(*out_shader));
#ifndef NM_AIR_HAS_NAK
    (void)vs_out_varyings;
    (void)vs_out_varying_count;
    out_shader->error_detail_utf8 = dup_cstr("air-to-nir compiled without NM_AIR_HAS_NAK");
    return NM_AIR_ERR_BACKEND_UNAVAILABLE;
#else
    if (!compiler->nak) return NM_AIR_ERR_BACKEND_UNAVAILABLE;
    if (req->missing_linked_function_count > 0) {
        out_shader->error_detail_utf8 = dup_cstr("missing linked function(s)");
        return NM_AIR_ERR_MISSING_LINKED_FUNCTION;
    }

    auto strip_vis_suffix = [](std::string s) -> std::string {
        static constexpr char kVisSuffix[] = ".MTL_VISIBLE_FN_REF";
        static constexpr size_t kVisLen = sizeof(kVisSuffix) - 1u;
        if (s.size() > kVisLen && s.compare(s.size() - kVisLen, kVisLen, kVisSuffix) == 0) {
            s.resize(s.size() - kVisLen);
        }
        return s;
    };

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
    lopts.allow_fp16 = false; /* NAK stage IO (ipa_nv/ald_nv/ast_nv) & FS color outputs require 32-bit FP32 SSA */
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
    if (vs_out_varyings && vs_out_varying_count > 0u) {
        for (uint32_t i = 0; i < vs_out_varying_count; ++i) {
            const NmNakVaryingLink &v = vs_out_varyings[i];
            if (v.tag[0] != '\0' && v.location < 32u) {
                char tag_buf[65];
                std::memcpy(tag_buf, v.tag, 64);
                tag_buf[64] = '\0';
                lopts.frag_input_location_by_tag[std::string(tag_buf)] = v.location;
            }
        }
    }
    if (req->linked_functions && req->linked_function_count > 0u) {
        for (uint32_t i = 0; i < req->linked_function_count; ++i) {
            const NmAirLinkedFunction &lf = req->linked_functions[i];
            std::string entry_n = (lf.entry_name && lf.entry_name[0])
                                      ? std::string(lf.entry_name)
                                      : ((lf.symbol_name && lf.symbol_name[0]) ? std::string(lf.symbol_name) : std::string());
            const uint8_t *lbc_ptr = nullptr;
            size_t lbc_size = 0;
            nm::air::MtlbArchive larc;
            std::string lerr;
            if (lf.metallib_bytes && lf.metallib_size > 0) {
                if (!nm::air::parse_mtlb(lf.metallib_bytes, lf.metallib_size, false, larc, lerr)) {
                    out_shader->error_detail_utf8 = dup_cstr("invalid linked function MTLB: " + lerr);
                    return NM_AIR_ERR_INVALID_MTLB;
                }
                const nm::air::MtlbFunctionEntry *lfe = entry_n.empty() ? nullptr : larc.find_function(entry_n);
                if (!lfe && !entry_n.empty()) {
                    const std::string want_m = nm::air::extract_itanium_base_name(entry_n);
                    const std::string &want = want_m.empty() ? entry_n : want_m;
                    for (const auto &cand : larc.functions) {
                        const std::string cname = strip_vis_suffix(cand.name);
                        if (cname == want || nm::air::extract_itanium_base_name(cname) == want) {
                            lfe = &cand;
                            entry_n = cand.name;
                            break;
                        }
                    }
                }
                if (!lfe && entry_n.empty() && larc.functions.size() == 1u) {
                    lfe = &larc.functions[0];
                    entry_n = lfe->name;
                }
                if (!lfe || !lfe->has_bitcode || !lfe->bitcode_ptr || lfe->bitcode_size == 0) {
                    out_shader->error_detail_utf8 = dup_cstr("linked function not found in metallib: " + entry_n);
                    return NM_AIR_ERR_MISSING_LINKED_FUNCTION;
                }
                lbc_ptr = lfe->bitcode_ptr;
                lbc_size = lfe->bitcode_size;
            } else if (lf.bitcode_bytes && lf.bitcode_size > 0) {
                lbc_ptr = lf.bitcode_bytes;
                lbc_size = lf.bitcode_size;
            } else {
                out_shader->error_detail_utf8 = dup_cstr("linked function missing metallib_bytes/bitcode_bytes: " + entry_n);
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            auto lmod = std::make_shared<nm::air::AirModule>();
            if (!nm::air::parse_air_bitcode(lbc_ptr, lbc_size, *lmod, lerr) ||
                !nm::air::parse_air_metadata(*lmod, lerr)) {
                out_shader->error_detail_utf8 = dup_cstr("failed parsing linked function AIR bitcode: " + lerr);
                return NM_AIR_ERR_INVALID_BITCODE;
            }
            const nm::air::AirFunction *lfn = entry_n.empty() ? nullptr : lmod->find_function_by_name(entry_n);
            if ((!lfn || lfn->is_declaration) && !entry_n.empty()) {
                const std::string want_m = nm::air::extract_itanium_base_name(entry_n);
                const std::string &want = want_m.empty() ? entry_n : want_m;
                for (const auto &f : lmod->functions) {
                    if (f.is_declaration || f.section == "air.static_init") continue;
                    const std::string fname = strip_vis_suffix(f.name);
                    if (fname == want || nm::air::extract_itanium_base_name(fname) == want) {
                        lfn = &f;
                        entry_n = f.name;
                        break;
                    }
                }
            }
            if (!lfn || lfn->is_declaration) {
                out_shader->error_detail_utf8 = dup_cstr("linked function definition missing: " + entry_n);
                return NM_AIR_ERR_MISSING_LINKED_FUNCTION;
            }
            nm::air::LinkedFunctionTarget target;
            target.module = std::move(lmod);
            target.entry_name = entry_n;
            for (uint32_t fi = 0; fi < lf.func_constant_count && lf.func_constants; ++fi) {
                nm::air::FuncConstBinding fb;
                fb.index = lf.func_constants[fi].index;
                fb.type = lf.func_constants[fi].type;
                fb.size = lf.func_constants[fi].size;
                std::memcpy(fb.data, lf.func_constants[fi].data, sizeof(fb.data));
                target.func_constants[fb.index] = fb;
            }
            const std::string sym = (lf.symbol_name && lf.symbol_name[0]) ? lf.symbol_name : target.entry_name;
            lopts.linked_functions[sym] = target;
            const std::string base = strip_vis_suffix(sym);
            lopts.linked_functions[base] = target;
            lopts.linked_functions[base + ".MTL_VISIBLE_FN_REF"] = target;
            auto register_fallback = [&](const std::string &alias) {
                if (alias.empty()) return;
                lopts.linked_functions.try_emplace(alias, target);
                lopts.linked_functions.try_emplace(alias + ".MTL_VISIBLE_FN_REF", target);
            };
            const std::string entry_base = strip_vis_suffix(target.entry_name);
            if (entry_base != base) register_fallback(entry_base);
            register_fallback(nm::air::extract_itanium_base_name(base));
            register_fallback(nm::air::extract_itanium_base_name(entry_base));
        }
    }

    return nm::air::compile_air_module_to_nak(compiler, mod, *entry, lopts, out_shader);
#endif
}

NmAirStatus nm_nak_cache_compute_key(uint32_t chip_id,
                                     const NmAirCompileRequest *req,
                                     NmAirCacheKey *out_key) {
    return nm_nak_cache_compute_key_linked(chip_id, req, nullptr, 0u, out_key);
}

NmAirStatus nm_nak_cache_compute_key_linked(uint32_t chip_id,
                                            const NmAirCompileRequest *req,
                                            const NmNakVaryingLink *vs_out_varyings,
                                            uint32_t vs_out_varying_count,
                                            NmAirCacheKey *out_key) {
    if (!req || !out_key) return NM_AIR_ERR_INVALID_ARGUMENT;
    if (vs_out_varying_count > 0u && !vs_out_varyings) return NM_AIR_ERR_INVALID_ARGUMENT;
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

    std::vector<std::pair<std::string, uint32_t>> vlinks;
    for (uint32_t i = 0; i < vs_out_varying_count; ++i) {
        if (vs_out_varyings[i].tag[0] == '\0' || vs_out_varyings[i].location >= 32u) continue;
        char tb[65];
        std::memcpy(tb, vs_out_varyings[i].tag, 64);
        tb[64] = '\0';
        vlinks.emplace_back(std::string(tb), vs_out_varyings[i].location);
    }
    std::sort(vlinks.begin(), vlinks.end(), [](const auto &a, const auto &b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });
    put_u32(buf, static_cast<uint32_t>(vlinks.size()));
    for (const auto &vl : vlinks) {
        put_lstr(buf, vl.first);
        put_u32(buf, vl.second);
    }

    put_u32(buf, req->linked_function_count);
    for (uint32_t i = 0; i < req->linked_function_count; ++i) {
        if (!req->linked_functions) return NM_AIR_ERR_INVALID_ARGUMENT;
        const NmAirLinkedFunction &lf = req->linked_functions[i];
        put_lstr(buf, lf.symbol_name ? lf.symbol_name : "");
        put_lstr(buf, lf.entry_name ? lf.entry_name : "");
        uint8_t lsha[32]{};
        if (lf.metallib_bytes && lf.metallib_size > 0) {
            put_u32(buf, 1u);
            put_u64(buf, lf.metallib_size);
            nm::air::sha256_bytes(lf.metallib_bytes, lf.metallib_size, lsha);
        } else if (lf.bitcode_bytes && lf.bitcode_size > 0) {
            put_u32(buf, 2u);
            put_u64(buf, lf.bitcode_size);
            nm::air::sha256_bytes(lf.bitcode_bytes, lf.bitcode_size, lsha);
        } else {
            put_u32(buf, 0u);
            put_u64(buf, 0u);
        }
        put_bytes(buf, lsha, 32);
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
    return nm_nak_compile_cached_linked(compiler, cache_dir, req, nullptr, 0u, out_shader, out_cache_hit);
}

NmAirStatus nm_nak_compile_cached_linked(NmNakCompiler *compiler,
                                         const char *cache_dir,
                                         const NmAirCompileRequest *req,
                                         const NmNakVaryingLink *vs_out_varyings,
                                         uint32_t vs_out_varying_count,
                                         NmNakCompiledShader *out_shader,
                                         int *out_cache_hit) {
    if (out_cache_hit) *out_cache_hit = 0;
    if (!compiler || !req || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    const bool bypass = (req->flags & (NM_AIR_FLAG_CAPTURE_DISASM | NM_AIR_FLAG_CAPTURE_NIR)) != 0;
    NmAirCacheKey key{};
    const bool have_key = cache_dir && cache_dir[0] && !bypass &&
                          nm_nak_cache_compute_key_linked(compiler->chip_id, req,
                                                          vs_out_varyings, vs_out_varying_count, &key) == NM_AIR_OK;
    if (have_key && nm_nak_cache_load(cache_dir, compiler->chip_id, &key, out_shader) == NM_AIR_CACHE_HIT) {
        if (out_cache_hit) *out_cache_hit = 1;
        return NM_AIR_OK;
    }
    const NmAirStatus st = nm_nak_compile_linked(compiler, req, vs_out_varyings, vs_out_varying_count, out_shader);
    if (st == NM_AIR_OK && have_key) {
        (void)nm_nak_cache_store(cache_dir, &key, out_shader);
    }
    return st;
}

} // extern "C"
