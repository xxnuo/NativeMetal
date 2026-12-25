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
#include <unordered_set>
#include <vector>

#ifdef NM_AIR_HAS_NAK
#include "nouveau/compiler/nak.h"
#include "nouveau/headers/nv_device_info.h"

extern "C" {
/* Satisfy libnak.a's sample-info / printf cbuf layout symbols without pulling in libnvk.a. */
const struct nak_constant_offset_info nak_const_offsets_base = {
    .sample_info_cb = 0,
    .sample_locations_offset = NM_NAK_CB0_SAMPLE_LOC_OFFSET,
    .sample_masks_offset = NM_NAK_CB0_SAMPLE_LOC_OFFSET + 32,
    .printf_cb = 0,
    .printf_buffer_offset = NM_NAK_CB0_SAMPLE_LOC_OFFSET + 64,
};
const struct nak_constant_offset_info nak_const_offsets_turing_graphics = {
    .sample_info_cb = 0,
    .sample_locations_offset = NM_NAK_CB0_SAMPLE_LOC_OFFSET,
    .sample_masks_offset = NM_NAK_CB0_SAMPLE_LOC_OFFSET + 32,
    .printf_cb = 0,
    .printf_buffer_offset = NM_NAK_CB0_SAMPLE_LOC_OFFSET + 64,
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

} // extern "C"

namespace {

constexpr uint32_t kNakReflNoneIdx = UINT32_MAX;

struct NakArgBufLayoutBuilder {
    const nm::air::AirModule &mod;
    const std::unordered_map<uint32_t, NmAirFuncConstValue> &fc_map;
    std::vector<NmAirArgBufLayout> layouts;
    std::vector<NmAirArgBufSlot> slots;
    std::unordered_set<uint32_t> active_md;

    const nm::air::AirMetadata *get_md(uint32_t id) const {
        if (id == 0u || id >= mod.metadata.size()) return nullptr;
        return &mod.metadata[id];
    }
    bool md_str(uint32_t id, std::string &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::String) return false;
        out = m->str;
        return true;
    }
    bool md_u64_or_fc(uint32_t id, uint64_t &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::Value) return false;
        if (const auto *c = mod.lookup_constant(nullptr, m->val_id)) {
            if (c->kind == nm::air::ValueKind::ConstInt) { out = c->int_val; return true; }
            if (c->kind == nm::air::ValueKind::ConstNull) { out = 0u; return true; }
        }
        if (auto fcit = mod.global_to_fc_index.find(m->val_id); fcit != mod.global_to_fc_index.end()) {
            auto it = fc_map.find(fcit->second);
            if (it == fc_map.end()) { out = 0u; return true; }
            uint64_t raw = 0u;
            const size_t n = std::min<size_t>(
                sizeof(raw), (it->second.size > 0u && it->second.size <= sizeof(it->second.data))
                                 ? static_cast<size_t>(it->second.size)
                                 : sizeof(it->second.data));
            if (n > 0u) std::memcpy(&raw, it->second.data, n);
            out = raw;
            return true;
        }
        return false;
    }

    bool decode_struct(uint32_t md_id,
                       int depth,
                       std::vector<NmAirArgBufSlot> &out_slots,
                       uint32_t &out_id_span,
                       uint32_t &out_max_end) {
        out_slots.clear();
        out_id_span = 0u;
        out_max_end = 0u;
        if (depth > 16) return false;
        const auto *sti = get_md(md_id);
        if (!sti || sti->kind != nm::air::MdKind::Node) return false;
        if (!active_md.insert(md_id).second) return false;
        struct ScopeGuard {
            std::unordered_set<uint32_t> &s;
            uint32_t id;
            ~ScopeGuard() { s.erase(id); }
        } guard{active_md, md_id};

        const auto &ops = sti->operands;
        size_t j = 0u;
        while (j < ops.size()) {
            uint32_t prefix_struct_md = 0u;
            std::string prefix_tag;
            if (j + 1u < ops.size() && md_str(ops[j], prefix_tag) &&
                prefix_tag == "air.struct_type_info") {
                prefix_struct_md = ops[j + 1u];
                j += 2u;
            }
            uint64_t bo64 = 0u, bs64 = 0u, al64 = 0u;
            std::string tn, fn;
            if (!(j + 4u < ops.size() &&
                  md_u64_or_fc(ops[j], bo64) &&
                  md_u64_or_fc(ops[j + 1u], bs64) &&
                  md_u64_or_fc(ops[j + 2u], al64) &&
                  md_str(ops[j + 3u], tn) &&
                  md_str(ops[j + 4u], fn))) {
                return false;
            }
            j += 5u;
            if (bo64 > UINT32_MAX || bs64 > UINT32_MAX || al64 > UINT32_MAX) return false;
            const uint32_t bo = static_cast<uint32_t>(bo64);
            const uint32_t bs = static_cast<uint32_t>(bs64);
            const uint32_t arr_len = static_cast<uint32_t>(al64);
            const uint32_t outer = std::max<uint32_t>(1u, arr_len);
            if (bs > 0u && outer > (UINT32_MAX - bo) / bs) return false;
            out_max_end = std::max<uint32_t>(out_max_end, bo + outer * bs);

            uint32_t indirect_md = 0u;
            bool has_indirect = false;
            while (j < ops.size()) {
                std::string tag;
                if (!md_str(ops[j], tag)) break;
                if (tag == "air.struct_type_info") break;
                if (tag == "air.indirect_argument" && j + 1u < ops.size()) {
                    if (has_indirect) return false;
                    has_indirect = true;
                    indirect_md = ops[j + 1u];
                    j += 2u;
                } else if ((tag == "air.render_target" || tag == "air.raster_order_group" ||
                            tag == "air.array_type_info") && j + 1u < ops.size()) {
                    j += 2u;
                } else {
                    ++j;
                }
            }

            if (has_indirect) {
                uint64_t first_id64 = 0u;
                const auto *imd = get_md(indirect_md);
                if (imd && imd->kind == nm::air::MdKind::Node) {
                    bool have_kind = false;
                    uint32_t kind = NM_AIR_ARGBUF_CONSTANT;
                    bool is_argbuf = false;
                    bool have_id = false;
                    uint32_t id = 0u;
                    uint32_t per_slot = 1u;
                    uint32_t nested_struct_md = prefix_struct_md;
                    uint32_t nested_size = 0u;
                    uint32_t nested_align = 1u;
                    for (size_t k = 0u; k < imd->operands.size(); ++k) {
                        std::string ik;
                        if (!md_str(imd->operands[k], ik)) continue;
                        uint64_t iv = 0u;
                        if (ik == "air.buffer") {
                            kind = NM_AIR_ARGBUF_BUFFER; have_kind = true;
                        } else if (ik == "air.indirect_buffer") {
                            kind = NM_AIR_ARGBUF_BUFFER; have_kind = true; is_argbuf = true;
                        } else if (ik == "air.texture") {
                            kind = NM_AIR_ARGBUF_TEXTURE; have_kind = true;
                        } else if (ik == "air.sampler") {
                            kind = NM_AIR_ARGBUF_SAMPLER; have_kind = true;
                        } else if (ik == "air.visible_function_table") {
                            kind = NM_AIR_ARGBUF_VFT; have_kind = true;
                        } else if (ik == "air.indirect_constant") {
                            kind = NM_AIR_ARGBUF_CONSTANT; have_kind = true;
                        } else if (ik == "air.location_index" && k + 1u < imd->operands.size() &&
                                   md_u64_or_fc(imd->operands[k + 1u], iv)) {
                            if (iv > UINT32_MAX) return false;
                            id = static_cast<uint32_t>(iv);
                            have_id = true;
                            ++k;
                            uint64_t cnt = 0u;
                            if (k + 1u < imd->operands.size() && md_u64_or_fc(imd->operands[k + 1u], cnt)) {
                                if (cnt > UINT32_MAX) return false;
                                per_slot = std::max<uint32_t>(1u, static_cast<uint32_t>(cnt));
                                ++k;
                            }
                        } else if (ik == "air.arg_type_size" && k + 1u < imd->operands.size() &&
                                   md_u64_or_fc(imd->operands[k + 1u], iv)) {
                            if (iv > UINT32_MAX) return false;
                            nested_size = static_cast<uint32_t>(iv);
                            ++k;
                        } else if (ik == "air.arg_type_align_size" && k + 1u < imd->operands.size() &&
                                   md_u64_or_fc(imd->operands[k + 1u], iv)) {
                            if (iv > UINT32_MAX) return false;
                            nested_align = std::max<uint32_t>(1u, static_cast<uint32_t>(iv));
                            ++k;
                        } else if (ik == "air.struct_type_info" && k + 1u < imd->operands.size()) {
                            if (nested_struct_md == 0u) nested_struct_md = imd->operands[k + 1u];
                            ++k;
                        }
                    }
                    if (!have_kind || !have_id) return false;
                    if (arr_len > 0u && per_slot > 1u) return false;
                    if (bs == 0u || (bs % per_slot) != 0u) return false;
                    const uint32_t elem_size = bs / per_slot;
                    if (kind != NM_AIR_ARGBUF_CONSTANT && elem_size != 8u) return false;
                    if (outer > UINT32_MAX / per_slot) return false;
                    const uint32_t total_count = outer * per_slot;
                    uint32_t nested_idx = kNakReflNoneIdx;
                    if (is_argbuf && nested_struct_md != 0u) {
                        if (!build_layout(nested_struct_md, nested_size, nested_align, depth + 1, nested_idx)) {
                            return false;
                        }
                    }
                    for (uint32_t q = 0u; q < total_count; ++q) {
                        NmAirArgBufSlot slot{};
                        slot.argument_index = id + q;
                        slot.kind = kind;
                        slot.byte_offset = bo + q * elem_size;
                        slot.byte_size = elem_size;
                        slot.nested_layout = nested_idx;
                        out_slots.push_back(slot);
                    }
                    if (id > UINT32_MAX - total_count) return false;
                    out_id_span = std::max(out_id_span, id + total_count);
                } else if (md_u64_or_fc(indirect_md, first_id64)) {
                    if (first_id64 > UINT32_MAX || prefix_struct_md == 0u) return false;
                    const uint32_t first_id = static_cast<uint32_t>(first_id64);
                    std::vector<NmAirArgBufSlot> inner_slots;
                    uint32_t inner_span = 0u, inner_end = 0u;
                    if (!decode_struct(prefix_struct_md, depth + 1, inner_slots, inner_span, inner_end)) {
                        return false;
                    }
                    if (inner_end > bs) return false;
                    for (uint32_t e = 0u; e < outer; ++e) {
                        const uint32_t elem_off = bo + e * bs;
                        const uint32_t elem_id_base = first_id + e * inner_span;
                        for (const auto &is : inner_slots) {
                            NmAirArgBufSlot s = is;
                            s.argument_index += elem_id_base;
                            s.byte_offset += elem_off;
                            out_slots.push_back(s);
                        }
                    }
                    if (inner_span > 0u && outer > (UINT32_MAX - first_id) / inner_span) return false;
                    out_id_span = std::max(out_id_span, first_id + outer * inner_span);
                } else {
                    return false;
                }
            } else if (prefix_struct_md != 0u) {
                std::vector<NmAirArgBufSlot> inner_slots;
                uint32_t inner_span = 0u, inner_end = 0u;
                if (!decode_struct(prefix_struct_md, depth + 1, inner_slots, inner_span, inner_end)) {
                    return false;
                }
                if (inner_end > bs) return false;
                if (!inner_slots.empty()) {
                    if (arr_len > 1u) return false;
                    for (const auto &is : inner_slots) {
                        NmAirArgBufSlot s = is;
                        s.byte_offset += bo;
                        out_slots.push_back(s);
                    }
                    out_id_span = std::max(out_id_span, inner_span);
                }
            }
        }
        return true;
    }

    bool build_layout(uint32_t struct_md_id,
                      uint32_t encoded_len,
                      uint32_t alignment,
                      int depth,
                      uint32_t &out_layout_idx) {
        if (depth > 16 || struct_md_id == 0u) return false;
        const uint32_t idx = static_cast<uint32_t>(layouts.size());
        layouts.push_back(NmAirArgBufLayout{encoded_len, std::max<uint32_t>(1u, alignment), 0u, 0u});
        std::vector<NmAirArgBufSlot> local_slots;
        uint32_t span = 0u, max_end = 0u;
        if (!decode_struct(struct_md_id, depth, local_slots, span, max_end)) {
            return false;
        }
        if (layouts[idx].encoded_length == 0u) {
            const uint32_t al = layouts[idx].alignment;
            layouts[idx].encoded_length = (max_end + al - 1u) & ~(al - 1u);
        }
        for (const auto &s : local_slots) {
            if (s.byte_offset > layouts[idx].encoded_length ||
                s.byte_size > layouts[idx].encoded_length - s.byte_offset) {
                return false;
            }
        }
        layouts[idx].slot_start = static_cast<uint32_t>(slots.size());
        layouts[idx].slot_count = static_cast<uint32_t>(local_slots.size());
        slots.insert(slots.end(), local_slots.begin(), local_slots.end());
        out_layout_idx = idx;
        return true;
    }
};

static bool nak_eval_fc_global_u32(const nm::air::AirModule &mod,
                                   const std::unordered_map<uint32_t, NmAirFuncConstValue> &fc_map,
                                   uint32_t gvid,
                                   uint32_t &out_v) {
    if (gvid == UINT32_MAX) return false;
    if (auto fcit = mod.global_to_fc_index.find(gvid); fcit != mod.global_to_fc_index.end()) {
        auto it = fc_map.find(fcit->second);
        if (it == fc_map.end()) { out_v = 0u; return true; }
        uint32_t raw = 0u;
        const size_t n = std::min<size_t>(
            sizeof(raw), (it->second.size > 0u && it->second.size <= sizeof(it->second.data))
                             ? static_cast<size_t>(it->second.size)
                             : sizeof(it->second.data));
        if (n > 0u) std::memcpy(&raw, it->second.data, n);
        out_v = raw;
        return true;
    }
    return false;
}

template <typename T>
static T *nak_dup_vec(const std::vector<T> &v, uint32_t *out_count, bool &oom) {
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

} // namespace

extern "C" {

NmAirStatus nm_nak_metallib_inspect_argument_buffer(const uint8_t *metallib_bytes,
                                                    size_t metallib_size,
                                                    const char *function_name,
                                                    uint32_t buffer_index,
                                                    const NmAirFuncConstValue *func_constants,
                                                    uint32_t func_constant_count,
                                                    NmAirInspectedArgBuf *out_argbuf) {
    if (!metallib_bytes || metallib_size == 0 || !out_argbuf ||
        (func_constant_count > 0 && !func_constants)) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_argbuf, 0, sizeof(*out_argbuf));

    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    nm::air::MtlbArchive arc;
    std::string err;
    std::string target_fn = function_name ? function_name : "";

    if (nm::air::parse_mtlb(metallib_bytes, metallib_size, false, arc, err)) {
        const nm::air::MtlbFunctionEntry *fe = nullptr;
        if (!target_fn.empty()) {
            fe = arc.find_function(target_fn);
        } else if (arc.functions.size() == 1) {
            fe = &arc.functions[0];
            target_fn = fe->name;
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

    nm::air::AirModule mod;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err) ||
        !nm::air::parse_air_metadata(mod, err)) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }

    const nm::air::AirEntryPointMeta *entry = nullptr;
    if (!target_fn.empty()) {
        for (const auto &ep : mod.entries) {
            if (ep.func_name == target_fn) { entry = &ep; break; }
        }
    } else if (mod.entries.size() == 1) {
        entry = &mod.entries[0];
    }
    if (!entry) return NM_AIR_ERR_FUNCTION_NOT_FOUND;

    std::unordered_map<uint32_t, NmAirFuncConstValue> fc_map;
    for (uint32_t i = 0; i < func_constant_count; ++i) {
        fc_map[func_constants[i].index] = func_constants[i];
    }

    const nm::air::AirFunction *afn = mod.lookup_function(entry->func_val_id);
    if (!afn) afn = mod.find_function_by_name(entry->func_name);

    const nm::air::AirArgMeta *found = nullptr;
    for (const auto &raw_a : entry->inputs) {
        if (raw_a.kind != nm::air::AirArgKind::ArgumentBuffer &&
            raw_a.kind != nm::air::AirArgKind::Buffer) {
            continue;
        }
        uint32_t loc = raw_a.location_index;
        (void)nak_eval_fc_global_u32(mod, fc_map, raw_a.location_index_global_val_id, loc);
        if (loc != buffer_index) continue;

        bool active = !raw_a.unused;
        uint32_t pred_v = 1u;
        if (active && nak_eval_fc_global_u32(mod, fc_map, raw_a.fc_pred_global_val_id, pred_v) && pred_v == 0u) {
            active = false;
        }
        if (!active) continue;
        if (found != nullptr) {
            return NM_AIR_ERR_INVALID_ARGUMENT;
        }
        found = &raw_a;
    }
    if (!found || found->kind != nm::air::AirArgKind::ArgumentBuffer ||
        found->struct_type_info_md_id == 0u) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    uint32_t pointee_tid = UINT32_MAX;
    if (afn && found->arg_index < afn->arg_type_ids.size()) {
        const uint32_t atid = afn->arg_type_ids[found->arg_index];
        if (atid < mod.types.size() && mod.types[atid].kind == nm::air::TypeKind::Pointer) {
            pointee_tid = mod.types[atid].elem_type;
        }
    }
    uint32_t align = found->type_align;
    uint32_t sz = found->type_size ? found->type_size : found->buffer_size;
    if (pointee_tid < mod.types.size()) {
        if (align == 0u) align = mod.type_align_bytes(pointee_tid);
        if (sz == 0u) sz = mod.type_size_bytes(pointee_tid);
    }
    align = std::max<uint32_t>(1u, align);

    NakArgBufLayoutBuilder builder{mod, fc_map, {}, {}, {}};
    uint32_t root_idx = kNakReflNoneIdx;
    if (!builder.build_layout(found->struct_type_info_md_id, sz, align, 0, root_idx) ||
        root_idx != 0u || builder.layouts.empty()) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }

    bool oom = false;
    out_argbuf->layouts = nak_dup_vec(builder.layouts, &out_argbuf->layout_count, oom);
    out_argbuf->slots = nak_dup_vec(builder.slots, &out_argbuf->slot_count, oom);
    if (oom) {
        nm_nak_free_inspected_argument_buffer(out_argbuf);
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    return NM_AIR_OK;
}

void nm_nak_free_inspected_argument_buffer(NmAirInspectedArgBuf *argbuf) {
    if (!argbuf) return;
    std::free(argbuf->layouts);
    std::free(argbuf->slots);
    std::memset(argbuf, 0, sizeof(*argbuf));
}
}

struct NmNakCompiler {
    uint32_t chip_id = 0;
#ifdef NM_AIR_HAS_NAK
    struct nv_device_info dev{};
    struct nak_compiler *nak = nullptr;
    nir_shader_compiler_options nir_opts_regular{};
    nir_shader_compiler_options nir_opts_uber{};
    NmNakTargetInfo target{};
#endif
};

namespace {

constexpr const char *kNakRevisionTensorHmma =
    "air-to-nak-v23-tensor-hmma-fp16-bl-uav+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr const char *kNakRevisionScalarSgm =
    "air-to-nak-v23-scalar-sgm-fp16-bl-uav+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr const char *kNakRevisionTensorHmmaNoFp16 =
    "air-to-nak-v23-tensor-hmma-fp32-bl-uav+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr const char *kNakRevisionScalarSgmNoFp16 =
    "air-to-nak-v23-scalar-sgm-fp32-bl-uav+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";

bool nv_tensor_hmma_env_enabled() {
    const char *e = std::getenv("NNV_TENSOR_HMMA");
    return !(e && e[0] == '0' && e[1] == '\0');
}

bool nv_fp16_env_enabled() {
    return getenv("NNV_DISABLE_FP16") == nullptr;
}

bool nv_tensor_hmma_enabled_for_sm(uint32_t sm) {
    return sm >= 75u && nv_tensor_hmma_env_enabled();
}

const char *active_nak_revision() {
    const bool fp16 = nv_fp16_env_enabled();
    if (nv_tensor_hmma_env_enabled()) {
        return fp16 ? kNakRevisionTensorHmma : kNakRevisionTensorHmmaNoFp16;
    }
    return fp16 ? kNakRevisionScalarSgm : kNakRevisionScalarSgmNoFp16;
}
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

std::string strip_vis_suffix(std::string s) {
    static constexpr char kVisSuffix[] = ".MTL_VISIBLE_FN_REF";
    static constexpr size_t kVisLen = sizeof(kVisSuffix) - 1u;
    if (s.size() > kVisLen && s.compare(s.size() - kVisLen, kVisLen, kVisSuffix) == 0) {
        s.resize(s.size() - kVisLen);
    }
    return s;
}

bool put_canon_fcs(std::vector<uint8_t> &buf,
                   const NmAirFuncConstValue *func_constants,
                   uint32_t func_constant_count) {
    if (func_constant_count > 0u && !func_constants) return false;
    std::vector<NmAirFuncConstValue> fcs;
    fcs.reserve(func_constant_count);
    for (uint32_t i = 0u; i < func_constant_count; ++i) {
        fcs.push_back(func_constants[i]);
    }
    std::sort(fcs.begin(), fcs.end(), [](const NmAirFuncConstValue &a, const NmAirFuncConstValue &b) {
        return a.index < b.index;
    });
    put_u32(buf, static_cast<uint32_t>(fcs.size()));
    for (const auto &fc : fcs) {
        put_u32(buf, fc.index);
        put_u32(buf, fc.type);
        put_u32(buf, fc.size);
        put_bytes(buf, fc.data, std::min<size_t>(fc.size, sizeof(fc.data)));
    }
    return true;
}

bool mtlb_entry_fast_hash(const nm::air::MtlbFunctionEntry &fe, uint8_t out_hash[32]) {
    for (size_t i = 0; i < 32u; ++i) {
        if (fe.sha256[i] != 0u) {
            std::memcpy(out_hash, fe.sha256, 32u);
            return true;
        }
    }
    if (fe.wrapper_ptr && fe.wrapper_size > 0) {
        nm::air::sha256_bytes(fe.wrapper_ptr, fe.wrapper_size, out_hash);
        return true;
    }
    if (fe.bitcode_ptr && fe.bitcode_size > 0) {
        nm::air::sha256_bytes(fe.bitcode_ptr, fe.bitcode_size, out_hash);
        return true;
    }
    return false;
}

bool put_linked_func_key(std::vector<uint8_t> &buf, const NmAirLinkedFunction &lf) {
    const std::string sym = lf.symbol_name ? lf.symbol_name : "";
    const std::string raw_entry = lf.entry_name ? lf.entry_name : "";
    put_lstr(buf, sym);
    put_lstr(buf, raw_entry);
    uint8_t lsha[32]{};
    if (lf.metallib_bytes && lf.metallib_size > 0) {
        std::string entry_n = strip_vis_suffix(!raw_entry.empty() ? raw_entry : sym);
        nm::air::MtlbArchive larc;
        std::string lerr;
        const nm::air::MtlbFunctionEntry *lfe = nullptr;
        if (nm::air::parse_mtlb(lf.metallib_bytes, lf.metallib_size, false, larc, lerr)) {
            lfe = entry_n.empty() ? nullptr : larc.find_function(entry_n);
            if (!lfe && !entry_n.empty()) {
                const std::string want_m = nm::air::extract_itanium_base_name(entry_n);
                const std::string &want = want_m.empty() ? entry_n : want_m;
                for (const auto &cand : larc.functions) {
                    const std::string cname = strip_vis_suffix(cand.name);
                    if (cname == want || nm::air::extract_itanium_base_name(cname) == want) {
                        lfe = &cand;
                        break;
                    }
                }
            }
            if (!lfe && entry_n.empty() && larc.functions.size() == 1u) {
                lfe = &larc.functions[0];
            }
        }
        if (lfe && mtlb_entry_fast_hash(*lfe, lsha)) {
            put_u32(buf, 1u);
            put_u64(buf, lfe->bitcode_size);
        } else {
            put_u32(buf, 1u);
            put_u64(buf, lf.metallib_size);
            nm::air::sha256_bytes(lf.metallib_bytes, lf.metallib_size, lsha);
        }
    } else if (lf.bitcode_bytes && lf.bitcode_size > 0) {
        put_u32(buf, 2u);
        put_u64(buf, lf.bitcode_size);
        nm::air::sha256_bytes(lf.bitcode_bytes, lf.bitcode_size, lsha);
    } else {
        put_u32(buf, 0u);
        put_u64(buf, 0u);
    }
    put_bytes(buf, lsha, 32);
    return put_canon_fcs(buf, lf.func_constants, lf.func_constant_count);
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
    struct stat fast_st{};
    if (::stat(dir.c_str(), &fast_st) == 0) {
        return S_ISDIR(fast_st.st_mode);
    }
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
    lidx.align_mul = 8;
    lidx.align_offset = 0;
    nir_def *pair = _nir_build_ldc_nv(b, 2, 32, c0, sz_off, lidx);
    return nir_pack_64_2x32(b, pair);
}

static nir_def *load_cb0_uav_desc(nir_builder *b, nir_def *slot_u32) {
    nir_def *c0 = nir_imm_int(b, 0);
    nir_def *uav_idx = nir_umin(b, slot_u32, nir_imm_int(b, static_cast<int>(NM_NAK_CB0_MAX_TEX_SLOTS - 1u)));
    nir_def *off = nir_iadd_imm(b, nir_imul_imm(b, uav_idx, 16),
                                static_cast<int>(NM_NAK_CB0_UAV_OFFSET));
    struct _nir_ldc_nv_indices lidx{};
    lidx.align_mul = 16;
    lidx.align_offset = 0;
    return _nir_build_ldc_nv(b, 4, 32, c0, off, lidx);
}

static nir_def *load_cb0_uav_slice_pitch(nir_builder *b, nir_def *slot_u32) {
    nir_def *c0 = nir_imm_int(b, 0);
    nir_def *uav_idx = nir_umin(b, slot_u32, nir_imm_int(b, static_cast<int>(NM_NAK_CB0_MAX_TEX_SLOTS - 1u)));
    nir_def *off = nir_iadd_imm(b, nir_imul_imm(b, uav_idx, 4),
                                static_cast<int>(NM_NAK_CB0_UAV_EXT_OFFSET));
    struct _nir_ldc_nv_indices lidx{};
    lidx.align_mul = 4;
    lidx.align_offset = 0;
    return _nir_build_ldc_nv(b, 1, 32, c0, off, lidx);
}

static nir_def *load_cb0_tic_handle(nir_builder *b, nir_def *slot_u32) {
    nir_def *c0 = nir_imm_int(b, 0);
    nir_def *is_fbf = nir_uge_imm(b, slot_u32, 192);
    nir_def *fbf_idx = nir_iand_imm(b, nir_iadd_imm(b, slot_u32, -192),
                                    static_cast<int>(NM_NAK_CB0_MAX_FB_FETCH_SLOTS - 1u));
    nir_def *fbf_off = nir_iadd_imm(b, nir_imul_imm(b, fbf_idx, 4),
                                    static_cast<int>(NM_NAK_CB0_FB_FETCH_OFFSET));
    nir_def *tex_idx = nir_umin(b, slot_u32, nir_imm_int(b, static_cast<int>(NM_NAK_CB0_MAX_TEX_SLOTS - 1u)));
    nir_def *tex_off = nir_iadd_imm(b, nir_imul_imm(b, tex_idx, 4),
                                    static_cast<int>(NM_NAK_CB0_TEX_OFFSET));
    nir_def *off = nir_bcsel(b, is_fbf, fbf_off, tex_off);
    struct _nir_ldc_nv_indices lidx{};
    lidx.align_mul = 4;
    lidx.align_offset = 0;
    return _nir_build_ldc_nv(b, 1, 32, c0, off, lidx);
}

static nir_def *load_cb0_tsc_handle(nir_builder *b, nir_def *slot_u32) {
    nir_def *c0 = nir_imm_int(b, 0);
    nir_def *is_inl = nir_uge_imm(b, slot_u32, 16);
    nir_def *inl_idx = nir_iand_imm(b, nir_iadd_imm(b, slot_u32, -16),
                                    static_cast<int>(NM_NAK_CB0_MAX_INLINE_SAMPLER_SLOTS - 1u));
    nir_def *inl_off = nir_iadd_imm(b, nir_imul_imm(b, inl_idx, 4),
                                    static_cast<int>(NM_NAK_CB0_INLINE_SAMPLER_OFFSET));
    nir_def *smp_idx = nir_iand_imm(b, slot_u32, 15);
    nir_def *smp_off = nir_iadd_imm(b, nir_imul_imm(b, smp_idx, 4),
                                    static_cast<int>(NM_NAK_CB0_SAMPLER_OFFSET));
    nir_def *off = nir_bcsel(b, is_inl, inl_off, smp_off);
    struct _nir_ldc_nv_indices lidx{};
    lidx.align_mul = 4;
    lidx.align_offset = 0;
    return _nir_build_ldc_nv(b, 1, 32, c0, off, lidx);
}

static nir_def *tex_bpp_from_fmt(nir_builder *b, nir_def *fmt_code) {
    nir_def *is_16b = nir_ior(b, nir_ieq_imm(b, fmt_code, 7),
                      nir_ior(b, nir_ieq_imm(b, fmt_code, 46),
                                 nir_ieq_imm(b, fmt_code, 47)));
    nir_def *is_8b = nir_ior(b, nir_ieq_imm(b, fmt_code, 2),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 10),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 14),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 23),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 29),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 40),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 41),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 44),
                                nir_ieq_imm(b, fmt_code, 45)))))))));
    nir_def *is_1b = nir_ior(b, nir_ieq_imm(b, fmt_code, 3),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 4),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 24),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 30),
                                nir_ieq_imm(b, fmt_code, 31)))));
    nir_def *is_2b = nir_ior(b, nir_ieq_imm(b, fmt_code, 5),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 8),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 11),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 18),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 19),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 20),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 21),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 25),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 27),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 32),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 33),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 36),
                                nir_ieq_imm(b, fmt_code, 37)))))))))))));
    return nir_bcsel(b, is_16b, nir_imm_int(b, 16),
           nir_bcsel(b, is_8b, nir_imm_int(b, 8),
           nir_bcsel(b, is_1b, nir_imm_int(b, 1),
           nir_bcsel(b, is_2b, nir_imm_int(b, 2),
                     nir_imm_int(b, 4)))));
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
    auto to_snorm = [&](nir_def *c, double scale) {
        nir_def *cl = nir_fmin(b, nir_fmax(b, c, nir_imm_float(b, -1.0f)), nir_imm_float(b, 1.0f));
        return nir_f2i32(b, nir_fround_even(b, nir_fmul_imm(b, cl, scale)));
    };
    nir_def *u8_r = nir_iand_imm(b, to_unorm(r, 255.0), 0xFF);
    nir_def *u8_g = nir_iand_imm(b, to_unorm(g, 255.0), 0xFF);
    nir_def *u8_b = nir_iand_imm(b, to_unorm(bl, 255.0), 0xFF);
    nir_def *u8_a = nir_iand_imm(b, to_unorm(a, 255.0), 0xFF);
    nir_def *s8_r = nir_iand_imm(b, to_snorm(r, 127.0), 0xFF);
    nir_def *s8_g = nir_iand_imm(b, to_snorm(g, 127.0), 0xFF);
    nir_def *s8_b = nir_iand_imm(b, to_snorm(bl, 127.0), 0xFF);
    nir_def *s8_a = nir_iand_imm(b, to_snorm(a, 127.0), 0xFF);

    nir_def *p_bgra = nir_ior(
        b, nir_ior(b, u8_b, nir_ishl_imm(b, u8_g, 8)),
        nir_ior(b, nir_ishl_imm(b, u8_r, 16), nir_ishl_imm(b, u8_a, 24)));
    nir_def *p_rgba = nir_ior(
        b, nir_ior(b, u8_r, nir_ishl_imm(b, u8_g, 8)),
        nir_ior(b, nir_ishl_imm(b, u8_b, 16), nir_ishl_imm(b, u8_a, 24)));
    nir_def *p_srgba = nir_ior(
        b, nir_ior(b, s8_r, nir_ishl_imm(b, s8_g, 8)),
        nir_ior(b, nir_ishl_imm(b, s8_b, 16), nir_ishl_imm(b, s8_a, 24)));
    nir_def *r10 = nir_iand_imm(b, to_unorm(r, 1023.0), 0x3FF);
    nir_def *g10 = nir_iand_imm(b, to_unorm(g, 1023.0), 0x3FF);
    nir_def *b10 = nir_iand_imm(b, to_unorm(bl, 1023.0), 0x3FF);
    nir_def *a2  = nir_iand_imm(b, to_unorm(a, 3.0), 0x3);
    nir_def *p_bgr10 = nir_ior(
        b, nir_ior(b, b10, nir_ishl_imm(b, g10, 10)),
        nir_ior(b, nir_ishl_imm(b, r10, 20), nir_ishl_imm(b, a2, 30)));
    nir_def *p_rgb10 = nir_ior(
        b, nir_ior(b, r10, nir_ishl_imm(b, g10, 10)),
        nir_ior(b, nir_ishl_imm(b, b10, 20), nir_ishl_imm(b, a2, 30)));
    auto to_xr10 = [&](nir_def *c) {
        return nir_iand_imm(
            b, nir_f2u32(b, nir_fmin(b, nir_fmax(b, nir_fadd_imm(b, nir_fmul_imm(b, c, 510.0), 384.5),
                                                 nir_imm_float(b, 0.0f)),
                                     nir_imm_float(b, 1023.0f))),
            0x3FF);
    };
    nir_def *p_xr10 = nir_ior(
        b, nir_ior(b, to_xr10(bl), nir_ishl_imm(b, to_xr10(g), 10)),
        nir_ior(b, nir_ishl_imm(b, to_xr10(r), 20), nir_ishl_imm(b, a2, 30)));
    nir_def *u16_r = nir_iand_imm(b, to_unorm(r, 65535.0), 0xFFFF);
    nir_def *u16_g = nir_iand_imm(b, to_unorm(g, 65535.0), 0xFFFF);
    nir_def *u16_b = nir_iand_imm(b, to_unorm(bl, 65535.0), 0xFFFF);
    nir_def *u16_a = nir_iand_imm(b, to_unorm(a, 65535.0), 0xFFFF);
    nir_def *s16_r = nir_iand_imm(b, to_snorm(r, 32767.0), 0xFFFF);
    nir_def *s16_g = nir_iand_imm(b, to_snorm(g, 32767.0), 0xFFFF);
    nir_def *s16_b = nir_iand_imm(b, to_snorm(bl, 32767.0), 0xFFFF);
    nir_def *s16_a = nir_iand_imm(b, to_snorm(a, 32767.0), 0xFFFF);
    nir_def *p_rg16u = nir_ior(b, u16_r, nir_ishl_imm(b, u16_g, 16));
    nir_def *p_rg16s = nir_ior(b, s16_r, nir_ishl_imm(b, s16_g, 16));
    nir_def *p_rg16f = nir_pack_half_2x16_split(b, r, g);
    nir_def *f11_r = nir_iand_imm(b, nir_ushr_imm(b, nir_pack_half_2x16_split(b, nir_fmax(b, r, nir_imm_float(b, 0.0f)), nir_imm_float(b, 0.0f)), 4), 0x7FF);
    nir_def *f11_g = nir_iand_imm(b, nir_ushr_imm(b, nir_pack_half_2x16_split(b, nir_fmax(b, g, nir_imm_float(b, 0.0f)), nir_imm_float(b, 0.0f)), 4), 0x7FF);
    nir_def *f10_b = nir_iand_imm(b, nir_ushr_imm(b, nir_pack_half_2x16_split(b, nir_fmax(b, bl, nir_imm_float(b, 0.0f)), nir_imm_float(b, 0.0f)), 5), 0x3FF);
    nir_def *p_rg11b10 = nir_ior(b, f11_r, nir_ior(b, nir_ishl_imm(b, f11_g, 11), nir_ishl_imm(b, f10_b, 22)));

    nir_def *p32 = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 1), p_rgba,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 6), p_bgr10,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 9), p_rg16u,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 12), p_rg16f,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 13), r,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 15), p_rgb10,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 16), p_rg11b10,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 22), p_xr10,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 26), p_srgba,
                   nir_bcsel(b, nir_ieq_imm(b, fmt_code, 28), p_rg16s, p_bgra))))))))));

    nir_def *is_8b = nir_ior(b, nir_ieq_imm(b, fmt_code, 2),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 10),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 14),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 23),
                                nir_ieq_imm(b, fmt_code, 29)))));
    nir_def *is_1b = nir_ior(b, nir_ieq_imm(b, fmt_code, 3),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 4),
                                nir_ieq_imm(b, fmt_code, 24)));
    nir_def *is_2b = nir_ior(b, nir_ieq_imm(b, fmt_code, 5),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 8),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 11),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 18),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 19),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 20),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 21),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 25),
                                nir_ieq_imm(b, fmt_code, 27)))))))));

    nir_push_if(b, is_8b);
    {
        nir_def *f16_lo = nir_pack_half_2x16_split(b, r, g);
        nir_def *f16_hi = nir_pack_half_2x16_split(b, bl, a);
        nir_def *u16_hi = nir_ior(b, u16_b, nir_ishl_imm(b, u16_a, 16));
        nir_def *s16_hi = nir_ior(b, s16_b, nir_ishl_imm(b, s16_a, 16));
        nir_def *lo = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 14), r,
                      nir_bcsel(b, nir_ieq_imm(b, fmt_code, 10), p_rg16u,
                      nir_bcsel(b, nir_ieq_imm(b, fmt_code, 29), p_rg16s, f16_lo)));
        nir_def *hi = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 14), g,
                      nir_bcsel(b, nir_ieq_imm(b, fmt_code, 10), u16_hi,
                      nir_bcsel(b, nir_ieq_imm(b, fmt_code, 29), s16_hi, f16_hi)));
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
    nir_push_if(b, is_1b);
    {
        nir_def *b8_val = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 4), u8_a,
                          nir_bcsel(b, nir_ieq_imm(b, fmt_code, 24), s8_r, u8_r));
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x1;
        sidx.align_mul = 1;
        sidx.align_offset = 0;
        _nir_build_store_global(b, nir_u2u8(b, b8_val), addr, sidx);
    }
    nir_push_else(b, nullptr);
    nir_push_if(b, is_2b);
    {
        nir_def *p_rg8 = nir_ior(b, u8_r, nir_ishl_imm(b, u8_g, 8));
        nir_def *p_srg8 = nir_ior(b, s8_r, nir_ishl_imm(b, s8_g, 8));
        nir_def *p_r16f = nir_iand_imm(b, nir_pack_half_2x16_split(b, r, nir_imm_float(b, 0.0f)), 0xFFFF);
        nir_def *p_565 = nir_ior(b, nir_iand_imm(b, to_unorm(bl, 31.0), 0x1F),
                         nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, to_unorm(g, 63.0), 0x3F), 5),
                                    nir_ishl_imm(b, nir_iand_imm(b, to_unorm(r, 31.0), 0x1F), 11)));
        nir_def *p_5551 = nir_ior(b, nir_iand_imm(b, to_unorm(bl, 31.0), 0x1F),
                          nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, to_unorm(g, 31.0), 0x1F), 5),
                          nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, to_unorm(r, 31.0), 0x1F), 10),
                                     nir_ishl_imm(b, nir_iand_imm(b, to_unorm(a, 1.0), 1), 15))));
        nir_def *p_4444 = nir_ior(b, nir_iand_imm(b, to_unorm(a, 15.0), 0xF),
                          nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, to_unorm(bl, 15.0), 0xF), 4),
                          nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, to_unorm(g, 15.0), 0xF), 8),
                                     nir_ishl_imm(b, nir_iand_imm(b, to_unorm(r, 15.0), 0xF), 12))));
        nir_def *p_1555 = nir_ior(b, nir_iand_imm(b, to_unorm(a, 1.0), 1),
                          nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, to_unorm(bl, 31.0), 0x1F), 1),
                          nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, to_unorm(g, 31.0), 0x1F), 6),
                                     nir_ishl_imm(b, nir_iand_imm(b, to_unorm(r, 31.0), 0x1F), 11))));
        nir_def *v16 = nir_bcsel(b, nir_ieq_imm(b, fmt_code, 8), u16_r,
                       nir_bcsel(b, nir_ieq_imm(b, fmt_code, 11), p_r16f,
                       nir_bcsel(b, nir_ieq_imm(b, fmt_code, 18), p_565,
                       nir_bcsel(b, nir_ieq_imm(b, fmt_code, 19), p_5551,
                       nir_bcsel(b, nir_ieq_imm(b, fmt_code, 20), p_4444,
                       nir_bcsel(b, nir_ieq_imm(b, fmt_code, 21), p_1555,
                       nir_bcsel(b, nir_ieq_imm(b, fmt_code, 25), p_srg8,
                       nir_bcsel(b, nir_ieq_imm(b, fmt_code, 27), s16_r, p_rg8))))))));
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x1;
        sidx.align_mul = 2;
        sidx.align_offset = 0;
        _nir_build_store_global(b, nir_u2u16(b, v16), addr, sidx);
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

static void pack_and_store_pitch_pixel_int(nir_builder *b,
                                           nir_def *addr,
                                           nir_def *fmt_code,
                                           nir_def *rgba_i32) {
    nir_def *r = nir_channel(b, rgba_i32, 0);
    nir_def *g = nir_channel(b, rgba_i32, 1);
    nir_def *bl = nir_channel(b, rgba_i32, 2);
    nir_def *a = nir_channel(b, rgba_i32, 3);
    nir_def *is_16b = nir_ior(b, nir_ieq_imm(b, fmt_code, 46), nir_ieq_imm(b, fmt_code, 47));
    nir_def *is_8b = nir_ior(b, nir_ieq_imm(b, fmt_code, 40),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 41),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 44), nir_ieq_imm(b, fmt_code, 45))));
    nir_def *is_1b = nir_ior(b, nir_ieq_imm(b, fmt_code, 30), nir_ieq_imm(b, fmt_code, 31));
    nir_def *is_2b = nir_ior(b, nir_ieq_imm(b, fmt_code, 32),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 33),
                     nir_ior(b, nir_ieq_imm(b, fmt_code, 36), nir_ieq_imm(b, fmt_code, 37))));
    nir_push_if(b, is_16b);
    {
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0xF;
        sidx.align_mul = 16;
        _nir_build_store_global(b, rgba_i32, addr, sidx);
    }
    nir_push_else(b, nullptr);
    nir_push_if(b, is_8b);
    {
        nir_def *is_rg32 = nir_ior(b, nir_ieq_imm(b, fmt_code, 44), nir_ieq_imm(b, fmt_code, 45));
        nir_def *lo = nir_bcsel(b, is_rg32, r, nir_ior(b, nir_iand_imm(b, r, 0xFFFF), nir_ishl_imm(b, g, 16)));
        nir_def *hi = nir_bcsel(b, is_rg32, g, nir_ior(b, nir_iand_imm(b, bl, 0xFFFF), nir_ishl_imm(b, a, 16)));
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x3;
        sidx.align_mul = 8;
        _nir_build_store_global(b, nir_vec2(b, lo, hi), addr, sidx);
    }
    nir_push_else(b, nullptr);
    nir_push_if(b, is_1b);
    {
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x1;
        sidx.align_mul = 1;
        _nir_build_store_global(b, nir_u2u8(b, r), addr, sidx);
    }
    nir_push_else(b, nullptr);
    nir_push_if(b, is_2b);
    {
        nir_def *is_rg8 = nir_ior(b, nir_ieq_imm(b, fmt_code, 32), nir_ieq_imm(b, fmt_code, 33));
        nir_def *v16 = nir_bcsel(b, is_rg8,
                                 nir_ior(b, nir_iand_imm(b, r, 0xFF), nir_ishl_imm(b, g, 8)),
                                 r);
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x1;
        sidx.align_mul = 2;
        _nir_build_store_global(b, nir_u2u16(b, v16), addr, sidx);
    }
    nir_push_else(b, nullptr);
    {
        nir_def *is_r32 = nir_ior(b, nir_ieq_imm(b, fmt_code, 42), nir_ieq_imm(b, fmt_code, 43));
        nir_def *is_rg16 = nir_ior(b, nir_ieq_imm(b, fmt_code, 38), nir_ieq_imm(b, fmt_code, 39));
        nir_def *p_rgba8 = nir_ior(b, nir_ior(b, nir_iand_imm(b, r, 0xFF), nir_ishl_imm(b, nir_iand_imm(b, g, 0xFF), 8)),
                                      nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, bl, 0xFF), 16), nir_ishl_imm(b, nir_iand_imm(b, a, 0xFF), 24)));
        nir_def *p_rg16 = nir_ior(b, nir_iand_imm(b, r, 0xFFFF), nir_ishl_imm(b, g, 16));
        nir_def *p32 = nir_bcsel(b, is_r32, r, nir_bcsel(b, is_rg16, p_rg16, p_rgba8));
        struct _nir_store_global_indices sidx{};
        sidx.write_mask = 0x1;
        sidx.align_mul = 4;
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
            nir_def *off64 = (off->bit_size == 64) ? off : nir_u2u64(b, off);
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *sz64 = load_cb0_buf_size(b, slot);
            const uint64_t byte_len = std::max<uint64_t>(1u, static_cast<uint64_t>(intr->def.bit_size / 8u) * intr->def.num_components);
            nir_def *in_bounds = nir_iand(
                b, nir_uge_imm(b, sz64, byte_len),
                nir_uge(b, nir_iadd_imm(b, sz64, -static_cast<int64_t>(byte_len)), off64));
            nir_def *safe_off64 = nir_bcsel(b, in_bounds, off64, nir_imm_int64(b, 0));
            nir_def *addr = nir_iadd(b, base, safe_off64);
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
            nir_def *off64 = (off->bit_size == 64) ? off : nir_u2u64(b, off);
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *sz64 = load_cb0_buf_size(b, slot);
            const uint64_t byte_len = std::max<uint64_t>(1u, static_cast<uint64_t>(intr->def.bit_size / 8u) * intr->def.num_components);
            nir_def *in_bounds = nir_iand(
                b, nir_uge_imm(b, sz64, byte_len),
                nir_uge(b, nir_iadd_imm(b, sz64, -static_cast<int64_t>(byte_len)), off64));
            nir_def *safe_off64 = nir_bcsel(b, in_bounds, off64, nir_imm_int64(b, 0));
            nir_def *addr = nir_iadd(b, base, safe_off64);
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
            nir_def *off64 = (off->bit_size == 64) ? off : nir_u2u64(b, off);
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *sz64 = load_cb0_buf_size(b, slot);
            const uint64_t byte_len = std::max<uint64_t>(1u, static_cast<uint64_t>(val->bit_size / 8u) * val->num_components);
            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, base, 0),
                nir_iand(b, nir_uge_imm(b, sz64, byte_len),
                         nir_uge(b, nir_iadd_imm(b, sz64, -static_cast<int64_t>(byte_len)), off64)));
            nir_push_if(b, in_bounds);
            {
                nir_def *addr = nir_iadd(b, base, off64);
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
            nir_def *off64 = (off->bit_size == 64) ? off : nir_u2u64(b, off);
            nir_def *data = intr->src[2].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *sz64 = load_cb0_buf_size(b, slot);
            const uint64_t byte_len = std::max<uint64_t>(1u, static_cast<uint64_t>(intr->def.bit_size / 8u));
            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, base, 0),
                nir_iand(b, nir_uge_imm(b, sz64, byte_len),
                         nir_uge(b, nir_iadd_imm(b, sz64, -static_cast<int64_t>(byte_len)), off64)));
            nir_variable *res_var = nir_local_variable_create(
                b->impl, glsl_uintN_t_type(intr->def.bit_size), "ssbo_atom_res");
            nir_store_var(b, res_var, nir_imm_zero(b, 1, intr->def.bit_size), 0x1);
            nir_push_if(b, in_bounds);
            {
                nir_def *addr = nir_iadd(b, base, off64);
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
            nir_def *off64 = (off->bit_size == 64) ? off : nir_u2u64(b, off);
            nir_def *cmp = intr->src[2].ssa;
            nir_def *data = intr->src[3].ssa;
            nir_def *base = load_cb0_buf_addr(b, slot);
            nir_def *sz64 = load_cb0_buf_size(b, slot);
            const uint64_t byte_len = std::max<uint64_t>(1u, static_cast<uint64_t>(intr->def.bit_size / 8u));
            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, base, 0),
                nir_iand(b, nir_uge_imm(b, sz64, byte_len),
                         nir_uge(b, nir_iadd_imm(b, sz64, -static_cast<int64_t>(byte_len)), off64)));
            nir_variable *res_var = nir_local_variable_create(
                b->impl, glsl_uintN_t_type(intr->def.bit_size), "ssbo_atom_swap_res");
            nir_store_var(b, res_var, nir_imm_zero(b, 1, intr->def.bit_size), 0x1);
            nir_push_if(b, in_bounds);
            {
                nir_def *addr = nir_iadd(b, base, off64);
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
            nir_def *sz64 = load_cb0_buf_size(b, slot);
            nir_def *val = (intr->def.bit_size == 64) ? sz64 : nir_u2u32(b, sz64);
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
            if (intr->def.bit_size != 32) pc = nir_f2fN(b, pc, intr->def.bit_size);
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
            const enum glsl_sampler_dim img_dim = nir_intrinsic_image_dim(intr);
            const bool allow_bl_2d =
                (img_dim != GLSL_SAMPLER_DIM_1D && img_dim != GLSL_SAMPLER_DIM_BUF);
            nir_def *desc = load_cb0_uav_desc(b, slot);
            nir_def *slice_pitch = load_cb0_uav_slice_pitch(b, slot);
            nir_def *va = nir_pack_64_2x32(b, nir_channels(b, desc, 0x3));
            nir_def *w2 = nir_channel(b, desc, 2);
            nir_def *w3 = nir_channel(b, desc, 3);
            nir_def *width = nir_iand_imm(b, w2, 0xFFFF);
            nir_def *height = nir_iand_imm(b, nir_ushr_imm(b, w2, 16), 0xFFFF);
            nir_def *fmt_code = nir_iand_imm(b, nir_ushr_imm(b, w3, 20), 0x3F);
            nir_def *layers_raw = nir_iand_imm(b, nir_ushr_imm(b, w3, 26), 0x3F);

            nir_def *cx = nir_channel(b, coord, 0);
            nir_def *cy = (coord->num_components > 1)
                              ? nir_channel(b, coord, 1)
                              : nir_imm_zero(b, 1, coord->bit_size);
            nir_def *px = (cx->bit_size == 32) ? cx : nir_u2u32(b, cx);
            nir_def *py = (cy->bit_size == 32) ? cy : nir_u2u32(b, cy);
            const bool has_z = (nir_intrinsic_image_array(intr) ||
                                img_dim == GLSL_SAMPLER_DIM_3D) &&
                               coord->num_components > 2;
            nir_def *pz = has_z
                              ? ((nir_channel(b, coord, 2)->bit_size == 32)
                                     ? nir_channel(b, coord, 2)
                                     : nir_u2u32(b, nir_channel(b, coord, 2)))
                              : nir_imm_int(b, 0);

            nir_def *z_ok = has_z
                                ? nir_ior(b, nir_ieq_imm(b, layers_raw, 0), nir_ult(b, pz, layers_raw))
                                : nir_imm_true(b);
            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, va, 0),
                nir_iand(b, nir_ult(b, px, width),
                         nir_iand(b, nir_ult(b, py, height), z_ok)));
            nir_push_if(b, in_bounds);
            {
                nir_def *bpp = tex_bpp_from_fmt(b, fmt_code);
                nir_def *pitch_bytes = nir_iand_imm(b, w3, 0xFFFF0);
                nir_def *bx = nir_imul(b, px, bpp);
                nir_def *pitch_off = nir_iadd(b, nir_imul(b, py, pitch_bytes), bx);
                nir_def *byte_off = pitch_off;
                if (allow_bl_2d) {
                    nir_def *bl_mode = nir_iand_imm(b, w3, 0xF);
                    nir_def *gob_h_log2 = nir_iand_imm(b, nir_iadd_imm(b, bl_mode, -1), 0x7);
                    nir_def *w_gobs = nir_ushr_imm(b, pitch_bytes, 6);
                    nir_def *gob_x = nir_ushr_imm(b, bx, 6);
                    nir_def *gob_y = nir_ushr_imm(b, py, 3);
                    nir_def *block_y = nir_ushr(b, gob_y, gob_h_log2);
                    nir_def *gob_h_mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), gob_h_log2), -1);
                    nir_def *sub_gob_y = nir_iand(b, gob_y, gob_h_mask);
                    nir_def *gob_idx = nir_iadd(
                        b, nir_ishl(b, nir_iadd(b, nir_imul(b, block_y, w_gobs), gob_x), gob_h_log2),
                        sub_gob_y);
                    // Turing / Ampere (SM75+ / GA10B SM87) 512B GOB (64B x 8 rows) swizzle,
                    // bit-exact with pushbuf-nvidia::turing_gob_byte_offset & Mesa nil TuringColor2D.
                    nir_def *in_gob = nir_ior(
                        b,
                        nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, bx, 0x20), 3),
                                   nir_ishl_imm(b, nir_iand_imm(b, py, 0x04), 5)),
                        nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, bx, 0x10), 2),
                                   nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, py, 0x03), 4),
                                              nir_iand_imm(b, bx, 0x0F))));
                    nir_def *bl_off = nir_ior(b, nir_ishl_imm(b, gob_idx, 9), in_gob);
                    byte_off = nir_bcsel(b, nir_ieq_imm(b, bl_mode, 0), pitch_off, bl_off);
                }
                nir_def *slice_off = has_z ? nir_imul(b, nir_u2u64(b, pz), nir_u2u64(b, slice_pitch)) : nir_imm_int64(b, 0);
                nir_def *addr = nir_iadd(b, nir_iadd(b, va, slice_off), nir_u2u64(b, byte_off));

                nir_alu_type base_ty = nir_alu_type_get_base_type(src_type);
                if (base_ty == nir_type_uint || base_ty == nir_type_int) {
                    nir_def *iv = (raw_val->bit_size == 32)
                                      ? raw_val
                                      : ((base_ty == nir_type_int) ? nir_i2i32(b, raw_val) : nir_u2u32(b, raw_val));
                    nir_def *iz = nir_imm_int(b, 0);
                    nir_def *c0 = (iv->num_components > 0) ? nir_channel(b, iv, 0) : iz;
                    nir_def *c1 = (iv->num_components > 1) ? nir_channel(b, iv, 1) : iz;
                    nir_def *c2 = (iv->num_components > 2) ? nir_channel(b, iv, 2) : iz;
                    nir_def *c3 = (iv->num_components > 3) ? nir_channel(b, iv, 3) : iz;
                    pack_and_store_pitch_pixel_int(b, addr, fmt_code, nir_vec4(b, c0, c1, c2, c3));
                } else {
                    nir_def *fv = (raw_val->bit_size == 32) ? raw_val : nir_f2f32(b, raw_val);
                    nir_def *zero = nir_imm_float(b, 0.0f);
                    nir_def *one = nir_imm_float(b, 1.0f);
                    nir_def *c0 = (fv->num_components > 0) ? nir_channel(b, fv, 0) : zero;
                    nir_def *c1 = (fv->num_components > 1) ? nir_channel(b, fv, 1) : zero;
                    nir_def *c2 = (fv->num_components > 2) ? nir_channel(b, fv, 2) : zero;
                    nir_def *c3 = (fv->num_components > 3) ? nir_channel(b, fv, 3) : one;
                    pack_and_store_pitch_pixel(b, addr, fmt_code, nir_vec4(b, c0, c1, c2, c3));
                }
            }
            nir_pop_if(b, nullptr);
            nir_instr_remove(&intr->instr);
            return true;
        }
        case nir_intrinsic_image_atomic:
        case nir_intrinsic_image_atomic_swap: {
            nir_def *slot = intr->src[0].ssa;
            nir_def *coord = intr->src[1].ssa;
            const enum glsl_sampler_dim img_dim = nir_intrinsic_image_dim(intr);
            const bool allow_bl_2d =
                (img_dim != GLSL_SAMPLER_DIM_1D && img_dim != GLSL_SAMPLER_DIM_BUF);
            nir_def *desc = load_cb0_uav_desc(b, slot);
            nir_def *va = nir_pack_64_2x32(b, nir_channels(b, desc, 0x3));
            nir_def *w2 = nir_channel(b, desc, 2);
            nir_def *w3 = nir_channel(b, desc, 3);
            nir_def *width = nir_iand_imm(b, w2, 0xFFFF);
            nir_def *height = nir_iand_imm(b, nir_ushr_imm(b, w2, 16), 0xFFFF);
            nir_def *layers_raw = nir_iand_imm(b, nir_ushr_imm(b, w3, 26), 0x3F);

            nir_def *cx = nir_channel(b, coord, 0);
            nir_def *cy = (coord->num_components > 1)
                              ? nir_channel(b, coord, 1)
                              : nir_imm_zero(b, 1, coord->bit_size);
            nir_def *px = (cx->bit_size == 32) ? cx : nir_u2u32(b, cx);
            nir_def *py = (cy->bit_size == 32) ? cy : nir_u2u32(b, cy);
            const bool has_z = (nir_intrinsic_image_array(intr) ||
                                img_dim == GLSL_SAMPLER_DIM_3D) &&
                               coord->num_components > 2;
            nir_def *pz = has_z
                              ? ((nir_channel(b, coord, 2)->bit_size == 32)
                                     ? nir_channel(b, coord, 2)
                                     : nir_u2u32(b, nir_channel(b, coord, 2)))
                              : nir_imm_int(b, 0);
            nir_def *slice_pitch = has_z ? load_cb0_uav_slice_pitch(b, slot) : nullptr;
            nir_def *z_ok = has_z
                                ? nir_ior(b, nir_ieq_imm(b, layers_raw, 0), nir_ult(b, pz, layers_raw))
                                : nir_imm_true(b);
            const unsigned bpp_val = std::max(1u, intr->def.bit_size / 8u);
            nir_def *in_bounds = nir_iand(
                b, nir_ine_imm(b, va, 0),
                nir_iand(b, nir_ult(b, px, width),
                         nir_iand(b, nir_ult(b, py, height), z_ok)));

            nir_variable *res_var = nir_local_variable_create(
                b->impl, glsl_uintN_t_type(intr->def.bit_size), "img_atom_res");
            nir_store_var(b, res_var, nir_imm_zero(b, 1, intr->def.bit_size), 0x1);
            nir_push_if(b, in_bounds);
            {
                nir_def *pitch_bytes = nir_iand_imm(b, w3, 0xFFFF0);
                nir_def *bx = nir_imul_imm(b, px, static_cast<int>(bpp_val));
                nir_def *pitch_off = nir_iadd(b, nir_imul(b, py, pitch_bytes), bx);
                nir_def *byte_off = pitch_off;
                if (allow_bl_2d) {
                    nir_def *bl_mode = nir_iand_imm(b, w3, 0xF);
                    nir_def *gob_h_log2 = nir_iand_imm(b, nir_iadd_imm(b, bl_mode, -1), 0x7);
                    nir_def *w_gobs = nir_ushr_imm(b, pitch_bytes, 6);
                    nir_def *gob_x = nir_ushr_imm(b, bx, 6);
                    nir_def *gob_y = nir_ushr_imm(b, py, 3);
                    nir_def *block_y = nir_ushr(b, gob_y, gob_h_log2);
                    nir_def *gob_h_mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), gob_h_log2), -1);
                    nir_def *sub_gob_y = nir_iand(b, gob_y, gob_h_mask);
                    nir_def *gob_idx = nir_iadd(
                        b, nir_ishl(b, nir_iadd(b, nir_imul(b, block_y, w_gobs), gob_x), gob_h_log2),
                        sub_gob_y);
                    nir_def *in_gob = nir_ior(
                        b,
                        nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, bx, 0x20), 3),
                                   nir_ishl_imm(b, nir_iand_imm(b, py, 0x04), 5)),
                        nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, bx, 0x10), 2),
                                   nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, py, 0x03), 4),
                                              nir_iand_imm(b, bx, 0x0F))));
                    nir_def *bl_off = nir_ior(b, nir_ishl_imm(b, gob_idx, 9), in_gob);
                    byte_off = nir_bcsel(b, nir_ieq_imm(b, bl_mode, 0), pitch_off, bl_off);
                }
                nir_def *slice_off = has_z
                    ? nir_imul(b, nir_u2u64(b, pz), nir_u2u64(b, slice_pitch))
                    : nir_imm_int64(b, 0);
                nir_def *addr = nir_iadd(b, nir_iadd(b, va, slice_off), nir_u2u64(b, byte_off));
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

static nir_def *widen_tex_src_to_32(nir_builder *b, nir_def *v, bool is_int, bool is_signed) {
    if (!v || v->bit_size == 32) return v;
    if (is_int) return is_signed ? nir_i2i32(b, v) : nir_u2u32(b, v);
    return nir_f2f32(b, v);
}

static bool lower_air_tex_to_nak(nir_builder *b, nir_instr *instr, void *) {
    if (instr->type != nir_instr_type_tex) return false;
    nir_tex_instr *tex = nir_instr_as_tex(instr);
    b->cursor = nir_before_instr(instr);

    const bool uses_sampler = (tex->op != nir_texop_txf &&
                               tex->op != nir_texop_txf_ms &&
                               tex->op != nir_texop_txs &&
                               tex->op != nir_texop_texture_samples);

    nir_def *tex_h = nullptr;
    nir_def *samp_h = nullptr;
    nir_def *tex_off = nullptr;
    nir_def *smp_off = nullptr;
    bool has_lod_src = false;

    for (unsigned i = 0; i < tex->num_srcs; ++i) {
        switch (tex->src[i].src_type) {
            case nir_tex_src_texture_handle:
                tex_h = tex->src[i].src.ssa;
                break;
            case nir_tex_src_sampler_handle:
                samp_h = tex->src[i].src.ssa;
                break;
            case nir_tex_src_texture_offset:
                tex_off = tex->src[i].src.ssa;
                break;
            case nir_tex_src_sampler_offset:
                smp_off = tex->src[i].src.ssa;
                break;
            case nir_tex_src_lod:
                has_lod_src = true;
                break;
            default:
                break;
        }
    }

    if (!tex_h) {
        nir_def *slot = nir_imm_int(b, static_cast<int>(tex->texture_index));
        if (tex_off) slot = nir_iadd(b, slot, widen_tex_src_to_32(b, tex_off, true, false));
        tex_h = load_cb0_tic_handle(b, slot);
    } else if (tex_h->bit_size != 32) {
        tex_h = nir_u2u32(b, tex_h);
    }

    if (uses_sampler) {
        if (!samp_h) {
            nir_def *smp_slot = nir_imm_int(b, static_cast<int>(tex->sampler_index));
            if (smp_off) smp_slot = nir_iadd(b, smp_slot, widen_tex_src_to_32(b, smp_off, true, false));
            samp_h = load_cb0_tsc_handle(b, smp_slot);
        } else {
            samp_h = widen_tex_src_to_32(b, samp_h, true, false);
            nir_def *need_shift = nir_iand(b, nir_ine_imm(b, samp_h, 0), nir_ult_imm(b, samp_h, 4096));
            samp_h = nir_bcsel(b, need_shift, nir_ishl_imm(b, samp_h, 20), samp_h);
        }
    }

    nir_def *combined_h = (uses_sampler && samp_h)
        ? nir_ior(b, nir_iand_imm(b, tex_h, 0x000FFFFF),
                     nir_iand_imm(b, samp_h, 0xFFF00000))
        : nir_iand_imm(b, tex_h, 0x000FFFFF);

    const bool is_1d = (tex->sampler_dim == GLSL_SAMPLER_DIM_1D);
    const enum glsl_sampler_dim new_dim = is_1d ? GLSL_SAMPLER_DIM_2D : tex->sampler_dim;
    const uint8_t new_coord_comps = is_1d ? static_cast<uint8_t>(tex->is_array ? 3 : 2)
                                          : tex->coord_components;
    const unsigned spatial_comps = (tex->is_array && new_coord_comps > 1)
                                       ? static_cast<unsigned>(new_coord_comps - 1u)
                                       : std::max<unsigned>(1u, new_coord_comps);
    const bool is_int_coord = (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms);
    const bool need_txs_lod = (tex->op == nir_texop_txs &&
                               !has_lod_src &&
                               new_dim != GLSL_SAMPLER_DIM_BUF &&
                               new_dim != GLSL_SAMPLER_DIM_MS);
    const bool allow_min_lod = (!has_lod_src &&
                                (tex->op == nir_texop_tex ||
                                 tex->op == nir_texop_txb));

    std::vector<nir_tex_src> srcs;
    srcs.reserve(tex->num_srcs + 2u);
    srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle, combined_h));

    for (unsigned i = 0; i < tex->num_srcs; ++i) {
        const nir_tex_src_type st = tex->src[i].src_type;
        nir_def *v = tex->src[i].src.ssa;
        switch (st) {
            case nir_tex_src_texture_handle:
            case nir_tex_src_sampler_handle:
            case nir_tex_src_texture_offset:
            case nir_tex_src_sampler_offset:
                break;
            case nir_tex_src_coord: {
                v = widen_tex_src_to_32(b, v, is_int_coord, false);
                if (is_1d) {
                    nir_def *pad = is_int_coord ? nir_imm_int(b, 0) : nir_imm_float(b, 0.5f);
                    if (tex->is_array && v->num_components >= 2) {
                        v = nir_vec3(b, nir_channel(b, v, 0), pad, nir_channel(b, v, 1));
                    } else {
                        v = nir_vec2(b, nir_channel(b, v, 0), pad);
                    }
                }
                if (new_coord_comps > 0) {
                    if (v->num_components > new_coord_comps) {
                        v = nir_trim_vector(b, v, new_coord_comps);
                    } else if (v->num_components < new_coord_comps) {
                        v = nir_pad_vector_imm_int(b, v, 0, new_coord_comps);
                    }
                }
                srcs.push_back(nir_tex_src_for_ssa(st, v));
                break;
            }
            case nir_tex_src_ms_index:
                srcs.push_back(nir_tex_src_for_ssa(st, widen_tex_src_to_32(b, v, true, false)));
                break;
            case nir_tex_src_lod:
                srcs.push_back(nir_tex_src_for_ssa(
                    st, widen_tex_src_to_32(b, v, (tex->op == nir_texop_txf || tex->op == nir_texop_txs), false)));
                break;
            case nir_tex_src_offset: {
                v = widen_tex_src_to_32(b, v, true, true);
                if (is_1d && v->num_components == 1) {
                    v = nir_vec2(b, nir_channel(b, v, 0), nir_imm_int(b, 0));
                }
                srcs.push_back(nir_tex_src_for_ssa(st, v));
                break;
            }
            case nir_tex_src_ddx:
            case nir_tex_src_ddy: {
                v = widen_tex_src_to_32(b, v, false, false);
                if (is_1d && v->num_components == 1) {
                    v = nir_vec2(b, nir_channel(b, v, 0), nir_imm_float(b, 0.0f));
                }
                if (v->num_components > spatial_comps) {
                    v = nir_trim_vector(b, v, spatial_comps);
                } else if (v->num_components < spatial_comps) {
                    v = nir_pad_vector_imm_int(b, v, 0, spatial_comps);
                }
                srcs.push_back(nir_tex_src_for_ssa(st, v));
                break;
            }
            case nir_tex_src_min_lod:
                if (allow_min_lod) {
                    srcs.push_back(nir_tex_src_for_ssa(st, widen_tex_src_to_32(b, v, false, false)));
                }
                break;
            case nir_tex_src_bias:
            case nir_tex_src_comparator:
                srcs.push_back(nir_tex_src_for_ssa(st, widen_tex_src_to_32(b, v, false, false)));
                break;
            default:
                srcs.push_back(nir_tex_src_for_ssa(st, v));
                break;
        }
    }

    if (need_txs_lod) {
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0)));
    }

    nir_tex_instr *ntex = nir_tex_instr_create(b->shader, static_cast<unsigned>(srcs.size()));
    ntex->op = tex->op;
    ntex->sampler_dim = new_dim;
    ntex->is_array = tex->is_array;
    ntex->is_shadow = tex->is_shadow;
    ntex->is_new_style_shadow = tex->is_new_style_shadow;
    ntex->is_sparse = (tex->op == nir_texop_txs ||
                       tex->op == nir_texop_query_levels ||
                       tex->op == nir_texop_texture_samples)
                          ? false
                          : tex->is_sparse;
    ntex->component = tex->component;
    ntex->texture_non_uniform = tex->texture_non_uniform;
    ntex->sampler_non_uniform = tex->sampler_non_uniform;
    ntex->texture_index = 0;
    ntex->sampler_index = 0;
    ntex->coord_components = new_coord_comps;

    const nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);
    if (base == nir_type_int) ntex->dest_type = nir_type_int32;
    else if (base == nir_type_uint) ntex->dest_type = nir_type_uint32;
    else ntex->dest_type = nir_type_float32;

    for (size_t i = 0; i < srcs.size(); ++i) ntex->src[i] = srcs[i];

    const unsigned dcomps = nir_tex_instr_dest_size(ntex);
    nir_def_init(&ntex->instr, &ntex->def, dcomps, 32);
    nir_builder_instr_insert(b, &ntex->instr);

    nir_def *res = &ntex->def;
    if (tex->op == nir_texop_txs && is_1d) {
        res = tex->is_array
            ? nir_vec2(b, nir_channel(b, res, 0), nir_channel(b, res, 2))
            : nir_channel(b, res, 0);
    }
    if (res->num_components > tex->def.num_components) {
        res = nir_trim_vector(b, res, tex->def.num_components);
    } else if (res->num_components < tex->def.num_components) {
        res = nir_pad_vector_imm_int(b, res, 0, tex->def.num_components);
    }
    if (tex->def.bit_size != 32) {
        if (base == nir_type_int) res = nir_i2iN(b, res, tex->def.bit_size);
        else if (base == nir_type_uint) res = nir_u2uN(b, res, tex->def.bit_size);
        else res = nir_f2fN(b, res, tex->def.bit_size);
    }
    nir_def_rewrite_uses(&tex->def, res);
    nir_instr_remove(instr);
    return true;
}

bool lower_air_descriptors_to_nak(nir_shader *nir, const nm::air::LoweredReflectionMeta *refl_meta) {
    (void)refl_meta;
    bool a = nir_shader_intrinsics_pass(
        nir, lower_air_desc_intr, nir_metadata_none, nullptr);
    bool b = nir_shader_instructions_pass(
        nir, lower_air_tex_to_nak, nir_metadata_none, nullptr);
    return a || b;
}

uint64_t nak_known_zero_bits(nir_def *d, int depth = 0) {
    if (!d || (d->bit_size != 32u && d->bit_size != 64u) || d->num_components != 1u || depth > 8) {
        return 0u;
    }
    const uint64_t mask = (d->bit_size == 64u) ? ~uint64_t{0} : uint64_t{0xFFFFFFFFu};
    nir_instr *ins = nir_def_instr(d);
    if (!ins) return 0u;
    if (ins->type == nir_instr_type_load_const) {
        const nir_load_const_instr *lc = nir_instr_as_load_const(ins);
        const uint64_t v = (d->bit_size == 64u) ? lc->value[0].u64 : uint64_t{lc->value[0].u32};
        return (~v) & mask;
    }
    if (ins->type != nir_instr_type_alu) return 0u;
    const nir_alu_instr *alu = nir_instr_as_alu(ins);
    switch (alu->op) {
        case nir_op_mov:
            return nak_known_zero_bits(alu->src[0].src.ssa, depth + 1) & mask;
        case nir_op_u2u64:
            return (uint64_t{0xFFFFFFFF00000000ull} |
                    nak_known_zero_bits(alu->src[0].src.ssa, depth + 1)) & mask;
        case nir_op_ishl: {
            if (!nir_src_is_const(alu->src[1].src)) return 0u;
            const unsigned sh = static_cast<unsigned>(nir_src_as_uint(alu->src[1].src)) & (d->bit_size - 1u);
            if (sh == 0u) return nak_known_zero_bits(alu->src[0].src.ssa, depth + 1) & mask;
            const uint64_t low = (uint64_t{1} << sh) - 1u;
            return (low | (nak_known_zero_bits(alu->src[0].src.ssa, depth + 1) << sh)) & mask;
        }
        case nir_op_ushr: {
            if (!nir_src_is_const(alu->src[1].src)) return 0u;
            const unsigned sh = static_cast<unsigned>(nir_src_as_uint(alu->src[1].src)) & (d->bit_size - 1u);
            const uint64_t high = (sh == 0u) ? 0u : ((mask << (d->bit_size - sh)) & mask);
            return (high | (nak_known_zero_bits(alu->src[0].src.ssa, depth + 1) >> sh)) & mask;
        }
        case nir_op_iand:
            return (nak_known_zero_bits(alu->src[0].src.ssa, depth + 1) |
                    nak_known_zero_bits(alu->src[1].src.ssa, depth + 1)) & mask;
        case nir_op_ior:
            return (nak_known_zero_bits(alu->src[0].src.ssa, depth + 1) &
                    nak_known_zero_bits(alu->src[1].src.ssa, depth + 1)) & mask;
        default:
            return 0u;
    }
}

bool rewrite_nak_disjoint_ior_to_iadd(nir_shader *nir) {
    bool progress = false;
    nir_foreach_function_impl(impl, nir) {
        bool impl_prog = false;
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if ((alu->op == nir_op_u2u64 || alu->op == nir_op_i2i64) &&
                    alu->def.num_components == 1u) {
                    nir_def *in32 = alu->src[0].src.ssa;
                    if (in32 && in32->bit_size == 32u && in32->num_components == 1u &&
                        nir_def_instr(in32)->type == nir_instr_type_alu) {
                        nir_alu_instr *ialu = nir_instr_as_alu(nir_def_instr(in32));
                        if (ialu->op == nir_op_iadd && ialu->no_unsigned_wrap) {
                            for (int s = 0; s < 2; ++s) {
                                if (nir_src_is_const(ialu->src[s].src)) {
                                    const uint32_t k = static_cast<uint32_t>(nir_src_as_uint(ialu->src[s].src));
                                    if (k > 0u && (alu->op == nir_op_u2u64 || (k & 0x80000000u) == 0u)) {
                                        nir_def *dyn = ialu->src[1 - s].src.ssa;
                                        if (alu->op == nir_op_i2i64 && (nak_known_zero_bits(dyn) & k) != k) {
                                            break;
                                        }
                                        nir_builder b = nir_builder_at(nir_before_instr(instr));
                                        nir_def *ext = (alu->op == nir_op_i2i64)
                                                           ? nir_i2i64(&b, dyn)
                                                           : nir_u2u64(&b, dyn);
                                        nir_def *rep = nir_iadd_imm(&b, ext, static_cast<int64_t>(k));
                                        nir_def_rewrite_uses(&alu->def, rep);
                                        nir_instr_remove(instr);
                                        impl_prog = true;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    continue;
                }
                if (alu->op != nir_op_ior ||
                    (alu->def.bit_size != 32u && alu->def.bit_size != 64u) ||
                    alu->def.num_components != 1u) {
                    continue;
                }
                for (int s = 0; s < 2; ++s) {
                    if (!nir_src_is_const(alu->src[s].src)) continue;
                    const uint64_t k = nir_src_as_uint(alu->src[s].src);
                    if (k == 0u) break;
                    nir_def *dyn = alu->src[1 - s].src.ssa;
                    if ((nak_known_zero_bits(dyn) & k) != k) break;
                    nir_builder b = nir_builder_at(nir_before_instr(instr));
                    nir_def *rep = nir_iadd_imm(&b, dyn, static_cast<int64_t>(k));
                    if (nir_def_instr(rep)->type == nir_instr_type_alu) {
                        nir_instr_as_alu(nir_def_instr(rep))->no_unsigned_wrap = true;
                    }
                    nir_def_rewrite_uses(&alu->def, rep);
                    nir_instr_remove(instr);
                    impl_prog = true;
                    break;
                }
            }
        }
        if (impl_prog) {
            nir_progress(true, impl, nir_metadata_control_flow);
            progress = true;
        }
    }
    return progress;
}

bool nak_pre_desc_vectorize_cb(unsigned align_mul,
                               unsigned align_offset,
                               unsigned bit_size,
                               unsigned num_components,
                               int64_t hole_size,
                               nir_intrinsic_instr *low,
                               nir_intrinsic_instr *high,
                               void * /*cb_data*/) {
    (void)high;
    if (hole_size > 0) return false;
    if (num_components > 4u && !util_is_power_of_two_nonzero(num_components)) {
        return false;
    }
    // Keep slot-31 CB0 internal imageblock metadata UBO loads separate.
    if (low->intrinsic == nir_intrinsic_load_ubo &&
        nir_src_is_const(low->src[0]) && nir_src_as_uint(low->src[0]) == 31u) {
        return false;
    }
    const unsigned byte_size = num_components * (bit_size / 8u);
    const unsigned combined_align = nir_combined_align(align_mul, align_offset);
    return byte_size <= combined_align && byte_size <= 16u;
}

bool lower_nak_mediump_io_intr(nir_builder *b, nir_intrinsic_instr *intr, void *) {
    if (intr->intrinsic == nir_intrinsic_store_output) {
        bool changed = false;
        b->cursor = nir_before_instr(&intr->instr);
        if (intr->src[1].ssa->bit_size < 32u) {
            nir_src_rewrite(&intr->src[1], nir_u2u32(b, intr->src[1].ssa));
            changed = true;
        }
        nir_def *val = intr->src[0].ssa;
        if (val->bit_size >= 32u) return changed;
        const nir_alu_type base = nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));
        nir_def *wide = nullptr;
        nir_alu_type wide_ty = nir_type_float32;
        if (val->bit_size == 1u) {
            wide = nir_b2i32(b, val);
            wide_ty = nir_type_uint32;
        } else if (base == nir_type_int) {
            wide = nir_i2i32(b, val);
            wide_ty = nir_type_int32;
        } else if (base == nir_type_uint) {
            wide = nir_u2u32(b, val);
            wide_ty = nir_type_uint32;
        } else {
            wide = nir_f2f32(b, val);
            wide_ty = nir_type_float32;
        }
        nir_src_rewrite(&intr->src[0], wide);
        nir_intrinsic_set_src_type(intr, wide_ty);
        return true;
    }

    if (intr->intrinsic == nir_intrinsic_load_barycentric_at_offset ||
        intr->intrinsic == nir_intrinsic_load_barycentric_coord_at_offset) {
        if (intr->src[0].ssa->bit_size >= 32u) return false;
        b->cursor = nir_before_instr(&intr->instr);
        nir_src_rewrite(&intr->src[0], nir_f2f32(b, intr->src[0].ssa));
        return true;
    }

    if (intr->intrinsic == nir_intrinsic_load_barycentric_at_sample ||
        intr->intrinsic == nir_intrinsic_load_barycentric_coord_at_sample ||
        intr->intrinsic == nir_intrinsic_load_sample_pos_from_id) {
        if (intr->src[0].ssa->bit_size >= 32u) return false;
        b->cursor = nir_before_instr(&intr->instr);
        nir_src_rewrite(&intr->src[0], nir_u2u32(b, intr->src[0].ssa));
        return true;
    }

    if (intr->intrinsic == nir_intrinsic_load_frag_coord ||
        intr->intrinsic == nir_intrinsic_load_point_coord ||
        intr->intrinsic == nir_intrinsic_load_sample_pos) {
        if (intr->def.bit_size >= 32u) return false;
        b->cursor = nir_before_instr(&intr->instr);
        const unsigned orig_bs = intr->def.bit_size;
        nir_def *raw32 =
            (intr->intrinsic == nir_intrinsic_load_frag_coord) ? nir_load_frag_coord(b)
            : (intr->intrinsic == nir_intrinsic_load_point_coord) ? nir_load_point_coord(b)
                                                                  : nir_load_sample_pos(b);
        raw32 = nir_trim_vector(b, raw32, intr->def.num_components);
        nir_def_rewrite_uses(&intr->def, nir_f2fN(b, raw32, orig_bs));
        nir_instr_remove(&intr->instr);
        return true;
    }

    if (intr->intrinsic == nir_intrinsic_load_front_face) {
        // NAK natively lowers 1-bit and 32-bit load_front_face; normalize 8/16-bit integer forms.
        if (intr->def.bit_size == 1u || intr->def.bit_size >= 32u) return false;
        b->cursor = nir_before_instr(&intr->instr);
        const unsigned orig_bs = intr->def.bit_size;
        nir_def *ff = nir_b2iN(b, nir_load_front_face(b, 1), orig_bs);
        nir_def_rewrite_uses(&intr->def, ff);
        nir_instr_remove(&intr->instr);
        return true;
    }

    if (intr->intrinsic == nir_intrinsic_load_interpolated_input ||
        intr->intrinsic == nir_intrinsic_load_input) {
        const unsigned off_idx = (intr->intrinsic == nir_intrinsic_load_interpolated_input) ? 1u : 0u;
        if (intr->def.bit_size >= 32u) {
            if (intr->src[off_idx].ssa->bit_size < 32u) {
                b->cursor = nir_before_instr(&intr->instr);
                nir_src_rewrite(&intr->src[off_idx], nir_u2u32(b, intr->src[off_idx].ssa));
                return true;
            }
            return false;
        }
        b->cursor = nir_before_instr(&intr->instr);
        const unsigned orig_bs = intr->def.bit_size;
        const unsigned nc = intr->def.num_components;
        const nir_alu_type base = nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr));
        const nir_alu_type wide_ty =
            (base == nir_type_int)
                ? nir_type_int32
                : ((base == nir_type_uint) ? nir_type_uint32 : nir_type_float32);
        nir_def *off32 = (intr->src[off_idx].ssa->bit_size < 32u)
                             ? nir_u2u32(b, intr->src[off_idx].ssa)
                             : intr->src[off_idx].ssa;
        nir_def *raw32 = nullptr;
        if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
            struct _nir_load_interpolated_input_indices idx{};
            idx.base = nir_intrinsic_base(intr);
            idx.component = nir_intrinsic_component(intr);
            idx.dest_type = wide_ty;
            idx.io_semantics = nir_intrinsic_io_semantics(intr);
            raw32 = _nir_build_load_interpolated_input(
                b, nc, 32, intr->src[0].ssa, off32, idx);
        } else {
            struct _nir_load_input_indices idx{};
            idx.base = nir_intrinsic_base(intr);
            idx.range = nir_intrinsic_range(intr);
            idx.component = nir_intrinsic_component(intr);
            idx.dest_type = wide_ty;
            idx.io_semantics = nir_intrinsic_io_semantics(intr);
            raw32 = _nir_build_load_input(b, nc, 32, off32, idx);
        }
        nir_def *conv = nullptr;
        if (orig_bs == 1u) conv = nir_ine_imm(b, raw32, 0);
        else if (base == nir_type_int) conv = nir_i2iN(b, raw32, orig_bs);
        else if (base == nir_type_uint) conv = nir_u2uN(b, raw32, orig_bs);
        else conv = nir_f2fN(b, raw32, orig_bs);
        nir_def_rewrite_uses(&intr->def, conv);
        nir_instr_remove(&intr->instr);
        return true;
    }

    return false;
}

bool lower_nak_mediump_io(nir_shader *nir) {
    return nir_shader_intrinsics_pass(
        nir, lower_nak_mediump_io_intr, nir_metadata_none, nullptr);
}

static constexpr uint32_t kNakCmatTypeM16N8K8Float = 3u;
static constexpr uint32_t kNakCmatTypeM16N8K16Float = 4u;

static bool extract_scalar_source(nir_def *vec, unsigned comp, nir_def *&out_def, unsigned &out_comp) {
    for (int depth = 0; depth < 4 && vec; ++depth) {
        nir_instr *pinstr = nir_def_instr(vec);
        if (pinstr->type != nir_instr_type_alu) break;
        nir_alu_instr *alu = nir_instr_as_alu(pinstr);
        if (alu->op == nir_op_mov) {
            if (comp >= alu->def.num_components) return false;
            comp = alu->src[0].swizzle[comp];
            vec = alu->src[0].src.ssa;
            continue;
        }
        if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4 ||
            alu->op == nir_op_vec8 || alu->op == nir_op_vec16) {
            if (comp >= nir_op_infos[alu->op].num_inputs) return false;
            unsigned next_c = alu->src[comp].swizzle[0];
            vec = alu->src[comp].src.ssa;
            comp = next_c;
            continue;
        }
        break;
    }
    if (!vec || comp >= vec->num_components) return false;
    out_def = vec;
    out_comp = comp;
    return true;
}

static nir_def *canonical_vec2_def(nir_def *d) {
    if (!d || d->num_components != 2u) return d;
    nir_def *d0 = nullptr, *d1 = nullptr;
    unsigned c0 = 0u, c1 = 0u;
    if (extract_scalar_source(d, 0u, d0, c0) && extract_scalar_source(d, 1u, d1, c1) &&
        d0 == d1 && d0->num_components == 2u && c0 == 0u && c1 == 1u) {
        return d0;
    }
    return d;
}

static bool def_has_single_instr_use(const nir_def *d) {
    if (!d || !list_is_singular(&d->uses)) return false;
    const nir_src *u = list_first_entry(&d->uses, nir_src, use_link);
    return !nir_src_is_if(u);
}

static bool optimize_nak_tensor_movm_cancel(nir_shader *nir) {
    bool progress = false;
    nir_foreach_function_impl(impl, nir) {
        bool impl_prog = false;
        nir_foreach_block(block, impl) {
            std::unordered_map<nir_def *, nir_def *> movm_by_src;
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *outer = nir_instr_as_intrinsic(instr);
                if (outer->intrinsic != nir_intrinsic_cmat_mov_transpose_nv) continue;
                nir_def *in = canonical_vec2_def(outer->src[0].ssa);
                if (in && nir_def_instr(in)->type == nir_instr_type_intrinsic) {
                    nir_intrinsic_instr *inner = nir_instr_as_intrinsic(nir_def_instr(in));
                    if (inner->intrinsic == nir_intrinsic_cmat_mov_transpose_nv) {
                        nir_def_replace(&outer->def, inner->src[0].ssa);
                        impl_prog = true;
                        progress = true;
                        continue;
                    }
                }
                if (in) {
                    auto it = movm_by_src.find(in);
                    if (it != movm_by_src.end()) {
                        nir_def_replace(&outer->def, it->second);
                        impl_prog = true;
                        progress = true;
                        continue;
                    }
                    movm_by_src.emplace(in, &outer->def);
                }
            }
        }
        nir_progress(impl_prog, impl, nir_metadata_control_flow);
    }
    return progress;
}

static bool optimize_nak_tensor_m_fuse(nir_shader *nir) {
    bool progress = false;
    nir_foreach_function_impl(impl, nir) {
        bool impl_prog = false;
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block(block, impl) {
            std::unordered_map<const nir_instr *, uint32_t> ord;
            std::vector<nir_intrinsic_instr *> cands;
            uint32_t idx = 0u;
            nir_foreach_instr(instr, block) {
                ord[instr] = idx++;
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_cmat_muladd_nv) continue;
                if (intr->def.num_components != 4u) continue;
                if ((nir_intrinsic_flags(intr) & 0x7u) != kNakCmatTypeM16N8K8Float) continue;
                if ((nir_def_components_read(&intr->def) & 0xCu) != 0u) continue;
                cands.push_back(intr);
            }
            if (cands.size() < 2u) continue;

            std::vector<bool> merged(cands.size(), false);
            auto def_dominates_ord = [&](nir_def *d, uint32_t target_ord) -> bool {
                if (!d) return false;
                nir_instr *di = nir_def_instr(d);
                if (di->block != block) return true;
                auto it = ord.find(di);
                return it != ord.end() && it->second < target_ord;
            };

            for (size_t i = 0u; i < cands.size(); ++i) {
                if (merged[i]) continue;
                nir_intrinsic_instr *h0 = cands[i];
                const uint32_t h0_ord = ord[&h0->instr];
                const uint32_t h0_flags = nir_intrinsic_flags(h0);
                const unsigned h0_bs = h0->def.bit_size;
                nir_def *b0_canon = canonical_vec2_def(h0->src[1].ssa);

                nir_def *a0x = nullptr, *a0y = nullptr, *c0x = nullptr, *c0y = nullptr;
                unsigned a0xc = 0u, a0yc = 0u, c0xc = 0u, c0yc = 0u;
                if (!extract_scalar_source(h0->src[0].ssa, 0u, a0x, a0xc) ||
                    !extract_scalar_source(h0->src[0].ssa, 1u, a0y, a0yc) ||
                    !extract_scalar_source(h0->src[2].ssa, 0u, c0x, c0xc) ||
                    !extract_scalar_source(h0->src[2].ssa, 1u, c0y, c0yc)) {
                    continue;
                }

                for (size_t j = i + 1u; j < cands.size(); ++j) {
                    if (merged[j]) continue;
                    nir_intrinsic_instr *h1 = cands[j];
                    if (nir_intrinsic_flags(h1) != h0_flags || h1->def.bit_size != h0_bs) continue;
                    if (canonical_vec2_def(h1->src[1].ssa) != b0_canon) continue;

                    nir_def *a1x = nullptr, *a1y = nullptr, *c1x = nullptr, *c1y = nullptr;
                    unsigned a1xc = 0u, a1yc = 0u, c1xc = 0u, c1yc = 0u;
                    if (!extract_scalar_source(h1->src[0].ssa, 0u, a1x, a1xc) ||
                        !extract_scalar_source(h1->src[0].ssa, 1u, a1y, a1yc) ||
                        !extract_scalar_source(h1->src[2].ssa, 0u, c1x, c1xc) ||
                        !extract_scalar_source(h1->src[2].ssa, 1u, c1y, c1yc)) {
                        continue;
                    }
                    // Reject direct self/chain dependency (h1 consumes h0) — K-fusion handles chains.
                    if (c1x == &h0->def || c1y == &h0->def || a1x == &h0->def || a1y == &h0->def) {
                        continue;
                    }

                    const uint32_t h1_ord = ord[&h1->instr];
                    const bool can_place_at_h0 =
                        def_dominates_ord(a1x, h0_ord) && def_dominates_ord(a1y, h0_ord) &&
                        def_dominates_ord(c1x, h0_ord) && def_dominates_ord(c1y, h0_ord);

                    bool can_place_at_h1 = false;
                    if (!can_place_at_h0) {
                        can_place_at_h1 = true;
                        nir_foreach_use_including_if(u, &h0->def) {
                            if (nir_src_is_if(u)) {
                                can_place_at_h1 = false;
                                break;
                            }
                            const nir_instr *ui = nir_src_use_instr(u);
                            if (ui->block == block) {
                                auto it = ord.find(ui);
                                if (it == ord.end() || it->second <= h1_ord) {
                                    can_place_at_h1 = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (!can_place_at_h0 && !can_place_at_h1) continue;

                    nir_instr *anchor = can_place_at_h0 ? &h0->instr : &h1->instr;
                    b.cursor = nir_before_instr(anchor);
                    nir_def *a_pack = nir_vec4(&b,
                        nir_channel(&b, a0x, a0xc), nir_channel(&b, a0y, a0yc),
                        nir_channel(&b, a1x, a1xc), nir_channel(&b, a1y, a1yc));
                    nir_def *c_pack = nir_vec4(&b,
                        nir_channel(&b, c0x, c0xc), nir_channel(&b, c0y, c0yc),
                        nir_channel(&b, c1x, c1xc), nir_channel(&b, c1y, c1yc));
                    struct _nir_cmat_muladd_nv_indices fidx{};
                    fidx.flags = h0_flags;
                    nir_def *d_pack = _nir_build_cmat_muladd_nv(&b, 4, a_pack, b0_canon, c_pack, fidx);
                    nir_def *z = nir_imm_intN_t(&b, 0, h0_bs);
                    nir_def *d0_rep = nir_vec4(&b, nir_channel(&b, d_pack, 0), nir_channel(&b, d_pack, 1), z, z);
                    nir_def *d1_rep = nir_vec4(&b, nir_channel(&b, d_pack, 2), nir_channel(&b, d_pack, 3), z, z);
                    nir_def_replace(&h0->def, d0_rep);
                    nir_def_replace(&h1->def, d1_rep);
                    merged[i] = true;
                    merged[j] = true;
                    impl_prog = true;
                    progress = true;
                    break;
                }
            }
        }
        nir_progress(impl_prog, impl, nir_metadata_control_flow);
    }
    return progress;
}

static bool optimize_nak_tensor_k_fuse(nir_shader *nir, uint8_t sm) {
    if (sm < 80u) return false;
    bool progress = false;
    nir_foreach_function_impl(impl, nir) {
        bool impl_prog = false;
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *h1 = nir_instr_as_intrinsic(instr);
                if (h1->intrinsic != nir_intrinsic_cmat_muladd_nv) continue;
                if (h1->def.num_components != 4u) continue;
                const uint32_t h1_flags = nir_intrinsic_flags(h1);
                if ((h1_flags & 0x7u) != kNakCmatTypeM16N8K8Float) continue;

                // Trace h1's accumulator src[2] back to a single M16N8K8 HMMA h0 in the same block.
                nir_def *c0d = nullptr, *c1d = nullptr, *c2d = nullptr, *c3d = nullptr;
                unsigned c0c = 0u, c1c = 0u, c2c = 0u, c3c = 0u;
                if (!extract_scalar_source(h1->src[2].ssa, 0u, c0d, c0c) ||
                    !extract_scalar_source(h1->src[2].ssa, 1u, c1d, c1c)) {
                    continue;
                }
                if (c0d != c1d || c0c != 0u || c1c != 1u) continue;
                nir_instr *h0_instr = nir_def_instr(c0d);
                if (h0_instr->type != nir_instr_type_intrinsic) continue;
                if (h0_instr->block != block) continue;
                nir_intrinsic_instr *h0 = nir_instr_as_intrinsic(h0_instr);
                if (h0->intrinsic != nir_intrinsic_cmat_muladd_nv) continue;
                if (h0->def.num_components != 4u || h0->def.bit_size != h1->def.bit_size) continue;
                if (nir_intrinsic_flags(h0) != h1_flags) continue;

                const bool h1_top_only = (nir_def_components_read(&h1->def) & 0xCu) == 0u;
                const bool h0_top_only = (nir_def_components_read(&h0->def) & 0xCu) == 0u;
                if (!h1_top_only) {
                    if (!extract_scalar_source(h1->src[2].ssa, 2u, c2d, c2c) ||
                        !extract_scalar_source(h1->src[2].ssa, 3u, c3d, c3c) ||
                        c2d != &h0->def || c3d != &h0->def || c2c != 2u || c3c != 3u) {
                        continue;
                    }
                } else if (!h0_top_only) {
                    continue;
                }

                // Ensure h0 is ONLY consumed to build h1->src[2] (no other live readers of h0).
                bool h0_private_to_h1 = true;
                nir_def *c_feed = h1->src[2].ssa;
                nir_instr *c_feed_instr = nir_def_instr(c_feed);
                nir_foreach_use_including_if(u, &h0->def) {
                    if (nir_src_is_if(u)) {
                        h0_private_to_h1 = false;
                        break;
                    }
                    nir_instr *ui = nir_src_use_instr(u);
                    if (ui == &h1->instr) continue;
                    if (ui == c_feed_instr && def_has_single_instr_use(c_feed)) continue;
                    if (ui->type == nir_instr_type_alu) {
                        nir_alu_instr *au = nir_instr_as_alu(ui);
                        if ((au->op == nir_op_mov || au->op == nir_op_vec2 || au->op == nir_op_vec4) &&
                            def_has_single_instr_use(&au->def)) {
                            nir_src *only_u = list_first_entry(&au->def.uses, nir_src, use_link);
                            if (nir_src_use_instr(only_u) == c_feed_instr &&
                                def_has_single_instr_use(c_feed)) {
                                continue;
                            }
                        }
                    }
                    h0_private_to_h1 = false;
                    break;
                }
                if (!h0_private_to_h1) continue;

                b.cursor = nir_before_instr(&h1->instr);
                nir_def *a0 = h0->src[0].ssa;
                nir_def *a1 = h1->src[0].ssa;
                nir_def *b0 = h0->src[1].ssa;
                nir_def *b1 = h1->src[1].ssa;
                nir_def *a_comps[8] = {
                    nir_channel(&b, a0, 0), nir_channel(&b, a0, 1),
                    nir_channel(&b, a0, 2), nir_channel(&b, a0, 3),
                    nir_channel(&b, a1, 0), nir_channel(&b, a1, 1),
                    nir_channel(&b, a1, 2), nir_channel(&b, a1, 3),
                };
                nir_def *a_k16 = nir_vec(&b, a_comps, 8);
                nir_def *b_k16 = nir_vec4(&b,
                    nir_channel(&b, b0, 0), nir_channel(&b, b0, 1),
                    nir_channel(&b, b1, 0), nir_channel(&b, b1, 1));
                struct _nir_cmat_muladd_nv_indices k16_idx{};
                k16_idx.flags = (h1_flags & ~0x7u) | kNakCmatTypeM16N8K16Float;
                nir_def *d_k16 = _nir_build_cmat_muladd_nv(&b, 4, a_k16, b_k16, h0->src[2].ssa, k16_idx);
                nir_def_replace(&h1->def, d_k16);
                impl_prog = true;
                progress = true;
            }
        }
        nir_progress(impl_prog, impl, nir_metadata_control_flow);
    }
    return progress;
}

static void optimize_nak_tensor_hmma(nir_shader *nir, uint8_t sm) {
    if (optimize_nak_tensor_movm_cancel(nir)) {
        NIR_PASS(_, nir, nir_opt_copy_prop);
        NIR_PASS(_, nir, nir_opt_dce);
        NIR_PASS(_, nir, nir_opt_cse);
    }
    for (int iter = 0; iter < 8; ++iter) {
        if (!optimize_nak_tensor_m_fuse(nir)) break;
        NIR_PASS(_, nir, nir_opt_copy_prop);
        NIR_PASS(_, nir, nir_opt_dce);
        NIR_PASS(_, nir, nir_opt_cse);
    }
    for (int iter = 0; iter < 4; ++iter) {
        if (!optimize_nak_tensor_k_fuse(nir, sm)) break;
        NIR_PASS(_, nir, nir_opt_copy_prop);
        NIR_PASS(_, nir, nir_opt_dce);
        NIR_PASS(_, nir, nir_opt_cse);
    }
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

bool is_metal_sandbox_cache_dir(const char *cache_dir) {
    return cache_dir && std::strstr(cache_dir, "/com.apple.metal/") != nullptr;
}

uint64_t nak_key_prefix_u64(const NmAirCacheKey &key) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(key.bytes[i]) << (i * 8);
    }
    return v;
}

std::string cache_subdir(const char *cache_dir, const NmAirCacheKey &key) {
    std::string dir(cache_dir);
    while (dir.size() > 1u && dir.back() == '/') dir.pop_back();
    if (is_metal_sandbox_cache_dir(cache_dir)) {
        return dir;
    }
    char s0[3] = {key.hex[0], key.hex[1], '\0'};
    char s1[3] = {key.hex[2], key.hex[3], '\0'};
    return dir + "/" + s0 + "/" + s1;
}

std::string cache_path(const char *cache_dir, const NmAirCacheKey &key) {
    std::string p = cache_subdir(cache_dir, key);
    if (is_metal_sandbox_cache_dir(cache_dir)) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "/functions%llu.data",
                      static_cast<unsigned long long>(nak_key_prefix_u64(key)));
        p.append(fname);
        return p;
    }
    return p + "/" + std::string(key.hex, 64) + ".nmnak";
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

    const AirFunction *entry_fn = mod.lookup_function(entry.func_val_id);
    if (!entry_fn) entry_fn = mod.find_function_by_name(entry.func_name);
    const size_t entry_bb_count = entry_fn ? entry_fn->blocks.size() : 0u;
    const nir_shader_compiler_options *nir_opts =
        (entry_bb_count >= 256u) ? &compiler->nir_opts_uber : &compiler->nir_opts_regular;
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
    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_dce);
    NIR_PASS(_, nir, nir_opt_cse);
    NIR_PASS(_, nir, rewrite_nak_disjoint_ior_to_iadd);
    for (int opt_iter = 0; opt_iter < 3; ++opt_iter) {
        bool alg_prog = false;
        NIR_PASS(alg_prog, nir, nir_opt_algebraic);
        NIR_PASS(_, nir, nir_opt_constant_folding);
        NIR_PASS(_, nir, nir_opt_copy_prop);
        NIR_PASS(_, nir, nir_opt_cse);
        NIR_PASS(_, nir, nir_opt_dce);
        if (!alg_prog) break;
    }
    {
        nir_load_store_vectorize_options vec_opts{};
        vec_opts.callback = nak_pre_desc_vectorize_cb;
        vec_opts.modes = static_cast<nir_variable_mode>(
            nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_shared | nir_var_mem_global);
        NIR_PASS(_, nir, nir_opt_load_store_vectorize, &vec_opts);
    }
    lower_air_descriptors_to_nak(nir, &built.meta);
    if (entry.stage != AirStage::Compute) {
        lower_nak_mediump_io(nir);
    }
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
    if (entry.stage == AirStage::Compute && built.meta.uses_simdgroup_matrix && lopts.use_nv_tensor_hmma) {
        // Promote small simdgroup_matrix accumulator arrays (e.g. acc[4][4] with epilogue loop index)
        // out of local memory (ld.local/st.local) into pure hardware GPRs before HMMA fusion.
        bool promoted_acc = false;
        NIR_PASS(promoted_acc, nir, nir_lower_indirect_derefs_to_if_else_trees,
                 nir_var_function_temp, 64u);
        if (promoted_acc) {
            NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
            NIR_PASS(_, nir, nir_lower_vars_to_ssa);
            NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, nullptr);
            NIR_PASS(_, nir, nir_opt_copy_prop);
            NIR_PASS(_, nir, nir_opt_dce);
            NIR_PASS(_, nir, nir_opt_cse);
            NIR_PASS(_, nir, nir_opt_algebraic);
            NIR_PASS(_, nir, nir_opt_constant_folding);
            NIR_PASS(_, nir, nir_opt_dce);
        }
        optimize_nak_tensor_hmma(nir, compiler->dev.sm);
    }
    NIR_PASS(_, nir, nir_opt_constant_folding);
    NIR_PASS(_, nir, nir_opt_dce);
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

    const uint64_t inputs_read = nir->info.inputs_read;
    const uint64_t outputs_written = nir->info.outputs_written;

    std::string nir_text;
    if (lopts.capture_nir) nir_text = nir_to_string(nir);

    struct nak_fs_key fs_key{};
    fs_key.uses_underestimate = false;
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
    ctx->nir_opts_regular = *nak_nir_options(ctx->nak);
    ctx->nir_opts_regular.max_unroll_iterations = 32u;
    ctx->nir_opts_regular.max_unroll_iterations_aggressive = 32u;
    ctx->nir_opts_uber = *nak_nir_options(ctx->nak);
    ctx->nir_opts_uber.max_unroll_iterations = 4u;
    ctx->nir_opts_uber.max_unroll_iterations_aggressive = 4u;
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
    return active_nak_revision();
}

NmAirStatus nm_nak_shader_clone(const NmNakCompiledShader *src,
                                NmNakCompiledShader *dst) {
    if (!src || !dst) return NM_AIR_ERR_INVALID_ARGUMENT;
    if (src == dst) return NM_AIR_OK;
    std::memset(dst, 0, sizeof(*dst));

    auto dup_raw = [](const void *ptr, size_t elem_size, size_t count, bool &oom) -> void * {
        if (!ptr || count == 0) return nullptr;
        void *p = std::malloc(elem_size * count);
        if (!p) {
            oom = true;
            return nullptr;
        }
        std::memcpy(p, ptr, elem_size * count);
        return p;
    };
    auto dup_cstr = [](const char *s, size_t len, bool &oom) -> char * {
        if (!s) return nullptr;
        const size_t n = (len > 0) ? len : std::strlen(s);
        char *p = static_cast<char *>(std::malloc(n + 1));
        if (!p) {
            oom = true;
            return nullptr;
        }
        if (n > 0) std::memcpy(p, s, n);
        p[n] = '\0';
        return p;
    };

    bool oom = false;
    dst->meta = src->meta;
    if (src->sass_bytes && src->sass_byte_count > 0) {
        dst->sass_bytes = static_cast<uint8_t *>(dup_raw(src->sass_bytes, 1, src->sass_byte_count, oom));
        dst->sass_byte_count = dst->sass_bytes ? src->sass_byte_count : 0;
    }
    if (src->asm_utf8) {
        dst->asm_utf8 = dup_cstr(src->asm_utf8, src->asm_bytes, oom);
        dst->asm_bytes = dst->asm_utf8 ? src->asm_bytes : 0;
    }
    if (src->nir_utf8) {
        dst->nir_utf8 = dup_cstr(src->nir_utf8, src->nir_bytes, oom);
        dst->nir_bytes = dst->nir_utf8 ? src->nir_bytes : 0;
    }
    if (src->error_detail_utf8) {
        dst->error_detail_utf8 = dup_cstr(src->error_detail_utf8, 0, oom);
    }

    dst->bindings = static_cast<NmAirBinding *>(
        dup_raw(src->bindings, sizeof(NmAirBinding), src->binding_count, oom));
    dst->binding_count = dst->bindings ? src->binding_count : 0;
    dst->inputs = static_cast<NmAirIoSlot *>(
        dup_raw(src->inputs, sizeof(NmAirIoSlot), src->input_count, oom));
    dst->input_count = dst->inputs ? src->input_count : 0;
    dst->outputs = static_cast<NmAirIoSlot *>(
        dup_raw(src->outputs, sizeof(NmAirIoSlot), src->output_count, oom));
    dst->output_count = dst->outputs ? src->output_count : 0;
    dst->func_constants = static_cast<NmAirFuncConstInfo *>(
        dup_raw(src->func_constants, sizeof(NmAirFuncConstInfo), src->func_constant_count, oom));
    dst->func_constant_count = dst->func_constants ? src->func_constant_count : 0;
    dst->inline_samplers = static_cast<NmAirInlineSamplerInfo *>(
        dup_raw(src->inline_samplers, sizeof(NmAirInlineSamplerInfo), src->inline_sampler_count, oom));
    dst->inline_sampler_count = dst->inline_samplers ? src->inline_sampler_count : 0;

    if (oom) {
        nm_nak_shader_free(dst);
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    return NM_AIR_OK;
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
    if ((req->func_constant_count > 0u && !req->func_constants) ||
        (req->linked_function_count > 0u && !req->linked_functions) ||
        (req->visible_function_table_count > 0u && !req->visible_function_tables) ||
        (req->stitched_function_count > 0u && !req->stitched_functions)) {
        out_shader->error_detail_utf8 = dup_cstr("non-zero count with NULL pointer in compile request");
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    if (req->missing_linked_function_count > 0) {
        out_shader->error_detail_utf8 = dup_cstr("missing linked function(s)");
        return NM_AIR_ERR_MISSING_LINKED_FUNCTION;
    }

    const bool verify_sha = (req->flags & NM_AIR_FLAG_VERIFY_MTLB_SHA) != 0;

    nm::air::LoweringOptions lopts;
    lopts.allow_fp16 = (getenv("NNV_DISABLE_FP16") == nullptr);
    lopts.bindless = false; /* NAK uses cb0 root descriptor table + global loads/stores */
    lopts.tier2_argbuf = true;
    lopts.native_32_lane_subgroup = true;
    lopts.allow_64bit_buf_offset = true;
    lopts.use_nv_tensor_hmma = nv_tensor_hmma_enabled_for_sm(compiler->dev.sm);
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

    auto parse_linked_target = [&](const NmAirLinkedFunction &lf,
                                   bool allow_stitch_ref,
                                   bool allow_empty_slot,
                                   nm::air::LinkedFunctionTarget &out_t,
                                   NmAirStatus &fail_st,
                                   std::string &fail_msg) -> bool {
        if (lf.func_constant_count > 0u && !lf.func_constants) {
            fail_st = NM_AIR_ERR_INVALID_ARGUMENT;
            fail_msg = "linked function has non-zero func_constant_count with NULL func_constants";
            return false;
        }
        const std::string sym = lf.symbol_name ? lf.symbol_name : "";
        std::string entry_n = strip_vis_suffix(
            (lf.entry_name && lf.entry_name[0]) ? std::string(lf.entry_name) : sym);

        out_t.func_constants.clear();
        out_t.is_empty_slot = false;
        out_t.stitched_symbol.clear();
        if (allow_empty_slot && sym.empty() && entry_n.empty() &&
            !lf.metallib_bytes && !lf.bitcode_bytes && lf.func_constant_count == 0u) {
            out_t.module.reset();
            out_t.is_empty_slot = true;
            return true;
        }
        for (uint32_t fi = 0u; fi < lf.func_constant_count && lf.func_constants; ++fi) {
            nm::air::FuncConstBinding fb;
            fb.index = lf.func_constants[fi].index;
            fb.type = lf.func_constants[fi].type;
            fb.size = lf.func_constants[fi].size;
            std::memcpy(fb.data, lf.func_constants[fi].data, sizeof(fb.data));
            out_t.func_constants[fb.index] = fb;
        }

        const uint8_t *lbc_ptr = nullptr;
        size_t lbc_size = 0;
        nm::air::MtlbArchive larc;
        std::string lerr;
        if (lf.metallib_bytes && lf.metallib_size > 0) {
            if (nm::air::parse_mtlb(lf.metallib_bytes, lf.metallib_size, false, larc, lerr)) {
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
                    fail_st = NM_AIR_ERR_MISSING_LINKED_FUNCTION;
                    fail_msg = "linked function not found in metallib: " + entry_n;
                    return false;
                }
                if (verify_sha && lfe->wrapper_ptr && lfe->wrapper_size > 0) {
                    uint8_t digest[32]{};
                    nm::air::sha256_bytes(lfe->wrapper_ptr, lfe->wrapper_size, digest);
                    if (std::memcmp(digest, lfe->sha256, 32) != 0) {
                        fail_st = NM_AIR_ERR_INVALID_MTLB;
                        fail_msg = "linked function MTLB SHA-256 mismatch for " + lfe->name;
                        return false;
                    }
                }
                lbc_ptr = lfe->bitcode_ptr;
                lbc_size = lfe->bitcode_size;
            } else {
                std::string unwrap_err;
                if (!nm::air::unwrap_bitcode(lf.metallib_bytes, lf.metallib_size, lbc_ptr, lbc_size, unwrap_err)) {
                    fail_st = NM_AIR_ERR_INVALID_MTLB;
                    fail_msg = "invalid linked function MTLB for '" + entry_n + "': " +
                               (lerr.empty() ? (unwrap_err.empty() ? "invalid MTLB container" : unwrap_err) : lerr);
                    return false;
                }
            }
        } else if (lf.bitcode_bytes && lf.bitcode_size > 0) {
            lbc_ptr = lf.bitcode_bytes;
            lbc_size = lf.bitcode_size;
        } else {
            if (allow_stitch_ref && !entry_n.empty() && lopts.stitched_functions.count(entry_n)) {
                out_t.module.reset();
                out_t.entry_name = entry_n;
                out_t.stitched_symbol = entry_n;
                return true;
            }
            fail_st = NM_AIR_ERR_INVALID_ARGUMENT;
            fail_msg = "linked function missing metallib_bytes/bitcode_bytes: " + entry_n;
            return false;
        }

        auto lmod = std::make_shared<nm::air::AirModule>();
        if (!nm::air::parse_air_bitcode(lbc_ptr, lbc_size, *lmod, lerr) ||
            !nm::air::parse_air_metadata(*lmod, lerr)) {
            fail_st = NM_AIR_ERR_INVALID_BITCODE;
            fail_msg = "failed parsing linked function AIR bitcode for '" + entry_n + "': " + lerr;
            return false;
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
        if ((!lfn || lfn->is_declaration) && entry_n.empty()) {
            for (const auto &f : lmod->functions) {
                if (!f.is_declaration && f.section != "air.static_init") {
                    lfn = &f;
                    entry_n = f.name;
                    break;
                }
            }
        }
        if (!lfn || lfn->is_declaration) {
            fail_st = NM_AIR_ERR_MISSING_LINKED_FUNCTION;
            fail_msg = "linked function definition missing: " + entry_n;
            return false;
        }
        out_t.module = std::move(lmod);
        out_t.entry_name = entry_n;
        out_t.stitched_symbol.clear();
        return true;
    };

    // Populate stitched_functions BEFORE linked_functions / visible_function_tables so they can reference stitched symbols.
    if (req->stitched_functions && req->stitched_function_count > 0u) {
        for (uint32_t si = 0u; si < req->stitched_function_count; ++si) {
            const NmAirStitchGraph &sg = req->stitched_functions[si];
            if (!sg.symbol_name || !sg.symbol_name[0] || sg.node_count == 0u || !sg.nodes ||
                sg.output_node_index >= sg.node_count ||
                (sg.function_count > 0u && !sg.functions)) {
                out_shader->error_detail_utf8 = dup_cstr("invalid NmAirStitchGraph descriptor");
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            nm::air::StitchGraphDef gd;
            gd.symbol_name = strip_vis_suffix(sg.symbol_name);
            gd.output_node_index = sg.output_node_index;
            gd.nodes.reserve(sg.node_count);
            for (uint32_t ni = 0u; ni < sg.node_count; ++ni) {
                const NmAirStitchNode &sn = sg.nodes[ni];
                if (!sn.callee_name || !sn.callee_name[0] || (sn.arg_count > 0u && !sn.args)) {
                    out_shader->error_detail_utf8 =
                        dup_cstr("invalid NmAirStitchNode in stitched function: " + gd.symbol_name);
                    return NM_AIR_ERR_INVALID_ARGUMENT;
                }
                nm::air::StitchNodeDef nd;
                nd.callee_name = strip_vis_suffix(sn.callee_name);
                nd.args.reserve(sn.arg_count);
                for (uint32_t ai = 0u; ai < sn.arg_count; ++ai) {
                    const NmAirStitchArg &sa = sn.args[ai];
                    if (sa.is_input == 0u && sa.index >= sg.node_count) {
                        out_shader->error_detail_utf8 =
                            dup_cstr("out-of-range stitch node reference in: " + gd.symbol_name);
                        return NM_AIR_ERR_INVALID_ARGUMENT;
                    }
                    nd.args.push_back(nm::air::StitchArgDef{sa.is_input != 0u, sa.index});
                }
                gd.nodes.push_back(std::move(nd));
            }
            for (uint32_t fi = 0u; fi < sg.function_count; ++fi) {
                const NmAirLinkedFunction &lf = sg.functions[fi];
                nm::air::LinkedFunctionTarget target;
                NmAirStatus fst = NM_AIR_OK;
                std::string fmsg;
                if (!parse_linked_target(lf, false, false, target, fst, fmsg)) {
                    out_shader->error_detail_utf8 = dup_cstr(fmsg);
                    return fst;
                }
                const std::string sym = strip_vis_suffix(
                    (lf.symbol_name && lf.symbol_name[0]) ? std::string(lf.symbol_name) : target.entry_name);
                gd.functions[sym] = std::move(target);
            }
            lopts.stitched_functions[gd.symbol_name] = std::move(gd);
        }
    }

    if (req->linked_functions && req->linked_function_count > 0u) {
        for (uint32_t i = 0u; i < req->linked_function_count; ++i) {
            const NmAirLinkedFunction &lf = req->linked_functions[i];
            nm::air::LinkedFunctionTarget target;
            NmAirStatus fst = NM_AIR_OK;
            std::string fmsg;
            if (!parse_linked_target(lf, true, false, target, fst, fmsg)) {
                out_shader->error_detail_utf8 = dup_cstr(fmsg);
                return fst;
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

    if (req->visible_function_tables && req->visible_function_table_count > 0u) {
        for (uint32_t ti = 0u; ti < req->visible_function_table_count; ++ti) {
            const NmAirVisibleFunctionTable &vft = req->visible_function_tables[ti];
            auto &vec = lopts.visible_function_tables[vft.location_index];
            vec.clear();
            if (vft.entry_count > 0u && !vft.entries) {
                out_shader->error_detail_utf8 =
                    dup_cstr("visible_function_table has non-zero entry_count with NULL entries");
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            if (vft.entries && vft.entry_count > 0u) {
                vec.reserve(vft.entry_count);
                for (uint32_t ei = 0u; ei < vft.entry_count; ++ei) {
                    nm::air::LinkedFunctionTarget target;
                    NmAirStatus fst = NM_AIR_OK;
                    std::string fmsg;
                    if (!parse_linked_target(vft.entries[ei], true, true, target, fst, fmsg)) {
                        out_shader->error_detail_utf8 = dup_cstr(fmsg);
                        return fst;
                    }
                    vec.push_back(std::move(target));
                }
            }
        }
    }

    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    nm::air::MtlbArchive arc;
    std::string target_fn = req->function_name ? req->function_name : "";
    std::string err;
    nm::air::AirModule mod;
    nm::air::AirEntryPointMeta synthetic_entry;
    const nm::air::AirEntryPointMeta *entry = nullptr;

    if (req->metallib_bytes && req->metallib_size > 0) {
        if (!nm::air::parse_mtlb(req->metallib_bytes, req->metallib_size, verify_sha, arc, err)) {
            out_shader->error_detail_utf8 = dup_cstr(err);
            return NM_AIR_ERR_INVALID_MTLB;
        }
        lopts.mtlb_function_count = static_cast<uint32_t>(arc.functions.size());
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
        if (verify_sha && fe->wrapper_ptr && fe->wrapper_size > 0) {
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
    } else if (!lopts.stitched_functions.empty()) {
        std::string root_sym = strip_vis_suffix(target_fn);
        if (root_sym.empty() && req->stitched_function_count == 1u) {
            root_sym = strip_vis_suffix(req->stitched_functions[0].symbol_name);
        }
        auto sit = lopts.stitched_functions.find(root_sym);
        if (sit == lopts.stitched_functions.end()) {
            out_shader->error_detail_utf8 = dup_cstr("stitched entry function not found: " + target_fn);
            return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        }
        nm::air::AirStage inferred_stage = nm::air::AirStage::Fragment;
        const nm::air::StitchGraphDef *cur_g = &sit->second;
        for (int depth = 0; depth < 16 && cur_g; ++depth) {
            const std::string &cname = cur_g->nodes[cur_g->output_node_index].callee_name;
            const nm::air::LinkedFunctionTarget *lt = nullptr;
            if (auto it = cur_g->functions.find(cname); it != cur_g->functions.end()) lt = &it->second;
            else if (auto it2 = lopts.linked_functions.find(cname); it2 != lopts.linked_functions.end()) lt = &it2->second;
            if (lt && lt->module) {
                const nm::air::AirFunction *cfn = lt->module->find_function_by_name(lt->entry_name);
                bool matched_ep = false;
                for (const auto &ep : lt->module->entries) {
                    if (ep.func_name == lt->entry_name &&
                        (ep.stage == nm::air::AirStage::Vertex ||
                         ep.stage == nm::air::AirStage::Fragment ||
                         ep.stage == nm::air::AirStage::Compute)) {
                        inferred_stage = ep.stage;
                        matched_ep = true;
                        break;
                    }
                }
                if (!matched_ep && cfn && cfn->func_type_id < lt->module->types.size()) {
                    const uint32_t ret_tid = lt->module->types[cfn->func_type_id].elem_type;
                    if (ret_tid < lt->module->types.size() &&
                        lt->module->types[ret_tid].kind == nm::air::TypeKind::Void) {
                        inferred_stage = nm::air::AirStage::Compute;
                    } else {
                        inferred_stage = nm::air::AirStage::Fragment;
                    }
                }
                break;
            }
            if (lt && !lt->stitched_symbol.empty()) {
                auto git = lopts.stitched_functions.find(lt->stitched_symbol);
                cur_g = (git != lopts.stitched_functions.end()) ? &git->second : nullptr;
                continue;
            }
            if (auto git = lopts.stitched_functions.find(cname); git != lopts.stitched_functions.end()) {
                cur_g = &git->second;
                continue;
            }
            break;
        }
        lopts.standalone_stitch_symbol = root_sym;
        synthetic_entry.stage = inferred_stage;
        synthetic_entry.func_name = sit->second.symbol_name;
        entry = &synthetic_entry;
    } else {
        out_shader->error_detail_utf8 =
            dup_cstr("neither metallib_bytes, bitcode_bytes, nor stitched_functions provided");
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    if (!entry) {
        if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err) ||
            !nm::air::parse_air_metadata(mod, err)) {
            out_shader->error_detail_utf8 = dup_cstr(err);
            return NM_AIR_ERR_INVALID_BITCODE;
        }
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
    if ((req->func_constant_count > 0u && !req->func_constants) ||
        (req->linked_function_count > 0u && !req->linked_functions) ||
        (req->visible_function_table_count > 0u && !req->visible_function_tables) ||
        (req->stitched_function_count > 0u && !req->stitched_functions)) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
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
    std::string target_fn = req->function_name ? req->function_name : "";
    uint8_t payload_sha[32]{};
    if (req->metallib_bytes && req->metallib_size > 0) {
        nm::air::MtlbArchive primary_arc;
        std::string err;
        if (nm::air::parse_mtlb(req->metallib_bytes, req->metallib_size, false, primary_arc, err)) {
            const nm::air::MtlbFunctionEntry *fe = nullptr;
            if (!target_fn.empty()) {
                fe = primary_arc.find_function(target_fn);
            } else if (primary_arc.functions.size() == 1u) {
                fe = &primary_arc.functions[0];
                target_fn = fe->name;
            }
            if (!fe) return NM_AIR_ERR_FUNCTION_NOT_FOUND;
            put_lstr(buf, target_fn);
            put_u32(buf, 1u);
            if (mtlb_entry_fast_hash(*fe, payload_sha)) {
                put_u64(buf, fe->bitcode_size);
            } else {
                put_u64(buf, req->metallib_size);
                nm::air::sha256_bytes(req->metallib_bytes, req->metallib_size, payload_sha);
            }
        } else {
            put_lstr(buf, target_fn);
            put_u32(buf, 1u);
            put_u64(buf, req->metallib_size);
            nm::air::sha256_bytes(req->metallib_bytes, req->metallib_size, payload_sha);
        }
    } else if (req->bitcode_bytes && req->bitcode_size > 0) {
        put_lstr(buf, target_fn);
        put_u32(buf, 2u);
        put_u64(buf, req->bitcode_size);
        nm::air::sha256_bytes(req->bitcode_bytes, req->bitcode_size, payload_sha);
    } else if (req->stitched_functions && req->stitched_function_count > 0u) {
        std::string root_sym = strip_vis_suffix(target_fn);
        if (root_sym.empty() && req->stitched_function_count == 1u) {
            if (!req->stitched_functions[0].symbol_name || !req->stitched_functions[0].symbol_name[0]) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            root_sym = strip_vis_suffix(req->stitched_functions[0].symbol_name);
        }
        bool found = false;
        for (uint32_t si = 0u; si < req->stitched_function_count; ++si) {
            if (req->stitched_functions[si].symbol_name &&
                strip_vis_suffix(req->stitched_functions[si].symbol_name) == root_sym) {
                found = true;
                break;
            }
        }
        if (!found) return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        put_lstr(buf, target_fn);
        put_u32(buf, 3u);
        put_lstr(buf, root_sym);
        static constexpr char kStitchTag[] = "NM-NAK-STITCHED-ENTRY-V1";
        nm::air::sha256_bytes(reinterpret_cast<const uint8_t *>(kStitchTag), sizeof(kStitchTag) - 1u, payload_sha);
    } else {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    put_bytes(buf, payload_sha, 32);

    if (!put_canon_fcs(buf, req->func_constants, req->func_constant_count)) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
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
    for (uint32_t i = 0u; i < req->linked_function_count; ++i) {
        if (!put_linked_func_key(buf, req->linked_functions[i])) {
            return NM_AIR_ERR_INVALID_ARGUMENT;
        }
    }

    std::vector<uint32_t> vft_order;
    if (req->visible_function_tables && req->visible_function_table_count > 0u) {
        vft_order.resize(req->visible_function_table_count);
        for (uint32_t ti = 0u; ti < req->visible_function_table_count; ++ti) {
            if (req->visible_function_tables[ti].entry_count > 0u && !req->visible_function_tables[ti].entries) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            vft_order[ti] = ti;
        }
        std::sort(vft_order.begin(), vft_order.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t la = req->visible_function_tables[a].location_index;
            const uint32_t lb = req->visible_function_tables[b].location_index;
            return (la != lb) ? (la < lb) : (a < b);
        });
    }
    put_u32(buf, static_cast<uint32_t>(vft_order.size()));
    for (uint32_t ti : vft_order) {
        const NmAirVisibleFunctionTable &vft = req->visible_function_tables[ti];
        put_u32(buf, vft.location_index);
        put_u32(buf, vft.entry_count);
        for (uint32_t ei = 0u; ei < vft.entry_count; ++ei) {
            if (!put_linked_func_key(buf, vft.entries[ei])) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
        }
    }

    std::vector<std::pair<std::string, uint32_t>> sg_canon;
    if (req->stitched_functions && req->stitched_function_count > 0u) {
        std::unordered_map<std::string, uint32_t> last_by_sym;
        for (uint32_t si = 0u; si < req->stitched_function_count; ++si) {
            const NmAirStitchGraph &sg = req->stitched_functions[si];
            if (!sg.symbol_name || !sg.symbol_name[0] || sg.node_count == 0u || !sg.nodes ||
                sg.output_node_index >= sg.node_count || (sg.function_count > 0u && !sg.functions)) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            last_by_sym[strip_vis_suffix(sg.symbol_name)] = si;
        }
        sg_canon.reserve(last_by_sym.size());
        for (const auto &kv : last_by_sym) {
            sg_canon.push_back(kv);
        }
        std::sort(sg_canon.begin(), sg_canon.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
    }
    put_u32(buf, static_cast<uint32_t>(sg_canon.size()));
    for (const auto &entry_sg : sg_canon) {
        const NmAirStitchGraph &sg = req->stitched_functions[entry_sg.second];
        put_lstr(buf, entry_sg.first);
        put_u32(buf, sg.output_node_index);
        put_u32(buf, sg.node_count);
        for (uint32_t ni = 0u; ni < sg.node_count; ++ni) {
            const NmAirStitchNode &sn = sg.nodes[ni];
            if (!sn.callee_name || !sn.callee_name[0] || (sn.arg_count > 0u && !sn.args)) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            put_lstr(buf, strip_vis_suffix(sn.callee_name));
            put_u32(buf, sn.arg_count);
            for (uint32_t ai = 0u; ai < sn.arg_count; ++ai) {
                const NmAirStitchArg &sa = sn.args[ai];
                if (sa.is_input == 0u && sa.index >= sg.node_count) {
                    return NM_AIR_ERR_INVALID_ARGUMENT;
                }
                put_u32(buf, sa.is_input ? 1u : 0u);
                put_u32(buf, sa.index);
            }
        }
        std::vector<std::pair<std::string, uint32_t>> gf_canon;
        if (sg.functions && sg.function_count > 0u) {
            std::unordered_map<std::string, uint32_t> gf_last;
            for (uint32_t fi = 0u; fi < sg.function_count; ++fi) {
                const NmAirLinkedFunction &lf = sg.functions[fi];
                if (lf.func_constant_count > 0u && !lf.func_constants) {
                    return NM_AIR_ERR_INVALID_ARGUMENT;
                }
                std::string fsym = strip_vis_suffix(
                    (lf.symbol_name && lf.symbol_name[0])
                        ? std::string(lf.symbol_name)
                        : ((lf.entry_name && lf.entry_name[0]) ? std::string(lf.entry_name) : std::string()));
                gf_last[fsym] = fi;
            }
            gf_canon.reserve(gf_last.size());
            for (const auto &kv : gf_last) {
                gf_canon.push_back(kv);
            }
            std::sort(gf_canon.begin(), gf_canon.end(),
                      [](const auto &a, const auto &b) { return a.first < b.first; });
        }
        put_u32(buf, static_cast<uint32_t>(gf_canon.size()));
        for (const auto &gf_entry : gf_canon) {
            put_lstr(buf, gf_entry.first);
            if (!put_linked_func_key(buf, sg.functions[gf_entry.second])) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
        }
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

    const bool metal_sandbox = is_metal_sandbox_cache_dir(cache_dir);
    const std::string sub = cache_subdir(cache_dir, *key);
    if (!mkdir_p(sub)) return NM_AIR_CACHE_ERR_IO;
    const std::string final_path = cache_path(cache_dir, *key);
    std::string tmp_path;
    if (metal_sandbox) {
        // Match macOS Seatbelt allow-metal-shader-cache regex:
        //   ^<dir>/com\.apple\.metal/[^/]+/functions[0-9]*\.data(\.tmp)?$
        tmp_path = final_path + ".tmp";
    } else {
        const uint64_t seq = g_nak_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
        tmp_path = final_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);
    }

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0 && metal_sandbox && errno == EEXIST) {
        struct stat st_tmp{};
        if (::stat(tmp_path.c_str(), &st_tmp) == 0 && (::time(nullptr) - st_tmp.st_mtime) > 30) {
            (void)::unlink(tmp_path.c_str());
            fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
        } else {
            return NM_AIR_CACHE_STORED;
        }
    }
    if (fd < 0) return NM_AIR_CACHE_ERR_IO;
#ifdef __APPLE__
    // Cache entries are regenerable and verified by magic + SHA-256 + atomic rename().
    // WebKit.GPU sandbox denies fsync (syscall-unix 95 -> EPERM), which would unlink new cache files.
    const bool ok = write_all(fd, file_buf.data(), file_buf.size());
#else
    const bool ok = write_all(fd, file_buf.data(), file_buf.size()) && (::fsync(fd) == 0);
#endif
    const bool closed = (::close(fd) == 0);
    if (!ok || !closed) {
        (void)::unlink(tmp_path.c_str());
        return NM_AIR_CACHE_ERR_IO;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        return NM_AIR_CACHE_ERR_IO;
    }
#ifndef __APPLE__
    const int dfd = ::open(sub.c_str(), O_RDONLY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        (void)::close(dfd);
    }
#endif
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

NmAirStatus nm_nak_compile_cached_linked_with_key(NmNakCompiler *compiler,
                                                  const char *cache_dir,
                                                  const NmAirCompileRequest *req,
                                                  const NmNakVaryingLink *vs_out_varyings,
                                                  uint32_t vs_out_varying_count,
                                                  const NmAirCacheKey *precomputed_key,
                                                  NmNakCompiledShader *out_shader,
                                                  int *out_cache_hit) {
    if (out_cache_hit) *out_cache_hit = 0;
    if (!compiler || !req || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    const bool bypass = (req->flags & (NM_AIR_FLAG_CAPTURE_DISASM | NM_AIR_FLAG_CAPTURE_NIR)) != 0;
    NmAirCacheKey key{};
    bool have_key = false;
    if (cache_dir && cache_dir[0] && !bypass) {
        if (precomputed_key) {
            key = *precomputed_key;
            have_key = true;
        } else {
            have_key = nm_nak_cache_compute_key_linked(compiler->chip_id, req,
                                                       vs_out_varyings, vs_out_varying_count, &key) == NM_AIR_OK;
        }
    }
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

NmAirStatus nm_nak_compile_cached_linked(NmNakCompiler *compiler,
                                         const char *cache_dir,
                                         const NmAirCompileRequest *req,
                                         const NmNakVaryingLink *vs_out_varyings,
                                         uint32_t vs_out_varying_count,
                                         NmNakCompiledShader *out_shader,
                                         int *out_cache_hit) {
    return nm_nak_compile_cached_linked_with_key(compiler, cache_dir, req,
                                                 vs_out_varyings, vs_out_varying_count,
                                                 nullptr, out_shader, out_cache_hit);
}

} // extern "C"
