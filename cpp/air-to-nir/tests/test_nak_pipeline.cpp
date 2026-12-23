// SPDX-License-Identifier: BSD-2-Clause-Patent
// Offline ASan/UBSan test: Apple AIR (VS, FS, CS + real MTLB) -> Mesa NIR -> NAK SASS (SM87/100/120)
// + `.nmnak` Format-v3 atomic cache validation.
#include "air_to_nir/air_to_nir.hpp"
#include "air_to_nir/nak_pipeline_cabi.h"
#include "cleanroom_sibling_mtlb_fixture.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace nm::air {
NmAirStatus compile_air_module_to_nak(NmNakCompiler *compiler,
                                      const AirModule &mod,
                                      const AirEntryPointMeta &entry,
                                      const LoweringOptions &lopts,
                                      NmNakCompiledShader *out_shader);
}

using namespace nm::air;

namespace {

struct ModBuilder {
    AirModule mod;
    ModBuilder() { mod.target_triple = "air64_v28-apple-macosx26.0.0"; }

    uint32_t add_type(AirType t) {
        const uint32_t id = static_cast<uint32_t>(mod.types.size());
        mod.types.push_back(std::move(t));
        return id;
    }
    uint32_t t_void() { AirType t; t.kind = TypeKind::Void; return add_type(t); }
    uint32_t t_int(uint32_t b) { AirType t; t.kind = TypeKind::Integer; t.bit_width = b; return add_type(t); }
    uint32_t t_float() { AirType t; t.kind = TypeKind::Float; return add_type(t); }
    uint32_t t_vec(uint32_t elem, uint64_t n) { AirType t; t.kind = TypeKind::Vector; t.elem_type = elem; t.count = n; return add_type(t); }
    uint32_t t_ptr(uint32_t elem, uint32_t as) { AirType t; t.kind = TypeKind::Pointer; t.elem_type = elem; t.addr_space = as; return add_type(t); }
    uint32_t t_struct(std::vector<uint32_t> f, const std::string &name = "") {
        AirType t; t.kind = TypeKind::Struct; t.fields = std::move(f); t.name = name; return add_type(t);
    }
    uint32_t t_fn(uint32_t ret, std::vector<uint32_t> params) {
        AirType t; t.kind = TypeKind::Function; t.elem_type = ret; t.fields = std::move(params); return add_type(t);
    }
    uint32_t add_const_float(uint32_t tid, float fval) {
        uint32_t bits = 0; std::memcpy(&bits, &fval, 4);
        AirConstant c; c.kind = ValueKind::ConstFloat; c.type_id = tid; c.int_val = bits;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(c);
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstFloat, tid, cidx});
        return vid;
    }
    uint32_t add_const_undef(uint32_t tid) {
        AirConstant c; c.kind = ValueKind::ConstUndef; c.type_id = tid;
        const uint32_t cidx = static_cast<uint32_t>(mod.constants.size());
        mod.constants.push_back(c);
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        mod.values.push_back(AirValueRef{ValueKind::ConstUndef, tid, cidx});
        return vid;
    }
    uint32_t add_func(const std::string &name, uint32_t fn_tid) {
        const uint32_t p_tid = t_ptr(fn_tid, 0);
        const uint32_t fidx = static_cast<uint32_t>(mod.functions.size());
        const uint32_t vid = static_cast<uint32_t>(mod.values.size());
        AirFunction fn;
        fn.name = name;
        fn.value_id = vid;
        fn.func_type_id = fn_tid;
        fn.ptr_type_id = p_tid;
        fn.is_declaration = false;
        mod.functions.push_back(std::move(fn));
        mod.values.push_back(AirValueRef{ValueKind::Function, p_tid, fidx});
        return fidx;
    }
    void begin_func_body(uint32_t fidx, uint32_t num_blocks = 1) {
        AirFunction &fn = mod.functions[fidx];
        fn.local_value_base = static_cast<uint32_t>(mod.values.size());
        const auto &params = mod.types[fn.func_type_id].fields;
        for (size_t i = 0; i < params.size(); ++i) {
            const uint32_t vid = fn.local_value_base + static_cast<uint32_t>(fn.local_values.size());
            fn.local_values.push_back(AirValueRef{ValueKind::Argument, params[i], static_cast<uint32_t>(i)});
            fn.inst_locs.push_back({0, 0});
            fn.arg_value_ids.push_back(vid);
            fn.arg_type_ids.push_back(params[i]);
        }
        fn.blocks.resize(num_blocks);
        for (uint32_t bi = 0; bi < num_blocks; ++bi) fn.blocks[bi].index = bi;
    }
    uint32_t emit(uint32_t fidx, uint32_t bb, AirInst inst, bool has_result = true) {
        AirFunction &fn = mod.functions[fidx];
        const uint32_t inst_idx = static_cast<uint32_t>(fn.blocks[bb].insts.size());
        if (has_result) {
            const uint32_t loc_idx = static_cast<uint32_t>(fn.local_values.size());
            const uint32_t vid = fn.local_value_base + loc_idx;
            inst.value_id = vid;
            fn.local_values.push_back(AirValueRef{ValueKind::Instruction, inst.type_id, loc_idx});
            fn.inst_locs.push_back({bb, inst_idx});
        } else {
            inst.value_id = 0;
        }
        fn.blocks[bb].insts.push_back(std::move(inst));
        return fn.blocks[bb].insts.back().value_id;
    }
};

AirArgMeta make_buf_arg(uint32_t idx, uint32_t loc, uint32_t as, uint32_t access) {
    AirArgMeta a;
    a.arg_index = idx;
    a.kind = AirArgKind::Buffer;
    a.location_index = loc;
    a.has_location_index = true;
    a.address_space = as;
    a.access = access;
    a.type_size = 4;
    return a;
}

AirEntryPointMeta build_cs(ModBuilder &b) {
    const uint32_t tv = b.t_void();
    const uint32_t ti32 = b.t_int(32);
    const uint32_t tf32 = b.t_float();
    const uint32_t tptr = b.t_ptr(tf32, 1);
    const uint32_t fnt = b.t_fn(tv, {tptr, tptr, ti32});
    const uint32_t c_two = b.add_const_float(tf32, 2.0f);
    const uint32_t c_one = b.add_const_float(tf32, 1.0f);
    const uint32_t fidx = b.add_func("vec_add_cs", fnt);
    b.begin_func_body(fidx);

    const uint32_t src_buf = b.mod.functions[fidx].arg_value_ids[0];
    const uint32_t dst_buf = b.mod.functions[fidx].arg_value_ids[1];
    const uint32_t tid = b.mod.functions[fidx].arg_value_ids[2];

    AirInst gep0; gep0.kind = InstKind::Gep; gep0.type_id = tptr; gep0.aux_type_id = tf32;
    gep0.operands = {src_buf, tid};
    const uint32_t p0 = b.emit(fidx, 0, gep0);

    AirInst ld; ld.kind = InstKind::Load; ld.type_id = tf32; ld.alignment = 4; ld.operands = {p0};
    const uint32_t v0 = b.emit(fidx, 0, ld);

    AirInst mul; mul.kind = InstKind::BinOp; mul.opcode = 2; /* FMUL */ mul.type_id = tf32;
    mul.operands = {v0, c_two};
    const uint32_t prod = b.emit(fidx, 0, mul);

    AirInst add; add.kind = InstKind::BinOp; add.opcode = 0; /* FADD */ add.type_id = tf32;
    add.operands = {prod, c_one};
    const uint32_t sum = b.emit(fidx, 0, add);

    AirInst gep1; gep1.kind = InstKind::Gep; gep1.type_id = tptr; gep1.aux_type_id = tf32;
    gep1.operands = {dst_buf, tid};
    const uint32_t p1 = b.emit(fidx, 0, gep1);

    AirInst st; st.kind = InstKind::Store; st.type_id = tv; st.alignment = 4; st.operands = {p1, sum};
    b.emit(fidx, 0, st, false);

    AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv;
    b.emit(fidx, 0, ret, false);

    b.mod.precompute_type_layouts();

    AirEntryPointMeta ep;
    ep.stage = AirStage::Compute;
    ep.func_name = "vec_add_cs";
    ep.func_val_id = b.mod.functions[fidx].value_id;
    ep.reqd_workgroup_size[0] = 32;
    ep.reqd_workgroup_size[1] = 1;
    ep.reqd_workgroup_size[2] = 1;

    AirArgMeta a2; a2.arg_index = 2; a2.kind = AirArgKind::ThreadPosInGrid;
    ep.inputs = {make_buf_arg(0, 0, 1, 1), make_buf_arg(1, 1, 1, 2), a2};
    return ep;
}

AirEntryPointMeta build_vs(ModBuilder &b) {
    const uint32_t tv = b.t_void();
    const uint32_t tf32 = b.t_float();
    const uint32_t tv4 = b.t_vec(tf32, 4);
    const uint32_t ts = b.t_struct({tv4, tv4}, "VSOut");
    const uint32_t fnt = b.t_fn(ts, {tv4, tv4});
    const uint32_t c_undef = b.add_const_undef(ts);
    const uint32_t fidx = b.add_func("tri_vs", fnt);
    b.begin_func_body(fidx);

    const uint32_t pos = b.mod.functions[fidx].arg_value_ids[0];
    const uint32_t col = b.mod.functions[fidx].arg_value_ids[1];

    AirInst iv0; iv0.kind = InstKind::InsertValue; iv0.type_id = ts; iv0.operands = {c_undef, pos}; iv0.indices = {0};
    const uint32_t s0 = b.emit(fidx, 0, iv0);
    AirInst iv1; iv1.kind = InstKind::InsertValue; iv1.type_id = ts; iv1.operands = {s0, col}; iv1.indices = {1};
    const uint32_t s1 = b.emit(fidx, 0, iv1);
    AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; ret.operands = {s1};
    b.emit(fidx, 0, ret, false);

    b.mod.precompute_type_layouts();

    AirEntryPointMeta ep;
    ep.stage = AirStage::Vertex;
    ep.func_name = "tri_vs";
    ep.func_val_id = b.mod.functions[fidx].value_id;
    AirArgMeta a0; a0.arg_index = 0; a0.kind = AirArgKind::VertexInput; a0.location_index = 0; a0.has_location_index = true; a0.arg_name = "pos"; a0.stage_io_tag = "user(locn0)";
    AirArgMeta a1; a1.arg_index = 1; a1.kind = AirArgKind::VertexInput; a1.location_index = 1; a1.has_location_index = true; a1.arg_name = "col"; a1.stage_io_tag = "user(locn1)";
    ep.inputs = {a0, a1};
    AirOutputMeta o0; o0.kind = AirOutputKind::Position; o0.struct_elem_index = 0; o0.arg_name = "position";
    AirOutputMeta o1; o1.kind = AirOutputKind::VertexOutput; o1.struct_elem_index = 1; o1.arg_name = "color"; o1.stage_io_tag = "user(locn0)";
    ep.outputs = {o0, o1};
    return ep;
}

AirEntryPointMeta build_fs(ModBuilder &b) {
    const uint32_t tv = b.t_void();
    const uint32_t tf32 = b.t_float();
    const uint32_t tv4 = b.t_vec(tf32, 4);
    const uint32_t fnt = b.t_fn(tv4, {tv4});
    const uint32_t fidx = b.add_func("tri_fs", fnt);
    b.begin_func_body(fidx);

    AirInst ret; ret.kind = InstKind::Ret; ret.type_id = tv; ret.operands = {b.mod.functions[fidx].arg_value_ids[0]};
    b.emit(fidx, 0, ret, false);

    b.mod.precompute_type_layouts();

    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment;
    ep.func_name = "tri_fs";
    ep.func_val_id = b.mod.functions[fidx].value_id;
    AirArgMeta a0; a0.arg_index = 0; a0.kind = AirArgKind::FragmentInput; a0.location_index = 0; a0.has_location_index = true; a0.arg_name = "color"; a0.stage_io_tag = "user(locn0)";
    ep.inputs = {a0};
    AirOutputMeta o0; o0.kind = AirOutputKind::RenderTarget; o0.rt_index = 0; o0.arg_name = "out_color";
    ep.outputs = {o0};
    return ep;
}

void write_opt_dump(const char *dir, const char *name, const uint8_t *data, size_t n) {
    if (!dir || !dir[0] || !data || n == 0) return;
    std::string p = std::string(dir) + "/" + name;
    std::ofstream f(p, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n));
}

bool has_tmp_orphan(const std::string &dir) {
    DIR *d = ::opendir(dir.c_str());
    if (!d) return false;
    bool found = false;
    while (auto *ent = ::readdir(d)) {
        std::string n = ent->d_name;
        if (n == "." || n == "..") continue;
        if (n.find(".tmp.") != std::string::npos) { found = true; break; }
        std::string sub = dir + "/" + n;
        struct stat st{};
        if (::stat(sub.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            if (has_tmp_orphan(sub)) { found = true; break; }
        }
    }
    ::closedir(d);
    return found;
}

} // namespace

static void check_or_die(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", msg);
        std::exit(1);
    }
}

int main(int argc, char **argv) {
    const char *dump_dir = (argc > 1) ? argv[1] : nullptr;

    NmNakCompiler *bad = nullptr;
    check_or_die(nm_nak_compiler_create(0x12345678u, &bad) == NM_AIR_ERR_UNSUPPORTED_CHIP && bad == nullptr,
                 "reject bad chip id");

    const uint32_t chips[] = {
        NM_AIR_CHIP_NVIDIA_GA10B,
        NM_AIR_CHIP_NVIDIA_GB10B,
        NM_AIR_CHIP_NVIDIA_GB10B_120,
    };
    const uint32_t expected_sm[] = {87, 100, 120};
    const uint32_t expected_qmd[] = {256, 384, 384};

    for (size_t ci = 0; ci < 3; ++ci) {
        NmNakTargetInfo tinfo{};
        check_or_die(nm_nak_target_info(chips[ci], &tinfo) == NM_AIR_OK, "target_info");
        check_or_die(tinfo.sm == expected_sm[ci], "target sm");
        check_or_die(tinfo.qmd_size_b == expected_qmd[ci], "target qmd size");

        NmNakCompiler *comp = nullptr;
        check_or_die(nm_nak_compiler_create(chips[ci], &comp) == NM_AIR_OK && comp != nullptr,
                     "compiler_create");

        LoweringOptions lopts;
        lopts.bindless = false;
        lopts.capture_disasm = true;
        lopts.capture_nir = true;

        {
            ModBuilder mb;
            AirEntryPointMeta ep = build_cs(mb);
            NmNakCompiledShader sh{};
            NmAirStatus st = nm::air::compile_air_module_to_nak(comp, mb.mod, ep, lopts, &sh);
            if (st != NM_AIR_OK) {
                std::fprintf(stderr, "FAIL CS chip=0x%x st=%d err=%s\n",
                             chips[ci], st, sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                return 1;
            }
            check_or_die(sh.sass_bytes != nullptr && sh.sass_byte_count >= 16 && sh.sass_byte_count % 16 == 0, "CS sass align");
            check_or_die(sh.meta.sm == expected_sm[ci] && sh.meta.qmd_size_b == expected_qmd[ci], "CS meta");
            check_or_die(sh.meta.num_gprs >= 4 && sh.asm_utf8 && sh.asm_bytes > 0, "CS gprs/asm");
            if (ci == 0) {
                std::printf("[PASS] GA10B SM87 CS: %zu bytes, %u instrs, %u GPRs, QMD=%uB\n%s\n",
                            sh.sass_byte_count, sh.meta.num_instrs, sh.meta.num_gprs,
                            sh.meta.qmd_size_b, sh.asm_utf8);
                write_opt_dump(dump_dir, "vec_add_cs.sass", sh.sass_bytes, sh.sass_byte_count);
                write_opt_dump(dump_dir, "vec_add_cs.qmd",
                               reinterpret_cast<const uint8_t *>(sh.meta.qmd_template), sh.meta.qmd_size_b);
            } else {
                std::printf("[PASS] chip=0x%x SM%u CS: %zu bytes, %u instrs, QMD=%uB\n",
                            chips[ci], sh.meta.sm, sh.sass_byte_count, sh.meta.num_instrs, sh.meta.qmd_size_b);
            }
            nm_nak_shader_free(&sh);
        }

        {
            ModBuilder mb;
            AirEntryPointMeta ep = build_vs(mb);
            NmNakCompiledShader sh{};
            NmAirStatus st = nm::air::compile_air_module_to_nak(comp, mb.mod, ep, lopts, &sh);
            if (st != NM_AIR_OK) {
                std::fprintf(stderr, "FAIL VS chip=0x%x st=%d err=%s\n",
                             chips[ci], st, sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                return 1;
            }
            check_or_die(sh.sass_bytes && sh.sass_byte_count >= 16 && sh.sass_byte_count % 16 == 0, "VS sass align");
            check_or_die(sh.meta.sph_size_b == tinfo.sph_size_b && (sh.meta.sph_hdr[0] || sh.meta.sph_hdr[1]), "VS SPH");
            if (ci == 0) {
                std::printf("[PASS] GA10B SM87 VS: %zu bytes, %u instrs, %u GPRs, SPH=%uB\n%s\n",
                            sh.sass_byte_count, sh.meta.num_instrs, sh.meta.num_gprs,
                            sh.meta.sph_size_b, sh.asm_utf8);
                write_opt_dump(dump_dir, "tri_vs.sass", sh.sass_bytes, sh.sass_byte_count);
                write_opt_dump(dump_dir, "tri_vs.sph",
                               reinterpret_cast<const uint8_t *>(sh.meta.sph_hdr), sh.meta.sph_size_b);
            } else {
                std::printf("[PASS] chip=0x%x SM%u VS: %zu bytes, %u instrs, SPH=%uB\n",
                            chips[ci], sh.meta.sm, sh.sass_byte_count, sh.meta.num_instrs, sh.meta.sph_size_b);
            }
            nm_nak_shader_free(&sh);
        }

        {
            ModBuilder mb;
            AirEntryPointMeta ep = build_fs(mb);
            NmNakCompiledShader sh{};
            NmAirStatus st = nm::air::compile_air_module_to_nak(comp, mb.mod, ep, lopts, &sh);
            if (st != NM_AIR_OK) {
                std::fprintf(stderr, "FAIL FS chip=0x%x st=%d err=%s\n",
                             chips[ci], st, sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
                return 1;
            }
            check_or_die(sh.sass_bytes && sh.sass_byte_count >= 16 && sh.sass_byte_count % 16 == 0, "FS sass align");
            check_or_die(sh.meta.sph_size_b == tinfo.sph_size_b && (sh.meta.sph_hdr[0] || sh.meta.sph_hdr[1]), "FS SPH");
            if (ci == 0) {
                std::printf("[PASS] GA10B SM87 FS: %zu bytes, %u instrs, %u GPRs, SPH=%uB\n%s\n",
                            sh.sass_byte_count, sh.meta.num_instrs, sh.meta.num_gprs,
                            sh.meta.sph_size_b, sh.asm_utf8);
                write_opt_dump(dump_dir, "tri_fs.sass", sh.sass_bytes, sh.sass_byte_count);
                write_opt_dump(dump_dir, "tri_fs.sph",
                               reinterpret_cast<const uint8_t *>(sh.meta.sph_hdr), sh.meta.sph_size_b);
            } else {
                std::printf("[PASS] chip=0x%x SM%u FS: %zu bytes, %u instrs, SPH=%uB\n",
                            chips[ci], sh.meta.sm, sh.sass_byte_count, sh.meta.num_instrs, sh.meta.sph_size_b);
            }
            nm_nak_shader_free(&sh);
        }

        nm_nak_compiler_destroy(comp);
    }

    // 2. Real synthetic .metallib FS via public C ABI nm_nak_compile_cached + Format-v3 .nmnak cache!
    {
        auto mtlb = nm_test_fixture::build_synthetic_mtlb({
            {"fc_spec_fs", 1, nm_test_fixture::kBcFcSpecialized, sizeof(nm_test_fixture::kBcFcSpecialized), true},
        });
        NmAirFuncConstValue fc{};
        fc.index = 0;
        fc.type = NM_AIR_FC_UINT32;
        fc.size = 4;
        uint32_t fc_val = 1;
        std::memcpy(fc.data, &fc_val, 4);

        NmAirCompileRequest req{};
        req.metallib_bytes = mtlb.data();
        req.metallib_size = mtlb.size();
        req.function_name = "fc_spec_fs";
        req.flags = NM_AIR_FLAG_VERIFY_MTLB_SHA;
        req.func_constants = &fc;
        req.func_constant_count = 1;

        std::string cache_dir = dump_dir
            ? (std::string(dump_dir) + "/nmnak-cache")
            : "/home/xxnuo/projects/UniXNU/.tmp/nmnak-test-cache";
        NmNakCompiler *comp = nullptr;
        check_or_die(nm_nak_compiler_create(NM_AIR_CHIP_NVIDIA_GA10B, &comp) == NM_AIR_OK, "cache comp create");

        NmNakCompiledShader s1{}, s2{};
        int hit1 = -1, hit2 = -1;
        NmAirStatus st1 = nm_nak_compile_cached(comp, cache_dir.c_str(), &req, &s1, &hit1);
        if (st1 != NM_AIR_OK) {
            std::fprintf(stderr, "FAIL MTLB FS st=%d err=%s\n", st1, s1.error_detail_utf8 ? s1.error_detail_utf8 : "");
            return 1;
        }
        check_or_die(hit1 == 0, "first compile must miss");
        NmAirStatus st2 = nm_nak_compile_cached(comp, cache_dir.c_str(), &req, &s2, &hit2);
        check_or_die(st2 == NM_AIR_OK && hit2 == 1, "second compile must hit");
        check_or_die(s1.sass_byte_count == s2.sass_byte_count &&
                     std::memcmp(s1.sass_bytes, s2.sass_bytes, s1.sass_byte_count) == 0 &&
                     std::memcmp(s1.meta.sph_hdr, s2.meta.sph_hdr, sizeof(s1.meta.sph_hdr)) == 0,
                     "cache roundtrip bit-exact");
        check_or_die(!has_tmp_orphan(cache_dir), "no tmp orphans");

        NmAirCacheKey key{};
        check_or_die(nm_nak_cache_compute_key(NM_AIR_CHIP_NVIDIA_GA10B, &req, &key) == NM_AIR_OK, "compute_key");
        NmNakCompiledShader bad_sh{};
        check_or_die(nm_nak_cache_load(cache_dir.c_str(), NM_AIR_CHIP_NVIDIA_GB10B, &key, &bad_sh) == NM_AIR_CACHE_ERR_MISMATCH,
                     "wrong chip mismatch");

        std::string cfile = cache_dir + "/" + key.hex[0] + key.hex[1] + "/" + key.hex[2] + key.hex[3] + "/" + key.hex + ".nmnak";
        std::vector<uint8_t> bytes;
        {
            std::ifstream fi(cfile, std::ios::binary | std::ios::ate);
            check_or_die(static_cast<bool>(fi), "open cache file");
            auto sz = fi.tellg();
            bytes.resize(static_cast<size_t>(sz));
            fi.seekg(0);
            fi.read(reinterpret_cast<char *>(bytes.data()), sz);
        }
        bytes.back() ^= 0x5Au;
        {
            std::ofstream fo(cfile, std::ios::binary);
            fo.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        check_or_die(nm_nak_cache_load(cache_dir.c_str(), NM_AIR_CHIP_NVIDIA_GA10B, &key, &bad_sh) == NM_AIR_CACHE_ERR_CORRUPT,
                     "corrupt rejected");

        std::printf("[PASS] MTLB fc_spec_fs -> SM87 SASS (%zuB) + .nmnak v3 atomic cache (miss/hit/mismatch/corrupt)\n",
                    s1.sass_byte_count);
        nm_nak_shader_free(&s1);
        nm_nak_shader_free(&s2);
        nm_nak_compiler_destroy(comp);
    }

    // 3. Named stage-IO varying linkage (VS writes v_texcoord0=VAR0 + v_color=VAR1; FS reads ONLY v_color).
    {
        NmNakCompiler *comp = nullptr;
        check_or_die(nm_nak_compiler_create(NM_AIR_CHIP_NVIDIA_GA10B, &comp) == NM_AIR_OK, "link comp create");

        LoweringOptions vs_opts;
        vs_opts.bindless = false;
        vs_opts.capture_disasm = true;
        vs_opts.capture_nir = true;

        ModBuilder vb;
        const uint32_t tv = vb.t_void();
        const uint32_t tf32 = vb.t_float();
        const uint32_t tv2 = vb.t_vec(tf32, 2);
        const uint32_t tv4 = vb.t_vec(tf32, 4);
        const uint32_t ts = vb.t_struct({tv4, tv2, tv4}, "VSLinkOut");
        const uint32_t vfnt = vb.t_fn(ts, {tv4, tv2, tv4});
        const uint32_t c_u = vb.add_const_undef(ts);
        const uint32_t vfidx = vb.add_func("link_vs", vfnt);
        vb.begin_func_body(vfidx);
        const uint32_t vpos = vb.mod.functions[vfidx].arg_value_ids[0];
        const uint32_t vuv  = vb.mod.functions[vfidx].arg_value_ids[1];
        const uint32_t vcol = vb.mod.functions[vfidx].arg_value_ids[2];
        AirInst iv0; iv0.kind = InstKind::InsertValue; iv0.type_id = ts; iv0.operands = {c_u, vpos}; iv0.indices = {0};
        const uint32_t s0 = vb.emit(vfidx, 0, iv0);
        AirInst iv1; iv1.kind = InstKind::InsertValue; iv1.type_id = ts; iv1.operands = {s0, vuv}; iv1.indices = {1};
        const uint32_t s1 = vb.emit(vfidx, 0, iv1);
        AirInst iv2; iv2.kind = InstKind::InsertValue; iv2.type_id = ts; iv2.operands = {s1, vcol}; iv2.indices = {2};
        const uint32_t s2 = vb.emit(vfidx, 0, iv2);
        AirInst vret; vret.kind = InstKind::Ret; vret.type_id = tv; vret.operands = {s2};
        vb.emit(vfidx, 0, vret, false);
        vb.mod.precompute_type_layouts();

        AirEntryPointMeta vep;
        vep.stage = AirStage::Vertex;
        vep.func_name = "link_vs";
        vep.func_val_id = vb.mod.functions[vfidx].value_id;
        AirArgMeta va0; va0.arg_index = 0; va0.kind = AirArgKind::VertexInput; va0.location_index = 0; va0.has_location_index = true; va0.arg_name = "pos";
        AirArgMeta va1; va1.arg_index = 1; va1.kind = AirArgKind::VertexInput; va1.location_index = 1; va1.has_location_index = true; va1.arg_name = "uv";
        AirArgMeta va2; va2.arg_index = 2; va2.kind = AirArgKind::VertexInput; va2.location_index = 2; va2.has_location_index = true; va2.arg_name = "col";
        vep.inputs = {va0, va1, va2};
        AirOutputMeta vo0; vo0.kind = AirOutputKind::Position; vo0.struct_elem_index = 0; vo0.arg_name = "position";
        AirOutputMeta vo1; vo1.kind = AirOutputKind::VertexOutput; vo1.struct_elem_index = 1; vo1.arg_name = "uv"; vo1.stage_io_tag = "user(v_texcoord0)";
        AirOutputMeta vo2; vo2.kind = AirOutputKind::VertexOutput; vo2.struct_elem_index = 2; vo2.arg_name = "col"; vo2.stage_io_tag = "user(v_color)";
        vep.outputs = {vo0, vo1, vo2};

        NmNakCompiledShader vsh{};
        check_or_die(nm::air::compile_air_module_to_nak(comp, vb.mod, vep, vs_opts, &vsh) == NM_AIR_OK, "link vs compile");
        check_or_die(vsh.input_count == 3u, "VS input_count must be 3");
        bool saw_uv0 = false, saw_col1 = false;
        LoweringOptions fs_opts;
        fs_opts.bindless = false;
        fs_opts.capture_disasm = true;
        fs_opts.capture_nir = true;
        for (uint32_t i = 0; i < vsh.output_count; ++i) {
            if (std::strcmp(vsh.outputs[i].name, "user(v_texcoord0)") == 0 && vsh.outputs[i].location == 0u) saw_uv0 = true;
            if (std::strcmp(vsh.outputs[i].name, "user(v_color)") == 0 && vsh.outputs[i].location == 1u) saw_col1 = true;
            if (vsh.outputs[i].name[0] != '\0') {
                fs_opts.frag_input_location_by_tag[vsh.outputs[i].name] = vsh.outputs[i].location;
            }
        }
        check_or_die(saw_uv0 && saw_col1, "VS outputs must expose user(v_texcoord0)=0 and user(v_color)=1");

        ModBuilder fb;
        const uint32_t ftv = fb.t_void();
        const uint32_t ftf32 = fb.t_float();
        const uint32_t ftv4 = fb.t_vec(ftf32, 4);
        const uint32_t ffnt = fb.t_fn(ftv4, {ftv4});
        const uint32_t ffidx = fb.add_func("link_fs", ffnt);
        fb.begin_func_body(ffidx);
        AirInst fret; fret.kind = InstKind::Ret; fret.type_id = ftv; fret.operands = {fb.mod.functions[ffidx].arg_value_ids[0]};
        fb.emit(ffidx, 0, fret, false);
        fb.mod.precompute_type_layouts();

        AirEntryPointMeta fep;
        fep.stage = AirStage::Fragment;
        fep.func_name = "link_fs";
        fep.func_val_id = fb.mod.functions[ffidx].value_id;
        AirArgMeta fa0; fa0.arg_index = 0; fa0.kind = AirArgKind::FragmentInput; fa0.has_location_index = false; fa0.arg_name = "col"; fa0.stage_io_tag = "user(v_color)";
        fep.inputs = {fa0};
        AirOutputMeta fo0; fo0.kind = AirOutputKind::RenderTarget; fo0.rt_index = 0; fo0.arg_name = "out_color";
        fep.outputs = {fo0};

        NmNakCompiledShader fsh{};
        check_or_die(nm::air::compile_air_module_to_nak(comp, fb.mod, fep, fs_opts, &fsh) == NM_AIR_OK, "link fs compile");
        check_or_die(fsh.input_count == 1u && fsh.inputs[0].location == 1u, "linked FS v_color must land at VAR1");
        check_or_die(std::strcmp(fsh.inputs[0].name, "user(v_color)") == 0, "linked FS input name");
        check_or_die(fsh.asm_utf8 && std::strstr(fsh.asm_utf8, "a[0x90]") != nullptr,
                     "linked FS SASS must interpolate a[0x90] (VAR1), not a[0x80] (VAR0)");
        check_or_die(fsh.asm_utf8 && std::strstr(fsh.asm_utf8, "a[0x80]") == nullptr,
                     "linked FS SASS must not interpolate a[0x80]");
        std::printf("[PASS] VS->FS named varying linkage: v_texcoord0->0, v_color->1 (IPA a[0x90])\n");

        // 4. Shader clone + concurrent multi-threaded nm_nak_compile_cached_linked sharing one NmNakCompiler*
        NmNakCompiledShader fsh_clone{};
        check_or_die(nm_nak_shader_clone(&fsh, &fsh_clone) == NM_AIR_OK, "nm_nak_shader_clone");
        check_or_die(fsh_clone.sass_byte_count == fsh.sass_byte_count &&
                     fsh_clone.sass_bytes != fsh.sass_bytes &&
                     std::memcmp(fsh_clone.sass_bytes, fsh.sass_bytes, fsh.sass_byte_count) == 0,
                     "cloned SASS independent & identical");
        check_or_die(fsh_clone.input_count == fsh.input_count, "cloned input count");
        nm_nak_shader_free(&fsh_clone);

        nm_nak_shader_free(&vsh);
        nm_nak_shader_free(&fsh);
        nm_nak_compiler_destroy(comp);
    }

    // 4b. Multi-threaded parallel nm_nak_compile_cached_linked sharing one live NmNakCompiler*
    {
        NmNakCompiler *comp = nullptr;
        check_or_die(nm_nak_compiler_create(NM_AIR_CHIP_NVIDIA_GA10B, &comp) == NM_AIR_OK, "mt comp create");
        const auto mtlb = nm_test_fixture::build_synthetic_mtlb({
            {"fc_spec_fs", 1, nm_test_fixture::kBcFcSpecialized, sizeof(nm_test_fixture::kBcFcSpecialized), true},
        });
        const std::filesystem::path cdir = std::filesystem::path("/home/xxnuo/projects/UniXNU/.tmp/test-nak-mt-cache");
        std::filesystem::remove_all(cdir);
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t]() {
                NmAirFuncConstValue fc{};
                fc.index = 0;
                fc.type = NM_AIR_FC_UINT32;
                fc.size = 4;
                const uint32_t fc_val = static_cast<uint32_t>(t % 2);
                std::memcpy(fc.data, &fc_val, 4);

                NmAirCompileRequest req{};
                req.metallib_bytes = mtlb.data();
                req.metallib_size = mtlb.size();
                req.function_name = "fc_spec_fs";
                req.func_constants = &fc;
                req.func_constant_count = 1;

                NmNakCompiledShader out{};
                int hit = 0;
                NmAirStatus st = nm_nak_compile_cached_linked(comp, cdir.c_str(), &req, nullptr, 0, &out, &hit);
                if (st != NM_AIR_OK || !out.sass_bytes || out.sass_byte_count == 0) {
                    failures.fetch_add(1);
                } else {
                    NmNakCompiledShader dup{};
                    if (nm_nak_shader_clone(&out, &dup) != NM_AIR_OK ||
                        dup.sass_byte_count != out.sass_byte_count ||
                        std::memcmp(dup.sass_bytes, out.sass_bytes, out.sass_byte_count) != 0) {
                        failures.fetch_add(1);
                    }
                    nm_nak_shader_free(&dup);
                }
                nm_nak_shader_free(&out);
            });
        }
        for (auto &th : threads) th.join();
        check_or_die(failures.load() == 0, "parallel nm_nak_compile_cached_linked failed");
        std::filesystem::remove_all(cdir);
        nm_nak_compiler_destroy(comp);
        std::printf("[PASS] 4-thread parallel nm_nak_compile_cached_linked + nm_nak_shader_clone\n");
    }

    std::printf("ALL NAK PIPELINE TESTS PASSED\n");
    return 0;
}
