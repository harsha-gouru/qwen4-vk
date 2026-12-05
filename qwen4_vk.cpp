// qwen4_vk — Custom zero-ROCm RDNA4 Vulkan 1.3 Inference Engine for Qwen/Qwen4-35B-A3B.
// Architecture:
//   - 40 layers: 10 x (3 x Gated DeltaNet + 1 x Qwen Sparse Attention) + 256-expert NVFP4 MoE + shared expert
//   - 4-branch Hyper-Connections (hc=4, lowrank=256)
//   - Layer-1 Per-Layer N-gram Embedding (PLE / Engram): 20B FP8 table mmap'd on CPU (0 GiB VRAM)
//   - 256k lossless FP16 KV cache + 4x-compressed QSA indexer cache + two-tier Q4KV slot save/restore
//   - Live vkCmdWriteTimestamp per-op profiler for r9700-hub lab

#include "vk_abi.h"

struct VkPhysicalDeviceSubgroupSizeControlFeaturesLocal {
    uint32_t sType;
    void*    pNext;
    VkBool32 subgroupSizeControl;
    VkBool32 computeFullSubgroups;
};
struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfoLocal {
    uint32_t sType;
    void*    pNext;
    uint32_t requiredSubgroupSize;
};
static constexpr uint32_t VK_STYPE_SUBGROUP_SIZE_CONTROL_FEATURES = 1000225002u;
static constexpr uint32_t VK_STYPE_REQUIRED_SUBGROUP_SIZE = 1000225001u;
struct VkPhysicalDeviceCooperativeMatrixFeaturesLocal {
    uint32_t sType; void* pNext; VkBool32 cooperativeMatrix; VkBool32 cooperativeMatrixRobustBufferAccess;
};
static constexpr uint32_t VK_STYPE_COOP_MAT_FEATURES = 1000506000u;

#include <algorithm>
#include <chrono>
#include <thread>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define VK_CHECK(x)                                                                    \
    do {                                                                               \
        VkResult _r = (x);                                                             \
        if (_r != VK_SUCCESS) {                                                        \
            std::fprintf(stderr, "VK ERR %d at %s:%d\n", (int)_r, __FILE__, __LINE__); \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static constexpr uint32_t MAX_BATCH = 256;
static constexpr uint32_t QSA_BUDGET = 2048;
static constexpr uint32_t QSA_SEL_POOLS = 512; // 512 * 4 = 2048

static inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); }

// ---- Minimal JSON parser (same as olmicro_vk) ----
struct JsonVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    bool is_int = false;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    int64_t as_int(int64_t def = 0) const {
        if (type != NUM) return def;
        return is_int ? i64 : (int64_t)std::llround(num);
    }
    double as_double(double def = 0.0) const { return type == NUM ? num : def; }
    bool as_bool(bool def = false) const { return type == BOOL ? b : def; }
    std::string as_str(const std::string& def = "") const { return type == STR ? str : def; }
};

struct JsonParser {
    const std::string& s;
    size_t pos = 0;

    void ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) ++pos;
    }
    std::string parse_str() {
        ++pos; // '"'
        std::string out;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                char c = s[++pos];
                if (c == 'n') out.push_back('\n');
                else if (c == 'r') out.push_back('\r');
                else if (c == 't') out.push_back('\t');
                else out.push_back(c);
                ++pos;
            } else {
                out.push_back(s[pos++]);
            }
        }
        if (pos < s.size()) ++pos;
        return out;
    }
    JsonVal parse() {
        ws();
        JsonVal v;
        if (pos >= s.size()) return v;
        char c = s[pos];
        if (c == '"') {
            v.type = JsonVal::STR;
            v.str = parse_str();
        } else if (c == '{') {
            v.type = JsonVal::OBJ;
            ++pos;
            ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return v; }
            while (pos < s.size()) {
                ws();
                std::string k = parse_str();
                ws();
                if (pos < s.size() && s[pos] == ':') ++pos;
                v.obj[k] = parse();
                ws();
                if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                if (pos < s.size() && s[pos] == '}') { ++pos; break; }
                break;
            }
        } else if (c == '[') {
            v.type = JsonVal::ARR;
            ++pos;
            ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return v; }
            while (pos < s.size()) {
                v.arr.push_back(parse());
                ws();
                if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                if (pos < s.size() && s[pos] == ']') { ++pos; break; }
                break;
            }
        } else if (c == 't') {
            v.type = JsonVal::BOOL; v.b = true; pos += 4;
        } else if (c == 'f') {
            v.type = JsonVal::BOOL; v.b = false; pos += 5;
        } else if (c == 'n') {
            v.type = JsonVal::NUL; pos += 4;
        } else {
            v.type = JsonVal::NUM;
            size_t start = pos;
            bool flt = false;
            if (s[pos] == '-') ++pos;
            while (pos < s.size() && ((s[pos] >= '0' && s[pos] <= '9') || s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' || s[pos] == '+' || s[pos] == '-')) {
                if (s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E') flt = true;
                ++pos;
            }
            std::string tok = s.substr(start, pos - start);
            v.num = std::strtod(tok.c_str(), nullptr);
            if (!flt) {
                v.is_int = true;
                v.i64 = std::strtoll(tok.c_str(), nullptr, 10);
            }
        }
        return v;
    }
};

static JsonVal parse_json_str(const std::string& s) {
    JsonParser p{s, 0};
    return p.parse();
}

static std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Cannot open file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// ---- Push constant structs (exact match to shaders/*.comp) ----
struct PCMatvec { uint64_t w_addr, x_addr, y_addr; uint32_t rows, cols; };
struct PCMatBatch { uint64_t w_addr, x_addr, y_addr; uint32_t rows, cols, batch; };
struct PCMatvecFP8 { uint64_t w_addr, s_addr, x_addr, y_addr; uint32_t rows, cols; };
struct PCMatBatchFP8 { uint64_t w_addr, s_addr, x_addr, y_addr; uint32_t rows, cols, B; };
struct Fp8W { uint64_t w = 0, s = 0; };
struct PCArgmax1 { uint64_t logits_addr, part_val_addr, part_idx_addr; uint32_t n; };
struct PCArgmax2 { uint64_t part_val_addr, part_idx_addr, out_idx_addr; uint32_t n; };
struct PCHCNorm { uint64_t x_addr, w_addr, out_addr; uint32_t H, hc; float eps; };
struct PCHCPreGate { uint64_t a_addr, b_addr, out_addr; uint32_t D, hc, mode; float scale; };
struct PCHCPostCombine { uint64_t res_addr, blk_addr, inj_addr; uint32_t H, hc; float inv_hc; };
struct PCHCInject { uint64_t w_addr, x_addr, y_addr; uint32_t cols; };
struct PCHCPostNorm { uint64_t res_addr, blk_addr, inj_addr, w_norm_addr, xn_addr; uint32_t H, hc; float inv_hc, eps; };
struct PCPleGate { uint64_t key_addr, val_addr, hid_addr, w_nk_addr, w_nq_addr, w_nc_addr, gated_addr, norm_addr; uint32_t H, hc; float eps; };
struct PCPleAdd { uint64_t res_addr, gated_addr, conv_addr; uint32_t N; };
struct PCShortConv { uint64_t x_addr, w_addr, state_addr, out_addr, ring_base_addr, ring_stride; uint32_t C, B, K, dil; };
struct PCGdnStep { uint64_t qkv_addr, a_addr, b_addr, A_log_addr, dt_bias_addr, state_addr, out_addr, ring_base_addr, ring_stride; uint32_t B, num_k_heads, num_v_heads, head_k_dim, head_v_dim; float eps; };
struct PCMtpCombine { uint64_t fc_e_addr, fc_h_addr, out_addr; uint32_t H; };
struct PCDfCapture     { uint64_t hc, out; uint32_t H, slot_idx, n_slots, B; };
struct PCDfRmsNorm     { uint64_t x, w, y; uint32_t H, B; float eps; };
struct PCDfGroupedConv { uint64_t x, c, b, r, y; uint32_t H, B, block_size, mode; };
struct PCDfQkNormRope  { uint64_t in_a, qn, kn, oq, ok, ov; uint32_t pos0, B, W_mask, mode; float eps, rope_theta; };
struct PCDfAttn        { uint64_t q, kb, vb, kc, vc, o; uint32_t anchor_pos, B, W; float scale; };
struct PCDfSwiGlu      { uint64_t gu, y; uint32_t I, B; };
struct PCDfTopK1       { uint64_t logits, ov, oi; uint32_t V, B; };
struct PCDfTopK2       { uint64_t iv, ii, ov, oi; uint32_t B; float multiplier; };
struct PCRMSNormGated { uint64_t x_addr, z_addr, w_addr, out_addr; uint32_t head_dim, num_heads; float eps; };
struct PCMoeRouter { uint64_t logits_addr, ids_addr, topw_addr; uint32_t E, K; };
struct PCMoeNVFP4 { uint64_t w_addr, s_addr, outer_addr, ids_addr, topw_addr, x_addr, out_addr; uint32_t rows, cols, mode; };
struct PCMoeGroup { uint64_t ids_addr, counts_addr, offsets_addr, pair_tok_addr, pair_k_addr; uint32_t B; };
struct PCMoeGemm { uint64_t w_addr, s_addr, outer_addr, counts_addr, offsets_addr, pair_tok_addr, pair_k_addr, x_addr, out_addr; uint32_t rows, cols, mode; };
struct PCMoeReduce { uint64_t y_exps_addr, weights_addr, out_addr; uint32_t dim; };
struct PCSharedExpert { uint64_t a_addr, b_addr, c_addr; uint32_t D, mode; };
struct PCQsaPrep { uint64_t qfull_addr, k_addr, v_addr, idx_k_addr, qn_addr, kn_addr, q_out_addr, g_out_addr, kc_addr, vc_addr, idx_raw_addr; uint32_t pos0, n_q, n_kv, D, rot_dim, idx_D; float eps, rope_theta; };
struct PCQsaPoolIdx { uint64_t raw_or_q_addr, pool_addr, norm_addr; uint32_t start_idx, n_idx_h, idx_D, rot_dim, mode; float eps, rope_theta; };
struct PCQsaIdxScore { uint64_t q_idx_addr, k_pool_addr, scores_addr; uint32_t pos0, n_pool_stride; };
struct PCQsaTopK512 { uint64_t scores_addr, sel_pools_addr; uint32_t pos0, n_pool_stride; };
struct PCHCDownSilu { uint64_t w_addr, s_addr, x_addr, y_addr; uint32_t rows, cols, B; float inv_hc; };
struct PCHCUpMix { uint64_t w_addr, s_addr, lo_addr, xn_addr, out_addr; uint32_t H, lr; float inv_hc; };
struct PCQsaAttn { uint64_t q_addr, gate_addr, kc_addr, vc_addr, sel_pools_addr, out_addr; uint32_t pos0, n_q, n_kv, n_sel_pools; float scale; };
struct PCQsaSplitK { uint64_t q_addr, kc_addr, vc_addr, sel_pools_addr, part_acc_addr, part_ml_addr; uint32_t pos0, n_q, n_kv, n_sel_pools, n_splits; float scale; };
struct PCQsaReduce { uint64_t part_acc_addr, part_ml_addr, gate_addr, out_addr; uint32_t n_splits; };

// ---- Vulkan context ----
struct GpuBuf {
    VkBuffer buf = 0;
    VkDeviceMemory mem = 0;
    VkDeviceSize size = 0;
    uint64_t addr = 0;
    void* mapped = nullptr;
};

struct Pipe {
    VkShaderModule mod = 0;
    VkPipelineLayout layout = 0;
    VkPipeline pipe = 0;
};

struct VkCtx {
    VkInstance inst = nullptr;
    VkPhysicalDevice phys = nullptr;
    VkDevice dev = nullptr;
    VkQueue queue = nullptr;
    uint32_t qfam = 0;
    VkCommandPool cmdp = 0;
    VkCommandBuffer cb = 0;
    VkCommandBuffer cb_next = 0;
    VkFence fence = 0;
    VkPipeline cur_pipe = 0;
    double last_submit_wait_us = 0.0;
    double last_host_prep_us = 0.0;
    VkQueryPool qp = 0;
    float ts_period_ns = 1.0f;
    VkPhysicalDeviceMemoryProperties mp{};
    std::string dev_name;

    Pipe p_matvec, p_mat_b, p_matvec_fp8, p_mat_fp8_b, p_mat_fp8_gemm, p_argmax1, p_argmax2;
    Pipe p_hc_norm, p_hc_pre, p_hc_post, p_hc_down_silu, p_hc_up_mix, p_hc_inj, p_hc_post_norm;
    Pipe p_ple_gate, p_ple_add;
    Pipe p_sconv, p_gdn, p_norm_gated;
    Pipe p_router, p_moe, p_moe_batch, p_moe_group, p_moe_gemm, p_moe_reduce, p_shared;
    Pipe p_qsa_prep, p_qsa_pool, p_qsa_score, p_qsa_topk, p_qsa_attn, p_qsa_splitk, p_qsa_reduce, p_mtp_combine;
    Pipe p_df_capture, p_df_rmsnorm, p_df_conv, p_df_qknorm, p_df_attn, p_df_swiglu, p_df_topk1, p_df_topk2;

    Pipe load_pipe(const std::string& spv_path, uint32_t pc_size) {
        std::string bin = read_file_str(spv_path);
        Pipe p{};
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bin.size(),
                                      (const uint32_t*)bin.data()};
        VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &p.mod));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &p.layout));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoLocal rss{VK_STYPE_REQUIRED_SUBGROUP_SIZE, nullptr, 64u};
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &rss, 0,
                                           VK_SHADER_STAGE_COMPUTE_BIT, p.mod, "main", nullptr};
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, p.layout, 0, -1};
        VK_CHECK(vkCreateComputePipelines(dev, 0, 1, &cpci, nullptr, &p.pipe));
        return p;
    }

    void init(const std::string& shader_dir) {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "qwen4_vk", 1, "qwen4_vk", 1,
                             VK_MAKE_API_VERSION(0, 1, 3, 0)};
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
        VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t nd = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(inst, &nd, nullptr));
        if (nd == 0) { std::fprintf(stderr, "No Vulkan physical devices\n"); std::exit(1); }
        std::vector<VkPhysicalDevice> devs(nd);
        VK_CHECK(vkEnumeratePhysicalDevices(inst, &nd, devs.data()));
        phys = devs[0];
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == 2) { phys = d; dev_name = p.deviceName; ts_period_ns = p.limits.timestampPeriod; break; }
        }
        if (dev_name.empty()) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(phys, &p);
            dev_name = p.deviceName; ts_period_ns = p.limits.timestampPeriod;
        }
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);

        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs.data());
        for (uint32_t i = 0; i < nqf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
        }

        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
        vkGetPhysicalDeviceFeatures2(phys, &f2);

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &prio};
        VkPhysicalDeviceCooperativeMatrixFeaturesLocal encm{VK_STYPE_COOP_MAT_FEATURES, nullptr, VK_TRUE, VK_FALSE};
        VkPhysicalDeviceSubgroupSizeControlFeaturesLocal ensg{VK_STYPE_SUBGROUP_SIZE_CONTROL_FEATURES, &encm, VK_TRUE, VK_FALSE};
        VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &ensg};
        en12.bufferDeviceAddress = VK_TRUE;
        en12.shaderFloat16 = f12.shaderFloat16;
        en12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
        en12.shaderInt8 = f12.shaderInt8;
        en12.scalarBlockLayout = f12.scalarBlockLayout;
        en12.vulkanMemoryModel = f12.vulkanMemoryModel;
        en12.vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope;
        VkPhysicalDeviceVulkan11Features en11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &en12};
        en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;

        const char* dev_exts[] = {"VK_KHR_cooperative_matrix"};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &en11, 0, 1, &qci, 0, nullptr, 1, dev_exts, &f2.features};
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
        VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdp));
        VkCommandBuffer cbs[2]{};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdp,
                                         VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cbs));
        cb = cbs[0]; cb_next = cbs[1];
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2048, 0};
        VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));

        p_matvec     = load_pipe(shader_dir + "/matvec_bf16.spv", sizeof(PCMatvec));
        p_mat_b      = load_pipe(shader_dir + "/mat_bf16_batch.spv", sizeof(PCMatBatch));
        p_matvec_fp8 = load_pipe(shader_dir + "/matvec_fp8.spv", sizeof(PCMatvecFP8));
        p_mat_fp8_b    = load_pipe(shader_dir + "/mat_fp8_batch.spv", sizeof(PCMatBatchFP8));
        p_mat_fp8_gemm = load_pipe(shader_dir + "/mat_fp8_gemm.spv", sizeof(PCMatBatchFP8));
        p_argmax1    = load_pipe(shader_dir + "/argmax_stage1.spv", sizeof(PCArgmax1));
        p_argmax2    = load_pipe(shader_dir + "/argmax_stage2.spv", sizeof(PCArgmax2));
        p_hc_norm    = load_pipe(shader_dir + "/hc_norm.spv", sizeof(PCHCNorm));
        p_hc_pre     = load_pipe(shader_dir + "/hc_pre_gate.spv", sizeof(PCHCPreGate));
        p_hc_post      = load_pipe(shader_dir + "/hc_post_combine.spv", sizeof(PCHCPostCombine));
        p_hc_down_silu = load_pipe(shader_dir + "/hc_down_silu_fp8.spv", sizeof(PCHCDownSilu));
        p_hc_up_mix    = load_pipe(shader_dir + "/hc_up_mix_fp8.spv", sizeof(PCHCUpMix));
        p_hc_inj       = load_pipe(shader_dir + "/hc_inject_bf16.spv", sizeof(PCHCInject));
        p_hc_post_norm = load_pipe(shader_dir + "/hc_post_norm.spv", sizeof(PCHCPostNorm));
        p_ple_gate   = load_pipe(shader_dir + "/ple_gate.spv", sizeof(PCPleGate));
        p_ple_add    = load_pipe(shader_dir + "/ple_add.spv", sizeof(PCPleAdd));
        p_sconv      = load_pipe(shader_dir + "/short_conv_dilated.spv", sizeof(PCShortConv));
        p_gdn        = load_pipe(shader_dir + "/gdn_step.spv", sizeof(PCGdnStep));
        p_norm_gated = load_pipe(shader_dir + "/rmsnorm_gated.spv", sizeof(PCRMSNormGated));
        p_router     = load_pipe(shader_dir + "/moe_router.spv", sizeof(PCMoeRouter));
        p_moe        = load_pipe(shader_dir + "/moe_nvfp4_matvec.spv", sizeof(PCMoeNVFP4));
        p_moe_group  = load_pipe(shader_dir + "/moe_group_batch.spv", sizeof(PCMoeGroup));
        p_moe_batch  = load_pipe(shader_dir + "/moe_nvfp4_batch.spv", sizeof(PCMoeGemm));
        p_moe_gemm   = load_pipe(shader_dir + "/moe_nvfp4_gemm.spv", sizeof(PCMoeGemm));
        p_moe_reduce = load_pipe(shader_dir + "/moe_reduce_batch.spv", sizeof(PCMoeReduce));
        p_shared     = load_pipe(shader_dir + "/shared_expert.spv", sizeof(PCSharedExpert));
        p_qsa_prep   = load_pipe(shader_dir + "/qsa_prep.spv", sizeof(PCQsaPrep));
        p_qsa_pool   = load_pipe(shader_dir + "/qsa_pool_idx.spv", sizeof(PCQsaPoolIdx));
        p_qsa_score  = load_pipe(shader_dir + "/qsa_indexer_score.spv", sizeof(PCQsaIdxScore));
        p_qsa_topk   = load_pipe(shader_dir + "/qsa_topk512.spv", sizeof(PCQsaTopK512));
        p_qsa_attn   = load_pipe(shader_dir + "/qsa_attn.spv", sizeof(PCQsaAttn));
        p_qsa_splitk = load_pipe(shader_dir + "/qsa_attn_splitk.spv", sizeof(PCQsaSplitK));
        p_qsa_reduce  = load_pipe(shader_dir + "/qsa_attn_reduce.spv", sizeof(PCQsaReduce));
        p_mtp_combine = load_pipe(shader_dir + "/mtp_combine_eh.spv", sizeof(PCMtpCombine));
        p_df_capture  = load_pipe(shader_dir + "/df_capture_hc_mean.spv", sizeof(PCDfCapture));
        p_df_rmsnorm  = load_pipe(shader_dir + "/df_rmsnorm.spv", sizeof(PCDfRmsNorm));
        p_df_conv     = load_pipe(shader_dir + "/df_grouped_conv.spv", sizeof(PCDfGroupedConv));
        p_df_qknorm   = load_pipe(shader_dir + "/df_qk_norm_rope.spv", sizeof(PCDfQkNormRope));
        p_df_attn     = load_pipe(shader_dir + "/df_attn.spv", sizeof(PCDfAttn));
        p_df_swiglu   = load_pipe(shader_dir + "/df_swiglu.spv", sizeof(PCDfSwiGlu));
        p_df_topk1    = load_pipe(shader_dir + "/df_topk16_stage1.spv", sizeof(PCDfTopK1));
        p_df_topk2    = load_pipe(shader_dir + "/df_topk16_stage2.spv", sizeof(PCDfTopK2));
    }

    int find_mem_opt(uint32_t bits, VkFlags req) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return (int)i;
        return -1;
    }
    uint32_t find_mem(uint32_t bits, VkFlags req) {
        int idx = find_mem_opt(bits, req);
        if (idx < 0) { std::fprintf(stderr, "No Vulkan memory type\n"); std::exit(1); }
        return (uint32_t)idx;
    }

    GpuBuf alloc(VkDeviceSize sz, VkFlags mem_flags, bool map_it = false, bool prefer_cached = false) {
        GpuBuf g{};
        g.size = align_up(std::max<VkDeviceSize>(sz, 16), 16);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, g.size,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &g.buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, g.buf, &mr);
        int mem_idx = -1;
        if (prefer_cached) mem_idx = find_mem_opt(mr.memoryTypeBits, mem_flags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mem_idx < 0) mem_idx = (int)find_mem(mr.memoryTypeBits, mem_flags);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, (uint32_t)mem_idx};
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &g.mem));
        VK_CHECK(vkBindBufferMemory(dev, g.buf, g.mem, 0));
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, g.buf};
        g.addr = vkGetBufferDeviceAddress(dev, &bdai);
        if (map_it) VK_CHECK(vkMapMemory(dev, g.mem, 0, g.size, 0, &g.mapped));
        return g;
    }

    void free_buf(GpuBuf& g) {
        if (g.mapped) vkUnmapMemory(dev, g.mem);
        if (g.buf) vkDestroyBuffer(dev, g.buf, nullptr);
        if (g.mem) vkFreeMemory(dev, g.mem, nullptr);
        g = {};
    }

    void begin_cmd() {
        cur_pipe = 0;
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    }

    void submit_async(VkCommandBuffer cmd) {
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    }
    void wait_fence() {
        auto ts0 = std::chrono::steady_clock::now();
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        last_submit_wait_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
    }
    void end_submit_wait() {
        VK_CHECK(vkEndCommandBuffer(cb));
        auto ts0 = std::chrono::steady_clock::now();
        submit_async(cb);
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        last_submit_wait_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
    }

    void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void transfer_barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void compute_to_transfer_barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT, 0x00000800u};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void transfer_to_host_barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_TRANSFER_WRITE_BIT, 0x00002000u};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, 0x00004000u,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    template <typename PC>
    void dispatch(const Pipe& p, const PC& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        if (cur_pipe != p.pipe) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            cur_pipe = p.pipe;
        }
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(cb, gx, gy, gz);
    }

    void linear_fp8(const Fp8W& m, uint64_t x_addr, uint64_t y_addr, uint32_t rows, uint32_t cols, uint32_t B) {
        uint32_t gx = (rows + 3u) / 4u;
        if (B == 1) {
            dispatch(p_matvec_fp8, PCMatvecFP8{m.w, m.s, x_addr, y_addr, rows, cols}, gx, 1, 1);
        } else if (B >= 32 && (cols % 32u == 0u)) {
            dispatch(p_mat_fp8_gemm, PCMatBatchFP8{m.w, m.s, x_addr, y_addr, rows, cols, B}, (rows + 63u) / 64u, (B + 63u) / 64u, 1);
        } else {
            dispatch(p_mat_fp8_b, PCMatBatchFP8{m.w, m.s, x_addr, y_addr, rows, cols, B}, gx, (B + 7u) / 8u, 1);
        }
    }

    void linear_bf16(uint64_t w_addr, uint64_t x_addr, uint64_t y_addr, uint32_t rows, uint32_t cols, uint32_t B) {
        uint32_t gx = (rows + 7u) / 8u;
        if (B == 1) {
            dispatch(p_matvec, PCMatvec{w_addr, x_addr, y_addr, rows, cols}, gx, 1, 1);
        } else {
            dispatch(p_mat_b, PCMatBatch{w_addr, x_addr, y_addr, rows, cols, B}, gx, (B + 7u) / 8u, 1);
        }
    }

    void upload_file_region(int fd, uint64_t file_off, uint64_t bytes, GpuBuf& dst, uint64_t dst_off, GpuBuf& stg) {
        uint64_t done = 0;
        while (done < bytes) {
            uint64_t chunk = std::min<uint64_t>(bytes - done, stg.size);
            ssize_t n = pread(fd, stg.mapped, chunk, (off_t)(file_off + done));
            if (n != (ssize_t)chunk) { std::fprintf(stderr, "pread failed\n"); std::exit(1); }
            begin_cmd();
            VkBufferCopy cp{0, dst_off + done, chunk};
            vkCmdCopyBuffer(cb, stg.buf, dst.buf, 1, &cp);
            end_submit_wait();
            done += chunk;
        }
    }
};

// ---- FP8 E4M3FN CPU LUT for Engram PLE lookup ----
static float g_e4m3_lut[256];
static void init_e4m3_lut() {
    for (uint32_t code = 0; code < 256; ++code) {
        uint32_t sign = (code & 0x80u) << 24;
        uint32_t exp  = (code & 0x7Fu) >> 3;
        uint32_t man  = code & 7u;
        float v = 0.0f;
        if (exp == 15u && man == 7u) {
            v = 0.0f;
        } else if (exp != 0u) {
            uint32_t bits = sign | ((exp + 120u) << 23) | (man << 20);
            std::memcpy(&v, &bits, 4);
        } else {
            v = (float)man * (1.0f / 512.0f);
            if (code & 0x80u) v = -v;
        }
        g_e4m3_lut[code] = v;
    }
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- Qwen4 Model & Engine ----
struct LayerAddrs {
    bool is_linear = true;
    int qsa_idx = -1;
    int gdn_idx = -1;
    // HC
    uint64_t ahc_norm, ahc_inject; Fp8W ahc_down, ahc_up;
    uint64_t mhc_norm, mhc_inject; Fp8W mhc_down, mhc_up;
    // PLE (only on ple_layer)
    Fp8W ple_key, ple_value; uint64_t ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    // GDN
    Fp8W gdn_qkv, gdn_z, gdn_out; uint64_t gdn_a, gdn_b, gdn_conv1d, gdn_A_log, gdn_dt_bias, gdn_norm;
    // QSA
    Fp8W q_proj, k_proj, v_proj, o_proj; uint64_t q_norm, k_norm;
    uint64_t idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
    // MoE + Shared
    uint64_t moe_gate, sh_gate; Fp8W sh_w13, sh_w2;
    uint64_t w13_q, w13_s, w13_o, w2_q, w2_s, w2_o;
};

struct QsaCacheLayer {
    GpuBuf buf;
    uint64_t k_addr = 0;
    uint64_t v_addr = 0;
    uint64_t idx_raw_addr = 0;
    uint64_t idx_pool_addr = 0;
    uint64_t k_bytes = 0, v_bytes = 0, idx_raw_bytes = 0, idx_pool_bytes = 0;
};

struct Qwen4Engine {
    VkCtx vk;
    // Config
    uint32_t H = 2048, V = 248320, L = 40, hc = 4, hc_lr = 256;
    uint32_t n_q = 16, n_kv = 2, head_dim = 256, rot_dim = 64;
    uint32_t idx_n_h = 4, idx_D = 128, idx_comp = 4, idx_budget = 2048;
    uint32_t gdn_nk = 16, gdn_nv = 32, gdn_dk = 128, gdn_dv = 128, gdn_kconv = 4;
    uint32_t E = 256, top_k = 8, moe_I = 512, sh_I = 512;
    uint32_t ple_layer = 1, ple_ngram = 3, ple_hpn = 8, ple_kconv = 4, ple_row_dim = 128;
    uint32_t eos_id = 248044;
    float eps = 1e-6f, rope_theta = 10000000.0f, ple_scale = 1.0f;
    std::vector<uint64_t> ple_mults;
    std::vector<uint32_t> ple_offsets, ple_vocabs;

    uint32_t max_ctx = 524288;
    uint32_t max_pools = 65536;
    uint32_t n_gdn = 0, n_qsa = 0;

    // CPU mmap tables
    int emb_fd = -1, eng_fd = -1;
    size_t emb_sz = 0, eng_sz = 0;
    const uint16_t* emb_ptr = nullptr;
    const uint8_t*  eng_ptr = nullptr;

    // GPU weight buffers
    GpuBuf dense_buf;
    std::vector<GpuBuf> moe_layer_bufs;
    Fp8W lm_head_w, hc_head_down, hc_head_up; uint64_t hc_head_norm = 0;
    std::vector<LayerAddrs> layers;

    // GPU KV & recurrent state buffers
    std::vector<QsaCacheLayer> qsa_caches;
    GpuBuf state_buf;
    std::vector<uint64_t> gdn_conv_addrs, gdn_ssm_addrs;
    uint64_t ple_conv_state_addr = 0;
    uint64_t gdn_conv_bytes = 0, gdn_ssm_bytes = 0, ple_conv_bytes = 0;

    // GPU scratch + host IO
    GpuBuf scratch_buf, host_io;
    // Scratch sub-addresses
    uint64_t s_res_hc, s_xn, s_hc_lo, s_hc_gate, s_hc_inj, s_mixed, s_blk_out;
    uint64_t s_ple_emb, s_ple_key, s_ple_val, s_ple_gated, s_ple_norm, s_ple_conv;
    uint64_t s_gdn_qkv, s_gdn_qkv_c, s_gdn_z, s_gdn_a, s_gdn_b, s_gdn_y, s_gdn_yn;
    uint64_t s_qfull, s_q, s_qgate, s_k, s_v, s_idx_q, s_idx_k, s_attn_out;
    uint64_t s_moe_logits, s_moe_ids, s_moe_topw, s_moe_mid, s_moe_raw, s_moe_cnt, s_moe_off, s_moe_ptok, s_moe_pk, s_sh_gate, s_sh_w13, s_sh_mid, s_sh_out;
    uint64_t s_logits, s_am_val, s_am_idx, s_idx_scores, s_sel_pools, s_part_acc, s_part_ml;
    // Host-visible IO sub-offsets
    uint64_t h_emb_off, h_ple_off, h_idx_scores_off, h_sel_pools_off, h_argmax_off, h_logits_off;

    // Speculative decoding mode: "auto", "dflash2", "mtp", "none"
    std::string spec_type = "auto";
    // MTP 1-layer speculative decoding (optional, auto-loaded if mtp.bin exists)
    bool has_mtp = false;
    uint32_t spec_k = 3;

    // DFlash2 5-layer speculative drafter (block_size=8, sliding_window=2048)
    bool has_dflash2 = false;
    bool df_kv_valid = true;
    uint32_t df_n_layers = 5, df_I = 6144, df_nq = 16, df_nkv = 2, df_hd = 128;
    uint32_t df_W = 2048, df_block = 8, df_mask_tok = 248077, df_rank = 256, df_topk = 16;
    float df_eps = 1e-6f, df_rope_theta = 1e7f, df_out_mult = 1.0f;
    std::vector<uint32_t> df_target_layers;
    GpuBuf df_gpu_buf, df_kv_buf, df_scratch_buf;
    int df_cb_fd = -1;
    const uint16_t* df_cb_mmap = nullptr;
    size_t df_cb_size = 0;
    const uint16_t* df_hproj_ptr = nullptr;
    const uint16_t* df_pred_cb = nullptr;
    const uint16_t* df_succ_cb = nullptr;
    Fp8W df_fc;
    uint64_t df_hidden_norm = 0, df_norm = 0;
    struct DfLayer {
        uint64_t input_ln, post_ln, q_norm, k_norm;
        Fp8W qkv_proj, kv_proj, o_proj, gate_up_proj, down_proj;
        uint64_t attn_conv_base, mlp_conv_base;
        Fp8W attn_conv_proj, mlp_conv_proj;
        uint64_t kv_k, kv_v;
    };
    std::vector<DfLayer> df_layers;
    uint64_t s_df_feats = 0, s_df_ctx = 0, s_df_kv_tmp = 0;
    uint64_t s_df_x = 0, s_df_h = 0, s_df_hc = 0, s_df_conv_c = 0;
    uint64_t s_df_qkv = 0, s_df_q = 0, s_df_kb = 0, s_df_vb = 0, s_df_ao = 0;
    uint64_t s_df_gu = 0, s_df_mid = 0;
    uint64_t s_df_t1v = 0, s_df_t1i = 0, s_df_t2v = 0, s_df_t2i = 0;
    uint64_t h_df_emb_off = 0, h_df_h_off = 0, h_df_t2v_off = 0, h_df_t2i_off = 0;
    GpuBuf mtp_buf;
    QsaCacheLayer mtp_cache;
    GpuBuf state_ring_buf; // 4 x state_buf.size for O(1) rollback
    uint64_t mtp_enorm = 0, mtp_hnorm = 0, mtp_hc_head_norm = 0;
    Fp8W mtp_fc_emb, mtp_fc_hid, mtp_hc_head_down, mtp_hc_head_up;
    LayerAddrs mtp_layer{};
    uint64_t s_mtp_h_save = 0, s_mtp_h_cur = 0, s_mtp_h_next = 0;
    uint64_t s_mtp_e = 0, s_mtp_en = 0, s_mtp_hn = 0, s_mtp_fce = 0, s_mtp_fch = 0;
    std::vector<uint64_t> gc_offs_v, gs_offs_v;
    uint64_t pc_off_v = 0;

    // Sequence state
    std::vector<uint32_t> state_tokens;
    struct StateCheckpoint {
        std::vector<uint32_t> tokens; // length always multiple of 4
        std::vector<uint8_t> state;   // snapshot of state_buf (~63 MiB)
    };
    std::vector<StateCheckpoint> ckpts;
    static constexpr size_t MAX_CKPTS = 12;
    GpuBuf staging_kv; // 64 MiB staging for save/restore slot
    // Profiler state (active only during action=="profile")
    bool has_prerecorded = false;
    uint32_t pre_pos0 = 0;
    bool pre_copy_logits = false;
    bool prof_active = false;
    uint32_t prof_q = 0;
    uint32_t prof_total_q0 = 0, prof_total_q1 = 0;
    std::vector<std::pair<std::string, std::pair<uint32_t, uint32_t>>> prof_spans;
    uint32_t prof_mark() {
        if (!prof_active || prof_q >= 2048) return 0;
        uint32_t id = prof_q++;
        vkCmdWriteTimestamp(vk.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.qp, id);
        return id;
    }
    void prof_span(const char* name, uint32_t q0, uint32_t q1) {
        if (prof_active && q1 > q0) prof_spans.push_back({name, {q0, q1}});
    }

    void init(const std::string& model_dir, const std::string& shader_dir, uint32_t max_ctx_in) {
        init_e4m3_lut();
        max_ctx = max_ctx_in;
        max_pools = max_ctx / 4;
        vk.init(shader_dir);

        JsonVal meta = parse_json_str(read_file_str(model_dir + "/meta.json"));
        H = (uint32_t)meta.get("hidden_size")->as_int();
        V = (uint32_t)meta.get("vocab_size")->as_int();
        L = (uint32_t)meta.get("num_layers")->as_int();
        hc = (uint32_t)meta.get("hc_count")->as_int();
        hc_lr = (uint32_t)meta.get("hc_lowrank")->as_int();
        eps = (float)meta.get("rms_norm_eps")->as_double(1e-6);
        eos_id = (uint32_t)meta.get("eos_token_id")->as_int(248044);
        n_q = (uint32_t)meta.get("num_attention_heads")->as_int();
        n_kv = (uint32_t)meta.get("num_key_value_heads")->as_int();
        head_dim = (uint32_t)meta.get("head_dim")->as_int();
        rot_dim = (uint32_t)std::llround(head_dim * meta.get("partial_rotary_factor")->as_double(0.25));
        rope_theta = (float)meta.get("rope_theta")->as_double(1e7);
        idx_n_h = (uint32_t)meta.get("indexer_n_heads")->as_int();
        idx_D = (uint32_t)meta.get("indexer_head_dim")->as_int();
        idx_comp = (uint32_t)meta.get("indexer_compress_ratio")->as_int();
        idx_budget = (uint32_t)meta.get("indexer_budget")->as_int();
        gdn_nk = (uint32_t)meta.get("linear_num_key_heads")->as_int();
        gdn_nv = (uint32_t)meta.get("linear_num_value_heads")->as_int();
        gdn_dk = (uint32_t)meta.get("linear_key_head_dim")->as_int();
        gdn_dv = (uint32_t)meta.get("linear_value_head_dim")->as_int();
        gdn_kconv = (uint32_t)meta.get("linear_conv_kernel_dim")->as_int();
        E = (uint32_t)meta.get("num_experts")->as_int();
        top_k = (uint32_t)meta.get("num_experts_per_tok")->as_int();
        moe_I = (uint32_t)meta.get("moe_intermediate_size")->as_int();
        sh_I = (uint32_t)meta.get("shared_expert_intermediate_size")->as_int();
        ple_layer = (uint32_t)meta.get("ple_layer")->as_int();
        ple_ngram = (uint32_t)meta.get("ple_ngram_size")->as_int();
        ple_hpn = (uint32_t)meta.get("ple_heads_per_ngram")->as_int();
        ple_kconv = (uint32_t)meta.get("ple_conv_kernel_size")->as_int();
        ple_row_dim = (uint32_t)meta.get("ple_row_dim")->as_int();
        ple_scale = (float)meta.get("ple_scale")->as_double(1.0);
        for (const auto& x : meta.get("ple_multipliers")->arr) ple_mults.push_back((uint64_t)x.as_int());
        for (const auto& x : meta.get("ple_head_offsets")->arr) ple_offsets.push_back((uint32_t)x.as_int());
        for (const auto& x : meta.get("ple_head_vocab_sizes")->arr) ple_vocabs.push_back((uint32_t)x.as_int());

        // 1. mmap CPU tables (embed_bf16.bin & engram_fp8.bin)
        auto mmap_ro = [](const std::string& p, int& fd, size_t& sz) -> const void* {
            fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) { perror(p.c_str()); std::exit(1); }
            struct stat st{}; fstat(fd, &st); sz = (size_t)st.st_size;
            void* ptr = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
            if (ptr == MAP_FAILED) { perror("mmap"); std::exit(1); }
            return ptr;
        };
        emb_ptr = (const uint16_t*)mmap_ro(model_dir + "/embed_bf16.bin", emb_fd, emb_sz);
        eng_ptr = (const uint8_t*) mmap_ro(model_dir + "/engram_fp8.bin", eng_fd, eng_sz);
        madvise((void*)eng_ptr, eng_sz, MADV_RANDOM);

        // 2. Upload dense_bf16.bin
        GpuBuf stg = vk.alloc(256ull * 1024 * 1024, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        uint64_t dense_size = (uint64_t)meta.get("dense_fp8_size")->as_int();
        dense_buf = vk.alloc(dense_size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        {
            int fd = ::open((model_dir + "/dense_fp8.bin").c_str(), O_RDONLY);
            if (fd < 0) { perror("dense_bf16.bin"); std::exit(1); }
            vk.upload_file_region(fd, 0, dense_size, dense_buf, 0, stg);
            ::close(fd);
        }

        const JsonVal* dm = meta.get("dense_fp8_map");
        auto daddr = [&](const std::string& k) -> uint64_t {
            const JsonVal* v = dm->get(k);
            if (!v) { std::fprintf(stderr, "Missing dense key: %s\n", k.c_str()); std::exit(1); }
            return dense_buf.addr + (uint64_t)v->arr[0].as_int();
        };
        auto fp8w = [&](const std::string& k) -> Fp8W { return Fp8W{daddr(k), daddr(k + ".scale")}; };
        lm_head_w    = fp8w("lm_head");
        hc_head_norm = daddr("hc_head_norm");
        hc_head_down = fp8w("hc_head_down");
        hc_head_up   = fp8w("hc_head_up");

        // 3. Upload moe_nvfp4.bin per-layer (40 buffers x ~432 MiB -> avoids any 4 GiB VkBuffer limit)
        const JsonVal* mm = meta.get("moe_map");
        int moe_fd = ::open((model_dir + "/moe_nvfp4.bin").c_str(), O_RDONLY);
        if (moe_fd < 0) { perror("moe_nvfp4.bin"); std::exit(1); }
        moe_layer_bufs.resize(L);
        layers.resize(L);
        const auto& ltypes = meta.get("layer_types")->arr;

        for (uint32_t il = 0; il < L; ++il) {
            LayerAddrs& la = layers[il];
            std::string p = "L" + std::to_string(il) + ".";
            la.is_linear = (ltypes[il].as_str() == "linear_attention");
            if (la.is_linear) la.gdn_idx = (int)(n_gdn++);
            else la.qsa_idx = (int)(n_qsa++);

            la.ahc_norm = daddr(p + "ahc_norm"); la.ahc_down = fp8w(p + "ahc_down");
            la.ahc_up   = fp8w(p + "ahc_up");   la.ahc_inject = daddr(p + "ahc_inject");
            la.mhc_norm = daddr(p + "mhc_norm"); la.mhc_down = fp8w(p + "mhc_down");
            la.mhc_up   = fp8w(p + "mhc_up");   la.mhc_inject = daddr(p + "mhc_inject");

            if (il == ple_layer) {
                la.ple_key = fp8w(p + "ple_key"); la.ple_value = fp8w(p + "ple_value");
                la.ple_norm_key = daddr(p + "ple_norm_key"); la.ple_norm_query = daddr(p + "ple_norm_query");
                la.ple_norm_conv = daddr(p + "ple_norm_conv"); la.ple_conv1d = daddr(p + "ple_conv1d");
            }
            if (la.is_linear) {
                la.gdn_qkv = fp8w(p + "gdn_qkv"); la.gdn_z = fp8w(p + "gdn_z");
                la.gdn_a = daddr(p + "gdn_a"); la.gdn_b = daddr(p + "gdn_b");
                la.gdn_conv1d = daddr(p + "gdn_conv1d"); la.gdn_A_log = daddr(p + "gdn_A_log");
                la.gdn_dt_bias = daddr(p + "gdn_dt_bias"); la.gdn_norm = daddr(p + "gdn_norm");
                la.gdn_out = fp8w(p + "gdn_out");
            } else {
                la.q_proj = fp8w(p + "q_proj"); la.k_proj = fp8w(p + "k_proj");
                la.v_proj = fp8w(p + "v_proj"); la.o_proj = fp8w(p + "o_proj");
                la.q_norm = daddr(p + "q_norm"); la.k_norm = daddr(p + "k_norm");
                la.idx_q_proj = daddr(p + "idx_q_proj"); la.idx_k_proj = daddr(p + "idx_k_proj");
                la.idx_q_norm = daddr(p + "idx_q_norm"); la.idx_k_norm = daddr(p + "idx_k_norm");
            }
            la.moe_gate = daddr(p + "moe_gate");
            la.sh_gate  = daddr(p + "sh_gate");
            la.sh_w13   = fp8w(p + "sh_w13");
            la.sh_w2    = fp8w(p + "sh_w2");

            // Load layer MoE NVFP4 slice
            uint64_t f0 = (uint64_t)mm->get(p + "w13_q")->arr[0].as_int();
            const JsonVal* last = mm->get(p + "w2_o");
            uint64_t f1 = (uint64_t)last->arr[0].as_int() + (uint64_t)last->arr[1].as_int();
            uint64_t lbytes = f1 - f0;
            moe_layer_bufs[il] = vk.alloc(lbytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk.upload_file_region(moe_fd, f0, lbytes, moe_layer_bufs[il], 0, stg);
            auto maddr = [&](const std::string& k) -> uint64_t {
                return moe_layer_bufs[il].addr + ((uint64_t)mm->get(k)->arr[0].as_int() - f0);
            };
            la.w13_q = maddr(p + "w13_q"); la.w13_s = maddr(p + "w13_s"); la.w13_o = maddr(p + "w13_o");
            la.w2_q  = maddr(p + "w2_q");  la.w2_s  = maddr(p + "w2_s");  la.w2_o  = maddr(p + "w2_o");
        }
        ::close(moe_fd);
        vk.free_buf(stg);

        // 4. Allocate 256k FP16 KV + Indexer cache (10 QSA layers)
        qsa_caches.resize(n_qsa);
        for (uint32_t q = 0; q < n_qsa; ++q) {
            QsaCacheLayer& qc = qsa_caches[q];
            qc.k_bytes = (uint64_t)max_ctx * n_kv * head_dim * 1ull;
            qc.v_bytes = qc.k_bytes;
            qc.idx_raw_bytes  = 512ull * idx_D * 2ull;
            qc.idx_pool_bytes = (uint64_t)max_pools * idx_D * 2ull;
            uint64_t off = 0;
            uint64_t o_k = off; off = align_up(off + qc.k_bytes, 256);
            uint64_t o_v = off; off = align_up(off + qc.v_bytes, 256);
            uint64_t o_r = off; off = align_up(off + qc.idx_raw_bytes, 256);
            uint64_t o_p = off; off = align_up(off + qc.idx_pool_bytes, 256);
            qc.buf = vk.alloc(off, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            qc.k_addr = qc.buf.addr + o_k;
            qc.v_addr = qc.buf.addr + o_v;
            qc.idx_raw_addr  = qc.buf.addr + o_r;
            qc.idx_pool_addr = qc.buf.addr + o_p;
        }

        // 5. Allocate recurrent states (30 GDN conv+SSM + 1 PLE conv)
        uint32_t qkv_dim = gdn_nk * gdn_dk * 2 + gdn_nv * gdn_dv; // 8192
        gdn_conv_bytes = (uint64_t)qkv_dim * (gdn_kconv - 1) * 4ull;
        gdn_ssm_bytes  = (uint64_t)gdn_nv * gdn_dk * gdn_dv * 4ull;
        ple_conv_bytes = (uint64_t)(hc * H) * ((ple_kconv - 1) * ple_ngram) * 4ull;
        uint64_t st_off = 0;
        gdn_conv_addrs.resize(n_gdn);
        gdn_ssm_addrs.resize(n_gdn);
        gc_offs_v.resize(n_gdn); gs_offs_v.resize(n_gdn); auto& gc_offs = gc_offs_v; auto& gs_offs = gs_offs_v;
        for (uint32_t g = 0; g < n_gdn; ++g) {
            gc_offs[g] = st_off; st_off = align_up(st_off + gdn_conv_bytes, 256);
            gs_offs[g] = st_off; st_off = align_up(st_off + gdn_ssm_bytes, 256);
        }
        uint64_t pc_off = st_off; pc_off_v = pc_off; st_off = align_up(st_off + ple_conv_bytes, 256);
        state_buf = vk.alloc(st_off, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        for (uint32_t g = 0; g < n_gdn; ++g) {
            gdn_conv_addrs[g] = state_buf.addr + gc_offs[g];
            gdn_ssm_addrs[g]  = state_buf.addr + gs_offs[g];
        }
        ple_conv_state_addr = state_buf.addr + pc_off;

        // 6. Allocate scratch buffer (for MAX_BATCH = 64)
        uint64_t sc = 0;
        auto sub = [&](uint64_t bytes) -> uint64_t {
            uint64_t r = sc; sc = align_up(sc + bytes, 256); return r;
        };
        uint64_t o_res_hc   = sub((uint64_t)MAX_BATCH * hc * H * 4);
        uint64_t o_xn       = sub((uint64_t)MAX_BATCH * hc * H * 4);
        uint64_t o_hc_lo    = sub((uint64_t)MAX_BATCH * hc_lr * 4);
        uint64_t o_hc_gate  = sub((uint64_t)MAX_BATCH * hc * H * 4);
        uint64_t o_hc_inj   = sub((uint64_t)MAX_BATCH * hc * 4);
        uint64_t o_mixed    = sub((uint64_t)MAX_BATCH * H * 4);
        uint64_t o_blk_out  = sub((uint64_t)MAX_BATCH * H * 4);
        uint64_t o_ple_emb  = sub((uint64_t)MAX_BATCH * H * 4);
        uint64_t o_ple_key  = sub((uint64_t)MAX_BATCH * hc * H * 4);
        uint64_t o_ple_val  = sub((uint64_t)MAX_BATCH * H * 4);
        uint64_t o_ple_g    = sub((uint64_t)MAX_BATCH * hc * H * 4);
        uint64_t o_ple_n    = sub((uint64_t)MAX_BATCH * hc * H * 4);
        uint64_t o_ple_c    = sub((uint64_t)MAX_BATCH * hc * H * 4);
        uint64_t o_gqkv     = sub((uint64_t)MAX_BATCH * qkv_dim * 4);
        uint64_t o_gqkv_c   = sub((uint64_t)MAX_BATCH * qkv_dim * 4);
        uint64_t o_gz       = sub((uint64_t)MAX_BATCH * gdn_nv * gdn_dv * 4);
        uint64_t o_ga       = sub((uint64_t)MAX_BATCH * gdn_nv * 4);
        uint64_t o_gb       = sub((uint64_t)MAX_BATCH * gdn_nv * 4);
        uint64_t o_gy       = sub((uint64_t)MAX_BATCH * gdn_nv * gdn_dv * 4);
        uint64_t o_gyn      = sub((uint64_t)MAX_BATCH * gdn_nv * gdn_dv * 4);
        uint64_t o_qfull    = sub((uint64_t)MAX_BATCH * n_q * 2 * head_dim * 4);
        uint64_t o_q        = sub((uint64_t)MAX_BATCH * n_q * head_dim * 4);
        uint64_t o_qgate    = sub((uint64_t)MAX_BATCH * n_q * head_dim * 4);
        uint64_t o_k        = sub((uint64_t)MAX_BATCH * n_kv * head_dim * 4);
        uint64_t o_v        = sub((uint64_t)MAX_BATCH * n_kv * head_dim * 4);
        uint64_t o_iq       = sub((uint64_t)MAX_BATCH * idx_n_h * idx_D * 4);
        uint64_t o_ik       = sub((uint64_t)MAX_BATCH * idx_D * 4);
        uint64_t o_aout     = sub((uint64_t)MAX_BATCH * n_q * head_dim * 4);
        uint64_t o_mlog     = sub((uint64_t)MAX_BATCH * E * 4);
        uint64_t o_mids     = sub((uint64_t)MAX_BATCH * top_k * 4);
        uint64_t o_mtw      = sub((uint64_t)MAX_BATCH * top_k * 4);
        uint64_t o_mmid     = sub((uint64_t)MAX_BATCH * top_k * moe_I * 4);
        uint64_t o_mraw     = sub((uint64_t)MAX_BATCH * top_k * H * 4);
        uint64_t o_mcnt     = sub(256 * 4);
        uint64_t o_moff     = sub(512 * 4);
        uint64_t o_mptok    = sub((uint64_t)MAX_BATCH * top_k * 4);
        uint64_t o_mpk      = sub((uint64_t)MAX_BATCH * top_k * 4);
        uint64_t o_shg      = sub((uint64_t)MAX_BATCH * 4);
        uint64_t o_shw13    = sub((uint64_t)MAX_BATCH * 2 * sh_I * 4);
        uint64_t o_shm      = sub((uint64_t)MAX_BATCH * sh_I * 4);
        uint64_t o_sho      = sub((uint64_t)MAX_BATCH * H * 4);
        uint64_t o_logits   = sub((uint64_t)8 * V * 4);
        uint64_t o_amv      = sub(8 * 256 * 4);
        uint64_t o_ami      = sub(8 * 256 * 4);
        uint64_t o_isc      = sub((uint64_t)MAX_BATCH * max_pools * 4);
        uint64_t o_isp      = sub((uint64_t)MAX_BATCH * QSA_SEL_POOLS * 4);
        uint64_t o_pacc     = sub((uint64_t)n_q * 8 * head_dim * 4);
        uint64_t o_pml      = sub((uint64_t)n_q * 8 * 2 * 4);
        uint64_t o_mhsave   = sub((uint64_t)MAX_BATCH * hc * H * 4);
        uint64_t o_mhcur    = sub((uint64_t)hc * H * 4);
        uint64_t o_mhnxt    = sub((uint64_t)hc * H * 4);
        uint64_t o_me       = sub((uint64_t)H * 4);
        uint64_t o_men      = sub((uint64_t)H * 4);
        uint64_t o_mhn      = sub((uint64_t)hc * H * 4);
        uint64_t o_mfce     = sub((uint64_t)H * 4);
        uint64_t o_mfch     = sub((uint64_t)hc * H * 4);
        scratch_buf = vk.alloc(sc, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto sa = [&](uint64_t o) { return scratch_buf.addr + o; };
        s_res_hc = sa(o_res_hc); s_xn = sa(o_xn); s_hc_lo = sa(o_hc_lo); s_hc_gate = sa(o_hc_gate);
        s_hc_inj = sa(o_hc_inj); s_mixed = sa(o_mixed); s_blk_out = sa(o_blk_out);
        s_ple_emb = sa(o_ple_emb); s_ple_key = sa(o_ple_key); s_ple_val = sa(o_ple_val);
        s_ple_gated = sa(o_ple_g); s_ple_norm = sa(o_ple_n); s_ple_conv = sa(o_ple_c);
        s_gdn_qkv = sa(o_gqkv); s_gdn_qkv_c = sa(o_gqkv_c); s_gdn_z = sa(o_gz);
        s_gdn_a = sa(o_ga); s_gdn_b = sa(o_gb); s_gdn_y = sa(o_gy); s_gdn_yn = sa(o_gyn);
        s_qfull = sa(o_qfull); s_q = sa(o_q); s_qgate = sa(o_qgate); s_k = sa(o_k); s_v = sa(o_v);
        s_idx_q = sa(o_iq); s_idx_k = sa(o_ik); s_attn_out = sa(o_aout);
        s_moe_logits = sa(o_mlog); s_moe_ids = sa(o_mids); s_moe_topw = sa(o_mtw); s_moe_mid = sa(o_mmid);
        s_moe_raw = sa(o_mraw); s_moe_cnt = sa(o_mcnt); s_moe_off = sa(o_moff); s_moe_ptok = sa(o_mptok); s_moe_pk = sa(o_mpk);
        s_sh_gate = sa(o_shg); s_sh_w13 = sa(o_shw13); s_sh_mid = sa(o_shm); s_sh_out = sa(o_sho);
        s_logits = sa(o_logits); s_am_val = sa(o_amv); s_am_idx = sa(o_ami); s_idx_scores = sa(o_isc); s_sel_pools = sa(o_isp); s_part_acc = sa(o_pacc); s_part_ml = sa(o_pml);
        s_mtp_h_save = sa(o_mhsave); s_mtp_h_cur = sa(o_mhcur); s_mtp_h_next = sa(o_mhnxt);
        s_mtp_e = sa(o_me); s_mtp_en = sa(o_men); s_mtp_hn = sa(o_mhn); s_mtp_fce = sa(o_mfce); s_mtp_fch = sa(o_mfch);

        // 7. Host IO buffer
        uint64_t ho = 0;
        auto hsub = [&](uint64_t bytes) -> uint64_t { uint64_t r = ho; ho = align_up(ho + bytes, 256); return r; };
        h_emb_off        = hsub((uint64_t)MAX_BATCH * hc * H * 4);
        h_ple_off        = hsub((uint64_t)MAX_BATCH * H * 4);
        h_idx_scores_off = hsub((uint64_t)MAX_BATCH * max_pools * 4);
        h_sel_pools_off  = hsub((uint64_t)MAX_BATCH * QSA_SEL_POOLS * 4);
        h_argmax_off     = hsub(64);
        h_logits_off     = hsub((uint64_t)V * 4);
        h_df_emb_off     = hsub((uint64_t)8 * H * 4);
        h_df_h_off       = hsub((uint64_t)7 * H * 4);
        h_df_t2v_off     = hsub((uint64_t)7 * 16 * 4);
        h_df_t2i_off     = hsub((uint64_t)7 * 16 * 4);
        host_io = vk.alloc(ho, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, true);
        staging_kv = vk.alloc(64ull * 1024 * 1024, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, true);

        // 7b. Load optional DFlash2 5-layer speculative drafter if dflash2_meta.json exists
        if (spec_k > 0 && (spec_type == "auto" || spec_type == "dflash2")) {
            std::ifstream df_chk(model_dir + "/dflash2_meta.json");
            if (df_chk.good()) {
                JsonVal dm = parse_json_str(read_file_str(model_dir + "/dflash2_meta.json"));
                df_n_layers = (uint32_t)dm.get("n_layers")->as_int(5);
                df_I        = (uint32_t)dm.get("intermediate_size")->as_int(6144);
                df_nq       = (uint32_t)dm.get("num_attention_heads")->as_int(16);
                df_nkv      = (uint32_t)dm.get("num_key_value_heads")->as_int(2);
                df_hd       = (uint32_t)dm.get("head_dim")->as_int(128);
                df_W        = (uint32_t)dm.get("sliding_window")->as_int(2048);
                df_block    = (uint32_t)dm.get("block_size")->as_int(8);
                df_mask_tok = (uint32_t)dm.get("mask_token_id")->as_int(248077);
                df_rank     = (uint32_t)dm.get("selector_rank")->as_int(256);
                df_topk     = (uint32_t)dm.get("selector_top_k")->as_int(16);
                df_eps      = (float)dm.get("rms_norm_eps")->as_double(1e-6);
                df_rope_theta = (float)dm.get("rope_theta")->as_double(1e7);
                df_out_mult = (float)dm.get("output_multiplier")->as_double(1.0);
                df_target_layers.clear();
                for (const auto& x : dm.get("target_layer_ids")->arr) df_target_layers.push_back((uint32_t)x.as_int());

                uint64_t df_gpu_sz = (uint64_t)dm.get("gpu_nbytes")->as_int();
                const JsonVal* gt = dm.get("gpu_tensors");
                df_gpu_buf = vk.alloc(df_gpu_sz, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                GpuBuf stg_d = vk.alloc(64ull * 1024 * 1024, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
                int dfd = ::open((model_dir + "/dflash2_gpu.bin").c_str(), O_RDONLY);
                if (dfd >= 0) {
                    vk.upload_file_region(dfd, 0, df_gpu_sz, df_gpu_buf, 0, stg_d);
                    ::close(dfd);
                    auto da = [&](const std::string& k) -> uint64_t {
                        return df_gpu_buf.addr + (uint64_t)gt->get(k)->get("off")->as_int();
                    };
                    auto dfp8 = [&](const std::string& k) -> Fp8W {
                        return Fp8W{da(k + ".q"), da(k + ".s")};
                    };
                    df_fc = dfp8("fc");
                    df_hidden_norm = da("hidden_norm");
                    df_norm = da("norm");

                    // Allocate 10 MiB FP16 sliding-window KV cache (5 layers x 2 (K,V) x 2048 x 256 x 2B)
                    uint64_t kv_plane = (uint64_t)df_W * df_nkv * df_hd * 2ull;
                    uint64_t kv_stride = align_up(kv_plane, 256);
                    df_kv_buf = vk.alloc(kv_stride * 2ull * df_n_layers, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    df_layers.resize(df_n_layers);
                    for (uint32_t i = 0; i < df_n_layers; ++i) {
                        std::string p = "layers." + std::to_string(i) + ".";
                        DfLayer& dl = df_layers[i];
                        dl.input_ln       = da(p + "input_layernorm");
                        dl.post_ln        = da(p + "post_attention_layernorm");
                        dl.q_norm         = da(p + "q_norm");
                        dl.k_norm         = da(p + "k_norm");
                        dl.qkv_proj       = dfp8(p + "qkv_proj");
                        // Row offset 2048 in fused qkv_proj [2560, 2048] is contiguous [K (256), V (256)]!
                        dl.kv_proj        = Fp8W{dl.qkv_proj.w + (uint64_t)(df_nq * df_hd) * H,
                                                 dl.qkv_proj.s + (uint64_t)(df_nq * df_hd) * 4ull};
                        dl.o_proj         = dfp8(p + "o_proj");
                        dl.gate_up_proj   = dfp8(p + "gate_up_proj");
                        dl.down_proj      = dfp8(p + "down_proj");
                        dl.attn_conv_base = da(p + "attn_conv_base");
                        dl.attn_conv_proj = dfp8(p + "attn_conv_proj");
                        dl.mlp_conv_base  = da(p + "mlp_conv_base");
                        dl.mlp_conv_proj  = dfp8(p + "mlp_conv_proj");
                        dl.kv_k           = df_kv_buf.addr + (uint64_t)(2u * i) * kv_stride;
                        dl.kv_v           = df_kv_buf.addr + (uint64_t)(2u * i + 1u) * kv_stride;
                    }

                    // Allocate dedicated DFlash2 scratch (~22 MiB)
                    uint64_t dso = 0;
                    auto dsub = [&](uint64_t sz) -> uint64_t { uint64_t r = dso; dso = align_up(dso + sz, 256); return r; };
                    uint64_t o_feats  = dsub((uint64_t)MAX_BATCH * (uint64_t)df_target_layers.size() * H * 4ull);
                    uint64_t o_ctx    = dsub((uint64_t)MAX_BATCH * H * 4ull);
                    uint64_t o_kvtmp  = dsub((uint64_t)MAX_BATCH * (2u * df_nkv * df_hd) * 4ull);
                    uint64_t o_x      = dsub((uint64_t)df_block * H * 4ull);
                    uint64_t o_h      = dsub((uint64_t)df_block * H * 4ull);
                    uint64_t o_hc     = dsub((uint64_t)df_block * H * 4ull);
                    uint64_t o_convc  = dsub((uint64_t)df_block * 512ull * 4ull);
                    uint64_t o_qkv    = dsub((uint64_t)df_block * (df_nq + 2u * df_nkv) * df_hd * 4ull);
                    uint64_t o_q      = dsub((uint64_t)df_block * df_nq * df_hd * 4ull);
                    uint64_t o_kb     = dsub((uint64_t)df_block * df_nkv * df_hd * 4ull);
                    uint64_t o_vb     = dsub((uint64_t)df_block * df_nkv * df_hd * 4ull);
                    uint64_t o_ao     = dsub((uint64_t)df_block * df_nq * df_hd * 4ull);
                    uint64_t o_gu     = dsub((uint64_t)df_block * 2u * df_I * 4ull);
                    uint64_t o_mid    = dsub((uint64_t)df_block * df_I * 4ull);
                    uint64_t o_t1v    = dsub((uint64_t)(df_block - 1u) * 256ull * 16ull * 4ull);
                    uint64_t o_t1i    = dsub((uint64_t)(df_block - 1u) * 256ull * 16ull * 4ull);
                    uint64_t o_t2v    = dsub((uint64_t)(df_block - 1u) * 16ull * 4ull);
                    uint64_t o_t2i    = dsub((uint64_t)(df_block - 1u) * 16ull * 4ull);
                    df_scratch_buf = vk.alloc(dso, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    auto dsa = [&](uint64_t o) { return df_scratch_buf.addr + o; };
                    s_df_feats = dsa(o_feats); s_df_ctx = dsa(o_ctx); s_df_kv_tmp = dsa(o_kvtmp);
                    s_df_x = dsa(o_x); s_df_h = dsa(o_h); s_df_hc = dsa(o_hc); s_df_conv_c = dsa(o_convc);
                    s_df_qkv = dsa(o_qkv); s_df_q = dsa(o_q); s_df_kb = dsa(o_kb); s_df_vb = dsa(o_vb);
                    s_df_ao = dsa(o_ao); s_df_gu = dsa(o_gu); s_df_mid = dsa(o_mid);
                    s_df_t1v = dsa(o_t1v); s_df_t1i = dsa(o_t1i); s_df_t2v = dsa(o_t2v); s_df_t2i = dsa(o_t2i);

                    // CPU mmap selector codebooks (0 MiB VRAM!)
                    const JsonVal* ct = dm.get("cpu_tensors");
                    df_cb_size = (size_t)dm.get("cpu_nbytes")->as_int();
                    df_cb_fd = ::open((model_dir + "/dflash2_cb_cpu.bin").c_str(), O_RDONLY);
                    if (df_cb_fd >= 0) {
                        void* mp = ::mmap(nullptr, df_cb_size, PROT_READ, MAP_PRIVATE, df_cb_fd, 0);
                        if (mp == MAP_FAILED) {
                            ::close(df_cb_fd); df_cb_fd = -1;
                        } else {
                        df_cb_mmap = (const uint16_t*)mp;
                        madvise((void*)df_cb_mmap, df_cb_size, MADV_RANDOM);
                        df_hproj_ptr = df_cb_mmap + ((size_t)ct->get("hidden_projection")->get("off")->as_int() / 2);
                        df_pred_cb   = df_cb_mmap + ((size_t)ct->get("predecessor_codebook")->get("off")->as_int() / 2);
                        df_succ_cb   = df_cb_mmap + ((size_t)ct->get("successor_codebook")->get("off")->as_int() / 2);

                        // Allocate 8-slot O(1) rollback ring for GDN/PLE recurrent states
                        state_ring_buf = vk.alloc(state_buf.size * (uint64_t)df_block, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                        has_dflash2 = true;
                        std::fprintf(stderr, "DFlash2 loaded: %u layers, block=%u, W=%u, gpu=%.1f MiB, kv=%.1f MiB, ring=%.1f MiB\n",
                                     df_n_layers, df_block, df_W, df_gpu_sz / 1048576.0, df_kv_buf.size / 1048576.0, state_ring_buf.size / 1048576.0);
                        }
                    }
                }
                vk.free_buf(stg_d);
            }
        }

        // 8. Load optional 1-layer MTP speculative head if mtp_meta.json exists
        {
            std::ifstream mf_chk(model_dir + "/mtp_meta.json");
            if (!has_dflash2 && mf_chk.good() && spec_k > 0 && (spec_type == "auto" || spec_type == "mtp")) {
                JsonVal mm_root = parse_json_str(read_file_str(model_dir + "/mtp_meta.json"));
                uint64_t mtp_sz = (uint64_t)mm_root.get("mtp_size")->as_int();
                const JsonVal* mmap_j = mm_root.get("mtp_map");
                mtp_buf = vk.alloc(mtp_sz, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                GpuBuf stg_m = vk.alloc(128ull * 1024 * 1024, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
                int mfd = ::open((model_dir + "/mtp.bin").c_str(), O_RDONLY);
                if (mfd >= 0) {
                    vk.upload_file_region(mfd, 0, mtp_sz, mtp_buf, 0, stg_m);
                    ::close(mfd);
                    auto ma = [&](const std::string& k) -> uint64_t {
                        return mtp_buf.addr + (uint64_t)mmap_j->get(k)->arr[0].as_int();
                    };
                    auto mfp8 = [&](const std::string& k) -> Fp8W { return Fp8W{ma(k), ma(k + ".scale")}; };
                    mtp_enorm = ma("enorm"); mtp_hnorm = ma("hnorm");
                    mtp_fc_emb = mfp8("fc_emb"); mtp_fc_hid = mfp8("fc_hid");
                    mtp_hc_head_norm = ma("hc_head_norm"); mtp_hc_head_down = mfp8("hc_head_down"); mtp_hc_head_up = mfp8("hc_head_up");
                    mtp_layer.is_linear = false;
                    mtp_layer.ahc_norm = ma("ahc_norm"); mtp_layer.ahc_down = mfp8("ahc_down"); mtp_layer.ahc_up = mfp8("ahc_up"); mtp_layer.ahc_inject = ma("ahc_inject");
                    mtp_layer.mhc_norm = ma("mhc_norm"); mtp_layer.mhc_down = mfp8("mhc_down"); mtp_layer.mhc_up = mfp8("mhc_up"); mtp_layer.mhc_inject = ma("mhc_inject");
                    mtp_layer.q_proj = mfp8("q_proj"); mtp_layer.k_proj = mfp8("k_proj"); mtp_layer.v_proj = mfp8("v_proj"); mtp_layer.o_proj = mfp8("o_proj");
                    mtp_layer.q_norm = ma("q_norm"); mtp_layer.k_norm = ma("k_norm");
                    mtp_layer.idx_q_proj = ma("idx_q_proj"); mtp_layer.idx_k_proj = ma("idx_k_proj");
                    mtp_layer.idx_q_norm = ma("idx_q_norm"); mtp_layer.idx_k_norm = ma("idx_k_norm");
                    mtp_layer.moe_gate = ma("moe_gate"); mtp_layer.sh_gate = ma("sh_gate");
                    mtp_layer.sh_w13 = mfp8("sh_w13"); mtp_layer.sh_w2 = mfp8("sh_w2");
                    mtp_layer.w13_q = ma("w13_q"); mtp_layer.w13_s = ma("w13_s"); mtp_layer.w13_o = ma("w13_o");
                    mtp_layer.w2_q = ma("w2_q"); mtp_layer.w2_s = ma("w2_s"); mtp_layer.w2_o = ma("w2_o");

                    // Allocate MTP QSA KV cache
                    mtp_cache.k_bytes = (uint64_t)max_ctx * n_kv * head_dim * 1ull;
                    mtp_cache.v_bytes = mtp_cache.k_bytes;
                    mtp_cache.idx_raw_bytes  = 512ull * idx_D * 2ull;
                    mtp_cache.idx_pool_bytes = (uint64_t)max_pools * idx_D * 2ull;
                    uint64_t mo = 0;
                    uint64_t ok = mo; mo = align_up(mo + mtp_cache.k_bytes, 256);
                    uint64_t ov = mo; mo = align_up(mo + mtp_cache.v_bytes, 256);
                    uint64_t orw = mo; mo = align_up(mo + mtp_cache.idx_raw_bytes, 256);
                    uint64_t op = mo; mo = align_up(mo + mtp_cache.idx_pool_bytes, 256);
                    mtp_cache.buf = vk.alloc(mo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    mtp_cache.k_addr = mtp_cache.buf.addr + ok;
                    mtp_cache.v_addr = mtp_cache.buf.addr + ov;
                    mtp_cache.idx_raw_addr = mtp_cache.buf.addr + orw;
                    mtp_cache.idx_pool_addr = mtp_cache.buf.addr + op;

                    // Allocate 4-slot O(1) rollback ring for GDN/PLE recurrent states
                    state_ring_buf = vk.alloc(state_buf.size * 4ull, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    has_mtp = true;
                }
                vk.free_buf(stg_m);
            }
        }
        reset_state();
        // Background sequential RAM pre-warm for CPU-mmap tables (eliminates 45ms cold NVMe page faults!)
        {
            int efd = emb_fd, gfd = eng_fd, dfd = df_cb_fd;
            size_t esz = emb_sz, gsz = eng_sz, dsz = df_cb_size;
            const void* eptr = emb_ptr;
            const void* gptr = eng_ptr;
            const void* dptr = df_cb_mmap;
            std::thread([efd, esz, eptr, gfd, gsz, gptr, dfd, dsz, dptr]() {
                auto warm_fd = [](int fd, size_t sz, const void* ptr, const char* label) {
                    if (fd < 0 || sz == 0 || !ptr) return;
                    auto t0 = std::chrono::steady_clock::now();
                    std::vector<char> buf(4 * 1024 * 1024);
                    size_t off = 0;
                    while (off < sz) {
                        size_t want = std::min(buf.size(), sz - off);
                        ssize_t n = ::pread(fd, buf.data(), want, (off_t)off);
                        if (n < 0) { if (errno == EINTR) continue; break; }
                        if (n == 0) break;
                        off += (size_t)n;
                    }
                    madvise((void*)ptr, sz, MADV_RANDOM);
                    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::fprintf(stderr, "[prewarm] %s (%.2f/%.2f GB) resident in RAM in %.2fs\n", label, off / 1e9, sz / 1e9, s);
                };
                warm_fd(efd, esz, eptr, "embed_bf16.bin");
                warm_fd(dfd, dsz, dptr, "dflash2_cb_cpu.bin");
                size_t avail_kb = 0;
                std::ifstream mi("/proc/meminfo");
                std::string k; size_t v = 0;
                while (mi >> k >> v) {
                    if (k == "MemAvailable:") { avail_kb = v; break; }
                    mi.ignore(256, '\n');
                }
                if (avail_kb >= 28ull * 1024 * 1024) {
                    warm_fd(gfd, gsz, gptr, "engram_fp8.bin");
                } else {
                    std::fprintf(stderr, "[prewarm] skipped engram_fp8.bin (MemAvailable=%.1f GiB < 28 GiB)\n", avail_kb / 1048576.0);
                }
            }).detach();
        }
        std::fprintf(stderr, "qwen4_vk ready on %s | max_ctx=%u | L=%u (GDN=%u, QSA=%u)\n",
                     vk.dev_name.c_str(), max_ctx, L, n_gdn, n_qsa);
    }

    void reset_state() {
        state_tokens.clear();
        ckpts.clear();
        df_kv_valid = true;
        has_prerecorded = false;
        vk.begin_cmd();
        vkCmdFillBuffer(vk.cb, state_buf.buf, 0, state_buf.size, 0);
        vk.end_submit_wait();
    }

    void save_checkpoint() {
        size_t n = state_tokens.size();
        if (n < 4 || (n & 3u) != 0) return;
        for (const auto& c : ckpts) {
            if (c.tokens.size() == n && std::equal(c.tokens.begin(), c.tokens.end(), state_tokens.begin())) return;
        }
        has_prerecorded = false;
        StateCheckpoint cp;
        cp.tokens = state_tokens;
        cp.state.resize((size_t)state_buf.size);
        uint64_t done = 0;
        while (done < state_buf.size) {
            uint64_t chunk = std::min<uint64_t>(state_buf.size - done, staging_kv.size);
            vk.begin_cmd();
            vk.compute_to_transfer_barrier();
            VkBufferCopy cpy{done, 0, chunk};
            vkCmdCopyBuffer(vk.cb, state_buf.buf, staging_kv.buf, 1, &cpy);
            vk.transfer_to_host_barrier();
            vk.end_submit_wait();
            std::memcpy(cp.state.data() + done, staging_kv.mapped, (size_t)chunk);
            done += chunk;
        }
        if (ckpts.size() >= MAX_CKPTS) {
            // Evict the second entry (keep earliest system-prompt anchor + newest turns)
            ckpts.erase(ckpts.begin() + 1);
        }
        ckpts.push_back(std::move(cp));
    }

    uint32_t restore_best_checkpoint(const std::vector<uint32_t>& prompt) {
        // Fast path: live state is already an exact prefix
        if (!state_tokens.empty() && state_tokens.size() < prompt.size() &&
            std::equal(state_tokens.begin(), state_tokens.end(), prompt.begin())) {
            return (uint32_t)state_tokens.size();
        }
        // Find deepest 4-aligned checkpoint matching a strict prefix of prompt
        int best_idx = -1;
        size_t best_len = 0;
        for (size_t i = 0; i < ckpts.size(); ++i) {
            const auto& c = ckpts[i];
            if (c.tokens.size() < prompt.size() && c.tokens.size() > best_len &&
                std::equal(c.tokens.begin(), c.tokens.end(), prompt.begin())) {
                best_len = c.tokens.size();
                best_idx = (int)i;
            }
        }
        if (best_idx < 0) {
            reset_state();
            return 0;
        }
        const auto& cp = ckpts[(size_t)best_idx];
        uint64_t done = 0;
        while (done < state_buf.size) {
            uint64_t chunk = std::min<uint64_t>(state_buf.size - done, staging_kv.size);
            std::memcpy(staging_kv.mapped, cp.state.data() + done, (size_t)chunk);
            vk.begin_cmd();
            VkBufferCopy cpy{0, done, chunk};
            vkCmdCopyBuffer(vk.cb, staging_kv.buf, state_buf.buf, 1, &cpy);
            vk.end_submit_wait();
            done += chunk;
        }
        has_prerecorded = false;
        state_tokens = cp.tokens;
        // Prune any checkpoints deeper than restored pos (QSA KV past best_len will be overwritten)
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(),
            [best_len](const StateCheckpoint& c) { return c.tokens.size() > best_len; }), ckpts.end());
        return (uint32_t)best_len;
    }

    void prepare_host_inputs(const uint32_t* toks, uint32_t B, uint32_t pos0) {
        float* emb_dst = (float*)((uint8_t*)host_io.mapped + h_emb_off);
        float* ple_dst = (float*)((uint8_t*)host_io.mapped + h_ple_off);

        #pragma omp parallel for if(B >= 4)
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t tid = toks[b];
            const uint16_t* row = emb_ptr + (uint64_t)tid * H;
            // Replicate across hc=4 streams
            for (uint32_t i = 0; i < H; ++i) {
                float fv = bf16_to_f32(row[i]);
                for (uint32_t c = 0; c < hc; ++c) {
                    emb_dst[(b * hc + c) * H + i] = fv;
                }
            }

            // Compute PLE n-gram hash rows (exact match to qwen4exp.cpp)
            uint64_t ctx[4];
            ctx[0] = (uint64_t)tid;
            bool cut = false;
            for (uint32_t s = 1; s < ple_ngram; ++s) {
                int64_t p = (int64_t)(pos0 + b) - (int64_t)s;
                int64_t prev_t = -1;
                if (!cut && p >= 0) {
                    if (p < (int64_t)pos0) prev_t = (int64_t)state_tokens[(size_t)p];
                    else prev_t = (int64_t)toks[(size_t)(p - pos0)];
                }
                if (cut || prev_t < 0 || (uint32_t)prev_t == eos_id) {
                    cut = true;
                    ctx[s] = (uint64_t)eos_id;
                } else {
                    ctx[s] = (uint64_t)prev_t;
                }
            }

            float* p_out = ple_dst + (uint64_t)b * H;
            for (uint32_t n = 2; n <= ple_ngram; ++n) {
                uint64_t mixed = ctx[0] * ple_mults[0];
                for (uint32_t j = 1; j < n; ++j) mixed ^= ctx[j] * ple_mults[j];
                uint32_t base_h = (n - 2) * ple_hpn;
                for (uint32_t g = 0; g < ple_hpn; ++g) {
                    uint32_t hi = base_h + g;
                    uint64_t ridx = (mixed % (uint64_t)ple_vocabs[hi]) + (uint64_t)ple_offsets[hi];
                    const uint8_t* erow = eng_ptr + ridx * ple_row_dim;
                    float* dst = p_out + hi * ple_row_dim;
                    for (uint32_t d = 0; d < ple_row_dim; ++d) {
                        dst[d] = g_e4m3_lut[erow[d]] * ple_scale;
                    }
                }
            }
        }
    }

    // Forward pass for B tokens (1 <= B <= MAX_BATCH) starting at pos0 = state_tokens.size().
    // If need_logits is true, computes lm_head for the LAST token (b = B - 1) and returns argmax token ID.
    uint32_t forward_batch(const uint32_t* toks, uint32_t B, bool need_logits, bool copy_logits_to_host = false, bool verify_mode = false, uint32_t* verify_out = nullptr) {
        uint32_t pos0 = (uint32_t)state_tokens.size();
        if (pos0 + B > max_ctx) {
            std::fprintf(stderr, "Context overflow: %u + %u > %u\n", pos0, B, max_ctx);
            return eos_id;
        }
        auto _hp0 = std::chrono::steady_clock::now();
        prepare_host_inputs(toks, B, pos0);
        vk.last_host_prep_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - _hp0).count();
        for (uint32_t b = 0; b < B; ++b) state_tokens.push_back(toks[b]);

        uint32_t hc_dim = hc * H;
        uint32_t qkv_dim = gdn_nk * gdn_dk * 2 + gdn_nv * gdn_dv;
        float inv_hc = 1.0f / (float)hc;
        auto record_cmd = [&](uint32_t r_pos0, uint32_t r_B, bool r_need_logits, bool r_copy_logits, bool r_verify) {
        uint32_t pos0 = r_pos0;
        uint32_t B = r_B;
        bool need_logits = r_need_logits;
        bool copy_logits_to_host = r_copy_logits;
        bool verify_mode = r_verify;
        bool sparse_needed = (pos0 + B) > QSA_BUDGET;
        vk.begin_cmd();
        if (prof_active) {
            prof_q = 0; prof_spans.clear();
            vkCmdResetQueryPool(vk.cb, vk.qp, 0, 2048);
            prof_total_q0 = prof_mark();
        }
        // Copy host embeddings & PLE embeddings into device scratch
        {
            VkBufferCopy c1{h_emb_off, s_res_hc - scratch_buf.addr, (uint64_t)B * hc_dim * 4};
            vkCmdCopyBuffer(vk.cb, host_io.buf, scratch_buf.buf, 1, &c1);
            VkBufferCopy c2{h_ple_off, s_ple_emb - scratch_buf.addr, (uint64_t)B * H * 4};
            vkCmdCopyBuffer(vk.cb, host_io.buf, scratch_buf.buf, 1, &c2);
            vk.transfer_barrier();
        }

        auto record_hc_mix = [&](uint64_t w_norm, const Fp8W& w_down, const Fp8W& w_up, uint64_t w_inj, uint32_t cur_B, uint64_t res_addr) {
            vk.dispatch(vk.p_hc_norm, PCHCNorm{res_addr, w_norm, s_xn, H, hc, eps}, hc, cur_B, 1);
            vk.barrier();
            vk.dispatch(vk.p_hc_down_silu, PCHCDownSilu{w_down.w, w_down.s, s_xn, s_hc_lo, hc_lr, hc_dim, cur_B, inv_hc}, (hc_lr + 3u) / 4u, (cur_B + 7u) / 8u, 1);
            if (w_inj != 0) vk.dispatch(vk.p_hc_inj, PCHCInject{w_inj, s_xn, s_hc_inj, hc_dim}, hc, cur_B, 1);
            vk.barrier();
            vk.dispatch(vk.p_hc_up_mix, PCHCUpMix{w_up.w, w_up.s, s_hc_lo, s_xn, s_mixed, H, hc_lr, inv_hc}, H / 32u, cur_B, 1);
            vk.barrier();
        };

        for (uint32_t il = 0; il < L; ++il) {
            if (has_dflash2) {
                for (uint32_t k = 0; k < df_target_layers.size(); ++k) {
                    if (df_target_layers[k] + 1u == il) {
                        vk.dispatch(vk.p_df_capture, PCDfCapture{s_res_hc, s_df_feats, H, k, (uint32_t)df_target_layers.size(), B},
                                    (H + 63u) / 64u, B, 1);
                        break;
                    }
                }
            }
            const LayerAddrs& la = layers[il];

            // 1. Layer-1 Engram PLE
            if (il == ple_layer) {
                vk.linear_fp8(la.ple_key, s_ple_emb, s_ple_key, hc_dim, H, B);
                vk.linear_fp8(la.ple_value, s_ple_emb, s_ple_val, H, H, B);
                vk.barrier();
                vk.dispatch(vk.p_ple_gate, PCPleGate{s_ple_key, s_ple_val, s_res_hc, la.ple_norm_key, la.ple_norm_query,
                                                     la.ple_norm_conv, s_ple_gated, s_ple_norm, H, hc, eps}, hc, B, 1);
                vk.barrier();
                vk.dispatch(vk.p_sconv, PCShortConv{s_ple_norm, la.ple_conv1d, ple_conv_state_addr, s_ple_conv,
                                                    verify_mode ? (state_ring_buf.addr + pc_off_v) : 0ul, state_buf.size,
                                                    hc_dim, B, ple_kconv, ple_ngram}, (hc_dim + 63u) / 64u, 1, 1);
                vk.barrier();
                vk.dispatch(vk.p_ple_add, PCPleAdd{s_res_hc, s_ple_gated, s_ple_conv, B * hc_dim},
                            (B * hc_dim + 63u) / 64u, 1, 1);
                vk.barrier();
            }

            // 2. Attention HC mix (skip hc_norm when fused into previous layer MLP hc_post_norm!)
            uint32_t _t0 = prof_mark();
            if (il == 0u || il == ple_layer) {
                record_hc_mix(la.ahc_norm, la.ahc_down, la.ahc_up, la.ahc_inject, B, s_res_hc);
            } else {
                vk.dispatch(vk.p_hc_down_silu, PCHCDownSilu{la.ahc_down.w, la.ahc_down.s, s_xn, s_hc_lo, hc_lr, hc_dim, B, inv_hc}, (hc_lr + 3u) / 4u, (B + 7u) / 8u, 1);
                vk.dispatch(vk.p_hc_inj, PCHCInject{la.ahc_inject, s_xn, s_hc_inj, hc_dim}, hc, B, 1);
                vk.barrier();
                vk.dispatch(vk.p_hc_up_mix, PCHCUpMix{la.ahc_up.w, la.ahc_up.s, s_hc_lo, s_xn, s_mixed, H, hc_lr, inv_hc}, H / 32u, B, 1);
                vk.barrier();
            }
            prof_span("hc_mix", _t0, prof_mark()); 

            // 3. Linear attention (GDN) or Full attention (QSA)
            if (la.is_linear) {
                uint32_t _tg0 = prof_mark();
                vk.linear_fp8(la.gdn_qkv, s_mixed, s_gdn_qkv, qkv_dim, H, B);
                vk.linear_fp8(la.gdn_z,   s_mixed, s_gdn_z,   gdn_nv * gdn_dv, H, B);
                vk.linear_bf16(la.gdn_a,   s_mixed, s_gdn_a,   gdn_nv, H, B);
                vk.linear_bf16(la.gdn_b,   s_mixed, s_gdn_b,   gdn_nv, H, B);
                vk.barrier();
                uint32_t _tg1 = prof_mark(); prof_span("gdn_projs", _tg0, _tg1);
                vk.dispatch(vk.p_sconv, PCShortConv{s_gdn_qkv, la.gdn_conv1d, gdn_conv_addrs[la.gdn_idx],
                                                    s_gdn_qkv_c, verify_mode ? (state_ring_buf.addr + gc_offs_v[la.gdn_idx]) : 0ul, state_buf.size,
                                                    qkv_dim, B, gdn_kconv, 1}, (qkv_dim + 63u) / 64u, 1, 1);
                vk.barrier();
                uint32_t _tg2 = prof_mark(); prof_span("gdn_conv", _tg1, _tg2);
                vk.dispatch(vk.p_gdn, PCGdnStep{s_gdn_qkv_c, s_gdn_a, s_gdn_b, la.gdn_A_log, la.gdn_dt_bias,
                                                gdn_ssm_addrs[la.gdn_idx], s_gdn_y,
                                                verify_mode ? (state_ring_buf.addr + gs_offs_v[la.gdn_idx]) : 0ul, state_buf.size,
                                                B, gdn_nk, gdn_nv, gdn_dk, gdn_dv, eps},
                            gdn_nv * (gdn_dv / 64u), 1, 1);
                vk.barrier();
                uint32_t _tg3 = prof_mark(); prof_span("gdn_step", _tg2, _tg3);
                vk.dispatch(vk.p_norm_gated, PCRMSNormGated{s_gdn_y, s_gdn_z, la.gdn_norm, s_gdn_yn, gdn_dv, gdn_nv, eps},
                            gdn_nv, B, 1);
                vk.barrier();
                vk.linear_fp8(la.gdn_out, s_gdn_yn, s_blk_out, H, gdn_nv * gdn_dv, B);
                vk.barrier();
                prof_span("gdn_norm_out", _tg3, prof_mark()); 
            } else {
                uint32_t _tq0 = prof_mark();
                const QsaCacheLayer& qc = qsa_caches[la.qsa_idx];
                vk.linear_fp8(la.q_proj,     s_mixed, s_qfull, n_q * 2 * head_dim, H, B);
                vk.linear_fp8(la.k_proj,     s_mixed, s_k,     n_kv * head_dim, H, B);
                vk.linear_fp8(la.v_proj,     s_mixed, s_v,     n_kv * head_dim, H, B);
                vk.linear_bf16(la.idx_k_proj, s_mixed, s_idx_k, idx_D, H, B);
                if (sparse_needed) vk.linear_bf16(la.idx_q_proj, s_mixed, s_idx_q, idx_n_h * idx_D, H, B);
                vk.barrier();

                vk.dispatch(vk.p_qsa_prep, PCQsaPrep{s_qfull, s_k, s_v, s_idx_k, la.q_norm, la.k_norm,
                                                     s_q, s_qgate, qc.k_addr, qc.v_addr, qc.idx_raw_addr,
                                                     pos0, n_q, n_kv, head_dim, rot_dim, idx_D, eps, rope_theta},
                            n_q + n_kv + 1, B, 1);
                vk.barrier();

                // Pool any newly completed 4-token indexer blocks
                uint32_t old_pools = pos0 / 4u;
                uint32_t new_pools = (pos0 + B) / 4u;
                if (new_pools > old_pools) {
                    vk.dispatch(vk.p_qsa_pool, PCQsaPoolIdx{qc.idx_raw_addr, qc.idx_pool_addr, la.idx_k_norm,
                                                            old_pools, idx_n_h, idx_D, rot_dim, 0, eps, rope_theta},
                                new_pools - old_pools, 1, 1);
                    vk.barrier();
                }

                uint64_t sel_addr = 0;
                if (sparse_needed) {
                    // Pure GPU path: norm+RoPE idx_q -> score pooled keys -> radix top-512 + bitonic sort (0 CPU syncs!)
                    vk.dispatch(vk.p_qsa_pool, PCQsaPoolIdx{s_idx_q, 0, la.idx_q_norm,
                                                            pos0, idx_n_h, idx_D, rot_dim, 1, eps, rope_theta},
                                idx_n_h, B, 1);
                    vk.barrier();
                    uint32_t n_pool_max = (pos0 + B) / 4u;
                    vk.dispatch(vk.p_qsa_score, PCQsaIdxScore{s_idx_q, qc.idx_pool_addr,
                                                              s_idx_scores, pos0, n_pool_max},
                                n_pool_max, B, 1);
                    vk.barrier();
                    vk.dispatch(vk.p_qsa_topk, PCQsaTopK512{s_idx_scores, s_sel_pools, pos0, n_pool_max},
                                1, B, 1);
                    vk.barrier();
                    sel_addr = s_sel_pools;
                }

                if (B == 1 && (pos0 + 1u) >= 256u) {
                    vk.dispatch(vk.p_qsa_splitk, PCQsaSplitK{s_q, qc.k_addr, qc.v_addr, sel_addr, s_part_acc, s_part_ml,
                                                             pos0, n_q, n_kv, QSA_SEL_POOLS, 8u, 1.0f / std::sqrt((float)head_dim)},
                                n_q, 8, 1);
                    vk.barrier();
                    vk.dispatch(vk.p_qsa_reduce, PCQsaReduce{s_part_acc, s_part_ml, s_qgate, s_attn_out, 8u}, n_q, 1, 1);
                } else {
                    vk.dispatch(vk.p_qsa_attn, PCQsaAttn{s_q, s_qgate, qc.k_addr, qc.v_addr, sel_addr, s_attn_out,
                                                         pos0, n_q, n_kv, QSA_SEL_POOLS, 1.0f / std::sqrt((float)head_dim)},
                                n_q, B, 1);
                }
                vk.barrier();
                vk.linear_fp8(la.o_proj, s_attn_out, s_blk_out, H, n_q * head_dim, B);
                vk.barrier();
                prof_span("qsa_all", _tq0, prof_mark());
            }

            // 4+5. Fused Attention HC combine + MLP hc_norm -> MLP HC mix (cuts 40 barriers + 40 dispatches!)
            uint32_t _tm0 = prof_mark();
            vk.dispatch(vk.p_hc_post_norm, PCHCPostNorm{s_res_hc, s_blk_out, s_hc_inj, la.mhc_norm, s_xn, H, hc, inv_hc, eps},
                        hc, B, 1);
            vk.barrier();
            vk.dispatch(vk.p_hc_down_silu, PCHCDownSilu{la.mhc_down.w, la.mhc_down.s, s_xn, s_hc_lo, hc_lr, hc_dim, B, inv_hc}, (hc_lr + 3u) / 4u, (B + 7u) / 8u, 1);
            vk.dispatch(vk.p_hc_inj, PCHCInject{la.mhc_inject, s_xn, s_hc_inj, hc_dim}, hc, B, 1);
            vk.barrier();
            vk.dispatch(vk.p_hc_up_mix, PCHCUpMix{la.mhc_up.w, la.mhc_up.s, s_hc_lo, s_xn, s_mixed, H, hc_lr, inv_hc}, H / 32u, B, 1);
            vk.barrier();
            prof_span("hc_mix", _tm0, prof_mark());

            // 6. MoE (256 experts, top-8 NVFP4) + Shared Expert (BF16)
            uint32_t _te0 = prof_mark();
            vk.linear_bf16(la.moe_gate, s_mixed, s_moe_logits, E, H, B);
            vk.linear_bf16(la.sh_gate,  s_mixed, s_sh_gate,    1, H, B);
            vk.linear_fp8(la.sh_w13,   s_mixed, s_sh_w13,     2 * sh_I, H, B);
            vk.barrier();
            vk.dispatch(vk.p_router, PCMoeRouter{s_moe_logits, s_moe_ids, s_moe_topw, E, top_k}, B, 1, 1);
            vk.dispatch(vk.p_shared, PCSharedExpert{s_sh_w13, s_sh_mid, 0, sh_I, 0}, (sh_I + 63u) / 64u, B, 1);
            vk.barrier();
            uint32_t _te1 = prof_mark(); prof_span("moe_router_sh", _te0, _te1);
            if (B >= 9) {
                vk.dispatch(vk.p_moe_group, PCMoeGroup{s_moe_ids, s_moe_cnt, s_moe_off, s_moe_ptok, s_moe_pk, B}, 1, 1, 1);
                vk.barrier();
                vk.dispatch(vk.p_moe_gemm, PCMoeGemm{la.w13_q, la.w13_s, la.w13_o, s_moe_cnt, s_moe_off, s_moe_ptok, s_moe_pk,
                                                     s_mixed, s_moe_mid, 2 * moe_I, H, 0}, (2 * moe_I + 63u) / 64u, E, 1);
                vk.linear_fp8(la.sh_w2, s_sh_mid, s_sh_out, H, sh_I, B);
                vk.barrier();
                vk.dispatch(vk.p_moe_gemm, PCMoeGemm{la.w2_q, la.w2_s, la.w2_o, s_moe_cnt, s_moe_off, s_moe_ptok, s_moe_pk,
                                                     s_moe_mid, s_moe_raw, H, moe_I, 1}, (H + 63u) / 64u, E, 1);
                vk.barrier();
                vk.dispatch(vk.p_moe_reduce, PCMoeReduce{s_moe_raw, s_moe_topw, s_blk_out, H}, (H + 63u) / 64u, B, 1);
                vk.barrier();
            } else if (B >= 2) {
                uint32_t max_act = std::min<uint32_t>(E, B * top_k);
                vk.dispatch(vk.p_moe_group, PCMoeGroup{s_moe_ids, s_moe_cnt, s_moe_off, s_moe_ptok, s_moe_pk, B}, 1, 1, 1);
                vk.barrier();
                vk.dispatch(vk.p_moe_batch, PCMoeGemm{la.w13_q, la.w13_s, la.w13_o, s_moe_cnt, s_moe_off, s_moe_ptok, s_moe_pk,
                                                      s_mixed, s_moe_mid, 2 * moe_I, H, 0}, moe_I / 4u, max_act, 1);
                vk.linear_fp8(la.sh_w2, s_sh_mid, s_sh_out, H, sh_I, B);
                vk.barrier();
                vk.dispatch(vk.p_moe_batch, PCMoeGemm{la.w2_q, la.w2_s, la.w2_o, s_moe_cnt, s_moe_off, s_moe_ptok, s_moe_pk,
                                                      s_moe_mid, s_moe_raw, H, moe_I, 1}, H / 4u, max_act, 1);
                vk.barrier();
                vk.dispatch(vk.p_moe_reduce, PCMoeReduce{s_moe_raw, s_moe_topw, s_blk_out, H}, (H + 63u) / 64u, B, 1);
                vk.barrier();
            } else {
                vk.dispatch(vk.p_moe, PCMoeNVFP4{la.w13_q, la.w13_s, la.w13_o, s_moe_ids, s_moe_topw, s_mixed, s_moe_mid,
                                                 2 * moe_I, H, 0}, moe_I / 4u, top_k, B);
                vk.linear_fp8(la.sh_w2, s_sh_mid, s_sh_out, H, sh_I, B);
                vk.barrier();
                vk.dispatch(vk.p_moe, PCMoeNVFP4{la.w2_q, la.w2_s, la.w2_o, s_moe_ids, s_moe_topw, s_moe_mid, s_blk_out,
                                                 H, moe_I, 1}, H / 4u, 1, B);
                vk.barrier();
            }
            vk.dispatch(vk.p_shared, PCSharedExpert{s_blk_out, s_sh_out, s_sh_gate, H, 1}, (H + 63u) / 64u, B, 1);
            vk.barrier();
            prof_span("moe_nvfp4_sh", _te1, prof_mark()); 

            // 7. MLP HC combine (fused with next layer Attention hc_norm for 38/40 layers!)
            if (il + 1u < L && (il + 1u) != ple_layer) {
                uint32_t _tp0 = prof_mark();
                vk.dispatch(vk.p_hc_post_norm, PCHCPostNorm{s_res_hc, s_blk_out, s_hc_inj, layers[il + 1u].ahc_norm, s_xn, H, hc, inv_hc, eps},
                            hc, B, 1);
                vk.barrier();
                prof_span("hc_mix", _tp0, prof_mark());
            } else {
                vk.dispatch(vk.p_hc_post, PCHCPostCombine{s_res_hc, s_blk_out, s_hc_inj, H, hc, inv_hc},
                            (H + 63u) / 64u, B, 1);
                vk.barrier();
            }
        }

        if (has_mtp) {
            // Save trunk res_hc for MTP drafting
            vk.compute_to_transfer_barrier();
            VkBufferCopy ch{s_res_hc - scratch_buf.addr, s_mtp_h_save - scratch_buf.addr, (uint64_t)B * hc_dim * 4ull};
            vkCmdCopyBuffer(vk.cb, scratch_buf.buf, scratch_buf.buf, 1, &ch);
            vk.transfer_barrier();
        }
        if (verify_mode) {
            record_hc_mix(hc_head_norm, hc_head_down, hc_head_up, 0, B, s_res_hc);
            vk.linear_fp8(lm_head_w, s_mixed, s_logits, V, H, B);
            vk.barrier();
            vk.dispatch(vk.p_argmax1, PCArgmax1{s_logits, s_am_val, s_am_idx, V}, 256, B, 1);
            vk.barrier();
            vk.dispatch(vk.p_argmax2, PCArgmax2{s_am_val, s_am_idx, host_io.addr + h_argmax_off, 256}, 1, B, 1);
        } else if (need_logits) {
            uint32_t _th0 = prof_mark();
            uint64_t last_res = s_res_hc + (uint64_t)(B - 1) * hc_dim * 4ull;
            record_hc_mix(hc_head_norm, hc_head_down, hc_head_up, 0, 1, last_res);
            vk.linear_fp8(lm_head_w, s_mixed, s_logits, V, H, 1);
            vk.barrier();
            if (copy_logits_to_host) {
                vk.compute_to_transfer_barrier();
                VkBufferCopy cp{s_logits - scratch_buf.addr, h_logits_off, (uint64_t)V * 4};
                vkCmdCopyBuffer(vk.cb, scratch_buf.buf, host_io.buf, 1, &cp);
                vk.transfer_to_host_barrier();
            }
            vk.dispatch(vk.p_argmax1, PCArgmax1{s_logits, s_am_val, s_am_idx, V}, 256, 1, 1);
            vk.barrier();
            vk.dispatch(vk.p_argmax2, PCArgmax2{s_am_val, s_am_idx, host_io.addr + h_argmax_off, 256}, 1, 1, 1);
            prof_span("lm_head_argmax", _th0, prof_mark());
        }
        if (prof_active) prof_total_q1 = prof_mark();
        VK_CHECK(vkEndCommandBuffer(vk.cb));
        }; // end record_cmd

        uint32_t out_tok = 0;
        if (B == 1u && need_logits && !verify_mode && !prof_active) {
            // Double-buffered record-ahead B=1 decode: submit pre-recorded cmdbuf immediately,
            // then record token N+1's cmdbuf on CPU while GPU executes token N!
            auto ts0 = std::chrono::steady_clock::now();
            if (has_prerecorded && pre_pos0 == pos0 && pre_copy_logits == copy_logits_to_host) {
                std::swap(vk.cb, vk.cb_next);
                has_prerecorded = false;
            } else {
                has_prerecorded = false;
                record_cmd(pos0, 1u, true, copy_logits_to_host, false);
            }
            vk.submit_async(vk.cb);
            if (pos0 + 1u < max_ctx) {
                std::swap(vk.cb, vk.cb_next);
                record_cmd(pos0 + 1u, 1u, true, copy_logits_to_host, false);
                std::swap(vk.cb, vk.cb_next);
                has_prerecorded = true;
                pre_pos0 = pos0 + 1u;
                pre_copy_logits = copy_logits_to_host;
            }
            VK_CHECK(vkWaitForFences(vk.dev, 1, &vk.fence, VK_TRUE, UINT64_MAX));
            vk.last_submit_wait_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
            out_tok = *(const uint32_t*)((const uint8_t*)host_io.mapped + h_argmax_off);
        } else {
            has_prerecorded = false;
            record_cmd(pos0, B, need_logits, copy_logits_to_host, verify_mode && verify_out != nullptr);
            auto ts0 = std::chrono::steady_clock::now();
            vk.submit_async(vk.cb);
            VK_CHECK(vkWaitForFences(vk.dev, 1, &vk.fence, VK_TRUE, UINT64_MAX));
            vk.last_submit_wait_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();
            if (verify_mode && verify_out != nullptr) {
                const uint32_t* am = (const uint32_t*)((const uint8_t*)host_io.mapped + h_argmax_off);
                for (uint32_t b = 0; b < B; ++b) verify_out[b] = am[b];
                out_tok = verify_out[0];
            } else if (need_logits) {
                out_tok = *(const uint32_t*)((const uint8_t*)host_io.mapped + h_argmax_off);
            }
        }
        return out_tok;
    }

    // Single 1-layer MTP draft step: takes (tok_id, mtp_pos, h_src_addr) -> writes next h to s_mtp_h_next and returns draft token!
    uint32_t mtp_draft_step(uint32_t tok_id, uint32_t mtp_pos, uint64_t h_src_addr) {
        if (mtp_pos >= max_ctx) return eos_id;
        float* emb_dst = (float*)((uint8_t*)host_io.mapped + h_emb_off);
        const uint16_t* row = emb_ptr + (uint64_t)tok_id * H;
        for (uint32_t i = 0; i < H; ++i) emb_dst[i] = bf16_to_f32(row[i]);

        uint32_t hc_dim = hc * H;
        float inv_hc = 1.0f / (float)hc;
        bool sparse_needed = (mtp_pos + 1u) > QSA_BUDGET;

        vk.begin_cmd();
        VkBufferCopy ce{h_emb_off, s_mtp_e - scratch_buf.addr, (uint64_t)H * 4ull};
        vkCmdCopyBuffer(vk.cb, host_io.buf, scratch_buf.buf, 1, &ce);
        vk.transfer_barrier();

        // 1. e_norm & h_norm -> fc_emb(e_norm) + fc_hid(h_norm)
        vk.dispatch(vk.p_hc_norm, PCHCNorm{s_mtp_e, mtp_enorm, s_mtp_en, H, 1, eps}, 1, 1, 1);
        vk.dispatch(vk.p_hc_norm, PCHCNorm{h_src_addr, mtp_hnorm, s_mtp_hn, H, hc, eps}, hc, 1, 1);
        vk.barrier();
        vk.linear_fp8(mtp_fc_emb, s_mtp_en, s_mtp_fce, H, H, 1);
        vk.linear_fp8(mtp_fc_hid, s_mtp_hn, s_mtp_fch, H, H, hc);
        vk.barrier();
        vk.dispatch(vk.p_mtp_combine, PCMtpCombine{s_mtp_fce, s_mtp_fch, s_res_hc, H}, (H + 63u) / 64u, hc, 1);
        vk.barrier();

        auto mtp_hc_mix = [&](uint64_t w_norm, const Fp8W& w_down, const Fp8W& w_up, uint64_t w_inj) {
            vk.dispatch(vk.p_hc_norm, PCHCNorm{s_res_hc, w_norm, s_xn, H, hc, eps}, hc, 1, 1);
            vk.barrier();
            vk.dispatch(vk.p_hc_down_silu, PCHCDownSilu{w_down.w, w_down.s, s_xn, s_hc_lo, hc_lr, hc_dim, 1u, inv_hc}, (hc_lr + 3u) / 4u, 1, 1);
            if (w_inj != 0) vk.dispatch(vk.p_hc_inj, PCHCInject{w_inj, s_xn, s_hc_inj, hc_dim}, hc, 1, 1);
            vk.barrier();
            vk.dispatch(vk.p_hc_up_mix, PCHCUpMix{w_up.w, w_up.s, s_hc_lo, s_xn, s_mixed, H, hc_lr, inv_hc}, H / 32u, 1, 1);
            vk.barrier();
        };

        // 2. MTP Layer 0 QSA
        const LayerAddrs& la = mtp_layer;
        mtp_hc_mix(la.ahc_norm, la.ahc_down, la.ahc_up, la.ahc_inject);
        vk.linear_fp8(la.q_proj, s_mixed, s_qfull, n_q * 2 * head_dim, H, 1);
        vk.linear_fp8(la.k_proj, s_mixed, s_k, n_kv * head_dim, H, 1);
        vk.linear_fp8(la.v_proj, s_mixed, s_v, n_kv * head_dim, H, 1);
        vk.linear_bf16(la.idx_k_proj, s_mixed, s_idx_k, idx_D, H, 1);
        if (sparse_needed) vk.linear_bf16(la.idx_q_proj, s_mixed, s_idx_q, idx_n_h * idx_D, H, 1);
        vk.barrier();
        vk.dispatch(vk.p_qsa_prep, PCQsaPrep{s_qfull, s_k, s_v, s_idx_k, la.q_norm, la.k_norm,
                                             s_q, s_qgate, mtp_cache.k_addr, mtp_cache.v_addr, mtp_cache.idx_raw_addr,
                                             mtp_pos, n_q, n_kv, head_dim, rot_dim, idx_D, eps, rope_theta},
                    n_q + n_kv + 1, 1, 1);
        vk.barrier();
        uint32_t old_pools = mtp_pos / 4u;
        uint32_t new_pools = (mtp_pos + 1u) / 4u;
        if (new_pools > old_pools) {
            vk.dispatch(vk.p_qsa_pool, PCQsaPoolIdx{mtp_cache.idx_raw_addr, mtp_cache.idx_pool_addr, la.idx_k_norm,
                                                    old_pools, idx_n_h, idx_D, rot_dim, 0, eps, rope_theta},
                        new_pools - old_pools, 1, 1);
            vk.barrier();
        }
        uint64_t sel_addr = 0;
        if (sparse_needed) {
            vk.dispatch(vk.p_qsa_pool, PCQsaPoolIdx{s_idx_q, 0, la.idx_q_norm, mtp_pos, idx_n_h, idx_D, rot_dim, 1, eps, rope_theta}, idx_n_h, 1, 1);
            vk.barrier();
            uint32_t n_pool_max = (mtp_pos + 1u) / 4u;
            vk.dispatch(vk.p_qsa_score, PCQsaIdxScore{s_idx_q, mtp_cache.idx_pool_addr, s_idx_scores, mtp_pos, n_pool_max}, n_pool_max, 1, 1);
            vk.barrier();
            vk.dispatch(vk.p_qsa_topk, PCQsaTopK512{s_idx_scores, s_sel_pools, mtp_pos, n_pool_max}, 1, 1, 1);
            vk.barrier();
            sel_addr = s_sel_pools;
        }
        if ((mtp_pos + 1u) >= 256u) {
            vk.dispatch(vk.p_qsa_splitk, PCQsaSplitK{s_q, mtp_cache.k_addr, mtp_cache.v_addr, sel_addr, s_part_acc, s_part_ml,
                                                     mtp_pos, n_q, n_kv, QSA_SEL_POOLS, 8u, 1.0f / std::sqrt((float)head_dim)}, n_q, 8, 1);
            vk.barrier();
            vk.dispatch(vk.p_qsa_reduce, PCQsaReduce{s_part_acc, s_part_ml, s_qgate, s_attn_out, 8u}, n_q, 1, 1);
        } else {
            vk.dispatch(vk.p_qsa_attn, PCQsaAttn{s_q, s_qgate, mtp_cache.k_addr, mtp_cache.v_addr, sel_addr, s_attn_out,
                                                 mtp_pos, n_q, n_kv, QSA_SEL_POOLS, 1.0f / std::sqrt((float)head_dim)}, n_q, 1, 1);
        }
        vk.barrier();
        vk.linear_fp8(la.o_proj, s_attn_out, s_blk_out, H, n_q * head_dim, 1);
        vk.barrier();
        vk.dispatch(vk.p_hc_post, PCHCPostCombine{s_res_hc, s_blk_out, s_hc_inj, H, hc, inv_hc}, (H + 63u) / 64u, 1, 1);
        vk.barrier();

        // 3. MTP Layer 0 MoE + Shared
        mtp_hc_mix(la.mhc_norm, la.mhc_down, la.mhc_up, la.mhc_inject);
        vk.linear_bf16(la.moe_gate, s_mixed, s_moe_logits, E, H, 1);
        vk.linear_bf16(la.sh_gate, s_mixed, s_sh_gate, 1, H, 1);
        vk.linear_fp8(la.sh_w13, s_mixed, s_sh_w13, 2 * sh_I, H, 1);
        vk.barrier();
        vk.dispatch(vk.p_router, PCMoeRouter{s_moe_logits, s_moe_ids, s_moe_topw, E, top_k}, 1, 1, 1);
        vk.dispatch(vk.p_shared, PCSharedExpert{s_sh_w13, s_sh_mid, 0, sh_I, 0}, (sh_I + 63u) / 64u, 1, 1);
        vk.barrier();
        vk.dispatch(vk.p_moe, PCMoeNVFP4{la.w13_q, la.w13_s, la.w13_o, s_moe_ids, s_moe_topw, s_mixed, s_moe_mid, 2 * moe_I, H, 0}, moe_I / 4u, top_k, 1);
        vk.linear_fp8(la.sh_w2, s_sh_mid, s_sh_out, H, sh_I, 1);
        vk.barrier();
        vk.dispatch(vk.p_moe, PCMoeNVFP4{la.w2_q, la.w2_s, la.w2_o, s_moe_ids, s_moe_topw, s_moe_mid, s_blk_out, H, moe_I, 1}, H / 4u, 1, 1);
        vk.barrier();
        vk.dispatch(vk.p_shared, PCSharedExpert{s_blk_out, s_sh_out, s_sh_gate, H, 1}, (H + 63u) / 64u, 1, 1);
        vk.barrier();
        vk.dispatch(vk.p_hc_post, PCHCPostCombine{s_res_hc, s_blk_out, s_hc_inj, H, hc, inv_hc}, (H + 63u) / 64u, 1, 1);
        vk.barrier();

        // Save next h + head mixer + lm_head + argmax
        VkBufferCopy cn{s_res_hc - scratch_buf.addr, s_mtp_h_next - scratch_buf.addr, (uint64_t)hc_dim * 4ull};
        vkCmdCopyBuffer(vk.cb, scratch_buf.buf, scratch_buf.buf, 1, &cn);
        vk.barrier();
        mtp_hc_mix(mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up, 0);
        vk.linear_fp8(lm_head_w, s_mixed, s_logits, V, H, 1);
        vk.barrier();
        vk.dispatch(vk.p_argmax1, PCArgmax1{s_logits, s_am_val, s_am_idx, V}, 256, 1, 1);
        vk.barrier();
        vk.dispatch(vk.p_argmax2, PCArgmax2{s_am_val, s_am_idx, host_io.addr + h_argmax_off, 256}, 1, 1, 1);
        vk.end_submit_wait();
        return *(const uint32_t*)((const uint8_t*)host_io.mapped + h_argmax_off);
    }

    // Fast MTP KV-only prefill for prompt token (populates mtp_cache K/V + idx without MoE/lm_head)
    void mtp_prefill_kv_step(uint32_t tok_id, uint32_t mtp_pos, uint64_t h_src_addr) {
        if (mtp_pos >= max_ctx) return;
        float* emb_dst = (float*)((uint8_t*)host_io.mapped + h_emb_off);
        const uint16_t* row = emb_ptr + (uint64_t)tok_id * H;
        for (uint32_t i = 0; i < H; ++i) emb_dst[i] = bf16_to_f32(row[i]);

        uint32_t hc_dim = hc * H;
        float inv_hc = 1.0f / (float)hc;
        const LayerAddrs& la = mtp_layer;

        vk.begin_cmd();
        VkBufferCopy ce{h_emb_off, s_mtp_e - scratch_buf.addr, (uint64_t)H * 4ull};
        vkCmdCopyBuffer(vk.cb, host_io.buf, scratch_buf.buf, 1, &ce);
        vk.transfer_barrier();
        vk.dispatch(vk.p_hc_norm, PCHCNorm{s_mtp_e, mtp_enorm, s_mtp_en, H, 1, eps}, 1, 1, 1);
        vk.dispatch(vk.p_hc_norm, PCHCNorm{h_src_addr, mtp_hnorm, s_mtp_hn, H, hc, eps}, hc, 1, 1);
        vk.barrier();
        vk.linear_fp8(mtp_fc_emb, s_mtp_en, s_mtp_fce, H, H, 1);
        vk.linear_fp8(mtp_fc_hid, s_mtp_hn, s_mtp_fch, H, H, hc);
        vk.barrier();
        vk.dispatch(vk.p_mtp_combine, PCMtpCombine{s_mtp_fce, s_mtp_fch, s_res_hc, H}, (H + 63u) / 64u, hc, 1);
        vk.barrier();
        vk.dispatch(vk.p_hc_norm, PCHCNorm{s_res_hc, la.ahc_norm, s_xn, H, hc, eps}, hc, 1, 1);
        vk.barrier();
        vk.dispatch(vk.p_hc_down_silu, PCHCDownSilu{la.ahc_down.w, la.ahc_down.s, s_xn, s_hc_lo, hc_lr, hc_dim, 1u, inv_hc}, (hc_lr + 3u) / 4u, 1, 1);
        vk.barrier();
        vk.dispatch(vk.p_hc_up_mix, PCHCUpMix{la.ahc_up.w, la.ahc_up.s, s_hc_lo, s_xn, s_mixed, H, hc_lr, inv_hc}, H / 32u, 1, 1);
        vk.barrier();
        vk.linear_fp8(la.q_proj, s_mixed, s_qfull, n_q * 2 * head_dim, H, 1);
        vk.linear_fp8(la.k_proj, s_mixed, s_k, n_kv * head_dim, H, 1);
        vk.linear_fp8(la.v_proj, s_mixed, s_v, n_kv * head_dim, H, 1);
        vk.linear_bf16(la.idx_k_proj, s_mixed, s_idx_k, idx_D, H, 1);
        vk.barrier();
        vk.dispatch(vk.p_qsa_prep, PCQsaPrep{s_qfull, s_k, s_v, s_idx_k, la.q_norm, la.k_norm,
                                             s_q, s_qgate, mtp_cache.k_addr, mtp_cache.v_addr, mtp_cache.idx_raw_addr,
                                             mtp_pos, n_q, n_kv, head_dim, rot_dim, idx_D, eps, rope_theta},
                    n_q + n_kv + 1, 1, 1);
        vk.barrier();
        uint32_t old_pools = mtp_pos / 4u;
        uint32_t new_pools = (mtp_pos + 1u) / 4u;
        if (new_pools > old_pools) {
            vk.dispatch(vk.p_qsa_pool, PCQsaPoolIdx{mtp_cache.idx_raw_addr, mtp_cache.idx_pool_addr, la.idx_k_norm,
                                                    old_pools, idx_n_h, idx_D, rot_dim, 0, eps, rope_theta},
                        new_pools - old_pools, 1, 1);
        }
        vk.end_submit_wait();
    }

    // Project captured target features [0..count-1] and write FP16 K/V to DFlash2 sliding-window ring
    void dflash2_inject_ctx(uint32_t pos0, uint32_t count) {
        if (!has_dflash2 || count == 0) return;
        uint32_t n_feat = (uint32_t)df_target_layers.size() * H;
        vk.begin_cmd();
        vk.linear_fp8(df_fc, s_df_feats, s_df_ctx, H, n_feat, count);
        vk.barrier();
        vk.dispatch(vk.p_df_rmsnorm, PCDfRmsNorm{s_df_ctx, df_hidden_norm, s_df_ctx, H, count, df_eps}, count, 1, 1);
        vk.barrier();
        for (uint32_t l = 0; l < df_n_layers; ++l) {
            const DfLayer& dl = df_layers[l];
            vk.linear_fp8(dl.kv_proj, s_df_ctx, s_df_kv_tmp, 2u * df_nkv * df_hd, H, count);
            vk.barrier();
            vk.dispatch(vk.p_df_qknorm, PCDfQkNormRope{s_df_kv_tmp, 0, dl.k_norm, 0, dl.kv_k, dl.kv_v,
                                                       pos0, count, df_W - 1u, 0u, df_eps, df_rope_theta},
                        df_nkv, count, 1);
            vk.barrier();
        }
        vk.end_submit_wait();
    }

    // Run 5-layer DFlash2 block_size=8 forward + target lm_head + top-16 + CPU greedy selector walk -> 7 draft tokens
    void dflash2_draft_block(uint32_t anchor_tok, uint32_t anchor_pos, uint32_t K_want, uint32_t out_draft[7]) {
        float* emb_dst = (float*)((uint8_t*)host_io.mapped + h_df_emb_off);
        const uint16_t* row_a = emb_ptr + (uint64_t)anchor_tok * H;
        const uint16_t* row_m = emb_ptr + (uint64_t)df_mask_tok * H;
        for (uint32_t i = 0; i < H; ++i) {
            emb_dst[i] = bf16_to_f32(row_a[i]);
            float mv = bf16_to_f32(row_m[i]);
            for (uint32_t b = 1; b < df_block; ++b) emb_dst[b * H + i] = mv;
        }

        const uint32_t B = df_block; // 8
        const uint32_t n_prop = std::min<uint32_t>(std::max<uint32_t>(K_want, 1u), B - 1u);
        const float attn_scale = 1.0f / std::sqrt((float)df_hd);

        vk.begin_cmd();
        VkBufferCopy ce{h_df_emb_off, s_df_x - df_scratch_buf.addr, (uint64_t)B * H * 4ull};
        vkCmdCopyBuffer(vk.cb, host_io.buf, df_scratch_buf.buf, 1, &ce);
        vk.transfer_barrier();

        for (uint32_t l = 0; l < df_n_layers; ++l) {
            const DfLayer& dl = df_layers[l];
            // 1. Pre-norm + attn grouped conv prepare
            vk.dispatch(vk.p_df_rmsnorm, PCDfRmsNorm{s_df_x, dl.input_ln, s_df_h, H, B, df_eps}, B, 1, 1);
            vk.barrier();
            vk.linear_fp8(dl.attn_conv_proj, s_df_h, s_df_conv_c, 512u, H, B);
            vk.barrier();
            vk.dispatch(vk.p_df_conv, PCDfGroupedConv{s_df_h, s_df_conv_c, dl.attn_conv_base, 0, s_df_hc, H, B, B, 0u},
                        (H + 63u) / 64u, B, 1);
            vk.barrier();
            // 2. QKV proj + QK norm + RoPE + causal sliding-window GQA + O proj
            vk.linear_fp8(dl.qkv_proj, s_df_hc, s_df_qkv, (df_nq + 2u * df_nkv) * df_hd, H, B);
            vk.barrier();
            vk.dispatch(vk.p_df_qknorm, PCDfQkNormRope{s_df_qkv, dl.q_norm, dl.k_norm, s_df_q, s_df_kb, s_df_vb,
                                                       anchor_pos, B, df_W - 1u, 1u, df_eps, df_rope_theta},
                        df_nq + df_nkv, B, 1);
            vk.barrier();
            vk.dispatch(vk.p_df_attn, PCDfAttn{s_df_q, s_df_kb, s_df_vb, dl.kv_k, dl.kv_v, s_df_ao,
                                               anchor_pos, B, df_W, attn_scale},
                        df_nq, B, 1);
            vk.barrier();
            vk.linear_fp8(dl.o_proj, s_df_ao, s_df_h, H, df_nq * df_hd, B);
            vk.barrier();
            // 3. Attn conv finish + residual add
            vk.dispatch(vk.p_df_conv, PCDfGroupedConv{s_df_h, s_df_conv_c, dl.attn_conv_base, s_df_x, s_df_x, H, B, B, 1u},
                        (H + 63u) / 64u, B, 1);
            vk.barrier();
            // 4. Post-attn norm + MLP grouped conv prepare
            vk.dispatch(vk.p_df_rmsnorm, PCDfRmsNorm{s_df_x, dl.post_ln, s_df_h, H, B, df_eps}, B, 1, 1);
            vk.barrier();
            vk.linear_fp8(dl.mlp_conv_proj, s_df_h, s_df_conv_c, 512u, H, B);
            vk.barrier();
            vk.dispatch(vk.p_df_conv, PCDfGroupedConv{s_df_h, s_df_conv_c, dl.mlp_conv_base, 0, s_df_hc, H, B, B, 0u},
                        (H + 63u) / 64u, B, 1);
            vk.barrier();
            // 5. SwiGLU MLP + MLP conv finish + residual add
            vk.linear_fp8(dl.gate_up_proj, s_df_hc, s_df_gu, 2u * df_I, H, B);
            vk.barrier();
            vk.dispatch(vk.p_df_swiglu, PCDfSwiGlu{s_df_gu, s_df_mid, df_I, B}, (df_I + 63u) / 64u, B, 1);
            vk.barrier();
            vk.linear_fp8(dl.down_proj, s_df_mid, s_df_h, H, df_I, B);
            vk.barrier();
            vk.dispatch(vk.p_df_conv, PCDfGroupedConv{s_df_h, s_df_conv_c, dl.mlp_conv_base, s_df_x, s_df_x, H, B, B, 1u},
                        (H + 63u) / 64u, B, 1);
            vk.barrier();
        }

        // Final norm -> take rows 1..7 -> target lm_head -> top-16
        vk.dispatch(vk.p_df_rmsnorm, PCDfRmsNorm{s_df_x, df_norm, s_df_h, H, B, df_eps}, B, 1, 1);
        vk.barrier();
        uint64_t hs_prop = s_df_h + (uint64_t)H * 4ull;
        vk.linear_fp8(lm_head_w, hs_prop, s_logits, V, H, n_prop);
        vk.barrier();
        vk.dispatch(vk.p_df_topk1, PCDfTopK1{s_logits, s_df_t1v, s_df_t1i, V, n_prop}, 256, n_prop, 1);
        vk.barrier();
        vk.dispatch(vk.p_df_topk2, PCDfTopK2{s_df_t1v, s_df_t1i, s_df_t2v, s_df_t2i, n_prop, df_out_mult}, 1, n_prop, 1);
        vk.compute_to_transfer_barrier();

        VkBufferCopy ch{hs_prop - df_scratch_buf.addr, h_df_h_off, (uint64_t)n_prop * H * 4ull};
        VkBufferCopy cv{s_df_t2v - df_scratch_buf.addr, h_df_t2v_off, (uint64_t)n_prop * 16ull * 4ull};
        VkBufferCopy ci{s_df_t2i - df_scratch_buf.addr, h_df_t2i_off, (uint64_t)n_prop * 16ull * 4ull};
        vkCmdCopyBuffer(vk.cb, df_scratch_buf.buf, host_io.buf, 1, &ch);
        vkCmdCopyBuffer(vk.cb, df_scratch_buf.buf, host_io.buf, 1, &cv);
        vkCmdCopyBuffer(vk.cb, df_scratch_buf.buf, host_io.buf, 1, &ci);
        vk.transfer_to_host_barrier();
        vk.end_submit_wait();

        // CPU greedy candidate selector walk (<0.1 ms, 0 VRAM codebooks!)
        const float* hs     = (const float*)((const uint8_t*)host_io.mapped + h_df_h_off);
        const float* unary  = (const float*)((const uint8_t*)host_io.mapped + h_df_t2v_off);
        const uint32_t* cid = (const uint32_t*)((const uint8_t*)host_io.mapped + h_df_t2i_off);

        float h_proj[7][256];
        #pragma omp parallel for collapse(2)
        for (uint32_t e = 0; e < n_prop; ++e) {
            for (uint32_t r = 0; r < df_rank; ++r) {
                const float* hr = hs + (size_t)e * H;
                const uint16_t* wr = df_hproj_ptr + (size_t)r * H;
                float acc = 0.0f;
                for (uint32_t j = 0; j < H; ++j) acc += hr[j] * bf16_to_f32(wr[j]);
                h_proj[e][r] = acc;
            }
        }

        uint32_t prev = anchor_tok;
        for (uint32_t e = 0; e < n_prop; ++e) {
            const uint16_t* prow = df_pred_cb + (size_t)prev * df_rank;
            float qv[256];
            for (uint32_t r = 0; r < df_rank; ++r) qv[r] = bf16_to_f32(prow[r]) * h_proj[e][r];
            float best_s = -1e30f;
            uint32_t best_id = cid[e * 16u];
            for (uint32_t c = 0; c < df_topk; ++c) {
                uint32_t tok = cid[e * 16u + c];
                const uint16_t* srow = df_succ_cb + (size_t)tok * df_rank;
                float dot = 0.0f;
                for (uint32_t r = 0; r < df_rank; ++r) dot += qv[r] * bf16_to_f32(srow[r]);
                float sc = unary[e * 16u + c] + dot;
                if (sc > best_s) { best_s = sc; best_id = tok; }
            }
            out_draft[e] = best_id;
            prev = best_id;
        }
    }

    void rollback_state_to_ring(uint32_t slot) {
        vk.begin_cmd();
        VkBufferCopy cp{(uint64_t)slot * state_buf.size, 0, state_buf.size};
        vkCmdCopyBuffer(vk.cb, state_ring_buf.buf, state_buf.buf, 1, &cp);
        vk.end_submit_wait();
    }

    void copy_mtp_h(uint64_t src_addr, uint64_t dst_addr) {
        vk.begin_cmd();
        VkBufferCopy cp{src_addr - scratch_buf.addr, dst_addr - scratch_buf.addr, (uint64_t)hc * H * 4ull};
        vkCmdCopyBuffer(vk.cb, scratch_buf.buf, scratch_buf.buf, 1, &cp);
        vk.end_submit_wait();
    }

    uint32_t sample_from_host_logits(float temperature, float top_p, uint32_t top_k_s, float presence_penalty,
                                     const std::vector<uint32_t>& generated, std::mt19937& rng) {
        if (temperature <= 0.0f) {
            return *(const uint32_t*)((const uint8_t*)host_io.mapped + h_argmax_off);
        }
        float* logits = (float*)((uint8_t*)host_io.mapped + h_logits_off);
        if (presence_penalty > 0.0f && !generated.empty()) {
            std::vector<uint32_t> uniq = generated;
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            for (uint32_t id : uniq) if (id < V) logits[id] -= presence_penalty;
        }
        uint32_t K = (top_k_s > 0 && top_k_s < V) ? top_k_s : 256;
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(K + 1);
        float thresh = -1e30f;
        for (uint32_t i = 0; i < V; ++i) {
            float v = logits[i];
            if (cand.size() < K || v > thresh) {
                cand.push_back({v, i});
                if (cand.size() > K * 2) {
                    std::nth_element(cand.begin(), cand.begin() + K, cand.end(),
                                     [](auto& a, auto& b) { return a.first > b.first; });
                    cand.resize(K);
                    thresh = cand[K - 1].first;
                }
            }
        }
        if (cand.size() > K) {
            std::nth_element(cand.begin(), cand.begin() + K, cand.end(),
                             [](auto& a, auto& b) { return a.first > b.first; });
            cand.resize(K);
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        float mx = cand[0].first;
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp((double)(cand[i].first - mx) / (double)temperature);
            sum += probs[i];
        }
        double cum = 0.0;
        size_t cut = cand.size();
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] /= sum;
            cum += probs[i];
            if (cum >= (double)top_p) { cut = i + 1; break; }
        }
        double norm = 0.0;
        for (size_t i = 0; i < cut; ++i) norm += probs[i];
        std::uniform_real_distribution<double> dist(0.0, norm);
        double r = dist(rng), acc = 0.0;
        for (size_t i = 0; i < cut; ++i) {
            acc += probs[i];
            if (r <= acc) return cand[i].second;
        }
        return cand[0].second;
    }

    // ---- Two-tier Q4KV save/restore ----
    bool save_slot(const std::string& path) {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const char magic[4] = {'Q','4','K','V'};
        uint32_t ver = 1, n_tok = (uint32_t)state_tokens.size();
        f.write(magic, 4);
        f.write((const char*)&ver, 4);
        f.write((const char*)&n_tok, 4);
        if (n_tok > 0) f.write((const char*)state_tokens.data(), (std::streamsize)n_tok * 4);

        // Save recurrent state_buf
        auto dump_gpu = [&](GpuBuf& src, uint64_t off, uint64_t bytes) {
            uint64_t done = 0;
            while (done < bytes) {
                uint64_t chunk = std::min<uint64_t>(bytes - done, staging_kv.size);
                vk.begin_cmd();
                VkBufferCopy cp{off + done, 0, chunk};
                vkCmdCopyBuffer(vk.cb, src.buf, staging_kv.buf, 1, &cp);
                vk.end_submit_wait();
                f.write((const char*)staging_kv.mapped, (std::streamsize)chunk);
                done += chunk;
            }
        };
        dump_gpu(state_buf, 0, state_buf.size);

        // Save active prefix of each QSA cache
        uint64_t kv_active = (uint64_t)n_tok * n_kv * head_dim * 1ull;
        uint64_t ir_active = 512ull * idx_D * 2ull;
        uint64_t ip_active = (uint64_t)(n_tok / 4u) * idx_D * 2ull;
        for (uint32_t q = 0; q < n_qsa; ++q) {
            QsaCacheLayer& qc = qsa_caches[q];
            dump_gpu(qc.buf, qc.k_addr - qc.buf.addr, kv_active);
            dump_gpu(qc.buf, qc.v_addr - qc.buf.addr, kv_active);
            dump_gpu(qc.buf, qc.idx_raw_addr - qc.buf.addr, ir_active);
            dump_gpu(qc.buf, qc.idx_pool_addr - qc.buf.addr, ip_active);
        }
        return (bool)f;
    }

    bool restore_slot(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4]; uint32_t ver = 0, n_tok = 0;
        f.read(magic, 4); f.read((char*)&ver, 4); f.read((char*)&n_tok, 4);
        if (!f || std::memcmp(magic, "Q4KV", 4) != 0 || ver != 1 || n_tok > max_ctx) return false;
        ckpts.clear();
        df_kv_valid = false;
        has_prerecorded = false;
        state_tokens.resize(n_tok);
        if (n_tok > 0) f.read((char*)state_tokens.data(), (std::streamsize)n_tok * 4);

        auto load_gpu = [&](GpuBuf& dst, uint64_t off, uint64_t bytes) {
            uint64_t done = 0;
            while (done < bytes) {
                uint64_t chunk = std::min<uint64_t>(bytes - done, staging_kv.size);
                f.read((char*)staging_kv.mapped, (std::streamsize)chunk);
                vk.begin_cmd();
                VkBufferCopy cp{0, off + done, chunk};
                vkCmdCopyBuffer(vk.cb, staging_kv.buf, dst.buf, 1, &cp);
                vk.end_submit_wait();
                done += chunk;
            }
        };
        load_gpu(state_buf, 0, state_buf.size);

        uint64_t kv_active = (uint64_t)n_tok * n_kv * head_dim * 1ull;
        uint64_t ir_active = 512ull * idx_D * 2ull;
        uint64_t ip_active = (uint64_t)(n_tok / 4u) * idx_D * 2ull;
        for (uint32_t q = 0; q < n_qsa; ++q) {
            QsaCacheLayer& qc = qsa_caches[q];
            load_gpu(qc.buf, qc.k_addr - qc.buf.addr, kv_active);
            load_gpu(qc.buf, qc.v_addr - qc.buf.addr, kv_active);
            load_gpu(qc.buf, qc.idx_raw_addr - qc.buf.addr, ir_active);
            load_gpu(qc.buf, qc.idx_pool_addr - qc.buf.addr, ip_active);
        }
        return (bool)f;
    }
};

int main(int argc, char** argv) {
    std::string model_dir, shader_dir = "./shaders", dump_logits_path;
    uint32_t max_ctx = 524288, spec_k_cli = 4;
    std::string spec_type_cli = "auto";
    bool serve_stdio = false;
    std::vector<uint32_t> cli_tokens;
    uint32_t cli_gen = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--shader-dir" && i + 1 < argc) shader_dir = argv[++i];
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--spec-k" && i + 1 < argc) spec_k_cli = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--spec-type" && i + 1 < argc) spec_type_cli = argv[++i];
        else if (a == "--serve-stdio") serve_stdio = true;
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--gen" && i + 1 < argc) cli_gen = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) cli_tokens.push_back((uint32_t)std::stoul(item));
        }
    }
    if (model_dir.empty()) {
        std::fprintf(stderr, "Usage: qwen4_vk --model-dir <dir> [--shader-dir <dir>] [--max-ctx 262144] [--serve-stdio]\n");
        return 1;
    }

    Qwen4Engine eng;
    eng.spec_type = spec_type_cli;
    eng.spec_k = spec_k_cli;
    eng.init(model_dir, shader_dir, max_ctx);

    if (!serve_stdio) {
        if (cli_tokens.empty()) cli_tokens = {9707}; // "Hello"
        auto t0 = std::chrono::steady_clock::now();
        uint32_t next_tok = 0;
        for (size_t off = 0; off < cli_tokens.size(); off += MAX_BATCH) {
            uint32_t B = (uint32_t)std::min<size_t>(MAX_BATCH, cli_tokens.size() - off);
            bool last = (off + B == cli_tokens.size());
            next_tok = eng.forward_batch(cli_tokens.data() + off, B, last, last && !dump_logits_path.empty());
            if (eng.has_dflash2 && (off + B) + eng.df_W > cli_tokens.size()) {
                eng.dflash2_inject_ctx((uint32_t)off, B);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!dump_logits_path.empty()) {
            std::ofstream lf(dump_logits_path, std::ios::binary);
            lf.write((const char*)((const uint8_t*)eng.host_io.mapped + eng.h_logits_off), (std::streamsize)eng.V * 4);
        }
        std::vector<uint32_t> gen;
        uint32_t cli_draft_n = 0, cli_draft_acc = 0, cli_rounds = 0;
        double cli_draft_ms = 0.0, cli_verify_ms = 0.0, cli_inject_ms = 0.0;
        auto g0 = std::chrono::steady_clock::now();
        if (cli_gen > 0) {
            gen.push_back(next_tok);
            if (eng.has_dflash2 && eng.spec_k > 0 && next_tok != eng.eos_id) {
                while (gen.size() < cli_gen && next_tok != eng.eos_id) {
                    uint32_t anchor_pos = (uint32_t)eng.state_tokens.size();
                    if (anchor_pos + 9u >= eng.max_ctx) break;
                    uint32_t K = std::min<uint32_t>(std::min<uint32_t>(eng.spec_k, 7u), (uint32_t)(cli_gen - gen.size()));
                    uint32_t draft[7];
                    auto _td0 = std::chrono::steady_clock::now();
                    eng.dflash2_draft_block(next_tok, anchor_pos, K, draft);
                    auto _td1 = std::chrono::steady_clock::now();
                    cli_draft_ms += std::chrono::duration<double, std::milli>(_td1 - _td0).count();
                    uint32_t vtoks[8]; vtoks[0] = next_tok;
                    for (uint32_t k = 0; k < K; ++k) vtoks[k + 1] = draft[k];
                    cli_draft_n += K; cli_rounds++;
                    uint32_t preds[8];
                    eng.forward_batch(vtoks, K + 1u, false, false, true, preds);
                    auto _td2 = std::chrono::steady_clock::now();
                    cli_verify_ms += std::chrono::duration<double, std::milli>(_td2 - _td1).count();
                    uint32_t n_acc = 0;
                    while (n_acc < K && preds[n_acc] == vtoks[n_acc + 1]) ++n_acc;
                    cli_draft_acc += n_acc;
                    if (n_acc < K) {
                        eng.state_tokens.resize(anchor_pos + n_acc + 1u);
                        eng.rollback_state_to_ring(n_acc);
                    }
                    eng.dflash2_inject_ctx(anchor_pos, n_acc + 1u);
                    auto _td3 = std::chrono::steady_clock::now();
                    cli_inject_ms += std::chrono::duration<double, std::milli>(_td3 - _td2).count();
                    bool hit_eos = false;
                    for (uint32_t j = 0; j < n_acc && gen.size() < cli_gen; ++j) {
                        gen.push_back(vtoks[j + 1]);
                        if (vtoks[j + 1] == eng.eos_id) { hit_eos = true; next_tok = eng.eos_id; break; }
                    }
                    if (!hit_eos && gen.size() < cli_gen) {
                        next_tok = preds[n_acc];
                        gen.push_back(next_tok);
                    }
                }
            } else {
                for (uint32_t s = 1; s < cli_gen && next_tok != eng.eos_id; ++s) {
                    next_tok = eng.forward_batch(&next_tok, 1, true, false);
                    gen.push_back(next_tok);
                }
            }
        }
        auto g1 = std::chrono::steady_clock::now();
        double gen_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
        if (cli_rounds > 0) std::fprintf(stderr, "DFlash2 timing/round: draft=%.2fms verify=%.2fms inject=%.2fms total=%.2fms\n", cli_draft_ms/cli_rounds, cli_verify_ms/cli_rounds, cli_inject_ms/cli_rounds, gen_ms/cli_rounds);
        std::printf("{\"prefill_tok\":%zu,\"prefill_ms\":%.2f,\"first_tok\":%u,\"gen_tok\":%zu,\"gen_tps\":%.2f,\"draft_n\":%u,\"draft_acc\":%u,\"rounds\":%u,\"generated\":[",
                    cli_tokens.size(), pref_ms, gen.empty() ? next_tok : gen[0], gen.size(),
                    gen.size() > 1 ? (double)(gen.size() - 1) * 1000.0 / std::max(gen_ms, 0.01) : 0.0,
                    cli_draft_n, cli_draft_acc, cli_rounds);
        for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%u", i ? "," : "", gen[i]);
        std::printf("]}\n");
        return 0;
    }

    // Stdio JSON-lines server mode (matches olmicro_vk / r9700-model-hub)
    std::cout << "READY\n" << std::flush;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        JsonVal req = parse_json_str(line);
        std::string action = req.get("action") ? req.get("action")->as_str() : "";
        if (action == "generate") {
            std::vector<uint32_t> prompt;
            if (auto* tv = req.get("tokens")) {
                for (const auto& x : tv->arr) prompt.push_back((uint32_t)x.as_int());
            }
            uint32_t max_new = req.get("max_new_tokens") ? (uint32_t)req.get("max_new_tokens")->as_int(256) : 256;
            float temp = req.get("temperature") ? (float)req.get("temperature")->as_double(0.0) : 0.0f;
            float top_p = req.get("top_p") ? (float)req.get("top_p")->as_double(0.95) : 0.95f;
            uint32_t top_k_s = req.get("top_k") ? (uint32_t)req.get("top_k")->as_int(20) : 20;
            float pres_pen = req.get("presence_penalty") ? (float)req.get("presence_penalty")->as_double(0.0) : 0.0f;
            uint32_t seed = req.get("seed") ? (uint32_t)req.get("seed")->as_int(42) : 42;
            std::vector<uint32_t> stop_ids = {eng.eos_id};
            if (auto* sv = req.get("stop_ids")) {
                stop_ids.clear();
                for (const auto& x : sv->arr) stop_ids.push_back((uint32_t)x.as_int());
            }
            std::mt19937 rng(seed);

            // Prefix reuse via live state or deepest 4-aligned GDN/PLE state checkpoint
            uint32_t cached = eng.restore_best_checkpoint(prompt);
            // Save a 4-aligned checkpoint right before the assistant/<think> suffix (~8 tokens)
            size_t turn_ckpt_pos = (prompt.size() > 8) ? ((prompt.size() - 8) & ~size_t(3)) : 0;

            auto t0 = std::chrono::steady_clock::now();
            bool need_host_logits = (temp > 0.0f);
            if (need_host_logits) eng.df_kv_valid = false;
            uint32_t first_tok = eng.eos_id;
            uint32_t last_prefill_B = 1u;
            for (size_t off = cached; off < prompt.size(); ) {
                size_t step = std::min<size_t>(MAX_BATCH, prompt.size() - off);
                size_t next_4k = ((off / 4096u) + 1u) * 4096u;
                if (next_4k < turn_ckpt_pos && off + step > next_4k) {
                    step = next_4k - off;
                }
                if (turn_ckpt_pos > off && off + step > turn_ckpt_pos) {
                    step = turn_ckpt_pos - off;
                }
                uint32_t B = (uint32_t)step;
                last_prefill_B = B;
                bool last = (off + B == prompt.size());
                uint32_t argm = eng.forward_batch(prompt.data() + off, B, last, last && need_host_logits);
                if (last) first_tok = need_host_logits ? eng.sample_from_host_logits(temp, top_p, top_k_s, pres_pen, {}, rng) : argm;
                if (eng.has_dflash2 && !need_host_logits && prompt.size() <= eng.df_W && eng.df_kv_valid) {
                    eng.dflash2_inject_ctx((uint32_t)off, B);
                }
                if (eng.has_mtp && !need_host_logits && prompt.size() <= 512) {
                    for (uint32_t b = 0; b < B; ++b) {
                        size_t pos = off + b;
                        if (pos + 1 < prompt.size()) {
                            eng.mtp_prefill_kv_step(prompt[pos + 1], (uint32_t)pos,
                                                    eng.s_mtp_h_save + (uint64_t)b * eng.hc * eng.H * 4ull);
                        }
                    }
                }
                off += B;
                if (off == turn_ckpt_pos || (off < turn_ckpt_pos && (off % 4096 == 0))) {
                    eng.save_checkpoint();
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::vector<uint32_t> gen;
            auto is_stop = [&](uint32_t id) {
                return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end();
            };
            bool do_stream = req.get("stream") ? req.get("stream")->as_bool(false) : false;
            uint32_t req_spec_k = req.get("spec_k") ? (uint32_t)req.get("spec_k")->as_int(eng.spec_k) : eng.spec_k;
            uint32_t draft_total = 0, draft_accepted = 0;
            bool use_dflash2 = eng.has_dflash2 && eng.df_kv_valid && req_spec_k > 0 && !need_host_logits && prompt.size() <= eng.df_W;
            bool use_mtp = !use_dflash2 && eng.has_mtp && req_spec_k > 0 && !need_host_logits && prompt.size() <= 512;
            if (max_new > 0) {
                gen.push_back(first_tok);
                if (do_stream) std::cout << "{\"token\":" << first_tok << "}\n" << std::flush;
                uint32_t cur_tok = first_tok;
                if (use_dflash2 && !is_stop(cur_tok) && gen.size() < max_new) {
                    while (gen.size() < max_new && !is_stop(cur_tok)) {
                        uint32_t anchor_pos = (uint32_t)eng.state_tokens.size();
                        if (anchor_pos + 9u >= eng.max_ctx) break;
                        uint32_t K = std::min<uint32_t>(std::min<uint32_t>(req_spec_k, 7u), (uint32_t)(max_new - gen.size()));
                        uint32_t draft[7];
                        eng.dflash2_draft_block(cur_tok, anchor_pos, K, draft);
                        uint32_t vtoks[8]; vtoks[0] = cur_tok;
                        for (uint32_t k = 0; k < K; ++k) vtoks[k + 1] = draft[k];
                        draft_total += K;
                        uint32_t preds[8];
                        eng.forward_batch(vtoks, K + 1u, false, false, true, preds);
                        uint32_t n_acc = 0;
                        while (n_acc < K && preds[n_acc] == vtoks[n_acc + 1]) ++n_acc;
                        draft_accepted += n_acc;
                        if (n_acc < K) {
                            eng.state_tokens.resize(anchor_pos + n_acc + 1u);
                            eng.rollback_state_to_ring(n_acc);
                        }
                        eng.dflash2_inject_ctx(anchor_pos, n_acc + 1u);
                        bool hit_stop = false;
                        for (uint32_t j = 0; j < n_acc && gen.size() < max_new; ++j) {
                            uint32_t t = vtoks[j + 1];
                            gen.push_back(t);
                            if (do_stream) std::cout << "{\"token\":" << t << "}\n" << std::flush;
                            if (is_stop(t)) { hit_stop = true; cur_tok = t; break; }
                        }
                        if (!hit_stop && gen.size() < max_new) {
                            uint32_t bonus = preds[n_acc];
                            gen.push_back(bonus);
                            if (do_stream) std::cout << "{\"token\":" << bonus << "}\n" << std::flush;
                            cur_tok = bonus;
                        }
                    }
                } else if (use_mtp && !is_stop(cur_tok) && gen.size() < max_new) {
                    // Last prefill batch size was ((prompt.size() - cached - 1) % MAX_BATCH) + 1
                    uint32_t last_b = last_prefill_B - 1u;
                    eng.copy_mtp_h(eng.s_mtp_h_save + (uint64_t)last_b * eng.hc * eng.H * 4ull, eng.s_mtp_h_cur);
                    uint32_t mtp_pos = (uint32_t)prompt.size() - 1u;
                    while (gen.size() < max_new && !is_stop(cur_tok)) {
                        if (eng.state_tokens.size() + req_spec_k + 2 >= eng.max_ctx) break;
                        uint32_t K = std::min<uint32_t>(req_spec_k, (uint32_t)(max_new - gen.size()));
                        if (K > 3u) K = 3u;
                        uint32_t vtoks[4];
                        vtoks[0] = cur_tok;
                        uint64_t h_in = eng.s_mtp_h_cur;
                        for (uint32_t k = 0; k < K; ++k) {
                            uint32_t d = eng.mtp_draft_step(vtoks[k], mtp_pos + k, h_in);
                            vtoks[k + 1] = d;
                            h_in = eng.s_mtp_h_next;
                        }
                        draft_total += K;
                        uint32_t pos0 = (uint32_t)eng.state_tokens.size();
                        uint32_t preds[4];
                        eng.forward_batch(vtoks, K + 1u, false, false, true, preds);
                        uint32_t n_acc = 0;
                        while (n_acc < K && preds[n_acc] == vtoks[n_acc + 1]) {
                            ++n_acc;
                        }
                        draft_accepted += n_acc;
                        if (n_acc < K) {
                            eng.state_tokens.resize(pos0 + n_acc + 1u);
                            eng.rollback_state_to_ring(n_acc);
                        }
                        // Emit accepted drafts + bonus token preds[n_acc]
                        bool hit_stop = false;
                        for (uint32_t j = 0; j < n_acc && gen.size() < max_new; ++j) {
                            uint32_t t = vtoks[j + 1];
                            gen.push_back(t);
                            if (do_stream) std::cout << "{\"token\":" << t << "}\n" << std::flush;
                            if (is_stop(t)) { hit_stop = true; cur_tok = t; break; }
                        }
                        if (!hit_stop && gen.size() < max_new) {
                            uint32_t bonus = preds[n_acc];
                            gen.push_back(bonus);
                            if (do_stream) std::cout << "{\"token\":" << bonus << "}\n" << std::flush;
                            cur_tok = bonus;
                        }
                        eng.copy_mtp_h(eng.s_mtp_h_save + (uint64_t)n_acc * eng.hc * eng.H * 4ull, eng.s_mtp_h_cur);
                        mtp_pos = pos0 + n_acc;
                    }
                } else {
                    for (uint32_t s = 1; s < max_new && !is_stop(cur_tok); ++s) {
                        if (eng.state_tokens.size() + 1 >= eng.max_ctx) break;
                        uint32_t argm = eng.forward_batch(&cur_tok, 1, true, need_host_logits);
                        cur_tok = need_host_logits ? eng.sample_from_host_logits(temp, top_p, top_k_s, pres_pen, gen, rng) : argm;
                        gen.push_back(cur_tok);
                        if (do_stream) std::cout << "{\"token\":" << cur_tok << "}\n" << std::flush;
                    }
                }
            }
            auto t2 = std::chrono::steady_clock::now();
            double gen_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

            std::ostringstream os;
            os << "{\"generated\":[";
            for (size_t i = 0; i < gen.size(); ++i) os << (i ? "," : "") << gen[i];
            os << "],\"cached_tokens\":" << cached
               << ",\"prompt_tokens\":" << prompt.size()
               << ",\"prefill_ms\":" << pref_ms
               << ",\"gen_ms\":" << gen_ms
               << ",\"gen_tps\":" << (gen.size() > 1 ? (double)(gen.size() - 1) * 1000.0 / std::max(gen_ms, 0.01) : 0.0) << ",\"draft_n\":" << draft_total << ",\"draft_n_accepted\":" << draft_accepted
               << "}\n";
            std::cout << os.str() << std::flush;
        } else if (action == "save_slot") {
            std::string path = req.get("path") ? req.get("path")->as_str() : "";
            auto t0 = std::chrono::steady_clock::now();
            bool ok = eng.save_slot(path);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "{\"ok\":" << (ok ? "true" : "false") << ",\"n_tokens\":" << eng.state_tokens.size()
                      << ",\"ms\":" << ms << "}\n" << std::flush;
        } else if (action == "restore_slot") {
            std::string path = req.get("path") ? req.get("path")->as_str() : "";
            auto t0 = std::chrono::steady_clock::now();
            bool ok = eng.restore_slot(path);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "{\"ok\":" << (ok ? "true" : "false") << ",\"n_tokens\":" << eng.state_tokens.size()
                      << ",\"ms\":" << ms << "}\n" << std::flush;
        } else if (action == "profile") {
            std::vector<uint32_t> prompt;
            if (auto* tv = req.get("tokens")) {
                for (const auto& x : tv->arr) prompt.push_back((uint32_t)x.as_int());
            }
            if (prompt.empty()) prompt = {9419, 11, 703, 525, 498, 30};
            uint32_t steps = req.get("steps") ? (uint32_t)req.get("steps")->as_int(16) : 16;
            uint32_t pbatch = req.get("batch") ? (uint32_t)req.get("batch")->as_int(1) : 1;
            if (steps < 1) steps = 1;
            if (pbatch < 1) pbatch = 1;
            if (pbatch > 8) pbatch = 8;
            eng.reset_state();
            uint32_t cur_tok = 0;
            for (size_t off = 0; off < prompt.size(); off += MAX_BATCH) {
                uint32_t B = (uint32_t)std::min<size_t>(MAX_BATCH, prompt.size() - off);
                bool last = (off + B == prompt.size());
                cur_tok = eng.forward_batch(prompt.data() + off, B, last, false);
            }
            // Warmup 1 step
            cur_tok = eng.forward_batch(&cur_tok, 1, true, false);
            std::map<std::string, double> acc_us;
            double wall_us_sum = 0.0, gpu_total_us_sum = 0.0;
            eng.prof_active = true;
            for (uint32_t s = 0; s < steps; ++s) {
                auto t0 = std::chrono::steady_clock::now();
                uint32_t btoks[8]; uint32_t vout[8];
                for (uint32_t bi = 0; bi < pbatch; ++bi) btoks[bi] = cur_tok;
                cur_tok = (pbatch > 1) ? eng.forward_batch(btoks, pbatch, false, false, true, vout)
                                       : eng.forward_batch(&cur_tok, 1, true, false);
                wall_us_sum += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (eng.prof_q > 0) {
                    std::vector<uint64_t> ts(eng.prof_q);
                    vkGetQueryPoolResults(eng.vk.dev, eng.vk.qp, 0, eng.prof_q, eng.prof_q * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                    if (eng.prof_total_q1 > eng.prof_total_q0 && eng.prof_total_q1 < eng.prof_q) {
                        gpu_total_us_sum += (double)(ts[eng.prof_total_q1] - ts[eng.prof_total_q0]) * (double)eng.vk.ts_period_ns * 1e-3;
                    }
                    for (const auto& sp : eng.prof_spans) {
                        double us = (double)(ts[sp.second.second] - ts[sp.second.first]) * (double)eng.vk.ts_period_ns * 1e-3;
                        acc_us[sp.first] += us;
                    }
                }
            }
            eng.prof_active = false;
            // Measure true non-profiled wall time & CPU-record vs GPU-submit/wait split
            double real_wall_us = 0.0, real_wait_us = 0.0, real_prep_us = 0.0;
            if (pbatch == 1) {
                for (uint32_t s = 0; s < steps; ++s) {
                    auto rt0 = std::chrono::steady_clock::now();
                    cur_tok = eng.forward_batch(&cur_tok, 1, true, false);
                    real_wall_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - rt0).count();
                    real_wait_us += eng.vk.last_submit_wait_us;
                    real_prep_us += eng.vk.last_host_prep_us;
                }
                real_wall_us /= (double)steps;
                real_wait_us /= (double)steps;
                real_prep_us /= (double)steps;
            }
            double real_cpu_us = std::max(0.0, real_wall_us - real_wait_us);
            double gpu_us = 0.0;
            for (auto& kv : acc_us) { kv.second /= (double)steps; gpu_us += kv.second; }
            double wall_us = wall_us_sum / (double)steps;
            double overhead_us = std::max(0.0, wall_us - gpu_us);
            double gpu_tps = gpu_us > 0 ? 1e6 / gpu_us : 0.0;
            double wall_tps = wall_us > 0 ? 1e6 / wall_us : 0.0;
            double active_bytes = 3056.0e6;
            double eff_gb_s = gpu_us > 0 ? (active_bytes / 1e9) / (gpu_us * 1e-6) : 0.0;
            std::ostringstream os;
            os << "{\"steps\":" << steps << ",\"ts_period_ns\":" << eng.vk.ts_period_ns
               << ",\"gpu_us\":" << gpu_us << ",\"gpu_total_us\":" << (gpu_total_us_sum / (double)steps) << ",\"wall_us\":" << wall_us << ",\"overhead_us\":" << overhead_us
               << ",\"gpu_tok_s\":" << gpu_tps << ",\"wall_tok_s\":" << wall_tps
               << ",\"real_wall_us\":" << real_wall_us << ",\"real_cpu_us\":" << real_cpu_us
               << ",\"real_prep_us\":" << real_prep_us << ",\"real_rec_us\":" << std::max(0.0, real_cpu_us - real_prep_us) << ",\"real_wait_us\":" << real_wait_us << ",\"real_tok_s\":" << (real_wall_us > 0 ? 1e6 / real_wall_us : 0.0)
               << ",\"active_weight_bytes\":" << (uint64_t)active_bytes
               << ",\"eff_gb_s\":" << eff_gb_s << ",\"roofline_gb_s\":640.0,\"roofline_pct\":" << (eff_gb_s / 640.0 * 100.0)
               << ",\"ops\":{";
            bool first = true;
            for (const auto& kv : acc_us) {
                os << (first ? "" : ",") << "\"" << kv.first << "\":{\"us\":" << kv.second
                   << ",\"pct\":" << (gpu_us > 0 ? kv.second / gpu_us * 100.0 : 0.0) << "}";
                first = false;
            }
            os << "}}\n";
            std::cout << os.str() << std::flush;
        } else if (action == "reset") {
            eng.reset_state();
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else {
            std::cout << "{\"error\":\"unknown action\"}\n" << std::flush;
        }
    }
    return 0;
}
