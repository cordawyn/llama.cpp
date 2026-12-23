#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP

#include "ime.h"

#include "binary-ops.h"
#include "common.h"
#include "ggml-backend-impl.h"
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ime_env.h"
#include "ime_kernels.h"
#include "ops.h"
#include "repack.h"
#include "rvv_kernels.h"
#include "spine_mem_pool.h"
#include "spacemit_spert_adapter.h"
#include "traits.h"
#include "vec.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>  // for GGML_ASSERT
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
// clang-format off
#if defined(__riscv)

#if !defined(__riscv_v) || !defined(__riscv_v_intrinsic)
#error "riscv v extension or v_intrinsic not enabled"
#else
#include <riscv_vector.h>
#endif

#if !defined(__riscv_zfh) || !defined(__riscv_zvfh)
#error "riscv zfh extension not enabled, GGML_RV_ZFH and GGML_RV_ZVFH must be defined to 1"
#endif

#if !defined(__riscv_zba)
#error "riscv zba extension not enabled, GGML_RV_ZBA must be defined to 1"
#endif

#if defined(RISCV64_SPACEMIT_IME1) || defined(RISCV64_SPACEMIT_IME2)
#else
#error "RISCV64_SPACEMIT_IME1 or RISCV64_SPACEMIT_IME2 not defined"
#endif

#else

#error "riscv not enabled in this build"

#endif

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Woverlength-strings"
#pragma GCC diagnostic ignored "-Wcast-qual"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

// clang-format on

extern "C" {
extern void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value);
extern int  ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value);
}

static size_t ggml_backend_cpu_riscv64_spacemit_nbytes(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor);

namespace ggml::cpu::riscv64_spacemit {

struct TLSContext {
    int       cpu_id{ -1 };
    cpu_set_t cpuset;
    void *    tcm_buffer{ nullptr };
    size_t    tcm_buffer_size{ 0 };
};

thread_local TLSContext tls_context;

// The calling thread's TCM block: spert's shared buffer inside one of its tiles, else the block
// a threadpool thread took (the default, without GGML_SPACEMIT_SPERT=1).
static void * tcm_block(long * size) {
    if (spacemit_spert_in_tile()) {
        return spacemit_spert_shared_buffer(size);
    }
    *size = (long) tls_context.tcm_buffer_size;
    return tls_context.tcm_buffer;
}

// Repacks a 3-D (MoE) weight one expert at a time, on GGML_SPACEMIT_REPACK_THREADS threads
// (default: all CPUs; 1 keeps the serial repack). Ported from SpaceMIT's fork (#55), which
// runs it on its own runtime. With ne[1] % 32 == 0 no row group straddles two experts, so
// the bytes equal one serial call. dst_slab is the kernels' expert stride, not the
// allocation / n_expert: Q4_1 and Q4_K allocate more than the layout uses. Returns false,
// having written nothing, when the tensor does not qualify; the caller then repacks serially.
template <typename Fn>
static bool repack_experts_parallel(ggml_tensor * t, const void * data, size_t data_size, size_t dst_slab, const Fn & fn,
                                    int & ret) {
    const int64_t n_expert = t->ne[2] * t->ne[3];
    if (n_expert < 2 || t->ne[1] % 32 != 0 || t->nb[3] != t->ne[2] * t->nb[2] ||
        data_size != (size_t) n_expert * t->nb[2] ||
        (size_t) n_expert * dst_slab > ::ggml_backend_cpu_riscv64_spacemit_nbytes(nullptr, t)) {
        return false;
    }
    int64_t      n_threads = std::thread::hardware_concurrency();
    const char * env       = getenv("GGML_SPACEMIT_REPACK_THREADS");
    if (env != nullptr) {
        n_threads = atoi(env);
    }
    n_threads = std::min(n_threads, n_expert);
    if (n_threads < 2) {
        return false;
    }

    const size_t         src_slab = t->nb[2];
    std::atomic<int64_t> next{ 0 };
    std::atomic<int>     err{ 0 };
    const auto           work = [&]() {
        for (int64_t e; (e = next.fetch_add(1)) < n_expert;) {
            ggml_tensor view = *t;
            view.ne[2]       = 1;
            view.ne[3]       = 1;
            view.data        = (char *) t->data + e * dst_slab;
            const int r      = fn(&view, (const char *) data + e * src_slab, src_slab);
            if (r != 0) {
                err.store(r);
            }
        }
    };
    std::vector<std::thread> threads;
    for (int64_t i = 1; i < n_threads; ++i) {
        threads.emplace_back(work);
    }
    work();
    for (auto & th : threads) {
        th.join();
    }
    ret = err.load();
    return true;
}

// The IME2 kernels store whole vectors of 32 floats (VLEN 1024, e32, m1) whatever count_n is, so a
// partial last panel (an output size not a multiple of 32, as Qwen4's 260) wrote 28 floats past each
// row: into the next row's first columns, and past the end of the output. The full panels go to the
// kernel as they are; a partial one is computed into a 32-wide tile and only its columns copied.
static size_t ime_gemm(const spacemit_kernels::gemm_kernel_quantize_def & kernel, size_t row_stride_b, size_t blk_len,
                       const uint8_t * a, const uint8_t * b, const uint8_t * b_zp, float * c, size_t count_m,
                       size_t count_n, size_t k_blks, size_t ldc) {
    constexpr size_t panel  = 32;
    const size_t     n_full = count_n / panel * panel;
    size_t           rows   = 0;
    if (n_full > 0) {
        rows = kernel(blk_len, a, b, b_zp, c, count_m, n_full, k_blks, ldc);
    }
    const size_t n_tail = count_n - n_full;
    if (n_tail > 0) {
        alignas(64) float tile[8 * panel];  // the kernels handle at most 4 rows a call
        const uint8_t *   b_tail  = b + n_full * row_stride_b;
        const uint8_t *   zp_tail = b_zp == b ? b_tail : b_zp;
        rows = kernel(blk_len, a, b_tail, zp_tail, tile, count_m, n_tail, k_blks, panel);
        GGML_ASSERT(rows <= 8);
        for (size_t r = 0; r < rows; r++) {
            memcpy(c + r * ldc + n_full, tile + r * panel, n_tail * sizeof(float));
        }
    }
    return rows;
}

// The 8-row A layout of ime2::gemm_kernel_i8i8_m8: per k-block [f32 * 8] [s16 * 8] [16 B padding]
// [int8 * 32 * 8], 40 B a row; data 64-byte aligned when the block is.
static constexpr size_t q8_r8_row_blk_size(size_t blk_len) {
    return (8 * (sizeof(float) + sizeof(int16_t)) + 16 + 8 * blk_len) / 8;
}

// Rows 0-7 of a (rows count_k apart) into that layout, through two runs of the 4-row quantiser.
static void quantize_a_8row_i8(const spacemit_kernels::quantize_a_row_def & quantize_4row,
                               size_t                                       blk_len,
                               const float *                                a,
                               size_t                                       count_k,
                               uint8_t *                                    out) {
    const size_t                      s4     = 4 * spacemit_kernels::q8_blk_size(blk_len, true);
    const size_t                      s8     = 8 * q8_r8_row_blk_size(blk_len);
    const size_t                      k_blks = spacemit_kernels::div_round_up(count_k, blk_len);
    thread_local std::vector<uint8_t> tmp;
    tmp.resize(2 * k_blks * s4);
    quantize_4row(blk_len, a, count_k, tmp.data());
    quantize_4row(blk_len, a + 4 * count_k, count_k, tmp.data() + k_blks * s4);
    for (size_t kb = 0; kb < k_blks; kb++) {
        const uint8_t * lo = tmp.data() + kb * s4;
        const uint8_t * hi = lo + k_blks * s4;
        uint8_t *       d  = out + kb * s8;
        memcpy(d, lo, 16);           // scales
        memcpy(d + 16, hi, 16);
        memcpy(d + 32, lo + 16, 8);  // sums
        memcpy(d + 40, hi + 16, 8);
        memset(d + 48, 0, 16);
        memcpy(d + 64, lo + 24, 4 * blk_len);
        memcpy(d + 64 + 4 * blk_len, hi + 24, 4 * blk_len);
    }
}

// An 8-token tile of ime2::moe_r8_gemm_kernel_i8i4 from 8 rows quantised by rvv::quantize_a_row_i8
// (k-blocks of [f32 scale] [s16 sum] [int8 * 32]): per k-block [f32 scale * 8] [f32 sum * 8], then
// the low and the high nibbles of the 8 rows, 16 B a row (k = 2 * byte + nibble, low first).
static constexpr size_t q4_r8_tile_blk_size = 320;

static void build_q4_r8_tile(const uint8_t * const * rows, size_t k_blks, uint8_t * out) {
    constexpr size_t src_blk = sizeof(float) + sizeof(int16_t) + 32;
    for (size_t kb = 0; kb < k_blks; kb++) {
        uint8_t * d = out + kb * q4_r8_tile_blk_size;
        for (int r = 0; r < 8; r++) {
            const uint8_t * src = rows[r] + kb * src_blk;
            int16_t         sum;
            memcpy(d + r * 4, src, 4);
            memcpy(&sum, src + 4, 2);
            const float fsum = sum;
            memcpy(d + 32 + r * 4, &fsum, 4);
            const uint8_t * q  = src + 6;
            uint8_t *       lo = d + 64 + 16 * r;
            uint8_t *       hi = d + 192 + 16 * r;
            for (int k = 0; k < 32; k += 2) {
                lo[k / 2] = (uint8_t) ((q[k] & 15) | (q[k + 1] & 15) << 4);
                hi[k / 2] = (uint8_t) ((q[k] >> 4) | (q[k + 1] >> 4) << 4);
            }
        }
    }
}

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS> constexpr size_t get_repacked_block_type_size() {
    if constexpr (std::is_same_v<BLOC_TYPE, block_q6_K> || std::is_same_v<BLOC_TYPE, block_q8_0> ||
                  std::is_same_v<BLOC_TYPE, ggml_fp8_e4m3_t>) {
        return sizeof(block_q8_0);
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0>) {
        return sizeof(block_q4_0) * INTER_SIZE / QK4_0;
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_1> || std::is_same_v<BLOC_TYPE, block_q4_K>) {
        return (sizeof(block_q4_0) + sizeof(uint8_t)) * INTER_SIZE / QK4_1;
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q2_K>) {
        return sizeof(spacemit_kernels::nrow_block_q2_k<1>);
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q3_K>) {
        return sizeof(spacemit_kernels::nrow_block_q3_k<1>);
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_mxfp4>) {
        return sizeof(spacemit_kernels::nrow_block_mxfp4<1>);
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q5_1> || std::is_same_v<BLOC_TYPE, block_q5_K>) {
        return sizeof(spacemit_kernels::nrow_block_q5_1<1>);
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q5_0>) {
        return sizeof(spacemit_kernels::nrow_block_q5_0<1>);
    } else {
        assert(false);
        return 0;
    }
}

template <typename BLOC_TYPE> constexpr bool block_type_has_zp() {
    if constexpr (std::is_same_v<BLOC_TYPE, block_q6_K> || std::is_same_v<BLOC_TYPE, block_q8_0> ||
                  std::is_same_v<BLOC_TYPE, ggml_fp8_e4m3_t> ||
                  std::is_same_v<BLOC_TYPE, block_q3_K> || std::is_same_v<BLOC_TYPE, block_q4_0> ||
                  std::is_same_v<BLOC_TYPE, block_mxfp4> || std::is_same_v<BLOC_TYPE, block_q5_0>) {
        return false;
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_1> || std::is_same_v<BLOC_TYPE, block_q4_K> ||
                         std::is_same_v<BLOC_TYPE, block_q2_K> || std::is_same_v<BLOC_TYPE, block_q5_1> ||
                         std::is_same_v<BLOC_TYPE, block_q5_K>) {
        return true;
    } else {
        assert(false);
        return false;
    }
}

class tensor_traits_base : public ggml::cpu::tensor_traits {
  public:
    virtual int repack(ggml_tensor * t, const void * data, size_t data_size) = 0;
};

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS> class tensor_traits : public tensor_traits_base {
    bool work_size(int /* n_threads */, const ggml_tensor * op, size_t & size) override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                {
                    int64_t src1_nelements = ggml_nelements(op->src[1]);

                    if constexpr (std::is_same_v<BLOC_TYPE, block_q2_K> || std::is_same_v<BLOC_TYPE, block_q3_K>) {
                        size =
                            spacemit_kernels::div_round_up(src1_nelements, QK_K) * spacemit_kernels::q8k_blk_size(QK_K);
                    } else if constexpr (INTER_SIZE == QK4_0) {
                        // the larger of the 4-row and 8-row layouts, and room to align to 64 bytes
                        size = spacemit_kernels::div_round_up(src1_nelements, QK4_0) *
                                   std::max(spacemit_kernels::q8_blk_size(QK4_0, true), q8_r8_row_blk_size(QK4_0)) +
                               64;
                    } else if constexpr (INTER_SIZE == 256) {
                        size = spacemit_kernels::div_round_up(src1_nelements, 256) *
                               spacemit_kernels::q8_hp_blk_size(256, true, true);
                    } else {
                        GGML_ABORT("unsupported block type");
                    }

                    size = GGML_PAD(size, sizeof(int64_t));

                    return true;
                }
            case GGML_OP_MUL_MAT_ID:
                {
                    int64_t src1_nelements = ggml_nelements(op->src[1]);

                    if constexpr (std::is_same_v<BLOC_TYPE, block_q2_K> || std::is_same_v<BLOC_TYPE, block_q3_K>) {
                        size =
                            spacemit_kernels::div_round_up(src1_nelements, QK_K) * spacemit_kernels::q8k_blk_size(QK_K);
                    } else if constexpr (INTER_SIZE == QK4_0) {
                        size = spacemit_kernels::div_round_up(src1_nelements, QK4_0) *
                               spacemit_kernels::q8_blk_size(QK4_0, true);
                    } else if constexpr (INTER_SIZE == 256) {
                        size = spacemit_kernels::div_round_up(src1_nelements, 256) *
                               spacemit_kernels::q8_hp_blk_size(256, true, true);
                    } else {
                        GGML_ABORT("unsupported block type");
                    }

                    size = GGML_PAD(size, sizeof(int64_t));

                    const int64_t ne02 = op->src[0]->ne[2];  // n_as, n_expert
                    const int64_t ne12 = op->src[1]->ne[2];  // n_tokens

                    const size_t sizeof_mmid_row_mapping = sizeof(int64_t);
                    size += sizeof_mmid_row_mapping * ne02 * (ne12 + 1) + (ne02 + 1) * sizeof(int64_t);

                    if constexpr (INTER_SIZE == QK4_0) {
                        // the experts' 8-token tiles, at most one per 8 of their rows (tokens x experts used:
                        // src1 may hold one row for all of a token's experts), and where each expert's start
                        const int64_t rows = op->src[2]->ne[0] * op->src[2]->ne[1];
                        size +=
                            ne02 * sizeof(int64_t) + 64 +
                            rows * spacemit_kernels::div_round_up(op->src[1]->ne[0], QK4_0) * (q4_r8_tile_blk_size / 8);
                    }

                    size = GGML_PAD(size, sizeof(int64_t));

                    return true;
                }
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    bool compute_forward(ggml_compute_params * params, ggml_tensor * op) override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                switch (op->src[0]->type) {
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_MXFP4:
                        forward_mul_mat(params, op);
                        return true;
                    default:
                        // GGML_ABORT("fatal error: unsupported type for src0 in MUL_MAT");
                        return false;
                }
                break;
            case GGML_OP_MUL_MAT_ID:
                switch (op->src[0]->type) {
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q5_K:
                        //case GGML_TYPE_MXFP4:
                        forward_mul_mat_id(params, op);
                        return true;
                    default:
                        // GGML_ABORT("fatal error: unsupported type for src0 in MUL_MAT_ID");
                        return false;
                }
                break;
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    void forward_mul_mat(ggml_compute_params * params, ggml_tensor * op) {
        constexpr size_t a_blk_len = INTER_SIZE;
        constexpr size_t b_blk_len = INTER_SIZE;

        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        int ith = params->ith;
        int nth = params->nth;

        [[maybe_unused]] const enum ggml_type type = src0->type;

        void *        w_data  = (void *) src0->data;
        const float * feature = (const float *) src1->data;
        float *       output  = (float *) dst->data;

        const int64_t gemm_m = ne11 * ne12 * ne13;
        const int64_t gemm_k = ne10;
        const int64_t gemm_n = ne01;

        spacemit_kernels::quantize_a_row_def       quantize_a_row_i8;
        spacemit_kernels::quantize_a_row_def       quantize_a_4row_i8;
        spacemit_kernels::gemm_kernel_quantize_def gemm_kernel;
        bool                                       set_kernel_impl = false;

        int64_t block_stride_a = spacemit_kernels::q8_blk_size(a_blk_len);
        bool    rows8          = false;  // A in groups of 8 rows, for ime2::gemm_kernel_i8i8_r8

#if defined(RISCV64_SPACEMIT_IME2)
        if (!set_kernel_impl && (global_spine_env_info.use_ime2)) {
            quantize_a_row_i8  = spacemit_kernels::rvv::quantize_a_row_i8;
            quantize_a_4row_i8 = spacemit_kernels::rvv::quantize_a_4row_i8;
            block_stride_a     = spacemit_kernels::q8_blk_size(a_blk_len, true);

            if constexpr (std::is_same_v<BLOC_TYPE, block_q6_K> || std::is_same_v<BLOC_TYPE, block_q8_0> ||
                          std::is_same_v<BLOC_TYPE, ggml_fp8_e4m3_t>) {
                gemm_kernel     = spacemit_kernels::ime2::gemm_kernel_i8i8;
                set_kernel_impl = true;
                if (std::is_same_v<BLOC_TYPE, block_q8_0> && gemm_m >= 8) {
                    gemm_kernel    = spacemit_kernels::ime2::gemm_kernel_i8i8_r8;
                    block_stride_a = q8_r8_row_blk_size(a_blk_len);
                    rows8          = true;
                }
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0> || std::is_same_v<BLOC_TYPE, block_q4_1> ||
                                 std::is_same_v<BLOC_TYPE, block_q4_K>) {
                if constexpr (INTER_SIZE == 256) {
                    gemm_kernel        = spacemit_kernels::ime2::gemm_kernel_i8i4_hp;
                    quantize_a_row_i8  = spacemit_kernels::rvv::quantize_a_row_i8_hp;
                    quantize_a_4row_i8 = spacemit_kernels::rvv::quantize_a_4row_i8_hp;
                    block_stride_a     = spacemit_kernels::q8_hp_blk_size(a_blk_len, true, true);
                    set_kernel_impl    = true;
                } else {
                    gemm_kernel        = spacemit_kernels::ime2::gemm_kernel_i8i4;
                    quantize_a_row_i8  = spacemit_kernels::rvv::quantize_a_row_i8;
                    quantize_a_4row_i8 = spacemit_kernels::rvv::quantize_a_4row_i8;
                    block_stride_a     = spacemit_kernels::q8_blk_size(a_blk_len, true);
                    set_kernel_impl    = true;
                }
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q2_K>) {
                quantize_a_row_i8  = spacemit_kernels::rvv::quantize_a_row_i8k;
                quantize_a_4row_i8 = spacemit_kernels::rvv::quantize_a_4row_i8k;
                block_stride_a     = spacemit_kernels::q8k_blk_size(a_blk_len);

                gemm_kernel     = spacemit_kernels::ime2::gemm_kernel_i8i2k;
                set_kernel_impl = true;
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q3_K>) {
                quantize_a_row_i8  = spacemit_kernels::rvv::quantize_a_row_i8k;
                quantize_a_4row_i8 = spacemit_kernels::rvv::quantize_a_4row_i8k;
                block_stride_a     = spacemit_kernels::q8k_blk_size(a_blk_len);

                gemm_kernel     = spacemit_kernels::ime2::gemm_kernel_i8i3k;
                set_kernel_impl = true;
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_mxfp4>) {
                gemm_kernel     = spacemit_kernels::ime2::gemm_kernel_i8mxfp4;
                set_kernel_impl = true;
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q5_1> || std::is_same_v<BLOC_TYPE, block_q5_K> ||
                                 std::is_same_v<BLOC_TYPE, block_q5_0>) {
                gemm_kernel     = spacemit_kernels::ime2::gemm_kernel_i8i5;
                set_kernel_impl = true;
            }
        }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
        if (!set_kernel_impl && (global_spine_env_info.use_ime1)) {
            quantize_a_row_i8  = spacemit_kernels::ime1::quantize_a_row_i8;
            quantize_a_4row_i8 = spacemit_kernels::ime1::quantize_a_4row_i8;

            if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0> || std::is_same_v<BLOC_TYPE, block_q4_1> ||
                          std::is_same_v<BLOC_TYPE, block_q4_K>) {
                gemm_kernel     = spacemit_kernels::ime1::gemm_kernel_i8i4;
                set_kernel_impl = true;
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0>) {
                gemm_kernel     = spacemit_kernels::ime1::gemm_kernel_i8i8;
                set_kernel_impl = true;
            }
        }
#endif
        if (!set_kernel_impl) {
            GGML_ABORT("no kernel implementation found for the block type");
        }

        const int64_t a_k_blks = spacemit_kernels::div_round_up(gemm_k, a_blk_len);
        const int64_t b_k_blks = spacemit_kernels::div_round_up(gemm_k, b_blk_len);

        const int64_t row_stride_a        = a_k_blks * block_stride_a;
        const int64_t gemm_workspace_size = GGML_PAD(gemm_m * row_stride_a, alignof(int64_t));

        const int64_t ws_align = rows8 ? 64 : 0;
        if (ith == 0 && params->wsize < static_cast<size_t>(gemm_workspace_size + ws_align)) {
            GGML_ABORT("wsize less than gemm_workspace_size");
        }

        uintptr_t ws_ptr = reinterpret_cast<uintptr_t>(params->wdata);
        if (rows8) {
            ws_ptr = GGML_PAD(ws_ptr, 64);
        }

        long          tcm_buffer_size = 0;
        void *        tcm_buffer      = ggml::cpu::riscv64_spacemit::tcm_block(&tcm_buffer_size);

        auto * quant_a_buffer = reinterpret_cast<uint8_t *>(ws_ptr);

        const int64_t     row_align = rows8 ? 8 : 4;
        const int64_t     row_blks  = spacemit_kernels::div_round_up(gemm_m, row_align);

        const int64_t row_stride_b      = b_k_blks * get_repacked_block_type_size<BLOC_TYPE, INTER_SIZE, NB_COLS>();
        const int64_t per_mb_rows_wsize = row_align * row_stride_a;
        const int64_t per_nb_cols_wsize = NB_COLS * row_stride_b;

        const size_t barrier_idx = static_cast<size_t>(ith / 2);

        GGML_ASSERT(global_spine_env_info.init_barrier != nullptr);
        GGML_ASSERT(barrier_idx < static_cast<int64_t>(spine_init_barrier_count));
        spine_barrier_t * cur_barrier = &global_spine_env_info.init_barrier[barrier_idx];

        if (gemm_m == 1) {
            int task_per_thread = spacemit_kernels::div_round_up(a_k_blks, nth);
            int a_blk_start     = ith * task_per_thread;
            int a_blk_end       = std::min(a_blk_start + task_per_thread, (int) a_k_blks);
            if (a_blk_start < a_blk_end) {
                quantize_a_row_i8(a_blk_len, feature + a_blk_start * a_blk_len, (a_blk_end - a_blk_start) * a_blk_len,
                                  quant_a_buffer + a_blk_start * block_stride_a);
            }
        } else {
            int task_per_thread = spacemit_kernels::div_round_up(row_blks, nth);
            int m_row_blk_start = ith * task_per_thread;
            int m_row_blk_end   = std::min(m_row_blk_start + task_per_thread, (int) row_blks);
            for (int m_row_blk = m_row_blk_start; m_row_blk < m_row_blk_end; m_row_blk++) {
                int m_idx             = m_row_blk * row_align;
                int rows_tobe_handled = (gemm_m - m_idx) > row_align ? row_align : (gemm_m - m_idx);

                if (rows8 && rows_tobe_handled == 8) {
                    quantize_a_8row_i8(quantize_a_4row_i8, a_blk_len, feature + m_idx * gemm_k, gemm_k,
                                       quant_a_buffer + m_idx * row_stride_a);
                } else {
                    // as the kernels take them: 4 rows, then single rows
                    if (rows_tobe_handled >= 4 && quantize_a_4row_i8 != nullptr) {
                        quantize_a_4row_i8(a_blk_len, feature + m_idx * gemm_k, gemm_k,
                                           quant_a_buffer + m_idx * row_stride_a);
                        rows_tobe_handled -= 4;
                        m_idx += 4;
                    }
                    while (rows_tobe_handled) {
                        const float * a_row_ptr       = feature + m_idx * gemm_k;
                        auto *        quant_a_row_ptr = quant_a_buffer + m_idx * row_stride_a;
                        quantize_a_row_i8(a_blk_len, a_row_ptr, gemm_k, quant_a_row_ptr);
                        rows_tobe_handled -= 1;
                        m_idx += 1;
                    }
                }
            }
        }

        ggml_barrier(params->threadpool);

        const int64_t gemm_m_stride     = gemm_n / gemm_m > 64 ? gemm_m : 16;
        const int64_t gemm_m_blocked    = spacemit_kernels::div_round_up(gemm_m, gemm_m_stride);
        const int64_t max_gemm_n_stride = spacemit_kernels::div_round_up(gemm_n * gemm_m_blocked, nth);

        int64_t gemm_n_stride = gemm_n;
        if (max_gemm_n_stride < gemm_n) {
            gemm_n_stride =
                std::min(gemm_n_stride, spacemit_kernels::div_round_up(max_gemm_n_stride, NB_COLS) * NB_COLS);
        }

        // GGML_SPACEMIT_PANELS=1: batches too take the weight-panel path below, each 32-column panel
        // copied once into the TCM and run against every row, rather than 4 rows at a time against all
        // of the weights (on the BPI-SM10 the q8_0 products ran at about 500 GOP/s in prompts).
        const char * panels_env = getenv("GGML_SPACEMIT_PANELS");  // read each call, so a test can switch it
        const bool   panels     = panels_env != nullptr && atoi(panels_env) != 0;
        const bool panel_fits = tcm_buffer != nullptr && per_nb_cols_wsize <= tcm_buffer_size;
        // GGML_SPACEMIT_GEMV_DIRECT=1: one token reads each thread's columns straight from the
        // weights, without copying 32-column panels into the TCM first (read each call, for tests).
        // Measurement only: without GGML_BUILD_MEASURE the panels always win and the read is gone.
#ifdef GGML_BUILD_MEASURE
        const char * direct_env = getenv("GGML_SPACEMIT_GEMV_DIRECT");
        const bool   direct     = gemm_m == 1 && direct_env != nullptr && atoi(direct_env) != 0;
#else
        constexpr bool direct = false;
#endif

        if (gemm_n_stride == gemm_n && tcm_buffer != nullptr && per_mb_rows_wsize <= tcm_buffer_size &&
            !(panels && panel_fits) && !direct) {
            int64_t g_first = ith;  // this thread's groups of row_align rows: ith, ith + nth, ...
            constexpr bool q8_groups = std::is_same_v<BLOC_TYPE, block_q8_0> && INTER_SIZE == 32 && NB_COLS == 32;
            constexpr bool q4_groups = std::is_same_v<BLOC_TYPE, block_q4_0> && INTER_SIZE == 32 && NB_COLS == 32;
            if constexpr (q8_groups || q4_groups) {
                // Up to kGroups of this thread's groups of row_align rows in the TCM at once (8-row
                // groups for q8_0, 4-row for q4_0), and k in chunks of kChunk blocks: a chunk of a
                // 32-column panel (17-18 KiB) stays in L1 while every group in the TCM runs it, the
                // sums kept in ctile between chunks (the same bits as one pass). One group at a time
                // read all the weights per group: at k 8192 (hc_attn_down_inject, 2.3 MB in q8_0;
                // MTP's q4_0 hc_ffn_down_inject, 1.2 MB) that ran at the DRAM's rate, 420 GOP/s.
                constexpr int64_t kGroups = q8_groups ? 8 : 16;
                constexpr int64_t kChunk  = q8_groups ? 16 : 32;
                const int64_t     full    = gemm_m / row_align;
                const int64_t     mine    = full > ith ? (full - ith + nth - 1) / nth : 0;
                const int64_t     fit     = std::min<int64_t>(kGroups, tcm_buffer_size / per_mb_rows_wsize);
                if ((q4_groups || rows8) && mine >= 2 && fit >= 2) {
                    const int64_t     passes   = (mine + fit - 1) / fit;
                    const int64_t     per_pass = (mine + passes - 1) / passes;
                    const int64_t     a_chunk  = per_mb_rows_wsize / a_k_blks;         // a group's k-block
                    const int64_t     b_chunk  = NB_COLS * (row_stride_b / b_k_blks);  // a panel's k-block
                    uint8_t *         tcm      = static_cast<uint8_t *>(tcm_buffer);
                    alignas(64) float ctile[kGroups * (q8_groups ? 8 : 4) * NB_COLS];
                    for (int64_t done = 0; done < mine; done += per_pass) {
                        const int64_t ng = std::min(per_pass, mine - done);
                        for (int64_t g = 0; g < ng; g++) {
                            spacemit_kernels::rvv::memcpy1d(
                                tcm + g * per_mb_rows_wsize,
                                quant_a_buffer + (ith + (done + g) * nth) * row_align * row_stride_a,
                                per_mb_rows_wsize);
                        }
                        for (int64_t ni = 0; ni < gemm_n; ni += NB_COLS) {
                            const uint8_t * panel = reinterpret_cast<const uint8_t *>(w_data) + ni * row_stride_b;
                            for (int64_t kb = 0; kb < b_k_blks; kb += kChunk) {
                                const int64_t kn = std::min(kChunk, b_k_blks - kb);
                                for (int64_t g = 0; g < ng; g++) {
                                    const uint8_t * a = tcm + g * per_mb_rows_wsize + kb * a_chunk;
                                    float *         c = ctile + g * row_align * NB_COLS;
                                    if constexpr (q8_groups) {
                                        spacemit_kernels::ime2::gemm_kernel_i8i8_m8_panel(a, panel + kb * b_chunk, c,
                                                                                          kn, NB_COLS, kb > 0);
                                    } else {
                                        spacemit_kernels::ime2::gemm_kernel_i8i4_m4_panel(a, panel + kb * b_chunk, c,
                                                                                          kn, NB_COLS, kb > 0);
                                    }
                                }
                            }
                            const int64_t nn = std::min<int64_t>(NB_COLS, gemm_n - ni);
                            for (int64_t g = 0; g < ng; g++) {
                                const int64_t m0 = (ith + (done + g) * nth) * row_align;
                                for (int64_t r = 0; r < row_align; r++) {
                                    memcpy(output + (m0 + r) * gemm_n + ni, ctile + (g * row_align + r) * NB_COLS,
                                           nn * sizeof(float));
                                }
                            }
                        }
                    }
                    g_first = ith + mine * nth;
                }
            }
            for (int64_t m_start = g_first * row_align; m_start < gemm_m; m_start += row_align * nth) {
                uint8_t * b_col    = reinterpret_cast<uint8_t *>(w_data);
                uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? b_col : nullptr;

                int64_t m_row_real = std::min(gemm_m - m_start, row_align);

                spacemit_kernels::rvv::memcpy1d(tcm_buffer, quant_a_buffer + m_start * row_stride_a,
                                                m_row_real * row_stride_a);

                int64_t n_blk_real = 0;
                for (int64_t ni = 0; ni < gemm_n; ni += n_blk_real, b_col += n_blk_real * row_stride_b) {
                    n_blk_real = std::min(gemm_n - ni, (int64_t) NB_COLS);

                    uint8_t * a_row_ptr = (uint8_t *) tcm_buffer;
                    float *   c_blk     = output + m_start * gemm_n + ni;

                    int32_t rows_remaining = m_row_real;

                    while (rows_remaining > 0) {
                        auto rows_handled = ime_gemm(gemm_kernel, row_stride_b, b_blk_len, a_row_ptr, b_col, b_col_zp, c_blk, rows_remaining,
                                                        n_blk_real, b_k_blks, gemm_n);

                        c_blk += rows_handled * gemm_n;
                        a_row_ptr += rows_handled * row_stride_a;

                        rows_remaining -= rows_handled;
                    }
                }
            }
        } else if (panel_fits && !direct) {
            uint8_t * a_row = quant_a_buffer;
            uint8_t * b_col = reinterpret_cast<uint8_t *>(tcm_buffer);
            if ((gemm_workspace_size + per_nb_cols_wsize) <= tcm_buffer_size) {
                a_row = (uint8_t *) tcm_buffer;
                b_col = reinterpret_cast<uint8_t *>(tcm_buffer) + gemm_workspace_size;
            }
            uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? b_col : nullptr;

            if constexpr ((std::is_same_v<BLOC_TYPE, block_q4_0> && INTER_SIZE == 256 && NB_COLS == 32) ||
                          (std::is_same_v<BLOC_TYPE, block_q8_0> && INTER_SIZE == 32  && NB_COLS == 32)) {
                // Wide Q8 output heads amortize the staged copy and stream more efficiently through TCM.
                constexpr int64_t max_direct_q8_tiles = 64;
                const bool direct_q8_supported = !std::is_same_v<BLOC_TYPE, block_q8_0> ||
                                                 gemm_n <= 2 * NB_COLS * max_direct_q8_tiles;
                if (gemm_m == 1 && a_row != quant_a_buffer && direct_q8_supported) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                    int64_t tile_cols = 2 * NB_COLS;
                    if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0>) {
                        tile_cols = 4 * NB_COLS;
                    }
                    for (int64_t ni = (int64_t) ith * tile_cols; ni < gemm_n; ni += tile_cols * nth) {
                        const int64_t nb_real  = std::min(gemm_n - ni, tile_cols);
                        uint8_t *     b_row    = reinterpret_cast<uint8_t *>(w_data) + ni * row_stride_b;
                        uint8_t *     b_row_zp = block_type_has_zp<BLOC_TYPE>() ? b_row : nullptr;
                        ime_gemm(gemm_kernel, row_stride_b, b_blk_len, a_row, b_row, b_row_zp, output + ni, 1, nb_real,
                                 b_k_blks, gemm_n);
                    }
                    return;
                }
            }

            // Copy whole panels. The repack interleaves NB_COLS columns per k-block and pads the last
            // panel to NB_COLS, so the first nb_real * row_stride_b bytes of a partial panel hold only
            // its first k-blocks; the rest of b_col would keep the previous panel's weights.
            const bool has_pair = ((ith & 1) != 0) || (ith + 1 < nth);

            const int64_t ni0     = (int64_t) ith * NB_COLS;
            const bool    active0 = ni0 < gemm_n;

            if (ith % 2 == 0 && active0) {
                spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + ni0 * row_stride_b,
                                                per_nb_cols_wsize);
                if (a_row != quant_a_buffer) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                }
            }

            if (has_pair) {
                spine_barrier_wait(cur_barrier);
            }

            if (ith % 2 != 0 && active0) {
                if (a_row != quant_a_buffer) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                }
                spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + ni0 * row_stride_b,
                                                per_nb_cols_wsize);
            }

            const int64_t base_start = (int64_t) (ith & ~1) * NB_COLS;
            const int64_t lane_off   = (int64_t) (ith & 1) * NB_COLS;
            for (int64_t base = base_start; base < gemm_n; base += NB_COLS * nth) {
                const int64_t ni      = base + lane_off;
                const bool    active  = ni < gemm_n;
                const int64_t nb_real = active ? std::min(gemm_n - ni, (int64_t) NB_COLS) : 0;

                if (has_pair && ith % 2 != 0) {
                    spine_barrier_wait(cur_barrier);
                }

                if (active) {
                    int64_t rows_remaining = gemm_m;
                    float * c_blk          = output + ni;
                    auto *  a_row_cur      = a_row;

                    while (rows_remaining > 0) {
                        auto rows_handled = ime_gemm(gemm_kernel, row_stride_b, b_blk_len, a_row_cur, b_col, b_col_zp,
                                                     c_blk, rows_remaining, nb_real, b_k_blks, gemm_n);

                        c_blk += rows_handled * gemm_n;
                        a_row_cur += rows_handled * row_stride_a;

                        rows_remaining -= rows_handled;
                    }
                }

                if (has_pair && ith % 2 == 0) {
                    spine_barrier_wait(cur_barrier);
                }

                const int64_t next_ni = ni + NB_COLS * nth;
                if (next_ni < gemm_n) {
                    spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + next_ni * row_stride_b,
                                                    per_nb_cols_wsize);
                }
            }
        } else {
            const int64_t task_count_m = spacemit_kernels::div_round_up(gemm_m, gemm_m_stride);
            const int64_t task_count_n = spacemit_kernels::div_round_up(gemm_n, gemm_n_stride);

            int64_t task_count      = task_count_m * task_count_n;
            int64_t task_per_thread = (task_count + nth - 1) / nth;
            int64_t start           = ith * task_per_thread;
            int64_t end             = std::min((ith + 1) * task_per_thread, task_count);
            for (int64_t compute_idx = start; compute_idx < end; compute_idx++) {
                const auto tid_n = compute_idx / task_count_m;
                const auto tid_m = compute_idx % task_count_m;

                const int64_t m_start = tid_m * gemm_m_stride;
                const int64_t m_count = std::min(gemm_m - m_start, (int64_t) gemm_m_stride);

                const int64_t n_start = tid_n * gemm_n_stride;
                const int64_t n_count = std::min(gemm_n - n_start, (int64_t) gemm_n_stride);

                const int64_t n_blk = m_count == 1 ? n_count : NB_COLS;

                uint8_t * b_col    = reinterpret_cast<uint8_t *>(w_data) + n_start * row_stride_b;
                uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? b_col : nullptr;

                int64_t n_blk_real = 0;
                for (int64_t ni = 0; ni < n_count; ni += n_blk_real, b_col += n_blk_real * row_stride_b) {
                    n_blk_real = std::min(n_count - ni, n_blk);

                    uint8_t * a_row = quant_a_buffer + m_start * row_stride_a;

                    float * c_blk = output + m_start * gemm_n + n_start + ni;

                    int64_t rows_remaining = m_count;

                    uint8_t * b_col_cur    = b_col;
                    uint8_t * b_col_zp_cur = b_col_zp;

                    while (rows_remaining > 0) {
                        auto rows_handled = ime_gemm(gemm_kernel, row_stride_b, b_blk_len, a_row, b_col_cur, b_col_zp_cur, c_blk,
                                                        rows_remaining, n_blk_real, b_k_blks, gemm_n);

                        c_blk += rows_handled * gemm_n;
                        a_row += rows_handled * row_stride_a;

                        rows_remaining -= rows_handled;
                    }
                }
            }
        }
    }

    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {
        constexpr size_t a_blk_len = INTER_SIZE;
        constexpr size_t b_blk_len = INTER_SIZE;

        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        const ggml_tensor * ids  = op->src[2];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        int ith = params->ith;
        int nth = params->nth;

        // row groups
        const int n_ids = ids->ne[0];  // n_expert_used
        const int n_as  = ne02;        // n_expert

        struct mmid_row_mapping {
            int32_t i1;
            int32_t i2;
        };

        spacemit_kernels::quantize_a_row_def           quantize_a_row_i8;
        spacemit_kernels::gemm_kernel_quantize_def     gemm_kernel;
        spacemit_kernels::moe_gemm_kernel_quantize_def moe_gemm_kernel_m2;
        bool                                           set_kernel_impl = false;
        bool moe_r8 = false;  // groups of 8 tokens to ime2::moe_r8_gemm_kernel_i8i4
        size_t                                         block_stride_a  = spacemit_kernels::q8_blk_size(QK4_0);

#if defined(RISCV64_SPACEMIT_IME2)
        if (!set_kernel_impl && (global_spine_env_info.use_ime2)) {
            quantize_a_row_i8 = spacemit_kernels::rvv::quantize_a_row_i8;
            block_stride_a    = spacemit_kernels::q8_blk_size(QK4_0, true);

            if constexpr (std::is_same_v<BLOC_TYPE, block_q6_K> || std::is_same_v<BLOC_TYPE, block_q8_0> ||
                          std::is_same_v<BLOC_TYPE, ggml_fp8_e4m3_t>) {
                gemm_kernel     = spacemit_kernels::ime2::gemm_kernel_i8i8;
                set_kernel_impl = true;
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0> || std::is_same_v<BLOC_TYPE, block_q4_1> ||
                                 std::is_same_v<BLOC_TYPE, block_q4_K>) {
                if constexpr (INTER_SIZE == 256) {
                    gemm_kernel       = spacemit_kernels::ime2::gemm_kernel_i8i4_hp;
                    quantize_a_row_i8 = spacemit_kernels::rvv::quantize_a_row_i8_hp;
                    block_stride_a    = spacemit_kernels::q8_hp_blk_size(a_blk_len, true, true);
                    set_kernel_impl   = true;
                } else {
                    gemm_kernel        = spacemit_kernels::ime2::gemm_kernel_i8i4;
                    moe_gemm_kernel_m2 = spacemit_kernels::ime2::moe_m2_gemm_kernel_i8i4;
                    quantize_a_row_i8  = spacemit_kernels::rvv::quantize_a_row_i8;
                    block_stride_a     = spacemit_kernels::q8_blk_size(a_blk_len, true);
                    set_kernel_impl    = true;
                    // GGML_SPACEMIT_MOE_R8=0 keeps 2 tokens a call; read each call, so a test can switch it
                    const char * r8_env = getenv("GGML_SPACEMIT_MOE_R8");
                    moe_r8 = block_type_has_zp<BLOC_TYPE>() && ne12 >= 8 && (r8_env == nullptr || atoi(r8_env) != 0);
                }
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q2_K>) {
                quantize_a_row_i8 = spacemit_kernels::rvv::quantize_a_row_i8k;
                block_stride_a    = spacemit_kernels::q8k_blk_size(a_blk_len);
                gemm_kernel       = spacemit_kernels::ime2::gemm_kernel_i8i2k;
                set_kernel_impl   = true;
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q3_K>) {
                quantize_a_row_i8 = spacemit_kernels::rvv::quantize_a_row_i8k;
                block_stride_a    = spacemit_kernels::q8k_blk_size(a_blk_len);
                gemm_kernel       = spacemit_kernels::ime2::gemm_kernel_i8i3k;
                set_kernel_impl   = true;
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_mxfp4>) {
                gemm_kernel        = spacemit_kernels::ime2::gemm_kernel_i8mxfp4;
                moe_gemm_kernel_m2 = spacemit_kernels::ime2::moe_m2_gemm_kernel_i8mxfp4;
                set_kernel_impl    = true;
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q5_1> || std::is_same_v<BLOC_TYPE, block_q5_K> ||
                                 std::is_same_v<BLOC_TYPE, block_q5_0>) {
                gemm_kernel        = spacemit_kernels::ime2::gemm_kernel_i8i5;
                moe_gemm_kernel_m2 = spacemit_kernels::ime2::moe_m2_gemm_kernel_i8i5;
                set_kernel_impl    = true;
            }
        }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
        if (!set_kernel_impl && (global_spine_env_info.use_ime1)) {
            quantize_a_row_i8 = spacemit_kernels::ime1::quantize_a_row_i8;

            if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0> || std::is_same_v<BLOC_TYPE, block_q4_1> ||
                          std::is_same_v<BLOC_TYPE, block_q4_K>) {
                gemm_kernel     = spacemit_kernels::ime1::gemm_kernel_i8i4;
                set_kernel_impl = true;
            } else if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0>) {
                gemm_kernel     = spacemit_kernels::ime1::gemm_kernel_i8i8;
                set_kernel_impl = true;
            }
        }
#endif
        if (!set_kernel_impl) {
            GGML_ABORT("no kernel implementation found for the block type");
        }

        const size_t a_k_blks = spacemit_kernels::div_round_up(ne10, a_blk_len);
        const size_t b_k_blks = spacemit_kernels::div_round_up(ne10, b_blk_len);

        const size_t nbw1                = a_k_blks * block_stride_a;
        const size_t nbw2                = ne11 * nbw1;
        const size_t nbw3                = nbw2 * ne12;
        const size_t gemm_workspace_size = GGML_PAD(nbw3, alignof(int64_t));

        const uintptr_t ws_ptr         = reinterpret_cast<uintptr_t>(params->wdata);
        auto *          quant_a_buffer = reinterpret_cast<uint8_t *>(ws_ptr);

        if (ne11 == 1) {
            for (int64_t ii = ith; ii < ne12 * static_cast<int64_t>(a_k_blks); ii += nth) {
                int64_t i12       = ii / a_k_blks;
                int64_t ak_blk_id = ii % a_k_blks;
                quantize_a_row_i8(a_blk_len, (float *) ((char *) src1->data + i12 * nb12) + ak_blk_id * a_blk_len,
                                  a_blk_len, quant_a_buffer + i12 * nbw2 + ak_blk_id * block_stride_a);
            }
        } else {
            for (int64_t ii = ith; ii < ne12 * ne11; ii += nth) {
                int64_t i12 = ii / ne11;
                int64_t i11 = ii % ne11;
                quantize_a_row_i8(a_blk_len, (float *) ((char *) src1->data + i12 * nb12 + i11 * nb11), ne10,
                                  quant_a_buffer + i12 * nbw2 + i11 * nbw1);
            }
        }

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) *ne12 + (i1)]

        int64_t *          matrix_row_counts       = (int64_t *) (ws_ptr + gemm_workspace_size);
        int32_t *          valid_ep_count          = (int32_t *) (matrix_row_counts + n_as);
        int32_t *          valid_act_count         = (int32_t *) (valid_ep_count + 1);
        int64_t *          valid_matrix_row_counts = (int64_t *) (valid_act_count + 1);
        mmid_row_mapping * matrix_rows             = (mmid_row_mapping *) (valid_matrix_row_counts + n_as);

        if (ith == 0) {
            // initialize matrix_row_counts
            memset(matrix_row_counts, 0, n_as * sizeof(int64_t));

            // group rows by src0 matrix
            for (int32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                for (int32_t id = 0; id < n_ids; ++id) {
                    const int32_t i02 =
                        *(const int32_t *) ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);

                    GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                    if (i02 == -1) {
                        memset((char *) dst->data + id * nb1 + iid1 * nb2, 0, ne0 * sizeof(float));
                        continue;
                    }

                    MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = { id, iid1 };
                    matrix_row_counts[i02] += 1;
                }
            }

            int32_t valid_ep_count_t  = 0;
            int32_t valid_act_count_t = 0;
            for (int cur_a = 0; cur_a < n_as; ++cur_a) {
                const int64_t cne1 = matrix_row_counts[cur_a];
                if (cne1 == 0) {
                    continue;
                }
                valid_matrix_row_counts[valid_ep_count_t] = cur_a;
                valid_act_count_t += cne1;
                valid_ep_count_t += 1;
            }
            valid_ep_count[0]  = valid_ep_count_t;
            valid_act_count[0] = valid_act_count_t;
        }

        // The experts' 8-token tiles: expert e's first at r8_tile_start[e], each q4_r8_tile_blk_size a
        // k-block, its rows MMID_MATRIX_ROW(e, 8 g) to (e, 8 g + 7); built once, by all threads.
        int64_t *    r8_tile_start = (int64_t *) (matrix_rows + n_as * ne12);
        uint8_t *    r8_tiles      = (uint8_t *) GGML_PAD((uintptr_t) (r8_tile_start + n_as), 64);
        const size_t r8_tile_size  = a_k_blks * q4_r8_tile_blk_size;
        if (moe_r8) {
            if (ith == 0) {
                int64_t n = 0;
                for (int e = 0; e < n_as; e++) {
                    r8_tile_start[e] = n;
                    n += matrix_row_counts[e] / 8;
                }
            }
            ggml_barrier(params->threadpool);
            int64_t t = 0;  // the tile's index over all experts
            for (int e = 0; e < n_as; e++) {
                for (int64_t g = 0; g < matrix_row_counts[e] / 8; g++, t++) {
                    if (t % nth != ith) {
                        continue;
                    }
                    const uint8_t * rows[8];
                    for (int r = 0; r < 8; r++) {
                        const mmid_row_mapping m = MMID_MATRIX_ROW(e, 8 * g + r);
                        rows[r]                  = quant_a_buffer + (m.i1 % ne11) * nbw1 + m.i2 * nbw2;
                    }
                    build_q4_r8_tile(rows, a_k_blks, r8_tiles + t * r8_tile_size);
                }
            }
        }
        // runs expert cur_a's groups of 8 tokens on columns [col0, col0 + count_n), B from b;
        // returns the first token left
        const auto run_r8 = [&](int64_t cur_a, const uint8_t * b, int64_t col0, int64_t count_n) -> int64_t {
            const int64_t groups = matrix_row_counts[cur_a] / 8;
            for (int64_t g = 0; g < groups; g++) {
                float * c[8];
                for (int r = 0; r < 8; r++) {
                    const mmid_row_mapping m = MMID_MATRIX_ROW(cur_a, 8 * g + r);
                    c[r]                     = (float *) ((char *) dst->data + m.i1 * nb1 + m.i2 * nb2) + col0;
                }
                spacemit_kernels::ime2::moe_r8_gemm_kernel_i8i4(
                    b_blk_len, r8_tiles + (r8_tile_start[cur_a] + g) * r8_tile_size, b, c, count_n, b_k_blks);
            }
            return groups * 8;
        };

        const size_t barrier_idx = static_cast<size_t>(ith / 2);

        GGML_ASSERT(global_spine_env_info.init_barrier != nullptr);
        GGML_ASSERT(barrier_idx < static_cast<int64_t>(spine_init_barrier_count));
        spine_barrier_t * cur_barrier = &global_spine_env_info.init_barrier[barrier_idx];

        ggml_barrier(params->threadpool);

        const size_t row_stride_b      = b_k_blks * get_repacked_block_type_size<BLOC_TYPE, INTER_SIZE, NB_COLS>();
        const size_t expert_b_stride   = ne01 * row_stride_b;
        const size_t per_nb_cols_wsize = NB_COLS * row_stride_b;

        std::array<const uint8_t *, 2> src_workspaces;
        std::array<float *, 2>         dst_workspaces;

        long       tcm_buffer_size = 0;
        auto *     tcm_buffer      = ggml::cpu::riscv64_spacemit::tcm_block(&tcm_buffer_size);

        const auto valid_ep_count_t  = valid_ep_count[0];
        const auto valid_act_count_t = valid_act_count[0];

        int nth_es = 1;
        int nth_n  = nth;

        int ith_es = ith % nth_es;
        int ith_n  = (ith / nth_es) % nth_n;

        if (valid_ep_count_t % nth == 0 && tcm_buffer != nullptr && valid_ep_count_t == n_as &&
            valid_act_count_t == n_as && per_nb_cols_wsize <= tcm_buffer_size) {
            const bool has_pair = ((ith & 1) != 0) || (ith + 1 < nth);

            for (int64_t valid_id = ith; valid_id < valid_ep_count_t; valid_id += nth) {
                const int64_t cur_a = valid_matrix_row_counts[valid_id];

                auto * src0_cur = (uint8_t *) src0->data + cur_a * expert_b_stride;

                mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, 0);
                const int        id          = row_mapping.i1;
                const int64_t    i11         = id % ne11;
                const int64_t    i12         = row_mapping.i2;
                const int64_t    i1          = id;
                const int64_t    i2          = i12;

                auto *  src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);
                float * c_blk    = (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2));

                uint8_t * a_row = src1_col;
                uint8_t * b_col = reinterpret_cast<uint8_t *>(tcm_buffer);
                if ((nbw1 + per_nb_cols_wsize) <= tcm_buffer_size) {
                    a_row = (uint8_t *) tcm_buffer;
                    b_col = reinterpret_cast<uint8_t *>(tcm_buffer) + nbw1;
                }
                uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? b_col : nullptr;

                if (ith % 2 == 0) {
                    spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(src0_cur), per_nb_cols_wsize);

                    if (a_row != src1_col) {
                        spacemit_kernels::rvv::memcpy1d(a_row, src1_col, nbw1);
                    }
                }

                if (has_pair) {
                    spine_barrier_wait(cur_barrier);
                }

                if (ith % 2 != 0) {
                    if (a_row != src1_col) {
                        spacemit_kernels::rvv::memcpy1d(a_row, src1_col, nbw1);
                    }

                    spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(src0_cur), per_nb_cols_wsize);
                }

                int64_t nb_real = std::min(ne01, NB_COLS);
                for (int64_t ni = 0; ni < ne01; ni += NB_COLS) {
                    if (has_pair && ith % 2 != 0) {
                        spine_barrier_wait(cur_barrier);
                    }

                    ime_gemm(gemm_kernel, row_stride_b, b_blk_len, a_row, b_col, b_col_zp, c_blk + ni, 1, nb_real, b_k_blks, ne01);

                    if (has_pair && ith % 2 == 0) {
                        spine_barrier_wait(cur_barrier);
                    }

                    const int64_t next_ni = ni + NB_COLS;
                    if (next_ni < ne01) {
                        nb_real = std::min(ne01 - next_ni, NB_COLS);
                        spacemit_kernels::rvv::memcpy1d(
                            b_col, reinterpret_cast<uint8_t *>(src0_cur) + next_ni * row_stride_b, per_nb_cols_wsize);
                    }
                }
            }
        } else {
            for (int64_t valid_id = ith_es; valid_id < valid_ep_count_t; valid_id += nth_es) {
                const int64_t cur_a = valid_matrix_row_counts[valid_id];
                const int64_t cne1  = matrix_row_counts[cur_a];

                int64_t src1_cur_start = 0;
                int64_t src1_cur_end   = cne1;

                int64_t src0_cur_start = (ith_n * ne01) / nth_n;
                int64_t src0_cur_end   = MIN(((ith_n + 1) * ne01) / nth_n, ne01);

                if (src1_cur_start >= src1_cur_end || src0_cur_start >= src0_cur_end) {
                    continue;
                }

                src0_cur_start =
                    (src0_cur_start % NB_COLS) ? src0_cur_start + NB_COLS - (src0_cur_start % NB_COLS) : src0_cur_start;
                src0_cur_end =
                    (src0_cur_end % NB_COLS) ? src0_cur_end + NB_COLS - (src0_cur_end % NB_COLS) : src0_cur_end;

                auto *    src0_cur = (uint8_t *) src0->data + cur_a * expert_b_stride + src0_cur_start * row_stride_b;
                uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? src0_cur : nullptr;

                size_t extra_tcm_buffer_size = tcm_buffer_size;
                void * extra_tcm_buffer      = tcm_buffer;
                if (tcm_buffer != nullptr && (src1_cur_end - src1_cur_start) >= 4 &&
                    (src0_cur_end - src0_cur_start) * row_stride_b <= tcm_buffer_size) {
                    spacemit_kernels::rvv::memcpy1d(tcm_buffer, src0_cur,
                                                    (src0_cur_end - src0_cur_start) * row_stride_b);
                    src0_cur = reinterpret_cast<uint8_t *>(tcm_buffer);
                    b_col_zp = block_type_has_zp<BLOC_TYPE>() ? src0_cur : nullptr;
                    extra_tcm_buffer_size -= (src0_cur_end - src0_cur_start) * row_stride_b;
                    extra_tcm_buffer = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(tcm_buffer) +
                                                                (src0_cur_end - src0_cur_start) * row_stride_b);
                }

                int ir1 = src1_cur_start;
                if (moe_r8) {
                    ir1 = run_r8(cur_a, src0_cur, src0_cur_start, src0_cur_end - src0_cur_start);
                }

                if (extra_tcm_buffer_size >= nbw1 && extra_tcm_buffer != nullptr) {
                    int64_t quant_a_tile_size = extra_tcm_buffer_size / nbw1;
                    do {
                        quant_a_tile_size = MIN(quant_a_tile_size, src1_cur_end - ir1);

                        uint8_t * quant_a_tile_buffer = reinterpret_cast<uint8_t *>(extra_tcm_buffer);

                        int iir1 = ir1;
                        for (; iir1 < (ir1 + quant_a_tile_size); ++iir1) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, iir1);

                            const int id = row_mapping.i1;  // selected expert index

                            const int64_t i11 = id % ne11;
                            const int64_t i12 = row_mapping.i2;  // row index in src1

                            auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);
                            spacemit_kernels::rvv::memcpy1d(quant_a_tile_buffer, src1_col, nbw1);
                            quant_a_tile_buffer = quant_a_tile_buffer + nbw1;
                        }

                        quant_a_tile_buffer = reinterpret_cast<uint8_t *>(extra_tcm_buffer);
                        iir1                = ir1;

                        if (moe_gemm_kernel_m2 != nullptr) {
                            for (; iir1 < (ir1 + quant_a_tile_size - 1); iir1 += 2, quant_a_tile_buffer += 2 * nbw1) {
                                mmid_row_mapping row_mapping_0 = MMID_MATRIX_ROW(cur_a, iir1);
                                mmid_row_mapping row_mapping_1 = MMID_MATRIX_ROW(cur_a, iir1 + 1);

                                src_workspaces[0] = quant_a_tile_buffer;
                                src_workspaces[1] = quant_a_tile_buffer + nbw1;

                                dst_workspaces[0] =
                                    (float *) ((char *) dst->data + (row_mapping_0.i1 * nb1 + row_mapping_0.i2 * nb2)) +
                                    src0_cur_start;
                                dst_workspaces[1] = (float *) ((char *) dst->data +
                                                               ((row_mapping_1.i1) * nb1 + (row_mapping_1.i2) * nb2)) +
                                                    src0_cur_start;
                                moe_gemm_kernel_m2(b_blk_len, src_workspaces.data(), src0_cur, b_col_zp,
                                                   dst_workspaces.data(), 1, src0_cur_end - src0_cur_start, b_k_blks,
                                                   ne01);
                            }
                        }

                        for (; iir1 < (ir1 + quant_a_tile_size); iir1++, quant_a_tile_buffer += nbw1) {
                            mmid_row_mapping row_mapping_0 = MMID_MATRIX_ROW(cur_a, iir1);

                            ime_gemm(gemm_kernel, row_stride_b,
                                b_blk_len, quant_a_tile_buffer, src0_cur, b_col_zp,
                                (float *) ((char *) dst->data + (row_mapping_0.i1 * nb1 + row_mapping_0.i2 * nb2)) +
                                    src0_cur_start,
                                1, src0_cur_end - src0_cur_start, b_k_blks, ne01);
                        }

                        ir1 += quant_a_tile_size;
                    } while (ir1 < src1_cur_end);
                } else {
                    if (moe_gemm_kernel_m2 != nullptr) {
                        for (; ir1 < src1_cur_end - 1; ir1 += 2) {
                            for (int iir1 = 0; iir1 < 2; ++iir1) {
                                mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1 + iir1);

                                const int id = row_mapping.i1;  // selected expert index

                                const int64_t i11 = id % ne11;
                                const int64_t i12 = row_mapping.i2;  // row index in src1

                                const int64_t i1 = id;               // selected expert index
                                const int64_t i2 = i12;              // row

                                src_workspaces[iir1] = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);

                                dst_workspaces[iir1] =
                                    (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start;
                            }

                            moe_gemm_kernel_m2(b_blk_len, src_workspaces.data(), src0_cur, b_col_zp,
                                               dst_workspaces.data(), 1, src0_cur_end - src0_cur_start, b_k_blks, ne01);
                        }
                    }

                    for (; ir1 < src1_cur_end; ir1++) {
                        mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);

                        const int id = row_mapping.i1;  // selected expert index

                        const int64_t i11 = id % ne11;
                        const int64_t i12 = row_mapping.i2;  // row index in src1

                        const int64_t i1 = id;               // selected expert index
                        const int64_t i2 = i12;              // row

                        auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);

                        ime_gemm(gemm_kernel, row_stride_b, b_blk_len, src1_col, src0_cur, b_col_zp,
                                    (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, 1,
                                    src0_cur_end - src0_cur_start, b_k_blks, ne01);
                    }
                }
            }
        }
#undef MMID_MATRIX_ROW
    }

    int repack(ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_LOG_DEBUG("%s: repack tensor %s with %s_%dx%d\n", __func__, t->name, ggml_type_name(t->type),
                       (int) NB_COLS, (int) INTER_SIZE);
        // the expert stride the kernels use: ne01 * b_k_blks * repacked block size (forward_mul_mat_id)
        const size_t dst_slab = (size_t) t->ne[1] * (size_t) ((t->ne[0] + INTER_SIZE - 1) / INTER_SIZE) *
                                get_repacked_block_type_size<BLOC_TYPE, INTER_SIZE, NB_COLS>();
        int ret = 0;
        if (repack_experts_parallel(
                t, data, data_size, dst_slab,
                [](ggml_tensor * v, const void * d, size_t n) {
                    return ggml::cpu::riscv64_spacemit::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(v, d, n);
                },
                ret)) {
            return ret;
        }
        return ggml::cpu::riscv64_spacemit::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(t, data, data_size);
    }
};

// Prefill attention on vfwmadot (ime2::forward_flash_attn_ext_tiled), where IME2 runs and the
// op fits it. GGML_SPACEMIT_FA_IME2=0 turns it off, read each call so a test can switch it.
static bool fa_ime2_fits(const ggml_tensor * op) {
#if defined(RISCV64_SPACEMIT_IME2)
    const char * env = getenv("GGML_SPACEMIT_FA_IME2");
    return ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2 && !(env && env[0] == '0') &&
           spacemit_kernels::ime2::flash_attn_ext_tiled_supported(op);
#else
    GGML_UNUSED(op);
    return false;
#endif
}

class tensor_traits_common : public tensor_traits_base {
    bool work_size(int n_threads, const ggml_tensor * op, size_t & size) override {
        switch (op->op) {
            case GGML_OP_FLASH_ATTN_EXT:
                {
                    const int     n_tasks = n_threads;
                    const int64_t neq2    = op->src[0]->ne[2];  // number of query heads
                    const int64_t DK      = op->src[1]->ne[0];
                    const int64_t DV      = op->src[2]->ne[0];  // DV

                    // Tiled flash attention scratch (tile sizes defined in common.h)
                    // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + k_tmp + padding
                    size_t prefill = sizeof(float) *
                                     (GGML_FA_TILE_Q * DK + 2 * GGML_FA_TILE_Q * GGML_FA_TILE_KV + GGML_FA_TILE_Q * DV +
                                      GGML_FA_TILE_KV * DV + GGML_FA_TILE_KV * DK + DK) *
                                     n_tasks;

                    // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                    // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                    size_t n_chunks = n_tasks;
                    size_t decode   = sizeof(float) * (neq2 * n_chunks * (2 + DV) + n_tasks * (DK + 2 * DV));

                    size = MAX(prefill, decode);
#if defined(RISCV64_SPACEMIT_IME2)
                    // sized on the thread that plans the graph, whatever its VLEN
                    if (fa_ime2_fits(op)) {
                        size = MAX(size, spacemit_kernels::ime2::flash_attn_ext_tiled_work_size(op, n_tasks));
                    }
#endif
                }
                return true;
            default:
                break;
        }
        return false;
    }

    bool compute_forward(ggml_compute_params * params, ggml_tensor * op) override {
        switch (op->op) {
            case GGML_OP_NORM:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_norm_f32(params, op);
                        return true;
                    default:
                        GGML_ABORT("fatal error");
                }
            case GGML_OP_RMS_NORM:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_rms_norm_f32(params, op);
                        return true;
                    default:
                        ggml_compute_forward_rms_norm(params, op);
                        return true;
                }
            case GGML_OP_ADD:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_ADD, float>(params, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_ADD, _Float16>(params, op);
                        return true;
                    default:
                        ggml_compute_forward_add(params, op);
                        return true;
                }
            case GGML_OP_SUB:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_SUB, float>(params, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_SUB, _Float16>(params, op);
                        return true;
                    default:
                        ggml_compute_forward_sub(params, op);
                        return true;
                }
            case GGML_OP_MUL:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_MUL, float>(params, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_MUL, _Float16>(params, op);
                        return true;
                    default:
                        ggml_compute_forward_mul(params, op);
                        return true;
                }
            case GGML_OP_DIV:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_DIV, float>(params, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_DIV, _Float16>(params, op);
                        return true;
                    default:
                        ggml_compute_forward_div(params, op);
                        return true;
                }
            case GGML_OP_UNARY:
                switch (ggml_get_unary_op(op)) {
                    case GGML_UNARY_OP_TANH:
                        spacemit_kernels::rvv::forward_unary_tanh_f32(params, op);
                        return true;
                    case GGML_UNARY_OP_GELU:
                        spacemit_kernels::rvv::forward_unary_gelu_f32(params, op);
                        return true;
                    default:
                        return false;
                }
            case GGML_OP_GLU:
                if (ggml_get_glu_op(op) == GGML_GLU_OP_GEGLU && op->src[0]->type == GGML_TYPE_F32) {
                    spacemit_kernels::rvv::forward_glu_geglu_f32(params, op);
                    return true;
                }
                return false;
            case GGML_OP_FLASH_ATTN_EXT:
                // K/V row lists and bias are handled by the generic CPU path
                if (op->src[5] != nullptr || ggml_flash_attn_ext_has_bias(op)) {
                    return false;
                }
                forward_flash_attn_ext_f16(params, op);
                return true;
            case GGML_OP_CONT:
                {
                    const ggml_tensor * src0 = op->src[0];
                    if (op->type == src0->type && op->nb[0] != src0->nb[0] && op->nb[0] == src0->nb[1] &&
                        op->ne[3] * op->ne[2] * op->nb[2] == src0->ne[3] * src0->ne[2] * src0->nb[2]) {
                        spacemit_kernels::rvv::forward_cont_with_permute(params, op);
                    } else {
                        ggml_compute_forward_cont(params, op);
                    }
                    return true;
                }
            case GGML_OP_CPY:
                {
                    const ggml_tensor * src0 = op->src[0];
                    if (op->type == src0->type && op->nb[0] == src0->nb[1] && src0->nb[0] != src0->nb[1] &&
                        ggml_nelements(src0) == ggml_nelements(op)) {
                        spacemit_kernels::rvv::forward_cpy_with_permute(params, op);
                    } else {
                        ggml_compute_forward_cpy(params, op);
                    }
                    return true;
                }
            case GGML_OP_REPEAT:
                {
                    const bool rows_equal         = ggml_nrows(op->src[0]) == ggml_nrows(op);
                    const bool broadcast_or_equal = op->src[0]->ne[0] == 1 || op->src[0]->ne[0] == op->ne[0];

                    if (rows_equal && broadcast_or_equal) {
                        switch (op->src[0]->type) {
                            case GGML_TYPE_F32:
                                spacemit_kernels::rvv::forward_repeat_nrows<int32_t>(params, op);
                                return true;
                            case GGML_TYPE_F16:
                                spacemit_kernels::rvv::forward_repeat_nrows<int16_t>(params, op);
                                return true;
                            default:
                                break;
                        }
                    }

                    if (op->src[0]->ne[1] == 1 && op->src[0]->ne[0] == op->ne[0]) {
                        switch (op->src[0]->type) {
                            case GGML_TYPE_F32:
                                spacemit_kernels::rvv::forward_repeat_dim1<int32_t>(params, op);
                                return true;
                            case GGML_TYPE_F16:
                                spacemit_kernels::rvv::forward_repeat_dim1<int16_t>(params, op);
                                return true;
                            default:
                                break;
                        }
                    }

                    ggml_compute_forward_repeat(params, op);
                }
                return true;
            case GGML_OP_SUM_ROWS:
                {
                    if (op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) {
                        spacemit_kernels::rvv::forward_sum_rows<float>(params, op);
                    } else {
                        ggml_compute_forward_sum_rows(params, op);
                    }
                }
                return true;
            case GGML_OP_GET_ROWS:
                {
                    if (op->src[0]->type == op->type) {
                        switch (op->src[0]->type) {
                            case GGML_TYPE_F32:
                                spacemit_kernels::rvv::forward_get_rows<int32_t>(params, op);
                                return true;
                            case GGML_TYPE_F16:
                                spacemit_kernels::rvv::forward_get_rows<int16_t>(params, op);
                                return true;
                            default:
                                break;
                        }
                    }

                    ggml_compute_forward_get_rows(params, op);
                }
                return true;
            case GGML_OP_CONCAT:
                // The generic op copies rows in tiles, so a transposed source (Qwen4's conv
                // input) is read along neighbouring rows. forward_concat copies one element
                // at a time in row order, a cache miss per element for such a source.
                ggml_compute_forward_concat(params, op);
                return true;
            case GGML_OP_GATED_DELTA_NET:
                if (params->use_ref) {
                    return false;
                }
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        {
                            long   tcm_size = 0;
                            void * tcm_buf  = ggml::cpu::riscv64_spacemit::tcm_block(&tcm_size);
                            spacemit_kernels::rvv::forward_gated_delta_net_f32(params, op, tcm_buf,
                                                                               (size_t) tcm_size);
                        }
                        return true;
                    default:
                        return false;
                }
            default:
                break;
        }
        return false;
    }

    void forward_flash_attn_ext_f16(const ggml_compute_params * params, ggml_tensor * dst) {
        const ggml_tensor * q = dst->src[0];
        const ggml_tensor * k = dst->src[1];
        const ggml_tensor * v = dst->src[2];

        GGML_TENSOR_LOCALS(int64_t, neq, q, ne)
        GGML_TENSOR_LOCALS(size_t, nbq, q, nb)
        GGML_TENSOR_LOCALS(int64_t, nek, k, ne)
        GGML_TENSOR_LOCALS(size_t, nbk, k, nb)
        GGML_TENSOR_LOCALS(int64_t, nev, v, ne)
        GGML_TENSOR_LOCALS(size_t, nbv, v, nb)
        GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
        GGML_TENSOR_LOCALS(size_t, nb, dst, nb)

        const int64_t DK = nek0;
        const int64_t DV = nev0;

        const bool supported_prec  = (ggml_prec_get_acc(dst) == GGML_PREC_F32 || ggml_prec_get_acc(dst) == GGML_PREC_BF16 || ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED);
        const bool supported_types = (q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);
        const bool supported_shape = (DK > 0 && DK <= 128 && DV > 0 && DV <= 128);
        const bool supported_vlen  = (__riscv_vlenb() == 128);

#if defined(RISCV64_SPACEMIT_IME2)
        if (supported_prec && supported_vlen && !params->use_ref && fa_ime2_fits(dst) &&
            params->wsize >= spacemit_kernels::ime2::flash_attn_ext_tiled_work_size(dst, params->nth)) {
            // every thread joins: it packs a share of the cache before its rows
            const int64_t nr = neq1 * neq2 * neq3;
            const int64_t dr = (nr + params->nth - 1) / params->nth;
            const int64_t r0 = MIN(dr * params->ith, nr);
            spacemit_kernels::ime2::forward_flash_attn_ext_tiled(params, dst, r0, MIN(r0 + dr, nr));
            return;
        }
#endif

        if (!(supported_prec && supported_types && supported_shape && supported_vlen)) {
            ggml_compute_forward_flash_attn_ext(params, dst);
            return;
        }

        // total rows in q
        const int64_t nr = neq1 * neq2 * neq3;

        // rows per thread
        const int ith = params->ith;
        const int nth = params->nth;

        static constexpr int64_t Q_TILE_SZ = ggml_fa_tile_config::Q;
        const bool               use_tiled = !params->use_ref && (neq1 >= Q_TILE_SZ);

        // 4x chunks per thread
        // int     nth_scaled = nth * 4;
        // int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
        // int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

        // if (nth == 1 || nchunk < nth) {
        //     nchunk = nth;
        // }

        const int64_t nchunk = nth;

        // The number of elements in each chunk
        const int64_t dr = (nr + nchunk - 1) / nchunk;

        long   tcm_size = 0;
        void * tcm_buf  = ggml::cpu::riscv64_spacemit::tcm_block(&tcm_size);

        const int current_chunk = ith;
        if (current_chunk < nchunk) {
            const int64_t ir0 = dr * current_chunk;
            const int64_t ir1 = MIN(ir0 + dr, nr);

            if (use_tiled) {
                spacemit_kernels::rvv::forward_flash_attn_ext_f16_tiled_vlen1024_vf16(
                    params, dst, ir0, ir1, tcm_buf, tcm_size);
            } else {
                spacemit_kernels::rvv::forward_flash_attn_ext_f16_one_chunk_vlen1024_vf16(
                    params, dst, ir0, ir1, tcm_buf, tcm_size);
            }
        }
    }

    int repack(ggml_tensor * t, const void * data, size_t data_size) override {
        memcpy(t->data, data, data_size);
        return 0;
    }
};

// bf16 weights as fp16 for vfwmadot (GGML_SPACEMIT_BF16=1 when the weights load; IME2 only).
// Each weight row is scaled by the power of two that puts its largest magnitude in [2^14, 2^15):
// bf16's 8-bit significand fits fp16's 11, so the conversion is exact, and only values more than
// 2^29 below the row's largest leave fp16's normal range (vfwmadot flushes subnormals). Each
// token's activations are scaled the same way and rounded to fp16: 11 bits, where the generic
// path's bf16 keeps 8. Layout: panels of 8 rows (the last padded with zeros), each k/8 tiles of
// 128 B, 8 rows of 8 fp16; then one f32 a padded row, the factor that undoes its scale.
static bool bf16_ime_enabled() {
    const char * e = getenv("GGML_SPACEMIT_BF16");
    return e != nullptr && atoi(e) != 0;
}

static int64_t bf16_ime_rows_pad(const ggml_tensor * t) {
    return (t->ne[1] + 7) / 8 * 8;
}

// s with amax * 2^s in [2^14, 2^15); 0 for zero, infinite or NaN amax
static int bf16_ime_shift(float amax) {
    if (!(amax > 0) || !std::isfinite(amax)) {
        return 0;
    }
    int e;
    std::frexp(amax, &e);  // amax in [2^(e-1), 2^e)
    return std::clamp(15 - e, -100, 100);
}

// Up to this many tokens an RVV product reads the panels instead of vfwmadot. Only one: the RVV
// product's cost grows with each token, and vfwmadot's does not up to 8. On the BPI-SM10 a
// token's bf16 products took 31 ms at 2 tokens and 48 at 4 on RVV, against 28 at 8 on the IME
// (round 20261223-204223). GGML_SPACEMIT_BF16_VEC_TOKENS sets it in a measurement build.
static int64_t bf16_ime_vec_tokens() {
#ifdef GGML_BUILD_MEASURE
    const char * e = getenv("GGML_SPACEMIT_BF16_VEC_TOKENS");
    return e != nullptr ? atoll(e) : 1;
#else
    return 1;
#endif
}

class tensor_traits_bf16_fp16 : public tensor_traits_base {
    bool work_size(int /* n_threads */, const ggml_tensor * op, size_t & size) override {
        if (op->op != GGML_OP_MUL_MAT) {
            return false;
        }
        const int64_t k = op->src[0]->ne[0];
        const int64_t n = ggml_nrows(op->src[1]);
        // few tokens: 8 k fp16 a token (repeated); else a tile row of k fp16 a token, in groups of 8
        const bool    v = n <= bf16_ime_vec_tokens();
        const int64_t t = v ? n : (n + 7) / 8 * 8;
        const int64_t h = v ? 8 * k * n : k * t;
        size            = h * sizeof(uint16_t) + t * sizeof(float) + 64;
        return true;
    }

    // a token's activations from x, with its power-of-two scale (bf16_ime_shift)
    static const float * token_row(const ggml_tensor * x, int64_t t, float & sc, float & f) {
        const int64_t i11 = t % x->ne[1], i12 = (t / x->ne[1]) % x->ne[2], i13 = t / (x->ne[1] * x->ne[2]);
        const float * xr = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + i11 * x->nb[1] +
                                                           i12 * x->nb[2] + i13 * x->nb[3]);
        const int64_t k  = x->ne[0];
        vfloat32m1_t  mx = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        for (int64_t l = 0; l < k;) {
            const size_t vl = __riscv_vsetvl_e32m8(k - l);
            mx = __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(__riscv_vle32_v_f32m8(xr + l, vl), vl), mx, vl);
            l += vl;
        }
        const int sh = bf16_ime_shift(__riscv_vfmv_f_s_f32m1_f32(mx));
        sc           = std::ldexp(1.0f, sh);
        f            = std::ldexp(1.0f, -sh);
        return xr;
    }

    // Few tokens: each token's fp16 activations repeated to the panels' layout (8 copies of each
    // 8-value chunk), so a panel's products are one elementwise vfwmacc; then each row sums its lanes.
    static void forward_vec(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * w   = op->src[0];
        const ggml_tensor * x   = op->src[1];
        const int           ith = params->ith;
        const int           nth = params->nth;
        const int64_t       k   = w->ne[0];
        const int64_t       m   = w->ne[1];
        const int64_t       mp  = bf16_ime_rows_pad(w);
        const int64_t       np  = mp / 8;
        const int64_t       n   = ggml_nrows(x);
        const int64_t       k8  = k / 8;

        auto *       ax  = reinterpret_cast<_Float16 *>(GGML_PAD(reinterpret_cast<uintptr_t>(params->wdata), 64));
        float *      fx  = reinterpret_cast<float *>(ax + n * 8 * k);
        const auto * wt  = static_cast<const _Float16 *>(w->data);
        const auto * fw  = reinterpret_cast<const float *>(static_cast<const uint16_t *>(w->data) + mp * k);
        char *       dst = static_cast<char *>(op->data);

        // each thread scales every token (one pass over k) and repeats its share of the chunks
        const vuint16m4_t idx = __riscv_vadd_vv_u16m4(  // lane j takes value (j / 64) * 8 + j % 8
            __riscv_vsll_vx_u16m4(__riscv_vsrl_vx_u16m4(__riscv_vid_v_u16m4(256), 6, 256), 3, 256),
            __riscv_vand_vx_u16m4(__riscv_vid_v_u16m4(256), 7, 256), 256);
        const int64_t     c0 = k8 * ith / nth, c1 = k8 * (ith + 1) / nth;
        for (int64_t t = 0; t < n; t++) {
            float         sc, f;
            const float * xr = token_row(x, t, sc, f);
            if (ith == 0) {
                fx[t] = f;
            }
            for (int64_t c = c0; c < c1; c += 4) {
                const int64_t       nc = std::min<int64_t>(4, c1 - c);
                const vfloat16mf2_t h  = __riscv_vfncvt_f_f_w_f16mf2(
                    __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(xr + c * 8, nc * 8), sc, nc * 8), nc * 8);
                __riscv_vse16_v_f16m4(ax + t * 8 * k + c * 64,
                                      __riscv_vrgatherei16_vv_f16m4(__riscv_vlmul_ext_v_f16mf2_f16m4(h), idx, nc * 64),
                                      nc * 64);
            }
        }
        ggml_barrier(params->threadpool);

        const int64_t     p0 = np * ith / nth, p1 = np * (ith + 1) / nth;
        alignas(64) float lanes[64];
        for (int64_t p = p0; p < p1; p++) {
            const _Float16 * b  = wt + p * 8 * k;
            const int64_t    r0 = p * 8;
            for (int64_t t = 0; t < n; t++) {
                const _Float16 * a   = ax + t * 8 * k;
                vfloat32m8_t     acc = __riscv_vfmv_v_f_f32m8(0.0f, 256);
                for (int64_t l = 0; l < 8 * k;) {  // 8 k is a multiple of 64, so lane j holds row (j % 64) / 8
                    const size_t vl = __riscv_vsetvl_e16m4(8 * k - l);
                    acc             = __riscv_vfwmacc_vv_f32m8_tu(acc, __riscv_vle16_v_f16m4(b + l, vl),
                                                                  __riscv_vle16_v_f16m4(a + l, vl), vl);
                    l += vl;
                }
                vfloat32m4_t h4 =
                    __riscv_vfadd_vv_f32m4(__riscv_vget_v_f32m8_f32m4(acc, 0), __riscv_vget_v_f32m8_f32m4(acc, 1), 128);
                vfloat32m2_t h2 =
                    __riscv_vfadd_vv_f32m2(__riscv_vget_v_f32m4_f32m2(h4, 0), __riscv_vget_v_f32m4_f32m2(h4, 1), 64);
                __riscv_vse32_v_f32m2(lanes, h2, 64);
                float * d = reinterpret_cast<float *>(dst + t * op->nb[1]);
                for (int64_t r = 0; r < 8 && r0 + r < m; r++) {
                    float s = 0;
                    for (int i = 0; i < 8; i++) {
                        s += lanes[r * 8 + i];
                    }
                    d[r0 + r] = s * fw[r0 + r] * fx[t];
                }
            }
        }
    }

    bool compute_forward(ggml_compute_params * params, ggml_tensor * op) override {
        if (op->op != GGML_OP_MUL_MAT) {
            return false;
        }
        if (ggml_nrows(op->src[1]) <= bf16_ime_vec_tokens()) {
            forward_vec(params, op);
            return true;
        }
        const ggml_tensor * w   = op->src[0];
        const ggml_tensor * x   = op->src[1];
        const int           ith = params->ith;
        const int           nth = params->nth;
        const int64_t       k   = w->ne[0];
        const int64_t       m   = w->ne[1];
        const int64_t       mp  = bf16_ime_rows_pad(w);
        const int64_t       np  = mp / 8;       // weight panels
        const int64_t       n   = ggml_nrows(x);
        const int64_t       ng  = (n + 7) / 8;  // token groups
        const int64_t       k8  = k / 8;

        auto *       at  = reinterpret_cast<uint16_t *>(GGML_PAD(reinterpret_cast<uintptr_t>(params->wdata), 64));
        float *      fx  = reinterpret_cast<float *>(at + ng * 8 * k);
        const auto * wt  = static_cast<const uint16_t *>(w->data);
        const auto * fw  = reinterpret_cast<const float *>(wt + mp * k);
        char *       dst = static_cast<char *>(op->data);
        const size_t nb1 = op->nb[1];

        // activations to fp16 tiles, a token at a time
        std::vector<uint16_t> row(k);
        for (int64_t t = ith; t < ng * 8; t += nth) {
            uint16_t * g = at + (t / 8) * 8 * k + (t % 8) * 8;
            if (t >= n) {
                for (int64_t b = 0; b < k8; b++) {
                    memset(g + b * 64, 0, 16);
                }
                fx[t] = 0;
                continue;
            }
            float         sc, f;
            const float * xr = token_row(x, t, sc, f);
            for (int64_t l = 0; l < k;) {
                const size_t vl = __riscv_vsetvl_e32m8(k - l);
                vfloat32m8_t v  = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(xr + l, vl), sc, vl);
                __riscv_vse16_v_f16m4(reinterpret_cast<_Float16 *>(row.data() + l), __riscv_vfncvt_f_f_w_f16m4(v, vl),
                                      vl);
                l += vl;
            }
            for (int64_t b = 0; b < k8; b++) {
                memcpy(g + b * 64, row.data() + b * 8, 16);
            }
            fx[t] = f;
        }
        ggml_barrier(params->threadpool);

        // blocks of 2 token groups by 4 panels, a contiguous range of them a thread, panel-major
        const int64_t pb    = (np + 3) / 4;
        const int64_t gb    = (ng + 1) / 2;
        const int64_t total = pb * gb;
        const int64_t b0    = total * ith / nth;
        const int64_t b1    = total * (ith + 1) / nth;

        const size_t      vl32 = 32;
        vuint32m1_t       j    = __riscv_vid_v_u32m1(vl32);
        const vuint32m1_t col  = __riscv_vand_vx_u32m1(j, 7, vl32);  // row of the weights
        const vuint32m1_t tok  = __riscv_vsrl_vx_u32m1(j, 3, vl32);  // token, 0-3
        const vuint32m1_t off  = __riscv_vadd_vv_u32m1(__riscv_vmul_vx_u32m1(tok, (uint32_t) nb1, vl32),
                                                       __riscv_vsll_vx_u32m1(col, 2, vl32), vl32);
        // k in chunks: a chunk of the 4 panels (64 KiB) stays in cache while up to kBlocks blocks
        // of the same panels run it, their sums kept in cbuf between chunks (same bits as one
        // pass). Unchunked, a block at k 8192 read 768 KB that nothing reused, and the product
        // ran at the memory's rate (hc_ffn_down_inject, 170 GOP/s).
        constexpr int64_t                      kChunk8 = 128;  // tiles of 8 k: 1,024 values
        constexpr int64_t                      kBlocks = 16;   // their sums: 32 KiB
        static thread_local std::vector<float> cbuf;
        cbuf.resize(kBlocks * 8 * 64);
        for (int64_t blk = b0; blk < b1;) {
            const int64_t p0  = (blk / gb) * 4;
            const int64_t end = std::min({ b1, (blk / gb + 1) * gb, blk + kBlocks });
            const uint16_t * b[4];
            for (int64_t kk = 0; kk < k8; kk += kChunk8) {
                const int64_t kn = std::min(kChunk8, k8 - kk);
                for (int q = 0; q < 4; q++) {
                    b[q] = wt + std::min(p0 + q, np - 1) * 8 * k + kk * 64;
                }
                for (int64_t bb = blk; bb < end; bb++) {
                    const int64_t    g0 = (bb % gb) * 2;
                    const uint16_t * a0 = at + g0 * 8 * k + kk * 64;
                    const uint16_t * a1 = g0 + 1 < ng ? a0 + 8 * k : a0;
                    spacemit_kernels::ime2::fp16_gemm_kernel_g2p4(a0, a1, b, kn, cbuf.data() + (bb - blk) * 8 * 64,
                                                                  kk > 0);
                }
            }
            for (int64_t bb = blk; bb < end; bb++) {
                const int64_t g0 = (bb % gb) * 2;
                const float * c  = cbuf.data() + (bb - blk) * 8 * 64;
                for (int gi = 0; gi < 2 && g0 + gi < ng; gi++) {
                    const int64_t t0 = (g0 + gi) * 8;
                    for (int q = 0; q < 4 && p0 + q < np; q++) {
                        const int64_t r0   = (p0 + q) * 8;
                        const float * tile = c + (gi * 4 + q) * 64;
                        if (t0 + 8 <= n && r0 + 8 <= m) {
                            const vfloat32m1_t wv = __riscv_vrgather_vv_f32m1(__riscv_vle32_v_f32m1(fw + r0, 8), col, vl32);
                            for (int h = 0; h < 2; h++) {
                                const vfloat32m1_t tv =
                                    __riscv_vrgather_vv_f32m1(__riscv_vle32_v_f32m1(fx + t0 + 4 * h, 4), tok, vl32);
                                vfloat32m1_t v = __riscv_vle32_v_f32m1(tile + 32 * h, vl32);
                                v              = __riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(v, wv, vl32), tv, vl32);
                                __riscv_vsuxei32_v_f32m1(
                                    reinterpret_cast<float *>(dst + (t0 + 4 * h) * nb1 + r0 * sizeof(float)), off, v, vl32);
                            }
                        } else {
                            for (int64_t i = 0; i < 8 && t0 + i < n; i++) {
                                float * d = reinterpret_cast<float *>(dst + (t0 + i) * nb1);
                                for (int64_t jj = 0; jj < 8 && r0 + jj < m; jj++) {
                                    d[r0 + jj] = tile[i * 8 + jj] * fw[r0 + jj] * fx[t0 + i];
                                }
                            }
                        }
                    }
                }
            }
            blk = end;
        }
        return true;
    }

    int repack(ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_ASSERT(data_size == (size_t) (t->ne[0] * t->ne[1]) * sizeof(ggml_bf16_t));
        repack_rows(t, static_cast<const ggml_bf16_t *>(data), [](ggml_bf16_t v) { return GGML_BF16_TO_FP32(v); });
        return 0;
    }

  protected:
    // the panels and row factors from rows of T, read through to_f32
    template <typename T, typename F> static void repack_rows(ggml_tensor * t, const T * src, F to_f32) {
        const int64_t k  = t->ne[0];
        const int64_t m  = t->ne[1];
        const int64_t mp = bf16_ime_rows_pad(t);
        auto *        wt = static_cast<uint16_t *>(t->data);
        auto *        fw = reinterpret_cast<float *>(wt + mp * k);
        for (int64_t r = 0; r < mp; r++) {
            uint16_t * pd = wt + (r / 8) * 8 * k + (r % 8) * 8;
            if (r >= m) {
                for (int64_t b = 0; b < k / 8; b++) {
                    memset(pd + b * 64, 0, 16);
                }
                fw[r] = 0;
                continue;
            }
            const T * sr   = src + r * k;
            float     amax = 0;
            for (int64_t l = 0; l < k; l++) {
                amax = std::fmax(amax, std::fabs(to_f32(sr[l])));
            }
            const int   sh = bf16_ime_shift(amax);
            const float sc = std::ldexp(1.0f, sh);
            for (int64_t l = 0; l < k; l++) {
                pd[(l / 8) * 64 + l % 8] = GGML_CPU_FP32_TO_FP16(to_f32(sr[l]) * sc);
            }
            fw[r] = std::ldexp(1.0f, -sh);
        }
    }
};

// The MoE routers (ffn_gate_inp), f32 in the model, through the same panels: f32 rounds to fp16
// once at load, each row scaled as the bf16 weights are (GGML_SPACEMIT_BF16=1). The router picks
// the experts, so a rounding can flip a choice: the ppl step's KLD says whether it does.
// GGML_SPACEMIT_ROUTER_FP16=0 (read when the weights load) keeps them f32 on the CPU.
static bool router_fp16_enabled() {
    const char * e = getenv("GGML_SPACEMIT_ROUTER_FP16");
    return e == nullptr || atoi(e) != 0;
}

class tensor_traits_f32_fp16 : public tensor_traits_bf16_fp16 {
    int repack(ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_ASSERT(data_size == (size_t) (t->ne[0] * t->ne[1]) * sizeof(float));
        repack_rows(t, static_cast<const float *>(data), [](float v) { return v; });
        return 0;
    }
};

// Impl By IME1
static const tensor_traits<block_q4_0, 32, 16>  q4_0_16x32_q8_0;
static const tensor_traits<block_q4_1, 32, 16>  q4_1_16x32_q8_0;
static const tensor_traits<block_q4_K, 32, 16>  q4_k_16x32_q8_0;
static const tensor_traits<block_q8_0, 32, 16>  q8_0_16x32_q8_0;
// Impl By IME2
static const tensor_traits<block_q2_K, 256, 32> q2_k_32x256_q8_0;
static const tensor_traits<block_q3_K, 256, 32> q3_k_32x256_q8_0;
static const tensor_traits<block_q4_0, 32, 32>  q4_0_32x32_q8_0;
static const tensor_traits<block_q4_1, 32, 32>  q4_1_32x32_q8_0;
static const tensor_traits<block_q4_0, 256, 32> q4_0_32x256_q8_0;
static const tensor_traits<block_q4_1, 256, 32> q4_1_32x256_q8_0;
static const tensor_traits<block_q4_K, 32, 32>  q4_k_32x32_q8_0;
static const tensor_traits<block_q6_K, 32, 32>  q6_k_32x32_q8_0;
static const tensor_traits<block_q8_0, 32, 32>  q8_0_32x32_q8_0;
static const tensor_traits<ggml_fp8_e4m3_t, 32, 32> f8_e4m3_32x32_q8_0;
static const tensor_traits<block_mxfp4, 32, 32> mxfp4_32x32_q8_0;
static const tensor_traits<block_q5_K, 32, 32>  q5_k_32x32_q8_0;
static const tensor_traits<block_q5_1, 32, 32>  q5_1_32x32_q8_0;
static const tensor_traits<block_q5_0, 32, 32>  q5_0_32x32_q8_0;
// Impl By RVV
static const tensor_traits_common               rvv_impl;
// Impl By IME2's vfwmadot
static const tensor_traits_bf16_fp16            bf16_fp16_ime;
static const tensor_traits_f32_fp16             f32_fp16_ime;

}  // namespace ggml::cpu::riscv64_spacemit

static const ggml::cpu::tensor_traits * ggml_riscv64_spacemit_get_optimal_repack_type(const ggml_tensor * cur) {
    switch (cur->type) {
        case GGML_TYPE_Q2_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q2_k_32x256_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_Q3_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q3_k_32x256_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_Q4_0:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && cur->ne[0] % 256 == 0 &&
                    (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q4_0_32x256_q8_0;
                }

                // a 2-D weight of other row counts too (MTP's hc_ffn_down_inject, 260 rows), its last
                // row group padded
                if ((cur->ne[1] % 32 == 0 || ggml_n_dims(cur) == 2) &&
                    (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q4_0_32x32_q8_0;
                }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
                if (cur->ne[1] % 16 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime1)) {
                    return &ggml::cpu::riscv64_spacemit::q4_0_16x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_Q4_1:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && cur->ne[0] % 256 == 0 &&
                    (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q4_1_32x256_q8_0;
                }

                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q4_1_32x32_q8_0;
                }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
                if (cur->ne[1] % 16 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime1)) {
                    return &ggml::cpu::riscv64_spacemit::q4_1_16x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_Q4_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q4_k_32x32_q8_0;
                }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
                if (cur->ne[1] % 16 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime1)) {
                    return &ggml::cpu::riscv64_spacemit::q4_k_16x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_Q6_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if ((ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q6_k_32x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_Q8_0:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if ((ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q8_0_32x32_q8_0;
                }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
                if (cur->ne[1] % 16 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime1)) {
                    return &ggml::cpu::riscv64_spacemit::q8_0_16x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_F8_E4M3:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2 && ggml_is_contiguous(cur) &&
                    cur->ne[0] % QK8_0 == 0 &&
                    (ggml_n_dims(cur) == 2 || (ggml_n_dims(cur) == 3 && cur->ne[1] % 32 == 0))) {
                    return &ggml::cpu::riscv64_spacemit::f8_e4m3_32x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_MXFP4:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (ggml_n_dims(cur) == 2 && cur->ne[0] % 32 == 0 && cur->ne[1] % 32 == 0 &&
                    (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::mxfp4_32x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_Q5_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q5_k_32x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_Q5_1:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q5_1_32x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_Q5_0:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &ggml::cpu::riscv64_spacemit::q5_0_32x32_q8_0;
                }
#endif
            }
            break;
        case GGML_TYPE_BF16:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (ggml_n_dims(cur) == 2 && cur->ne[0] % 8 == 0 && ggml::cpu::riscv64_spacemit::bf16_ime_enabled() &&
                    ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2) {
                    return &ggml::cpu::riscv64_spacemit::bf16_fp16_ime;
                }
#endif
            }
            break;
        case GGML_TYPE_F32:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                // only the routers: other f32 weights are norms and small vectors
                if (ggml_n_dims(cur) == 2 && cur->ne[0] % 8 == 0 && strstr(cur->name, "ffn_gate_inp") != nullptr &&
                    ggml::cpu::riscv64_spacemit::bf16_ime_enabled() &&
                    ggml::cpu::riscv64_spacemit::router_fp16_enabled() &&
                    ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2) {
                    return &ggml::cpu::riscv64_spacemit::f32_fp16_ime;
                }
#endif
            }
            break;
        default:
            break;
    }

    return nullptr;
}

static enum ggml_status ggml_backend_riscv64_spacemit_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                                                         ggml_tensor *         tensor) {
    tensor->extra =
        (void *) const_cast<ggml::cpu::tensor_traits *>(ggml_riscv64_spacemit_get_optimal_repack_type(tensor));

    GGML_UNUSED(buffer);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_riscv64_spacemit_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);

    void * base = buffer->context;
    if (base == nullptr) {
        return;
    }

    ggml::cpu::riscv64_spacemit::spine_mem_pool_free(base);
}

static void * ggml_backend_riscv64_spacemit_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);

    void * base = buffer->context;
    GGML_ASSERT(base != nullptr);
    return base;
}

static void ggml_backend_riscv64_spacemit_buffer_memset_tensor(ggml_backend_buffer_t buffer,
                                                               ggml_tensor *         tensor,
                                                               uint8_t               value,
                                                               size_t                offset,
                                                               size_t                size) {
    GGML_ASSERT(tensor);
    memset((char *) tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_riscv64_spacemit_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);

    void * base = buffer->context;
    GGML_ASSERT(base != nullptr);
    memset(base, value, buffer->size);
}

static void ggml_backend_riscv64_spacemit_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                            ggml_tensor *         tensor,
                                                            const void *          data,
                                                            size_t                offset,
                                                            size_t                size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    auto tensor_traits = (ggml::cpu::riscv64_spacemit::tensor_traits_base *) tensor->extra;
    if (tensor_traits) {
        auto OK = tensor_traits->repack(tensor, data, size);
        GGML_ASSERT(OK == 0);
    }

    GGML_UNUSED(buffer);
}

static const ggml_backend_buffer_i ggml_backend_riscv64_spacemit_buffer_i = {
    /* .free_buffer     = */ ggml_backend_riscv64_spacemit_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_riscv64_spacemit_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_riscv64_spacemit_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_riscv64_spacemit_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_riscv64_spacemit_buffer_set_tensor,
    /* .get_tensor      = */ nullptr,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_riscv64_spacemit_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const char * ggml_backend_cpu_riscv64_spacemit_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_RISCV64_SPACEMIT";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_riscv64_spacemit_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft,
                                                                                        size_t size) {
    void * base = ggml::cpu::riscv64_spacemit::spine_mem_pool_alloc(size, 64);
    if (base == nullptr) {
        return nullptr;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_riscv64_spacemit_buffer_i, base, size);
}

static size_t ggml_backend_cpu_riscv64_spacemit_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 64;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cpu_riscv64_spacemit_nbytes(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
    }

    GGML_UNUSED(buft);

    const auto plain_nbytes = [&]() {
        size_t total = ggml_type_size(tensor->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            total += (tensor->ne[i] - 1) * tensor->nb[i];
        }
        return total;
    };

    if ((tensor->type == GGML_TYPE_BF16 || tensor->type == GGML_TYPE_F32) &&
        ggml_riscv64_spacemit_get_optimal_repack_type(tensor)) {
        // fp16 panels of 8 rows and a factor a row (tensor_traits_bf16_fp16, tensor_traits_f32_fp16)
        const size_t rows = (tensor->ne[1] + 7) / 8 * 8;
        return rows * tensor->ne[0] * sizeof(uint16_t) + rows * sizeof(float);
    }

    const size_t blck_size = ggml_blck_size(tensor->type);
    if (blck_size == 1) {
        if (tensor->type == GGML_TYPE_F8_E4M3 && ggml_riscv64_spacemit_get_optimal_repack_type(tensor) != nullptr) {
            const size_t nblocks = static_cast<size_t>(tensor->ne[0]) / QK8_0;
            const size_t ne1     = static_cast<size_t>(tensor->ne[1]);
            const size_t ne2     = static_cast<size_t>(tensor->ne[2]);
            const size_t ne3     = static_cast<size_t>(tensor->ne[3]);
            GGML_ASSERT(ne1 <= std::numeric_limits<size_t>::max() - 31);
            const size_t padded_ne1 = GGML_PAD(ne1, 32);
            GGML_ASSERT(nblocks == 0 || padded_ne1 <= std::numeric_limits<size_t>::max() / nblocks);
            size_t total_blocks = padded_ne1 * nblocks;
            GGML_ASSERT(ne2 == 0 || total_blocks <= std::numeric_limits<size_t>::max() / ne2);
            total_blocks *= ne2;
            GGML_ASSERT(ne3 == 0 || total_blocks <= std::numeric_limits<size_t>::max() / ne3);
            total_blocks *= ne3;
            GGML_ASSERT(total_blocks <= std::numeric_limits<size_t>::max() / sizeof(block_q8_0));
            return total_blocks * sizeof(block_q8_0);
        }
        return plain_nbytes();
    }

    const size_t row_nbytes = tensor->ne[0] * tensor->nb[0] / blck_size;

    const auto add_strided_nbytes = [&](size_t total, size_t src_block_size, size_t dst_block_size) {
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            total += (tensor->ne[i] - 1) * (tensor->nb[i] / src_block_size) * dst_block_size;
        }
        return total;
    };

    const auto remap_block_nbytes = [&](size_t src_block_size, size_t dst_block_size, int64_t padded_rows = 0) {
        GGML_ASSERT(row_nbytes % src_block_size == 0);

        size_t total =
            add_strided_nbytes((row_nbytes / src_block_size) * dst_block_size, src_block_size, dst_block_size);

        if (padded_rows > 0 && tensor->ne[1] % padded_rows != 0) {
            total += (padded_rows - tensor->ne[1] % padded_rows) * (tensor->nb[1] / src_block_size) * dst_block_size;
        }

        return total;
    };

    size_t nbytes = row_nbytes;
    switch (tensor->type) {
        case GGML_TYPE_Q4_K:
            nbytes = remap_block_nbytes(sizeof(block_q4_K), sizeof(block_q4_1) * 8);
            break;
        case GGML_TYPE_Q6_K:
            nbytes = remap_block_nbytes(sizeof(block_q6_K), sizeof(block_q8_0) * 8, 32);
            break;
        case GGML_TYPE_Q8_0:
            nbytes = remap_block_nbytes(sizeof(block_q8_0), sizeof(block_q8_0), 32);
            break;
        case GGML_TYPE_Q4_0:
            nbytes = remap_block_nbytes(sizeof(block_q4_0), sizeof(block_q4_0), 32);
            break;
        case GGML_TYPE_Q2_K:
            nbytes = remap_block_nbytes(sizeof(block_q2_K), sizeof(spacemit_kernels::nrow_block_q2_k<1>));
            break;
        case GGML_TYPE_Q3_K:
            nbytes = remap_block_nbytes(sizeof(block_q3_K), sizeof(spacemit_kernels::nrow_block_q3_k<1>));
            break;
        case GGML_TYPE_MXFP4:
            nbytes = remap_block_nbytes(sizeof(block_mxfp4), sizeof(spacemit_kernels::nrow_block_mxfp4<1>));
            break;
        case GGML_TYPE_Q5_K:
            nbytes = remap_block_nbytes(sizeof(block_q5_K), sizeof(spacemit_kernels::nrow_block_q5_1<1>) * 8);
            break;
        case GGML_TYPE_Q5_1:
            nbytes = remap_block_nbytes(sizeof(block_q5_1), sizeof(spacemit_kernels::nrow_block_q5_1<1>));
            break;
        case GGML_TYPE_Q5_0:
            nbytes = remap_block_nbytes(sizeof(block_q5_0), sizeof(spacemit_kernels::nrow_block_q5_0<1>));
            break;
        default:
            nbytes = add_strided_nbytes(row_nbytes, 1, 1);
            break;
    }

    return nbytes;
}

namespace ggml::cpu::riscv64_spacemit {

class extra_buffer_type : ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const ggml_tensor * op) override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                if (op->src[0]->buffer && (ggml_n_dims(op->src[0]) == 2) &&
                    op->src[0]->buffer->buft == ggml_backend_cpu_riscv64_spacemit_buffer_type() &&
                    ggml_riscv64_spacemit_get_optimal_repack_type(op->src[0])) {
                    if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_MXFP4 && !ggml_is_contiguous(op->src[1])) {
                        return false;
                    }
                    if ((op->src[0]->type == GGML_TYPE_BF16 || op->src[0]->type == GGML_TYPE_F32) &&
                        op->src[1]->nb[0] != sizeof(float)) {
                        return false;  // tensor_traits_bf16_fp16 reads each token's row as a vector
                    }
                    if (op->src[0]->type == GGML_TYPE_F8_E4M3) {
                        if (op->src[0]->view_src != nullptr || !ggml_is_contiguous(op->src[1])) {
                            return false;
                        }
                        if (op->src[2] && op->src[2]->buffer && !ggml_backend_buft_is_host(op->src[2]->buffer->buft)) {
                            return false;
                        }
                    }
                    if (op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) {
                        return true;
                    }
                }
                break;
            case GGML_OP_MUL_MAT_ID:
                if (op->src[0]->buffer && (ggml_n_dims(op->src[0]) == 3) &&
                    op->src[0]->buffer->buft == ggml_backend_cpu_riscv64_spacemit_buffer_type() &&
                    ggml_riscv64_spacemit_get_optimal_repack_type(op->src[0])) {
                    if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F8_E4M3) {
                        if (op->src[0]->view_src != nullptr || !ggml_is_contiguous_rows(op->src[1])) {
                            return false;
                        }
                        if (op->src[3] && op->src[3]->buffer && !ggml_backend_buft_is_host(op->src[3]->buffer->buft)) {
                            return false;
                        }
                    }
                    if (op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) {
                        return true;
                    }
                }
                break;
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const ggml_tensor * op) override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
                if (op->src[0]->buffer && op->src[0]->buffer->buft == ggml_backend_cpu_riscv64_spacemit_buffer_type()) {
                    return (ggml::cpu::tensor_traits *) op->src[0]->extra;
                }
                break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV:
            case GGML_OP_FLASH_ATTN_EXT:
            case GGML_OP_CONT:
            case GGML_OP_CPY:
            case GGML_OP_REPEAT:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_GET_ROWS:
            case GGML_OP_CONCAT:
            case GGML_OP_GATED_DELTA_NET:
                return (ggml::cpu::tensor_traits *) (&ggml::cpu::riscv64_spacemit::rvv_impl);
            case GGML_OP_UNARY:
                if (ggml_get_unary_op(op) == GGML_UNARY_OP_TANH && op->src[0]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(op->src[0])) {
                    return (ggml::cpu::tensor_traits *) (&ggml::cpu::riscv64_spacemit::rvv_impl);
                }
                if (ggml_get_unary_op(op) == GGML_UNARY_OP_GELU && op->src[0]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(op->src[0])) {
                    return (ggml::cpu::tensor_traits *) (&ggml::cpu::riscv64_spacemit::rvv_impl);
                }
                break;
            case GGML_OP_GLU:
                if (ggml_get_glu_op(op) == GGML_GLU_OP_GEGLU && op->src[0]->type == GGML_TYPE_F32) {
                    return (ggml::cpu::tensor_traits *) (&ggml::cpu::riscv64_spacemit::rvv_impl);
                }
                break;
            default:
                // GGML_ABORT("fatal error");
                break;
        }

        return nullptr;
    }
};

}  // namespace ggml::cpu::riscv64_spacemit

ggml_backend_buffer_type_t ggml_backend_cpu_riscv64_spacemit_buffer_type(void) {
    static ggml_backend_buffer_type ggml_backend_cpu_buffer_type_riscv64_spacemit = {
  /* .iface    = */
        {
         /* .get_name           = */ ggml_backend_cpu_riscv64_spacemit_buffer_type_get_name,
         /* .alloc_buffer       = */ ggml_backend_cpu_riscv64_spacemit_buffer_type_alloc_buffer,
         /* .alloc_buffer_n     = */ NULL,
         /* .get_alignment      = */ ggml_backend_cpu_riscv64_spacemit_buffer_type_get_alignment,
         /* .get_max_size       = */ nullptr,
         /* .get_alloc_size     = */ ggml_backend_cpu_riscv64_spacemit_nbytes,
         /* .get_alloc_size_n   = */ NULL,
         /* .is_host            = */ nullptr,
         },
 /* .device  = */
        ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
 /* .context = */
        new ggml::cpu::riscv64_spacemit::extra_buffer_type(),
    };

    return &ggml_backend_cpu_buffer_type_riscv64_spacemit;
}

namespace {

static int ggml_spacemit_ai_cpu_id_for_thread(int thread_n) {
    const auto & perfer_core_ids = ggml::cpu::riscv64_spacemit::global_spine_env_info.perfer_core_ids;
    if (thread_n < 0 || static_cast<size_t>(thread_n) >= perfer_core_ids.size()) {
        GGML_ABORT("thread_n %d exceeds perfer_core_ids size %zu\n", thread_n, perfer_core_ids.size());
    }

    return perfer_core_ids[static_cast<size_t>(thread_n)] -
           ggml::cpu::riscv64_spacemit::global_spine_env_info.aicpu_id_offset;
}

static void * ggml_spacemit_tcm_buffer_for_thread(int thread_n) {
    const int ai_cpu_id = ggml_spacemit_ai_cpu_id_for_thread(thread_n);
    return ggml::cpu::riscv64_spacemit::spine_mem_pool_tcm_mem_get(ai_cpu_id);
}

}  // namespace

extern "C" {
static int bind_ai_thread() {
    int  fd, bytes;
    char str[32];

    fd = open("/proc/set_ai_thread", O_WRONLY);
    if (fd < 0) {
        GGML_LOG_ERROR("try open /proc/set_ai_thread failed\n");
        return -1;
    }

    snprintf(str, 16, "%d", 0);
    bytes = write(fd, str, strlen(str));
    if (bytes < 0) {
        GGML_LOG_ERROR("try write /proc/set_ai_thread failed\n");
        close(fd);
        return -1;
    }

    close(fd);
    return 0;
}

// Without GGML_SPACEMIT_SPERT=1: the threadpool's threads bind to the AI cores and take their TCM blocks
void ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(int thread_n) {
    int cpu_id = sched_getcpu();
    if (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2 &&
        !((1 << cpu_id) & ggml::cpu::riscv64_spacemit::global_spine_env_info.cpu_mask)) {
        GGML_PRINT_DEBUG("bind_ai_thread for thread %d, pid %d\n", thread_n, getpid());
        bind_ai_thread();
    }

    if (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_tcm &&
        ggml::cpu::riscv64_spacemit::tls_context.cpu_id == -1) {
        CPU_ZERO(&(ggml::cpu::riscv64_spacemit::tls_context.cpuset));
        pthread_t    main_thread     = pthread_self();
        const auto & perfer_core_ids = ggml::cpu::riscv64_spacemit::global_spine_env_info.perfer_core_ids;
        if (thread_n < 0 || static_cast<size_t>(thread_n) >= perfer_core_ids.size()) {
            GGML_ABORT("thread_n %d exceeds perfer_core_ids size %zu\n", thread_n, perfer_core_ids.size());
        }
        auto perfer_cpu_id = perfer_core_ids[static_cast<size_t>(thread_n)];
        CPU_SET(perfer_cpu_id, &(ggml::cpu::riscv64_spacemit::tls_context.cpuset));
        int s =
            pthread_setaffinity_np(main_thread, sizeof(cpu_set_t), &(ggml::cpu::riscv64_spacemit::tls_context.cpuset));
        if (s != 0) {
            GGML_ABORT("set thread affinity error for thread_n %d, cpu_id %d\n", thread_n, perfer_cpu_id);
        }

        int ai_cpu_id = perfer_cpu_id - ggml::cpu::riscv64_spacemit::global_spine_env_info.aicpu_id_offset;
        ggml::cpu::riscv64_spacemit::tls_context.cpu_id = ai_cpu_id;
        ggml::cpu::riscv64_spacemit::tls_context.tcm_buffer =
            ggml::cpu::riscv64_spacemit::spine_mem_pool_tcm_mem_get(ai_cpu_id);
        ggml::cpu::riscv64_spacemit::tls_context.tcm_buffer_size =
            ggml::cpu::riscv64_spacemit::global_spine_env_info.tcm_blk_size;
    }

    if (ggml::cpu::riscv64_spacemit::tls_context.tcm_buffer != nullptr) {
        void * rt =
            ggml::cpu::riscv64_spacemit::spine_mem_pool_tcm_mem_wait(ggml::cpu::riscv64_spacemit::tls_context.cpu_id);
        if (rt == nullptr) {
            GGML_ABORT("wait tcm buffer failed for cpu_id: %d", ggml::cpu::riscv64_spacemit::tls_context.cpu_id);
        }
    }
}

void ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(int thread_n) {
    if (ggml::cpu::riscv64_spacemit::tls_context.tcm_buffer != nullptr) {
        auto rt = ggml::cpu::riscv64_spacemit::spine_mem_pool_tcm_mem_release(
            ggml::cpu::riscv64_spacemit::tls_context.cpu_id);
        if (rt != 0) {
            GGML_ABORT("release tcm buffer failed for cpu_id: %d", ggml::cpu::riscv64_spacemit::tls_context.cpu_id);
        }
    }
}

int ggml_backend_cpu_riscv64_spacemit_num_prefer_cores(void) {
    return ggml::cpu::riscv64_spacemit::global_spine_env_info.num_perfer_cores;
}
}
