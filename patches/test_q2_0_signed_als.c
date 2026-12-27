/*
 * Self-contained C11 unit test & benchmark for patches/llama_cpp_q2_0_signed_als.patch
 * (upstream ggml-org/llama.cpp ggml/src/ggml-quants.c Issue #34834 fix).
 *
 * Compile & run:
 *   cc -O3 -std=c11 -Wall -Wextra -Werror patches/test_q2_0_signed_als.c -lm -o /tmp/test_q2_0_signed_als
 *   /tmp/test_q2_0_signed_als
 */

#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define QK2_0 64

#if defined(__GNUC__) || defined(__clang__)
#define GGML_RESTRICT __restrict
#else
#define GGML_RESTRICT
#endif

typedef uint16_t ggml_fp16_t;

typedef struct {
    ggml_fp16_t d;
    uint8_t qs[QK2_0 / 4];
} block_q2_0;

static inline float ggml_fp16_to_fp32(ggml_fp16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static inline ggml_fp16_t ggml_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return (ggml_fp16_t)sign;
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (ggml_fp16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0) {
            return (ggml_fp16_t)(sign | 0x7E00u);
        }
        return (ggml_fp16_t)(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        rounded = 0;
        exp += 1;
        if (exp >= 31) {
            return (ggml_fp16_t)(sign | 0x7C00u);
        }
    }
    return (ggml_fp16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

#define GGML_FP32_TO_FP16(x) ggml_fp32_to_fp16(x)
#define GGML_FP16_TO_FP32(x) ggml_fp16_to_fp32(x)

static inline size_t ggml_q2_0_row_size(int64_t n_per_row) {
    return (size_t)(n_per_row / QK2_0) * sizeof(block_q2_0);
}

/* Verbatim upstream dequantize_row_q2_0 (unchanged by patch!) */
static void dequantize_row_q2_0(const block_q2_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK2_0;
    assert(k % qk == 0);
    const int nb = (int)(k / qk);
    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < qk; ++j) {
            const int byte_index = j / 4;
            const int bit_offset = (j % 4) * 2;
            const uint8_t q = (x[i].qs[byte_index] >> bit_offset) & 0x03;
            y[i*qk + j] = ((int)q - 1) * d;
        }
    }
}

/* Verbatim upstream buggy quantize_row_q2_0_ref (Issue #34834: d = amax, ignores imatrix) */
static void quantize_row_q2_0_ref_upstream(const float * GGML_RESTRICT x, block_q2_0 * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK2_0;
    assert(k % qk == 0);
    const int nb = (int)(k / qk);
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < qk; j++) {
            const float a = fabsf(x[i*qk + j]);
            if (a > amax) amax = a;
        }
        const float d = amax;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        y[i].d = GGML_FP32_TO_FP16(d);
        for (int j = 0; j < qk / 4; ++j) {
            y[i].qs[j] = 0;
        }
        for (int j = 0; j < qk; ++j) {
            const float w = x[i*qk + j];
            int q = (int)roundf(w * id) + 1;
            if (q < 0) q = 0;
            if (q > 3) q = 3;
            const int byte_index = j / 4;
            const int bit_offset = (j % 4) * 2;
            y[i].qs[byte_index] |= (uint8_t)((uint8_t)q << bit_offset);
        }
    }
}

/* Patched Signed-d 4-level imatrix-weighted ALS encoder (matches patches/llama_cpp_q2_0_signed_als.patch) */
static void quantize_block_q2_0_signed_als(
    const float * GGML_RESTRICT xb,
    block_q2_0 * GGML_RESTRICT yb,
    const float * GGML_RESTRICT qw
) {
    static const int qk = QK2_0;
    static const float seeds[12] = {
        -0.74f, -0.60f, -0.50f, -0.42f, -0.34f, -0.27f,
         0.27f,  0.34f,  0.42f,  0.50f,  0.60f,  0.74f,
    };
    static const int n_seeds = (int)(sizeof(seeds) / sizeof(seeds[0]));
    static const int als_iters = 4;

    float amax = 0.0f;
    for (int j = 0; j < qk; ++j) {
        const float a = fabsf(xb[j]);
        if (a > amax) {
            amax = a;
        }
    }

    if (amax == 0.0f) {
        yb->d = GGML_FP32_TO_FP16(0.0f);
        memset(yb->qs, 0x55, sizeof(yb->qs));
        return;
    }

    float best_err = FLT_MAX;
    ggml_fp16_t best_d16 = GGML_FP32_TO_FP16(0.0f);
    uint8_t best_q[QK2_0];
    for (int j = 0; j < qk; ++j) {
        best_q[j] = 1;
    }

    for (int s = 0; s < n_seeds; ++s) {
        float d = amax * seeds[s];
        for (int it = 0; it < als_iters; ++it) {
            const float id = fabsf(d) > 1e-20f ? 1.0f / d : 0.0f;
            float num = 0.0f;
            float den = 0.0f;
            for (int j = 0; j < qk; ++j) {
                const float w = xb[j];
                const float u = qw ? (qw[j] > 1e-8f ? qw[j] : 1e-8f) : 1.0f;
                int c = (int)roundf(w * id);
                if (c < -1) c = -1;
                if (c >  2) c =  2;
                const float cf = (float)c;
                num += u * w * cf;
                den += u * cf * cf;
            }
            if (den > 1e-20f) {
                d = num / den;
            }
        }

        if (d >  65500.0f) d =  65500.0f;
        if (d < -65500.0f) d = -65500.0f;

        const ggml_fp16_t d16 = GGML_FP32_TO_FP16(d);
        const float df = GGML_FP16_TO_FP32(d16);
        const float idf = fabsf(df) > 1e-20f ? 1.0f / df : 0.0f;

        float err = 0.0f;
        uint8_t q_cand[QK2_0];
        for (int j = 0; j < qk; ++j) {
            const float w = xb[j];
            const float u = qw ? (qw[j] > 1e-8f ? qw[j] : 1e-8f) : 1.0f;
            int q = (int)roundf(w * idf) + 1;
            if (q < 0) q = 0;
            if (q > 3) q = 3;
            q_cand[j] = (uint8_t)q;
            const float diff = w - (float)(q - 1) * df;
            err += u * diff * diff;
        }

        if (err < best_err) {
            best_err = err;
            best_d16 = d16;
            memcpy(best_q, q_cand, sizeof(best_q));
        }
    }

    yb->d = best_d16;
    for (int j = 0; j < qk / 4; ++j) {
        yb->qs[j] = (uint8_t)(
            best_q[4*j + 0] |
            (best_q[4*j + 1] << 2) |
            (best_q[4*j + 2] << 4) |
            (best_q[4*j + 3] << 6)
        );
    }
}

static void quantize_row_q2_0_ref_patched(const float * GGML_RESTRICT x, block_q2_0 * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK2_0;
    assert(k % qk == 0);
    const int nb = (int)(k / qk);
    for (int i = 0; i < nb; i++) {
        quantize_block_q2_0_signed_als(x + i*qk, &y[i], NULL);
    }
}

static void quantize_row_q2_0_impl(
    const float * GGML_RESTRICT x,
    block_q2_0 * GGML_RESTRICT y,
    int64_t n_per_row,
    const float * GGML_RESTRICT quant_weights
) {
    assert(n_per_row % QK2_0 == 0);
    const int64_t nb = n_per_row / QK2_0;
    for (int64_t ib = 0; ib < nb; ++ib) {
        quantize_block_q2_0_signed_als(
            x + ib*QK2_0,
            &y[ib],
            quant_weights ? quant_weights + ib*QK2_0 : NULL
        );
    }
}

static size_t quantize_q2_0_patched(
    const float * GGML_RESTRICT src,
    void * GGML_RESTRICT dst,
    int64_t nrow,
    int64_t n_per_row,
    const float * quant_weights
) {
    if (!quant_weights) {
        quantize_row_q2_0_ref_patched(src, (block_q2_0 *)dst, nrow * n_per_row);
        return (size_t)nrow * ggml_q2_0_row_size(n_per_row);
    }
    const size_t row_size = ggml_q2_0_row_size(n_per_row);
    char * qrow = (char *)dst;
    for (int64_t row = 0; row < nrow; ++row) {
        quantize_row_q2_0_impl(src, (block_q2_0 *)qrow, n_per_row, quant_weights);
        src += n_per_row;
        qrow += row_size;
    }
    return (size_t)nrow * row_size;
}

/* Deterministic SplitMix64 + Box-Muller Gaussian PRNG */
static uint64_t rng_state = 20261227ULL;
static double rand_uniform(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return ((double)(z >> 11) + 0.5) / 9007199254740992.0;
}

static float rand_normal(void) {
    double u1 = rand_uniform();
    double u2 = rand_uniform();
    if (u1 < 1e-12) u1 = 1e-12;
    return (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    double nmse;
    double sqnr_db;
    double weighted_mse;
    double neg_d_share;
    double zero_share;
    double level_hist[4];
} eval_metrics_t;

static eval_metrics_t evaluate_q2_0(
    const float * orig,
    const block_q2_0 * qbuf,
    const float * qw,
    int64_t nrow,
    int64_t n_per_row
) {
    const int64_t total = nrow * n_per_row;
    const int64_t nb = total / QK2_0;
    float * recon = (float *)malloc((size_t)total * sizeof(float));
    assert(recon != NULL);
    dequantize_row_q2_0(qbuf, recon, total);

    double sig_pow = 0.0, err_pow = 0.0, w_err = 0.0, w_sum = 0.0;
    int64_t zero_cnt = 0;
    int64_t neg_d = 0;
    int64_t hist[4] = {0, 0, 0, 0};

    for (int64_t i = 0; i < nb; ++i) {
        if (GGML_FP16_TO_FP32(qbuf[i].d) < 0.0f) {
            neg_d++;
        }
        for (int j = 0; j < QK2_0; ++j) {
            const uint8_t q = (qbuf[i].qs[j / 4] >> ((j % 4) * 2)) & 0x03;
            hist[q]++;
            if (recon[i*QK2_0 + j] == 0.0f) zero_cnt++;
        }
    }

    for (int64_t r = 0; r < nrow; ++r) {
        for (int64_t c = 0; c < n_per_row; ++c) {
            const float a = orig[r*n_per_row + c];
            const float b = recon[r*n_per_row + c];
            const double diff = (double)a - (double)b;
            const double u = (double)qw[c];
            sig_pow += (double)a * (double)a;
            err_pow += diff * diff;
            w_err += u * diff * diff;
            w_sum += u * (double)a * (double)a;
        }
    }

    free(recon);
    eval_metrics_t m;
    m.nmse = err_pow / sig_pow;
    m.sqnr_db = -10.0 * log10(m.nmse);
    m.weighted_mse = w_err / w_sum;
    m.neg_d_share = (double)neg_d / (double)nb;
    m.zero_share = (double)zero_cnt / (double)total;
    for (int k = 0; k < 4; ++k) {
        m.level_hist[k] = (double)hist[k] / (double)total;
    }
    return m;
}

int main(void) {
    /* 1. Exact zero-block safety unit test */
    float zeros[QK2_0] = {0};
    block_q2_0 zblk;
    float zrecon[QK2_0];
    quantize_block_q2_0_signed_als(zeros, &zblk, NULL);
    dequantize_row_q2_0(&zblk, zrecon, QK2_0);
    assert(GGML_FP16_TO_FP32(zblk.d) == 0.0f);
    for (int j = 0; j < QK2_0; ++j) {
        assert(zrecon[j] == 0.0f);
        assert(((zblk.qs[j / 4] >> ((j % 4) * 2)) & 0x03) == 1);
    }

    /* 2. Gemma-4-26B-A4B ffn_down_exps single-expert shape: [nrow=2816, n_per_row=704] */
    const int64_t nrow = 2816;
    const int64_t n_per_row = 704;
    const int64_t total = nrow * n_per_row;
    const int64_t nb = total / QK2_0;
    const double input_mb = (double)(total * (int64_t)sizeof(float)) / (1024.0 * 1024.0);

    float * weights = (float *)malloc((size_t)total * sizeof(float));
    float * qw = (float *)malloc((size_t)n_per_row * sizeof(float));
    block_q2_0 * q_up   = (block_q2_0 *)malloc((size_t)nb * sizeof(block_q2_0));
    block_q2_0 * q_pat  = (block_q2_0 *)malloc((size_t)nb * sizeof(block_q2_0));
    block_q2_0 * q_imat = (block_q2_0 *)malloc((size_t)nb * sizeof(block_q2_0));
    assert(weights && qw && q_up && q_pat && q_imat);

    const float inv_sqrt_d = 1.0f / sqrtf((float)n_per_row);
    for (int64_t i = 0; i < total; ++i) {
        weights[i] = rand_normal() * inv_sqrt_d;
    }
    /* Realistic log-normal channel importance (simulating Gemma 4 outlier activation variance E[x_j^2]) */
    for (int64_t c = 0; c < n_per_row; ++c) {
        qw[c] = expf(1.2f * rand_normal());
    }

    const double t0 = now_ms();
    quantize_row_q2_0_ref_upstream(weights, q_up, total);
    const double t_up_ms = now_ms() - t0;

    const double t1 = now_ms();
    quantize_q2_0_patched(weights, q_pat, nrow, n_per_row, NULL);
    const double t_pat_ms = now_ms() - t1;

    const double t2 = now_ms();
    quantize_q2_0_patched(weights, q_imat, nrow, n_per_row, qw);
    const double t_imat_ms = now_ms() - t2;

    const eval_metrics_t m_up   = evaluate_q2_0(weights, q_up,   qw, nrow, n_per_row);
    const eval_metrics_t m_pat  = evaluate_q2_0(weights, q_pat,  qw, nrow, n_per_row);
    const eval_metrics_t m_imat = evaluate_q2_0(weights, q_imat, qw, nrow, n_per_row);

    const double unweighted_nmse_drop_pct = 100.0 * (m_up.nmse - m_pat.nmse) / m_up.nmse;
    const double weighted_mse_drop_pct = 100.0 * (m_up.weighted_mse - m_imat.weighted_mse) / m_up.weighted_mse;
    const double imat_vs_unweighted_drop_pct = 100.0 * (m_pat.weighted_mse - m_imat.weighted_mse) / m_pat.weighted_mse;

    /* Hard correctness assertions */
    assert(m_pat.neg_d_share >= 0.40 && m_pat.neg_d_share <= 0.60);
    for (int k = 0; k < 4; ++k) {
        assert(m_pat.level_hist[k] > 0.05);
        assert(m_imat.level_hist[k] > 0.05);
    }
    assert(unweighted_nmse_drop_pct >= 74.0);
    assert(m_pat.sqnr_db >= 9.0);
    assert(weighted_mse_drop_pct >= 75.0);
    assert(m_imat.weighted_mse < m_pat.weighted_mse);

    printf("{\n");
    printf("  \"status\": \"PASSED\",\n");
    printf("  \"target_shape\": \"Gemma-4-26B-A4B ffn_down_exps single expert [%lld, %lld]\",\n", (long long)nrow, (long long)n_per_row);
    printf("  \"num_weights\": %lld,\n", (long long)total);
    printf("  \"num_q2_0_blocks\": %lld,\n", (long long)nb);
    printf("  \"zero_block_unit_test\": \"PASSED\",\n");
    printf("  \"upstream_buggy_q2_0\": {\n");
    printf("    \"nmse\": %.6f,\n", m_up.nmse);
    printf("    \"sqnr_db\": %.4f,\n", m_up.sqnr_db);
    printf("    \"weighted_nmse\": %.6f,\n", m_up.weighted_mse);
    printf("    \"neg_d_share\": %.4f,\n", m_up.neg_d_share);
    printf("    \"zero_share\": %.4f,\n", m_up.zero_share);
    printf("    \"level_hist\": [%.4f, %.4f, %.4f, %.4f],\n", m_up.level_hist[0], m_up.level_hist[1], m_up.level_hist[2], m_up.level_hist[3]);
    printf("    \"encode_ms\": %.3f,\n", t_up_ms);
    printf("    \"throughput_mb_s\": %.2f\n", input_mb / (t_up_ms / 1000.0));
    printf("  },\n");
    printf("  \"patched_signed_als_unweighted\": {\n");
    printf("    \"nmse\": %.6f,\n", m_pat.nmse);
    printf("    \"sqnr_db\": %.4f,\n", m_pat.sqnr_db);
    printf("    \"weighted_nmse\": %.6f,\n", m_pat.weighted_mse);
    printf("    \"neg_d_share\": %.4f,\n", m_pat.neg_d_share);
    printf("    \"zero_share\": %.4f,\n", m_pat.zero_share);
    printf("    \"level_hist\": [%.4f, %.4f, %.4f, %.4f],\n", m_pat.level_hist[0], m_pat.level_hist[1], m_pat.level_hist[2], m_pat.level_hist[3]);
    printf("    \"encode_ms\": %.3f,\n", t_pat_ms);
    printf("    \"throughput_mb_s\": %.2f\n", input_mb / (t_pat_ms / 1000.0));
    printf("  },\n");
    printf("  \"patched_signed_als_imatrix_weighted\": {\n");
    printf("    \"nmse\": %.6f,\n", m_imat.nmse);
    printf("    \"sqnr_db\": %.4f,\n", m_imat.sqnr_db);
    printf("    \"weighted_nmse\": %.6f,\n", m_imat.weighted_mse);
    printf("    \"neg_d_share\": %.4f,\n", m_imat.neg_d_share);
    printf("    \"zero_share\": %.4f,\n", m_imat.zero_share);
    printf("    \"level_hist\": [%.4f, %.4f, %.4f, %.4f],\n", m_imat.level_hist[0], m_imat.level_hist[1], m_imat.level_hist[2], m_imat.level_hist[3]);
    printf("    \"encode_ms\": %.3f,\n", t_imat_ms);
    printf("    \"throughput_mb_s\": %.2f\n", input_mb / (t_imat_ms / 1000.0));
    printf("  },\n");
    printf("  \"improvements\": {\n");
    printf("    \"unweighted_nmse_reduction_pct\": %.2f,\n", unweighted_nmse_drop_pct);
    printf("    \"unweighted_sqnr_gain_db\": %.2f,\n", m_pat.sqnr_db - m_up.sqnr_db);
    printf("    \"imatrix_weighted_nmse_reduction_vs_upstream_pct\": %.2f,\n", weighted_mse_drop_pct);
    printf("    \"imatrix_vs_unweighted_patched_weighted_nmse_drop_pct\": %.2f\n", imat_vs_unweighted_drop_pct);
    printf("  }\n");
    printf("}\n");

    free(weights);
    free(qw);
    free(q_up);
    free(q_pat);
    free(q_imat);
    return 0;
}
