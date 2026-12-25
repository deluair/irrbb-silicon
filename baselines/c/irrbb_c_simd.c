/*
 * Matched NEON-C SIMD baseline for US Banking Sector Basel SRP31 (2026) IRRBB ALM.
 * Compile with: clang -O3 -mcpu=native baselines/c/irrbb_c_simd.c -lm -o build/irrbb_c_simd
 *
 * Uses explicit ARM64 NEON float64x2_t intrinsics (<arm_neon.h>) under #if defined(__aarch64__)
 * with portable scalar fallback, running the exact same algorithm, binary I/O format,
 * exit codes (0..7), aliasing guard, finiteness guard, and timer boundaries as dist/irrbb_arm64.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define MAGIC_IN  0x42525249u /* "IRRB" */
#define MAGIC_OUT 0x4F525249u /* "IRRO" */
#define PARAM_TABLE_END 1152u
#define OUTPUT_BANK_OFFSET 1760u

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t freq;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    return freq;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t cnt;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(cnt));
    return cnt;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t ticks_to_ns_safe(uint64_t ticks, uint64_t freq) {
    uint64_t q = ticks / freq;
    uint64_t r = ticks - q * freq;
    return q * 1000000000ULL + (r * 1000000000ULL) / freq;
}

static inline int is_finite_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline double phi_f64(double x) {
    if (fabs(x) < 1e-7) {
        return 1.0 + x * (-0.5 + x * (1.0 / 6.0 - x / 24.0));
    }
    return (1.0 - exp(-x)) / x;
}

static inline double conv_f64(double r0, double t) {
    double x = r0 * t;
    if (fabs(x) < 1e-5) {
        return (t * t) * (1.0 + x * (-2.0 / 3.0 + x * (0.25 - x / 15.0)));
    }
    double e = exp(-x);
    return 2.0 * (t * t) * (1.0 - (1.0 + x) * e) / (x * x);
}

static inline void basel6_shocks(double t, double r_par, double r_short, double r_long, double out[6]) {
    double s_short = exp(-0.25 * t);
    double s_long = 1.0 - s_short;
    double rs = r_short * s_short;
    double rl = r_long * s_long;
    out[0] = r_par;
    out[1] = -r_par;
    out[2] = -0.65 * rs + 0.90 * rl;
    out[3] = 0.80 * rs - 0.60 * rl;
    out[4] = rs;
    out[5] = -rs;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return 2;
    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0 || st_in.st_size < (off_t)PARAM_TABLE_END) {
        close(in_fd);
        return 2;
    }
    size_t in_size = (size_t)st_in.st_size;
    const uint8_t *in_ptr = (const uint8_t *)mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
    close(in_fd);
    if (in_ptr == MAP_FAILED) return 2;

    uint32_t hdr_u32[8];
    memcpy(hdr_u32, in_ptr, sizeof(hdr_u32));
    uint32_t magic = hdr_u32[0], version = hdr_u32[1], n_banks = hdr_u32[2], n_pad = hdr_u32[3];
    uint32_t n_stress = hdr_u32[4], n_tau = hdr_u32[5], n_beta = hdr_u32[6];
    if (magic != MAGIC_IN || version != 1 || n_banks == 0 || n_banks > 1000000u ||
        n_pad != ((n_banks + 1u) & ~1u) || n_stress != 50u || n_tau != 5u || n_beta != 5u) {
        return 3;
    }
    size_t arr_bytes = (size_t)n_pad * sizeof(double);
    if (in_size != (size_t)PARAM_TABLE_END + 16u * arr_bytes) return 3;

    const double *hdr_f64 = (const double *)(in_ptr + 32);
    for (int i = 0; i < 10; ++i) if (!is_finite_bits(hdr_f64[i])) return 4;
    const double *tbl_f64 = (const double *)(in_ptr + 128);
    for (int i = 0; i < 127; ++i) if (!is_finite_bits(tbl_f64[i])) return 4;
    const double *in_arr = (const double *)(in_ptr + PARAM_TABLE_END);
    for (size_t i = 0; i < 16u * (size_t)n_pad; ++i) if (!is_finite_bits(in_arr[i])) return 4;

    double r_par = hdr_f64[0], r_short = hdr_f64[1], r_long = hdr_f64[2];
    double rate_floor = hdr_f64[3], base_tau = hdr_f64[4], base_beta = hdr_f64[5];
    double thresh = hdr_f64[6], r0_on = hdr_f64[7], r0_btau = hdr_f64[8];
    const double *t_contract = tbl_f64;
    const double *r0_contract = tbl_f64 + 6;
    const double *stress_dshort = tbl_f64 + 12;
    const double *stress_dlong = tbl_f64 + 62;
    const double *tau_grid = tbl_f64 + 112;
    const double *r0_tau_grid = tbl_f64 + 117;
    const double *beta_grid = tbl_f64 + 122;

    if (base_tau < 0.0 || base_beta < 0.0 || base_beta > 1.0 || thresh <= 0.0) return 4;
    for (int k = 0; k < 6; ++k) if (t_contract[k] < 0.0) return 4;
    for (int j = 0; j < 5; ++j) if (tau_grid[j] < 0.0 || beta_grid[j] < 0.0 || beta_grid[j] > 1.0) return 4;
    const double *restrict T1 = in_arr + 14u * (size_t)n_pad;
    const double *restrict ASSET = in_arr + 15u * (size_t)n_pad;
    for (uint32_t i = 0; i < n_banks; ++i) if (T1[i] <= 0.0 || ASSET[i] < 0.0) return 4;

    struct stat st_out;
    if (stat(argv[2], &st_out) == 0) {
        if (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) return 5;
    }

    size_t out_size = (size_t)OUTPUT_BANK_OFFSET + 21u * arr_bytes;
    uint8_t *out_ptr = (uint8_t *)mmap(NULL, out_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_ptr == MAP_FAILED) return 6;
    double *scr = (double *)mmap(NULL, 13u * arr_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scr == MAP_FAILED) return 6;

    const double *restrict A[6], *restrict L[6];
    double *restrict G[6], *restrict deve_c_basel[6];
    for (int k = 0; k < 6; ++k) {
        A[k] = in_arr + (size_t)k * n_pad;
        L[k] = in_arr + (size_t)(6 + k) * n_pad;
        G[k] = scr + (size_t)k * n_pad;
        deve_c_basel[k] = scr + (size_t)(6 + k) * n_pad;
    }
    const double *restrict D_nib = in_arr + 12u * (size_t)n_pad;
    const double *restrict D_ib = in_arr + 13u * (size_t)n_pad;
    double *restrict bank_max_abs = scr + 12u * (size_t)n_pad;

    double *restrict sys_scen_deve = (double *)(out_ptr + 128);
    uint32_t *restrict sys_scen_outliers = (uint32_t *)(out_ptr + 576);
    double *restrict sys_basel_dnii = (double *)(out_ptr + 800);
    double *restrict sweep_deve_sum = (double *)(out_ptr + 848);
    uint32_t *restrict sweep_outlier_cnt = (uint32_t *)(out_ptr + 1048);
    double *restrict sweep_outlier_assets = (double *)(out_ptr + 1152);
    double *restrict sweep_par_up_dnii = (double *)(out_ptr + 1352);
    double *restrict sweep_par_dn_dnii = (double *)(out_ptr + 1552);

    double *out_banks = (double *)(out_ptr + OUTPUT_BANK_OFFSET);
    double *restrict bank_base_eve = out_banks + 0u * (size_t)n_pad;
    double *restrict bank_dur_a = out_banks + 1u * (size_t)n_pad;
    double *restrict bank_dur_l = out_banks + 2u * (size_t)n_pad;
    double *restrict bank_dur_gap = out_banks + 3u * (size_t)n_pad;
    double *restrict bank_conv_a = out_banks + 4u * (size_t)n_pad;
    double *restrict bank_conv_l = out_banks + 5u * (size_t)n_pad;
    double *restrict bank_worst_deve = out_banks + 6u * (size_t)n_pad;
    double *restrict bank_worst_pct_t1 = out_banks + 7u * (size_t)n_pad;
    double *restrict bank_max_abs_pct_t1 = out_banks + 8u * (size_t)n_pad;
    double *restrict bank_deve_basel[6], *restrict bank_dnii_basel[6];
    for (int s = 0; s < 6; ++s) {
        bank_deve_basel[s] = out_banks + (size_t)(9 + s) * n_pad;
        bank_dnii_basel[s] = out_banks + (size_t)(15 + s) * n_pad;
    }

    uint32_t n_even = n_banks & ~1u;
    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    /* Kernel 1 */
    double dur_c[6], conv_c[6];
    for (int k = 0; k < 6; ++k) {
        dur_c[k] = t_contract[k] * phi_f64(r0_contract[k] * t_contract[k]);
        conv_c[k] = conv_f64(r0_contract[k], t_contract[k]);
    }
    double e0_btau = exp(-r0_btau * base_tau);
    double dur_btau = base_tau * phi_f64(r0_btau * base_tau);
    double conv_btau = conv_f64(r0_btau, base_tau);

    double dp_contract[56][6], dp_nib_base[56], dp_ib_base[56];
    double dr_eff_b0[6], dr_eff_b1[6], dr_eff_bon[6];
    double b6[6];

    for (int k = 0; k < 6; ++k) {
        double tk = t_contract[k], r0k = r0_contract[k];
        basel6_shocks(tk, r_par, r_short, r_long, b6);
        for (int s = 0; s < 6; ++s) {
            double rs = r0k + b6[s];
            if (rs < rate_floor) rs = rate_floor;
            double dre = rs - r0k;
            if (k == 0) dr_eff_b0[s] = dre;
            if (k == 1) dr_eff_b1[s] = dre;
            dp_contract[s][k] = -dre * tk * phi_f64(rs * tk);
        }
        double ss = exp(-0.25 * tk), sl = 1.0 - ss;
        for (int m = 0; m < 50; ++m) {
            double rs = r0k + stress_dshort[m] * ss + stress_dlong[m] * sl;
            if (rs < rate_floor) rs = rate_floor;
            dp_contract[6 + m][k] = -(rs - r0k) * tk * phi_f64(rs * tk);
        }
    }
    basel6_shocks(base_tau, r_par, r_short, r_long, b6);
    for (int s = 0; s < 6; ++s) {
        double rs = r0_btau + b6[s];
        if (rs < rate_floor) rs = rate_floor;
        dp_nib_base[s] = e0_btau - exp(-rs * base_tau);
        dp_ib_base[s] = (1.0 - base_beta) * (rs - r0_btau) * base_tau * phi_f64(rs * base_tau);
    }
    {
        double ss = exp(-0.25 * base_tau), sl = 1.0 - ss;
        for (int m = 0; m < 50; ++m) {
            double rs = r0_btau + stress_dshort[m] * ss + stress_dlong[m] * sl;
            if (rs < rate_floor) rs = rate_floor;
            dp_nib_base[6 + m] = e0_btau - exp(-rs * base_tau);
            dp_ib_base[6 + m] = (1.0 - base_beta) * (rs - r0_btau) * base_tau * phi_f64(rs * base_tau);
        }
    }
    basel6_shocks(0.0, r_par, r_short, r_long, b6);
    for (int s = 0; s < 6; ++s) {
        double rs = r0_on + b6[s];
        if (rs < rate_floor) rs = rate_floor;
        dr_eff_bon[s] = rs - r0_on;
    }

    /* Kernel 2A: NEON G = A - L */
    for (int k = 0; k < 6; ++k) {
        const double *restrict ak = A[k], *restrict lk = L[k];
        double *restrict gk = G[k];
#if defined(__aarch64__)
        for (uint32_t i = 0; i < n_pad; i += 2) {
            vst1q_f64(gk + i, vsubq_f64(vld1q_f64(ak + i), vld1q_f64(lk + i)));
        }
#else
        for (uint32_t i = 0; i < n_pad; ++i) gk[i] = ak[i] - lk[i];
#endif
    }

    /* Kernel 2B: Baseline EVE, Duration, Convexity */
    double nib_dur_w = e0_btau * base_tau;
    double nib_conv_w = e0_btau * base_tau * base_tau;
    double ib_dur_w = (1.0 - base_beta) * dur_btau;
    double ib_conv_w = (1.0 - base_beta) * conv_btau;
#if defined(__aarch64__)
    float64x2_t vd_c[6], vc_c[6];
    for (int k = 0; k < 6; ++k) {
        vd_c[k] = vdupq_n_f64(dur_c[k]);
        vc_c[k] = vdupq_n_f64(conv_c[k]);
    }
    float64x2_t ve0 = vdupq_n_f64(e0_btau), vnd = vdupq_n_f64(nib_dur_w), vnc = vdupq_n_f64(nib_conv_w);
    float64x2_t vid = vdupq_n_f64(ib_dur_w), vic = vdupq_n_f64(ib_conv_w);
    float64x2_t vone = vdupq_n_f64(1.0), vzero = vdupq_n_f64(0.0), vmaxd = vdupq_n_f64(1e308);
    for (uint32_t i = 0; i < n_pad; i += 2) {
        float64x2_t pva = vzero, nda = vzero, nca = vzero, pvl = vzero, ndl = vzero, ncl = vzero;
        for (int k = 0; k < 6; ++k) {
            float64x2_t av = vld1q_f64(A[k] + i), lv = vld1q_f64(L[k] + i);
            pva = vaddq_f64(pva, av);
            nda = vfmaq_f64(nda, av, vd_c[k]);
            nca = vfmaq_f64(nca, av, vc_c[k]);
            pvl = vaddq_f64(pvl, lv);
            ndl = vfmaq_f64(ndl, lv, vd_c[k]);
            ncl = vfmaq_f64(ncl, lv, vc_c[k]);
        }
        float64x2_t dn = vld1q_f64(D_nib + i), di = vld1q_f64(D_ib + i);
        pvl = vaddq_f64(vfmaq_f64(pvl, dn, ve0), di);
        ndl = vfmaq_f64(vfmaq_f64(ndl, dn, vnd), di, vid);
        ncl = vfmaq_f64(vfmaq_f64(ncl, dn, vnc), di, vic);

        vst1q_f64(bank_base_eve + i, vsubq_f64(pva, pvl));
        uint64x2_t ma = vcgtq_f64(pva, vzero);
        uint64x2_t ml = vcgtq_f64(pvl, vzero);
        float64x2_t spva = vbslq_f64(ma, pva, vone);
        float64x2_t spvl = vbslq_f64(ml, pvl, vone);
        float64x2_t da = vbslq_f64(ma, vdivq_f64(nda, spva), vzero);
        float64x2_t dl = vbslq_f64(ml, vdivq_f64(ndl, spvl), vzero);
        vst1q_f64(bank_dur_a + i, da);
        vst1q_f64(bank_dur_l + i, dl);
        vst1q_f64(bank_dur_gap + i, vbslq_f64(ma, vfmsq_f64(da, vdivq_f64(pvl, spva), dl), vzero));
        vst1q_f64(bank_conv_a + i, vbslq_f64(ma, vdivq_f64(nca, spva), vzero));
        vst1q_f64(bank_conv_l + i, vbslq_f64(ml, vdivq_f64(ncl, spvl), vzero));
        vst1q_f64(bank_worst_deve + i, vmaxd);
        vst1q_f64(bank_max_abs + i, vzero);
    }
#else
    for (uint32_t i = 0; i < n_pad; ++i) {
        double pva = 0.0, nda = 0.0, nca = 0.0, pvl = 0.0, ndl = 0.0, ncl = 0.0;
        for (int k = 0; k < 6; ++k) {
            pva += A[k][i]; nda += A[k][i] * dur_c[k]; nca += A[k][i] * conv_c[k];
            pvl += L[k][i]; ndl += L[k][i] * dur_c[k]; ncl += L[k][i] * conv_c[k];
        }
        pvl += D_nib[i] * e0_btau + D_ib[i];
        ndl += D_nib[i] * nib_dur_w + D_ib[i] * ib_dur_w;
        ncl += D_nib[i] * nib_conv_w + D_ib[i] * ib_conv_w;
        bank_base_eve[i] = pva - pvl;
        bank_dur_a[i] = (pva > 0.0) ? (nda / pva) : 0.0;
        bank_dur_l[i] = (pvl > 0.0) ? (ndl / pvl) : 0.0;
        bank_dur_gap[i] = (pva > 0.0) ? (bank_dur_a[i] - (pvl / pva) * bank_dur_l[i]) : 0.0;
        bank_conv_a[i] = (pva > 0.0) ? (nca / pva) : 0.0;
        bank_conv_l[i] = (pvl > 0.0) ? (ncl / pvl) : 0.0;
        bank_worst_deve[i] = 1e308;
        bank_max_abs[i] = 0.0;
    }
#endif

    /* Kernel 2C: All 56 Scenarios */
    double neg_thresh = -thresh;
#if defined(__aarch64__)
    float64x2_t vnth = vdupq_n_f64(neg_thresh);
    for (int s = 0; s < 56; ++s) {
        float64x2_t vc0 = vdupq_n_f64(dp_contract[s][0]), vc1 = vdupq_n_f64(dp_contract[s][1]);
        float64x2_t vc2 = vdupq_n_f64(dp_contract[s][2]), vc3 = vdupq_n_f64(dp_contract[s][3]);
        float64x2_t vc4 = vdupq_n_f64(dp_contract[s][4]), vc5 = vdupq_n_f64(dp_contract[s][5]);
        float64x2_t vcn = vdupq_n_f64(dp_nib_base[s]), vci = vdupq_n_f64(dp_ib_base[s]);
        float64x2_t vsum = vzero;
        uint64x2_t vocnt = vdupq_n_u64(0), vocnt2 = vdupq_n_u64(0);
        int64_t ocnt = 0;

        if (s < 6) {
            double *restrict dcb = deve_c_basel[s], *restrict bdb = bank_deve_basel[s];
            for (uint32_t i = 0; i < n_even; i += 2) {
                float64x2_t dc = vmulq_f64(vld1q_f64(G[0] + i), vc0);
                dc = vfmaq_f64(dc, vld1q_f64(G[1] + i), vc1);
                dc = vfmaq_f64(dc, vld1q_f64(G[2] + i), vc2);
                dc = vfmaq_f64(dc, vld1q_f64(G[3] + i), vc3);
                dc = vfmaq_f64(dc, vld1q_f64(G[4] + i), vc4);
                dc = vfmaq_f64(dc, vld1q_f64(G[5] + i), vc5);
                vst1q_f64(dcb + i, dc);
                float64x2_t dv = vfmaq_f64(vfmaq_f64(dc, vld1q_f64(D_nib + i), vcn), vld1q_f64(D_ib + i), vci);
                vst1q_f64(bdb + i, dv);
                vst1q_f64(bank_worst_deve + i, vminq_f64(vld1q_f64(bank_worst_deve + i), dv));
                vst1q_f64(bank_max_abs + i, vmaxq_f64(vld1q_f64(bank_max_abs + i), vabsq_f64(dv)));
                vsum = vaddq_f64(vsum, dv);
                uint64x2_t om = vcgtq_f64(vmulq_f64(vld1q_f64(T1 + i), vnth), dv);
                vocnt = vsubq_u64(vocnt, om);
            }
            ocnt = (int64_t)(vgetq_lane_u64(vocnt, 0) + vgetq_lane_u64(vocnt, 1));
            double ssum = vaddvq_f64(vsum);
            if (n_banks & 1u) {
                uint32_t i = n_even;
                double dc = G[0][i] * dp_contract[s][0] + G[1][i] * dp_contract[s][1] +
                            G[2][i] * dp_contract[s][2] + G[3][i] * dp_contract[s][3] +
                            G[4][i] * dp_contract[s][4] + G[5][i] * dp_contract[s][5];
                dcb[i] = dc;
                double dv = dc + D_nib[i] * dp_nib_base[s] + D_ib[i] * dp_ib_base[s];
                bdb[i] = dv;
                if (dv < bank_worst_deve[i]) bank_worst_deve[i] = dv;
                double av = fabs(dv);
                if (av > bank_max_abs[i]) bank_max_abs[i] = av;
                ssum += dv;
                if (dv < neg_thresh * T1[i]) ocnt++;
                dcb[i + 1] = 0.0; bdb[i + 1] = 0.0;
            }
            sys_scen_deve[s] = ssum;
            sys_scen_outliers[s] = (uint32_t)ocnt;
        } else {
            float64x2_t vsum2 = vzero;
            uint32_t i = 0;
            for (; i + 4 <= n_even; i += 4) {
                float64x2_t d0 = vmulq_f64(vld1q_f64(G[0] + i), vc0);
                float64x2_t d1 = vmulq_f64(vld1q_f64(G[0] + i + 2), vc0);
                d0 = vfmaq_f64(d0, vld1q_f64(G[1] + i), vc1);
                d1 = vfmaq_f64(d1, vld1q_f64(G[1] + i + 2), vc1);
                d0 = vfmaq_f64(d0, vld1q_f64(G[2] + i), vc2);
                d1 = vfmaq_f64(d1, vld1q_f64(G[2] + i + 2), vc2);
                d0 = vfmaq_f64(d0, vld1q_f64(G[3] + i), vc3);
                d1 = vfmaq_f64(d1, vld1q_f64(G[3] + i + 2), vc3);
                d0 = vfmaq_f64(d0, vld1q_f64(G[4] + i), vc4);
                d1 = vfmaq_f64(d1, vld1q_f64(G[4] + i + 2), vc4);
                d0 = vfmaq_f64(d0, vld1q_f64(G[5] + i), vc5);
                d1 = vfmaq_f64(d1, vld1q_f64(G[5] + i + 2), vc5);
                d0 = vfmaq_f64(vfmaq_f64(d0, vld1q_f64(D_nib + i), vcn), vld1q_f64(D_ib + i), vci);
                d1 = vfmaq_f64(vfmaq_f64(d1, vld1q_f64(D_nib + i + 2), vcn), vld1q_f64(D_ib + i + 2), vci);
                vsum = vaddq_f64(vsum, d0);
                vsum2 = vaddq_f64(vsum2, d1);
                uint64x2_t m0 = vcgtq_f64(vmulq_f64(vld1q_f64(T1 + i), vnth), d0);
                uint64x2_t m1 = vcgtq_f64(vmulq_f64(vld1q_f64(T1 + i + 2), vnth), d1);
                vocnt = vsubq_u64(vocnt, m0);
                vocnt2 = vsubq_u64(vocnt2, m1);
            }
            vocnt = vaddq_u64(vocnt, vocnt2);
            ocnt = (int64_t)(vgetq_lane_u64(vocnt, 0) + vgetq_lane_u64(vocnt, 1));
            vsum = vaddq_f64(vsum, vsum2);
            double ssum = vaddvq_f64(vsum);
            for (; i < n_banks; ++i) {
                double dv = G[0][i] * dp_contract[s][0] + G[1][i] * dp_contract[s][1] +
                            G[2][i] * dp_contract[s][2] + G[3][i] * dp_contract[s][3] +
                            G[4][i] * dp_contract[s][4] + G[5][i] * dp_contract[s][5] +
                            D_nib[i] * dp_nib_base[s] + D_ib[i] * dp_ib_base[s];
                ssum += dv;
                if (dv < neg_thresh * T1[i]) ocnt++;
            }
            sys_scen_deve[s] = ssum;
            sys_scen_outliers[s] = (uint32_t)ocnt;
        }
    }
#else
    for (int s = 0; s < 56; ++s) {
        double ssum = 0.0; uint32_t ocnt = 0;
        for (uint32_t i = 0; i < n_pad; ++i) {
            double dc = G[0][i] * dp_contract[s][0] + G[1][i] * dp_contract[s][1] +
                        G[2][i] * dp_contract[s][2] + G[3][i] * dp_contract[s][3] +
                        G[4][i] * dp_contract[s][4] + G[5][i] * dp_contract[s][5];
            double dv = dc + D_nib[i] * dp_nib_base[s] + D_ib[i] * dp_ib_base[s];
            if (s < 6) {
                deve_c_basel[s][i] = dc; bank_deve_basel[s][i] = dv;
                if (dv < bank_worst_deve[i]) bank_worst_deve[i] = dv;
                if (fabs(dv) > bank_max_abs[i]) bank_max_abs[i] = fabs(dv);
            }
            if (i < n_banks) { ssum += dv; if (dv < neg_thresh * T1[i]) ocnt++; }
        }
        sys_scen_deve[s] = ssum; sys_scen_outliers[s] = ocnt;
    }
#endif

    /* Kernel 2D: 6 Basel 12m NII + Ratios + Totals */
    for (int s = 0; s < 6; ++s) {
        double w0 = 0.875 * dr_eff_b0[s], w1 = 0.375 * dr_eff_b1[s], wb = -base_beta * dr_eff_bon[s];
#if defined(__aarch64__)
        float64x2_t vw0 = vdupq_n_f64(w0), vw1 = vdupq_n_f64(w1), vwb = vdupq_n_f64(wb), vs = vzero;
        double *restrict dst = bank_dnii_basel[s];
        for (uint32_t i = 0; i < n_even; i += 2) {
            float64x2_t v = vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(G[0] + i), vw0),
                                                vld1q_f64(G[1] + i), vw1),
                                      vld1q_f64(D_ib + i), vwb);
            vst1q_f64(dst + i, v);
            vs = vaddq_f64(vs, v);
        }
        double ssum = vaddvq_f64(vs);
        if (n_banks & 1u) {
            uint32_t i = n_even;
            double v = w0 * G[0][i] + w1 * G[1][i] + wb * D_ib[i];
            dst[i] = v; dst[i + 1] = 0.0; ssum += v;
        }
        sys_basel_dnii[s] = ssum;
#else
        double ssum = 0.0;
        for (uint32_t i = 0; i < n_pad; ++i) {
            double v = w0 * G[0][i] + w1 * G[1][i] + wb * D_ib[i];
            bank_dnii_basel[s][i] = v;
            if (i < n_banks) ssum += v;
        }
        sys_basel_dnii[s] = ssum;
#endif
    }

    double sys_assets = 0.0, sys_t1 = 0.0, sys_beve = 0.0, sys_wdeve = 0.0, sys_oassets = 0.0;
    double g0_sum = 0.0, g1_sum = 0.0, dib_sum = 0.0;
    uint32_t out_adv = 0, out_abs = 0;
#if defined(__aarch64__)
    {
        float64x2_t vth = vdupq_n_f64(thresh);
        float64x2_t va = vzero, vt = vzero, vb = vzero, vw = vzero, voa = vzero;
        float64x2_t vg0 = vzero, vg1 = vzero, vdib = vzero;
        uint64x2_t voa_cnt = vdupq_n_u64(0), voab_cnt = vdupq_n_u64(0);
        for (uint32_t i = 0; i < n_even; i += 2) {
            float64x2_t t1v = vld1q_f64(T1 + i), assv = vld1q_f64(ASSET + i);
            float64x2_t bv = vld1q_f64(bank_base_eve + i), wv = vld1q_f64(bank_worst_deve + i);
            float64x2_t mv = vld1q_f64(bank_max_abs + i);
            vst1q_f64(bank_worst_pct_t1 + i, vdivq_f64(wv, t1v));
            vst1q_f64(bank_max_abs_pct_t1 + i, vdivq_f64(mv, t1v));
            va = vaddq_f64(va, assv); vt = vaddq_f64(vt, t1v);
            vb = vaddq_f64(vb, bv); vw = vaddq_f64(vw, wv);
            vg0 = vaddq_f64(vg0, vld1q_f64(G[0] + i));
            vg1 = vaddq_f64(vg1, vld1q_f64(G[1] + i));
            vdib = vaddq_f64(vdib, vld1q_f64(D_ib + i));
            uint64x2_t madv = vcgtq_f64(vmulq_f64(t1v, vnth), wv);
            voa = vaddq_f64(voa, vbslq_f64(madv, assv, vzero));
            voa_cnt = vsubq_u64(voa_cnt, madv);
            uint64x2_t mabs = vcgtq_f64(mv, vmulq_f64(t1v, vth));
            voab_cnt = vsubq_u64(voab_cnt, mabs);
        }
        sys_assets = vaddvq_f64(va); sys_t1 = vaddvq_f64(vt); sys_beve = vaddvq_f64(vb);
        sys_wdeve = vaddvq_f64(vw); sys_oassets = vaddvq_f64(voa);
        g0_sum = vaddvq_f64(vg0); g1_sum = vaddvq_f64(vg1); dib_sum = vaddvq_f64(vdib);
        out_adv = (uint32_t)(vgetq_lane_u64(voa_cnt, 0) + vgetq_lane_u64(voa_cnt, 1));
        out_abs = (uint32_t)(vgetq_lane_u64(voab_cnt, 0) + vgetq_lane_u64(voab_cnt, 1));
        if (n_banks & 1u) {
            uint32_t i = n_even;
            bank_worst_pct_t1[i] = bank_worst_deve[i] / T1[i];
            bank_max_abs_pct_t1[i] = bank_max_abs[i] / T1[i];
            bank_worst_pct_t1[i + 1] = 0.0; bank_max_abs_pct_t1[i + 1] = 0.0;
            sys_assets += ASSET[i]; sys_t1 += T1[i]; sys_beve += bank_base_eve[i];
            sys_wdeve += bank_worst_deve[i]; g0_sum += G[0][i]; g1_sum += G[1][i]; dib_sum += D_ib[i];
            if (bank_worst_deve[i] < neg_thresh * T1[i]) { out_adv++; sys_oassets += ASSET[i]; }
            if (bank_max_abs[i] > thresh * T1[i]) out_abs++;
        }
    }
#else
    for (uint32_t i = 0; i < n_pad; ++i) {
        bank_worst_pct_t1[i] = bank_worst_deve[i] / T1[i];
        bank_max_abs_pct_t1[i] = bank_max_abs[i] / T1[i];
        if (i < n_banks) {
            sys_assets += ASSET[i]; sys_t1 += T1[i]; sys_beve += bank_base_eve[i];
            sys_wdeve += bank_worst_deve[i]; g0_sum += G[0][i]; g1_sum += G[1][i]; dib_sum += D_ib[i];
            if (bank_worst_deve[i] < neg_thresh * T1[i]) { out_adv++; sys_oassets += ASSET[i]; }
            if (bank_max_abs[i] > thresh * T1[i]) out_abs++;
        }
    }
#endif

    /* Kernel 3: 5x5 Behavioral Sweep */
    for (int ti = 0; ti < 5; ++ti) {
        double tau = tau_grid[ti], r0t = r0_tau_grid[ti];
        double e0t = exp(-r0t * tau);
        basel6_shocks(tau, r_par, r_short, r_long, b6);
        double dp_nib_t[6], dp_par_t[6];
        for (int s = 0; s < 6; ++s) {
            double rs = r0t + b6[s];
            if (rs < rate_floor) rs = rate_floor;
            dp_nib_t[s] = e0t - exp(-rs * tau);
            dp_par_t[s] = (rs - r0t) * tau * phi_f64(rs * tau);
        }
        for (int bi = 0; bi < 5; ++bi) {
            double beta = beta_grid[bi];
            double dp_ib_t[6];
            for (int s = 0; s < 6; ++s) dp_ib_t[s] = (1.0 - beta) * dp_par_t[s];
#if defined(__aarch64__)
            float64x2_t vn[6], vi[6];
            for (int s = 0; s < 6; ++s) {
                vn[s] = vdupq_n_f64(dp_nib_t[s]);
                vi[s] = vdupq_n_f64(dp_ib_t[s]);
            }
            float64x2_t vdsum = vzero, vdsum2 = vzero, voass = vzero, voass2 = vzero;
            uint64x2_t vocnt = vdupq_n_u64(0), vocnt2 = vdupq_n_u64(0);
            uint32_t i = 0;
            for (; i + 4 <= n_even; i += 4) {
                float64x2_t dn0 = vld1q_f64(D_nib + i), dn1 = vld1q_f64(D_nib + i + 2);
                float64x2_t di0 = vld1q_f64(D_ib + i), di1 = vld1q_f64(D_ib + i + 2);
                float64x2_t w0 = vfmaq_f64(vfmaq_f64(vld1q_f64(deve_c_basel[0] + i), dn0, vn[0]), di0, vi[0]);
                float64x2_t w1 = vfmaq_f64(vfmaq_f64(vld1q_f64(deve_c_basel[0] + i + 2), dn1, vn[0]), di1, vi[0]);
                for (int s = 1; s < 6; ++s) {
                    float64x2_t v0 = vfmaq_f64(vfmaq_f64(vld1q_f64(deve_c_basel[s] + i), dn0, vn[s]), di0, vi[s]);
                    float64x2_t v1 = vfmaq_f64(vfmaq_f64(vld1q_f64(deve_c_basel[s] + i + 2), dn1, vn[s]), di1, vi[s]);
                    w0 = vminq_f64(w0, v0);
                    w1 = vminq_f64(w1, v1);
                }
                vdsum = vaddq_f64(vdsum, w0);
                vdsum2 = vaddq_f64(vdsum2, w1);
                uint64x2_t om0 = vcgtq_f64(vmulq_f64(vld1q_f64(T1 + i), vnth), w0);
                uint64x2_t om1 = vcgtq_f64(vmulq_f64(vld1q_f64(T1 + i + 2), vnth), w1);
                voass = vaddq_f64(voass, vbslq_f64(om0, vld1q_f64(ASSET + i), vzero));
                voass2 = vaddq_f64(voass2, vbslq_f64(om1, vld1q_f64(ASSET + i + 2), vzero));
                vocnt = vsubq_u64(vocnt, om0);
                vocnt2 = vsubq_u64(vocnt2, om1);
            }
            for (; i < n_even; i += 2) {
                float64x2_t dn = vld1q_f64(D_nib + i), di = vld1q_f64(D_ib + i);
                float64x2_t w = vfmaq_f64(vfmaq_f64(vld1q_f64(deve_c_basel[0] + i), dn, vn[0]), di, vi[0]);
                for (int s = 1; s < 6; ++s) {
                    float64x2_t v = vfmaq_f64(vfmaq_f64(vld1q_f64(deve_c_basel[s] + i), dn, vn[s]), di, vi[s]);
                    w = vminq_f64(w, v);
                }
                vdsum = vaddq_f64(vdsum, w);
                uint64x2_t om = vcgtq_f64(vmulq_f64(vld1q_f64(T1 + i), vnth), w);
                voass = vaddq_f64(voass, vbslq_f64(om, vld1q_f64(ASSET + i), vzero));
                vocnt = vsubq_u64(vocnt, om);
            }
            vdsum = vaddq_f64(vdsum, vdsum2);
            voass = vaddq_f64(voass, voass2);
            vocnt = vaddq_u64(vocnt, vocnt2);
            int64_t ocnt = (int64_t)(vgetq_lane_u64(vocnt, 0) + vgetq_lane_u64(vocnt, 1));
            double dsum = vaddvq_f64(vdsum), oass = vaddvq_f64(voass);
            if (n_banks & 1u) {
                uint32_t i = n_even;
                double w = deve_c_basel[0][i] + D_nib[i] * dp_nib_t[0] + D_ib[i] * dp_ib_t[0];
                for (int s = 1; s < 6; ++s) {
                    double v = deve_c_basel[s][i] + D_nib[i] * dp_nib_t[s] + D_ib[i] * dp_ib_t[s];
                    if (v < w) w = v;
                }
                dsum += w;
                if (w < neg_thresh * T1[i]) { ocnt++; oass += ASSET[i]; }
            }
#else
            double dsum = 0.0, oass = 0.0; uint32_t ocnt = 0;
            for (uint32_t i = 0; i < n_banks; ++i) {
                double w = deve_c_basel[0][i] + D_nib[i] * dp_nib_t[0] + D_ib[i] * dp_ib_t[0];
                for (int s = 1; s < 6; ++s) {
                    double v = deve_c_basel[s][i] + D_nib[i] * dp_nib_t[s] + D_ib[i] * dp_ib_t[s];
                    if (v < w) w = v;
                }
                dsum += w;
                if (w < neg_thresh * T1[i]) { ocnt++; oass += ASSET[i]; }
            }
#endif
            int idx = ti * 5 + bi;
            sweep_deve_sum[idx] = dsum;
            sweep_outlier_cnt[idx] = (uint32_t)ocnt;
            sweep_outlier_assets[idx] = oass;
            sweep_par_up_dnii[idx] = 0.875 * g0_sum * dr_eff_b0[0] + 0.375 * g1_sum * dr_eff_b1[0] - beta * dib_sum * dr_eff_bon[0];
            sweep_par_dn_dnii[idx] = 0.875 * g0_sum * dr_eff_b0[1] + 0.375 * g1_sum * dr_eff_b1[1] - beta * dib_sum * dr_eff_bon[1];
        }
    }

    uint64_t t1 = read_cntvct();
    uint64_t ticks = t1 - t0;

    uint32_t out_u32[10] = {MAGIC_OUT, 1u, n_banks, n_pad, 56u, 5u, 5u, out_adv, out_abs, 0u};
    memcpy(out_ptr, out_u32, sizeof(out_u32));
    uint64_t out_u64[2] = {freq, ticks};
    memcpy(out_ptr + 40, out_u64, sizeof(out_u64));
    double out_f64[7] = {
        sys_assets, sys_t1, sys_beve, sys_wdeve, sys_oassets, sys_basel_dnii[0], sys_basel_dnii[1]
    };
    memcpy(out_ptr + 56, out_f64, sizeof(out_f64));

    int out_fd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) return 7;
    size_t written = 0;
    while (written < out_size) {
        ssize_t n = write(out_fd, out_ptr + written, out_size - written);
        if (n <= 0) { close(out_fd); return 7; }
        written += (size_t)n;
    }
    if (close(out_fd) != 0) return 7;

    uint64_t ns = ticks_to_ns_safe(ticks, freq);
    printf("CNTFRQ_HZ=%llu\nCOMPUTE_TICKS=%llu\nCOMPUTE_NS=%llu\nN_BANKS=%u\nOUTLIER_ADVERSE=%u\nOUTLIER_ABS=%u\n",
           (unsigned long long)freq, (unsigned long long)ticks, (unsigned long long)ns,
           n_banks, out_adv, out_abs);
    return 0;
}
