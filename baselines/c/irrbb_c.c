/*
 * Matched Scalar-C baseline for US Banking Sector Basel SRP31 (2026) IRRBB ALM.
 * Compile with: clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize baselines/c/irrbb_c.c -lm -o build/irrbb_c_scalar
 *
 * Runs the exact same algorithm, binary I/O format, exit codes (0..7), aliasing guard,
 * finiteness guard, and timer boundaries as dist/irrbb_arm64.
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
    if (argc != 3) {
        return 1;
    }

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) {
        return 2;
    }
    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0 || st_in.st_size < (off_t)PARAM_TABLE_END) {
        close(in_fd);
        return 2;
    }
    size_t in_size = (size_t)st_in.st_size;
    const uint8_t *in_ptr = (const uint8_t *)mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
    close(in_fd);
    if (in_ptr == MAP_FAILED) {
        return 2;
    }

    /* Header validation (exit 3) */
    uint32_t hdr_u32[8];
    memcpy(hdr_u32, in_ptr, sizeof(hdr_u32));
    uint32_t magic = hdr_u32[0], version = hdr_u32[1], n_banks = hdr_u32[2], n_pad = hdr_u32[3];
    uint32_t n_stress = hdr_u32[4], n_tau = hdr_u32[5], n_beta = hdr_u32[6];
    if (magic != MAGIC_IN || version != 1 || n_banks == 0 || n_banks > 1000000u ||
        n_pad != ((n_banks + 1u) & ~1u) || n_stress != 50u || n_tau != 5u || n_beta != 5u) {
        return 3;
    }
    size_t arr_bytes = (size_t)n_pad * sizeof(double);
    size_t expected_in = (size_t)PARAM_TABLE_END + 16u * arr_bytes;
    if (in_size != expected_in) {
        return 3;
    }

    /* Strict finiteness & domain validation (exit 4) */
    const double *hdr_f64 = (const double *)(in_ptr + 32);
    for (int i = 0; i < 10; ++i) {
        if (!is_finite_bits(hdr_f64[i])) return 4;
    }
    const double *tbl_f64 = (const double *)(in_ptr + 128);
    for (int i = 0; i < 127; ++i) {
        if (!is_finite_bits(tbl_f64[i])) return 4;
    }
    const double *in_arr = (const double *)(in_ptr + PARAM_TABLE_END);
    size_t total_arr_elems = 16u * (size_t)n_pad;
    for (size_t i = 0; i < total_arr_elems; ++i) {
        if (!is_finite_bits(in_arr[i])) return 4;
    }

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
    for (int k = 0; k < 6; ++k) {
        if (t_contract[k] < 0.0) return 4;
    }
    for (int j = 0; j < 5; ++j) {
        if (tau_grid[j] < 0.0 || beta_grid[j] < 0.0 || beta_grid[j] > 1.0) return 4;
    }
    const double *restrict T1 = in_arr + 14u * (size_t)n_pad;
    const double *restrict ASSET = in_arr + 15u * (size_t)n_pad;
    for (uint32_t i = 0; i < n_banks; ++i) {
        if (T1[i] <= 0.0 || ASSET[i] < 0.0) return 4;
    }

    /* (st_dev, st_ino) input == output aliasing guard before O_TRUNC (exit 5) */
    struct stat st_out;
    if (stat(argv[2], &st_out) == 0) {
        if (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) {
            return 5;
        }
    }

    /* Allocate output & scratch buffers (exit 6 on OOM) */
    size_t out_size = (size_t)OUTPUT_BANK_OFFSET + 21u * arr_bytes;
    uint8_t *out_ptr = (uint8_t *)mmap(NULL, out_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_ptr == MAP_FAILED) return 6;

    size_t scr_size = 13u * arr_bytes;
    double *scr = (double *)mmap(NULL, scr_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scr == MAP_FAILED) return 6;

    const double *restrict A[6], *restrict L[6];
    for (int k = 0; k < 6; ++k) {
        A[k] = in_arr + (size_t)k * n_pad;
        L[k] = in_arr + (size_t)(6 + k) * n_pad;
    }
    const double *restrict D_nib = in_arr + 12u * (size_t)n_pad;
    const double *restrict D_ib = in_arr + 13u * (size_t)n_pad;

    double *restrict G[6], *restrict deve_c_basel[6];
    for (int k = 0; k < 6; ++k) {
        G[k] = scr + (size_t)k * n_pad;
        deve_c_basel[k] = scr + (size_t)(6 + k) * n_pad;
    }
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

    /* ================= START TIMED COMPUTE ================= */
    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    /* Kernel 1: Curve & price deltas */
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
            double dre = rs - r0k;
            dp_contract[6 + m][k] = -dre * tk * phi_f64(rs * tk);
        }
    }

    basel6_shocks(base_tau, r_par, r_short, r_long, b6);
    for (int s = 0; s < 6; ++s) {
        double rs = r0_btau + b6[s];
        if (rs < rate_floor) rs = rate_floor;
        double dre = rs - r0_btau;
        dp_nib_base[s] = e0_btau - exp(-rs * base_tau);
        dp_ib_base[s] = (1.0 - base_beta) * dre * base_tau * phi_f64(rs * base_tau);
    }
    {
        double ss = exp(-0.25 * base_tau), sl = 1.0 - ss;
        for (int m = 0; m < 50; ++m) {
            double rs = r0_btau + stress_dshort[m] * ss + stress_dlong[m] * sl;
            if (rs < rate_floor) rs = rate_floor;
            double dre = rs - r0_btau;
            dp_nib_base[6 + m] = e0_btau - exp(-rs * base_tau);
            dp_ib_base[6 + m] = (1.0 - base_beta) * dre * base_tau * phi_f64(rs * base_tau);
        }
    }
    basel6_shocks(0.0, r_par, r_short, r_long, b6);
    for (int s = 0; s < 6; ++s) {
        double rs = r0_on + b6[s];
        if (rs < rate_floor) rs = rate_floor;
        dr_eff_bon[s] = rs - r0_on;
    }

    /* Kernel 2A: Contractual gap G = A - L */
    for (int k = 0; k < 6; ++k) {
        for (uint32_t i = 0; i < n_pad; ++i) {
            G[k][i] = A[k][i] - L[k][i];
        }
    }

    /* Kernel 2B: Baseline EVE, Duration, Duration Gap, Convexity */
    double nib_dur_w = e0_btau * base_tau;
    double nib_conv_w = e0_btau * base_tau * base_tau;
    double ib_dur_w = (1.0 - base_beta) * dur_btau;
    double ib_conv_w = (1.0 - base_beta) * conv_btau;
    for (uint32_t i = 0; i < n_pad; ++i) {
        double pva = 0.0, nda = 0.0, nca = 0.0, pvl = 0.0, ndl = 0.0, ncl = 0.0;
        for (int k = 0; k < 6; ++k) {
            double av = A[k][i], lv = L[k][i];
            pva += av;
            nda += av * dur_c[k];
            nca += av * conv_c[k];
            pvl += lv;
            ndl += lv * dur_c[k];
            ncl += lv * conv_c[k];
        }
        double dn = D_nib[i], di = D_ib[i];
        pvl += dn * e0_btau + di;
        ndl += dn * nib_dur_w + di * ib_dur_w;
        ncl += dn * nib_conv_w + di * ib_conv_w;

        bank_base_eve[i] = pva - pvl;
        double da = (pva > 0.0) ? (nda / pva) : 0.0;
        double dl = (pvl > 0.0) ? (ndl / pvl) : 0.0;
        bank_dur_a[i] = da;
        bank_dur_l[i] = dl;
        bank_dur_gap[i] = (pva > 0.0) ? (da - (pvl / pva) * dl) : 0.0;
        bank_conv_a[i] = (pva > 0.0) ? (nca / pva) : 0.0;
        bank_conv_l[i] = (pvl > 0.0) ? (ncl / pvl) : 0.0;
        bank_worst_deve[i] = 1e308;
        bank_max_abs[i] = 0.0;
    }

    /* Kernel 2C: 56 Scenarios (6 Basel + 50 Stress) */
    double neg_thresh = -thresh;
    for (int s = 0; s < 56; ++s) {
        double c0 = dp_contract[s][0], c1 = dp_contract[s][1], c2 = dp_contract[s][2];
        double c3 = dp_contract[s][3], c4 = dp_contract[s][4], c5 = dp_contract[s][5];
        double cn = dp_nib_base[s], ci = dp_ib_base[s];
        double ssum = 0.0;
        uint32_t ocnt = 0;
        if (s < 6) {
            for (uint32_t i = 0; i < n_pad; ++i) {
                double dc = G[0][i] * c0 + G[1][i] * c1 + G[2][i] * c2 +
                            G[3][i] * c3 + G[4][i] * c4 + G[5][i] * c5;
                deve_c_basel[s][i] = dc;
                double dv = dc + D_nib[i] * cn + D_ib[i] * ci;
                bank_deve_basel[s][i] = dv;
                if (dv < bank_worst_deve[i]) bank_worst_deve[i] = dv;
                double av = fabs(dv);
                if (av > bank_max_abs[i]) bank_max_abs[i] = av;
                if (i < n_banks) {
                    ssum += dv;
                    if (dv < neg_thresh * T1[i]) ocnt++;
                }
            }
        } else {
            for (uint32_t i = 0; i < n_banks; ++i) {
                double dv = G[0][i] * c0 + G[1][i] * c1 + G[2][i] * c2 +
                            G[3][i] * c3 + G[4][i] * c4 + G[5][i] * c5 +
                            D_nib[i] * cn + D_ib[i] * ci;
                ssum += dv;
                if (dv < neg_thresh * T1[i]) ocnt++;
            }
        }
        sys_scen_deve[s] = ssum;
        sys_scen_outliers[s] = ocnt;
    }

    /* Kernel 2D: 6 Basel 12m NII + per-bank ratios + system totals */
    for (int s = 0; s < 6; ++s) {
        double w0 = 0.875 * dr_eff_b0[s];
        double w1 = 0.375 * dr_eff_b1[s];
        double wb = -base_beta * dr_eff_bon[s];
        double ssum = 0.0;
        for (uint32_t i = 0; i < n_pad; ++i) {
            double v = w0 * G[0][i] + w1 * G[1][i] + wb * D_ib[i];
            bank_dnii_basel[s][i] = v;
            if (i < n_banks) ssum += v;
        }
        sys_basel_dnii[s] = ssum;
    }

    double sys_assets = 0.0, sys_t1 = 0.0, sys_beve = 0.0, sys_wdeve = 0.0, sys_oassets = 0.0;
    double g0_sum = 0.0, g1_sum = 0.0, dib_sum = 0.0;
    uint32_t out_adv = 0, out_abs = 0;
    for (uint32_t i = 0; i < n_pad; ++i) {
        bank_worst_pct_t1[i] = bank_worst_deve[i] / T1[i];
        bank_max_abs_pct_t1[i] = bank_max_abs[i] / T1[i];
        if (i < n_banks) {
            sys_assets += ASSET[i];
            sys_t1 += T1[i];
            sys_beve += bank_base_eve[i];
            sys_wdeve += bank_worst_deve[i];
            g0_sum += G[0][i];
            g1_sum += G[1][i];
            dib_sum += D_ib[i];
            if (bank_worst_deve[i] < neg_thresh * T1[i]) {
                out_adv++;
                sys_oassets += ASSET[i];
            }
            if (bank_max_abs[i] > thresh * T1[i]) {
                out_abs++;
            }
        }
    }

    /* Kernel 3: 5x5 Behavioral Sweep (tau_NMD x beta) */
    for (int ti = 0; ti < 5; ++ti) {
        double tau = tau_grid[ti], r0t = r0_tau_grid[ti];
        double e0t = exp(-r0t * tau);
        basel6_shocks(tau, r_par, r_short, r_long, b6);
        double dp_nib_t[6], dp_par_t[6];
        for (int s = 0; s < 6; ++s) {
            double rs = r0t + b6[s];
            if (rs < rate_floor) rs = rate_floor;
            double dre = rs - r0t;
            dp_nib_t[s] = e0t - exp(-rs * tau);
            dp_par_t[s] = dre * tau * phi_f64(rs * tau);
        }
        for (int bi = 0; bi < 5; ++bi) {
            double beta = beta_grid[bi];
            double dp_ib_t[6];
            for (int s = 0; s < 6; ++s) {
                dp_ib_t[s] = (1.0 - beta) * dp_par_t[s];
            }
            double dsum = 0.0, oass = 0.0;
            uint32_t ocnt = 0;
            for (uint32_t i = 0; i < n_banks; ++i) {
                double dn = D_nib[i], di = D_ib[i];
                double w = deve_c_basel[0][i] + dn * dp_nib_t[0] + di * dp_ib_t[0];
                for (int s = 1; s < 6; ++s) {
                    double v = deve_c_basel[s][i] + dn * dp_nib_t[s] + di * dp_ib_t[s];
                    if (v < w) w = v;
                }
                dsum += w;
                if (w < neg_thresh * T1[i]) {
                    ocnt++;
                    oass += ASSET[i];
                }
            }
            int idx = ti * 5 + bi;
            sweep_deve_sum[idx] = dsum;
            sweep_outlier_cnt[idx] = ocnt;
            sweep_outlier_assets[idx] = oass;
            sweep_par_up_dnii[idx] = 0.875 * g0_sum * dr_eff_b0[0] + 0.375 * g1_sum * dr_eff_b1[0] - beta * dib_sum * dr_eff_bon[0];
            sweep_par_dn_dnii[idx] = 0.875 * g0_sum * dr_eff_b0[1] + 0.375 * g1_sum * dr_eff_b1[1] - beta * dib_sum * dr_eff_bon[1];
        }
    }

    uint64_t t1 = read_cntvct();
    uint64_t ticks = t1 - t0;
    /* ================= END TIMED COMPUTE ================= */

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
        if (n <= 0) {
            close(out_fd);
            return 7;
        }
        written += (size_t)n;
    }
    if (close(out_fd) != 0) return 7;

    uint64_t ns = ticks_to_ns_safe(ticks, freq);
    printf("CNTFRQ_HZ=%llu\nCOMPUTE_TICKS=%llu\nCOMPUTE_NS=%llu\nN_BANKS=%u\nOUTLIER_ADVERSE=%u\nOUTLIER_ABS=%u\n",
           (unsigned long long)freq, (unsigned long long)ticks, (unsigned long long)ns,
           n_banks, out_adv, out_abs);
    return 0;
}
