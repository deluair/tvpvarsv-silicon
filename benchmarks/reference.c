/*
 * Clang -O3 C reference for tvpvarsv-silicon.
 * Implements the exact same binary stdin/stdout protocol, SplitMix64 + xoshiro256** PRNG,
 * Marsaglia polar normal, Marsaglia-Tsang Gamma, log-concave tangent GIG,
 * O(T d^3) Chan-Eisenstat band-Cholesky precision sampler, Omori10/KSC7 SV smoother,
 * IG/Horseshoe/Triple-Gamma/SSVS ASIS shrinkage, and time-varying IRF propagation.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PROTOCOL_MAGIC 0x54565056u
#define OP_MATH_SELFTEST 1u
#define OP_BAND_PRECISION_SAMPLE 2u
#define OP_SV_OMORI_SMOOTH 3u
#define OP_TVPVAR_FIT 4u

#define SHRINKAGE_IG 0u
#define SHRINKAGE_HORSESHOE 1u
#define SHRINKAGE_TRIPLE_GAMMA 2u
#define SHRINKAGE_SSVS 3u

static const double HALF_LOG_2PI = 0.91893853320467274178;

static const double OMORI10_M[10] = {
    1.92677, 1.34744, 0.73504, 0.02266, -0.85173,
    -1.97278, -3.46788, -5.55246, -8.68384, -14.65000
};
static const double OMORI10_P[10] = {
    0.00609, 0.04775, 0.13057, 0.20674, 0.22715,
    0.18842, 0.12047, 0.05591, 0.01575, 0.00115
};
static const double OMORI10_V[10] = {
    0.11265, 0.17788, 0.26768, 0.40611, 0.62699,
    0.98583, 1.57469, 2.54498, 4.16591, 7.33342
};

static const double KSC7_M[7] = {
    -10.12999 - 1.2704, -3.97281 - 1.2704, -8.56686 - 1.2704,
    2.77786 - 1.2704, 0.61942 - 1.2704, 1.79518 - 1.2704, -1.08819 - 1.2704
};
static const double KSC7_P[7] = {
    0.00730, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.25750
};
static const double KSC7_V[7] = {
    5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261
};

static double OMORI10_INV_V[10], OMORI10_LOG_C[10];
static double KSC7_INV_V[7], KSC7_LOG_C[7];

static void init_tables(void) {
    for (int k = 0; k < 10; ++k) {
        OMORI10_INV_V[k] = 1.0 / OMORI10_V[k];
        OMORI10_LOG_C[k] = log(OMORI10_P[k]) - 0.5 * log(OMORI10_V[k]);
    }
    for (int k = 0; k < 7; ++k) {
        KSC7_INV_V[k] = 1.0 / KSC7_V[k];
        KSC7_LOG_C[k] = log(KSC7_P[k]) - 0.5 * log(KSC7_V[k]);
    }
}

static void read_all(void *buf, size_t n) {
    if (n > 0 && fread(buf, 1, n, stdin) != n) exit(12);
}

static void write_all(const void *buf, size_t n) {
    if (n > 0 && fwrite(buf, 1, n, stdout) != n) exit(13);
}

/* ---------------- PRNG & Distributions ---------------- */

typedef struct {
    uint64_t s[4];
    int has_spare;
    double spare;
} Rng;

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static void rng_seed(Rng *r, uint64_t seed) {
    uint64_t state = seed;
    for (int i = 0; i < 4; ++i) {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        r->s[i] = z ^ (z >> 31);
    }
    r->has_spare = 0;
    r->spare = 0.0;
}

static inline uint64_t rng_u64(Rng *r) {
    uint64_t res = rotl64(r->s[1] * 5ULL, 7) * 9ULL;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return res;
}

static inline double rng_uniform(Rng *r) {
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_normal(Rng *r) {
    if (r->has_spare) {
        r->has_spare = 0;
        return r->spare;
    }
    for (;;) {
        double u = 2.0 * rng_uniform(r) - 1.0;
        double v = 2.0 * rng_uniform(r) - 1.0;
        double s = u * u + v * v;
        if (s > 0.0 && s < 1.0) {
            double mul = sqrt(-2.0 * log(s) / s);
            r->spare = v * mul;
            r->has_spare = 1;
            return u * mul;
        }
    }
}

static double rng_gamma(Rng *r, double shape, double rate) {
    int boost = shape < 1.0;
    double a = boost ? (shape + 1.0) : shape;
    double d = a - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    double val = 0.0;
    for (;;) {
        double x = rng_normal(r);
        double v = 1.0 + c * x;
        if (v <= 0.0) continue;
        v = v * v * v;
        double u = rng_uniform(r);
        double x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2) {
            val = d * v;
            break;
        }
        double lu = log(u > 1e-300 ? u : 1e-300);
        if (lu < 0.5 * x2 + d * (1.0 - v + log(v))) {
            val = d * v;
            break;
        }
    }
    if (boost) {
        double u = rng_uniform(r);
        val *= exp(log(u > 1e-300 ? u : 1e-300) / shape);
    }
    return val / rate;
}

static double rng_beta(Rng *r, double a, double b) {
    double g1 = rng_gamma(r, a, 1.0);
    double g2 = rng_gamma(r, b, 1.0);
    return g1 / (g1 + g2);
}

static double rng_gig(Rng *r, double p, double a, double b) {
    if (a < 1e-18) a = 1e-18;
    if (b < 1e-18) b = 1e-18;
    int flip = 0;
    if (p < 0.0) {
        flip = 1;
        p = -p;
        double tmp = a; a = b; b = tmp;
    }
    double omega = sqrt(a * b);
    double beta = sqrt(b / a);
    double rad = sqrt(p * p + omega * omega);
    double z0 = (p + rad) / omega;
    double a_c = 0.5 * omega * z0;
    double b_c = 0.5 * omega / z0;

    double t_R = sqrt(2.0 / rad);
    if (t_R > 1.0) t_R = log(1.0 + 1.0 / (a_c > 1e-12 ? a_c : 1e-12));
    for (int it = 0; it < 4; ++it) {
        double et = exp(t_R), em = 1.0 / et;
        double f = a_c * (t_R - et + 1.0) + b_c * (-t_R - em + 1.0) + 1.0;
        double df = a_c * (1.0 - et) + b_c * (em - 1.0);
        if (df < -1e-15) {
            double cand = t_R - f / df;
            if (cand > 0.1 * t_R) t_R = cand;
        }
    }
    double etR = exp(t_R), emR = 1.0 / etR;
    double psiR = a_c * (t_R - etR + 1.0) + b_c * (-t_R - emR + 1.0);
    double s_R = a_c * (1.0 - etR) + b_c * (emR - 1.0);
    double x_R = t_R - psiR / s_R;

    double t_L = -sqrt(2.0 / rad);
    if (t_L < -1.0) t_L = -log(1.0 + 1.0 / (b_c > 1e-12 ? b_c : 1e-12));
    for (int it = 0; it < 4; ++it) {
        double et = exp(t_L), em = 1.0 / et;
        double f = a_c * (t_L - et + 1.0) + b_c * (-t_L - em + 1.0) + 1.0;
        double df = a_c * (1.0 - et) + b_c * (em - 1.0);
        if (df > 1e-15) {
            double cand = t_L - f / df;
            if (cand < 0.1 * t_L) t_L = cand;
        }
    }
    double etL = exp(t_L), emL = 1.0 / etL;
    double psiL = a_c * (t_L - etL + 1.0) + b_c * (-t_L - emL + 1.0);
    double s_L = a_c * (1.0 - etL) + b_c * (emL - 1.0);
    double x_L = t_L - psiL / s_L;

    double A_L = 1.0 / s_L;
    double A_M = x_R - x_L;
    double A_R = -1.0 / s_R;
    double A_tot = A_L + A_M + A_R;

    for (;;) {
        double u = rng_uniform(r) * A_tot;
        double t, env;
        if (u < A_L) {
            double q = u / A_L;
            double lq = log(q > 1e-300 ? q : 1e-300);
            t = x_L + lq / s_L;
            env = lq;
        } else if (u < A_L + A_M) {
            t = x_L + (u - A_L);
            env = 0.0;
        } else {
            double q = (u - A_L - A_M) / A_R;
            double lq = log(q > 1e-300 ? q : 1e-300);
            t = x_R + lq / s_R;
            env = lq;
        }
        if (fabs(t) > 500.0) continue;
        double et = exp(t);
        double psi = a_c * (t - et + 1.0) + b_c * (-t - 1.0 / et + 1.0);
        double v = rng_uniform(r);
        if (log(v > 1e-300 ? v : 1e-300) <= psi - env) {
            double val = beta * z0 * et;
            return flip ? (1.0 / val) : val;
        }
    }
}

/* ---------------- Linear Algebra & Band-Cholesky ---------------- */

static double chol_d(const double *A, double *L, size_t d) {
    memset(L, 0, d * d * sizeof(double));
    double sum_log = 0.0;
    for (size_t i = 0; i < d; ++i) {
        const double *Li = L + i * d;
        for (size_t j = 0; j < i; ++j) {
            const double *Lj = L + j * d;
            double dot = 0.0;
            for (size_t k = 0; k < j; ++k) dot += Li[k] * Lj[k];
            L[i * d + j] = (A[i * d + j] - dot) / L[j * d + j];
        }
        double dot = 0.0;
        for (size_t k = 0; k < i; ++k) dot += Li[k] * Li[k];
        double diag = A[i * d + i] - dot;
        if (diag < 1e-12) diag = 1e-12;
        double lii = sqrt(diag);
        L[i * d + i] = lii;
        sum_log += log(lii);
    }
    return sum_log;
}

static void trsm_right(const double *E, const double *Lprev, double *Lsub, size_t d) {
    for (size_t i = 0; i < d; ++i) {
        double *row = Lsub + i * d;
        for (size_t j = 0; j < d; ++j) {
            const double *Lp = Lprev + j * d;
            double dot = 0.0;
            for (size_t k = 0; k < j; ++k) dot += row[k] * Lp[k];
            row[j] = (E[i * d + j] - dot) / Lp[j];
        }
    }
}

static void syrk_sub(double *C, const double *D, const double *Lsub, size_t d) {
    for (size_t i = 0; i < d; ++i) {
        const double *Li = Lsub + i * d;
        for (size_t j = 0; j <= i; ++j) {
            const double *Lj = Lsub + j * d;
            double dot = 0.0;
            for (size_t k = 0; k < d; ++k) dot += Li[k] * Lj[k];
            double val = D[i * d + j] - dot;
            C[i * d + j] = val;
            C[j * d + i] = val;
        }
    }
}

static void trsv_lower(const double *L, const double *b, double *y, size_t d) {
    for (size_t i = 0; i < d; ++i) {
        const double *Li = L + i * d;
        double dot = 0.0;
        for (size_t j = 0; j < i; ++j) dot += Li[j] * y[j];
        y[i] = (b[i] - dot) / Li[i];
    }
}

static void trsv_upper_t(const double *L, const double *w, double *x, size_t d) {
    if (x != w) memcpy(x, w, d * sizeof(double));
    for (size_t ii = d; ii > 0; --ii) {
        size_t i = ii - 1;
        const double *Li = L + i * d;
        double xi = x[i] / Li[i];
        x[i] = xi;
        for (size_t j = 0; j < i; ++j) x[j] -= xi * Li[j];
    }
}

static double band_factor(const double *D, const double *E, double *Ldiag, double *Lsub,
                          size_t T, size_t d, double *tmp_dd) {
    size_t dd = d * d;
    double sum_log = chol_d(D, Ldiag, d);
    for (size_t t = 1; t < T; ++t) {
        trsm_right(E + (t - 1) * dd, Ldiag + (t - 1) * dd, Lsub + (t - 1) * dd, d);
        syrk_sub(tmp_dd, D + t * dd, Lsub + (t - 1) * dd, d);
        sum_log += chol_d(tmp_dd, Ldiag + t * dd, d);
    }
    return 2.0 * sum_log;
}

static void band_forward(const double *Ldiag, const double *Lsub, const double *b,
                         double *v, size_t T, size_t d) {
    size_t dd = d * d;
    trsv_lower(Ldiag, b, v, d);
    for (size_t t = 1; t < T; ++t) {
        double *vt = v + t * d;
        const double *vp = v + (t - 1) * d;
        const double *Ls = Lsub + (t - 1) * dd;
        memcpy(vt, b + t * d, d * sizeof(double));
        for (size_t i = 0; i < d; ++i) {
            double dot = 0.0;
            for (size_t j = 0; j < d; ++j) dot += Ls[i * d + j] * vp[j];
            vt[i] -= dot;
        }
        trsv_lower(Ldiag + t * dd, vt, vt, d);
    }
}

static void band_backward(const double *Ldiag, const double *Lsub, const double *w,
                          double *x, size_t T, size_t d) {
    size_t dd = d * d;
    trsv_upper_t(Ldiag + (T - 1) * dd, w + (T - 1) * d, x + (T - 1) * d, d);
    for (size_t tt = T - 1; tt > 0; --tt) {
        size_t t = tt - 1;
        double *xt = x + t * d;
        const double *xn = x + (t + 1) * d;
        const double *Ls = Lsub + t * dd;
        if (x != w) memcpy(xt, w + t * d, d * sizeof(double));
        for (size_t i = 0; i < d; ++i) {
            double xni = xn[i];
            const double *row = Ls + i * d;
            for (size_t j = 0; j < d; ++j) xt[j] -= xni * row[j];
        }
        trsv_upper_t(Ldiag + t * dd, xt, xt, d);
    }
}

static void band_draw_from_v(const double *Ldiag, const double *Lsub, const double *v,
                             double *x_out, size_t T, size_t d, Rng *rng) {
    size_t N = T * d;
    for (size_t i = 0; i < N; ++i) x_out[i] = v[i] + rng_normal(rng);
    band_backward(Ldiag, Lsub, x_out, x_out, T, d);
}

/* ---------------- O(T) Tridiagonal SV Smoother ---------------- */

static void sv_tridiag_sample(const double *D, const double *E, const double *b,
                              double *h_out, size_t T, Rng *rng, double *scr) {
    double *ld = scr;
    double *ls = scr + T;
    double *v = scr + 2 * T;
    ld[0] = sqrt(D[0] > 1e-12 ? D[0] : 1e-12);
    v[0] = b[0] / ld[0];
    for (size_t t = 1; t < T; ++t) {
        double e = E[t - 1] / ld[t - 1];
        ls[t - 1] = e;
        double diag = D[t] - e * e;
        ld[t] = sqrt(diag > 1e-12 ? diag : 1e-12);
        v[t] = (b[t] - e * v[t - 1]) / ld[t];
    }
    for (size_t t = 0; t < T; ++t) h_out[t] = v[t] + rng_normal(rng);
    h_out[T - 1] /= ld[T - 1];
    for (size_t tt = T - 1; tt > 0; --tt) {
        size_t t = tt - 1;
        h_out[t] = (h_out[t] - ls[t] * h_out[t + 1]) / ld[t];
    }
}

static void sv_omori_step(const double *u, double *h, size_t T, uint64_t mix_type, Rng *rng,
                          double *h0, double *s2_eta, double mu_h0, double V_h0,
                          double a_eta, double b_eta, double offset, double *scr) {
    const double *m_tbl = (mix_type == 0) ? OMORI10_M : KSC7_M;
    const double *iv_tbl = (mix_type == 0) ? OMORI10_INV_V : KSC7_INV_V;
    const double *lc_tbl = (mix_type == 0) ? OMORI10_LOG_C : KSC7_LOG_C;
    int K = (mix_type == 0) ? 10 : 7;

    double *D = scr;
    double *E = scr + T;
    double *b = scr + 2 * T;
    double *tri = scr + 3 * T;

    double s2_cur = *s2_eta > 1e-8 ? *s2_eta : 1e-8;
    double inv_s2 = 1.0 / s2_cur;

    double cdf[10];
    for (size_t t = 0; t < T; ++t) {
        double y_star = log(u[t] * u[t] + offset);
        double diff = y_star - h[t];
        double lw[10];
        double mx = -1e300;
        for (int k = 0; k < K; ++k) {
            double d = diff - m_tbl[k];
            lw[k] = lc_tbl[k] - 0.5 * d * d * iv_tbl[k];
            if (lw[k] > mx) mx = lw[k];
        }
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            acc += exp(lw[k] - mx);
            cdf[k] = acc;
        }
        double target = rng_uniform(rng) * acc;
        int chosen = K - 1;
        for (int k = 0; k < K - 1; ++k) {
            if (target <= cdf[k]) { chosen = k; break; }
        }
        double prior_d = (t + 1 < T) ? (2.0 * inv_s2) : inv_s2;
        if (t + 1 < T) E[t] = -inv_s2;
        D[t] = prior_d + iv_tbl[chosen];
        b[t] = (y_star - m_tbl[chosen]) * iv_tbl[chosen] + (t == 0 ? (*h0 * inv_s2) : 0.0);
    }

    sv_tridiag_sample(D, E, b, h, T, rng, tri);
    for (size_t t = 0; t < T; ++t) {
        if (h[t] < -16.0) h[t] = -16.0;
        if (h[t] > 16.0) h[t] = 16.0;
    }

    double inv_V0 = 1.0 / V_h0;
    double pv = 1.0 / (inv_V0 + inv_s2);
    double pm = pv * (mu_h0 * inv_V0 + h[0] * inv_s2);
    *h0 = pm + sqrt(pv) * rng_normal(rng);

    double S = (h[0] - *h0) * (h[0] - *h0);
    for (size_t t = 1; t < T; ++t) {
        double d = h[t] - h[t - 1];
        S += d * d;
    }
    double s2 = 1.0 / rng_gamma(rng, a_eta + 0.5 * (double)T, b_eta + 0.5 * S);
    if (s2 < 1e-6) s2 = 1e-6;
    if (s2 > 4.0) s2 = 4.0;
    *s2_eta = s2;
}

static void compute_irf_draw(const double *theta_slice, const double *h_slice,
                             double *irf_out, size_t M, size_t p, size_t H, double *scr) {
    size_t MM = M * M;
    size_t k0 = 1 + M * p;
    double *A = scr;
    double *B_rf = scr + MM;
    memset(A, 0, MM * sizeof(double));
    memset(B_rf, 0, p * MM * sizeof(double));
    memset(irf_out, 0, (H + 1) * MM * sizeof(double));

    size_t off = 0;
    for (size_t i = 0; i < M; ++i) {
        const double *th = theta_slice + off;
        A[i * M + i] = 1.0;
        for (size_t j = 0; j < i; ++j) A[i * M + j] = th[k0 + j];
        for (size_t l = 0; l < p; ++l) {
            for (size_t m = 0; m < M; ++m) B_rf[l * MM + i * M + m] = th[1 + l * M + m];
        }
        irf_out[i * M + i] = exp(0.5 * h_slice[i]);
        off += k0 + i;
    }
    for (size_t i = 1; i < M; ++i) {
        for (size_t k = 0; k < i; ++k) {
            double aik = A[i * M + k];
            for (size_t j = 0; j < M; ++j) irf_out[i * M + j] -= aik * irf_out[k * M + j];
        }
    }
    for (size_t l = 0; l < p; ++l) {
        double *Bl = B_rf + l * MM;
        for (size_t i = 1; i < M; ++i) {
            for (size_t k = 0; k < i; ++k) {
                double aik = A[i * M + k];
                for (size_t j = 0; j < M; ++j) Bl[i * M + j] -= aik * Bl[k * M + j];
            }
        }
    }
    for (size_t h = 1; h <= H; ++h) {
        double *dst = irf_out + h * MM;
        size_t lmax = p < h ? p : h;
        for (size_t l = 1; l <= lmax; ++l) {
            const double *Bl = B_rf + (l - 1) * MM;
            const double *prev = irf_out + (h - l) * MM;
            for (size_t i = 0; i < M; ++i) {
                for (size_t j = 0; j < M; ++j) {
                    double acc = dst[i * M + j];
                    for (size_t k = 0; k < M; ++k) acc += Bl[i * M + k] * prev[k * M + j];
                    dst[i * M + j] = acc;
                }
            }
        }
    }
}

/* ---------------- Operations 1..4 ---------------- */

static void op_math_selftest(void) {
    uint64_t hdr[4];
    read_all(hdr, sizeof(hdr));
    size_t n_exp = hdr[0], n_log = hdr[1], n_rng = hdr[2];
    uint64_t seed = hdr[3];
    size_t total = n_exp + n_log + 4 * n_rng;
    double *buf = (double *)malloc(total * sizeof(double));
    read_all(buf, (n_exp + n_log) * sizeof(double));
    double params[5];
    read_all(params, sizeof(params));

    for (size_t i = 0; i < n_exp; ++i) buf[i] = exp(buf[i]);
    for (size_t i = 0; i < n_log; ++i) buf[n_exp + i] = log(buf[n_exp + i]);

    Rng rng;
    rng_seed(&rng, seed);
    double *u = buf + n_exp + n_log;
    double *z = u + n_rng;
    double *g = z + n_rng;
    double *gig = g + n_rng;
    for (size_t i = 0; i < n_rng; ++i) u[i] = rng_uniform(&rng);
    for (size_t i = 0; i < n_rng; ++i) z[i] = rng_normal(&rng);
    for (size_t i = 0; i < n_rng; ++i) g[i] = rng_gamma(&rng, params[0], params[1]);
    for (size_t i = 0; i < n_rng; ++i) gig[i] = rng_gig(&rng, params[2], params[3], params[4]);

    write_all(buf, total * sizeof(double));
    free(buf);
}

static void op_band_precision(void) {
    uint64_t hdr[4];
    read_all(hdr, sizeof(hdr));
    size_t T = hdr[0], d = hdr[1], n_samples = hdr[2];
    uint64_t seed = hdr[3];
    size_t dd = d * d, Td = T * d;

    double *D = (double *)malloc(T * dd * sizeof(double));
    double *E = (double *)malloc((T > 1 ? T - 1 : 1) * dd * sizeof(double));
    double *b = (double *)malloc(Td * sizeof(double));
    read_all(D, T * dd * sizeof(double));
    if (T > 1) read_all(E, (T - 1) * dd * sizeof(double));
    read_all(b, Td * sizeof(double));

    double *Ldiag = (double *)malloc(T * dd * sizeof(double));
    double *Lsub = (double *)malloc((T > 1 ? T - 1 : 1) * dd * sizeof(double));
    double *tmp_dd = (double *)malloc(dd * sizeof(double));
    double *v = (double *)malloc(Td * sizeof(double));
    double *mean = (double *)malloc(Td * sizeof(double));
    double *samples = (double *)malloc(n_samples * Td * sizeof(double));

    Rng rng;
    rng_seed(&rng, seed);

    double log_det = band_factor(D, E, Ldiag, Lsub, T, d, tmp_dd);
    band_forward(Ldiag, Lsub, b, v, T, d);
    band_backward(Ldiag, Lsub, v, mean, T, d);
    for (size_t s = 0; s < n_samples; ++s) {
        band_draw_from_v(Ldiag, Lsub, v, samples + s * Td, T, d, &rng);
    }

    write_all(&log_det, sizeof(double));
    write_all(mean, Td * sizeof(double));
    write_all(samples, n_samples * Td * sizeof(double));

    free(D); free(E); free(b); free(Ldiag); free(Lsub); free(tmp_dd); free(v); free(mean); free(samples);
}

static void op_sv_omori(void) {
    uint64_t ih[5];
    double fh[5];
    read_all(ih, sizeof(ih));
    read_all(fh, sizeof(fh));
    size_t T = ih[0], n_draws = ih[1], burn = ih[2];
    uint64_t mix_type = ih[3], seed = ih[4];
    double mu_h0 = fh[0], V_h0 = fh[1], a_eta = fh[2], b_eta = fh[3], offset = fh[4];

    double *u = (double *)malloc(T * sizeof(double));
    double *h = (double *)malloc(T * sizeof(double));
    double *scr = (double *)malloc(6 * T * sizeof(double));
    double *h_mean = (double *)calloc(T, sizeof(double));
    double *h_var = (double *)calloc(T, sizeof(double));
    double *s2_draws = (double *)malloc(n_draws * sizeof(double));
    double *h0_draws = (double *)malloc(n_draws * sizeof(double));
    double *ll_draws = (double *)malloc(n_draws * sizeof(double));

    read_all(u, T * sizeof(double));
    for (size_t t = 0; t < T; ++t) h[t] = log(u[t] * u[t] + offset);

    Rng rng;
    rng_seed(&rng, seed);
    double h0 = mu_h0, s2 = 0.05;

    for (size_t it = 0; it < burn + n_draws; ++it) {
        sv_omori_step(u, h, T, mix_type, &rng, &h0, &s2, mu_h0, V_h0, a_eta, b_eta, offset, scr);
        if (it >= burn) {
            size_t s = it - burn;
            double ll = 0.0, correction = 0.0;
            for (size_t t = 0; t < T; ++t) {
                h_mean[t] += h[t];
                h_var[t] += h[t] * h[t];
                double term = -HALF_LOG_2PI - 0.5 * (h[t] + u[t] * u[t] * exp(-h[t])) - correction;
                double next = ll + term;
                correction = (next - ll) - term;
                ll = next;
            }
            s2_draws[s] = s2;
            h0_draws[s] = h0;
            ll_draws[s] = ll;
        }
    }
    double inv_n = 1.0 / (double)n_draws;
    for (size_t t = 0; t < T; ++t) {
        h_mean[t] *= inv_n;
        double v = h_var[t] * inv_n - h_mean[t] * h_mean[t];
        h_var[t] = v > 0.0 ? v : 0.0;
    }

    write_all(h_mean, T * sizeof(double));
    write_all(h_var, T * sizeof(double));
    write_all(s2_draws, n_draws * sizeof(double));
    write_all(h0_draws, n_draws * sizeof(double));
    write_all(ll_draws, n_draws * sizeof(double));

    free(u); free(h); free(scr); free(h_mean); free(h_var);
    free(s2_draws); free(h0_draws); free(ll_draws);
}

static void op_tvpvar_fit(void) {
    uint64_t ih[11];
    double hyper[16];
    read_all(ih, sizeof(ih));
    read_all(hyper, sizeof(hyper));

    size_t T_eff = ih[0], M = ih[1], p = ih[2], n_draws = ih[3], burn = ih[4], thin = ih[5];
    uint64_t shrink = ih[6], sv_mix = ih[7];
    size_t H = ih[8], n_irf = ih[9];
    uint64_t seed = ih[10];

    double v0_prior = hyper[0], a_q = hyper[1], b_q = hyper[2];
    double tg_a = hyper[3], tg_c = hyper[4], tg_d1 = hyper[5], tg_d2 = hyper[6];
    double ssvs_tau0 = hyper[7], ssvs_tau1 = hyper[8], ssvs_a_pi = hyper[9], ssvs_b_pi = hyper[10];
    double sv_a_eta = hyper[11], sv_b_eta = hyper[12], sv_mu_h0 = hyper[13], sv_v_h0 = hyper[14], sv_offset = hyper[15];

    size_t k0 = 1 + M * p;
    size_t d_max = k0 + M - 1;
    size_t D_tot = M * k0 + (M * (M - 1)) / 2;

    uint64_t *irf_dates = (uint64_t *)malloc((n_irf > 0 ? n_irf : 1) * sizeof(uint64_t));
    double *Y_obs = (double *)malloc(T_eff * M * sizeof(double));
    double *X_lags = (double *)malloc(T_eff * k0 * sizeof(double));
    double *mu0_flat = (double *)malloc(D_tot * sizeof(double));
    read_all(irf_dates, n_irf * sizeof(uint64_t));
    read_all(Y_obs, T_eff * M * sizeof(double));
    read_all(X_lags, T_eff * k0 * sizeof(double));
    read_all(mu0_flat, D_tot * sizeof(double));

    double *theta_mean = (double *)calloc(T_eff * D_tot, sizeof(double));
    double *theta_var = (double *)calloc(T_eff * D_tot, sizeof(double));
    double *theta0_mean = (double *)calloc(D_tot, sizeof(double));
    double *q_mean = (double *)calloc(D_tot, sizeof(double));
    double *q_draws = (double *)calloc(n_draws * D_tot, sizeof(double));
    double *gamma_mean = (double *)calloc(D_tot, sizeof(double));
    double *h_mean = (double *)calloc(M * T_eff, sizeof(double));
    double *h_var = (double *)calloc(M * T_eff, sizeof(double));
    double *s2eta_draws = (double *)calloc(n_draws * M, sizeof(double));
    double *ll_draws = (double *)calloc(n_draws, sizeof(double));
    double *pw_ll_mean = (double *)calloc(T_eff, sizeof(double));
    double *pw_ll_var = (double *)calloc(T_eff, sizeof(double));
    double *pw_lppd = (double *)calloc(T_eff, sizeof(double));
    size_t irf_stride = (H + 1) * M * M;
    double *irf_draws = (double *)calloc((n_irf > 0 ? n_draws * n_irf * irf_stride : 1), sizeof(double));

    double *ll_mat = (double *)calloc(n_draws * T_eff, sizeof(double));
    double *irf_theta = (double *)calloc((n_irf > 0 ? n_draws * n_irf * D_tot : 1), sizeof(double));
    double *irf_h = (double *)calloc((n_irf > 0 ? n_draws * n_irf * M : 1), sizeof(double));
    double *irf_scr = (double *)calloc((p + 1) * M * M, sizeof(double));

    // Per-equation reusable buffers
    double *X_i = (double *)malloc(T_eff * d_max * sizeof(double));
    double *y_i = (double *)malloc(T_eff * sizeof(double));
    double *u_i = (double *)malloc(T_eff * sizeof(double));
    double *h_i = (double *)malloc(T_eff * sizeof(double));
    double *theta = (double *)malloc(T_eff * d_max * sizeof(double));
    double *theta0 = (double *)malloc(d_max * sizeof(double));
    double *omega = (double *)malloc(d_max * sizeof(double));
    double *q = (double *)malloc(d_max * sizeof(double));
    double *psi = (double *)malloc(d_max * sizeof(double));
    double *aux1 = (double *)malloc(d_max * sizeof(double));
    double *aux2 = (double *)malloc(d_max * sizeof(double));
    double *D = (double *)malloc(T_eff * d_max * d_max * sizeof(double));
    double *E = (double *)malloc(T_eff * d_max * d_max * sizeof(double));
    double *b = (double *)malloc(T_eff * d_max * sizeof(double));
    double *Ldiag = (double *)malloc(T_eff * d_max * d_max * sizeof(double));
    double *Lsub = (double *)malloc(T_eff * d_max * d_max * sizeof(double));
    double *tmp_dd = (double *)malloc(d_max * d_max * sizeof(double));
    double *v = (double *)malloc(T_eff * d_max * sizeof(double));
    double *sv_scr = (double *)malloc(6 * T_eff * sizeof(double));
    double *ncp_P = (double *)malloc(4 * d_max * d_max * sizeof(double));
    double *ncp_L = (double *)malloc(4 * d_max * d_max * sizeof(double));
    double *ncp_r = (double *)malloc(2 * d_max * sizeof(double));
    double *ncp_v = (double *)malloc(2 * d_max * sizeof(double));
    double *ncp_a = (double *)malloc(2 * d_max * sizeof(double));
    double *ncp_z = (double *)malloc(2 * d_max * sizeof(double));

    Rng rng;
    rng_seed(&rng, seed);

    size_t doff = 0;
    size_t total_iters = burn + n_draws * thin;
    for (size_t eq = 0; eq < M; ++eq) {
        size_t d = k0 + eq;
        size_t dd = d * d;
        const double *mu0_i = mu0_flat + doff;

        for (size_t t = 0; t < T_eff; ++t) {
            y_i[t] = Y_obs[t * M + eq];
            memcpy(X_i + t * d, X_lags + t * k0, k0 * sizeof(double));
            for (size_t j = 0; j < eq; ++j) X_i[t * d + k0 + j] = -Y_obs[t * M + j];
            h_i[t] = sv_mu_h0;
            memcpy(theta + t * d, mu0_i, d * sizeof(double));
        }
        for (size_t j = 0; j < d; ++j) {
            theta0[j] = mu0_i[j];
            omega[j] = 0.05;
            q[j] = 0.0025;
            psi[j] = 0.01;
            aux1[j] = 1.0;
            aux2[j] = 1.0;
        }
        double glob1 = (shrink == SHRINKAGE_HORSESHOE) ? 0.01 : ((shrink == SHRINKAGE_TRIPLE_GAMMA) ? 1.0 : 0.5);
        double glob2 = 1.0;
        double h0_i = sv_mu_h0, s2_eta = 0.05;
        size_t tdoff = doff * T_eff;

        for (size_t it = 0; it < total_iters; ++it) {
            memset(D, 0, T_eff * dd * sizeof(double));
            memset(E, 0, (T_eff > 1 ? T_eff - 1 : 1) * dd * sizeof(double));
            memset(b, 0, T_eff * d * sizeof(double));

            for (size_t t = 0; t < T_eff; ++t) {
                double wt = exp(-h_i[t]);
                const double *xt = X_i + t * d;
                double *Dt = D + t * dd;
                double *bt = b + t * d;
                for (size_t r = 0; r < d; ++r) {
                    double alpha = wt * xt[r];
                    for (size_t c = 0; c < d; ++c) Dt[r * d + c] += alpha * xt[c];
                    bt[r] += wt * y_i[t] * xt[r];
                }
                for (size_t j = 0; j < d; ++j) {
                    double iq = 1.0 / (q[j] > 1e-12 ? q[j] : 1e-12);
                    if (t + 1 < T_eff) {
                        Dt[j * d + j] += 2.0 * iq;
                        E[t * dd + j * d + j] = -iq;
                    } else {
                        Dt[j * d + j] += iq;
                    }
                    if (t == 0) bt[j] += iq * theta0[j];
                }
            }
            band_factor(D, E, Ldiag, Lsub, T_eff, d, tmp_dd);
            band_forward(Ldiag, Lsub, b, v, T_eff, d);
            band_draw_from_v(Ldiag, Lsub, v, theta, T_eff, d, &rng);

            if (shrink == SHRINKAGE_IG) {
                double inv_v0 = 1.0 / v0_prior;
                for (size_t j = 0; j < d; ++j) {
                    double iq = 1.0 / (q[j] > 1e-12 ? q[j] : 1e-12);
                    double pv = 1.0 / (inv_v0 + iq);
                    double pm = pv * (mu0_i[j] * inv_v0 + theta[j] * iq);
                    theta0[j] = pm + sqrt(pv) * rng_normal(&rng);
                    double Sj = (theta[j] - theta0[j]) * (theta[j] - theta0[j]);
                    for (size_t t = 1; t < T_eff; ++t) {
                        double df = theta[t * d + j] - theta[(t - 1) * d + j];
                        Sj += df * df;
                    }
                    double qj = 1.0 / rng_gamma(&rng, a_q + 0.5 * (double)T_eff, b_q + 0.5 * Sj);
                    if (qj < 1e-12) qj = 1e-12;
                    if (qj > 10.0) qj = 10.0;
                    q[j] = qj; psi[j] = qj; aux1[j] = qj; omega[j] = sqrt(qj);
                }
            } else {
                size_t m = 2 * d;
                memset(ncp_P, 0, m * m * sizeof(double));
                memset(ncp_r, 0, m * sizeof(double));
                double inv_v0 = 1.0 / v0_prior;
                for (size_t j = 0; j < d; ++j) {
                    ncp_P[j * m + j] = inv_v0;
                    ncp_r[j] = mu0_i[j] * inv_v0;
                    ncp_P[(d + j) * m + (d + j)] = 1.0 / (psi[j] > 1e-10 ? psi[j] : 1e-10);
                }
                for (size_t t = 0; t < T_eff; ++t) {
                    double wt = exp(-h_i[t]);
                    const double *xt = X_i + t * d;
                    const double *tht = theta + t * d;
                    for (size_t j = 0; j < d; ++j) {
                        ncp_z[j] = xt[j];
                        ncp_z[d + j] = xt[j] * ((tht[j] - theta0[j]) / omega[j]);
                    }
                    for (size_t r = 0; r < m; ++r) {
                        double alpha = wt * ncp_z[r];
                        for (size_t c = 0; c < m; ++c) ncp_P[r * m + c] += alpha * ncp_z[c];
                        ncp_r[r] += wt * y_i[t] * ncp_z[r];
                    }
                }
                chol_d(ncp_P, ncp_L, m);
                trsv_lower(ncp_L, ncp_r, ncp_v, m);
                for (size_t j = 0; j < m; ++j) ncp_a[j] = ncp_v[j] + rng_normal(&rng);
                trsv_upper_t(ncp_L, ncp_a, ncp_a, m);

                for (size_t j = 0; j < d; ++j) {
                    double ratio = ncp_a[d + j] / omega[j];
                    double old0 = theta0[j], new0 = ncp_a[j];
                    theta0[j] = new0;
                    for (size_t t = 0; t < T_eff; ++t) {
                        theta[t * d + j] = new0 + ratio * (theta[t * d + j] - old0);
                    }
                }
                double p_gig = 0.5 * (1.0 - (double)T_eff);
                for (size_t j = 0; j < d; ++j) {
                    double Sj = (theta[j] - theta0[j]) * (theta[j] - theta0[j]);
                    for (size_t t = 1; t < T_eff; ++t) {
                        double df = theta[t * d + j] - theta[(t - 1) * d + j];
                        Sj += df * df;
                    }
                    double qj = rng_gig(&rng, p_gig, 1.0 / (psi[j] > 1e-10 ? psi[j] : 1e-10),
                                        Sj > 1e-14 ? Sj : 1e-14);
                    if (qj < 1e-12) qj = 1e-12;
                    if (qj > 10.0) qj = 10.0;
                    q[j] = qj;
                    double sgn = (rng_u64(&rng) & 1ULL) ? -1.0 : 1.0;
                    omega[j] = sgn * sqrt(qj);
                }

                if (shrink == SHRINKAGE_HORSESHOE) {
                    double tau2 = glob1, xi = glob2, sum_ql = 0.0;
                    for (size_t j = 0; j < d; ++j) {
                        double l2 = 1.0 / rng_gamma(&rng, 1.0, 1.0 / aux2[j] + q[j] / (2.0 * tau2));
                        if (l2 < 1e-10) l2 = 1e-10;
                        if (l2 > 1e6) l2 = 1e6;
                        aux1[j] = l2;
                        aux2[j] = 1.0 / rng_gamma(&rng, 1.0, 1.0 + 1.0 / l2);
                        sum_ql += q[j] / l2;
                    }
                    tau2 = 1.0 / rng_gamma(&rng, 0.5 * (double)(d + 1), 1.0 / xi + 0.5 * sum_ql);
                    if (tau2 < 1e-10) tau2 = 1e-10;
                    if (tau2 > 1e3) tau2 = 1e3;
                    xi = 1.0 / rng_gamma(&rng, 1.0, 1.0 + 1.0 / tau2);
                    glob1 = tau2; glob2 = xi;
                    for (size_t j = 0; j < d; ++j) psi[j] = aux1[j] * tau2;
                } else if (shrink == SHRINKAGE_TRIPLE_GAMMA) {
                    double phi = glob1, sum_tl = 0.0;
                    for (size_t j = 0; j < d; ++j) {
                        double pj = rng_gig(&rng, tg_a - 0.5, 2.0 * aux1[j], q[j] > 1e-14 ? q[j] : 1e-14);
                        if (pj < 1e-10) pj = 1e-10;
                        if (pj > 1e4) pj = 1e4;
                        psi[j] = pj;
                        double tl = rng_gamma(&rng, tg_a + tg_c, pj + phi);
                        if (tl < 1e-10) tl = 1e-10;
                        aux1[j] = tl;
                        sum_tl += tl;
                    }
                    double ph = rng_gamma(&rng, (double)d * tg_c + tg_d1, tg_d2 + sum_tl);
                    glob1 = ph > 1e-8 ? ph : 1e-8;
                } else {
                    double t0_2 = ssvs_tau0 * ssvs_tau0, t1_2 = ssvs_tau1 * ssvs_tau1;
                    double pi_v = glob1;
                    double lo_base = log(pi_v / (1.0 - pi_v)) + 0.5 * log(t0_2 / t1_2);
                    double lo_slope = 0.5 * (1.0 / t0_2 - 1.0 / t1_2);
                    size_t sum_g = 0;
                    for (size_t j = 0; j < d; ++j) {
                        double lo = lo_base + q[j] * lo_slope;
                        double neg_lo = -lo;
                        if (neg_lo < -708.0) neg_lo = -708.0;
                        if (neg_lo > 709.0) neg_lo = 709.0;
                        double prob = 1.0 / (1.0 + exp(neg_lo));
                        if (rng_uniform(&rng) < prob) {
                            aux1[j] = 1.0; psi[j] = t1_2; sum_g++;
                        } else {
                            aux1[j] = 0.0; psi[j] = t0_2;
                        }
                    }
                    double np = rng_beta(&rng, ssvs_a_pi + (double)sum_g, ssvs_b_pi + (double)(d - sum_g));
                    if (np < 1e-4) np = 1e-4;
                    if (np > 1.0 - 1e-4) np = 1.0 - 1e-4;
                    glob1 = np;
                }
            }

            for (size_t t = 0; t < T_eff; ++t) {
                double dot = 0.0;
                const double *xt = X_i + t * d;
                const double *tht = theta + t * d;
                for (size_t j = 0; j < d; ++j) dot += xt[j] * tht[j];
                u_i[t] = y_i[t] - dot;
            }
            sv_omori_step(u_i, h_i, T_eff, sv_mix, &rng, &h0_i, &s2_eta,
                          sv_mu_h0, sv_v_h0, sv_a_eta, sv_b_eta, sv_offset, sv_scr);

            if (it >= burn && (it - burn) % thin == 0) {
                size_t s = (it - burn) / thin;
                for (size_t idx = 0; idx < T_eff * d; ++idx) {
                    double val = theta[idx];
                    theta_mean[tdoff + idx] += val;
                    theta_var[tdoff + idx] += val * val;
                }
                for (size_t j = 0; j < d; ++j) {
                    theta0_mean[doff + j] += theta0[j];
                    q_mean[doff + j] += q[j];
                    q_draws[s * D_tot + doff + j] = q[j];
                    gamma_mean[doff + j] += aux1[j];
                }
                s2eta_draws[s * M + eq] = s2_eta;
                for (size_t t = 0; t < T_eff; ++t) {
                    h_mean[eq * T_eff + t] += h_i[t];
                    h_var[eq * T_eff + t] += h_i[t] * h_i[t];
                    ll_mat[s * T_eff + t] += -HALF_LOG_2PI - 0.5 * (h_i[t] + u_i[t] * u_i[t] * exp(-h_i[t]));
                }
                for (size_t r = 0; r < n_irf; ++r) {
                    size_t tr = (size_t)irf_dates[r];
                    size_t sr = s * n_irf + r;
                    irf_h[sr * M + eq] = h_i[tr];
                    memcpy(irf_theta + sr * D_tot + doff, theta + tr * d, d * sizeof(double));
                }
            }
        }
        doff += d;
    }

    double inv_n = 1.0 / (double)n_draws;
    for (size_t i = 0; i < T_eff * D_tot; ++i) {
        theta_mean[i] *= inv_n;
        double vv = theta_var[i] * inv_n - theta_mean[i] * theta_mean[i];
        theta_var[i] = vv > 0.0 ? vv : 0.0;
    }
    for (size_t i = 0; i < D_tot; ++i) {
        theta0_mean[i] *= inv_n;
        q_mean[i] *= inv_n;
        gamma_mean[i] *= inv_n;
    }
    for (size_t i = 0; i < M * T_eff; ++i) {
        h_mean[i] *= inv_n;
        double vv = h_var[i] * inv_n - h_mean[i] * h_mean[i];
        h_var[i] = vv > 0.0 ? vv : 0.0;
    }
    for (size_t s = 0; s < n_draws; ++s) {
        double acc = 0.0;
        for (size_t t = 0; t < T_eff; ++t) acc += ll_mat[s * T_eff + t];
        ll_draws[s] = acc;
    }
    double log_nd = log((double)n_draws);
    for (size_t t = 0; t < T_eff; ++t) {
        double s1 = 0.0, s2 = 0.0, mx = -1e300;
        for (size_t s = 0; s < n_draws; ++s) {
            double val = ll_mat[s * T_eff + t];
            s1 += val; s2 += val * val;
            if (val > mx) mx = val;
        }
        double mean = s1 * inv_n;
        double vv = s2 * inv_n - mean * mean;
        pw_ll_mean[t] = mean;
        pw_ll_var[t] = vv > 0.0 ? vv : 0.0;
        double se = 0.0;
        for (size_t s = 0; s < n_draws; ++s) se += exp(ll_mat[s * T_eff + t] - mx);
        pw_lppd[t] = mx + log(se) - log_nd;
    }
    for (size_t idx = 0; idx < n_draws * n_irf; ++idx) {
        compute_irf_draw(irf_theta + idx * D_tot, irf_h + idx * M,
                         irf_draws + idx * irf_stride, M, p, H, irf_scr);
    }

    write_all(theta_mean, T_eff * D_tot * sizeof(double));
    write_all(theta_var, T_eff * D_tot * sizeof(double));
    write_all(theta0_mean, D_tot * sizeof(double));
    write_all(q_mean, D_tot * sizeof(double));
    write_all(q_draws, n_draws * D_tot * sizeof(double));
    write_all(gamma_mean, D_tot * sizeof(double));
    write_all(h_mean, M * T_eff * sizeof(double));
    write_all(h_var, M * T_eff * sizeof(double));
    write_all(s2eta_draws, n_draws * M * sizeof(double));
    write_all(ll_draws, n_draws * sizeof(double));
    write_all(pw_ll_mean, T_eff * sizeof(double));
    write_all(pw_ll_var, T_eff * sizeof(double));
    write_all(pw_lppd, T_eff * sizeof(double));
    if (n_irf > 0) write_all(irf_draws, n_draws * n_irf * irf_stride * sizeof(double));

    free(irf_dates); free(Y_obs); free(X_lags); free(mu0_flat);
    free(theta_mean); free(theta_var); free(theta0_mean); free(q_mean); free(q_draws);
    free(gamma_mean); free(h_mean); free(h_var); free(s2eta_draws); free(ll_draws);
    free(pw_ll_mean); free(pw_ll_var); free(pw_lppd); free(irf_draws);
    free(ll_mat); free(irf_theta); free(irf_h); free(irf_scr);
    free(X_i); free(y_i); free(u_i); free(h_i); free(theta); free(theta0);
    free(omega); free(q); free(psi); free(aux1); free(aux2);
    free(D); free(E); free(b); free(Ldiag); free(Lsub); free(tmp_dd); free(v);
    free(sv_scr); free(ncp_P); free(ncp_L); free(ncp_r); free(ncp_v); free(ncp_a); free(ncp_z);
}

int main(void) {
    init_tables();
    uint32_t hdr[4];
    read_all(hdr, sizeof(hdr));
    if (hdr[0] != PROTOCOL_MAGIC) return 21;
    switch (hdr[2]) {
        case OP_MATH_SELFTEST: op_math_selftest(); return 0;
        case OP_BAND_PRECISION_SAMPLE: op_band_precision(); return 0;
        case OP_SV_OMORI_SMOOTH: op_sv_omori(); return 0;
        case OP_TVPVAR_FIT: op_tvpvar_fit(); return 0;
        default: return 22;
    }
}
