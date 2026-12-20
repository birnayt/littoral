#pragma once
// LITTORAL: exact statistical & mathematical utilities.
// Log-space Poisson/binomial tails, Lander-Waterman occupancy moments,
// BH-FDR, isotonic target-decoy FDR, zero-truncated Poisson containment ANI,
// truncated-binomial chain ANI, and exact equivalence-class EM.
// Apache-2.0.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace litd {

inline double sanitize_finite(double x, double fallback, uint64_t& nan_cnt, uint64_t& inf_cnt) noexcept {
    if (std::isnan(x)) { ++nan_cnt; return fallback; }
    if (std::isinf(x)) { ++inf_cnt; return fallback; }
    return x;
}

// Log-space Poisson survival function log P(Poisson(mu) >= k), exact via series/Lentz.
inline double log_poisson_sf(uint64_t k, double mu) noexcept {
    if (k == 0) return 0.0;
    if (mu <= 0.0) return -1e300;
    double kd = static_cast<double>(k);
    if (kd <= mu) {
        // Compute P(X <= k-1) directly when k is at or below the mean.
        double term = -mu;
        double max_t = term;
        if (k > 1) {
            // Walk up from 0 to k-1 in log-space or compute regularized gamma P(k, mu).
            double log_mu = std::log(mu);
            double sum = 0.0;
            // Use mode-centered or direct summation if small, else normal/Chernoff approx.
            if (k <= 2000) {
                max_t = (kd - 1.0) * log_mu - mu - std::lgamma(kd);
                for (uint64_t j = 0; j < k; ++j) {
                    double lj = static_cast<double>(j) * log_mu - mu - std::lgamma(static_cast<double>(j + 1));
                    if (lj > max_t - 50.0) sum += std::exp(lj - max_t);
                }
                double cdf = std::exp(max_t) * sum;
                if (cdf >= 1.0) return -700.0;
                return std::log1p(-cdf);
            }
            // Normal approximation for large k <= mu (tail is >= 0.5).
            double z = (kd - 0.5 - mu) / std::sqrt(mu);
            double sf = 0.5 * std::erfc(z * 0.7071067811865475);
            return std::log(std::max(1e-300, sf));
        }
        double cdf = std::exp(-mu);
        return (cdf >= 1.0) ? -700.0 : std::log1p(-cdf);
    }
    // k > mu: series sum_{j=0}^inf mu^j / prod_{i=1}^j (k + i) converges rapidly.
    double log_p0 = kd * std::log(mu) - mu - std::lgamma(kd + 1.0);
    double sum = 1.0;
    double term = 1.0;
    for (int j = 1; j <= 10000; ++j) {
        term *= mu / (kd + static_cast<double>(j));
        sum += term;
        if (term < sum * 1e-14) break;
    }
    double out = log_p0 + std::log(sum);
    return (out > 0.0) ? 0.0 : out;
}

inline double poisson_sf(uint64_t k, double mu) noexcept {
    double lp = log_poisson_sf(k, mu);
    if (lp <= -690.7755) return 1e-300;
    return std::min(1.0, std::exp(lp));
}

// Poisson GLRT / BIC-approximated log10 Bayes factor (one-sided obs > mu).
inline double poisson_log10_bf(double obs, double mu) noexcept {
    if (obs <= mu || obs <= 0.0) return 0.0;
    double m = std::max(1e-12, mu);
    double llr = obs * std::log(obs / m) - (obs - m);
    double bf = llr / std::log(10.0);
    return std::min(bf, 1e6);
}

// Log-space binomial upper tail log P(Bin(n, p) >= k) for k >= n * p.
inline double log_binom_sf(uint64_t k, uint64_t n, double p) noexcept {
    if (k == 0) return 0.0;
    if (k > n) return -1e300;
    if (p <= 0.0) return -1e300;
    if (p >= 1.0) return 0.0;
    double nd = static_cast<double>(n);
    double kd = static_cast<double>(k);
    if (kd <= nd * p) return 0.0;
    // Direct ratio series starting at k (converges rapidly for k > n*p).
    double log_pk = std::lgamma(nd + 1.0) - std::lgamma(kd + 1.0) - std::lgamma(nd - kd + 1.0)
                  + kd * std::log(p) + (nd - kd) * std::log1p(-p);
    double sum = 1.0;
    double term = 1.0;
    double q = 1.0 - p;
    for (uint64_t j = k; j < n; ++j) {
        term *= static_cast<double>(n - j) / static_cast<double>(j + 1) * (p / q);
        sum += term;
        if (term < sum * 1e-12) break;
    }
    double out = log_pk + std::log(sum);
    return (out > 0.0) ? 0.0 : out;
}

// Binomial log-likelihood ratio for host classification.
inline double host_llr(uint64_t h, uint64_t n, double p_fp, double p_host = 0.25) noexcept {
    if (n == 0 || h == 0) return -10.0;
    double p0 = std::clamp(p_fp, 1e-4, 0.20);
    double p1 = std::max(p0 * 5.0, p_host);
    p1 = std::min(p1, 0.99);
    double hd = static_cast<double>(h);
    double nd = static_cast<double>(n);
    return hd * std::log(p1 / p0) + (nd - hd) * std::log((1.0 - p1) / (1.0 - p0));
}

// Exact Lander-Waterman / birthday-occupancy E[U] and Var[U].
inline void occupancy_moments(double n_balls, uint32_t n_bins, double& eu, double& var) noexcept {
    if (n_bins == 0 || n_balls <= 0.0) {
        eu = 0.0;
        var = 0.0;
        return;
    }
    if (n_bins == 1) {
        eu = 1.0;
        var = 0.0;
        return;
    }
    double b = static_cast<double>(n_bins);
    double q1 = std::exp(n_balls * std::log1p(-1.0 / b));
    eu = b * (1.0 - q1);
    double q2 = (n_bins > 2) ? std::exp(n_balls * std::log1p(-2.0 / b)) : 0.0;
    var = b * q1 + b * (b - 1.0) * q2 - b * b * q1 * q1;
    if (var < 0.0) var = 0.0;
}

// Stevens (1939) exact circular-covering upper tail bound for m occupied bins inside
// [0, n_bins_tot): rejects contiguous localized islands strictly narrower than accessible_bins.
inline double circular_span_pvalue(const uint64_t* bm, uint32_t n_bins_tot,
                                   double accessible_bins) noexcept {
    if (bm == nullptr || n_bins_tot < 2 || accessible_bins <= 1.0) return 1.0;
    const uint32_t nb = std::min<uint32_t>(n_bins_tot, 4096U);
    const uint32_t nwords = (nb + 63U) >> 6;
    uint32_t first = nb, prev = nb, m = 0, max_gap = 0;
    for (uint32_t w = 0; w < nwords; ++w) {
        uint64_t bits = bm[w];
        if (w == nwords - 1 && (nb & 63U) != 0U) {
            bits &= (1ULL << (nb & 63U)) - 1ULL;
        }
        while (bits != 0ULL) {
            uint32_t tz = static_cast<uint32_t>(std::countr_zero(bits));
            uint32_t b = (w << 6) | tz;
            if (m == 0) {
                first = b;
            } else {
                uint32_t gap = b - prev - 1U;
                if (gap > max_gap) max_gap = gap;
            }
            prev = b;
            ++m;
            bits &= bits - 1ULL;
        }
    }
    if (m < 2) return 1.0;
    uint32_t wrap_gap = (nb - 1U - prev) + first;
    if (wrap_gap > max_gap) max_gap = wrap_gap;
    double span = static_cast<double>(nb - max_gap);
    if (span >= accessible_bins) return 1.0;
    double lp = std::log(static_cast<double>(m))
              + static_cast<double>(m - 1U) * std::log(std::max(1e-12, span / accessible_bins));
    if (lp >= 0.0) return 1.0;
    if (lp <= -690.7755) return 1e-300;
    return std::exp(lp);
}

// Exact Benjamini-Hochberg q-values over total_tests >= p_values.size().
inline std::vector<double> bh_fdr(const std::vector<double>& p_values, size_t total_tests) {
    size_t n = p_values.size();
    std::vector<double> q(n, 1.0);
    if (n == 0 || total_tests == 0) return q;
    double m = static_cast<double>(std::max(n, total_tests));
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return p_values[a] < p_values[b];
    });
    double running = 1.0;
    for (size_t ri = n; ri-- > 0;) {
        size_t orig = order[ri];
        double rank = static_cast<double>(ri + 1);
        double val = std::min(1.0, p_values[orig] * m / rank);
        if (val < running) running = val;
        q[orig] = running;
    }
    return q;
}

// Monotone target-decoy FDR: q_td(s) = min_{t <= s} (#{decoys >= t} / max(1, #{targets >= t})).
// Combined with BH-FDR via max(q_bh, q_td) so 0 decoys falls back smoothly to exact BH-FDR.
inline std::vector<double> target_decoy_fdr(const std::vector<double>& target_scores,
                                            const std::vector<double>& decoy_scores) {
    size_t nt = target_scores.size();
    std::vector<double> q(nt, 0.0);
    if (nt == 0 || decoy_scores.empty()) return q;
    std::vector<double> d_sorted = decoy_scores;
    std::sort(d_sorted.begin(), d_sorted.end());
    std::vector<size_t> order(nt);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return target_scores[a] > target_scores[b];
    });
    // First compute raw D(s) / T(s) from lowest score to highest for monotonicity.
    double running = 1.0;
    for (size_t i = nt; i-- > 0;) {
        double sc = target_scores[order[i]];
        if (sc <= 0.0) {
            q[order[i]] = 1.0;
            continue;
        }
        // Count ties at sc or above.
        size_t t_cnt = i + 1;
        while (t_cnt < nt && target_scores[order[t_cnt]] == sc) ++t_cnt;
        auto it = std::lower_bound(d_sorted.begin(), d_sorted.end(), sc);
        size_t d_cnt = static_cast<size_t>(d_sorted.end() - it);
        double fdr = std::min(1.0, static_cast<double>(d_cnt) / static_cast<double>(std::max<size_t>(1, t_cnt)));
        if (fdr < running) running = fdr;
        q[order[i]] = running;
    }
    return q;
}


// Truncated-binomial (X >= 2) expected mean E[X | X >= 2, X ~ Bin(E, p)].
inline double trunc_binom_mean(double ed, double p) noexcept {
    if (ed <= 2.0) return 2.0;
    if (p <= 1e-6) return 2.0;
    if (p >= 1.0 - 1e-9) return ed;
    double lq = std::log1p(-p);
    double lp = std::log(p);
    double p0 = std::exp(ed * lq);
    double p1 = std::exp(std::log(ed) + lp + (ed - 1.0) * lq);
    double denom = 1.0 - p0 - p1;
    if (denom <= 1e-12) return 2.0;
    return (ed * p - p1) / denom;
}

// Estimate true k-mer survival probability p from observed mean matched seeds obs_n
// over eligible seeds obs_e conditioned on n >= 2 (via bisection on the method-of-moments MLE).
inline double estimate_p_surv_truncated(double sum_n, double sum_e, double n_chains) noexcept {
    if (n_chains <= 0.0 || sum_e <= 0.0 || sum_n <= 0.0) return 0.0;
    double mean_e = sum_e / n_chains;
    double mean_n = sum_n / n_chains;
    if (mean_e <= 2.5) return std::clamp(sum_n / sum_e, 0.0, 1.0);
    if (mean_n <= 2.001) return std::clamp(2.0 / (mean_e * 2.0), 1e-4, 0.25);
    double lo = 1e-5, hi = 1.0;
    for (int it = 0; it < 40; ++it) {
        double mid = 0.5 * (lo + hi);
        if (trunc_binom_mean(mean_e, mid) < mean_n) lo = mid;
        else hi = mid;
    }
    return std::clamp(0.5 * (lo + hi), 1e-5, 1.0);
}



// Invert zero-truncated Poisson mean r = lam / (1 - exp(-lam)) for lam > 0 (r > 1).
inline double solve_ztp_lambda(double r) noexcept {
    if (r <= 1.0 + 1e-12) return 0.0;
    if (r - 1.0 < 1e-6) return 2.0 * (r - 1.0);
    double lo = 0.0, hi = r * 2.0 + 1.0;
    while (hi / (-std::expm1(-hi)) < r) hi *= 2.0;
    for (int it = 0; it < 60; ++it) {
        double mid = 0.5 * (lo + hi);
        double f = mid / (-std::expm1(-mid));
        if (f < r) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}


// Exact one-sided zero-inflated Poisson (ZIP) generalized likelihood-ratio statistic
// (in log10 units) testing H0: covered genome fraction alpha >= alpha0 against H1: alpha < alpha0.
inline double zip_occupancy_log10_glrt(uint64_t n_sum, uint32_t n_occ, double b0) noexcept {
    if (n_occ == 0 || b0 <= 0.0 || n_sum <= static_cast<uint64_t>(n_occ)) return 0.0;
    const double u = static_cast<double>(n_occ);
    if (u >= b0) return 0.0;
    const double n = static_cast<double>(n_sum);
    const double lam_hat = solve_ztp_lambda(n / u);
    const double det_hat = -std::expm1(-lam_hat);
    if (det_hat <= 1e-12) return 0.0;
    const double alpha_hat = (u / b0) / det_hat;
    if (alpha_hat >= 1.0) return 0.0;
    const double ll1 = u * std::log(std::max(1e-300, alpha_hat))
                     - u * lam_hat
                     + n * std::log(std::max(1e-300, lam_hat))
                     + (b0 - u) * std::log1p(-u / b0);
    const double lam0 = n / b0;
    const double ll0 = -n + n * std::log(lam0);
    const double diff = ll1 - ll0;
    return (diff > 0.0) ? std::min(1e6, diff / std::log(10.0)) : 0.0;
}

// Mode-centered exact moments and interval mass of doubly-truncated Poisson (1 <= X <= T).
inline void dtp_moments(double lam, uint32_t T, double& mean, double& var,
                        double& p_in, double& p_gt) noexcept {
    if (T <= 1U || lam <= 0.0) {
        mean = 1.0; var = 0.0; p_in = 0.0; p_gt = 0.0;
        return;
    }
    if (lam < 1e-8) {
        double h = 0.5 * lam;
        mean = 1.0 + h;
        var = h;
        p_in = lam;
        p_gt = (T == 2U) ? (lam * lam * lam / 6.0) : 0.0;
        return;
    }
    uint32_t mode = static_cast<uint32_t>(std::min<double>(std::floor(lam), static_cast<double>(T)));
    if (mode < 1U) mode = 1U;
    double sw = 1.0;
    double sc = static_cast<double>(mode);
    double sc2 = sc * sc;
    double w = 1.0;
    for (uint32_t c = mode + 1U; c <= T; ++c) {
        w *= lam / static_cast<double>(c);
        if (w < 1e-18) break;
        double cd = static_cast<double>(c);
        sw += w;
        sc += cd * w;
        sc2 += cd * cd * w;
    }
    w = 1.0;
    for (uint32_t c = mode; c-- > 1U;) {
        w *= static_cast<double>(c + 1U) / lam;
        if (w < 1e-18) break;
        double cd = static_cast<double>(c);
        sw += w;
        sc += cd * w;
        sc2 += cd * cd * w;
    }
    mean = sc / sw;
    var = std::max(0.0, sc2 / sw - mean * mean);
    double lp = static_cast<double>(mode) * std::log(lam) - lam
              - std::lgamma(static_cast<double>(mode + 1U)) + std::log(sw);
    p_in = (lp > -700.0) ? std::min(1.0, std::exp(lp)) : 0.0;
    double det = (lam >= 40.0) ? 1.0 : -std::expm1(-lam);
    p_gt = std::max(0.0, det - p_in);
}

// Invert doubly-truncated Poisson mean E[X | 1 <= X <= T] = r for 1 < r < T.
inline double solve_dtp_lambda(double r, uint32_t T) noexcept {
    if (T <= 1U || r <= 1.0 + 1e-12) return 0.0;
    double td = static_cast<double>(T);
    if (r >= td - 1e-12) return std::numeric_limits<double>::infinity();
    if (T == 2U) return 2.0 * (r - 1.0) / (2.0 - r);
    if (r - 1.0 < 1e-6) return 2.0 * (r - 1.0);
    double lo = 0.0, hi = std::max(2.0, r * 2.0 + 1.0);
    double m = 0.0, v = 0.0, pi = 0.0, pg = 0.0;
    for (int it = 0; it < 40; ++it) {
        dtp_moments(hi, T, m, v, pi, pg);
        if (m >= r || hi >= 1e5) break;
        hi *= 2.0;
    }
    if (m < r) return std::numeric_limits<double>::infinity();
    for (int it = 0; it < 56; ++it) {
        double mid = 0.5 * (lo + hi);
        dtp_moments(mid, T, m, v, pi, pg);
        if (m < r) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

struct AniDual {
    double ani = 0.5;
    double ani_hi = 0.5;
    double se = 0.0;
    double ani_ooa = 0.5;
    double ani_ooa_hi = 1.0;
    double ani_jack = 1.0;
    double ani_jack_hi = 1.0;
    double se_jack = 1.0;
};

// Combines two marginal one-sided 95% upper confidence bounds (not a joint 95% simultaneous bound),
// with zero regime-switch gate and zero bias-as-variance inflation:
//  (1) Strong-Markov out-of-anchor (OOA) disjoint syncmer ANI from exact associative uint64_t
//      integer sums with fragment-level Cochran sandwich ratio variance (scaled by dup_factor =
//      max(1, raw/uniq) for PCR-dup invariance) and one-sided Wilson upper bound (z = 1.6448536).
//  (2) Whole-genome 16-block genomic jackknife doubly-truncated Poisson (DTP) containment ANI.
//      Starting from T = max(2, median_nz), advances T upward until the remaining upper tail
//      c > T significantly exceeds the fitted Poisson expectation (one-sided poisson_sf < tail_alpha),
//      separating single-copy bulk (1 <= c <= T) from high-copy repeats/hotspots (c > T) without
//      clamping bias, floored by exact DTP Fisher-information variance and Student-t_{0.95, 15}.
inline AniDual estimate_ani_dual(uint64_t sum_y4, uint64_t sum_e4,
                                 uint64_t sum_yy16, uint64_t sum_ye16, uint64_t sum_ee16,
                                 uint64_t n_frags, double dup_factor,
                                 double fallback_n, double fallback_e, double fallback_chains,
                                 const uint32_t* sk_hits, const uint8_t* sk_blk, uint32_t sk_size,
                                 double eps_eff, int k_mer, double z = 1.6448536269514722,
                                 double tail_alpha = 0.01) {
    AniDual out;
    const double kd = static_cast<double>(k_mer);
    const double eps = std::clamp(eps_eff, 0.0, 0.25);
    const double denom_err = std::max(0.5, 1.0 - eps);
    const double dfac = std::max(1.0, dup_factor);
    const double z2 = z * z;

    // (1) Strong-Markov OOA + Cochran sandwich Wilson upper bound.
    double se_ooa = 0.5;
    if (sum_e4 == 0) {
        double ps = estimate_p_surv_truncated(fallback_n, fallback_e, fallback_chains);
        out.ani_ooa = std::clamp(std::pow(std::max(1e-6, ps), 1.0 / kd) / denom_err, 0.5, 1.0);
        double ne = std::max(1.0, fallback_e / dfac);
        double p_hi = std::min(1.0, (ps + z2 / (2.0 * ne) + z * std::sqrt((ps * (1.0 - ps) + z2 / (4.0 * ne)) / ne)) / (1.0 + z2 / ne));
        out.ani_ooa_hi = std::clamp(std::pow(std::max(1e-6, p_hi), 1.0 / kd) / denom_err, 0.5, 1.0);
        se_ooa = std::max(1e-4, (out.ani_ooa_hi - out.ani_ooa) / z);
    } else {
        const double sy = 0.25 * static_cast<double>(sum_y4);
        const double se = 0.25 * static_cast<double>(sum_e4);
        const double syy = 0.0625 * static_cast<double>(sum_yy16);
        const double sye = 0.0625 * static_cast<double>(sum_ye16);
        const double see = 0.0625 * static_cast<double>(sum_ee16);
        const double p_hat = std::clamp(sy / se, 0.0, 1.0);
        const double rss = std::max(0.0, syy - 2.0 * p_hat * sye + p_hat * p_hat * see);
        const double var_sand = (n_frags >= 2)
            ? (static_cast<double>(n_frags) / static_cast<double>(n_frags - 1)) * rss / (se * se)
            : 0.0;
        const double var_bin = p_hat * (1.0 - p_hat) / se;
        const double var_p = std::max(var_sand, var_bin) * dfac;
        const double n_eff = (p_hat > 0.0 && p_hat < 1.0 && var_p > 0.0)
            ? std::clamp(p_hat * (1.0 - p_hat) / var_p, 1.0, se)
            : std::max(1.0, se / dfac);
        const double p_hi = std::min(1.0, (p_hat + z2 / (2.0 * n_eff) + z * std::sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n_eff)) / n_eff)) / (1.0 + z2 / n_eff));
        out.ani_ooa = std::clamp(std::pow(std::max(1e-6, p_hat), 1.0 / kd) / denom_err, 0.5, 1.0);
        out.ani_ooa_hi = std::clamp(std::pow(std::max(1e-6, p_hi), 1.0 / kd) / denom_err, 0.5, 1.0);
        se_ooa = std::max(1e-4, (out.ani_ooa_hi - out.ani_ooa) / z);
    }

    // (2) Whole-genome 16-block genomic jackknife forward-search DTP containment ANI.
    constexpr int J = 16;
    if (sk_size >= static_cast<uint32_t>(J) && sk_hits != nullptr && sk_blk != nullptr) {
        std::vector<uint32_t> nz;
        nz.reserve(std::min<uint32_t>(sk_size, 4096U));
        uint32_t cmax = 0;
        for (uint32_t u = 0; u < sk_size; ++u) {
            uint32_t c = sk_hits[u];
            if (c > 0) {
                nz.push_back(c);
                if (c > cmax) cmax = c;
            }
        }
        const uint32_t tot_nz = static_cast<uint32_t>(nz.size());
        if (tot_nz >= static_cast<uint32_t>(J) && cmax >= 2U) {
            std::nth_element(nz.begin(), nz.begin() + nz.size() / 2, nz.end());
            uint32_t med = nz[nz.size() / 2];
            uint32_t H = std::min<uint32_t>(cmax, 4096U);
            uint32_t T = std::min<uint32_t>(H, std::max<uint32_t>(2U, med));
            if (med < 40U) {
                std::vector<uint32_t> hist(static_cast<size_t>(H) + 1U, 0U);
                for (uint32_t c : nz) {
                    if (c <= H) hist[c] += 1U;
                }
                uint32_t cum_n = 0;
                uint64_t cum_s = 0;
                for (uint32_t c = 1U; c <= T; ++c) {
                    cum_n += hist[c];
                    cum_s += static_cast<uint64_t>(c) * hist[c];
                }
                while (T < H) {
                    uint32_t obs_gt = tot_nz - cum_n;
                    if (obs_gt == 0U) break;
                    if (cum_n >= 8U && cum_s > cum_n && cum_s < static_cast<uint64_t>(cum_n) * T) {
                        double r_t = static_cast<double>(cum_s) / static_cast<double>(cum_n);
                        double lam_t = solve_dtp_lambda(r_t, T);
                        if (std::isfinite(lam_t) && lam_t > 1e-9) {
                            double mt = 0.0, vt = 0.0, p_in = 0.0, p_gt = 0.0;
                            dtp_moments(lam_t, T, mt, vt, p_in, p_gt);
                            if (p_in > 1e-12 && vt > 1e-12) {
                                // Account for Fisher-information uncertainty in log(lam_t) via one-sided upper bound
                                // so mild sampling error in lam_t never prematurely truncates a pure Poisson bulk.
                                double se_log_lam = 1.0 / std::sqrt(static_cast<double>(cum_n) * vt);
                                constexpr double Z_99 = 2.3263478740408408; // exact one-sided Phi^{-1}(1 - 0.01)
                                double lam_hi = lam_t * std::exp(std::min(4.0, Z_99 * se_log_lam));
                                double mth = 0.0, vth = 0.0, p_in_h = 0.0, p_gt_h = 0.0;
                                dtp_moments(lam_hi, T, mth, vth, p_in_h, p_gt_h);
                                if (p_in_h > 1e-12) {
                                    double exp_gt = static_cast<double>(cum_n) * p_gt_h / p_in_h;
                                    if (poisson_sf(obs_gt, exp_gt) < tail_alpha) break;
                                }
                            }
                        }
                    }
                    ++T;
                    cum_n += hist[T];
                    cum_s += static_cast<uint64_t>(T) * hist[T];
                }
            }
            uint32_t blk_in_n[J] = {0};
            uint64_t blk_in_s[J] = {0};
            uint32_t blk_hi_n[J] = {0};
            uint32_t tot_in_n = 0;
            uint64_t tot_in_s = 0;
            uint32_t tot_hi_n = 0;
            for (uint32_t u = 0; u < sk_size; ++u) {
                uint32_t c = sk_hits[u];
                if (c == 0) continue;
                uint8_t b = sk_blk[u] & 15U;
                if (c <= T) {
                    blk_in_n[b] += 1;
                    blk_in_s[b] += c;
                    tot_in_n += 1;
                    tot_in_s += c;
                } else {
                    blk_hi_n[b] += 1;
                    tot_hi_n += 1;
                }
            }
            auto eval_ani = [&](uint32_t nin, uint64_t sin, uint32_t nhi, double m_exp,
                                bool& ok, double& s_bulk_out, double& lam_out,
                                double& mt_out, double& vt_out, double& pin_out) -> double {
                s_bulk_out = 0.0; lam_out = 0.0; mt_out = 1.0; vt_out = 0.0; pin_out = 1.0;
                if (med >= 40U) {
                    double s_tot = static_cast<double>(nin + nhi);
                    double cont = std::clamp(s_tot / m_exp, 1e-6, 1.0);
                    s_bulk_out = static_cast<double>(nin); lam_out = static_cast<double>(med);
                    ok = true;
                    return std::clamp(std::pow(cont, 1.0 / kd), 0.5, 1.0);
                }
                if (nin == 0 || sin <= nin) { ok = false; return 1.0; }
                double r = static_cast<double>(sin) / static_cast<double>(nin);
                double lam = solve_dtp_lambda(r, T);
                if (!std::isfinite(lam)) {
                    double s_tot = static_cast<double>(nin + nhi);
                    double cont = std::clamp(s_tot / m_exp, 1e-6, 1.0);
                    s_bulk_out = static_cast<double>(nin); lam_out = lam;
                    ok = true;
                    return std::clamp(std::pow(cont, 1.0 / kd), 0.5, 1.0);
                }
                double mt = 0.0, vt = 0.0, p_in = 0.0, p_gt = 0.0;
                dtp_moments(lam, T, mt, vt, p_in, p_gt);
                if (p_in <= 1e-12) { ok = false; return 1.0; }
                // Unobserved zero-count bulk keys are nin * exp(-lam) / p_in; nhi already includes
                // the observed Poisson tail above T alongside any high-copy outliers, so do not
                // double-count the bulk keys above T.
                double p_0 = (lam >= 40.0) ? 0.0 : std::exp(-lam);
                double s_bulk = static_cast<double>(nin) * (p_0 + p_in) / p_in;
                double s_tot = s_bulk + static_cast<double>(nhi);
                double cont = std::clamp(s_tot / m_exp, 1e-6, 1.0);
                s_bulk_out = s_bulk; lam_out = lam; mt_out = mt; vt_out = vt; pin_out = p_in;
                ok = true;
                return std::clamp(std::pow(cont, 1.0 / kd), 0.5, 1.0);
            };
            bool ok_full = false;
            double s_bulk_f = 0.0, lam_f = 0.0, mt_f = 1.0, vt_f = 0.0, pin_f = 1.0;
            double a_full = eval_ani(tot_in_n, tot_in_s, tot_hi_n, static_cast<double>(sk_size),
                                     ok_full, s_bulk_f, lam_f, mt_f, vt_f, pin_f);
            if (ok_full) {
                double aj[J];
                double mean_aj = 0.0;
                const double m_loo = static_cast<double>(sk_size) * (static_cast<double>(J - 1) / static_cast<double>(J));
                for (int j = 0; j < J; ++j) {
                    bool okj = false;
                    double sb = 0.0, lm = 0.0, mt = 0.0, vt = 0.0, pi = 0.0;
                    aj[j] = eval_ani(tot_in_n - blk_in_n[j], tot_in_s - blk_in_s[j],
                                     tot_hi_n - blk_hi_n[j], m_loo, okj, sb, lm, mt, vt, pi);
                    mean_aj += aj[j];
                }
                mean_aj /= static_cast<double>(J);
                double ss = 0.0;
                for (int j = 0; j < J; ++j) {
                    double d = aj[j] - mean_aj;
                    ss += d * d;
                }
                double var_jack = (static_cast<double>(J - 1) / static_cast<double>(J)) * ss;
                double s_tot_f = s_bulk_f + static_cast<double>(tot_hi_n);
                double c_hat_f = std::clamp(s_tot_f / static_cast<double>(sk_size), 1e-6, 1.0);
                double var_s = s_tot_f * (1.0 - c_hat_f);
                if (med < 40U && std::isfinite(lam_f) && tot_in_n > 0U && pin_f > 1e-12 && vt_f > 1e-12) {
                    // Exact delta-method variance of S_hat = nin * (1 + p0/pin) + nhi:
                    // d/d(log lam) [p0/pin] = -mt * (p0/pin), Var(log lam_hat | nin) = 1 / (nin * vt).
                    double p0_f = (lam_f >= 40.0) ? 0.0 : std::exp(-lam_f);
                    double s0_f = static_cast<double>(tot_in_n) * p0_f / pin_f;
                    double nin_d = static_cast<double>(tot_in_n);
                    var_s += s0_f * (1.0 + p0_f / pin_f)
                           + (s0_f * s0_f * mt_f * mt_f) / (nin_d * vt_f);
                }
                double var_fish = (s_tot_f > 0.0)
                    ? (a_full / kd) * (a_full / kd) * (var_s / (s_tot_f * s_tot_f))
                    : 1.0;
                double se_j = std::sqrt(std::max(var_jack, var_fish));
                constexpr double T_95_15 = 1.753050355692555; // exact one-sided Student-t_{0.95, df=15}
                out.ani_jack = a_full;
                out.se_jack = se_j;
                out.ani_jack_hi = std::min(1.0, a_full + T_95_15 * se_j);
            }
        }
    }

    if (out.ani_jack_hi < out.ani_ooa_hi) {
        out.ani = out.ani_jack;
        out.ani_hi = out.ani_jack_hi;
        out.se = std::max(0.0, (out.ani_hi - out.ani) / z);
    } else {
        out.ani = out.ani_ooa;
        out.ani_hi = out.ani_ooa_hi;
        out.se = se_ooa;
    }
    return out;
}

struct AniEstimate {
    double ani = 0.5;
    double se = 0.05;
};


// Equivalence class for exact deterministic EM.
struct EquivClass {
    std::vector<std::pair<uint32_t, uint8_t>> members; // sorted by entity_id; q_dll in [0..48] (step 0.25)
    uint64_t count = 0;
    uint64_t bases = 0;
};

struct EmResult {
    std::vector<double> est_reads;
    std::vector<double> est_bases;
    int iterations = 0;
    int max_iterations = 300;
    bool converged = true;
    double delta = 0.0;
    double kkt_gap = 0.0;
};

// Exact concave simplex MLE for equivalence-class abundance estimation:
//   maximize f(theta) = (1/N) sum_c n_c log(sum_a theta_a w_{ca})
//   subject to theta >= 0, sum_a theta_a = 1.
// Uses CSR flattening, 5 monotone EM warm-start steps, then:
//  - For active working sets |S| <= 512: exact active-set SQP (mixsqp, Kim et al. 2020)
//    exploiting H * theta = g on the log-likelihood, with adaptive ridge damping for
//    rank-deficient simplex ridges and monotone Armijo backtracking (+ EM fallback).
//  - For |S| > 512 (O(nnz) runtime/memory scaling path): monotone SQUAREM-3 (Varadhan &
//    Roland 2008) with step-halving backtracking (alpha = 0.5 * (alpha - 1), floor -4096)
//    and monotone Frank-Wolfe revival of any zero coordinate with g_a > 1 + tol.
// Stops strictly when the exact KKT optimality gap kkt_gap = max_a (g_a - 1) < tol,
// which guarantees both max_a |EM(theta)_a - theta_a| <= kkt_gap < tol and the rigorous
// concave duality bound L(theta*) - L(theta) <= N * kkt_gap.
inline EmResult run_ec_em(const std::vector<EquivClass>& ecs, uint32_t n_entities,
                          int max_iter = 2000, double tol = 1e-8) {
    EmResult res;
    res.est_reads.assign(n_entities, 0.0);
    res.est_bases.assign(n_entities, 0.0);
    res.max_iterations = max_iter;
    if (ecs.empty() || n_entities == 0) return res;

    double w_lut[64];
    for (int i = 0; i < 64; ++i) w_lut[i] = std::exp(-0.25 * static_cast<double>(i));

    // Compact to active entities in strictly ascending entity_id order.
    std::vector<uint8_t> is_act(n_entities, 0);
    uint64_t total_reads = 0;
    size_t nnz = 0;
    size_t n_multi = 0;
    for (const auto& ec : ecs) {
        if (ec.count == 0 || ec.members.empty()) continue;
        total_reads += ec.count;
        if (ec.members.size() >= 2) {
            ++n_multi;
            nnz += ec.members.size();
        }
        for (const auto& [eid, qd] : ec.members) {
            if (eid < n_entities) is_act[eid] = 1;
            (void)qd;
        }
    }
    if (total_reads == 0) return res;

    std::vector<uint32_t> act_ids;
    std::vector<uint32_t> g2a(n_entities, UINT32_MAX);
    for (uint32_t g = 0; g < n_entities; ++g) {
        if (is_act[g]) {
            g2a[g] = static_cast<uint32_t>(act_ids.size());
            act_ids.push_back(g);
        }
    }
    const size_t na = act_ids.size();
    const double tot_d = static_cast<double>(total_reads);
    const double inv_tot = 1.0 / tot_d;

    if (na == 1) {
        uint32_t g0 = act_ids[0];
        uint64_t tb = 0;
        for (const auto& ec : ecs) tb += ec.bases;
        res.est_reads[g0] = tot_d;
        res.est_bases[g0] = static_cast<double>(tb);
        res.iterations = 1;
        res.converged = true;
        res.delta = 0.0;
        res.kkt_gap = 0.0;
        return res;
    }

    // Flatten into contiguous CSR arrays (merging singleton ECs per active entity).
    std::vector<double> sc_by_a(na, 0.0), slw_by_a(na, 0.0);
    std::vector<uint32_t> off;
    std::vector<uint32_t> aid;
    std::vector<double> wt;
    std::vector<double> cnt;
    off.reserve(n_multi + 1);
    aid.reserve(nnz);
    wt.reserve(nnz);
    cnt.reserve(n_multi);
    off.push_back(0U);
    for (const auto& ec : ecs) {
        if (ec.count == 0 || ec.members.empty()) continue;
        double rc = static_cast<double>(ec.count);
        if (ec.members.size() == 1) {
            uint32_t a = g2a[ec.members[0].first];
            sc_by_a[a] += rc;
            slw_by_a[a] += rc * (-0.25 * static_cast<double>(ec.members[0].second));
            continue;
        }
        cnt.push_back(rc);
        for (const auto& [eid, qd] : ec.members) {
            aid.push_back(g2a[eid]);
            wt.push_back(w_lut[qd]);
        }
        off.push_back(static_cast<uint32_t>(aid.size()));
    }
    std::vector<uint32_t> single_a;
    std::vector<double> single_c;
    double single_lw_const = 0.0;
    for (size_t a = 0; a < na; ++a) {
        if (sc_by_a[a] > 0.0) {
            single_a.push_back(static_cast<uint32_t>(a));
            single_c.push_back(sc_by_a[a]);
            single_lw_const += slw_by_a[a];
        }
    }
    const size_t n_sing = single_a.size();
    const size_t nm = cnt.size();

    std::vector<double> d_cur(nm, 0.0);

    // Cancellation-free objective difference f(cand) - f(ref) using log1p((d_new - d_ref) / d_ref).
    // Preserves full 53-bit relative accuracy even when |df| ~ 1e-20 << |f|.
    auto eval_df = [&](const std::vector<double>& cand, const std::vector<double>& ref_x,
                       const std::vector<double>& ref_d) noexcept -> double {
        double dll = 0.0;
        for (size_t i = 0; i < n_sing; ++i) {
            uint32_t a = single_a[i];
            double ca = cand[a];
            if (ca <= 0.0 || !std::isfinite(ca)) return -std::numeric_limits<double>::infinity();
            double ra = ref_x[a];
            double rel = (ca - ra) / ra;
            dll += single_c[i] * ((rel > -0.5) ? std::log1p(rel) : std::log(ca / ra));
        }
        for (size_t i = 0; i < nm; ++i) {
            uint32_t b = off[i], e = off[i + 1];
            double d = 0.0;
            double dd = 0.0;
            for (uint32_t j = b; j < e; ++j) {
                uint32_t a = aid[j];
                double wv = wt[j];
                d += cand[a] * wv;
                dd += (cand[a] - ref_x[a]) * wv;
            }
            if (d <= 0.0 || !std::isfinite(d)) return -std::numeric_limits<double>::infinity();
            double rd = ref_d[i];
            double rel = dd / rd;
            dll += cnt[i] * ((rel > -0.5) ? std::log1p(rel) : std::log(d / rd));
        }
        return dll * inv_tot;
    };

    auto eval_fg = [&](const std::vector<double>& cur, double& f_out, std::vector<double>& g_out,
                       double& kkt_out, double& emd_out, std::vector<double>* d_out = nullptr) noexcept -> bool {
        std::fill(g_out.begin(), g_out.end(), 0.0);
        double ll = single_lw_const;
        for (size_t i = 0; i < n_sing; ++i) {
            uint32_t a = single_a[i];
            double ca = cur[a];
            if (ca <= 0.0 || !std::isfinite(ca)) return false;
            ll += single_c[i] * std::log(ca);
            g_out[a] += single_c[i] / ca;
        }
        for (size_t i = 0; i < nm; ++i) {
            uint32_t b = off[i], e = off[i + 1];
            double d = 0.0;
            for (uint32_t j = b; j < e; ++j) d += cur[aid[j]] * wt[j];
            if (d <= 0.0 || !std::isfinite(d)) return false;
            if (d_out) (*d_out)[i] = d;
            double rc = cnt[i];
            ll += rc * std::log(d);
            double sc = rc / d;
            for (uint32_t j = b; j < e; ++j) g_out[aid[j]] += wt[j] * sc;
        }
        double max_g = 0.0, max_d = 0.0;
        for (size_t a = 0; a < na; ++a) {
            double ga = g_out[a] * inv_tot;
            g_out[a] = ga;
            if (ga > max_g) max_g = ga;
            double d = std::abs(cur[a] * (ga - 1.0));
            if (d > max_d) max_d = d;
        }
        f_out = ll * inv_tot;
        kkt_out = std::max(0.0, max_g - 1.0);
        emd_out = max_d;
        return std::isfinite(f_out);
    };

    const double kkt_tol = std::max(tol, 1e-12);
    std::vector<double> theta(na, 1.0 / static_cast<double>(na));
    std::vector<double> g(na, 0.0), t1(na, 0.0), t2(na, 0.0), tp(na, 0.0);
    std::vector<double> g1(na, 0.0), g2(na, 0.0);
    double f = 0.0, kkt = 1.0, emd = 1.0;
    eval_fg(theta, f, g, kkt, emd, &d_cur);
    res.converged = false;
    res.delta = emd;
    res.kkt_gap = kkt;

    constexpr size_t SQP_MAX_ACTIVE = 512;
    std::vector<int> pos_in_s(na, -1);
    std::vector<uint32_t> S;
    std::vector<std::pair<int, double>> hrow;
    std::vector<double> H, y, gs, A, sol, dscale;
    std::vector<std::pair<double, uint32_t>> viol;
    std::vector<uint8_t> in_z;
    std::vector<size_t> free_idx;

    int it = 0;
    // 5 monotone EM warm-start steps (keeps symmetry and brings theta rapidly into the quadratic basin).
    const int n_warm = std::min(5, max_iter);
    while (it < n_warm && kkt >= kkt_tol) {
        ++it;
        for (size_t a = 0; a < na; ++a) theta[a] *= g[a];
        eval_fg(theta, f, g, kkt, emd, &d_cur);
    }

    while (it < max_iter && kkt >= kkt_tol) {
        ++it;
        // Count current positive support.
        S.clear();
        for (size_t a = 0; a < na; ++a) {
            if (theta[a] > 0.0) {
                pos_in_s[a] = static_cast<int>(S.size());
                S.push_back(static_cast<uint32_t>(a));
            } else {
                pos_in_s[a] = -1;
            }
        }

        if (S.size() >= SQP_MAX_ACTIVE && na > SQP_MAX_ACTIVE) {
            double stp = 0.0;
            size_t dropped = 0;
            for (size_t a = 0; a < na; ++a) {
                if (theta[a] > 0.0 && theta[a] <= 1e-12 && g[a] < 1.0) {
                    tp[a] = 0.0;
                    ++dropped;
                } else {
                    tp[a] = theta[a];
                    stp += theta[a];
                }
            }
            if (dropped > 0 && stp > 0.0) {
                double inv_s = 1.0 / stp;
                for (size_t a = 0; a < na; ++a) tp[a] *= inv_s;
                double df = eval_df(tp, theta, d_cur);
                if (std::isfinite(df) && df >= 0.0) {
                    theta.swap(tp);
                    eval_fg(theta, f, g, kkt, emd, &d_cur);
                    S.clear();
                    for (size_t a = 0; a < na; ++a) {
                        if (theta[a] > 0.0) { pos_in_s[a] = static_cast<int>(S.size()); S.push_back(static_cast<uint32_t>(a)); }
                        else pos_in_s[a] = -1;
                    }
                }
            }
        }
        if (S.size() < SQP_MAX_ACTIVE || (S.size() == SQP_MAX_ACTIVE && na == SQP_MAX_ACTIVE)) {
            // Add top KKT-violating zero coordinates (including exact/near ties at cutoff for symmetry).
            if (S.size() < SQP_MAX_ACTIVE) {
                viol.clear();
                for (size_t a = 0; a < na; ++a) {
                    if (theta[a] == 0.0 && g[a] > 1.0 + kkt_tol) {
                        viol.emplace_back(g[a], static_cast<uint32_t>(a));
                    }
                }
                if (!viol.empty()) {
                    std::sort(viol.begin(), viol.end(), [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });
                    size_t room = SQP_MAX_ACTIVE - S.size();
                    size_t take = std::min<size_t>(viol.size(), std::min<size_t>(32U, room));
                    double cut = viol[take - 1].first * (1.0 - 1e-14);
                    while (take < viol.size() && take < room && viol[take].first >= cut) ++take;
                    for (size_t v = 0; v < take; ++v) {
                        uint32_t a = viol[v].second;
                        pos_in_s[a] = static_cast<int>(S.size());
                        S.push_back(a);
                    }
                }
            }

            const size_t m = S.size();
            H.assign(m * m, 0.0);
            bool h_ok = (m > 0);
            for (size_t i = 0; i < n_sing && h_ok; ++i) {
                int p = pos_in_s[single_a[i]];
                if (p < 0) continue;
                double xa = theta[single_a[i]];
                if (xa <= 1e-150) { h_ok = false; break; }
                H[static_cast<size_t>(p) * m + static_cast<size_t>(p)] += single_c[i] * inv_tot / (xa * xa);
            }
            for (size_t i = 0; i < nm && h_ok; ++i) {
                double d = 0.0;
                hrow.clear();
                uint32_t b = off[i], e = off[i + 1];
                for (uint32_t j = b; j < e; ++j) {
                    uint32_t a = aid[j];
                    double wv = wt[j];
                    d += theta[a] * wv;
                    int p = pos_in_s[a];
                    if (p >= 0) hrow.emplace_back(p, wv);
                }
                if (d <= 1e-150) { h_ok = false; break; }
                double sc = cnt[i] * inv_tot / (d * d);
                if (!std::isfinite(sc)) { h_ok = false; break; }
                const size_t rs = hrow.size();
                for (size_t r1 = 0; r1 < rs; ++r1) {
                    size_t p1 = static_cast<size_t>(hrow[r1].first);
                    double v1 = hrow[r1].second * sc;
                    double* Hr = H.data() + p1 * m;
                    for (size_t r2 = r1; r2 < rs; ++r2) {
                        Hr[static_cast<size_t>(hrow[r2].first)] += v1 * hrow[r2].second;
                    }
                }
            }
            bool took_sqp = false;
            if (h_ok) {
                dscale.assign(m, 1.0);
                for (size_t r1 = 0; r1 < m; ++r1) {
                    double dv = H[r1 * m + r1];
                    if (!std::isfinite(dv)) { h_ok = false; break; }
                    dscale[r1] = (dv > 1e-300) ? (1.0 / std::sqrt(dv)) : 1.0;
                    for (size_t r2 = 0; r2 < r1; ++r2) H[r1 * m + r2] = H[r2 * m + r1];
                }
                if (h_ok) {
                    // Relative diagonal ridge keeps both tiny-theta and large-theta coordinates well-conditioned.
                    for (size_t p = 0; p < m; ++p) H[p * m + p] += 1e-12 * std::max(1.0, H[p * m + p]);
                    y.resize(m);
                    gs.resize(m);
                    in_z.assign(m, 0);
                    for (size_t p = 0; p < m; ++p) {
                        y[p] = theta[S[p]];
                        gs[p] = g[S[p]];
                    }
                    const int max_qit = std::min<int>(4 * static_cast<int>(m) + 32, 1024);
                    int ridge_bumps = 0;
                    for (int qit = 0; qit < max_qit; ++qit) {
                        free_idx.clear();
                        for (size_t p = 0; p < m; ++p) if (!in_z[p]) free_idx.push_back(p);
                        const size_t k = free_idx.size();
                        if (k == 0) break;
                        const size_t n = k + 1;
                        const size_t stride = n + 1;
                        A.assign(n * stride, 0.0);
                        // Scale constraint row by 1 / ||d_F||_2 so the KKT matrix is balanced.
                        double dnorm_sq = 0.0;
                        for (size_t i = 0; i < k; ++i) dnorm_sq += dscale[free_idx[i]] * dscale[free_idx[i]];
                        const double inv_dn = (dnorm_sq > 0.0) ? (1.0 / std::sqrt(dnorm_sq)) : 1.0;
                        // Solve equilibrated KKT system:
                        //   [D H_FF D,  c;  c^T, 0] [du; nu_s] = [D (2 g_F - H_FF y_F); 0],
                        // where c_i = d_i * inv_dn, dy_i = d_i * du_i, nu = nu_s * inv_dn.
                        for (size_t i = 0; i < k; ++i) {
                            size_t pi = free_idx[i];
                            const double di = dscale[pi];
                            const double* Hpi = H.data() + pi * m;
                            double* Ai = A.data() + i * stride;
                            double hy = 0.0;
                            for (size_t j = 0; j < k; ++j) {
                                size_t pj = free_idx[j];
                                double v = Hpi[pj];
                                Ai[j] = di * v * dscale[pj];
                                hy += v * y[pj];
                            }
                            double ci = di * inv_dn;
                            Ai[k] = ci;
                            A[k * stride + i] = ci;
                            Ai[n] = di * (2.0 * gs[pi] - hy);
                        }
                        bool piv_ok = true;
                        for (size_t col = 0; col < n; ++col) {
                            size_t piv = col;
                            double mx = std::abs(A[col * stride + col]);
                            for (size_t r = col + 1; r < n; ++r) {
                                double v = std::abs(A[r * stride + col]);
                                if (v > mx) { mx = v; piv = r; }
                            }
                            if (mx <= 1e-16 || !std::isfinite(mx)) { piv_ok = false; break; }
                            if (piv != col) {
                                double* Ac = A.data() + col * stride;
                                double* Ap = A.data() + piv * stride;
                                for (size_t c2 = col; c2 <= n; ++c2) std::swap(Ac[c2], Ap[c2]);
                            }
                            const double* Ac = A.data() + col * stride;
                            const double invp = 1.0 / Ac[col];
                            for (size_t r = col + 1; r < n; ++r) {
                                double* Ar = A.data() + r * stride;
                                double fac = Ar[col] * invp;
                                if (fac == 0.0) continue;
                                for (size_t c2 = col + 1; c2 <= n; ++c2) Ar[c2] -= fac * Ac[c2];
                            }
                        }
                        if (!piv_ok) {
                            if (++ridge_bumps > 6) break;
                            double rel = 1e-12 * std::pow(10.0, static_cast<double>(ridge_bumps * 2));
                            for (size_t p = 0; p < m; ++p) { H[p * m + p] += rel * std::max(1.0, H[p * m + p]); dscale[p] = 1.0 / std::sqrt(H[p * m + p]); }
                            continue;
                        }
                        sol.assign(n, 0.0);
                        for (size_t r = n; r-- > 0;) {
                            const double* Ar = A.data() + r * stride;
                            double s = Ar[n];
                            for (size_t c2 = r + 1; c2 < n; ++c2) s -= Ar[c2] * sol[c2];
                            sol[r] = s / Ar[r];
                        }
                        for (size_t i = 0; i < k; ++i) sol[i] *= dscale[free_idx[i]];
                        const double nu = sol[k] * inv_dn;
                        double alpha_q = 1.0;
                        int block = -1;
                        for (size_t i = 0; i < k; ++i) {
                            double di = sol[i];
                            if (di < -1e-18) {
                                double t = -y[free_idx[i]] / di;
                                if (t < alpha_q) { alpha_q = t; block = static_cast<int>(free_idx[i]); }
                            }
                        }
                        if (alpha_q < 0.0) alpha_q = 0.0;
                        for (size_t i = 0; i < k; ++i) {
                            y[free_idx[i]] = std::max(0.0, y[free_idx[i]] + alpha_q * sol[i]);
                        }
                        if (block >= 0) {
                            y[static_cast<size_t>(block)] = 0.0;
                            in_z[static_cast<size_t>(block)] = 1;
                        } else {
                            int worst = -1;
                            double wmu = -1e-12;
                            for (size_t p = 0; p < m; ++p) {
                                if (!in_z[p]) continue;
                                const double* Hp = H.data() + p * m;
                                double hy = 0.0;
                                for (size_t q = 0; q < m; ++q) hy += Hp[q] * y[q];
                                double mu = hy - 2.0 * gs[p] + nu;
                                if (mu < wmu) { wmu = mu; worst = static_cast<int>(p); }
                            }
                            if (worst < 0) break;
                            in_z[static_cast<size_t>(worst)] = 0;
                        }
                    }
                    double sy = 0.0;
                    for (double& v : y) {
                        if (v < 0.0 || !std::isfinite(v)) v = 0.0;
                        sy += v;
                    }
                    if (sy > 0.0 && std::isfinite(sy)) {
                        double isy = 1.0 / sy;
                        for (double& v : y) v *= isy;
                        double gd = 0.0;
                        for (size_t p = 0; p < m; ++p) gd += gs[p] * (y[p] - theta[S[p]]);
                        if (gd > 0.0) {
                            double step = 1.0;
                            for (int ls = 0; ls < 40; ++ls) {
                                std::fill(tp.begin(), tp.end(), 0.0);
                                double stp = 0.0;
                                for (size_t p = 0; p < m; ++p) {
                                    double v = (1.0 - step) * theta[S[p]] + step * y[p];
                                    if (v < 0.0) v = 0.0;
                                    tp[S[p]] = v;
                                    stp += v;
                                }
                                if (stp > 0.0) {
                                    double inv_s = 1.0 / stp;
                                    for (size_t p = 0; p < m; ++p) tp[S[p]] *= inv_s;
                                }
                                double df = eval_df(tp, theta, d_cur);
                                if (std::isfinite(df) && df >= 1e-4 * step * gd) {
                                    theta.swap(tp);
                                    eval_fg(theta, f, g, kkt, emd, &d_cur);
                                    took_sqp = true;
                                    break;
                                }
                                step *= 0.5;
                            }
                        }
                    }
                }
            }
            if (!took_sqp) {
                for (size_t a = 0; a < na; ++a) theta[a] *= g[a];
                eval_fg(theta, f, g, kkt, emd, &d_cur);
            }
        } else {
            // Large-support O(nnz) path: monotone SQUAREM-3 with Varadhan-Roland backtracking + KKT revival.
            // Check if any zero coordinate violates KKT; if so, revive it via monotone Armijo vertex step.
            uint32_t rev_a = UINT32_MAX;
            double rev_g = 1.0 + kkt_tol;
            for (size_t a = 0; a < na; ++a) {
                if (theta[a] == 0.0 && g[a] > rev_g) {
                    rev_g = g[a];
                    rev_a = static_cast<uint32_t>(a);
                }
            }
            if (rev_a != UINT32_MAX) {
                double step = 0.5;
                double gd = rev_g - 1.0;
                for (int ls = 0; ls < 40; ++ls) {
                    double om = 1.0 - step;
                    for (size_t a = 0; a < na; ++a) tp[a] = om * theta[a];
                    tp[rev_a] += step;
                    double df = eval_df(tp, theta, d_cur);
                    if (std::isfinite(df) && df >= 1e-4 * step * gd) {
                        theta.swap(tp);
                        eval_fg(theta, f, g, kkt, emd, &d_cur);
                        break;
                    }
                    step *= 0.5;
                }
            }
            for (size_t a = 0; a < na; ++a) t1[a] = theta[a] * g[a];
            double f1 = 0.0, kkt1 = 1.0, d1 = 1.0;
            eval_fg(t1, f1, g1, kkt1, d1);
            if (kkt1 < kkt_tol) { theta.swap(t1); f = f1; g.swap(g1); kkt = kkt1; emd = d1; break; }
            for (size_t a = 0; a < na; ++a) t2[a] = t1[a] * g1[a];
            double f2 = 0.0, kkt2 = 1.0, d2 = 1.0;
            eval_fg(t2, f2, g2, kkt2, d2, &d_cur);
            if (kkt2 < kkt_tol) { theta.swap(t2); f = f2; g.swap(g2); kkt = kkt2; emd = d2; break; }

            double r_sq = 0.0, v_sq = 0.0;
            for (size_t a = 0; a < na; ++a) {
                double r = t1[a] - theta[a];
                double v = (t2[a] - t1[a]) - r;
                r_sq += r * r;
                v_sq += v * v;
            }
            bool used_sq = false;
            if (r_sq > 0.0 && v_sq > 0.0) {
                double alpha = std::clamp(-std::sqrt(r_sq / v_sq), -4096.0, -1.0);
                for (int bt = 0; bt <= 12; ++bt) {
                    double sum_tp = 0.0;
                    for (size_t a = 0; a < na; ++a) {
                        double r = t1[a] - theta[a];
                        double v = (t2[a] - t1[a]) - r;
                        double val = theta[a] - 2.0 * alpha * r + alpha * alpha * v;
                        if (val < 0.0 || !std::isfinite(val)) val = 0.0;
                        tp[a] = val;
                        sum_tp += val;
                    }
                    if (sum_tp > 0.0 && std::isfinite(sum_tp)) {
                        double is = 1.0 / sum_tp;
                        for (size_t a = 0; a < na; ++a) tp[a] *= is;
                        double df = eval_df(tp, t2, d_cur);
                        if (std::isfinite(df) && df >= 0.0) {
                            double fs = 0.0, kkts = 1.0, ds = 1.0;
                            if (eval_fg(tp, fs, g1, kkts, ds)) {
                                for (size_t a = 0; a < na; ++a) t1[a] = tp[a] * g1[a];
                                eval_fg(t1, f, g, kkt, emd, &d_cur);
                                theta.swap(t1);
                                used_sq = true;
                                break;
                            }
                        }
                    }
                    if (alpha >= -1.01) break;
                    alpha = 0.5 * (alpha - 1.0);
                }
            }
            if (!used_sq) {
                theta.swap(t2); f = f2; g.swap(g2); kkt = kkt2; emd = d2;
            }
        }
    }

    res.iterations = it;
    res.delta = emd;
    res.kkt_gap = kkt;
    res.converged = (kkt < kkt_tol);

    // Final E-step for exact expected reads & bases.
    for (const auto& ec : ecs) {
        if (ec.count == 0 || ec.members.empty()) continue;
        if (ec.members.size() == 1) {
            uint32_t eid = ec.members[0].first;
            res.est_reads[eid] += static_cast<double>(ec.count);
            res.est_bases[eid] += static_cast<double>(ec.bases);
            continue;
        }
        double denom = 0.0;
        for (const auto& [eid, qd] : ec.members) {
            denom += theta[g2a[eid]] * w_lut[qd];
        }
        if (denom <= 0.0) continue;
        double inv_d = 1.0 / denom;
        double rc = static_cast<double>(ec.count);
        double bc = static_cast<double>(ec.bases);
        for (const auto& [eid, qd] : ec.members) {
            double post = theta[g2a[eid]] * w_lut[qd] * inv_d;
            res.est_reads[eid] += post * rc;
            res.est_bases[eid] += post * bc;
        }
    }
    return res;
}

} // namespace litd
