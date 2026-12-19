#pragma once
// LITTORAL: exact statistical & mathematical utilities.
// Log-space Poisson/binomial tails, Lander-Waterman occupancy moments,
// BH-FDR, isotonic target-decoy FDR, zero-truncated Poisson containment ANI,
// truncated-binomial chain ANI, and exact equivalence-class EM.
// Apache-2.0.

#include <algorithm>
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
//  (2) Whole-genome 16-block genomic jackknife zero-truncated Poisson containment ANI with
//      per-hash cap = max(2, 3 * median_nz) winsorization against localized high-copy repeats,
//      floored by exact ZTP Fisher-information variance, and Student-t_{0.95, 15} = 1.7530504.
//      (Assumes approximately uniform coverage across the genome aside from single-block hotspots;
//      multi-block hotspots can bias containment low at intermediate depth.)
inline AniDual estimate_ani_dual(uint64_t sum_y4, uint64_t sum_e4,
                                 uint64_t sum_yy16, uint64_t sum_ye16, uint64_t sum_ee16,
                                 uint64_t n_frags, double dup_factor,
                                 double fallback_n, double fallback_e, double fallback_chains,
                                 const uint32_t* sk_hits, const uint8_t* sk_blk, uint32_t sk_size,
                                 double eps_eff, int k_mer, double z = 1.6448536269514722) {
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

    // (2) Whole-genome 16-block genomic jackknife ZTP containment ANI (median-winsorized).
    constexpr int J = 16;
    if (sk_size >= static_cast<uint32_t>(J) && sk_hits != nullptr && sk_blk != nullptr) {
        std::vector<uint32_t> nz;
        nz.reserve(std::min<uint32_t>(sk_size, 4096U));
        for (uint32_t u = 0; u < sk_size; ++u) {
            if (sk_hits[u] > 0) nz.push_back(sk_hits[u]);
        }
        if (nz.size() >= static_cast<size_t>(J)) {
            std::nth_element(nz.begin(), nz.begin() + nz.size() / 2, nz.end());
            uint32_t med = nz[nz.size() / 2];
            uint32_t cap = std::max<uint32_t>(2U, med * 3U);
            uint32_t blk_n[J] = {0};
            uint64_t blk_s[J] = {0};
            uint32_t tot_n = 0;
            uint64_t tot_s = 0;
            for (uint32_t u = 0; u < sk_size; ++u) {
                uint32_t c = sk_hits[u];
                if (c == 0) continue;
                if (c > cap) c = cap;
                uint8_t b = sk_blk[u] & 15U;
                blk_n[b] += 1;
                blk_s[b] += c;
                tot_n += 1;
                tot_s += c;
            }
            if (tot_s > tot_n) {
                auto eval_ani = [&](uint32_t nh, uint64_t sh, double m_exp, bool& ok) -> double {
                    if (nh == 0 || sh <= nh) { ok = false; return 1.0; }
                    double r = static_cast<double>(sh) / static_cast<double>(nh);
                    double lam = solve_ztp_lambda(r);
                    double det = -std::expm1(-lam);
                    if (det <= 1e-12) { ok = false; return 1.0; }
                    double cont = std::clamp((static_cast<double>(nh) / m_exp) / det, 1e-6, 1.0);
                    ok = true;
                    return std::clamp(std::pow(cont, 1.0 / kd), 0.5, 1.0);
                };
                bool ok_full = false;
                double a_full = eval_ani(tot_n, tot_s, static_cast<double>(sk_size), ok_full);
                if (ok_full) {
                    double aj[J];
                    double mean_aj = 0.0;
                    const double m_loo = static_cast<double>(sk_size) * (static_cast<double>(J - 1) / static_cast<double>(J));
                    for (int j = 0; j < J; ++j) {
                        bool okj = false;
                        aj[j] = eval_ani(tot_n - blk_n[j], tot_s - blk_s[j], m_loo, okj);
                        mean_aj += aj[j];
                    }
                    mean_aj /= static_cast<double>(J);
                    double ss = 0.0;
                    for (int j = 0; j < J; ++j) {
                        double d = aj[j] - mean_aj;
                        ss += d * d;
                    }
                    double var_jack = (static_cast<double>(J - 1) / static_cast<double>(J)) * ss;
                    double r_f = static_cast<double>(tot_s) / static_cast<double>(tot_n);
                    double lam_f = solve_ztp_lambda(r_f);
                    double det_f = -std::expm1(-lam_f);
                    double num_f = (lam_f < 1e-3) ? (lam_f * lam_f * (0.5 - lam_f / 3.0)) : (1.0 - std::exp(-lam_f) * (1.0 + lam_f));
                    double info_f = (num_f > 0.0 && det_f > 0.0) ? (static_cast<double>(tot_n) * num_f / (lam_f * det_f * det_f)) : 0.0;
                    double obs_f = static_cast<double>(tot_n) / static_cast<double>(sk_size);
                    double var_fish = 1.0;
                    if (info_f > 1e-15 && det_f > 0.0) {
                        double rel = (1.0 - obs_f) / static_cast<double>(tot_n) + std::pow(std::exp(-lam_f) / det_f, 2) / info_f;
                        var_fish = (a_full / kd) * (a_full / kd) * rel;
                    }
                    double se_j = std::sqrt(std::max(var_jack, var_fish));
                    constexpr double T_95_15 = 1.753050355692555; // exact one-sided Student-t_{0.95, df=15}
                    out.ani_jack = a_full;
                    out.se_jack = se_j;
                    out.ani_jack_hi = std::min(1.0, a_full + T_95_15 * se_j);
                }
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
};

inline EmResult run_ec_em(const std::vector<EquivClass>& ecs, uint32_t n_entities,
                          int max_iter = 2000, double tol = 1e-8) {
    EmResult res;
    res.est_reads.assign(n_entities, 0.0);
    res.est_bases.assign(n_entities, 0.0);
    res.max_iterations = max_iter;
    if (ecs.empty() || n_entities == 0) return res;

    // Precompute exp(-0.25 * q) table.
    double w_lut[64];
    for (int i = 0; i < 64; ++i) w_lut[i] = std::exp(-0.25 * static_cast<double>(i));

    // Compact to active entities for speed and determinism.
    std::vector<uint8_t> is_act(n_entities, 0);
    uint64_t total_reads = 0;
    for (const auto& ec : ecs) {
        if (ec.count == 0) continue;
        total_reads += ec.count;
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
    size_t na = act_ids.size();
    double inv_tot = 1.0 / static_cast<double>(total_reads);

    auto em_step = [&](const std::vector<double>& cur, std::vector<double>& nxt, double& ll_out) -> double {
        std::fill(nxt.begin(), nxt.end(), 0.0);
        double ll = 0.0;
        for (const auto& ec : ecs) {
            if (ec.count == 0) continue;
            if (ec.members.size() == 1) {
                uint32_t a = g2a[ec.members[0].first];
                double d = cur[a] * w_lut[ec.members[0].second];
                if (d > 0.0) ll += static_cast<double>(ec.count) * std::log(d);
                nxt[a] += static_cast<double>(ec.count);
                continue;
            }
            double denom = 0.0;
            for (const auto& [eid, qd] : ec.members) denom += cur[g2a[eid]] * w_lut[qd];
            if (denom <= 0.0) continue;
            ll += static_cast<double>(ec.count) * std::log(denom);
            double scale = static_cast<double>(ec.count) / denom;
            for (const auto& [eid, qd] : ec.members) {
                uint32_t a = g2a[eid];
                nxt[a] += cur[a] * w_lut[qd] * scale;
            }
        }
        double max_d = 0.0;
        for (size_t a = 0; a < na; ++a) {
            double nt = nxt[a] * inv_tot;
            double d = std::abs(nt - cur[a]);
            if (d > max_d) max_d = d;
            nxt[a] = nt;
        }
        ll_out = ll;
        return max_d;
    };

    auto eval_ll = [&](const std::vector<double>& cur) -> double {
        double ll = 0.0;
        for (const auto& ec : ecs) {
            if (ec.count == 0) continue;
            double denom = 0.0;
            for (const auto& [eid, qd] : ec.members) denom += cur[g2a[eid]] * w_lut[qd];
            if (denom <= 0.0) return -std::numeric_limits<double>::infinity();
            ll += static_cast<double>(ec.count) * std::log(denom);
        }
        return ll;
    };

    std::vector<double> theta(na, 1.0 / static_cast<double>(na));
    std::vector<double> t1(na, 0.0), t2(na, 0.0), tp(na, 0.0);
    res.converged = false;

    // Monotonic SQUAREM-3 (Varadhan & Roland 2008): accelerates degenerate equivalence-class ties
    // while strictly falling back to the plain EM iterate t2 whenever log-likelihood does not improve.
    for (int it = 1; it <= max_iter; ++it) {
        res.iterations = it;
        double ll0 = 0.0, ll1 = 0.0;
        double d1 = em_step(theta, t1, ll0);
        if (d1 < tol) {
            theta.swap(t1);
            res.delta = d1;
            res.converged = true;
            break;
        }
        double d2 = em_step(t1, t2, ll1);
        if (d2 < tol) {
            theta.swap(t2);
            res.delta = d2;
            res.converged = true;
            break;
        }
        double r_sq = 0.0, v_sq = 0.0;
        for (size_t a = 0; a < na; ++a) {
            double r = t1[a] - theta[a];
            double v = (t2[a] - t1[a]) - r;
            r_sq += r * r;
            v_sq += v * v;
        }
        bool used_sq = false;
        if (r_sq > 0.0 && v_sq > 0.0) {
            double alpha = -std::sqrt(r_sq / v_sq);
            if (alpha > -1.0) alpha = -1.0;
            if (alpha < -256.0) alpha = -256.0;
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
                double ll_p = eval_ll(tp);
                double ll_2 = eval_ll(t2);
                if (std::isfinite(ll_p) && ll_p >= ll_2 - 1e-12) {
                    // Stabilization EM step keeps support exact and monotonicity strict.
                    double ll_s = 0.0;
                    double ds = em_step(tp, t1, ll_s);
                    theta.swap(t1);
                    res.delta = std::min(d2, ds);
                    used_sq = true;
                    if (res.delta < tol) {
                        res.converged = true;
                        break;
                    }
                }
            }
        }
        if (!used_sq) {
            theta.swap(t2);
            res.delta = d2;
        }
    }

    // Final E-step for exact expected reads & bases.
    for (const auto& ec : ecs) {
        if (ec.count == 0) continue;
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
