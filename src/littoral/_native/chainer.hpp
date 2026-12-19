#pragma once
// LITTORAL: lightweight, strictly RC-invariant collinear seed chainer
// and paired-end concordant fragment scorer.
// Apache-2.0.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "types.hpp"

namespace litd {

struct Anchor {
    uint32_t key;     // (is_decoy << 21) | (entity_id << 1) | orient
    uint32_t ref_pos; // virtual reference pos (bp, quantized to 8 bp)
    uint32_t dir_q;   // oriented query pos: (orient==0) ? q_pos : (L - K_MER - q_pos)
    uint16_t bin_id;
    uint16_t sync_idx; // index into read's syncmer vector (for sketch hit lookup on long/short reads)
};

struct ReadChain {
    uint32_t entity_key; // (is_decoy << 20) | entity_id
    uint8_t orient;      // 0=fwd, 1=rev
    uint8_t pad;
    uint16_t start_bin;
    uint16_t end_bin;
    uint16_t pad2;
    int32_t score;
    uint32_t n_seeds;
    uint32_t ref_start;
    uint32_t ref_end;
    uint32_t q_span;
    uint32_t anchor_end_idx;
    uint32_t ooa1_y2;
    uint32_t ooa1_e2;
    uint32_t ooa2_y2;
    uint32_t ooa2_e2;
    uint32_t all_y2;
    uint32_t all_e2;
};

struct FragHit {
    uint32_t entity_id;
    bool is_decoy;
    bool concordant;
    uint8_t q_dll;
    uint16_t start_bin;
    uint16_t end_bin;
    uint16_t mid_bin;
    int32_t score;
    uint32_t n_seeds;
    uint32_t n_eligible;
    uint32_t ref_start_q;
    uint32_t ref_span_q;
    double dll;
    // Sketch-hit hashes collected from accepted chain anchors (for containment ANI).
    uint32_t sketch_begin;
    uint32_t sketch_end;
    uint32_t ani_y4;
    uint32_t ani_e4;
};

struct ChainScratch {
    std::vector<Anchor> anchors;
    std::vector<int32_t> dp_score;
    std::vector<int32_t> dp_parent;
    std::vector<uint32_t> dp_seeds;
    std::vector<uint32_t> dp_start_r;
    std::vector<uint32_t> dp_start_q;
    std::vector<uint16_t> dp_start_bin;
    std::vector<ReadChain> chains;
    std::vector<uint32_t> chain_q;
    std::vector<uint32_t> sketch_pool; // stores (syncmer key suffix) for traceback
    std::vector<std::pair<uint32_t, uint32_t>> chain_anchor_spans; // indices into traceback
    std::vector<uint32_t> tb_sync_idx;
};

inline bool chain_better(const ReadChain& a, const ReadChain& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    if (a.n_seeds != b.n_seeds) return a.n_seeds > b.n_seeds;
    if (a.ref_start != b.ref_start) return a.ref_start < b.ref_start;
    if (a.ref_end != b.ref_end) return a.ref_end < b.ref_end;
    return a.q_span > b.q_span;
}

// Run bounded-bandwidth collinear DP over sorted anchors of one read.
// Emits at most 1 best chain per (is_decoy, entity_id, orient), sorted by (entity_key, orient).
// Also saves traceback sketch-hit hashes when entity is a target and hash <= ani_sketch_thresh.

inline uint32_t count_uncond_disjoint2(const std::vector<Syncmer>& syncs,
                                       const std::vector<uint8_t>& is_host,
                                       bool dense) noexcept {
    const uint64_t thresh_base = threshold_from_frac(FRAC_BASE);
    const size_t ns = syncs.size();
    uint32_t ef = 0, er = 0;
    int64_t last = -1000000;
    for (size_t u = 0; u < ns; ++u) {
        if (!is_host.empty() && is_host[u]) continue;
        if (!dense && syncs[u].hash > thresh_base) continue;
        int64_t p = static_cast<int64_t>(syncs[u].pos);
        if (p - last >= K_MER) { ++ef; last = p; }
    }
    last = 1000000000000LL;
    for (size_t u = ns; u > 0; --u) {
        size_t idx = u - 1;
        if (!is_host.empty() && is_host[idx]) continue;
        if (!dense && syncs[idx].hash > thresh_base) continue;
        int64_t p = static_cast<int64_t>(syncs[idx].pos);
        if (last - p >= K_MER) { ++er; last = p; }
    }
    return ef + er;
}

// Strong-Markov out-of-anchor K-disjoint syncmer counts (exact RC-invariant fwd + rev = 2x scaled).
// Conditioning on the first r matched anchors being a stopping time, only syncmers strictly AFTER
// (pos >= stop_pos + K_MER) in the forward pass — or strictly BEFORE (pos + K_MER <= stop_pos) in
// the reverse pass — are unbiasedly independent of the stopping time.
inline void count_ooa_strong_markov(const std::vector<Syncmer>& syncs,
                                    const std::vector<uint8_t>& is_host,
                                    bool dense,
                                    const std::vector<uint32_t>& chain_q,
                                    uint32_t& ooa1_y2, uint32_t& ooa1_e2,
                                    uint32_t& ooa2_y2, uint32_t& ooa2_e2,
                                    uint32_t& all_y2, uint32_t& all_e2) noexcept {
    const uint64_t thresh_base = threshold_from_frac(FRAC_BASE);
    const size_t ns = syncs.size();
    const size_t m = chain_q.size();
    auto is_hit = [&](uint32_t pos) noexcept -> bool {
        return std::binary_search(chain_q.begin(), chain_q.end(), pos);
    };
    auto scan_fwd = [&](int64_t min_pos, uint32_t& y, uint32_t& e) noexcept {
        y = 0; e = 0;
        int64_t last = -1000000;
        for (size_t u = 0; u < ns; ++u) {
            if (!is_host.empty() && is_host[u]) continue;
            if (!dense && syncs[u].hash > thresh_base) continue;
            int64_t p = static_cast<int64_t>(syncs[u].pos);
            if (p < min_pos) continue;
            if (p - last >= K_MER) { ++e; if (is_hit(syncs[u].pos)) ++y; last = p; }
        }
    };
    auto scan_rev = [&](int64_t max_pos, uint32_t& y, uint32_t& e) noexcept {
        y = 0; e = 0;
        int64_t last = 1000000000000LL;
        for (size_t u = ns; u > 0; --u) {
            size_t idx = u - 1;
            if (!is_host.empty() && is_host[idx]) continue;
            if (!dense && syncs[idx].hash > thresh_base) continue;
            int64_t p = static_cast<int64_t>(syncs[idx].pos);
            if (p > max_pos) continue;
            if (last - p >= K_MER) { ++e; if (is_hit(syncs[idx].pos)) ++y; last = p; }
        }
    };
    uint32_t yf, ef, yr, er;
    scan_fwd(0, yf, ef);
    scan_rev(1000000000000LL, yr, er);
    all_y2 = yf + yr; all_e2 = ef + er;
    if (m >= 1) {
        scan_fwd(static_cast<int64_t>(chain_q[0]) + K_MER, yf, ef);
        scan_rev(static_cast<int64_t>(chain_q[m - 1]) - K_MER, yr, er);
        ooa1_y2 = yf + yr; ooa1_e2 = ef + er;
    } else {
        ooa1_y2 = 0; ooa1_e2 = 0;
    }
    if (m >= 2) {
        scan_fwd(static_cast<int64_t>(chain_q[1]) + K_MER, yf, ef);
        scan_rev(static_cast<int64_t>(chain_q[m - 2]) - K_MER, yr, er);
        ooa2_y2 = yf + yr; ooa2_e2 = ef + er;
    } else {
        ooa2_y2 = 0; ooa2_e2 = 0;
    }
}

inline void chain_read_anchors(ChainScratch& sc,
                               const std::vector<Syncmer>& syncs,
                               const uint64_t* ani_thresh, // nullptr for AMR
                               uint32_t n_targets,
                               int key_shift,
                               const std::vector<uint8_t>* is_host = nullptr,
                               const uint8_t* is_dense_entity = nullptr) {
    sc.chains.clear();
    sc.sketch_pool.clear();
    if (sc.anchors.empty()) return;

    std::sort(sc.anchors.begin(), sc.anchors.end(), [](const Anchor& a, const Anchor& b) {
        if (a.key != b.key) return a.key < b.key;
        if (a.ref_pos != b.ref_pos) return a.ref_pos < b.ref_pos;
        if (a.dir_q != b.dir_q) return a.dir_q < b.dir_q;
        return a.bin_id < b.bin_id;
    });

    const size_t na = sc.anchors.size();
    size_t i = 0;
    while (i < na) {
        uint32_t key = sc.anchors[i].key;
        size_t j = i + 1;
        while (j < na && sc.anchors[j].key == key) ++j;
        size_t m = j - i;

        // Deduplicate exact same (ref_pos, dir_q) inside a group.
        // Fast path for single anchor (still emitted with n_seeds=1 for PE concordance rescue).
        uint32_t ekey = key >> 1;
        uint8_t orient = static_cast<uint8_t>(key & 1U);
        bool is_decoy = (ekey >> 20) != 0;
        uint32_t eid = ekey & 0xFFFFFU;

        if (m == 1) {
            const Anchor& a = sc.anchors[i];
            ReadChain rc{};
            rc.entity_key = ekey;
            rc.orient = orient;
            rc.start_bin = a.bin_id;
            rc.end_bin = a.bin_id;
            rc.score = K_MER;
            rc.n_seeds = 1;
            rc.ref_start = a.ref_pos;
            rc.ref_end = a.ref_pos + static_cast<uint32_t>(K_MER);
            rc.q_span = static_cast<uint32_t>(K_MER);
            rc.anchor_end_idx = static_cast<uint32_t>(i);
            sc.chains.push_back(rc);
            i = j;
            continue;
        }

        if (sc.dp_score.size() < m) {
            sc.dp_score.resize(m);
            sc.dp_parent.resize(m);
            sc.dp_seeds.resize(m);
            sc.dp_start_r.resize(m);
            sc.dp_start_q.resize(m);
            sc.dp_start_bin.resize(m);
        }

        size_t best_idx = 0;
        int32_t best_score = -1;
        for (size_t u = 0; u < m; ++u) {
            const Anchor& au = sc.anchors[i + u];
            int32_t cur_s = K_MER;
            int32_t cur_p = -1;
            uint32_t cur_n = 1;
            uint32_t cur_sr = au.ref_pos;
            uint32_t cur_sq = au.dir_q;
            uint16_t cur_sb = au.bin_id;

            size_t look_lo = (u > static_cast<size_t>(CHAIN_LOOKBACK)) ? (u - static_cast<size_t>(CHAIN_LOOKBACK)) : 0;
            for (size_t v = u; v-- > look_lo;) {
                const Anchor& av = sc.anchors[i + v];
                uint32_t dr = au.ref_pos - av.ref_pos;
                if (dr > static_cast<uint32_t>(CHAIN_MAX_GAP)) break; // anchors sorted by ref_pos
                if (au.dir_q <= av.dir_q) continue;
                uint32_t dq = au.dir_q - av.dir_q;
                if (dq > static_cast<uint32_t>(CHAIN_MAX_GAP)) continue;

                int32_t diff = static_cast<int32_t>(dr) - static_cast<int32_t>(dq);
                int32_t adiff = (diff < 0) ? -diff : diff;
                int32_t max_d = static_cast<int32_t>(std::max(dr, dq));
                int32_t max_indel = std::max(CHAIN_BASE_INDEL, (max_d * 3) / 20);
                if (adiff > max_indel) continue;

                int32_t gain = std::min<int32_t>(static_cast<int32_t>(dq), K_MER);
                int32_t pen = 0;
                if (adiff > 8) {
                    int32_t ex = adiff - 8;
                    pen = (ex >> 1) + (31 - std::countl_zero(static_cast<uint32_t>(ex)));
                }
                int32_t cand = sc.dp_score[v] + gain - pen;
                bool better = false;
                if (cand > cur_s) better = true;
                else if (cand == cur_s && sc.dp_seeds[v] + 1 > cur_n) better = true;
                else if (cand == cur_s && sc.dp_seeds[v] + 1 == cur_n && sc.dp_start_r[v] < cur_sr) better = true;
                if (better) {
                    cur_s = cand;
                    cur_p = static_cast<int32_t>(v);
                    cur_n = sc.dp_seeds[v] + 1;
                    cur_sr = sc.dp_start_r[v];
                    cur_sq = sc.dp_start_q[v];
                    cur_sb = sc.dp_start_bin[v];
                }
            }
            sc.dp_score[u] = cur_s;
            sc.dp_parent[u] = cur_p;
            sc.dp_seeds[u] = cur_n;
            sc.dp_start_r[u] = cur_sr;
            sc.dp_start_q[u] = cur_sq;
            sc.dp_start_bin[u] = cur_sb;

            if (cur_s > best_score ||
                (cur_s == best_score && cur_n > sc.dp_seeds[best_idx]) ||
                (cur_s == best_score && cur_n == sc.dp_seeds[best_idx] && cur_sr < sc.dp_start_r[best_idx])) {
                best_score = cur_s;
                best_idx = u;
            }
        }

        const Anchor& aend = sc.anchors[i + best_idx];
        ReadChain rc{};
        rc.entity_key = ekey;
        rc.orient = orient;
        rc.start_bin = std::min(sc.dp_start_bin[best_idx], aend.bin_id);
        rc.end_bin = std::max(sc.dp_start_bin[best_idx], aend.bin_id);
        rc.score = best_score;
        rc.n_seeds = sc.dp_seeds[best_idx];
        rc.ref_start = sc.dp_start_r[best_idx];
        rc.ref_end = aend.ref_pos + static_cast<uint32_t>(K_MER);
        rc.q_span = aend.dir_q - sc.dp_start_q[best_idx] + static_cast<uint32_t>(K_MER);
        rc.anchor_end_idx = static_cast<uint32_t>(sc.sketch_pool.size());

        if (ani_thresh != nullptr && !is_decoy && eid < n_targets && rc.n_seeds >= 1) {
            uint64_t ath = ani_thresh[eid];
            sc.chain_q.clear();
            int32_t cur = static_cast<int32_t>(best_idx);
            while (cur >= 0) {
                uint16_t si = sc.anchors[i + static_cast<size_t>(cur)].sync_idx;
                if (si != UINT16_MAX && si < syncs.size()) {
                    sc.chain_q.push_back(syncs[si].pos);
                    uint64_t h = syncs[si].hash;
                    if (h <= ath) {
                        uint32_t suf = static_cast<uint32_t>((h >> key_shift) & 0xFFFFFFFFULL);
                        sc.sketch_pool.push_back(suf);
                    }
                }
                cur = sc.dp_parent[static_cast<size_t>(cur)];
            }
            size_t cnt = sc.sketch_pool.size() - static_cast<size_t>(rc.anchor_end_idx);
            rc.pad2 = static_cast<uint16_t>(std::min<size_t>(cnt, 65535));
            if (is_dense_entity != nullptr) {
                std::sort(sc.chain_q.begin(), sc.chain_q.end());
                sc.chain_q.erase(std::unique(sc.chain_q.begin(), sc.chain_q.end()), sc.chain_q.end());
                static const std::vector<uint8_t> empty_h;
                count_ooa_strong_markov(syncs, is_host ? *is_host : empty_h, is_dense_entity[eid] != 0, sc.chain_q,
                                        rc.ooa1_y2, rc.ooa1_e2, rc.ooa2_y2, rc.ooa2_e2, rc.all_y2, rc.all_e2);
            }
        }

        sc.chains.push_back(rc);
        i = j;
    }
}

// Compute anchors for one read against a RadixTableView (skipping host Bloom hits).
inline void gather_read_anchors(const std::vector<Syncmer>& syncs,
                                const std::vector<uint8_t>& is_host,
                                size_t read_len,
                                const RadixTableView& tbl,
                                std::vector<Anchor>& out_anchors,
                                bool collect_sync_idx,
                                const uint64_t* ani_thresh = nullptr,
                                uint32_t n_targets = 0) {
    out_anchors.clear();
    if (!tbl.valid || syncs.empty() || read_len < static_cast<size_t>(K_MER)) return;
    const uint32_t max_q = static_cast<uint32_t>(read_len - static_cast<size_t>(K_MER));
    uint64_t inline_buf = 0;
    const uint64_t* ptr = nullptr;
    uint32_t cnt = 0;

    for (size_t si = 0; si < syncs.size(); ++si) {
        if (!is_host.empty() && is_host[si]) continue;
        const Syncmer& sm = syncs[si];
        if (!tbl.lookup(sm.hash, ptr, cnt, inline_buf)) continue;
        uint16_t sidx = (collect_sync_idx && si < 65535) ? static_cast<uint16_t>(si) : UINT16_MAX;
        for (uint32_t c = 0; c < cnt; ++c) {
            uint64_t p = ptr[c];
            uint32_t eid = post_entity(p);
            uint32_t is_dec = post_is_decoy(p) ? 1U : 0U;
            uint8_t orient = static_cast<uint8_t>(sm.is_rev ^ (post_is_rev(p) ? 1U : 0U));
            uint32_t rpos = post_pos_q(p) << POS_SHIFT;
            uint32_t dq = (orient == 0) ? sm.pos : (max_q - sm.pos);
            uint16_t b = static_cast<uint16_t>(post_bin(p));
            (void)ani_thresh; (void)n_targets;
            uint16_t keep_si = sidx;
            Anchor a{};
            a.key = (is_dec << 21) | (eid << 1) | orient;
            a.ref_pos = rpos;
            a.dir_q = dq;
            a.bin_id = b;
            a.sync_idx = keep_si;
            out_anchors.push_back(a);
        }
    }
}

inline bool is_concordant_fr(const ReadChain& a, const ReadChain& b) noexcept {
    if (a.orient == b.orient) return false;
    const ReadChain& fwd = (a.orient == 0) ? a : b;
    const ReadChain& rev = (a.orient == 0) ? b : a;
    int64_t span = static_cast<int64_t>(rev.ref_end) - static_cast<int64_t>(fwd.ref_start);
    return span >= PE_MIN_OVERLAP && span <= PE_MAX_INSERT;
}

// Compute smoothed binomial log-likelihood relative to p_best, scaled to e_ref so
// densely-sketched small genomes cannot beat sparsely-sketched large genomes on exact ties.
inline double compute_rel_ll(uint32_t n_hit, uint32_t n_elig, double p_best, double e_ref) noexcept {
    double e = static_cast<double>(std::max<uint32_t>(1, n_elig));
    double n = std::min(e, static_cast<double>(n_hit));
    double p_hat = (n + 0.5) / (e + 1.0);
    double pb = std::clamp(p_best, 0.01, 0.9999);
    if (p_hat >= pb) return 0.0;
    double scale = e_ref / e;
    return scale * (n * std::log(pb / p_hat) + (e - n) * std::log((1.0 - pb) / (1.0 - p_hat)));
}

// Merge R1 (and optional R2) chains into separate filtered target & decoy FragHit lists.
inline void combine_fragment_chains(const std::vector<ReadChain>& c1,
                                    const std::vector<uint32_t>& sk1,
                                    const std::vector<ReadChain>& c2,
                                    const std::vector<uint32_t>& sk2,
                                    bool is_pe,
                                    uint32_t n_elig_all,
                                    uint32_t n_elig_base,
                                    const uint8_t* is_dense_entity, // nullptr => all dense
                                    std::vector<FragHit>& out_targets,
                                    std::vector<FragHit>& out_decoys,
                                    std::vector<uint32_t>& out_sketches,
                                    uint32_t r1_e2_all = 0, uint32_t r1_e2_base = 0,
                                    uint32_t r2_e2_all = 0, uint32_t r2_e2_base = 0) {
    out_targets.clear();
    out_decoys.clear();
    out_sketches.clear();

    size_t i1 = 0, i2 = 0;
    const size_t n1 = c1.size(), n2 = c2.size();

    while (i1 < n1 || i2 < n2) {
        uint32_t ek = UINT32_MAX;
        if (i1 < n1) ek = std::min(ek, c1[i1].entity_key);
        if (i2 < n2) ek = std::min(ek, c2[i2].entity_key);

        size_t e1 = i1;
        while (e1 < n1 && c1[e1].entity_key == ek) ++e1;
        size_t e2 = i2;
        while (e2 < n2 && c2[e2].entity_key == ek) ++e2;

        bool is_decoy = (ek >> 20) != 0;
        uint32_t eid = ek & 0xFFFFFU;

        // Best single-mate chains from R1 and R2.
        const ReadChain* best1 = nullptr;
        for (size_t k = i1; k < e1; ++k) {
            if (!best1 || chain_better(c1[k], *best1)) best1 = &c1[k];
        }
        const ReadChain* best2 = nullptr;
        for (size_t k = i2; k < e2; ++k) {
            if (!best2 || chain_better(c2[k], *best2)) best2 = &c2[k];
        }

        // Best concordant FR pair across all (orient1, orient2) combinations (at most 2x2).
        const ReadChain* conc1 = nullptr;
        const ReadChain* conc2 = nullptr;
        int32_t conc_score = -1;
        if (is_pe && best1 && best2) {
            for (size_t a = i1; a < e1; ++a) {
                for (size_t b = i2; b < e2; ++b) {
                    if (is_concordant_fr(c1[a], c2[b])) {
                        int32_t sc = c1[a].score + c2[b].score + K_MER;
                        uint32_t rs = std::min(c1[a].ref_start, c2[b].ref_start);
                        uint32_t prev_rs = conc1 ? std::min(conc1->ref_start, conc2->ref_start) : UINT32_MAX;
                        if (sc > conc_score || (sc == conc_score && rs < prev_rs)) {
                            conc_score = sc;
                            conc1 = &c1[a];
                            conc2 = &c2[b];
                        }
                    }
                }
            }
        }

        FragHit fh{};
        fh.entity_id = eid;
        fh.is_decoy = is_decoy;
        fh.sketch_begin = static_cast<uint32_t>(out_sketches.size());

        auto append_sk = [&](const ReadChain& rc, const std::vector<uint32_t>& sk) {
            if (rc.pad2 > 0 && !sk.empty()) {
                for (uint16_t u = 0; u < rc.pad2; ++u) {
                    out_sketches.push_back(sk[rc.anchor_end_idx + u]);
                }
            }
        };

        if (conc1 && conc2) {
            uint32_t tot_seeds = conc1->n_seeds + conc2->n_seeds;
            if (tot_seeds >= static_cast<uint32_t>(MIN_CHAIN_SEEDS)) {
                fh.concordant = true;
                fh.score = conc_score;
                fh.n_seeds = tot_seeds;
                uint32_t rstart = std::min(conc1->ref_start, conc2->ref_start);
                uint32_t rend = std::max(conc1->ref_end, conc2->ref_end);
                fh.ref_start_q = rstart >> POS_SHIFT;
                fh.ref_span_q = (rend > rstart ? (rend - rstart) : 0U) >> 4;
                fh.start_bin = std::min(conc1->start_bin, conc2->start_bin);
                fh.end_bin = std::max(conc1->end_bin, conc2->end_bin);
                fh.mid_bin = static_cast<uint16_t>((static_cast<uint32_t>(fh.start_bin) + fh.end_bin) >> 1);
                if (!is_decoy) {
                    append_sk(*conc1, sk1);
                    append_sk(*conc2, sk2);
                    if (is_dense_entity != nullptr) {
                        bool mates_ov = (conc1->ref_start < conc2->ref_end + static_cast<uint32_t>(K_MER))
                                     && (conc2->ref_start < conc1->ref_end + static_cast<uint32_t>(K_MER));
                        if (conc1->n_seeds == 1 && conc2->n_seeds == 1) {
                            fh.ani_y4 = 2U * (conc1->ooa1_y2 + conc2->ooa1_y2);
                            fh.ani_e4 = 2U * (conc1->ooa1_e2 + conc2->ooa1_e2);
                        } else if (conc1->n_seeds >= 2 && conc2->n_seeds >= 2) {
                            if (mates_ov) {
                                fh.ani_y4 = 2U * (conc1->ooa2_y2 + conc2->ooa2_y2);
                                fh.ani_e4 = 2U * (conc1->ooa2_e2 + conc2->ooa2_e2);
                            } else {
                                fh.ani_y4 = (conc1->ooa2_y2 + conc2->all_y2) + (conc2->ooa2_y2 + conc1->all_y2);
                                fh.ani_e4 = (conc1->ooa2_e2 + conc2->all_e2) + (conc2->ooa2_e2 + conc1->all_e2);
                            }
                        } else if (conc1->n_seeds >= 2) {
                            fh.ani_y4 = 2U * (conc1->ooa2_y2 + (mates_ov ? 0U : conc2->all_y2));
                            fh.ani_e4 = 2U * (conc1->ooa2_e2 + (mates_ov ? 0U : conc2->all_e2));
                        } else {
                            fh.ani_y4 = 2U * (conc2->ooa2_y2 + (mates_ov ? 0U : conc1->all_y2));
                            fh.ani_e4 = 2U * (conc2->ooa2_e2 + (mates_ov ? 0U : conc1->all_e2));
                        }
                    }
                }
            }
        } else {
            const ReadChain* pick = nullptr;
            bool pick_is_r1 = true;
            if (best1 && best2) {
                if (chain_better(*best2, *best1)) { pick = best2; pick_is_r1 = false; }
                else { pick = best1; pick_is_r1 = true; }
            } else if (best1) { pick = best1; pick_is_r1 = true; }
            else if (best2) { pick = best2; pick_is_r1 = false; }

            if (pick && pick->n_seeds >= static_cast<uint32_t>(MIN_CHAIN_SEEDS)) {
                fh.concordant = false;
                fh.score = pick->score;
                fh.n_seeds = pick->n_seeds;
                fh.ref_start_q = pick->ref_start >> POS_SHIFT;
                fh.ref_span_q = (pick->ref_end > pick->ref_start ? (pick->ref_end - pick->ref_start) : 0U) >> 4;
                fh.start_bin = pick->start_bin;
                fh.end_bin = pick->end_bin;
                fh.mid_bin = static_cast<uint16_t>((static_cast<uint32_t>(fh.start_bin) + fh.end_bin) >> 1);
                if (!is_decoy) {
                    append_sk(*pick, pick_is_r1 ? sk1 : sk2);
                    if (is_dense_entity != nullptr) {
                        bool dense = (is_dense_entity[eid] != 0);
                        if (!is_pe) {
                            fh.ani_y4 = 2U * pick->ooa2_y2;
                            fh.ani_e4 = 2U * pick->ooa2_e2;
                        } else {
                            const ReadChain* other = pick_is_r1 ? best2 : best1;
                            uint32_t oe2 = pick_is_r1 ? (dense ? r2_e2_all : r2_e2_base) : (dense ? r1_e2_all : r1_e2_base);
                            uint32_t oy2 = (other != nullptr) ? other->all_y2 : 0U;
                            if (other != nullptr && other->all_e2 > 0) oe2 = other->all_e2;
                            fh.ani_y4 = 2U * (pick->ooa2_y2 + oy2);
                            fh.ani_e4 = 2U * (pick->ooa2_e2 + oe2);
                        }
                    }
                }
            }
        }
        fh.sketch_end = static_cast<uint32_t>(out_sketches.size());

        if (fh.n_seeds >= static_cast<uint32_t>(MIN_CHAIN_SEEDS)) {
            bool dense = (is_dense_entity == nullptr) || (is_dense_entity[eid] != 0);
            fh.n_eligible = dense ? n_elig_all : n_elig_base;
            if (fh.n_eligible < fh.n_seeds) fh.n_eligible = fh.n_seeds;
            if (is_decoy) out_decoys.push_back(fh);
            else out_targets.push_back(fh);
        }

        i1 = e1;
        i2 = e2;
    }

    auto score_and_prune = [&](std::vector<FragHit>& hits) {
        if (hits.empty()) return;
        bool any_conc = false;
        double best_p = 0.0;
        uint32_t min_elig = UINT32_MAX;
        for (const auto& h : hits) {
            if (h.concordant) any_conc = true;
            double ph = (static_cast<double>(h.n_seeds) + 0.5) / (static_cast<double>(h.n_eligible) + 1.0);
            if (ph > best_p) best_p = ph;
            if (h.n_eligible < min_elig) min_elig = h.n_eligible;
        }
        // Only compute p_best across concordant hits if any concordant hit exists and has strong match.
        double best_p_conc = 0.0;
        if (any_conc) {
            for (const auto& h : hits) {
                if (h.concordant) {
                    double ph = (static_cast<double>(h.n_seeds) + 0.5) / (static_cast<double>(h.n_eligible) + 1.0);
                    if (ph > best_p_conc) best_p_conc = ph;
                }
            }
            if (best_p_conc >= best_p * 0.85) best_p = best_p_conc;
        }
        double e_ref = static_cast<double>(std::max<uint32_t>(1, min_elig));
        double max_dll = -1e30;
        for (auto& h : hits) {
            double dll = compute_rel_ll(h.n_seeds, h.n_eligible, best_p, e_ref);
            if (any_conc && !h.concordant) dll -= 1.0;
            h.dll = dll;
            if (dll > max_dll) max_dll = dll;
        }
        size_t w = 0;
        for (size_t r = 0; r < hits.size(); ++r) {
            double rel = hits[r].dll - max_dll; // <= 0
            if (rel >= -MAX_DLL_KEEP) {
                hits[r].dll = rel;
                int qd = static_cast<int>(std::llround(-rel * 4.0));
                hits[r].q_dll = static_cast<uint8_t>(std::clamp(qd, 0, static_cast<int>(MAX_QDLL)));
                hits[w++] = hits[r];
            }
        }
        hits.resize(w);
        std::sort(hits.begin(), hits.end(), [](const FragHit& a, const FragHit& b) {
            if (a.q_dll != b.q_dll) return a.q_dll < b.q_dll;
            return a.entity_id < b.entity_id;
        });
        // Keep ALL near-tied best hits (q_dll <= 4) so multi-strain species with > 32
        // near-identical genomes never silently lose a strain by alphabetical entity_id order.
        if (hits.size() > MAX_FRAG_CANDS) {
            size_t keep = MAX_FRAG_CANDS;
            while (keep < hits.size() && hits[keep].q_dll <= 4) ++keep;
            hits.resize(keep);
        }
    };

    score_and_prune(out_targets);
    score_and_prune(out_decoys);
}

} // namespace litd
