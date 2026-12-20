#pragma once
// LITTORAL: lightweight, strictly RC-invariant collinear seed chainer
// and paired-end concordant fragment scorer.
// Apache-2.0.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <utility>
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
    uint8_t has_tb;      // 1 if target chain recorded traceback for lazy OOA
    uint16_t start_bin;
    uint16_t end_bin;
    uint16_t pad2;       // sketch count in sketch_pool
    int32_t score;
    uint32_t n_seeds;
    uint32_t ref_start;
    uint32_t ref_end;
    uint32_t q_span;
    uint32_t anchor_end_idx;
    uint32_t tb_begin;
    uint32_t tb_len;
};

struct ChainOoa {
    uint32_t ooa1_y2 = 0, ooa1_e2 = 0;
    uint32_t ooa2_y2 = 0, ooa2_e2 = 0;
    uint32_t all_y2 = 0, all_e2 = 0;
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
    int32_t c1_idx;
    int32_t c2_idx;
    uint8_t pick_is_r1;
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
    std::vector<uint32_t> hit_mark;
    uint32_t hit_gen = 0;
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
inline ChainOoa count_ooa_lazy(const std::vector<Syncmer>& syncs,
                               const std::vector<uint8_t>& is_host,
                               bool dense,
                               const uint32_t* tb_idx, uint32_t tb_len,
                               std::vector<uint32_t>& hit_mark, uint32_t& hit_gen) noexcept {
    ChainOoa out{};
    const size_t ns = syncs.size();
    if (ns == 0) return out;
    if (hit_mark.size() < ns) {
        hit_mark.assign(ns, 0U);
        hit_gen = 0;
    }
    if (++hit_gen == 0) {
        std::fill(hit_mark.begin(), hit_mark.end(), 0U);
        hit_gen = 1;
    }
    const uint32_t gen = hit_gen;
    // Find 2 smallest and 2 largest distinct syncmer positions on the chain in O(tb_len).
    uint32_t min1 = UINT32_MAX, min2 = UINT32_MAX;
    uint32_t max1 = 0, max2 = 0;
    uint32_t m_dist = 0;
    for (uint32_t t = 0; t < tb_len; ++t) {
        uint32_t si = tb_idx[t];
        if (si >= ns) continue;
        if (hit_mark[si] == gen) continue;
        hit_mark[si] = gen;
        uint32_t p = syncs[si].pos;
        if (m_dist == 0) {
            min1 = max1 = p;
        } else {
            if (p < min1) { min2 = min1; min1 = p; }
            else if (p < min2) { min2 = p; }
            if (p > max1) { max2 = max1; max1 = p; }
            else if (p > max2) { max2 = p; }
        }
        ++m_dist;
    }
    const uint64_t thresh_base = threshold_from_frac(FRAC_BASE);
    const bool check_host = !is_host.empty();
    const int64_t fmin1 = (m_dist >= 1) ? (static_cast<int64_t>(min1) + K_MER) : INT64_MAX;
    const int64_t fmin2 = (m_dist >= 2) ? (static_cast<int64_t>(min2) + K_MER) : INT64_MAX;
    const int64_t rmax1 = (m_dist >= 1) ? (static_cast<int64_t>(max1) - K_MER) : INT64_MIN;
    const int64_t rmax2 = (m_dist >= 2) ? (static_cast<int64_t>(max2) - K_MER) : INT64_MIN;

    int64_t lf_a = -1000000, lf_1 = -1000000, lf_2 = -1000000;
    uint32_t ya_f = 0, ea_f = 0, y1_f = 0, e1_f = 0, y2_f = 0, e2_f = 0;
    for (size_t u = 0; u < ns; ++u) {
        if (check_host && is_host[u]) continue;
        if (!dense && syncs[u].hash > thresh_base) continue;
        int64_t p = static_cast<int64_t>(syncs[u].pos);
        uint32_t hit = (hit_mark[u] == gen) ? 1U : 0U;
        if (p - lf_a >= K_MER) { ++ea_f; ya_f += hit; lf_a = p; }
        if (p >= fmin1 && p - lf_1 >= K_MER) { ++e1_f; y1_f += hit; lf_1 = p; }
        if (p >= fmin2 && p - lf_2 >= K_MER) { ++e2_f; y2_f += hit; lf_2 = p; }
    }
    int64_t lr_a = 1000000000000LL, lr_1 = 1000000000000LL, lr_2 = 1000000000000LL;
    uint32_t ya_r = 0, ea_r = 0, y1_r = 0, e1_r = 0, y2_r = 0, e2_r = 0;
    for (size_t u = ns; u > 0; --u) {
        size_t idx = u - 1;
        if (check_host && is_host[idx]) continue;
        if (!dense && syncs[idx].hash > thresh_base) continue;
        int64_t p = static_cast<int64_t>(syncs[idx].pos);
        uint32_t hit = (hit_mark[idx] == gen) ? 1U : 0U;
        if (lr_a - p >= K_MER) { ++ea_r; ya_r += hit; lr_a = p; }
        if (p <= rmax1 && lr_1 - p >= K_MER) { ++e1_r; y1_r += hit; lr_1 = p; }
        if (p <= rmax2 && lr_2 - p >= K_MER) { ++e2_r; y2_r += hit; lr_2 = p; }
    }
    out.all_y2 = ya_f + ya_r; out.all_e2 = ea_f + ea_r;
    out.ooa1_y2 = y1_f + y1_r; out.ooa1_e2 = e1_f + e1_r;
    out.ooa2_y2 = y2_f + y2_r; out.ooa2_e2 = e2_f + e2_r;
    return out;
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
    (void)is_host;
    sc.tb_sync_idx.clear();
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
            rc.anchor_end_idx = static_cast<uint32_t>(sc.sketch_pool.size());
            if (ani_thresh != nullptr && !is_decoy && eid < n_targets) {
                uint64_t ath_key = ani_thresh[eid] >> key_shift;
                rc.has_tb = (is_dense_entity != nullptr) ? 1 : 0;
                rc.tb_begin = static_cast<uint32_t>(sc.tb_sync_idx.size());
                uint16_t si = a.sync_idx;
                if (si != UINT16_MAX && si < syncs.size()) {
                    if (rc.has_tb) sc.tb_sync_idx.push_back(si);
                    uint64_t h = syncs[si].hash;
                    if ((h >> key_shift) <= ath_key) {
                        uint32_t suf = static_cast<uint32_t>((h >> key_shift) & 0xFFFFFFFFULL);
                        sc.sketch_pool.push_back(suf);
                    }
                }
                rc.tb_len = static_cast<uint32_t>(sc.tb_sync_idx.size()) - rc.tb_begin;
                // pad2 stores the per-chain sketch hit count in sketch_pool (0 or 1 here).
                rc.pad2 = static_cast<uint16_t>(sc.sketch_pool.size() - static_cast<size_t>(rc.anchor_end_idx));
            }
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
            uint64_t ath_key = ani_thresh[eid] >> key_shift;
            rc.has_tb = (is_dense_entity != nullptr) ? 1 : 0;
            rc.tb_begin = static_cast<uint32_t>(sc.tb_sync_idx.size());
            int32_t cur = static_cast<int32_t>(best_idx);
            while (cur >= 0) {
                uint16_t si = sc.anchors[i + static_cast<size_t>(cur)].sync_idx;
                if (si != UINT16_MAX && si < syncs.size()) {
                    if (rc.has_tb) sc.tb_sync_idx.push_back(si);
                    uint64_t h = syncs[si].hash;
                    if ((h >> key_shift) <= ath_key) {
                        uint32_t suf = static_cast<uint32_t>((h >> key_shift) & 0xFFFFFFFFULL);
                        sc.sketch_pool.push_back(suf);
                    }
                }
                cur = sc.dp_parent[static_cast<size_t>(cur)];
            }
            rc.tb_len = static_cast<uint32_t>(sc.tb_sync_idx.size()) - rc.tb_begin;
            size_t cnt = sc.sketch_pool.size() - static_cast<size_t>(rc.anchor_end_idx);
            rc.pad2 = static_cast<uint16_t>(std::min<size_t>(cnt, 65535));
        }

        sc.chains.push_back(rc);
        i = j;
    }
}

struct RadixQueryItem {
    uint64_t h;
    uint32_t lo;
    uint32_t hi;
    uint32_t suf;
    uint32_t pos;
    uint16_t sync_idx;
    uint8_t is_rev;
    uint8_t mate_slot; // (tile_k << 1) | mate
};

// 4-stage software-prefetched batch radix lookup for a list of query syncmers into per-mate anchor vectors.
// Produces anchors in exact input order for each mate_slot (100% deterministic, byte-identical to sequential lookup).
inline void execute_batched_radix_gather(std::vector<RadixQueryItem>& items,
                                         const uint32_t* max_q_per_slot,
                                         std::vector<Anchor>* const* out_per_slot,
                                         const RadixTableView& tbl,
                                         std::vector<uint32_t>& hit_idx,
                                         std::vector<uint64_t>& hit_val) {
    const size_t n = items.size();
    if (!tbl.valid || n == 0) return;
    constexpr size_t PF = 16;
    const int kshift = tbl.key_shift;

    // Stage 1: prefix[pre..pre+1] lookup with lookahead prefetch.
    for (size_t i = 0; i < std::min(n, PF); ++i) {
        tbl.prefetch_prefix(items[i].h);
    }
    for (size_t i = 0; i < n; ++i) {
        if (i + PF < n) tbl.prefetch_prefix(items[i + PF].h);
        uint64_t key = items[i].h >> kshift;
        uint32_t pre = static_cast<uint32_t>(key >> 32);
        uint32_t suf = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
        uint32_t lo = tbl.prefix[pre];
        uint32_t hi = tbl.prefix[pre + 1];
        items[i].lo = lo;
        items[i].hi = hi;
        items[i].suf = suf;
    }

    // Stage 2: key_suf search (prefetching first cache line / midpoint ahead) -> compact hits.
    hit_idx.clear();
    for (size_t i = 0; i < std::min(n, PF); ++i) {
        uint32_t lo = items[i].lo, hi = items[i].hi;
        if (lo < hi) prefetch_r(tbl.key_suf + ((hi - lo <= 16U) ? lo : (lo + ((hi - lo) >> 1))));
    }
    for (size_t i = 0; i < n; ++i) {
        if (i + PF < n) {
            uint32_t nlo = items[i + PF].lo, nhi = items[i + PF].hi;
            if (nlo < nhi) prefetch_r(tbl.key_suf + ((nhi - nlo <= 16U) ? nlo : (nlo + ((nhi - nlo) >> 1))));
        }
        uint32_t lo = items[i].lo, hi = items[i].hi;
        if (lo == hi) continue;
        uint32_t pos = tbl.find_in_bucket(lo, hi, items[i].suf);
        if (pos != UINT32_MAX) {
            items[i].lo = pos;
            hit_idx.push_back(static_cast<uint32_t>(i));
        }
    }

    const size_t nh = hit_idx.size();
    if (nh == 0) return;

    // Stage 3: val[pos] fetch with prefetch ahead, and prefetch overflow for multi-posting hits.
    hit_val.resize(nh);
    for (size_t k = 0; k < std::min(nh, PF); ++k) {
        prefetch_r(tbl.val + items[hit_idx[k]].lo);
    }
    for (size_t k = 0; k < nh; ++k) {
        if (k + PF < nh) prefetch_r(tbl.val + items[hit_idx[k + PF]].lo);
        uint64_t v = tbl.val[items[hit_idx[k]].lo];
        hit_val[k] = v;
        if ((v & MULTI_BIT) != 0ULL) {
            prefetch_r(tbl.overflow + (v & ((1ULL << 40) - 1ULL)));
        }
    }

    // Stage 4: emit packed anchors into each mate's output vector in exact sync_idx order.
    for (size_t k = 0; k < nh; ++k) {
        const RadixQueryItem& it = items[hit_idx[k]];
        const uint64_t v = hit_val[k];
        std::vector<Anchor>& out = *out_per_slot[it.mate_slot];
        const uint32_t max_q = max_q_per_slot[it.mate_slot];
        const uint16_t sidx = it.sync_idx;
        const uint64_t* ptr = &v;
        uint32_t cnt = 1;
        if ((v & MULTI_BIT) != 0ULL) {
            ptr = tbl.overflow + (v & ((1ULL << 40) - 1ULL));
            cnt = static_cast<uint32_t>((v >> 40) & ((1ULL << 23) - 1ULL));
        }
        for (uint32_t c = 0; c < cnt; ++c) {
            uint64_t p = ptr[c];
            uint32_t eid = post_entity(p);
            uint32_t is_dec = post_is_decoy(p) ? 1U : 0U;
            uint8_t orient = static_cast<uint8_t>(it.is_rev ^ (post_is_rev(p) ? 1U : 0U));
            uint32_t rpos = post_pos_q(p) << POS_SHIFT;
            uint32_t dq = (orient == 0) ? it.pos : (max_q - it.pos);
            uint16_t b = static_cast<uint16_t>(post_bin(p));
            out.push_back(Anchor{(is_dec << 21) | (eid << 1) | orient, rpos, dq, b, sidx});
        }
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
    (void)ani_thresh; (void)n_targets;
    out_anchors.clear();
    if (!tbl.valid || syncs.empty() || read_len < static_cast<size_t>(K_MER)) return;
    const uint32_t max_q = static_cast<uint32_t>(read_len - static_cast<size_t>(K_MER));
    const size_t ns = syncs.size();
    constexpr size_t PF = 12;
    uint64_t inline_buf = 0;
    const uint64_t* ptr = nullptr;
    uint32_t cnt = 0;
    for (size_t si = 0; si < std::min(ns, PF); ++si) {
        if (is_host.empty() || !is_host[si]) tbl.prefetch_prefix(syncs[si].hash);
    }
    for (size_t si = 0; si < ns; ++si) {
        if (si + PF < ns && (is_host.empty() || !is_host[si + PF])) tbl.prefetch_prefix(syncs[si + PF].hash);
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
            out_anchors.push_back(Anchor{(is_dec << 21) | (eid << 1) | orient, rpos, dq, b, sidx});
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

inline bool verify_fr_overlap_delta(const char* seq1, size_t n1,
                                   const char* seq2, size_t n2,
                                   int64_t delta) noexcept {
    static constexpr uint8_t BASE_LUT[256] = {
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4
    };
    // Exact one-sided LLR for same-molecule FR overlap (p_match=0.95 vs random DNA 0.25, LR >= 1e8).
    static constexpr double LLR_MATCH = 1.3350010667323402;    // ln(0.95 / 0.25)
    static constexpr double LLR_MISMATCH = -2.70805020110221;  // ln(0.05 / 0.75)
    static constexpr double LLR_DIFF = LLR_MATCH - LLR_MISMATCH;
    static constexpr double LLR_THRESH = 18.420680743952367;   // ln(1e8)
    const int64_t ov_beg = std::max<int64_t>(0, delta);
    const int64_t ov_end = std::min<int64_t>(static_cast<int64_t>(n1), delta + static_cast<int64_t>(n2));
    const int64_t ov = ov_end - ov_beg;
    if (ov < static_cast<int64_t>(K_MER)) return false;
    const double max_mm_raw = (static_cast<double>(ov) * LLR_MATCH - LLR_THRESH) / LLR_DIFF;
    if (max_mm_raw < 0.0) return false;
    const int64_t max_mm_exit = static_cast<int64_t>(std::floor(max_mm_raw)) + 1;
    int64_t valid = 0, mm = 0;
    for (int64_t k = 0; k < ov; ++k) {
        uint8_t a = BASE_LUT[static_cast<unsigned char>(seq1[ov_beg + k])];
        int64_t j2 = static_cast<int64_t>(n2) - 1 - (ov_beg - delta + k);
        uint8_t b = BASE_LUT[static_cast<unsigned char>(seq2[j2])];
        if (a < 4U && b < 4U) {
            ++valid;
            if (a != static_cast<uint8_t>(3U - b)) {
                if (++mm > max_mm_exit) return false;
            }
        }
    }
    return (valid >= static_cast<int64_t>(K_MER))
        && (static_cast<double>(valid) * LLR_MATCH - static_cast<double>(mm) * LLR_DIFF >= LLR_THRESH);
}

// Symmetric (R1/R2-swap-invariant) check for whether paired-end reads overlap in FR orientation by >= K_MER.
inline bool reads_overlap_fr(const std::vector<Syncmer>& s1, uint32_t read_len1, const char* seq1,
                             const std::vector<Syncmer>& s2, uint32_t read_len2, const char* seq2) noexcept {
    if (read_len1 < static_cast<uint32_t>(K_MER) || read_len2 < static_cast<uint32_t>(K_MER)) return false;
    const int64_t n1 = static_cast<int64_t>(read_len1);
    const int64_t n2 = static_cast<int64_t>(read_len2);
    const int64_t kmer = static_cast<int64_t>(K_MER);
    const int64_t sum_max = n1 + n2 - 2 * kmer;
    const bool have_seq = (seq1 != nullptr && seq2 != nullptr);
    if (!s1.empty() && !s2.empty() && s1.size() <= 16384U / s2.size()) {
        for (const auto& a : s1) {
            for (const auto& b : s2) {
                if (a.hash == b.hash && a.is_rev != b.is_rev) {
                    int64_t pos_sum = static_cast<int64_t>(a.pos) + static_cast<int64_t>(b.pos);
                    if (pos_sum >= 0 && pos_sum <= sum_max) {
                        if (!have_seq) return true;
                        int64_t delta = pos_sum - (n2 - kmer);
                        if (verify_fr_overlap_delta(seq1, static_cast<size_t>(n1), seq2, static_cast<size_t>(n2), delta)) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    if (!have_seq || n1 > 1024 || n2 > 1024) return false;
    // Check inward overlaps (delta >= 0) first, then read-through/contained overlaps (delta < 0).
    for (int64_t delta = 0; delta <= n1 - kmer; ++delta) {
        if (verify_fr_overlap_delta(seq1, static_cast<size_t>(n1), seq2, static_cast<size_t>(n2), delta)) {
            return true;
        }
    }
    for (int64_t delta = -1; delta >= kmer - n2; --delta) {
        if (verify_fr_overlap_delta(seq1, static_cast<size_t>(n1), seq2, static_cast<size_t>(n2), delta)) {
            return true;
        }
    }
    return false;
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
                                    const std::vector<Syncmer>* s1 = nullptr,
                                    const std::vector<uint8_t>* h1 = nullptr,
                                    const std::vector<uint32_t>* tb1 = nullptr,
                                    const std::vector<Syncmer>* s2 = nullptr,
                                    const std::vector<uint8_t>* h2 = nullptr,
                                    const std::vector<uint32_t>* tb2 = nullptr,
                                    std::vector<uint32_t>* hit_mark = nullptr,
                                    uint32_t* hit_gen = nullptr,
                                    uint32_t read_len1 = 0,
                                    uint32_t read_len2 = 0,
                                    const char* seq1 = nullptr,
                                    const char* seq2 = nullptr) {
    out_targets.clear();
    out_decoys.clear();
    out_sketches.clear();

    size_t i1 = 0, i2 = 0;
    const size_t n1 = c1.size(), n2 = c2.size();

    // Lazily computed per-mate post-mask syncmer content signature for canonical tie-breaking.
    auto read_content_sig = [](const std::vector<Syncmer>* sv,
                               const std::vector<uint8_t>* hv) noexcept {
        uint32_t n_syn = sv ? static_cast<uint32_t>(sv->size()) : 0U;
        uint64_t h_acc = 0x9e3779b97f4a7c15ULL;
        if (sv) {
            const size_t hsz = hv ? hv->size() : 0U;
            for (size_t u = 0; u < sv->size(); ++u) {
                if (u < hsz && (*hv)[u]) continue;
                h_acc = lit::splitmix64(h_acc ^ (*sv)[u].hash ^ (static_cast<uint64_t>((*sv)[u].pos) << 32));
            }
        }
        return std::make_pair(n_syn, h_acc);
    };
    bool sig_ready = false;
    std::pair<uint32_t, uint64_t> sig1{0U, 0ULL}, sig2{0U, 0ULL};
    auto ensure_sigs = [&]() noexcept {
        if (!sig_ready) {
            sig1 = read_content_sig(s1, h1);
            sig2 = read_content_sig(s2, h2);
            sig_ready = true;
        }
    };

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

        int32_t best1_i = -1;
        for (size_t k = i1; k < e1; ++k) {
            if (best1_i < 0 || chain_better(c1[k], c1[best1_i])) best1_i = static_cast<int32_t>(k);
        }
        int32_t best2_i = -1;
        for (size_t k = i2; k < e2; ++k) {
            if (best2_i < 0 || chain_better(c2[k], c2[best2_i])) best2_i = static_cast<int32_t>(k);
        }

        int32_t conc1_i = -1, conc2_i = -1;
        int32_t conc_score = -1;
        if (is_pe && best1_i >= 0 && best2_i >= 0) {
            auto conc_tie_key = [&](const ReadChain& x, const ReadChain& y) noexcept {
                ensure_sigs();
                const bool x_is_fwd = (x.orient == 0);
                const ReadChain& fwd = x_is_fwd ? x : y;
                const ReadChain& rev = x_is_fwd ? y : x;
                const auto& fwd_sig = x_is_fwd ? sig1 : sig2;
                const auto& rev_sig = x_is_fwd ? sig2 : sig1;
                return std::make_tuple(
                    std::min(x.ref_start, y.ref_start),
                    std::max(x.ref_end, y.ref_end),
                    fwd.ref_start, fwd.ref_end,
                    rev.ref_start, rev.ref_end,
                    UINT32_MAX - fwd.n_seeds, UINT32_MAX - rev.n_seeds,
                    UINT32_MAX - fwd.q_span, UINT32_MAX - rev.q_span,
                    static_cast<uint16_t>(UINT16_MAX - fwd.pad2), static_cast<uint16_t>(UINT16_MAX - rev.pad2),
                    fwd_sig.first, fwd_sig.second,
                    rev_sig.first, rev_sig.second
                );
            };
            for (size_t a = i1; a < e1; ++a) {
                for (size_t b = i2; b < e2; ++b) {
                    if (is_concordant_fr(c1[a], c2[b])) {
                        int32_t sc = c1[a].score + c2[b].score + K_MER;
                        bool better = (conc1_i < 0) || (sc > conc_score)
                            || (sc == conc_score && conc_tie_key(c1[a], c2[b]) < conc_tie_key(c1[conc1_i], c2[conc2_i]));
                        if (better) {
                            conc_score = sc;
                            conc1_i = static_cast<int32_t>(a);
                            conc2_i = static_cast<int32_t>(b);
                        }
                    }
                }
            }
        }

        FragHit fh{};
        fh.entity_id = eid;
        fh.is_decoy = is_decoy;
        fh.sketch_begin = static_cast<uint32_t>(out_sketches.size());
        fh.c1_idx = -1;
        fh.c2_idx = -1;

        auto append_sk = [&](const ReadChain& rc, const std::vector<uint32_t>& sk) {
            if (rc.pad2 > 0 && !sk.empty()) {
                for (uint16_t u = 0; u < rc.pad2; ++u) {
                    out_sketches.push_back(sk[rc.anchor_end_idx + u]);
                }
            }
        };

        if (conc1_i >= 0 && conc2_i >= 0) {
            const ReadChain& conc1 = c1[conc1_i];
            const ReadChain& conc2 = c2[conc2_i];
            uint32_t tot_seeds = conc1.n_seeds + conc2.n_seeds;
            if (tot_seeds >= static_cast<uint32_t>(MIN_CHAIN_SEEDS)) {
                fh.concordant = true;
                fh.score = conc_score;
                fh.n_seeds = tot_seeds;
                uint32_t rstart = std::min(conc1.ref_start, conc2.ref_start);
                uint32_t rend = std::max(conc1.ref_end, conc2.ref_end);
                fh.ref_start_q = rstart >> POS_SHIFT;
                fh.ref_span_q = (rend > rstart ? (rend - rstart) : 0U) >> 4;
                fh.start_bin = std::min(conc1.start_bin, conc2.start_bin);
                fh.end_bin = std::max(conc1.end_bin, conc2.end_bin);
                fh.mid_bin = static_cast<uint16_t>((static_cast<uint32_t>(fh.start_bin) + fh.end_bin) >> 1);
                fh.c1_idx = conc1_i;
                fh.c2_idx = conc2_i;
                if (!is_decoy) {
                    append_sk(conc1, sk1);
                    append_sk(conc2, sk2);
                }
            }
        } else {
            int32_t pick_i = -1;
            bool pick_is_r1 = true;
            if (best1_i >= 0 && best2_i >= 0) {
                if (chain_better(c2[best2_i], c1[best1_i])) {
                    pick_i = best2_i;
                    pick_is_r1 = false;
                } else if (chain_better(c1[best1_i], c2[best2_i])) {
                    pick_i = best1_i;
                    pick_is_r1 = true;
                } else {
                    // Canonical, mate-swap-invariant tie-breaker when both mates tie on chain_better.
                    ensure_sigs();
                    auto mate_tie_key = [](const ReadChain& c,
                                           const std::pair<uint32_t, uint64_t>& sig) noexcept {
                        return std::make_tuple(c.orient, c.start_bin, c.end_bin, c.pad2, sig.first, sig.second);
                    };
                    if (mate_tie_key(c2[best2_i], sig2) > mate_tie_key(c1[best1_i], sig1)) {
                        pick_i = best2_i;
                        pick_is_r1 = false;
                    } else {
                        pick_i = best1_i;
                        pick_is_r1 = true;
                    }
                }
            } else if (best1_i >= 0) { pick_i = best1_i; pick_is_r1 = true; }
            else if (best2_i >= 0) { pick_i = best2_i; pick_is_r1 = false; }

            if (pick_i >= 0) {
                const ReadChain& pick = pick_is_r1 ? c1[pick_i] : c2[pick_i];
                if (pick.n_seeds >= static_cast<uint32_t>(MIN_CHAIN_SEEDS)) {
                    fh.concordant = false;
                    fh.score = pick.score;
                    fh.n_seeds = pick.n_seeds;
                    fh.ref_start_q = pick.ref_start >> POS_SHIFT;
                    fh.ref_span_q = (pick.ref_end > pick.ref_start ? (pick.ref_end - pick.ref_start) : 0U) >> 4;
                    fh.start_bin = pick.start_bin;
                    fh.end_bin = pick.end_bin;
                    fh.mid_bin = static_cast<uint16_t>((static_cast<uint32_t>(fh.start_bin) + fh.end_bin) >> 1);
                    fh.c1_idx = best1_i;
                    fh.c2_idx = best2_i;
                    fh.pick_is_r1 = pick_is_r1 ? 1 : 0;
                    if (!is_decoy) {
                        append_sk(pick, pick_is_r1 ? sk1 : sk2);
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
        if (hits.size() > MAX_FRAG_CANDS) {
            size_t keep = MAX_FRAG_CANDS;
            while (keep < hits.size() && hits[keep].q_dll <= 4) ++keep;
            hits.resize(keep);
        }
    };

    score_and_prune(out_targets);
    score_and_prune(out_decoys);

    // Lazily evaluate strong-Markov OOA disjoint syncmer counts strictly for tied-best target hits (q_dll <= 2).
    if (is_dense_entity != nullptr && s1 != nullptr && tb1 != nullptr && hit_mark != nullptr && hit_gen != nullptr && !out_targets.empty()) {
        static const std::vector<uint8_t> empty_h;
        static const std::vector<Syncmer> empty_s;
        const auto& hv1 = h1 ? *h1 : empty_h;
        const auto& hv2 = h2 ? *h2 : empty_h;
        const auto& sv2 = s2 ? *s2 : empty_s;
        int32_t uncond_e2[4] = {-1, -1, -1, -1}; // (mate << 1) | dense
        auto get_uncond = [&](int mate, bool dense) -> uint32_t {
            int key = (mate << 1) | (dense ? 1 : 0);
            if (uncond_e2[key] < 0) {
                uncond_e2[key] = static_cast<int32_t>(
                    (mate == 0) ? count_uncond_disjoint2(*s1, hv1, dense)
                                : count_uncond_disjoint2(sv2, hv2, dense));
            }
            return static_cast<uint32_t>(uncond_e2[key]);
        };
        auto eval_ooa = [&](const ReadChain& rc, int mate, bool dense) -> ChainOoa {
            if (!rc.has_tb) return ChainOoa{};
            const auto& sv = (mate == 0) ? *s1 : sv2;
            const auto& hv = (mate == 0) ? hv1 : hv2;
            const auto* tb = (mate == 0) ? tb1 : tb2;
            if (!tb) return ChainOoa{};
            if (rc.tb_len > 0 && (rc.tb_begin > tb->size() || rc.tb_len > tb->size() - rc.tb_begin)) {
                return ChainOoa{};
            }
            const uint32_t* ptr = (rc.tb_len > 0) ? (tb->data() + rc.tb_begin) : nullptr;
            return count_ooa_lazy(sv, hv, dense, ptr, rc.tb_len, *hit_mark, *hit_gen);
        };
        // Project a chain onto full read coordinates on the reference when read lengths are known;
        // otherwise fall back to the anchored chain extent with a K_MER margin.
        auto chain_ref_span = [&](const ReadChain& rc, int mate, bool& projected) noexcept -> std::pair<int64_t, int64_t> {
            const uint32_t rlen = (mate == 0) ? read_len1 : read_len2;
            const auto& sv = (mate == 0) ? *s1 : sv2;
            const auto* tb = (mate == 0) ? tb1 : tb2;
            if (rlen >= static_cast<uint32_t>(K_MER) && rc.has_tb && tb != nullptr
                && rc.tb_len > 0 && rc.tb_len == rc.n_seeds
                && rc.tb_begin <= tb->size() && rc.tb_len <= tb->size() - rc.tb_begin) {
                const uint32_t max_q_m = rlen - static_cast<uint32_t>(K_MER);
                // Traceback is pushed from best_idx (largest dir_q) back to chain start (smallest dir_q).
                const uint32_t si_first = (*tb)[rc.tb_begin + rc.tb_len - 1];
                const uint32_t si_last = (*tb)[rc.tb_begin];
                if (si_first < sv.size() && si_last < sv.size()
                    && sv[si_first].pos <= max_q_m && sv[si_last].pos <= max_q_m) {
                    const uint32_t dq_first = (rc.orient == 0) ? sv[si_first].pos : (max_q_m - sv[si_first].pos);
                    const uint32_t dq_last = (rc.orient == 0) ? sv[si_last].pos : (max_q_m - sv[si_last].pos);
                    const int64_t rbeg = static_cast<int64_t>(rc.ref_start) - static_cast<int64_t>(dq_first);
                    const int64_t rend = static_cast<int64_t>(rc.ref_end) + static_cast<int64_t>(max_q_m - dq_last);
                    projected = true;
                    return {rbeg, rend};
                }
            }
            projected = false;
            return {static_cast<int64_t>(rc.ref_start), static_cast<int64_t>(rc.ref_end)};
        };
        auto mates_overlap = [&](const ReadChain& a, int ma, const ReadChain& b, int mb) noexcept -> bool {
            bool pa = false, pb = false;
            auto sa = chain_ref_span(a, ma, pa);
            auto sb = chain_ref_span(b, mb, pb);
            if (pa && pb) {
                // Two mates can share a K_MER-length syncmer iff their projected spans overlap by >= K_MER.
                return (sa.first + static_cast<int64_t>(K_MER) <= sb.second)
                    && (sb.first + static_cast<int64_t>(K_MER) <= sa.second);
            }
            const int64_t pad = static_cast<int64_t>(K_MER);
            return (sa.first < sb.second + pad) && (sb.first < sa.second + pad);
        };
        bool fr_ov_ready = false;
        bool fr_ov_cached = false;
        auto pair_overlaps_fr = [&]() noexcept -> bool {
            if (!fr_ov_ready) {
                fr_ov_cached = is_pe && reads_overlap_fr(*s1, read_len1, seq1, sv2, read_len2, seq2);
                fr_ov_ready = true;
            }
            return fr_ov_cached;
        };
        for (auto& fh : out_targets) {
            if (fh.q_dll > 2) break;
            if (fh.is_decoy) continue;
            bool dense = (is_dense_entity[fh.entity_id] != 0);
            if (fh.concordant) {
                const ReadChain& conc1 = c1[fh.c1_idx];
                const ReadChain& conc2 = c2[fh.c2_idx];
                ChainOoa o1 = eval_ooa(conc1, 0, dense);
                ChainOoa o2 = eval_ooa(conc2, 1, dense);
                bool mates_ov = mates_overlap(conc1, 0, conc2, 1);
                if (conc1.n_seeds == 1 && conc2.n_seeds == 1) {
                    // Symmetrized (R1->R2) + (R2->R1) stopping-time weight is 1x per non-overlapping (1,1) pair;
                    // explicitly zero overlapping (1,1) pairs so shared syncmers/regions are not double-counted.
                    if (mates_ov) {
                        fh.ani_y4 = 0U;
                        fh.ani_e4 = 0U;
                    } else {
                        fh.ani_y4 = o1.ooa1_y2 + o2.ooa1_y2;
                        fh.ani_e4 = o1.ooa1_e2 + o2.ooa1_e2;
                    }
                } else if (conc1.n_seeds >= 2 && conc2.n_seeds >= 2) {
                    if (mates_ov) {
                        fh.ani_y4 = 2U * (o1.ooa2_y2 + o2.ooa2_y2);
                        fh.ani_e4 = 2U * (o1.ooa2_e2 + o2.ooa2_e2);
                    } else {
                        fh.ani_y4 = (o1.ooa2_y2 + o2.all_y2) + (o2.ooa2_y2 + o1.all_y2);
                        fh.ani_e4 = (o1.ooa2_e2 + o2.all_e2) + (o2.ooa2_e2 + o1.all_e2);
                    }
                } else if (conc1.n_seeds >= 2) {
                    if (mates_ov) {
                        fh.ani_y4 = 2U * o1.ooa2_y2;
                        fh.ani_e4 = 2U * o1.ooa2_e2;
                    } else {
                        fh.ani_y4 = (o1.ooa2_y2 + o2.all_y2) + o1.ooa1_y2;
                        fh.ani_e4 = (o1.ooa2_e2 + o2.all_e2) + o1.ooa1_e2;
                    }
                } else {
                    if (mates_ov) {
                        fh.ani_y4 = 2U * o2.ooa2_y2;
                        fh.ani_e4 = 2U * o2.ooa2_e2;
                    } else {
                        fh.ani_y4 = (o2.ooa2_y2 + o1.all_y2) + o2.ooa1_y2;
                        fh.ani_e4 = (o2.ooa2_e2 + o1.all_e2) + o2.ooa1_e2;
                    }
                }
            } else {
                bool pick_is_r1 = (fh.pick_is_r1 != 0);
                const ReadChain& pick = pick_is_r1 ? c1[fh.c1_idx] : c2[fh.c2_idx];
                ChainOoa op = eval_ooa(pick, pick_is_r1 ? 0 : 1, dense);
                if (!is_pe) {
                    fh.ani_y4 = 2U * op.ooa2_y2;
                    fh.ani_e4 = 2U * op.ooa2_e2;
                } else {
                    int32_t other_i = pick_is_r1 ? fh.c2_idx : fh.c1_idx;
                    bool handled_other = false;
                    if (other_i >= 0) {
                        const ReadChain& other = pick_is_r1 ? c2[other_i] : c1[other_i];
                        ChainOoa oo = eval_ooa(other, pick_is_r1 ? 1 : 0, dense);
                        if (oo.all_e2 > 0) {
                            bool mates_ov = mates_overlap(pick, pick_is_r1 ? 0 : 1, other, pick_is_r1 ? 1 : 0)
                                         || pair_overlaps_fr();
                            if (mates_ov) {
                                if (other.n_seeds == 1) {
                                    fh.ani_y4 = 2U * op.ooa2_y2;
                                    fh.ani_e4 = 2U * op.ooa2_e2;
                                } else {
                                    fh.ani_y4 = 2U * (op.ooa2_y2 + oo.ooa2_y2);
                                    fh.ani_e4 = 2U * (op.ooa2_e2 + oo.ooa2_e2);
                                }
                            } else if (other.n_seeds == 1) {
                                // Non-concordant 1+1 does not trigger discovery, so mate-first still stops at pick's 2nd seed.
                                fh.ani_y4 = 2U * op.ooa2_y2 + oo.all_y2;
                                fh.ani_e4 = 2U * op.ooa2_e2 + oo.all_e2;
                            } else {
                                fh.ani_y4 = (op.ooa2_y2 + oo.all_y2) + (oo.ooa2_y2 + op.all_y2);
                                fh.ani_e4 = (op.ooa2_e2 + oo.all_e2) + (oo.ooa2_e2 + op.all_e2);
                            }
                            handled_other = true;
                        }
                    }
                    if (!handled_other) {
                        if (pair_overlaps_fr()) {
                            // Drop the unmapped mate when the reads overlap in FR by >= K_MER so 2+0 matches
                            // the overlapping 2+1 and 2+2 conditioning uniformly.
                            fh.ani_y4 = 2U * op.ooa2_y2;
                            fh.ani_e4 = 2U * op.ooa2_e2;
                        } else {
                            uint32_t oe2 = get_uncond(pick_is_r1 ? 1 : 0, dense);
                            fh.ani_y4 = 2U * op.ooa2_y2;
                            fh.ani_e4 = 2U * op.ooa2_e2 + oe2;
                        }
                    }
                }
            }
        }
    }
}

} // namespace litd
