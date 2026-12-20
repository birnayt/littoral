#pragma once
// LITTORAL: deterministic batched read profiler, EC EM, reverse-decoy FDR,
// Lander-Waterman occupancy uniformity, ANI-calibrated taxonomic ascent, AMR profiling,
// and atomic TSV/JSON/unclassified-FASTQ.GZ output.
// Apache-2.0.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <condition_variable>
#include <mutex>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "chainer.hpp"
#include "index_io.hpp"
#include "io_util.hpp"
#include "stats.hpp"
#include "types.hpp"

namespace litd {

struct ProfileConfig {
    std::string index_path;
    std::string r1_path;
    std::string r2_path;
    std::string out_dir;
    int threads = 1;
    bool emit_unclassified = false;
    bool emit_reads = false;
};

namespace pdetail {

enum FragClass : uint8_t {
    FC_UNCLASSIFIED = 0,
    FC_HOST = 1,
    FC_LOW_COMPLEX = 2,
    FC_MICROBIAL = 3
};

struct EcKey {
    std::vector<std::pair<uint32_t, uint8_t>> m;
    bool operator==(const EcKey& o) const noexcept { return m == o.m; }
};

struct EcKeyHash {
    size_t operator()(const EcKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (const auto& [e, q] : k.m) {
            uint64_t v = (static_cast<uint64_t>(e) << 8) | q;
            h = lit::splitmix64(h ^ v);
        }
        return static_cast<size_t>(h);
    }
};

struct SketchEv {
    uint64_t ev; // (slot << 28) | fsig28
    uint8_t gb;
};

struct FragSlot {
    FragClass cls = FC_UNCLASSIFIED;
    uint32_t n_host_hits = 0;
    uint32_t n_host_elig = 0;
    bool fast_host = false;
    uint32_t frag_bases = 0;
    double sum_q_err = 0.0;
    uint32_t n_q_bases = 0;
    std::vector<FragHit> targets;
    std::vector<FragHit> decoys;
    std::vector<SketchEv> sketch_evs;
    std::vector<FragHit> amr_targets;
    std::vector<FragHit> amr_decoys;
};

static constexpr size_t CLS_TILE = 16;

struct BloomQueryItem {
    uint64_t h;
    uint32_t idx;
    uint8_t mslot; // (tile_k << 1) | mate
};

struct ThreadScratch {
    std::vector<Syncmer> s1[CLS_TILE], s2[CLS_TILE];
    std::vector<uint8_t> h1[CLS_TILE], h2[CLS_TILE];
    std::vector<Anchor> anc[CLS_TILE * 2];
    std::vector<BloomQueryItem> bloom_q;
    std::vector<RadixQueryItem> rq;
    std::vector<uint32_t> hit_idx;
    std::vector<uint64_t> hit_val;
    ChainScratch cs1, cs2;
    std::vector<uint32_t> hit_mark;
    uint32_t hit_gen = 0;
    std::vector<uint32_t> tmp_sk;
    std::vector<std::pair<uint64_t, uint64_t>> single_ec;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> pair_ec;
    std::unordered_map<EcKey, std::pair<uint64_t, uint64_t>, EcKeyHash> local_ec;
    EcKey eck;
};

inline uint64_t sig_hash(uint32_t ref_start_q, uint32_t ref_span_q) noexcept {
    return lit::splitmix64((static_cast<uint64_t>(ref_start_q) << 24) ^ static_cast<uint64_t>(ref_span_q));
}

inline void accumulate_qual(const std::string& qual, const double* phred_lut,
                            double& sum_err, uint32_t& n_q) noexcept {
    if (qual.empty()) return;
    const size_t n = qual.size();
    double se = 0.0;
    for (size_t i = 0; i < n; ++i) {
        se += phred_lut[static_cast<unsigned char>(qual[i])];
    }
    sum_err += se;
    n_q += static_cast<uint32_t>(n);
}

inline std::string fmt_f(double x, int prec, uint64_t& nan_c, uint64_t& inf_c) {
    double v = sanitize_finite(x, 0.0, nan_c, inf_c);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    if (std::strcmp(buf, "-0.000000") == 0 || std::strcmp(buf, "-0.00000000") == 0 || std::strcmp(buf, "-0.0000") == 0 || std::strcmp(buf, "-0.00") == 0) {
        return std::string(buf + 1);
    }
    return std::string(buf);
}

inline std::string fmt_sci(double x, uint64_t& nan_c, uint64_t& inf_c) {
    double v = sanitize_finite(x, 1.0, nan_c, inf_c);
    char buf[64];
    if (v == 0.0) return "0";
    if (v >= 1e-4 && v <= 1e6) {
        std::snprintf(buf, sizeof(buf), "%.6f", v);
    } else {
        std::snprintf(buf, sizeof(buf), "%.4e", v);
    }
    return std::string(buf);
}

inline double get_peak_rss_mb() noexcept {
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    #ifdef __APPLE__
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
    #else
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
    #endif
}

inline bool write_fq_gz(lit::StrictGzWriter& gz, const lit::SeqRecord& rec, bool as_fastq, std::string& buf) {
    buf.clear();
    if (as_fastq || !rec.qual.empty()) {
        buf.reserve(rec.name.size() + rec.seq.size() + rec.qual.size() + 6);
        buf.push_back('@');
        buf.append(rec.name);
        buf.push_back('\n');
        buf.append(rec.seq);
        buf.append("\n+\n");
        buf.append(rec.qual);
        buf.push_back('\n');
    } else {
        buf.reserve(rec.name.size() + rec.seq.size() + 4);
        buf.push_back('>');
        buf.append(rec.name);
        buf.push_back('\n');
        buf.append(rec.seq);
        buf.push_back('\n');
    }
    return gz.write(buf.data(), buf.size());
}

} // namespace pdetail

inline int profile_reads(const ProfileConfig& cfg) {
    const auto t_start = std::chrono::steady_clock::now();
    const bool is_pe = !cfg.r2_path.empty();

    // 1. Validate output safety FIRST (refuse any symlink at out_dir or target outputs -> exit 3).
    {
        std::string od_clean = cfg.out_dir;
        while (od_clean.size() > 1 && od_clean.back() == '/') od_clean.pop_back();
        if (lit::is_symlink_path(od_clean)) {
        std::cerr << "error: refusing symlink in out-dir: " << cfg.out_dir << "\n";
        return lit::EXIT_SAFETY_ERR;
        }
    }
    const std::string p_species = cfg.out_dir + "/species.tsv";
    const std::string p_strains = cfg.out_dir + "/strains.tsv";
    const std::string p_tax = cfg.out_dir + "/taxonomy.tsv";
    const std::string p_amr = cfg.out_dir + "/amr.tsv";
    const std::string p_sum = cfg.out_dir + "/summary.json";
    const std::string p_uncls = cfg.out_dir + "/unclassified.fastq.gz";
    const std::string p_reads = cfg.out_dir + "/reads.tsv";
    const std::string outs[7] = {p_species, p_strains, p_tax, p_amr, p_sum, p_uncls, p_reads};
    for (const auto& op : outs) {
        if (lit::is_symlink_path(op)) {
            std::cerr << "error: refusing symlink output file: " << op << "\n";
            return lit::EXIT_SAFETY_ERR;
        }
    }

    // 2. Validate & open index BEFORE touching FASTQ (so empty FASTQ + missing index -> exit 2!).
    MappedIndex idx;
    std::string err;
    if (!idx.open(cfg.index_path, err)) {
        std::cerr << "error: " << err << "\n";
        return lit::EXIT_INPUT_ERR;
    }

    // 3. Open input FASTQ/FASTA reader(s).
    lit::SeqReader sr1, sr2;
    if (!sr1.open(cfg.r1_path, err)) {
        std::cerr << "error: " << err << "\n";
        return lit::EXIT_INPUT_ERR;
    }
    if (is_pe && !sr2.open(cfg.r2_path, err)) {
        std::cerr << "error: " << err << "\n";
        return lit::EXIT_INPUT_ERR;
    }

    // 4. Prepare per-entity metadata caches.
    const uint32_t ng = idx.hdr.n_genomes;
    const uint32_t ns = idx.hdr.n_species;
    const uint32_t na = idx.hdr.n_amr;
    const uint64_t thresh_base = threshold_from_frac(FRAC_BASE);

    std::vector<uint8_t> is_dense(ng, 0);
    std::vector<uint64_t> ani_thresh_k54(ng, 0);
    std::vector<uint64_t> ani_thresh_raw(ng, 0);
    for (uint32_t g = 0; g < ng; ++g) {
        is_dense[g] = (idx.genomes[g].sample_frac >= 0.999) ? 1 : 0;
        ani_thresh_raw[g] = idx.genomes[g].ani_sketch_thresh;
        ani_thresh_k54[g] = idx.genomes[g].ani_sketch_thresh >> KEY54_SHIFT;
    }

    double phred_lut[256];
    for (int i = 0; i < 256; ++i) {
        int q = std::clamp(i - 33, 0, 93);
        phred_lut[i] = std::pow(10.0, -static_cast<double>(q) / 10.0);
    }

    // Per-genome accumulators (compact fixed-RAM!).
    std::vector<uint64_t> g_raw_best(ng, 0), g_raw_sp_uniq(ng, 0), g_raw_st_uniq(ng, 0);
    std::vector<uint64_t> g_dedup_best(static_cast<size_t>(ng) * DEDUP_WORDS, 0ULL);
    std::vector<uint64_t> g_dedup_sp_uniq(static_cast<size_t>(ng) * DEDUP_WORDS, 0ULL);
    std::vector<uint64_t> g_dedup_st_uniq(static_cast<size_t>(ng) * DEDUP_WORDS, 0ULL);
    std::vector<uint64_t> g_bins_best(static_cast<size_t>(ng) * BIN_WORDS, 0ULL);
    std::vector<uint64_t> g_bins_sp_uniq(static_cast<size_t>(ng) * BIN_WORDS, 0ULL);
    std::vector<uint64_t> g_bins_st_uniq(static_cast<size_t>(ng) * BIN_WORDS, 0ULL);
    std::vector<uint64_t> g_sum_n(ng, 0), g_sum_e(ng, 0), g_n_chains(ng, 0);
    std::vector<uint64_t> g_sum_qerr_fp(ng, 0);
    std::vector<uint64_t> g_n_qbases(ng, 0);

    // Per-species accumulators.
    std::vector<uint64_t> s_raw_best(ns, 0), s_raw_sp_uniq(ns, 0);
    std::vector<uint64_t> s_dedup_best(static_cast<size_t>(ns) * DEDUP_WORDS, 0ULL);
    std::vector<uint64_t> s_dedup_sp_uniq(static_cast<size_t>(ns) * DEDUP_WORDS, 0ULL);

    // Per-decoy accumulators (lazily allocate bitsets only for decoys hit >= 1 time).
    std::vector<uint64_t> dg_raw_sp_uniq(ng, 0);
    std::vector<std::vector<uint64_t>> dg_dedup_sp_uniq(ng);
    std::vector<std::vector<uint64_t>> dg_bins_sp_uniq(ng);
    std::vector<uint64_t> ds_raw_sp_uniq(ns, 0);
    std::vector<std::vector<uint64_t>> ds_dedup_sp_uniq(ns);

    // Per-AMR accumulators.
    std::vector<uint64_t> a_raw_best(na, 0);
    std::vector<uint64_t> a_bins(static_cast<size_t>(na) * 4, 0ULL); // 256 bits/gene
    std::vector<uint64_t> a_cov_bases(na, 0);
    std::vector<uint64_t> a_sum_n(na, 0), a_sum_e(na, 0), a_n_chains(na, 0);
    std::vector<uint64_t> a_decoy_hits(na, 0);
    std::vector<std::array<uint64_t, 4>> a_decoy_bins(na);
    for (auto& x : a_decoy_bins) x.fill(0ULL);

    std::unordered_map<pdetail::EcKey, std::pair<uint64_t, uint64_t>, pdetail::EcKeyHash> ec_map;
    std::unordered_map<pdetail::EcKey, std::pair<uint64_t, uint64_t>, pdetail::EcKeyHash> amr_ec_map;

    uint64_t n_reads_input = 0;
    uint64_t n_bases_input = 0;
    uint64_t n_reads_host = 0;
    uint64_t n_reads_lc = 0;
    uint64_t n_reads_micro = 0;
    uint64_t n_reads_uncls = 0;
    uint64_t host_sum_h = 0, host_sum_n = 0, host_fast_cnt = 0;
    double global_qerr_sum = 0.0;
    uint64_t global_qerr_cnt = 0;

    // Optional streaming temp outputs for --emit-unclassified and --emit-reads.
    int drc = lit::ensure_dir_no_symlink(cfg.out_dir);
    if (drc != lit::EXIT_OK) {
        std::cerr << "error: cannot prepare out-dir: " << cfg.out_dir << "\n";
        return drc;
    }
    std::string pid_s = std::to_string(static_cast<long long>(getpid()));
    std::string uncls_tmp = p_uncls + ".tmp." + pid_s;
    std::string reads_tmp = p_reads + ".tmp." + pid_s;
    lit::StrictGzWriter gz_uncls;
    std::string uncls_line_buf;
    FILE* fp_reads = nullptr;
    auto cleanup_opt = [&]() {
        if (gz_uncls.is_open()) gz_uncls.abort_close();
        if (fp_reads) { std::fclose(fp_reads); fp_reads = nullptr; }
        if (cfg.emit_unclassified) ::unlink(uncls_tmp.c_str());
        if (cfg.emit_reads) ::unlink(reads_tmp.c_str());
    };
    if (cfg.emit_unclassified) {
        if (lit::is_symlink_path(uncls_tmp)) return lit::EXIT_SAFETY_ERR;
        if (!gz_uncls.open(uncls_tmp, 1)) { std::cerr << "error: cannot open unclassified.fastq.gz tmp\n"; return lit::EXIT_INPUT_ERR; }
    }
    if (cfg.emit_reads) {
        if (lit::is_symlink_path(reads_tmp)) { cleanup_opt(); return lit::EXIT_SAFETY_ERR; }
        fp_reads = std::fopen(reads_tmp.c_str(), "wb");
        if (!fp_reads) { cleanup_opt(); std::cerr << "error: cannot open reads.tsv tmp\n"; return lit::EXIT_INPUT_ERR; }
        std::fputs("read_id\tstatus\ttop_species_taxid\ttop_genome_id\tn_seeds\n", fp_reads);
    }

    struct OoaAcc {
        uint64_t n = 0, y4 = 0, e4 = 0, yy16 = 0, ye16 = 0, ee16 = 0;
        uint64_t sum_n = 0, sum_e = 0, n_chains = 0;
        uint64_t sum_qerr_fp = 0, n_qbases = 0;
    };
    struct SpSetHash {
        size_t operator()(const std::vector<uint32_t>& v) const noexcept {
            uint64_t h = 0x9e3779b97f4a7c15ULL ^ v.size();
            for (uint32_t x : v) h = lit::splitmix64(h ^ x);
            return static_cast<size_t>(h);
        }
    };
    struct ShSpGroup {
        uint32_t id = 0;
        std::vector<uint32_t> sps;
        std::vector<std::pair<uint32_t, OoaAcc>> g_acc; // small sorted/linear list of tied-best genomes
        OoaAcc& get_g(uint32_t g) {
            for (auto& kv : g_acc) if (kv.first == g) return kv.second;
            g_acc.emplace_back(g, OoaAcc{});
            return g_acc.back().second;
        }
    };
    std::unordered_map<std::vector<uint32_t>, uint32_t, SpSetHash> sh_grp_map;
    std::vector<ShSpGroup> sh_groups;
    std::vector<uint32_t> tmp_sp_set;
    struct ShSkEv { uint64_t ev; uint32_t grp_id; uint8_t gb; };
    struct ShBinEv { uint64_t ev; uint32_t grp_id; };
    std::vector<uint64_t> sketch_events;
    std::vector<ShSkEv> sketch_events_sh;
    std::vector<uint64_t> spu_bin_events;
    std::vector<ShBinEv> bin_events_sh;
    std::vector<uint32_t> g_spu_bin_cnt(ng, 0);
    constexpr size_t SK_EVENT_COMPACT = 16000000ULL;
    size_t sk_next_compact = SK_EVENT_COMPACT;
    size_t sk_sh_next_compact = SK_EVENT_COMPACT;
    size_t bin_next_compact = SK_EVENT_COMPACT;
    size_t bin_sh_next_compact = SK_EVENT_COMPACT;
    auto bin_below_min_frac = [&](uint32_t g) noexcept -> bool {
        return static_cast<double>(g_spu_bin_cnt[g]) < MIN_UNIFORMITY_UNIQ * static_cast<double>(idx.genomes[g].n_bins_indexable);
    };
    std::vector<uint8_t> sketch_blk(idx.hdr.total_sketch_hashes, 255U);
    std::vector<uint64_t> g_ooa_y4(ng, 0), g_ooa_e4(ng, 0), g_ooa_yy16(ng, 0), g_ooa_ye16(ng, 0), g_ooa_ee16(ng, 0);
    std::vector<uint64_t> g_ooa_n(ng, 0);
    std::vector<uint32_t> sp_best_list;
    // 5. Batched streaming loop (double-buffered producer when threads >= 2;
    //    deterministic slot processing -> exact 1t == Nt).
    ec_map.reserve(1 << 17);
    std::vector<std::pair<uint64_t, uint64_t>> single_ec_cnt(ng, {0ULL, 0ULL});
    const size_t batch_cap = is_pe ? 16384 : 32768;
    static constexpr size_t BATCH_MAX_BASES = 32ULL << 20;
    const int nthreads = std::max(1, cfg.threads);
    const bool use_async_io = (nthreads >= 2);
    struct ReadBatch {
        std::vector<lit::SeqRecord> b1;
        std::vector<lit::SeqRecord> b2;
        size_t got1 = 0;
        size_t got2 = 0;
        bool ok1 = true;
        bool ok2 = true;
        bool is_fq1 = false;
        bool is_fq2 = false;
        std::string err1;
        std::string err2;
    };
    ReadBatch rbufs[2];
    rbufs[0].b1.resize(batch_cap);
    if (is_pe) rbufs[0].b2.resize(batch_cap);
    if (use_async_io) {
        rbufs[1].b1.resize(batch_cap);
        if (is_pe) rbufs[1].b2.resize(batch_cap);
    }

    auto fill_batch = [&](ReadBatch& dst) {
        dst.got1 = 0; dst.got2 = 0;
        dst.ok1 = true; dst.ok2 = true;
        dst.err1.clear(); dst.err2.clear();
        if (is_pe && nthreads >= 2) {
            std::thread t2([&]() {
                while (dst.got2 < batch_cap && sr2.next(dst.b2[dst.got2], dst.err2)) ++dst.got2;
                dst.ok2 = sr2.ok();
                dst.is_fq2 = sr2.is_fastq();
            });
            while (dst.got1 < batch_cap && sr1.next(dst.b1[dst.got1], dst.err1)) ++dst.got1;
            dst.ok1 = sr1.ok();
            dst.is_fq1 = sr1.is_fastq();
            t2.join();
        } else {
            size_t bb = 0;
            while (dst.got1 < batch_cap && (dst.got1 == 0 || is_pe || bb < BATCH_MAX_BASES) && sr1.next(dst.b1[dst.got1], dst.err1)) {
                bb += dst.b1[dst.got1].seq.size();
                ++dst.got1;
            }
            dst.ok1 = sr1.ok();
            dst.is_fq1 = sr1.is_fastq();
            if (is_pe) {
                while (dst.got2 < batch_cap && sr2.next(dst.b2[dst.got2], dst.err2)) ++dst.got2;
                dst.ok2 = sr2.ok();
                dst.is_fq2 = sr2.is_fastq();
            }
        }
    };

    std::mutex io_mtx;
    std::condition_variable io_cv;
    bool buf_ready[2] = {false, false};
    bool buf_free[2] = {true, true};
    bool io_stop = false;
    std::thread io_thread;
    if (use_async_io) {
        io_thread = std::thread([&]() {
            int p = 0;
            while (true) {
                {
                    std::unique_lock<std::mutex> lk(io_mtx);
                    io_cv.wait(lk, [&]() { return io_stop || buf_free[p]; });
                    if (io_stop) break;
                    buf_free[p] = false;
                }
                fill_batch(rbufs[p]);
                bool done = (!rbufs[p].ok1 || (is_pe && !rbufs[p].ok2) || (is_pe && rbufs[p].got1 != rbufs[p].got2) || rbufs[p].got1 == 0);
                {
                    std::lock_guard<std::mutex> lk(io_mtx);
                    buf_ready[p] = true;
                }
                io_cv.notify_one();
                if (done) break;
                p ^= 1;
            }
        });
    }
    struct IoJoinGuard {
        std::mutex& m; std::condition_variable& cv; bool& stop; std::thread& th;
        ~IoJoinGuard() {
            if (th.joinable()) {
                { std::lock_guard<std::mutex> lk(m); stop = true; }
                cv.notify_one();
                th.join();
            }
        }
    } io_guard{io_mtx, io_cv, io_stop, io_thread};

    std::vector<pdetail::FragSlot> slots(batch_cap);
    std::vector<pdetail::ThreadScratch> tscratch(static_cast<size_t>(nthreads));
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> pair_ec_map;
    for (auto& ts : tscratch) {
        ts.single_ec.assign(ng, {0ULL, 0ULL});
        ts.bloom_q.reserve(1024);
        ts.rq.reserve(1024);
    }
    const double host_fpr = idx.hdr.host_fpr;
    const bool has_host = idx.host_bloom.valid;
    const bool has_amr = idx.amr_tbl.valid;
    int cur_buf = 0;

    while (true) {
        if (use_async_io) {
            std::unique_lock<std::mutex> lk(io_mtx);
            io_cv.wait(lk, [&]() { return buf_ready[cur_buf]; });
            buf_ready[cur_buf] = false;
        } else {
            fill_batch(rbufs[0]);
        }
        const ReadBatch& rb = rbufs[use_async_io ? cur_buf : 0];
        const auto& b1 = rb.b1;
        const auto& b2 = rb.b2;
        const size_t got1 = rb.got1;

        if (!rb.ok1 || (is_pe && !rb.ok2)) {
            cleanup_opt();
            std::cerr << "error reading input: " << (!rb.ok1 ? rb.err1 : rb.err2) << "\n";
            return lit::EXIT_INPUT_ERR;
        }
        if (is_pe && got1 != rb.got2) {
            cleanup_opt();
            std::cerr << "error: mismatched R1/R2 read counts\n";
            return lit::EXIT_INPUT_ERR;
        }
        if (got1 == 0) break;

        // Classify tiles of CLS_TILE fragments into disjoint slots[i] with software-prefetched
        // host Bloom and 4-stage radix lookups for high DRAM MLP (byte-identical to sequential).
        const size_t n_tiles = (got1 + pdetail::CLS_TILE - 1) / pdetail::CLS_TILE;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 4)
        #endif
        for (size_t tile = 0; tile < n_tiles; ++tile) {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            auto& ts = tscratch[static_cast<size_t>(tid)];
            const size_t i0 = tile * pdetail::CLS_TILE;
            const size_t tk = std::min(pdetail::CLS_TILE, got1 - i0);

            uint8_t alive[pdetail::CLS_TILE] = {0};
            uint32_t hh[pdetail::CLS_TILE] = {0};
            uint32_t he[pdetail::CLS_TILE] = {0};
            uint32_t elig_all[pdetail::CLS_TILE] = {0};
            uint32_t elig_base[pdetail::CLS_TILE] = {0};
            uint32_t max_q[pdetail::CLS_TILE * 2] = {0};
            std::vector<Anchor>* anc_ptrs[pdetail::CLS_TILE * 2];
            for (size_t m = 0; m < tk * 2; ++m) anc_ptrs[m] = &ts.anc[m];

            ts.bloom_q.clear();
            for (size_t k = 0; k < tk; ++k) {
                const size_t i = i0 + k;
                auto& sl = slots[i];
                sl.cls = pdetail::FC_UNCLASSIFIED;
                sl.n_host_hits = 0;
                sl.n_host_elig = 0;
                sl.fast_host = false;
                sl.frag_bases = static_cast<uint32_t>(b1[i].seq.size() + (is_pe ? b2[i].seq.size() : 0));
                sl.sum_q_err = 0.0;
                sl.n_q_bases = 0;
                sl.targets.clear();
                sl.decoys.clear();
                sl.sketch_evs.clear();
                sl.amr_targets.clear();
                sl.amr_decoys.clear();

                bool lc1 = lit::is_low_complexity_seq(b1[i].seq);
                bool lc2 = is_pe ? lit::is_low_complexity_seq(b2[i].seq) : true;
                if (lc1 && lc2) {
                    sl.cls = pdetail::FC_LOW_COMPLEX;
                    continue;
                }
                if (!lc1) pdetail::accumulate_qual(b1[i].qual, phred_lut, sl.sum_q_err, sl.n_q_bases);
                if (is_pe && !lc2) pdetail::accumulate_qual(b2[i].qual, phred_lut, sl.sum_q_err, sl.n_q_bases);

                alive[k] = 1;
                ts.s1[k].clear(); ts.s2[k].clear();
                ts.h1[k].clear(); ts.h2[k].clear();
                auto extract_mate = [&](const std::string& seq, std::vector<Syncmer>& sv, uint8_t mslot) {
                    if (seq.size() >= static_cast<size_t>(K_MER)) {
                        max_q[mslot] = static_cast<uint32_t>(seq.size() - static_cast<size_t>(K_MER));
                    }
                    extract_open_syncmers(seq.data(), seq.size(), [&](uint32_t pos, bool is_rev, uint64_t h) {
                        uint32_t sidx = static_cast<uint32_t>(sv.size());
                        sv.push_back({h, pos, static_cast<uint8_t>(is_rev ? 1 : 0)});
                        if (has_host) {
                            ts.bloom_q.push_back({h, sidx, mslot});
                        } else {
                            ++elig_all[k];
                            if (h <= thresh_base) ++elig_base[k];
                        }
                    });
                };
                if (!lc1) extract_mate(b1[i].seq, ts.s1[k], static_cast<uint8_t>(k * 2));
                if (is_pe && !lc2) extract_mate(b2[i].seq, ts.s2[k], static_cast<uint8_t>(k * 2 + 1));
                if (has_host) {
                    ts.h1[k].resize(ts.s1[k].size());
                    ts.h2[k].resize(ts.s2[k].size());
                    he[k] = static_cast<uint32_t>(ts.s1[k].size() + ts.s2[k].size());
                }
            }

            // Software-prefetched blocked-Bloom host lookup across the entire tile.
            if (has_host && !ts.bloom_q.empty()) {
                const size_t nb = ts.bloom_q.size();
                constexpr size_t PF = 16;
                for (size_t u = 0; u < std::min(nb, PF); ++u) idx.host_bloom.prefetch(ts.bloom_q[u].h);
                for (size_t u = 0; u < nb; ++u) {
                    if (u + PF < nb) idx.host_bloom.prefetch(ts.bloom_q[u + PF].h);
                    const auto& bq = ts.bloom_q[u];
                    bool hit = idx.host_bloom.contains(bq.h);
                    size_t k = bq.mslot >> 1;
                    if ((bq.mslot & 1U) == 0U) ts.h1[k][bq.idx] = static_cast<uint8_t>(hit ? 1 : 0);
                    else ts.h2[k][bq.idx] = static_cast<uint8_t>(hit ? 1 : 0);
                    if (hit) {
                        ++hh[k];
                    } else {
                        ++elig_all[k];
                        if (bq.h <= thresh_base) ++elig_base[k];
                    }
                }
            }

            // Fast-path host depletion.
            bool any_micro = false;
            for (size_t k = 0; k < tk; ++k) {
                if (!alive[k]) continue;
                auto& sl = slots[i0 + k];
                sl.n_host_hits = hh[k];
                sl.n_host_elig = he[k];
                if (has_host && hh[k] >= 2 && he[k] > 0) {
                    double frac = static_cast<double>(hh[k]) / static_cast<double>(he[k]);
                    double p0 = std::clamp(host_fpr, 1e-6, 0.20);
                    if (frac >= std::max(0.05, 5.0 * p0) && log_binom_sf(hh[k], he[k], p0) < -11.5129) {
                        sl.cls = pdetail::FC_HOST;
                        sl.fast_host = true;
                        alive[k] = 0;
                        continue;
                    }
                }
                if (elig_all[k] >= static_cast<uint32_t>(MIN_CHAIN_SEEDS)) {
                    any_micro = true;
                }
            }

            auto build_rq = [&](bool collect_sidx) {
                ts.rq.clear();
                for (size_t k = 0; k < tk; ++k) {
                    if (!alive[k] || elig_all[k] < static_cast<uint32_t>(MIN_CHAIN_SEEDS)) continue;
                    ts.anc[k * 2].clear();
                    ts.anc[k * 2 + 1].clear();
                    const auto& s1v = ts.s1[k];
                    const auto& h1v = ts.h1[k];
                    for (size_t si = 0; si < s1v.size(); ++si) {
                        if (has_host && h1v[si]) continue;
                        uint16_t sidx = (collect_sidx && si < 65535) ? static_cast<uint16_t>(si) : UINT16_MAX;
                        ts.rq.push_back({s1v[si].hash, 0, 0, 0, s1v[si].pos, sidx, s1v[si].is_rev, static_cast<uint8_t>(k * 2)});
                    }
                    if (is_pe) {
                        const auto& s2v = ts.s2[k];
                        const auto& h2v = ts.h2[k];
                        for (size_t si = 0; si < s2v.size(); ++si) {
                            if (has_host && h2v[si]) continue;
                            uint16_t sidx = (collect_sidx && si < 65535) ? static_cast<uint16_t>(si) : UINT16_MAX;
                            ts.rq.push_back({s2v[si].hash, 0, 0, 0, s2v[si].pos, sidx, s2v[si].is_rev, static_cast<uint8_t>(k * 2 + 1)});
                        }
                    }
                }
            };

            // Microbial collinear chaining (targets + 1:1 reverse decoys).
            if (any_micro && idx.main_tbl.valid) {
                build_rq(true);
                execute_batched_radix_gather(ts.rq, max_q, anc_ptrs, idx.main_tbl, ts.hit_idx, ts.hit_val);
                for (size_t k = 0; k < tk; ++k) {
                    if (!alive[k] || elig_all[k] < static_cast<uint32_t>(MIN_CHAIN_SEEDS)) continue;
                    auto& sl = slots[i0 + k];
                    ts.cs1.anchors.swap(ts.anc[k * 2]);
                    chain_read_anchors(ts.cs1, ts.s1[k], ani_thresh_raw.data(), ng, KEY54_SHIFT, &ts.h1[k], is_dense.data());
                    ts.cs1.anchors.swap(ts.anc[k * 2]);
                    if (is_pe) {
                        ts.cs2.anchors.swap(ts.anc[k * 2 + 1]);
                        chain_read_anchors(ts.cs2, ts.s2[k], ani_thresh_raw.data(), ng, KEY54_SHIFT, &ts.h2[k], is_dense.data());
                        ts.cs2.anchors.swap(ts.anc[k * 2 + 1]);
                    } else {
                        ts.cs2.chains.clear();
                        ts.cs2.sketch_pool.clear();
                        ts.cs2.tb_sync_idx.clear();
                    }
                    combine_fragment_chains(ts.cs1.chains, ts.cs1.sketch_pool,
                                            ts.cs2.chains, ts.cs2.sketch_pool,
                                            is_pe, elig_all[k], elig_base[k], is_dense.data(),
                                            sl.targets, sl.decoys, ts.tmp_sk,
                                            &ts.s1[k], &ts.h1[k], &ts.cs1.tb_sync_idx,
                                            &ts.s2[k], &ts.h2[k], &ts.cs2.tb_sync_idx,
                                            &ts.hit_mark, &ts.hit_gen,
                                            static_cast<uint32_t>(b1[i0 + k].seq.size()),
                                            is_pe ? static_cast<uint32_t>(b2[i0 + k].seq.size()) : 0U,
                                            b1[i0 + k].seq.data(),
                                            is_pe ? b2[i0 + k].seq.data() : nullptr);
                    // Resolve containment sketch-hit binary searches inside worker strictly for q_dll <= 2.
                    if (!ts.tmp_sk.empty()) {
                        for (const auto& h : sl.targets) {
                            if (h.q_dll > 2) break;
                            uint32_t g = h.entity_id;
                            const uint32_t sk_n = idx.genomes[g].sketch_size;
                            if (h.sketch_end > h.sketch_begin && sk_n > 0) {
                                const uint32_t* sk_arr = idx.sketch_hashes + idx.genomes[g].sketch_offset;
                                uint32_t mb = std::min<uint32_t>(h.mid_bin, idx.genomes[g].n_bins_total - 1);
                                const uint8_t gb = static_cast<uint8_t>((mb * 16U) / std::max<uint32_t>(1U, idx.genomes[g].n_bins_total));
                                const uint64_t fsig28 = pdetail::sig_hash(h.ref_start_q, h.ref_span_q) & 0x0FFFFFFFULL;
                                for (uint32_t u = h.sketch_begin; u < h.sketch_end; ++u) {
                                    uint32_t suf = ts.tmp_sk[u];
                                    auto it = std::lower_bound(sk_arr, sk_arr + sk_n, suf);
                                    if (it != sk_arr + sk_n && *it == suf) {
                                        uint64_t slot = static_cast<uint64_t>(idx.genomes[g].sketch_offset) + static_cast<uint64_t>(it - sk_arr);
                                        sl.sketch_evs.push_back({(slot << 28) | fsig28, gb});
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Independent AMR collinear chaining.
            if (any_micro && has_amr) {
                build_rq(false);
                execute_batched_radix_gather(ts.rq, max_q, anc_ptrs, idx.amr_tbl, ts.hit_idx, ts.hit_val);
                for (size_t k = 0; k < tk; ++k) {
                    if (!alive[k] || elig_all[k] < static_cast<uint32_t>(MIN_CHAIN_SEEDS)) continue;
                    auto& sl = slots[i0 + k];
                    ts.cs1.anchors.swap(ts.anc[k * 2]);
                    chain_read_anchors(ts.cs1, ts.s1[k], nullptr, na, AMR_KEY50_SHIFT);
                    ts.cs1.anchors.swap(ts.anc[k * 2]);
                    if (is_pe) {
                        ts.cs2.anchors.swap(ts.anc[k * 2 + 1]);
                        chain_read_anchors(ts.cs2, ts.s2[k], nullptr, na, AMR_KEY50_SHIFT);
                        ts.cs2.anchors.swap(ts.anc[k * 2 + 1]);
                    } else {
                        ts.cs2.chains.clear();
                    }
                    combine_fragment_chains(ts.cs1.chains, ts.cs1.sketch_pool,
                                            ts.cs2.chains, ts.cs2.sketch_pool,
                                            is_pe, elig_all[k], elig_all[k], nullptr,
                                            sl.amr_targets, sl.amr_decoys, ts.tmp_sk);
                }
            }

            for (size_t k = 0; k < tk; ++k) {
                if (!alive[k]) continue;
                auto& sl = slots[i0 + k];
                if (!sl.targets.empty()) {
                    sl.cls = pdetail::FC_MICROBIAL;
                    const size_t nt = sl.targets.size();
                    if (nt == 1 && sl.targets[0].q_dll == 0) {
                        auto& sv = ts.single_ec[sl.targets[0].entity_id];
                        sv.first += 1;
                        sv.second += sl.frag_bases;
                    } else if (nt == 2) {
                        uint32_t a0 = (sl.targets[0].entity_id << 8) | sl.targets[0].q_dll;
                        uint32_t a1 = (sl.targets[1].entity_id << 8) | sl.targets[1].q_dll;
                        if (a0 > a1) std::swap(a0, a1);
                        auto& pv = ts.pair_ec[(static_cast<uint64_t>(a0) << 32) | a1];
                        pv.first += 1;
                        pv.second += sl.frag_bases;
                    } else {
                        ts.eck.m.clear();
                        ts.eck.m.reserve(nt);
                        for (const auto& h : sl.targets) ts.eck.m.emplace_back(h.entity_id, h.q_dll);
                        std::sort(ts.eck.m.begin(), ts.eck.m.end());
                        auto& ev = ts.local_ec[ts.eck];
                        ev.first += 1;
                        ev.second += sl.frag_bases;
                    }
                } else if (has_host && hh[k] >= 1 && he[k] > 0 && (host_llr(hh[k], he[k], host_fpr, 0.25) > 2.0 || (hh[k] >= 2 && log_binom_sf(hh[k], he[k], std::max(host_fpr, 0.002)) < -6.9078))) {
                    sl.cls = pdetail::FC_HOST;
                } else {
                    sl.cls = pdetail::FC_UNCLASSIFIED;
                }
            }
        }

        // Deterministic canonical reduction over i = 0..got1-1 (exact 1t == Nt!).
        pdetail::EcKey eck;
        for (size_t i = 0; i < got1; ++i) {
            const auto& sl = slots[i];
            ++n_reads_input;
            n_bases_input += sl.frag_bases;
            global_qerr_sum += sl.sum_q_err;
            global_qerr_cnt += sl.n_q_bases;

            if (sl.cls == pdetail::FC_LOW_COMPLEX) {
                ++n_reads_lc;
            } else if (sl.cls == pdetail::FC_HOST) {
                ++n_reads_host;
                if (sl.fast_host) {
                    host_sum_h += sl.n_host_hits;
                    host_sum_n += sl.n_host_elig;
                    ++host_fast_cnt;
                }
            } else if (sl.cls == pdetail::FC_MICROBIAL) {
                ++n_reads_micro;
            } else {
                ++n_reads_uncls;
                if (gz_uncls.is_open()) {
                    if (!pdetail::write_fq_gz(gz_uncls, b1[i], rb.is_fq1, uncls_line_buf) || (is_pe && !pdetail::write_fq_gz(gz_uncls, b2[i], rb.is_fq2, uncls_line_buf))) {
                        cleanup_opt();
                        std::cerr << "error writing unclassified.fastq.gz\n";
                        return lit::EXIT_INPUT_ERR;
                    }
                }
            }

            if (fp_reads) {
                const char* st_s = (sl.cls == pdetail::FC_HOST) ? "host"
                                 : (sl.cls == pdetail::FC_LOW_COMPLEX) ? "low_complexity"
                                 : (sl.cls == pdetail::FC_MICROBIAL) ? "microbial" : "unclassified";
                std::string safe_nm = b1[i].name;
                for (char& ch : safe_nm) {
                    if (ch == '\t' || ch == '\n' || ch == '\r') ch = ' ';
                }
                if (sl.cls == pdetail::FC_MICROBIAL && !sl.targets.empty()) {
                    uint32_t g0 = sl.targets[0].entity_id;
                    auto gn = idx.get_str(idx.genomes[g0].gid_str_off, idx.genomes[g0].gid_str_len);
                    std::fprintf(fp_reads, "%s\t%s\t%llu\t%.*s\t%u\n",
                                 safe_nm.c_str(), st_s,
                                 static_cast<unsigned long long>(idx.genomes[g0].species_taxid),
                                 static_cast<int>(gn.size()), gn.data(), sl.targets[0].n_seeds);
                } else {
                    std::fprintf(fp_reads, "%s\t%s\t0\t*\t0\n", safe_nm.c_str(), st_s);
                }
            }

            // Accumulate microbial targets.
            if (!sl.targets.empty()) {
                uint32_t best_g = sl.targets[0].entity_id;
                uint32_t best_sp = idx.genomes[best_g].species_idx;
                bool is_st_uniq = (sl.targets.size() == 1 || sl.targets[1].q_dll > 4);
                bool is_sp_uniq = true;
                for (size_t k = 1; k < sl.targets.size(); ++k) {
                    if (sl.targets[k].q_dll <= 4 && idx.genomes[sl.targets[k].entity_id].species_idx != best_sp) {
                        is_sp_uniq = false;
                        break;
                    }
                }
                uint32_t cur_grp_id = UINT32_MAX;
                if (!is_sp_uniq) {
                    tmp_sp_set.clear();
                    for (const auto& h : sl.targets) {
                        if (h.q_dll > 4) break;
                        tmp_sp_set.push_back(idx.genomes[h.entity_id].species_idx);
                    }
                    std::sort(tmp_sp_set.begin(), tmp_sp_set.end());
                    tmp_sp_set.erase(std::unique(tmp_sp_set.begin(), tmp_sp_set.end()), tmp_sp_set.end());
                    auto [it_g, ins] = sh_grp_map.emplace(tmp_sp_set, static_cast<uint32_t>(sh_groups.size()));
                    cur_grp_id = it_g->second;
                    if (ins) {
                        ShSpGroup grp;
                        grp.id = cur_grp_id;
                        grp.sps = tmp_sp_set;
                        sh_groups.push_back(std::move(grp));
                    }
                }
                if (!sl.sketch_evs.empty()) {
                    if (is_sp_uniq) {
                        for (const auto& se : sl.sketch_evs) {
                            uint64_t slot = se.ev >> 28;
                            if (se.gb < sketch_blk[slot]) sketch_blk[slot] = se.gb;
                            sketch_events.push_back(se.ev);
                        }
                        if (sketch_events.size() >= sk_next_compact) {
                            std::sort(sketch_events.begin(), sketch_events.end());
                            sketch_events.erase(std::unique(sketch_events.begin(), sketch_events.end()), sketch_events.end());
                            sk_next_compact = std::max<size_t>(SK_EVENT_COMPACT, sketch_events.size() * 2U);
                        }
                    } else {
                        for (const auto& se : sl.sketch_evs) sketch_events_sh.push_back({se.ev, cur_grp_id, se.gb});
                        if (sketch_events_sh.size() >= sk_sh_next_compact) {
                            std::sort(sketch_events_sh.begin(), sketch_events_sh.end(), [](const ShSkEv& a, const ShSkEv& b) {
                                if (a.ev != b.ev) return a.ev < b.ev;
                                if (a.grp_id != b.grp_id) return a.grp_id < b.grp_id;
                                return a.gb < b.gb;
                            });
                            size_t wi = 0;
                            for (size_t ri = 0; ri < sketch_events_sh.size(); ++ri) {
                                if (wi == 0 || sketch_events_sh[ri].ev != sketch_events_sh[wi - 1].ev ||
                                    sketch_events_sh[ri].grp_id != sketch_events_sh[wi - 1].grp_id) {
                                    sketch_events_sh[wi++] = sketch_events_sh[ri];
                                }
                            }
                            sketch_events_sh.resize(wi);
                            sk_sh_next_compact = std::max<size_t>(SK_EVENT_COMPACT, wi * 2U);
                        }
                    }
                }
                const double clamped_qerr = std::clamp(sl.sum_q_err, 0.0, static_cast<double>(sl.n_q_bases));
                const uint64_t frag_qerr_fp = static_cast<uint64_t>(std::llround(clamped_qerr * 1e6));

                sp_best_list.clear();
                for (size_t k = 0; k < sl.targets.size(); ++k) {
                    const auto& h = sl.targets[k];
                    if (h.q_dll > 2) break;
                    uint32_t g = h.entity_id;
                    uint32_t sp = idx.genomes[g].species_idx;
                    const uint64_t fsig64 = pdetail::sig_hash(h.ref_start_q, h.ref_span_q);
                    uint32_t dslot = static_cast<uint32_t>(fsig64 & DEDUP_MASK);
                    uint64_t dbit = 1ULL << (dslot & 63);
                    size_t dw = static_cast<size_t>(g) * DEDUP_WORDS + (dslot >> 6);
                    uint32_t mb = std::min<uint32_t>(h.mid_bin, idx.genomes[g].n_bins_total - 1);
                    size_t bw = static_cast<size_t>(g) * BIN_WORDS + (mb >> 6);
                    uint64_t bbit = 1ULL << (mb & 63);

                    g_raw_best[g] += 1;
                    g_dedup_best[dw] |= dbit;
                    g_bins_best[bw] |= bbit;

                    if (is_sp_uniq) {
                        if (h.ani_e4 > 0) {
                            uint64_t e4 = std::min<uint64_t>(h.ani_e4, 4096ULL);
                            uint64_t y4 = std::min<uint64_t>(h.ani_y4, e4);
                            g_ooa_n[g] += 1;
                            g_ooa_y4[g] += y4; g_ooa_e4[g] += e4;
                            g_ooa_yy16[g] += y4 * y4; g_ooa_ye16[g] += y4 * e4; g_ooa_ee16[g] += e4 * e4;
                        }
                        g_sum_n[g] += h.n_seeds;
                        g_sum_e[g] += h.n_eligible;
                        g_n_chains[g] += 1;
                        g_sum_qerr_fp[g] += frag_qerr_fp;
                        g_n_qbases[g] += sl.n_q_bases;
                    } else {
                        auto& ma = sh_groups[cur_grp_id].get_g(g);
                        if (h.ani_e4 > 0) {
                            uint64_t e4 = std::min<uint64_t>(h.ani_e4, 4096ULL);
                            uint64_t y4 = std::min<uint64_t>(h.ani_y4, e4);
                            ma.n += 1; ma.y4 += y4; ma.e4 += e4;
                            ma.yy16 += y4 * y4; ma.ye16 += y4 * e4; ma.ee16 += e4 * e4;
                        }
                        ma.sum_n += h.n_seeds;
                        ma.sum_e += h.n_eligible;
                        ma.n_chains += 1;
                        ma.sum_qerr_fp += frag_qerr_fp;
                        ma.n_qbases += sl.n_q_bases;
                        if (bin_below_min_frac(g)) {
                            uint64_t bev = (static_cast<uint64_t>(g) << 44) | (static_cast<uint64_t>(mb) << 32) | (fsig64 & 0xFFFFFFFFULL);
                            bin_events_sh.push_back({bev, cur_grp_id});
                            if (bin_events_sh.size() >= bin_sh_next_compact) {
                                std::sort(bin_events_sh.begin(), bin_events_sh.end(), [](const ShBinEv& a, const ShBinEv& b) {
                                    return (a.ev != b.ev) ? (a.ev < b.ev) : (a.grp_id < b.grp_id);
                                });
                                size_t wi = 0;
                                for (size_t ri = 0; ri < bin_events_sh.size(); ++ri) {
                                    uint32_t gg = static_cast<uint32_t>(bin_events_sh[ri].ev >> 44);
                                    if (!bin_below_min_frac(gg)) continue;
                                    if (wi == 0 || bin_events_sh[ri].ev != bin_events_sh[wi - 1].ev ||
                                        bin_events_sh[ri].grp_id != bin_events_sh[wi - 1].grp_id) {
                                        bin_events_sh[wi++] = bin_events_sh[ri];
                                    }
                                }
                                bin_events_sh.resize(wi);
                                bin_sh_next_compact = std::max<size_t>(SK_EVENT_COMPACT, wi * 2U);
                            }
                        }
                    }

                    if (is_sp_uniq && sp == best_sp) {
                        g_raw_sp_uniq[g] += 1;
                        g_dedup_sp_uniq[dw] |= dbit;
                        if ((g_bins_sp_uniq[bw] & bbit) == 0ULL) {
                            g_bins_sp_uniq[bw] |= bbit;
                            g_spu_bin_cnt[g] += 1;
                        }
                        if (bin_below_min_frac(g)) {
                            uint64_t bev = (static_cast<uint64_t>(g) << 44) | (static_cast<uint64_t>(mb) << 32) | (fsig64 & 0xFFFFFFFFULL);
                            spu_bin_events.push_back(bev);
                            if (spu_bin_events.size() >= bin_next_compact) {
                                std::sort(spu_bin_events.begin(), spu_bin_events.end());
                                spu_bin_events.erase(std::unique(spu_bin_events.begin(), spu_bin_events.end()), spu_bin_events.end());
                                size_t wi = 0;
                                for (uint64_t x : spu_bin_events) {
                                    if (bin_below_min_frac(static_cast<uint32_t>(x >> 44))) spu_bin_events[wi++] = x;
                                }
                                spu_bin_events.resize(wi);
                                bin_next_compact = std::max<size_t>(SK_EVENT_COMPACT, wi * 2U);
                            }
                        }
                    }
                    if (is_st_uniq && g == best_g) {
                        g_raw_st_uniq[g] += 1;
                        g_dedup_st_uniq[dw] |= dbit;
                        g_bins_st_uniq[bw] |= bbit;
                    }

                    bool seen_sp = false;
                    for (uint32_t s_prev : sp_best_list) {
                        if (s_prev == sp) { seen_sp = true; break; }
                    }
                    if (!seen_sp) {
                        sp_best_list.push_back(sp);
                        size_t sdw = static_cast<size_t>(sp) * DEDUP_WORDS + (dslot >> 6);
                        s_raw_best[sp] += 1;
                        s_dedup_best[sdw] |= dbit;
                        if (is_sp_uniq && sp == best_sp) {
                            s_raw_sp_uniq[sp] += 1;
                            s_dedup_sp_uniq[sdw] |= dbit;
                        }
                    }
                }
            }

            // Accumulate symmetric reverse-decoy chains (strictly separate from targets!).
            if (!sl.decoys.empty()) {
                uint32_t best_g = sl.decoys[0].entity_id;
                uint32_t best_sp = idx.genomes[best_g].species_idx;
                bool is_sp_uniq = true;
                for (size_t k = 1; k < sl.decoys.size(); ++k) {
                    if (sl.decoys[k].q_dll <= 4 && idx.genomes[sl.decoys[k].entity_id].species_idx != best_sp) {
                        is_sp_uniq = false;
                        break;
                    }
                }
                if (is_sp_uniq) {
                    const auto& h = sl.decoys[0];
                    uint32_t dslot = static_cast<uint32_t>(pdetail::sig_hash(h.ref_start_q, h.ref_span_q) & DEDUP_MASK);
                    uint64_t dbit = 1ULL << (dslot & 63);
                    uint32_t mb = std::min<uint32_t>(h.mid_bin, idx.genomes[best_g].n_bins_total - 1);
                    uint64_t bbit = 1ULL << (mb & 63);
                    if (dg_dedup_sp_uniq[best_g].empty()) dg_dedup_sp_uniq[best_g].assign(DEDUP_WORDS, 0ULL);
                    if (dg_bins_sp_uniq[best_g].empty()) dg_bins_sp_uniq[best_g].assign(BIN_WORDS, 0ULL);
                    if (ds_dedup_sp_uniq[best_sp].empty()) ds_dedup_sp_uniq[best_sp].assign(DEDUP_WORDS, 0ULL);
                    dg_raw_sp_uniq[best_g] += 1;
                    dg_dedup_sp_uniq[best_g][dslot >> 6] |= dbit;
                    dg_bins_sp_uniq[best_g][mb >> 6] |= bbit;
                    ds_raw_sp_uniq[best_sp] += 1;
                    ds_dedup_sp_uniq[best_sp][dslot >> 6] |= dbit;
                }
            }

            // Accumulate AMR targets & decoys.
            if (!sl.amr_targets.empty()) {
                eck.m.clear();
                eck.m.reserve(sl.amr_targets.size());
                for (const auto& h : sl.amr_targets) eck.m.emplace_back(h.entity_id, h.q_dll);
                std::sort(eck.m.begin(), eck.m.end());
                auto& aec = amr_ec_map[eck];
                aec.first += 1;
                aec.second += sl.frag_bases;
                for (const auto& h : sl.amr_targets) {
                    if (h.q_dll > 1) break; // tied-best (dll >= -0.25)
                    uint32_t a = h.entity_id;
                    uint32_t nb = idx.amr[a].n_bins_total;
                    uint32_t b0 = std::min<uint32_t>(h.start_bin, nb - 1);
                    uint32_t b1i = std::min<uint32_t>(h.end_bin, nb - 1);
                    uint64_t* bm = a_bins.data() + static_cast<size_t>(a) * 4;
                    for (uint32_t b = b0; b <= b1i; ++b) bm[b >> 6] |= (1ULL << (b & 63));
                    a_raw_best[a] += 1;
                    uint64_t approx_bp = std::min<uint64_t>(idx.amr[a].gene_bp,
                        static_cast<uint64_t>(std::max<int32_t>(h.score, static_cast<int32_t>(h.n_seeds * K_MER))));
                    a_cov_bases[a] += approx_bp;
                    uint32_t e_cap = std::max<uint32_t>(h.n_seeds,
                        static_cast<uint32_t>(idx.amr[a].gene_bp / static_cast<uint64_t>(W_SYN) + 2ULL));
                    a_sum_n[a] += h.n_seeds;
                    a_sum_e[a] += std::min(h.n_eligible, e_cap);
                    a_n_chains[a] += 1;
                }
            }
            if (!sl.amr_decoys.empty()) {
                const auto& h = sl.amr_decoys[0];
                uint32_t a = h.entity_id;
                uint32_t nb = idx.amr[a].n_bins_total;
                uint32_t b0 = std::min<uint32_t>(h.start_bin, nb - 1);
                uint32_t b1i = std::min<uint32_t>(h.end_bin, nb - 1);
                for (uint32_t b = b0; b <= b1i; ++b) a_decoy_bins[a][b >> 6] |= (1ULL << (b & 63));
                a_decoy_hits[a] += 1;
            }
        }

        if (use_async_io) {
            {
                std::lock_guard<std::mutex> lk(io_mtx);
                buf_free[cur_buf] = true;
            }
            io_cv.notify_one();
            cur_buf ^= 1;
        }
        for (auto& ts : tscratch) {
            if (ts.local_ec.size() >= 131072U) {
                for (const auto& [k, v] : ts.local_ec) {
                    auto& dst = ec_map[k];
                    dst.first += v.first;
                    dst.second += v.second;
                }
                ts.local_ec.clear();
            }
            if (ts.pair_ec.size() >= 131072U) {
                for (const auto& [k, v] : ts.pair_ec) {
                    auto& dst = pair_ec_map[k];
                    dst.first += v.first;
                    dst.second += v.second;
                }
                ts.pair_ec.clear();
            }
        }
    }

    if (gz_uncls.is_open()) {
        if (!gz_uncls.close()) { cleanup_opt(); return lit::EXIT_INPUT_ERR; }
    }
    if (fp_reads) {
        if (std::fflush(fp_reads) != 0 || ::fsync(fileno(fp_reads)) != 0 || std::fclose(fp_reads) != 0) {
            fp_reads = nullptr; cleanup_opt(); return lit::EXIT_INPUT_ERR;
        }
        fp_reads = nullptr;
    }

    // 6. Merge thread-local EC counts (exact associative uint64_t sums), canonicalize & sort, run exact EM.
    for (auto& ts : tscratch) {
        for (uint32_t g = 0; g < ng; ++g) {
            single_ec_cnt[g].first += ts.single_ec[g].first;
            single_ec_cnt[g].second += ts.single_ec[g].second;
        }
        ts.single_ec.clear();
        for (const auto& [k, v] : ts.pair_ec) {
            auto& dst = pair_ec_map[k];
            dst.first += v.first;
            dst.second += v.second;
        }
        ts.pair_ec.clear();
        for (const auto& [k, v] : ts.local_ec) {
            auto& dst = ec_map[k];
            dst.first += v.first;
            dst.second += v.second;
        }
        ts.local_ec.clear();
    }
    std::vector<EquivClass> ecs;
    ecs.reserve(ec_map.size() + pair_ec_map.size() + ng);
    for (const auto& [pk, v] : pair_ec_map) {
        uint32_t a0 = static_cast<uint32_t>(pk >> 32);
        uint32_t a1 = static_cast<uint32_t>(pk & 0xFFFFFFFFULL);
        EquivClass ec;
        ec.members.emplace_back(a0 >> 8, static_cast<uint8_t>(a0 & 0xFFU));
        ec.members.emplace_back(a1 >> 8, static_cast<uint8_t>(a1 & 0xFFU));
        ec.count = v.first;
        ec.bases = v.second;
        ecs.push_back(std::move(ec));
    }
    pair_ec_map.clear();
    for (uint32_t g = 0; g < ng; ++g) {
        if (single_ec_cnt[g].first > 0) {
            EquivClass ec;
            ec.members.emplace_back(g, static_cast<uint8_t>(0));
            ec.count = single_ec_cnt[g].first;
            ec.bases = single_ec_cnt[g].second;
            ecs.push_back(std::move(ec));
        }
    }
    for (auto& [k, v] : ec_map) {
        EquivClass ec;
        ec.members = k.m;
        ec.count = v.first;
        ec.bases = v.second;
        ecs.push_back(std::move(ec));
    }
    ec_map.clear();
    std::sort(ecs.begin(), ecs.end(), [](const EquivClass& a, const EquivClass& b) {
        return a.members < b.members;
    });
    EmResult em = run_ec_em(ecs, ng, 2000, 1e-8);
    sh_grp_map.clear();

    // 7. Aggregate per-species EM counts & best strain, then assign each multi-species group
    // competitively to its single highest-EM species among near-tied members (q_dll <= 4),
    // tie-broken deterministically by smallest species_taxid.
    std::vector<double> sp_em_reads(ns, 0.0), sp_em_bases(ns, 0.0);
    std::vector<uint32_t> sp_best_g(ns, UINT32_MAX);
    std::vector<std::vector<uint32_t>> sp_members(ns);
    for (uint32_t g = 0; g < ng; ++g) {
        uint32_t sp = idx.genomes[g].species_idx;
        sp_members[sp].push_back(g);
        sp_em_reads[sp] += em.est_reads[g];
        sp_em_bases[sp] += em.est_bases[g];
        if (sp_best_g[sp] == UINT32_MAX ||
            em.est_reads[g] > em.est_reads[sp_best_g[sp]] ||
            (em.est_reads[g] == em.est_reads[sp_best_g[sp]] && g_raw_best[g] > g_raw_best[sp_best_g[sp]])) {
            sp_best_g[sp] = g;
        }
    }
    auto sp_outranks = [&](uint32_t a, uint32_t b) noexcept -> bool {
        if (sp_em_reads[a] != sp_em_reads[b]) return sp_em_reads[a] > sp_em_reads[b];
        return idx.species[a].species_taxid < idx.species[b].species_taxid;
    };
    std::vector<uint32_t> sh_win_sp(sh_groups.size(), UINT32_MAX);
    std::vector<std::vector<uint32_t>> sp_outrankers(ns);
    for (const auto& grp : sh_groups) {
        uint32_t win = UINT32_MAX;
        for (uint32_t sp : grp.sps) {
            if (win == UINT32_MAX || sp_outranks(sp, win)) win = sp;
        }
        if (win == UINT32_MAX) continue;
        sh_win_sp[grp.id] = win;
        for (uint32_t sp : grp.sps) {
            if (sp != win && sp_outranks(win, sp)) sp_outrankers[sp].push_back(win);
        }
        for (const auto& [g, ma] : grp.g_acc) {
            if (idx.genomes[g].species_idx != win) continue;
            g_ooa_n[g] += ma.n; g_ooa_y4[g] += ma.y4; g_ooa_e4[g] += ma.e4;
            g_ooa_yy16[g] += ma.yy16; g_ooa_ye16[g] += ma.ye16; g_ooa_ee16[g] += ma.ee16;
            g_sum_n[g] += ma.sum_n; g_sum_e[g] += ma.sum_e; g_n_chains[g] += ma.n_chains;
            g_sum_qerr_fp[g] += ma.sum_qerr_fp; g_n_qbases[g] += ma.n_qbases;
        }
    }
    for (uint32_t sp = 0; sp < ns; ++sp) {
        auto& v = sp_outrankers[sp];
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    std::vector<ShSpGroup>().swap(sh_groups);

    if (!sketch_events_sh.empty()) {
        std::vector<uint64_t> sk_off_ends(ng, 0ULL);
        for (uint32_t g = 0; g < ng; ++g) {
            sk_off_ends[g] = static_cast<uint64_t>(idx.genomes[g].sketch_offset) + static_cast<uint64_t>(idx.genomes[g].sketch_size);
        }
        for (const auto& se : sketch_events_sh) {
            uint32_t win = sh_win_sp[se.grp_id];
            if (win == UINT32_MAX) continue;
            uint64_t slot = se.ev >> 28;
            uint32_t g = static_cast<uint32_t>(std::upper_bound(sk_off_ends.begin(), sk_off_ends.end(), slot) - sk_off_ends.begin());
            if (g < ng && idx.genomes[g].species_idx == win) {
                if (se.gb < sketch_blk[slot]) sketch_blk[slot] = se.gb;
                sketch_events.push_back(se.ev);
                if (sketch_events.size() >= sk_next_compact) {
                    std::sort(sketch_events.begin(), sketch_events.end());
                    sketch_events.erase(std::unique(sketch_events.begin(), sketch_events.end()), sketch_events.end());
                    sk_next_compact = std::max<size_t>(SK_EVENT_COMPACT, sketch_events.size() * 2U);
                }
            }
        }
        std::vector<ShSkEv>().swap(sketch_events_sh);
    }

    // Global sequencing error rate (Phred + empirical host syncmer survival).
    double eps_qual_global = (global_qerr_cnt > 0) ? std::clamp(global_qerr_sum / static_cast<double>(global_qerr_cnt), 0.0, 0.25) : 0.005;
    double eps_host = 0.0;
    bool has_eps_host = (host_fast_cnt >= 200
                      && static_cast<double>(host_fast_cnt) >= 0.01 * static_cast<double>(std::max<uint64_t>(1, n_reads_input))
                      && host_sum_n >= 1000
                      && static_cast<double>(host_sum_h) >= 0.15 * static_cast<double>(host_sum_n));
    if (has_eps_host) {
        double p_h = estimate_p_surv_truncated(static_cast<double>(host_sum_h),
                                               static_cast<double>(host_sum_n),
                                               static_cast<double>(host_fast_cnt));
        eps_host = std::clamp(1.0 - std::pow(std::max(1e-5, p_h), 1.0 / static_cast<double>(K_MER)) / 0.998, 0.0, 0.20);
    }
    double eps_hat = (has_eps_host && eps_host > eps_qual_global) ? eps_host : eps_qual_global;

    // 8. Per-genome ANI and unique/occupancy statistics.
    std::vector<AniEstimate> g_ani(ng);
    std::vector<double> g_eps(ng, eps_hat);
    std::vector<uint32_t> sketch_hits(idx.hdr.total_sketch_hashes, 0U);
    if (!sketch_events.empty()) {
        std::sort(sketch_events.begin(), sketch_events.end());
        sketch_events.erase(std::unique(sketch_events.begin(), sketch_events.end()), sketch_events.end());
        for (uint64_t ev : sketch_events) {
            sketch_hits[static_cast<size_t>(ev >> 28)] += 1U;
        }
        sketch_events.clear();
        sketch_events.shrink_to_fit();
    }
    std::vector<double> g_uniq_best(ng, 0.0), g_uniq_sp(ng, 0.0), g_uniq_st(ng, 0.0);
    std::vector<uint32_t> g_obs_bins_sp(ng, 0), g_obs_bins_best(ng, 0), g_obs_bins_st(ng, 0);
    std::vector<uint8_t> sk_mask; std::vector<uint32_t> sk_h_own; std::vector<uint8_t> sk_b_own;
    for (uint32_t g = 0; g < ng; ++g) {
        if (g_raw_best[g] == 0) continue;
        g_uniq_best[g] = linear_count_estimate(g_dedup_best.data() + static_cast<size_t>(g) * DEDUP_WORDS, DEDUP_WORDS);
        g_uniq_sp[g] = linear_count_estimate(g_dedup_sp_uniq.data() + static_cast<size_t>(g) * DEDUP_WORDS, DEDUP_WORDS);
        g_uniq_st[g] = linear_count_estimate(g_dedup_st_uniq.data() + static_cast<size_t>(g) * DEDUP_WORDS, DEDUP_WORDS);
        g_obs_bins_best[g] = popcount_words(g_bins_best.data() + static_cast<size_t>(g) * BIN_WORDS, BIN_WORDS);
        g_obs_bins_sp[g] = popcount_words(g_bins_sp_uniq.data() + static_cast<size_t>(g) * BIN_WORDS, BIN_WORDS);
        g_obs_bins_st[g] = popcount_words(g_bins_st_uniq.data() + static_cast<size_t>(g) * BIN_WORDS, BIN_WORDS);

        double eps_g = (g_n_qbases[g] > 0) ? std::clamp(static_cast<double>(g_sum_qerr_fp[g]) * 1e-6 / static_cast<double>(g_n_qbases[g]), 0.0, 0.25) : eps_qual_global;
        if (has_eps_host && eps_host > eps_g) eps_g = eps_host;
        g_eps[g] = eps_g;
        const uint32_t sk_off = idx.genomes[g].sketch_offset;
        const uint32_t sk_sz = idx.genomes[g].sketch_size;
        const uint32_t* use_sk_h = (sk_sz > 0 ? sketch_hits.data() + sk_off : nullptr);
        const uint8_t* use_sk_b = (sk_sz > 0 ? sketch_blk.data() + sk_off : nullptr);
        uint32_t use_sk_sz = sk_sz;
        const uint32_t sp = idx.genomes[g].species_idx;
        if (sk_sz >= 16U && !sp_outrankers[sp].empty()) {
            uint32_t nz_raw = 0;
            for (uint32_t u = 0; u < sk_sz; ++u) if (sketch_hits[sk_off + u] > 0) ++nz_raw;
            if (nz_raw >= 16U) {
                sk_mask.assign(sk_sz, 0U);
                const uint32_t* a = idx.sketch_hashes + sk_off;
                for (uint32_t sp2 : sp_outrankers[sp]) {
                    for (uint32_t g2 : sp_members[sp2]) {
                        if (g_raw_best[g2] == 0 || idx.genomes[g2].sketch_size == 0) continue;
                        const uint32_t* b = idx.sketch_hashes + idx.genomes[g2].sketch_offset;
                        const uint32_t nb2 = idx.genomes[g2].sketch_size;
                        uint32_t ia = 0, ib = 0;
                        while (ia < sk_sz && ib < nb2) {
                            if (a[ia] == b[ib]) { sk_mask[ia] = 1U; ++ia; ++ib; }
                            else if (a[ia] < b[ib]) ++ia;
                            else ++ib;
                        }
                    }
                }
                sk_h_own.clear(); sk_b_own.clear();
                sk_h_own.reserve(sk_sz); sk_b_own.reserve(sk_sz);
                for (uint32_t u = 0; u < sk_sz; ++u) {
                    if (!sk_mask[u]) { sk_h_own.push_back(sketch_hits[sk_off + u]); sk_b_own.push_back(sketch_blk[sk_off + u]); }
                }
                use_sk_sz = static_cast<uint32_t>(sk_h_own.size());
                use_sk_h = (use_sk_sz > 0) ? sk_h_own.data() : nullptr;
                use_sk_b = (use_sk_sz > 0) ? sk_b_own.data() : nullptr;
            }
        }
        const double raw_g = static_cast<double>(std::max<uint64_t>(1ULL, g_raw_best[g]));
        const double uniq_g = std::max(1.0, g_uniq_best[g]);
        const double dup_factor = std::max(1.0, raw_g / uniq_g);
        AniDual ad = estimate_ani_dual(g_ooa_y4[g], g_ooa_e4[g],
                                       g_ooa_yy16[g], g_ooa_ye16[g], g_ooa_ee16[g],
                                       g_ooa_n[g], dup_factor,
                                       static_cast<double>(g_sum_n[g]), static_cast<double>(g_sum_e[g]),
                                       static_cast<double>(g_n_chains[g]),
                                       use_sk_h, use_sk_b,
                                       use_sk_sz, eps_g, K_MER, ANI_Z_95, ALPHA_FDR);
        g_ani[g].ani = ad.ani;
        g_ani[g].se = ad.se;
    }

    // 8b. Exact one-sided ZIP occupancy GLRT (intersection-union over species-unique and
    // EM-owned bin counts, winsorized at max(2, 3 * median_nz)).
    std::vector<double> g_zip_glrt(ng, 0.0);
    auto eval_bin_glrt = [&](const uint64_t* ev_ptr, size_t n_ev, uint32_t tot_b, std::vector<uint32_t>& nz_cnts) -> double {
        nz_cnts.clear();
        size_t k = 0;
        while (k < n_ev) {
            uint32_t mb = static_cast<uint32_t>((ev_ptr[k] >> 32) & 0xFFFULL);
            size_t m = k + 1;
            while (m < n_ev && static_cast<uint32_t>((ev_ptr[m] >> 32) & 0xFFFULL) == mb) ++m;
            nz_cnts.push_back(static_cast<uint32_t>(m - k));
            k = m;
        }
        if (nz_cnts.empty()) return 0.0;
        std::nth_element(nz_cnts.begin(), nz_cnts.begin() + nz_cnts.size() / 2, nz_cnts.end());
        uint32_t med = nz_cnts[nz_cnts.size() / 2];
        uint32_t cap = std::max<uint32_t>(2U, med * 3U);
        uint64_t sw = 0;
        for (uint32_t c : nz_cnts) sw += std::min(c, cap);
        return zip_occupancy_log10_glrt(sw, static_cast<uint32_t>(nz_cnts.size()),
                                        MIN_UNIFORMITY_UNIQ * static_cast<double>(tot_b));
    };
    if (!spu_bin_events.empty()) {
        std::sort(spu_bin_events.begin(), spu_bin_events.end());
        spu_bin_events.erase(std::unique(spu_bin_events.begin(), spu_bin_events.end()), spu_bin_events.end());
        std::vector<uint32_t> nz_cnts;
        std::vector<uint8_t> need_em(ng, 0U);
        bool any_need_em = false;
        size_t i = 0, n_ev = spu_bin_events.size();
        while (i < n_ev) {
            uint32_t g = static_cast<uint32_t>(spu_bin_events[i] >> 44);
            size_t j = i + 1;
            while (j < n_ev && static_cast<uint32_t>(spu_bin_events[j] >> 44) == g) ++j;
            if (bin_below_min_frac(g)) {
                double gl = eval_bin_glrt(spu_bin_events.data() + i, j - i, idx.genomes[g].n_bins_indexable, nz_cnts);
                g_zip_glrt[g] = gl;
                if (gl >= MIN_LOG10_BF) { need_em[g] = 1U; any_need_em = true; }
            }
            i = j;
        }
        if (any_need_em && !bin_events_sh.empty()) {
            size_t wi = 0;
            for (uint64_t x : spu_bin_events) {
                if (need_em[static_cast<uint32_t>(x >> 44)]) spu_bin_events[wi++] = x;
            }
            spu_bin_events.resize(wi);
            bin_next_compact = std::max<size_t>(SK_EVENT_COMPACT, wi * 2U);
            for (const auto& be : bin_events_sh) {
                uint32_t g = static_cast<uint32_t>(be.ev >> 44);
                if (g >= ng || !need_em[g]) continue;
                if (sh_win_sp[be.grp_id] == idx.genomes[g].species_idx) {
                    spu_bin_events.push_back(be.ev);
                    if (spu_bin_events.size() >= bin_next_compact) {
                        std::sort(spu_bin_events.begin(), spu_bin_events.end());
                        spu_bin_events.erase(std::unique(spu_bin_events.begin(), spu_bin_events.end()), spu_bin_events.end());
                        bin_next_compact = std::max<size_t>(SK_EVENT_COMPACT, spu_bin_events.size() * 2U);
                    }
                }
            }
            std::sort(spu_bin_events.begin(), spu_bin_events.end());
            spu_bin_events.erase(std::unique(spu_bin_events.begin(), spu_bin_events.end()), spu_bin_events.end());
            i = 0; n_ev = spu_bin_events.size();
            while (i < n_ev) {
                uint32_t g = static_cast<uint32_t>(spu_bin_events[i] >> 44);
                size_t j = i + 1;
                while (j < n_ev && static_cast<uint32_t>(spu_bin_events[j] >> 44) == g) ++j;
                double gl_em = eval_bin_glrt(spu_bin_events.data() + i, j - i, idx.genomes[g].n_bins_indexable, nz_cnts);
                g_zip_glrt[g] = std::min(g_zip_glrt[g], gl_em);
                i = j;
            }
        }
    }
    std::vector<uint64_t>().swap(spu_bin_events);
    std::vector<ShBinEv>().swap(bin_events_sh);
    std::vector<uint32_t>().swap(sh_win_sp);

    std::vector<uint32_t> seen_sp_buf;

    // Compute cross-mapping bleed rate from more-abundant siblings via ECs.
    // shared_sp_bleed[s] = sum_{ec where s present} c_ec * (eps_hat + (1 - ani[s_dom])) for s != s_dom, em[s_dom] > em[s].
    std::vector<double> sp_bleed_mu(ns, 0.0);
    std::vector<double> g_bleed_mu(ng, 0.0);
    for (const auto& ec : ecs) {
        if (ec.members.size() <= 1) continue;
        // Find dominant genome and dominant species among near-tied EC members (qd <= 16 <=> dll >= -4.0).
        uint32_t dom_g = ec.members[0].first;
        double dom_gr = -1.0;
        for (const auto& [g, qd] : ec.members) {
            if (qd > 16) continue;
            if (em.est_reads[g] > dom_gr) { dom_gr = em.est_reads[g]; dom_g = g; }
        }
        if (dom_gr <= 0.0) continue;
        uint32_t dom_sp = idx.genomes[dom_g].species_idx;
        double dom_g_ani = g_ani[dom_g].ani;
        double rate_g = std::clamp(g_eps[dom_g] + std::max(0.005, 1.0 - dom_g_ani), 0.005, 0.25);
        double cnt = static_cast<double>(ec.count);
        for (const auto& [g, qd] : ec.members) {
            if (qd > 16) continue;
            if (g != dom_g && em.est_reads[dom_g] > em.est_reads[g]) {
                g_bleed_mu[g] += cnt * rate_g;
            }
        }
        // Species-level bleed: identify dominant species by total species EM reads.
        seen_sp_buf.clear();
        uint32_t best_dom_sp = dom_sp;
        double best_dom_sr = -1.0;
        for (const auto& [g, qd] : ec.members) {
            if (qd > 16) continue;
            uint32_t sp = idx.genomes[g].species_idx;
            bool dup = false;
            for (uint32_t s_prev : seen_sp_buf) if (s_prev == sp) { dup = true; break; }
            if (dup) continue;
            seen_sp_buf.push_back(sp);
            if (sp_em_reads[sp] > best_dom_sr) { best_dom_sr = sp_em_reads[sp]; best_dom_sp = sp; }
        }
        uint32_t dbg_id = sp_best_g[best_dom_sp];
        double dom_sp_ani = (dbg_id != UINT32_MAX) ? g_ani[dbg_id].ani : dom_g_ani;
        double dom_sp_eps = (dbg_id != UINT32_MAX) ? g_eps[dbg_id] : eps_hat;
        double rate_sp = std::clamp(dom_sp_eps + std::max(0.005, 1.0 - dom_sp_ani), 0.005, 0.25);
        for (uint32_t sp : seen_sp_buf) {
            if (sp != best_dom_sp && sp_em_reads[best_dom_sp] > sp_em_reads[sp]) {
                sp_bleed_mu[sp] += cnt * rate_sp;
            }
        }
    }

    // 10. Empirical reverse-decoy background rate and decoy score distribution.
    double total_decoy_uniq = 0.0;
    std::vector<double> ds_uniq(ns, 0.0);
    for (uint32_t sp = 0; sp < ns; ++sp) {
        if (!ds_dedup_sp_uniq[sp].empty()) {
            ds_uniq[sp] = linear_count_estimate(ds_dedup_sp_uniq[sp].data(), DEDUP_WORDS);
            total_decoy_uniq += ds_uniq[sp];
        }
    }
    double r_bg_decoy = (1.0 + total_decoy_uniq) / static_cast<double>(std::max<uint64_t>(1, idx.hdr.total_decoy_bp));
    const double span_alpha = ALPHA_FDR / static_cast<double>(std::max<uint32_t>(1U, ns));

    std::vector<double> decoy_scores;
    for (uint32_t sp = 0; sp < ns; ++sp) {
        if (ds_raw_sp_uniq[sp] == 0) continue;
        // Find best decoy strain of this species.
        uint32_t bg = sp_members[sp][0];
        for (uint32_t g : sp_members[sp]) {
            if (dg_raw_sp_uniq[g] > dg_raw_sp_uniq[bg]) bg = g;
        }
        if (dg_raw_sp_uniq[bg] == 0 || dg_bins_sp_uniq[bg].empty() || dg_dedup_sp_uniq[bg].empty()) continue;
        double u_g = linear_count_estimate(dg_dedup_sp_uniq[bg].data(), DEDUP_WORDS);
        uint32_t obs_b = popcount_words(dg_bins_sp_uniq[bg].data(), BIN_WORDS);
        uint32_t tot_b = idx.genomes[bg].n_bins_indexable;
        double eu = 0.0, varu = 0.0, eraw = 0.0, varr = 0.0;
        occupancy_moments(u_g, tot_b, eu, varu);
        occupancy_moments(static_cast<double>(dg_raw_sp_uniq[bg]), tot_b, eraw, varr);
        double unif_u = (eu > 0.0) ? (static_cast<double>(obs_b) / eu) : 0.0;
        double unif_r = (eraw > 0.0) ? (static_cast<double>(obs_b) / eraw) : 0.0;
        bool d_span_ok = (circular_span_pvalue(dg_bins_sp_uniq[bg].data(), idx.genomes[bg].n_bins_total,
                                               static_cast<double>(tot_b) * MIN_UNIFORMITY_UNIQ) >= span_alpha);
        if (ds_uniq[sp] >= MIN_UNIQUE_READS && obs_b >= MIN_OBS_BINS &&
            unif_u >= MIN_UNIFORMITY_UNIQ && unif_r >= MIN_UNIFORMITY_RAW && d_span_ok) {
            double mu = r_bg_decoy * static_cast<double>(idx.species[sp].rep_bp) + 1e-4;
            decoy_scores.push_back(poisson_log10_bf(ds_uniq[sp], mu));
        }
    }

    // 11. Evaluate every candidate species (Poisson + decoy FDR + Lander-Waterman + ANI ascent).
    struct SpEval {
        uint32_t sp = 0;
        uint32_t best_g = 0;
        bool present = false;        // passes statistical + occupancy presence (before ANI ascent)
        bool called_species = false; // passes ANI >= 0.95 species boundary
        uint8_t ascent_rank = 1;     // 1=species, 2=genus, 3=family, 4=order
        double uniq_sp = 0.0;
        double uniq_best = 0.0;
        uint32_t n_bins_obs = 0;
        uint32_t n_bins_tot = 1;
        double breadth_obs = 0.0;
        double breadth_exp = 0.0;
        double unif_u = 0.0;
        double unif_r = 0.0;
        double ani = 0.0;
        double ani_se = 0.05;
        double log10_bf = 0.0;
        double p_val = 1.0;
        double q_val = 1.0;
        bool occ_ok = false;
        double seq_abund = 0.0;
        double tax_abund = 0.0;
    };

    std::vector<SpEval> sp_eval(ns);
    std::vector<double> sp_pvals(ns, 1.0);
    std::vector<double> sp_scores(ns, 0.0);

    for (uint32_t sp = 0; sp < ns; ++sp) {
        auto& ev = sp_eval[sp];
        ev.sp = sp;
        ev.best_g = sp_best_g[sp];
        if (s_raw_best[sp] == 0) continue;

        uint32_t bg = ev.best_g;
        ev.uniq_sp = linear_count_estimate(s_dedup_sp_uniq.data() + static_cast<size_t>(sp) * DEDUP_WORDS, DEDUP_WORDS);
        ev.uniq_best = linear_count_estimate(s_dedup_best.data() + static_cast<size_t>(sp) * DEDUP_WORDS, DEDUP_WORDS);

        // Use best strain's species-unique occupancy (falls back to best-tier if 0 sp_uniq).
        bool use_spu = (g_raw_sp_uniq[bg] > 0);
        uint32_t tot_b = idx.genomes[bg].n_bins_indexable;
        uint32_t obs_b = use_spu ? g_obs_bins_sp[bg] : g_obs_bins_best[bg];
        double u_for_occ = use_spu ? g_uniq_sp[bg] : g_uniq_best[bg];
        double r_for_occ = static_cast<double>(use_spu ? g_raw_sp_uniq[bg] : g_raw_best[bg]);

        double eu = 0.0, varu = 0.0, eraw = 0.0, varr = 0.0;
        occupancy_moments(u_for_occ, tot_b, eu, varu);
        occupancy_moments(r_for_occ, tot_b, eraw, varr);
        ev.n_bins_obs = obs_b;
        ev.n_bins_tot = tot_b;
        ev.breadth_obs = static_cast<double>(obs_b) / static_cast<double>(tot_b);
        ev.breadth_exp = eu / static_cast<double>(tot_b);
        ev.unif_u = (eu > 0.0) ? (static_cast<double>(obs_b) / eu) : 0.0;
        ev.unif_r = (eraw > 0.0) ? (static_cast<double>(obs_b) / eraw) : 0.0;
        ev.ani = g_ani[bg].ani;
        ev.ani_se = g_ani[bg].se;

        // Divergence-adjusted effective bin count B_eff = B * ANI^k (at ANI=1.0 equals B;
        // for diverged relatives scales to the conserved k-mer-bearing genome fraction).
        double f_cons = std::pow(std::clamp(ev.ani, 0.5, 1.0), static_cast<double>(K_MER));
        uint32_t eff_b = static_cast<uint32_t>(std::llround(static_cast<double>(tot_b) * f_cons));
        eff_b = std::clamp(eff_b, std::min<uint32_t>(tot_b, 32U), tot_b);
        double eu_eff = 0.0, eraw_eff = 0.0, eu_all = 0.0, eraw_all = 0.0, dummy = 0.0;
        occupancy_moments(u_for_occ, eff_b, eu_eff, dummy);
        occupancy_moments(r_for_occ, eff_b, eraw_eff, dummy);
        occupancy_moments(g_uniq_best[bg], eff_b, eu_all, dummy);
        occupancy_moments(static_cast<double>(g_raw_best[bg]), eff_b, eraw_all, dummy);
        double unif_u_eff = (eu_eff > 0.0) ? (static_cast<double>(obs_b) / eu_eff) : 0.0;
        double unif_r_eff = (eraw_eff > 0.0) ? (static_cast<double>(obs_b) / eraw_eff) : 0.0;
        double unif_all_u = (eu_all > 0.0) ? (static_cast<double>(g_obs_bins_best[bg]) / eu_all) : 0.0;
        double unif_all_r = (eraw_all > 0.0) ? (static_cast<double>(g_obs_bins_best[bg]) / eraw_all) : 0.0;

        const uint64_t* bm_occ = use_spu
            ? (g_bins_sp_uniq.data() + static_cast<size_t>(bg) * BIN_WORDS)
            : (g_bins_best.data() + static_cast<size_t>(bg) * BIN_WORDS);
        bool span_ok = (circular_span_pvalue(bm_occ, idx.genomes[bg].n_bins_total,
                                             static_cast<double>(eff_b) * MIN_UNIFORMITY_UNIQ) >= span_alpha);
        double u_test = std::min(ev.uniq_sp, sp_em_reads[sp]);
        ev.occ_ok = (u_test >= static_cast<double>(MIN_UNIQUE_READS))
                 && (obs_b >= MIN_OBS_BINS)
                 && (unif_u_eff >= MIN_UNIFORMITY_UNIQ)
                 && (unif_r_eff >= MIN_UNIFORMITY_RAW)
                 && (unif_all_u >= MIN_UNIFORMITY_BEST)
                 && (unif_all_r >= MIN_UNIFORMITY_RAW)
                 && span_ok;

        double mu_bg = r_bg_decoy * static_cast<double>(idx.species[sp].rep_bp) + sp_bleed_mu[sp] + 1e-4;
        uint64_t u_cnt = static_cast<uint64_t>(std::llround(u_test));
        if (ev.occ_ok) {
            ev.p_val = poisson_sf(u_cnt, mu_bg);
            ev.log10_bf = poisson_log10_bf(u_test, mu_bg);
            sp_pvals[sp] = ev.p_val;
            sp_scores[sp] = ev.log10_bf;
        } else {
            ev.p_val = 1.0;
            ev.log10_bf = 0.0;
        }
    }

    auto sp_q_bh = bh_fdr(sp_pvals, ns);
    auto sp_q_td = target_decoy_fdr(sp_scores, decoy_scores);
    for (uint32_t sp = 0; sp < ns; ++sp) {
        auto& ev = sp_eval[sp];
        if (!ev.occ_ok) {
            ev.q_val = 1.0;
            continue;
        }
        ev.q_val = std::clamp(std::max(sp_q_bh[sp], sp_q_td[sp]), 0.0, 1.0);
        if (ev.q_val <= ALPHA_FDR && ev.log10_bf >= MIN_LOG10_BF) {
            ev.present = true;
            double ani_hi = ev.ani + ANI_Z_95 * ev.ani_se;
            if (ani_hi >= SPECIES_ANI_CUTOFF && g_zip_glrt[ev.best_g] < MIN_LOG10_BF) {
                ev.called_species = true;
                ev.ascent_rank = 1;
            } else if (ani_hi >= GENUS_ANI_CUTOFF) {
                ev.ascent_rank = 2;
            } else if (ani_hi >= FAMILY_ANI_CUTOFF) {
                ev.ascent_rank = 3;
            } else {
                ev.ascent_rank = 4;
            }
        }
    }

    // Family-level genus-split LCA ascent: if diverged present species within the same family
    // are split across >= 2 genera (no single genus holds >= 75% of that family's diverged reads),
    // ascend those diverged species to family rank (code 3) instead of calling a split genus.
    {
        std::unordered_map<uint64_t, double> fam_tot;
        std::unordered_map<uint64_t, std::unordered_map<uint64_t, double>> fam_gen;
        for (uint32_t sp = 0; sp < ns; ++sp) {
            if (sp_eval[sp].called_species || sp_em_reads[sp] < static_cast<double>(MIN_UNIQUE_READS)) continue;
            if (!sp_eval[sp].present && sp_eval[sp].ani >= SPECIES_ANI_CUTOFF) continue;
            uint64_t fid = idx.species[sp].family_taxid;
            uint64_t gid = idx.species[sp].genus_taxid;
            if (fid == 0 || gid == 0) continue;
            fam_tot[fid] += sp_em_reads[sp];
            fam_gen[fid][gid] += sp_em_reads[sp];
        }
        for (uint32_t sp = 0; sp < ns; ++sp) {
            if (!sp_eval[sp].present || sp_eval[sp].called_species || sp_eval[sp].ascent_rank >= 3) continue;
            uint64_t fid = idx.species[sp].family_taxid;
            if (fid == 0 || fam_tot[fid] <= 0.0) continue;
            double max_gf = 0.0;
            for (const auto& [g_tid, r] : fam_gen[fid]) {
                max_gf = std::max(max_gf, r / fam_tot[fid]);
                (void)g_tid;
            }
            if (max_gf < LCA_GENUS_MAJORITY) {
                sp_eval[sp].ascent_rank = 3;
            }
        }
    }

    // 12. Normalize called species abundances (base-weighted sequence_abundance, copy-weighted taxonomic_abundance).
    double tot_sp_bases = 0.0, tot_sp_copies = 0.0;
    for (uint32_t sp = 0; sp < ns; ++sp) {
        if (!sp_eval[sp].called_species) continue;
        tot_sp_bases += sp_em_bases[sp];
        double copies = 0.0;
        for (uint32_t g : sp_members[sp]) {
            copies += em.est_bases[g] / static_cast<double>(std::max<uint64_t>(1, idx.genomes[g].genome_bp));
        }
        tot_sp_copies += copies;
    }
    uint32_t n_called_species = 0;
    for (uint32_t sp = 0; sp < ns; ++sp) {
        if (!sp_eval[sp].called_species) continue;
        ++n_called_species;
        sp_eval[sp].seq_abund = (tot_sp_bases > 0.0) ? (sp_em_bases[sp] / tot_sp_bases) : 0.0;
        double copies = 0.0;
        for (uint32_t g : sp_members[sp]) {
            copies += em.est_bases[g] / static_cast<double>(std::max<uint64_t>(1, idx.genomes[g].genome_bp));
        }
        sp_eval[sp].tax_abund = (tot_sp_copies > 0.0) ? (copies / tot_sp_copies) : 0.0;
    }

    // 13. Strain-level calling (within called species).
    std::vector<uint8_t> g_called(ng, 0);
    std::vector<double> g_qval(ng, 1.0);
    std::vector<double> g_pval(ng, 1.0);
    for (uint32_t g = 0; g < ng; ++g) {
        uint32_t sp = idx.genomes[g].species_idx;
        if (!sp_eval[sp].called_species || ((idx.species[sp].flags & SPECIES_FLAG_CORE_COLLAPSED) != 0U)) continue;
        if (sp_members[sp].size() == 1) {
            g_called[g] = 1;
            g_qval[g] = sp_eval[sp].q_val;
            continue;
        }
        // Multi-strain species: scale effective bins by the strain-distinguishing fraction
        // (strain-unique reads can only originate from strain-divergent bins, not identical core).
        uint32_t tot_b = idx.genomes[g].n_bins_indexable;
        double f_st = std::clamp(g_uniq_st[g] / std::max(1.0, g_uniq_best[g]), 0.05, 1.0);
        uint32_t eff_b_st = static_cast<uint32_t>(std::llround(static_cast<double>(tot_b) * f_st));
        eff_b_st = std::clamp(eff_b_st, std::min<uint32_t>(tot_b, 32U), tot_b);
        double eu = 0.0, eraw = 0.0, dummy = 0.0;
        occupancy_moments(g_uniq_st[g], eff_b_st, eu, dummy);
        occupancy_moments(static_cast<double>(g_raw_st_uniq[g]), eff_b_st, eraw, dummy);
        double uu = (eu > 0.0) ? (static_cast<double>(g_obs_bins_st[g]) / eu) : 0.0;
        double ur = (eraw > 0.0) ? (static_cast<double>(g_obs_bins_st[g]) / eraw) : 0.0;
        double u_st_test = std::min(g_uniq_st[g], em.est_reads[g]);
        double mu_g = r_bg_decoy * static_cast<double>(idx.genomes[g].genome_bp) + g_bleed_mu[g] + 1e-4;
        if (u_st_test >= static_cast<double>(MIN_UNIQUE_READS) &&
            g_obs_bins_st[g] >= MIN_OBS_BINS &&
            uu >= MIN_UNIFORMITY_BEST && ur >= MIN_UNIFORMITY_RAW) {
            g_pval[g] = poisson_sf(static_cast<uint64_t>(std::llround(u_st_test)), mu_g);
        }
    }
    auto g_q_bh = bh_fdr(g_pval, ng);
    for (uint32_t g = 0; g < ng; ++g) {
        uint32_t sp = idx.genomes[g].species_idx;
        if (!sp_eval[sp].called_species || sp_members[sp].size() == 1 || ((idx.species[sp].flags & SPECIES_FLAG_CORE_COLLAPSED) != 0U)) continue;
        g_qval[g] = g_q_bh[g];
        double u_st_test = std::min(g_uniq_st[g], em.est_reads[g]);
        double mu_g = r_bg_decoy * static_cast<double>(idx.genomes[g].genome_bp) + g_bleed_mu[g] + 1e-4;
        if (g_qval[g] <= ALPHA_FDR && poisson_log10_bf(u_st_test, mu_g) >= MIN_LOG10_BF) {
            g_called[g] = 1;
        }
    }
    // Ensure every called species with uncollapsed core (<= MAX_TOTAL_POSTINGS member genomes)
    // has at least its best strain marked called. Above MAX_TOTAL_POSTINGS, shared core keys
    // collapse to one representative per species, so unresolved strains stay uncalled instead
    // of misattributing core reads to the alphabetically first genome.
    std::vector<uint8_t> sp_strain_unresolved(ns, 0);
    for (uint32_t sp = 0; sp < ns; ++sp) {
        if (!sp_eval[sp].called_species) continue;
        bool any = false;
        for (uint32_t g : sp_members[sp]) if (g_called[g]) { any = true; break; }
        if (!any) {
            if ((idx.species[sp].flags & SPECIES_FLAG_CORE_COLLAPSED) == 0U) {
                g_called[sp_eval[sp].best_g] = 1;
                g_qval[sp_eval[sp].best_g] = sp_eval[sp].q_val;
            } else {
                sp_strain_unresolved[sp] = 1;
            }
        }
    }
    double tot_g_bases = 0.0, tot_g_copies = 0.0;
    uint32_t n_called_strains = 0;
    for (uint32_t g = 0; g < ng; ++g) {
        if (!g_called[g]) continue;
        ++n_called_strains;
        tot_g_bases += em.est_bases[g];
        tot_g_copies += em.est_bases[g] / static_cast<double>(std::max<uint64_t>(1, idx.genomes[g].genome_bp));
    }

    // 14. Hierarchical taxonomy rollup (respecting ANI-calibrated ascent_rank for unrepresented-species relatives).
    struct TaxAgg {
        uint8_t rank_code = 8;
        uint64_t taxid = 0;
        std::string name;
        bool called = false;
        double bases = 0.0;
        double copies = 0.0;
        double reads = 0.0;
        double ani_wsum = 0.0;
        double ani_wtot = 0.0;
        double min_q = 1.0;
    };
    std::unordered_map<uint64_t, TaxAgg> tax_map;

    auto find_taxon = [&](uint64_t tid) -> const TaxonDisk* {
        if (idx.hdr.n_taxa == 0 || tid == 0) return nullptr;
        uint32_t lo = 0, hi = idx.hdr.n_taxa;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (idx.taxa[mid].taxid < tid) lo = mid + 1;
            else hi = mid;
        }
        if (lo < idx.hdr.n_taxa && idx.taxa[lo].taxid == tid) return &idx.taxa[lo];
        return nullptr;
    };

    auto add_tax_node = [&](uint8_t rcode, uint64_t tid, const std::string& fallback_name,
                            bool is_called, double b, double c, double r, double ani, double q) {
        if (tid == 0 || rcode > 7) return;
        auto& ta = tax_map[tid];
        if (ta.taxid == 0) {
            ta.taxid = tid;
            ta.rank_code = rcode;
            const TaxonDisk* td = find_taxon(tid);
            if (td && td->name_str_len > 0) ta.name = std::string(idx.get_str(td->name_str_off, td->name_str_len));
            else ta.name = fallback_name;
        }
        if (is_called) {
            ta.called = true;
            ta.bases += b;
            ta.copies += c;
            ta.reads += r;
            ta.ani_wsum += ani * b;
            ta.ani_wtot += b;
            ta.min_q = std::min(ta.min_q, q);
        } else if (!ta.called) {
            ta.reads = std::max(ta.reads, r);
            if (ta.ani_wtot == 0.0) { ta.ani_wsum = ani; ta.ani_wtot = 1.0; }
            ta.min_q = std::min(ta.min_q, q);
        }
    };

    for (uint32_t sp = 0; sp < ns; ++sp) {
        const auto& ev = sp_eval[sp];
        if (!ev.present) continue;
        double sp_b = sp_em_bases[sp];
        double sp_r = sp_em_reads[sp];
        double sp_c = 0.0;
        for (uint32_t g : sp_members[sp]) {
            sp_c += em.est_bases[g] / static_cast<double>(std::max<uint64_t>(1, idx.genomes[g].genome_bp));
        }
        // Called strains (only if called at species rank).
        if (ev.called_species) {
            for (uint32_t g : sp_members[sp]) {
                if (!g_called[g]) continue;
                double gc = em.est_bases[g] / static_cast<double>(std::max<uint64_t>(1, idx.genomes[g].genome_bp));
                std::string gname(idx.get_str(idx.genomes[g].name_str_off, idx.genomes[g].name_str_len));
                if (idx.genomes[g].taxid != idx.genomes[g].species_taxid) {
                    add_tax_node(0, idx.genomes[g].taxid, gname, true, em.est_bases[g], gc, em.est_reads[g], g_ani[g].ani, g_qval[g]);
                }
            }
        }
        std::string sname(idx.get_str(idx.species[sp].name_str_off, idx.species[sp].name_str_len));
        // Walk lineage from species_taxid up to root.
        bool has_rank[8] = {false};
        std::unordered_set<uint64_t> vis;
        uint64_t cur = idx.species[sp].species_taxid;
        for (int step = 0; step < 64 && cur != 0 && cur != 1; ++step) {
            if (!vis.insert(cur).second) break;
            const TaxonDisk* td = find_taxon(cur);
            if (!td) break;
            uint8_t rc = td->rank_code;
            if (cur == idx.species[sp].species_taxid) rc = 1;
            if (rc >= 1 && rc <= 7 && !has_rank[rc]) {
                has_rank[rc] = true;
                bool ok = (rc >= ev.ascent_rank);
                add_tax_node(rc, cur, sname, ok, sp_b, sp_c, sp_r, ev.ani, ev.q_val);
            }
            if (td->parent_taxid == cur) break;
            cur = td->parent_taxid;
        }
        // Fallback for species/genus or family rank from manifest if absent from taxonomy walk.
        if (!has_rank[1] && idx.species[sp].species_taxid != 0) {
            add_tax_node(1, idx.species[sp].species_taxid, sname, 1 >= ev.ascent_rank, sp_b, sp_c, sp_r, ev.ani, ev.q_val);
        }
        if (!has_rank[2] && idx.species[sp].genus_taxid != 0) {
            add_tax_node(2, idx.species[sp].genus_taxid, "genus_" + std::to_string(idx.species[sp].genus_taxid),
                         2 >= ev.ascent_rank, sp_b, sp_c, sp_r, ev.ani, ev.q_val);
        }
        if (!has_rank[3] && idx.species[sp].family_taxid != 0) {
            add_tax_node(3, idx.species[sp].family_taxid, "family_" + std::to_string(idx.species[sp].family_taxid),
                         3 >= ev.ascent_rank, sp_b, sp_c, sp_r, ev.ani, ev.q_val);
        }
    }

    double rank_tot_b[8] = {0}, rank_tot_c[8] = {0};
    uint32_t n_called_genera = 0, n_called_families = 0;
    std::vector<TaxAgg> tax_rows;
    tax_rows.reserve(tax_map.size());
    for (auto& [tid, ta] : tax_map) {
        if (ta.called && ta.rank_code < 8) {
            rank_tot_b[ta.rank_code] += ta.bases;
            rank_tot_c[ta.rank_code] += ta.copies;
            if (ta.rank_code == 2) ++n_called_genera;
            if (ta.rank_code == 3) ++n_called_families;
        }
        tax_rows.push_back(std::move(ta));
    }
    std::sort(tax_rows.begin(), tax_rows.end(), [&](const TaxAgg& a, const TaxAgg& b) {
        if (a.rank_code != b.rank_code) return a.rank_code < b.rank_code;
        if (a.called != b.called) return a.called > b.called;
        double sa = (a.called && rank_tot_b[a.rank_code] > 0.0) ? a.bases / rank_tot_b[a.rank_code] : 0.0;
        double sb = (b.called && rank_tot_b[b.rank_code] > 0.0) ? b.bases / rank_tot_b[b.rank_code] : 0.0;
        if (sa != sb) return sa > sb;
        return a.taxid < b.taxid;
    });

    // 15. Independent AMR profiling (EM + decoy FDR + coverage).
    std::vector<EquivClass> amr_ecs;
    amr_ecs.reserve(amr_ec_map.size());
    for (auto& [k, v] : amr_ec_map) {
        EquivClass ec;
        ec.members = k.m;
        ec.count = v.first;
        ec.bases = v.second;
        amr_ecs.push_back(std::move(ec));
    }
    amr_ec_map.clear();
    std::sort(amr_ecs.begin(), amr_ecs.end(), [](const EquivClass& a, const EquivClass& b) {
        return a.members < b.members;
    });
    EmResult amr_em = run_ec_em(amr_ecs, na, 200, 1e-8);

    uint64_t total_amr_decoy_hits = 0;
    uint64_t total_amr_bp = 0;
    for (uint32_t a = 0; a < na; ++a) {
        total_amr_decoy_hits += a_decoy_hits[a];
        total_amr_bp += idx.amr[a].gene_bp;
    }
    double r_amr_bg = (1.0 + static_cast<double>(total_amr_decoy_hits)) / static_cast<double>(std::max<uint64_t>(1, total_amr_bp));
    std::vector<double> amr_decoy_scores;
    for (uint32_t a = 0; a < na; ++a) {
        if (a_decoy_hits[a] == 0) continue;
        uint32_t ob = popcount_words(a_decoy_bins[a].data(), 4);
        double cf = static_cast<double>(ob) / static_cast<double>(idx.amr[a].n_bins_indexable);
        if (cf >= AMR_MIN_COV_FRAC && static_cast<double>(a_decoy_hits[a]) >= AMR_MIN_READS) {
            double mu = r_amr_bg * static_cast<double>(idx.amr[a].gene_bp) + 1e-4;
            amr_decoy_scores.push_back(poisson_log10_bf(static_cast<double>(a_decoy_hits[a]), mu));
        }
    }

    struct AmrRow {
        uint32_t a = 0;
        bool called = false;
        double cov_frac = 0.0;
        double mean_depth = 0.0;
        double est_reads = 0.0;
        double est_ani = 0.0;
        double q_val = 1.0;
    };
    std::vector<AmrRow> amr_rows;
    std::vector<double> amr_pvals;
    std::vector<double> amr_scores;
    for (uint32_t a = 0; a < na; ++a) {
        if (a_raw_best[a] == 0) continue;
        AmrRow ar;
        ar.a = a;
        uint32_t ob = popcount_words(a_bins.data() + static_cast<size_t>(a) * 4, 4);
        ar.cov_frac = static_cast<double>(ob) / static_cast<double>(idx.amr[a].n_bins_indexable);
        ar.mean_depth = static_cast<double>(a_cov_bases[a]) / static_cast<double>(std::max<uint64_t>(1, idx.amr[a].gene_bp));
        ar.est_reads = amr_em.est_reads[a];
        double p_s = estimate_p_surv_truncated(static_cast<double>(a_sum_n[a]),
                                               static_cast<double>(a_sum_e[a]),
                                               static_cast<double>(a_n_chains[a]));
        ar.est_ani = (p_s > 0.0) ? std::clamp(std::pow(p_s, 1.0 / static_cast<double>(K_MER)) / std::max(0.5, 1.0 - eps_hat), 0.5, 1.0) : 0.5;
        double mu = r_amr_bg * static_cast<double>(idx.amr[a].gene_bp) + 1e-4;
        if (ar.cov_frac >= AMR_MIN_COV_FRAC && ar.mean_depth >= AMR_MIN_DEPTH &&
            ar.est_reads >= AMR_MIN_READS && ar.est_ani >= AMR_MIN_ANI) {
            amr_pvals.push_back(poisson_sf(static_cast<uint64_t>(std::llround(ar.est_reads)), mu));
            amr_scores.push_back(poisson_log10_bf(ar.est_reads, mu));
        } else {
            amr_pvals.push_back(1.0);
            amr_scores.push_back(0.0);
        }
        amr_rows.push_back(ar);
    }
    auto amr_q_bh = bh_fdr(amr_pvals, std::max<size_t>(1, na));
    auto amr_q_td = target_decoy_fdr(amr_scores, amr_decoy_scores);
    uint32_t n_called_amr = 0;
    for (size_t i = 0; i < amr_rows.size(); ++i) {
        if (amr_scores[i] > 0.0) {
            amr_rows[i].q_val = std::clamp(std::max(amr_q_bh[i], amr_q_td[i]), 0.0, 1.0);
            if (amr_rows[i].q_val <= ALPHA_FDR && amr_scores[i] >= MIN_LOG10_BF) {
                amr_rows[i].called = true;
                ++n_called_amr;
            }
        }
    }
    std::sort(amr_rows.begin(), amr_rows.end(), [&](const AmrRow& x, const AmrRow& y) {
        if (x.called != y.called) return x.called > y.called;
        if (x.cov_frac != y.cov_frac) return x.cov_frac > y.cov_frac;
        if (x.est_reads != y.est_reads) return x.est_reads > y.est_reads;
        return idx.get_str(idx.amr[x.a].id_str_off, idx.amr[x.a].id_str_len)
             < idx.get_str(idx.amr[y.a].id_str_off, idx.amr[y.a].id_str_len);
    });

    // 16. Format & atomically write TSVs and summary.json.
    uint64_t nan_cnt = 0, inf_cnt = 0;

    // species.tsv
    std::vector<uint32_t> sp_ord;
    for (uint32_t sp = 0; sp < ns; ++sp) {
        if (s_raw_best[sp] > 0) sp_ord.push_back(sp);
    }
    std::sort(sp_ord.begin(), sp_ord.end(), [&](uint32_t a, uint32_t b) {
        const auto& ea = sp_eval[a];
        const auto& eb = sp_eval[b];
        if (ea.called_species != eb.called_species) return ea.called_species > eb.called_species;
        if (ea.seq_abund != eb.seq_abund) return ea.seq_abund > eb.seq_abund;
        if (ea.log10_bf != eb.log10_bf) return ea.log10_bf > eb.log10_bf;
        return idx.species[a].species_taxid < idx.species[b].species_taxid;
    });
    std::string sp_buf = "species_taxid\torganism_name\tcalled\tsequence_abundance\ttaxonomic_abundance\t"
                         "estimated_reads\tunique_reads\tbreadth_obs\tbreadth_exp\tuniformity_ratio\t"
                         "estimated_ani\tlog10_bf\tq_value\tn_bins_obs\tn_bins_total\tbest_strain_id\n";
    for (uint32_t sp : sp_ord) {
        const auto& ev = sp_eval[sp];
        auto sname = idx.get_str(idx.species[sp].name_str_off, idx.species[sp].name_str_len);
        std::string_view bsid = sp_strain_unresolved[sp] ? std::string_view("unresolved") : idx.get_str(idx.genomes[ev.best_g].gid_str_off, idx.genomes[ev.best_g].gid_str_len);
        sp_buf += std::to_string(idx.species[sp].species_taxid);
        sp_buf.push_back('\t');
        sp_buf.append(sname.data(), sname.size());
        sp_buf.push_back('\t');
        sp_buf.push_back(ev.called_species ? '1' : '0');
        sp_buf.push_back('\t');
        sp_buf += pdetail::fmt_f(ev.called_species ? ev.seq_abund : 0.0, 8, nan_cnt, inf_cnt);
        sp_buf.push_back('\t');
        sp_buf += pdetail::fmt_f(ev.called_species ? ev.tax_abund : 0.0, 8, nan_cnt, inf_cnt);
        sp_buf.push_back('\t');
        sp_buf += pdetail::fmt_f(sp_em_reads[sp], 2, nan_cnt, inf_cnt);
        sp_buf.push_back('\t');
        sp_buf += std::to_string(static_cast<uint64_t>(std::llround(ev.uniq_sp)));
        sp_buf.push_back('\t');
        sp_buf += pdetail::fmt_f(ev.breadth_obs, 6, nan_cnt, inf_cnt);
        sp_buf.push_back('\t');
        sp_buf += pdetail::fmt_f(ev.breadth_exp, 6, nan_cnt, inf_cnt);
        sp_buf.push_back('\t');
        sp_buf += pdetail::fmt_f(ev.unif_u, 4, nan_cnt, inf_cnt);
        sp_buf.push_back('\t');
        sp_buf += pdetail::fmt_f(ev.ani, 5, nan_cnt, inf_cnt);
        sp_buf.push_back('\t');
        sp_buf += pdetail::fmt_f(ev.log10_bf, 3, nan_cnt, inf_cnt);
        sp_buf.push_back('\t');
        sp_buf += pdetail::fmt_sci(ev.q_val, nan_cnt, inf_cnt);
        sp_buf.push_back('\t');
        sp_buf += std::to_string(ev.n_bins_obs);
        sp_buf.push_back('\t');
        sp_buf += std::to_string(ev.n_bins_tot);
        sp_buf.push_back('\t');
        sp_buf.append(bsid.data(), bsid.size());
        sp_buf.push_back('\n');
    }

    // strains.tsv
    std::vector<uint32_t> st_ord;
    for (uint32_t g = 0; g < ng; ++g) {
        if (g_called[g] || g_raw_best[g] > 0) st_ord.push_back(g);
    }
    std::sort(st_ord.begin(), st_ord.end(), [&](uint32_t a, uint32_t b) {
        if (g_called[a] != g_called[b]) return g_called[a] > g_called[b];
        double sa = (g_called[a] && tot_g_bases > 0.0) ? em.est_bases[a] / tot_g_bases : 0.0;
        double sb = (g_called[b] && tot_g_bases > 0.0) ? em.est_bases[b] / tot_g_bases : 0.0;
        if (sa != sb) return sa > sb;
        return idx.get_str(idx.genomes[a].gid_str_off, idx.genomes[a].gid_str_len)
             < idx.get_str(idx.genomes[b].gid_str_off, idx.genomes[b].gid_str_len);
    });
    std::string st_buf = "genome_id\tspecies_taxid\torganism_name\tcalled\tsequence_abundance\t"
                         "taxonomic_abundance\testimated_reads\tunique_reads\tbreadth_obs\tbreadth_exp\t"
                         "estimated_ani\tq_value\n";
    for (uint32_t g : st_ord) {
        auto gid = idx.get_str(idx.genomes[g].gid_str_off, idx.genomes[g].gid_str_len);
        auto oname = idx.get_str(idx.genomes[g].name_str_off, idx.genomes[g].name_str_len);
        double sa = (g_called[g] && tot_g_bases > 0.0) ? em.est_bases[g] / tot_g_bases : 0.0;
        double gc = em.est_bases[g] / static_cast<double>(std::max<uint64_t>(1, idx.genomes[g].genome_bp));
        double ta = (g_called[g] && tot_g_copies > 0.0) ? gc / tot_g_copies : 0.0;
        uint32_t tb = idx.genomes[g].n_bins_indexable;
        double eu = 0.0, dummy = 0.0;
        occupancy_moments(g_uniq_best[g], tb, eu, dummy);
        st_buf.append(gid.data(), gid.size());
        st_buf.push_back('\t');
        st_buf += std::to_string(idx.genomes[g].species_taxid);
        st_buf.push_back('\t');
        st_buf.append(oname.data(), oname.size());
        st_buf.push_back('\t');
        st_buf.push_back(g_called[g] ? '1' : '0');
        st_buf.push_back('\t');
        st_buf += pdetail::fmt_f(sa, 8, nan_cnt, inf_cnt);
        st_buf.push_back('\t');
        st_buf += pdetail::fmt_f(ta, 8, nan_cnt, inf_cnt);
        st_buf.push_back('\t');
        st_buf += pdetail::fmt_f(em.est_reads[g], 2, nan_cnt, inf_cnt);
        st_buf.push_back('\t');
        st_buf += std::to_string(static_cast<uint64_t>(std::llround(g_uniq_st[g])));
        st_buf.push_back('\t');
        st_buf += pdetail::fmt_f(static_cast<double>(g_obs_bins_best[g]) / static_cast<double>(tb), 6, nan_cnt, inf_cnt);
        st_buf.push_back('\t');
        st_buf += pdetail::fmt_f(eu / static_cast<double>(tb), 6, nan_cnt, inf_cnt);
        st_buf.push_back('\t');
        st_buf += pdetail::fmt_f(g_ani[g].ani, 5, nan_cnt, inf_cnt);
        st_buf.push_back('\t');
        st_buf += pdetail::fmt_sci(g_qval[g], nan_cnt, inf_cnt);
        st_buf.push_back('\n');
    }

    // taxonomy.tsv
    std::string tx_buf = "rank\ttaxid\tname\tcalled\tsequence_abundance\ttaxonomic_abundance\t"
                         "estimated_reads\testimated_ani\tq_value\n";
    for (const auto& ta : tax_rows) {
        double sa = (ta.called && rank_tot_b[ta.rank_code] > 0.0) ? ta.bases / rank_tot_b[ta.rank_code] : 0.0;
        double t_ab = (ta.called && rank_tot_c[ta.rank_code] > 0.0) ? ta.copies / rank_tot_c[ta.rank_code] : 0.0;
        double ani = (ta.ani_wtot > 0.0) ? (ta.ani_wsum / ta.ani_wtot) : 0.0;
        tx_buf += code_to_rank(ta.rank_code);
        tx_buf.push_back('\t');
        tx_buf += std::to_string(ta.taxid);
        tx_buf.push_back('\t');
        tx_buf += ta.name;
        tx_buf.push_back('\t');
        tx_buf.push_back(ta.called ? '1' : '0');
        tx_buf.push_back('\t');
        tx_buf += pdetail::fmt_f(sa, 8, nan_cnt, inf_cnt);
        tx_buf.push_back('\t');
        tx_buf += pdetail::fmt_f(t_ab, 8, nan_cnt, inf_cnt);
        tx_buf.push_back('\t');
        tx_buf += pdetail::fmt_f(ta.reads, 2, nan_cnt, inf_cnt);
        tx_buf.push_back('\t');
        tx_buf += pdetail::fmt_f(ani, 5, nan_cnt, inf_cnt);
        tx_buf.push_back('\t');
        tx_buf += pdetail::fmt_sci(ta.min_q, nan_cnt, inf_cnt);
        tx_buf.push_back('\n');
    }

    // amr.tsv
    std::string am_buf = "gene_id\tgene_symbol\tcalled\tcoverage_frac\tmean_depth\testimated_reads\testimated_ani\tq_value\n";
    for (const auto& ar : amr_rows) {
        if (!ar.called && ar.cov_frac < 0.10) continue;
        auto gid = idx.get_str(idx.amr[ar.a].id_str_off, idx.amr[ar.a].id_str_len);
        auto sym = idx.get_str(idx.amr[ar.a].sym_str_off, idx.amr[ar.a].sym_str_len);
        am_buf.append(gid.data(), gid.size());
        am_buf.push_back('\t');
        am_buf.append(sym.data(), sym.size());
        am_buf.push_back('\t');
        am_buf.push_back(ar.called ? '1' : '0');
        am_buf.push_back('\t');
        am_buf += pdetail::fmt_f(ar.cov_frac, 6, nan_cnt, inf_cnt);
        am_buf.push_back('\t');
        am_buf += pdetail::fmt_f(ar.mean_depth, 3, nan_cnt, inf_cnt);
        am_buf.push_back('\t');
        am_buf += pdetail::fmt_f(ar.est_reads, 2, nan_cnt, inf_cnt);
        am_buf.push_back('\t');
        am_buf += pdetail::fmt_f(ar.est_ani, 5, nan_cnt, inf_cnt);
        am_buf.push_back('\t');
        am_buf += pdetail::fmt_sci(ar.q_val, nan_cnt, inf_cnt);
        am_buf.push_back('\n');
    }

    // summary.json
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    double peak_rss = pdetail::get_peak_rss_mb();
    std::string sm_buf = "{\n"
        "  \"n_reads_input\": " + std::to_string(n_reads_input) + ",\n"
        "  \"n_bases_input\": " + std::to_string(n_bases_input) + ",\n"
        "  \"n_reads_host\": " + std::to_string(n_reads_host) + ",\n"
        "  \"n_reads_low_complexity\": " + std::to_string(n_reads_lc) + ",\n"
        "  \"n_reads_microbial\": " + std::to_string(n_reads_micro) + ",\n"
        "  \"n_reads_unclassified\": " + std::to_string(n_reads_uncls) + ",\n"
        "  \"n_called_species\": " + std::to_string(n_called_species) + ",\n"
        "  \"n_called_strains\": " + std::to_string(n_called_strains) + ",\n"
        "  \"n_called_genera\": " + std::to_string(n_called_genera) + ",\n"
        "  \"n_called_families\": " + std::to_string(n_called_families) + ",\n"
        "  \"n_called_amr\": " + std::to_string(n_called_amr) + ",\n"
        "  \"estimated_error_rate\": " + pdetail::fmt_f(eps_hat, 6, nan_cnt, inf_cnt) + ",\n"
        "  \"em_iterations\": " + std::to_string(em.iterations) + ",\n"
        "  \"em_max_iterations\": " + std::to_string(em.max_iterations) + ",\n"
        "  \"em_converged\": " + std::string(em.converged ? "true" : "false") + ",\n"
        "  \"em_delta\": " + pdetail::fmt_sci(em.delta, nan_cnt, inf_cnt) + ",\n"
        "  \"em_kkt_gap\": " + pdetail::fmt_sci(em.kkt_gap, nan_cnt, inf_cnt) + ",\n"
        "  \"nan_count\": " + std::to_string(nan_cnt) + ",\n"
        "  \"inf_count\": " + std::to_string(inf_cnt) + ",\n"
        "  \"peak_rss_mb\": " + pdetail::fmt_f(peak_rss, 2, nan_cnt, inf_cnt) + ",\n"
        "  \"wall_sec\": " + pdetail::fmt_f(wall_sec, 4, nan_cnt, inf_cnt) + ",\n"
        "  \"threads\": " + std::to_string(nthreads) + ",\n"
        "  \"version\": \"" + std::string(VERSION_STR) + "\"\n"
        "}\n";

    int rc = lit::atomic_write_file(p_species, sp_buf);
    if (rc == lit::EXIT_OK) rc = lit::atomic_write_file(p_strains, st_buf);
    if (rc == lit::EXIT_OK) rc = lit::atomic_write_file(p_tax, tx_buf);
    if (rc == lit::EXIT_OK) rc = lit::atomic_write_file(p_amr, am_buf);
    if (rc == lit::EXIT_OK) rc = lit::atomic_write_file(p_sum, sm_buf);
    if (rc == lit::EXIT_OK && cfg.emit_unclassified) {
        if (lit::is_symlink_path(p_uncls)) rc = lit::EXIT_SAFETY_ERR;
        else if (std::rename(uncls_tmp.c_str(), p_uncls.c_str()) != 0) rc = lit::EXIT_INPUT_ERR;
    }
    if (rc == lit::EXIT_OK && cfg.emit_reads) {
        if (lit::is_symlink_path(p_reads)) rc = lit::EXIT_SAFETY_ERR;
        else if (std::rename(reads_tmp.c_str(), p_reads.c_str()) != 0) rc = lit::EXIT_INPUT_ERR;
    }
    if (rc != lit::EXIT_OK) {
        cleanup_opt();
        return rc;
    }
    return lit::EXIT_OK;
}

} // namespace litd
