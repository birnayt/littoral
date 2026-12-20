#pragma once
// LITTORAL: streaming 64-shard index builder & safe mmap index reader.
// Apache-2.0.

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "io_util.hpp"
#include "types.hpp"

namespace litd {

struct BuildConfig {
    std::string manifest_path;
    std::string taxonomy_path;
    std::string out_path;
    std::vector<std::string> host_paths;
    std::string amr_path;
    int threads = 1;
};

struct ShardRec {
    uint64_t h;
    uint64_t posting;
};

class MappedIndex {
public:
    MappedIndex() = default;
    ~MappedIndex() { close(); }
    MappedIndex(const MappedIndex&) = delete;
    MappedIndex& operator=(const MappedIndex&) = delete;

    bool open(const std::string& path, std::string& err) {
        close();
        struct stat st {};
        if (stat(path.c_str(), &st) != 0) {
            err = "cannot stat index: " + path;
            return false;
        }
        if (!S_ISREG(st.st_mode)) {
            err = "index path is not a regular file: " + path;
            return false;
        }
        if (static_cast<uint64_t>(st.st_size) < sizeof(IDX_MAGIC) + sizeof(uint64_t) + sizeof(IndexHeaderDisk) + sizeof(IDX_END_MAGIC)) {
            err = "index file is too small / corrupt: " + path;
            return false;
        }
        size_ = static_cast<size_t>(st.st_size);
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "cannot open index: " + path;
            return false;
        }
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed on index: " + path;
            close();
            return false;
        }
        base_ = static_cast<const unsigned char*>(p);
        ::madvise(p, size_, MADV_RANDOM);

        if (std::memcmp(base_, IDX_MAGIC, sizeof(IDX_MAGIC)) != 0) {
            err = "invalid index magic: " + path;
            close();
            return false;
        }
        if (std::memcmp(base_ + size_ - sizeof(IDX_END_MAGIC), IDX_END_MAGIC, sizeof(IDX_END_MAGIC)) != 0) {
            err = "truncated index (missing trailing magic): " + path;
            close();
            return false;
        }
        uint64_t meta_len = 0;
        std::memcpy(&meta_len, base_ + sizeof(IDX_MAGIC), sizeof(meta_len));
        const uint64_t prefix_bytes = sizeof(IDX_MAGIC) + sizeof(uint64_t);
        const uint64_t tail_bytes = sizeof(IndexHeaderDisk) + sizeof(IDX_END_MAGIC);
        if (static_cast<uint64_t>(size_) < prefix_bytes + tail_bytes ||
            meta_len > static_cast<uint64_t>(size_) - prefix_bytes - tail_bytes) {
            err = "corrupt index metadata length";
            close();
            return false;
        }
        uint64_t hdr_off = align_up(prefix_bytes + meta_len, 8ULL);
        if (hdr_off > static_cast<uint64_t>(size_) - tail_bytes) {
            err = "corrupt index metadata length";
            close();
            return false;
        }
        std::memcpy(&hdr, base_ + hdr_off, sizeof(IndexHeaderDisk));
        IndexHeaderDisk chk_hdr = hdr;
        chk_hdr.header_checksum = 0;
        if (fnv1a_64(&chk_hdr, sizeof(chk_hdr)) != hdr.header_checksum) {
            err = "index header checksum mismatch";
            close();
            return false;
        }
        if (hdr.format_version != FORMAT_VERSION || hdr.k_mer != K_MER || hdr.s_mer != S_MER || hdr.t_off != T_OFF) {
            err = "incompatible index format/parameters";
            close();
            return false;
        }
        if (hdr.total_file_bytes != static_cast<uint64_t>(size_)) {
            err = "index file size mismatch";
            close();
            return false;
        }
        {
            const uint64_t body_start = hdr_off + sizeof(IndexHeaderDisk);
            const uint64_t body_end = static_cast<uint64_t>(size_) - sizeof(IDX_END_MAGIC);
            if (body_start > body_end) {
                err = "corrupt index body bounds";
                close();
                return false;
            }
            uint64_t got_chk = 0;
            if (!fast_body_checksum_fd(fd_, body_start, body_end - body_start, got_chk) || got_chk != hdr.body_checksum) {
                err = "index body checksum mismatch (corrupt index)";
                close();
                return false;
            }
        }

        auto check_range = [&](uint64_t off, uint64_t count, uint64_t elem_size, uint64_t align) -> bool {
            if ((off % align) != 0) return false;
            const uint64_t sz = static_cast<uint64_t>(size_);
            if (off > sz) return false;
            if (elem_size > 0 && count > (sz - off) / elem_size) return false;
            return true;
        };
        if ((hdr.has_host && (hdr.host_n_blocks == 0 || (hdr.host_n_blocks & (hdr.host_n_blocks - 1ULL)) != 0ULL)) ||
            !check_range(hdr.off_genomes, hdr.n_genomes, sizeof(GenomeDisk), 8) ||
            !check_range(hdr.off_species, hdr.n_species, sizeof(SpeciesDisk), 8) ||
            !check_range(hdr.off_taxa, hdr.n_taxa, sizeof(TaxonDisk), 8) ||
            !check_range(hdr.off_amr, hdr.n_amr, sizeof(AmrDisk), 8) ||
            !check_range(hdr.off_str_pool, hdr.str_pool_bytes, 1, 1) ||
            !check_range(hdr.off_sketch_hashes, hdr.total_sketch_hashes, sizeof(uint32_t), 4) ||
            !check_range(hdr.off_host_bloom, hdr.host_n_blocks, 64ULL, 64) ||
            !check_range(hdr.off_prefix, PREFIX_SIZE + 1ULL, sizeof(uint32_t), 4) ||
            !check_range(hdr.off_key_suf, hdr.n_keys, sizeof(uint32_t), 4) ||
            !check_range(hdr.off_val, hdr.n_keys, sizeof(uint64_t), 8) ||
            !check_range(hdr.off_overflow, hdr.n_overflow, sizeof(uint64_t), 8) ||
            (hdr.has_amr && (
                !check_range(hdr.off_amr_prefix, AMR_PREFIX_SIZE + 1ULL, sizeof(uint32_t), 4) ||
                !check_range(hdr.off_amr_key_suf, hdr.n_amr_keys, sizeof(uint32_t), 4) ||
                !check_range(hdr.off_amr_val, hdr.n_amr_keys, sizeof(uint64_t), 8) ||
                !check_range(hdr.off_amr_overflow, hdr.n_amr_overflow, sizeof(uint64_t), 8)))) {
            err = "corrupt index section offsets";
            close();
            return false;
        }

        genomes = reinterpret_cast<const GenomeDisk*>(base_ + hdr.off_genomes);
        species = reinterpret_cast<const SpeciesDisk*>(base_ + hdr.off_species);
        taxa = reinterpret_cast<const TaxonDisk*>(base_ + hdr.off_taxa);
        amr = reinterpret_cast<const AmrDisk*>(base_ + hdr.off_amr);
        str_pool = reinterpret_cast<const char*>(base_ + hdr.off_str_pool);
        sketch_hashes = reinterpret_cast<const uint32_t*>(base_ + hdr.off_sketch_hashes);

        if (hdr.has_host && hdr.host_n_blocks > 0) {
            host_bloom.words = reinterpret_cast<const uint64_t*>(base_ + hdr.off_host_bloom);
            host_bloom.block_mask = hdr.host_n_blocks - 1ULL;
            host_bloom.valid = true;
        }
        main_tbl.prefix = reinterpret_cast<const uint32_t*>(base_ + hdr.off_prefix);
        main_tbl.key_suf = reinterpret_cast<const uint32_t*>(base_ + hdr.off_key_suf);
        main_tbl.val = reinterpret_cast<const uint64_t*>(base_ + hdr.off_val);
        main_tbl.overflow = reinterpret_cast<const uint64_t*>(base_ + hdr.off_overflow);
        main_tbl.key_shift = KEY54_SHIFT;
        main_tbl.valid = (hdr.n_keys > 0);

        if (hdr.has_amr && hdr.n_amr_keys > 0) {
            amr_tbl.prefix = reinterpret_cast<const uint32_t*>(base_ + hdr.off_amr_prefix);
            amr_tbl.key_suf = reinterpret_cast<const uint32_t*>(base_ + hdr.off_amr_key_suf);
            amr_tbl.val = reinterpret_cast<const uint64_t*>(base_ + hdr.off_amr_val);
            amr_tbl.overflow = reinterpret_cast<const uint64_t*>(base_ + hdr.off_amr_overflow);
            amr_tbl.key_shift = AMR_KEY50_SHIFT;
            amr_tbl.valid = true;
        }
        return true;
    }

    void close() {
        if (base_) {
            ::munmap(const_cast<unsigned char*>(base_), size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        size_ = 0;
        host_bloom = BloomView{};
        main_tbl = RadixTableView{};
        amr_tbl = RadixTableView{};
    }

    std::string_view get_str(uint32_t off, uint32_t len) const noexcept {
        const uint64_t uoff = static_cast<uint64_t>(off);
        const uint64_t ulen = static_cast<uint64_t>(len);
        if (uoff > hdr.str_pool_bytes || ulen > hdr.str_pool_bytes - uoff) return {};
        return std::string_view(str_pool + off, len);
    }

    IndexHeaderDisk hdr{};
    const GenomeDisk* genomes = nullptr;
    const SpeciesDisk* species = nullptr;
    const TaxonDisk* taxa = nullptr;
    const AmrDisk* amr = nullptr;
    const char* str_pool = nullptr;
    const uint32_t* sketch_hashes = nullptr;
    BloomView host_bloom{};
    RadixTableView main_tbl{};
    RadixTableView amr_tbl{};

private:
    int fd_ = -1;
    const unsigned char* base_ = nullptr;
    size_t size_ = 0;
};

namespace detail {

inline bool parse_u64(const std::string& s, uint64_t& out) noexcept {
    if (s.empty()) { out = 0; return true; }
    char* end = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline uint64_t next_pow2(uint64_t x) noexcept {
    if (x <= 1) return 1;
    --x;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    x |= x >> 32;
    return x + 1;
}

inline bool write_all(FILE* fp, const void* data, size_t n) {
    if (n == 0) return true;
    return std::fwrite(data, 1, n, fp) == n;
}

inline bool write_zeros(FILE* fp, size_t n) {
    static const unsigned char Z[4096] = {0};
    while (n > 0) {
        size_t take = std::min(n, sizeof(Z));
        if (!write_all(fp, Z, take)) return false;
        n -= take;
    }
    return true;
}

inline bool copy_file_to(FILE* dst, const std::string& src_path, uint64_t expected_bytes) {
    FILE* src = std::fopen(src_path.c_str(), "rb");
    if (!src) return false;
    std::vector<unsigned char> buf(1 << 22);
    uint64_t total = 0;
    while (true) {
        size_t n = std::fread(buf.data(), 1, buf.size(), src);
        if (std::ferror(src)) { std::fclose(src); return false; }
        if (n == 0) break;
        if (!write_all(dst, buf.data(), n)) { std::fclose(src); return false; }
        total += n;
    }
    std::fclose(src);
    return total == expected_bytes;
}

inline std::string parent_dir(const std::string& p) {
    size_t pos = p.find_last_of('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return p.substr(0, pos);
}

inline bool has_symlink_component(const std::string& p) noexcept {
    std::string cur;
    for (size_t i = 0; i < p.size(); ++i) {
        cur.push_back(p[i]);
        if (p[i] == '/' || i + 1 == p.size()) {
            if (cur == "/" || cur.empty()) continue;
            std::string trimmed = cur;
            while (trimmed.size() > 1 && trimmed.back() == '/') trimmed.pop_back();
            if (lit::is_symlink_path(trimmed)) return true;
        }
    }
    return false;
}

struct StrPoolBuilder {
    std::string data;
    std::pair<uint32_t, uint32_t> add(const std::string& s) {
        uint32_t off = static_cast<uint32_t>(data.size());
        data.append(s);
        return {off, static_cast<uint32_t>(s.size())};
    }
};

struct ManifestRow {
    std::string genome_id;
    std::string path;
    uint64_t taxid = 0;
    uint64_t species_taxid = 0;
    uint64_t genus_taxid = 0;
    uint64_t family_taxid = 0;
    std::string group;
    uint64_t genome_bp = 0;
    std::string organism_name;
};

} // namespace detail

inline int build_index(const BuildConfig& cfg) {
    {
        std::string op_clean = cfg.out_path;
        while (op_clean.size() > 1 && op_clean.back() == '/') op_clean.pop_back();
        if (lit::is_symlink_path(op_clean)) {
        std::cerr << "error: refusing symlink in output path: " << cfg.out_path << "\n";
        return lit::EXIT_SAFETY_ERR;
        }
    }
    if (lit::is_dir_path(cfg.out_path)) {
        std::cerr << "error: output index path is an existing directory: " << cfg.out_path << "\n";
        return lit::EXIT_INPUT_ERR;
    }
    std::string pdir = detail::parent_dir(cfg.out_path);
    int drc = lit::ensure_dir_no_symlink(pdir, false);
    if (drc != lit::EXIT_OK) {
        std::cerr << "error: cannot prepare parent directory: " << pdir << "\n";
        return drc;
    }

    // 1. Load taxonomy.tsv
    detail::StrPoolBuilder spool;
    std::vector<TaxonDisk> taxa;
    std::unordered_map<uint64_t, std::string> tax_names;
    {
        lit::StrictLineReader lr;
        std::string err, line;
        if (!lr.open(cfg.taxonomy_path, err)) {
            std::cerr << "error: " << err << "\n";
            return lit::EXIT_INPUT_ERR;
        }
        if (!lr.getline(line, err)) {
            std::cerr << "error: empty taxonomy file\n";
            return lit::EXIT_INPUT_ERR;
        }
        auto hdr_cols = lit::split_tab(line);
        std::unordered_map<std::string, size_t> cmap;
        for (size_t i = 0; i < hdr_cols.size(); ++i) cmap[hdr_cols[i]] = i;
        if (!cmap.count("taxid") || !cmap.count("parent_taxid") || !cmap.count("rank") || !cmap.count("name")) {
            std::cerr << "error: taxonomy.tsv missing required columns\n";
            return lit::EXIT_INPUT_ERR;
        }
        size_t it = cmap["taxid"], ip = cmap["parent_taxid"], ir = cmap["rank"], in = cmap["name"];
        while (lr.getline(line, err)) {
            if (line.empty()) continue;
            auto cols = lit::split_tab(line);
            if (cols.size() <= std::max({it, ip, ir, in})) continue;
            uint64_t tid = 0, pid = 0;
            if (!detail::parse_u64(cols[it], tid) || !detail::parse_u64(cols[ip], pid)) continue;
            TaxonDisk td{};
            td.taxid = tid;
            td.parent_taxid = pid;
            td.rank_code = rank_to_code(cols[ir]);
            auto [off, len] = spool.add(cols[in]);
            td.name_str_off = off;
            td.name_str_len = len;
            taxa.push_back(td);
            tax_names[tid] = cols[in];
        }
        if (!lr.ok()) {
            std::cerr << "error reading taxonomy: " << err << "\n";
            return lit::EXIT_INPUT_ERR;
        }
        std::sort(taxa.begin(), taxa.end(), [](const TaxonDisk& a, const TaxonDisk& b) {
            return a.taxid < b.taxid;
        });
    }

    // 2. Load genomes.tsv manifest
    std::vector<detail::ManifestRow> rows;
    {
        lit::StrictLineReader lr;
        std::string err, line;
        if (!lr.open(cfg.manifest_path, err)) {
            std::cerr << "error: " << err << "\n";
            return lit::EXIT_INPUT_ERR;
        }
        if (!lr.getline(line, err)) {
            std::cerr << "error: empty manifest file\n";
            return lit::EXIT_INPUT_ERR;
        }
        auto hdr_cols = lit::split_tab(line);
        std::unordered_map<std::string, size_t> cmap;
        for (size_t i = 0; i < hdr_cols.size(); ++i) cmap[hdr_cols[i]] = i;
        const char* req[9] = {"genome_id","path","taxid","species_taxid","genus_taxid","family_taxid","group","genome_bp","organism_name"};
        for (const char* r : req) {
            if (!cmap.count(r)) {
                std::cerr << "error: manifest missing column " << r << "\n";
                return lit::EXIT_INPUT_ERR;
            }
        }
        const size_t i_gid = cmap["genome_id"];
        const size_t i_path = cmap["path"];
        const size_t i_tid = cmap["taxid"];
        const size_t i_sp = cmap["species_taxid"];
        const size_t i_gen = cmap["genus_taxid"];
        const size_t i_fam = cmap["family_taxid"];
        const size_t i_grp = cmap["group"];
        const size_t i_bp = cmap["genome_bp"];
        const size_t i_org = cmap["organism_name"];
        const size_t max_col = std::max({i_gid, i_path, i_tid, i_sp, i_gen, i_fam, i_grp, i_bp, i_org});
        while (lr.getline(line, err)) {
            if (line.empty()) continue;
            auto cols = lit::split_tab(line);
            if (cols.size() <= max_col) {
                std::cerr << "error: malformed manifest row\n";
                return lit::EXIT_INPUT_ERR;
            }
            detail::ManifestRow mr;
            mr.genome_id = cols[i_gid];
            mr.path = cols[i_path];
            if (!detail::parse_u64(cols[i_tid], mr.taxid) ||
                !detail::parse_u64(cols[i_sp], mr.species_taxid) ||
                !detail::parse_u64(cols[i_gen], mr.genus_taxid) ||
                !detail::parse_u64(cols[i_fam], mr.family_taxid) ||
                !detail::parse_u64(cols[i_bp], mr.genome_bp)) {
                std::cerr << "error: invalid integer in manifest for " << mr.genome_id << "\n";
                return lit::EXIT_INPUT_ERR;
            }
            mr.group = cols[i_grp];
            mr.organism_name = cols[i_org];
            if (mr.species_taxid == 0) mr.species_taxid = mr.taxid;
            rows.push_back(std::move(mr));
        }
        if (!lr.ok()) {
            std::cerr << "error reading manifest: " << err << "\n";
            return lit::EXIT_INPUT_ERR;
        }
        if (rows.empty()) {
            std::cerr << "error: manifest has 0 genomes\n";
            return lit::EXIT_INPUT_ERR;
        }
        std::sort(rows.begin(), rows.end(), [](const detail::ManifestRow& a, const detail::ManifestRow& b) {
            return a.genome_id < b.genome_id;
        });
    }

    // Build species table dynamically from manifest.
    std::vector<uint64_t> sp_tids;
    sp_tids.reserve(rows.size());
    for (const auto& r : rows) sp_tids.push_back(r.species_taxid);
    std::sort(sp_tids.begin(), sp_tids.end());
    sp_tids.erase(std::unique(sp_tids.begin(), sp_tids.end()), sp_tids.end());
    std::unordered_map<uint64_t, uint32_t> sp_map;
    for (size_t i = 0; i < sp_tids.size(); ++i) sp_map[sp_tids[i]] = static_cast<uint32_t>(i);

    std::vector<SpeciesDisk> species(sp_tids.size());
    std::vector<std::vector<uint64_t>> sp_bps(sp_tids.size());
    for (size_t i = 0; i < sp_tids.size(); ++i) {
        species[i].species_taxid = sp_tids[i];
        auto it = tax_names.find(sp_tids[i]);
        if (it != tax_names.end()) {
            auto [off, len] = spool.add(it->second);
            species[i].name_str_off = off;
            species[i].name_str_len = len;
        }
    }

    if (rows.size() >= (1ULL << 20)) {
        std::cerr << "error: manifest exceeds 20-bit genome limit (1,048,575)\n";
        return lit::EXIT_INPUT_ERR;
    }
    const uint32_t n_genomes = static_cast<uint32_t>(rows.size());
    std::vector<GenomeDisk> genomes(n_genomes);
    for (uint32_t g = 0; g < n_genomes; ++g) {
        const auto& r = rows[g];
        uint32_t si = sp_map[r.species_taxid];
        genomes[g].genome_bp = r.genome_bp;
        genomes[g].taxid = r.taxid;
        genomes[g].species_taxid = r.species_taxid;
        genomes[g].genus_taxid = r.genus_taxid;
        genomes[g].family_taxid = r.family_taxid;
        genomes[g].species_idx = si;
        auto [go, gl] = spool.add(r.genome_id);
        genomes[g].gid_str_off = go;
        genomes[g].gid_str_len = gl;
        auto [no, nl] = spool.add(r.organism_name);
        genomes[g].name_str_off = no;
        genomes[g].name_str_len = nl;
        if (species[si].genus_taxid == 0) species[si].genus_taxid = r.genus_taxid;
        if (species[si].family_taxid == 0) species[si].family_taxid = r.family_taxid;
        if (species[si].name_str_len == 0) {
            species[si].name_str_off = no;
            species[si].name_str_len = nl;
        }
        double sf = (r.genome_bp < SMALL_GENOME_BP) ? FRAC_DENSE : FRAC_BASE;
        genomes[g].sample_frac = sf;
        genomes[g].sample_thresh = threshold_from_frac(sf);
        double est_k = std::max(1.0, static_cast<double>(r.genome_bp) / static_cast<double>(W_SYN) * sf);
        double ani_f = std::min(1.0, static_cast<double>(TARGET_SKETCH_SIZE) / est_k);
        genomes[g].ani_sketch_thresh = threshold_from_frac(sf * ani_f);
        genomes[g].n_bins_total = compute_n_bins(std::max<uint64_t>(1, r.genome_bp));
        sp_bps[si].push_back(r.genome_bp);
    }
    for (size_t i = 0; i < species.size(); ++i) {
        auto& v = sp_bps[i];
        std::sort(v.begin(), v.end());
        species[i].rep_bp = v.empty() ? 1 : v[v.size() / 2];
    }

    // 3. Build host blocked Bloom filter (parallel across host files).
    BlockedBloomBuilder bloom;
    double host_fpr = 0.0;
    if (!cfg.host_paths.empty()) {
        uint64_t est_bp = 0;
        for (const auto& hp : cfg.host_paths) {
            struct stat st {};
            if (stat(hp.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                std::cerr << "error: cannot stat host FASTA: " << hp << "\n";
                return lit::EXIT_INPUT_ERR;
            }
            est_bp += static_cast<uint64_t>(st.st_size) * (lit::ends_with_ci(hp, ".gz") ? 4ULL : 1ULL);
        }
        uint64_t est_seeds = std::max<uint64_t>(1ULL << 16, est_bp / static_cast<uint64_t>(W_SYN));
        // Cap at 512 MiB (2^32 bits = 2^23 blocks of 64 bytes).
        uint64_t target_bits = std::clamp<uint64_t>(detail::next_pow2(est_seeds * 16ULL), 1ULL << 23, 1ULL << 32);
        uint64_t n_blocks = target_bits >> 9;
        bloom.init(n_blocks);

        int host_err = 0;
        std::string host_err_msg;
        std::mutex err_mtx;
        // Read host files in parallel (typically 2 files: GRCh38 + CHM13).
        const int nh = static_cast<int>(cfg.host_paths.size());
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
        #endif
        for (int hi = 0; hi < nh; ++hi) {
            if (__atomic_load_n(&host_err, __ATOMIC_RELAXED)) continue;
            lit::SeqReader sr;
            std::string err;
            if (!sr.open(cfg.host_paths[static_cast<size_t>(hi)], err)) {
                std::lock_guard<std::mutex> lk(err_mtx);
                host_err_msg = err;
                __atomic_store_n(&host_err, 1, __ATOMIC_RELAXED);
                continue;
            }
            lit::SeqRecord rec;
            while (sr.next(rec, err)) {
                if (__atomic_load_n(&host_err, __ATOMIC_RELAXED)) break;
                extract_open_syncmers(rec.seq.data(), rec.seq.size(),
                    [&](uint32_t, bool, uint64_t h) noexcept {
                        bloom.insert_atomic(h);
                    });
            }
            if (!sr.ok()) {
                std::lock_guard<std::mutex> lk(err_mtx);
                host_err_msg = err;
                __atomic_store_n(&host_err, 1, __ATOMIC_RELAXED);
            }
        }
        if (host_err) {
            std::cerr << "error reading host: " << host_err_msg << "\n";
            return lit::EXIT_INPUT_ERR;
        }
        host_fpr = bloom.compute_exact_fpr();
    }
    BloomView bview = bloom.view();

    // 4. Temp file paths & cleanup guard.
    std::string pid_s = std::to_string(static_cast<long long>(getpid()));
    std::string tmp_prefix = cfg.out_path + ".tmp." + pid_s;
    std::vector<std::string> shard_paths(N_BUILD_SHARDS);
    std::vector<uint64_t> sp_collapsed_keys(species.size(), 0ULL);
    for (int s = 0; s < N_BUILD_SHARDS; ++s) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), ".s%02d", s);
        shard_paths[static_cast<size_t>(s)] = tmp_prefix + buf;
    }
    std::string ks_path = tmp_prefix + ".ks";
    std::string vl_path = tmp_prefix + ".vl";
    std::string ov_path = tmp_prefix + ".ov";
    std::string out_tmp = tmp_prefix + ".idx";

    auto cleanup_tmps = [&]() {
        for (const auto& sp : shard_paths) ::unlink(sp.c_str());
        ::unlink(ks_path.c_str());
        ::unlink(vl_path.c_str());
        ::unlink(ov_path.c_str());
        ::unlink(out_tmp.c_str());
    };

    std::vector<FILE*> shard_fps(N_BUILD_SHARDS, nullptr);
    std::vector<std::vector<char>> shard_iobufs(N_BUILD_SHARDS);
    for (int s = 0; s < N_BUILD_SHARDS; ++s) {
        if (lit::is_symlink_path(shard_paths[static_cast<size_t>(s)])) {
            for (FILE* f : shard_fps) if (f) std::fclose(f);
            cleanup_tmps();
            return lit::EXIT_SAFETY_ERR;
        }
        FILE* f = std::fopen(shard_paths[static_cast<size_t>(s)].c_str(), "wb");
        if (!f) {
            for (FILE* fp : shard_fps) if (fp) std::fclose(fp);
            cleanup_tmps();
            std::cerr << "error: cannot create shard temp file\n";
            return lit::EXIT_INPUT_ERR;
        }
        shard_iobufs[static_cast<size_t>(s)].resize(1 << 19);
        std::setvbuf(f, shard_iobufs[static_cast<size_t>(s)].data(), _IOFBF, shard_iobufs[static_cast<size_t>(s)].size());
        shard_fps[static_cast<size_t>(s)] = f;
    }
    std::array<std::mutex, N_BUILD_SHARDS> shard_mtx;

    // 5. Stream targets + 1:1 reversed-non-complemented decoys into 64 shards in parallel.
    std::vector<std::array<uint64_t, BIN_WORDS>> idx_bins(n_genomes);
    for (auto& a : idx_bins) a.fill(0ULL);
    std::vector<uint64_t> actual_bps(n_genomes, 0);

    int gen_err = 0;
    std::string gen_err_msg;
    std::mutex gerr_mtx;

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        std::array<std::vector<ShardRec>, N_BUILD_SHARDS> loc;
        for (int s = 0; s < N_BUILD_SHARDS; ++s) loc[static_cast<size_t>(s)].reserve(4096);

        auto flush_shard = [&](int s) -> bool {
            auto& v = loc[static_cast<size_t>(s)];
            if (v.empty()) return true;
            std::lock_guard<std::mutex> lk(shard_mtx[static_cast<size_t>(s)]);
            bool ok = detail::write_all(shard_fps[static_cast<size_t>(s)], v.data(), v.size() * sizeof(ShardRec));
            v.clear();
            return ok;
        };

        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
        #endif
        for (uint32_t g = 0; g < n_genomes; ++g) {
            if (__atomic_load_n(&gen_err, __ATOMIC_RELAXED)) continue;
            lit::SeqReader sr;
            std::string err;
            if (!sr.open(rows[g].path, err)) {
                std::lock_guard<std::mutex> lk(gerr_mtx);
                gen_err_msg = err;
                __atomic_store_n(&gen_err, 1, __ATOMIC_RELAXED);
                continue;
            }
            const uint64_t sth = genomes[g].sample_thresh;
            const uint64_t bp_denom = std::max<uint64_t>(1, rows[g].genome_bp);
            const uint32_t nb = genomes[g].n_bins_total;
            uint64_t real_off = 0;
            uint64_t virt_off = 0;
            auto& bmask = idx_bins[g];

            lit::SeqRecord rec;
            while (sr.next(rec, err)) {
                if (__atomic_load_n(&gen_err, __ATOMIC_RELAXED)) break;
                const size_t clen = rec.seq.size();
                if (clen >= static_cast<size_t>(K_MER)) {
                    // Target syncmers.
                    extract_open_syncmers(rec.seq.data(), clen,
                        [&](uint32_t pos, bool is_rev, uint64_t h) {
                            if (h > sth) return;
                            if (bview.valid && bview.contains(h)) return;
                            uint64_t rpos = real_off + pos;
                            uint32_t bid = static_cast<uint32_t>(std::min<uint64_t>(nb - 1, (rpos * nb) / bp_denom));
                            bmask[bid >> 6] |= (1ULL << (bid & 63));
                            uint32_t pq = static_cast<uint32_t>((virt_off + pos) >> POS_SHIFT);
                            uint64_t post = pack_posting(g, false, is_rev, pq, bid);
                            int sh = static_cast<int>(h >> 58);
                            loc[static_cast<size_t>(sh)].push_back({h, post});
                        });
                    // 1:1 matched reversed-non-complemented decoy syncmers.
                    extract_open_syncmers_reversed(rec.seq.data(), clen,
                        [&](uint32_t pos, bool is_rev, uint64_t h) {
                            if (h > sth) return;
                            if (bview.valid && bview.contains(h)) return;
                            uint64_t rpos = real_off + pos;
                            uint32_t bid = static_cast<uint32_t>(std::min<uint64_t>(nb - 1, (rpos * nb) / bp_denom));
                            uint32_t pq = static_cast<uint32_t>((virt_off + pos) >> POS_SHIFT);
                            uint64_t post = pack_posting(g, true, is_rev, pq, bid);
                            int sh = static_cast<int>(h >> 58);
                            loc[static_cast<size_t>(sh)].push_back({h, post});
                        });
                    // Periodically flush large local buffers to keep RSS tiny.
                    for (int s = 0; s < N_BUILD_SHARDS; ++s) {
                        if (loc[static_cast<size_t>(s)].size() >= 65536) {
                            if (!flush_shard(s)) {
                                std::lock_guard<std::mutex> lk(gerr_mtx);
                                gen_err_msg = "write error flushing shard";
                                __atomic_store_n(&gen_err, 1, __ATOMIC_RELAXED);
                            }
                        }
                    }
                }
                real_off += clen;
                virt_off += clen + CONTIG_GAP_BP;
            }
            if (!sr.ok()) {
                std::lock_guard<std::mutex> lk(gerr_mtx);
                gen_err_msg = err;
                __atomic_store_n(&gen_err, 1, __ATOMIC_RELAXED);
            }
            actual_bps[g] = real_off;
        }
        for (int s = 0; s < N_BUILD_SHARDS; ++s) {
            if (!flush_shard(s)) {
                std::lock_guard<std::mutex> lk(gerr_mtx);
                gen_err_msg = "write error flushing shard";
                __atomic_store_n(&gen_err, 1, __ATOMIC_RELAXED);
            }
        }
    }

    bool close_ok = true;
    for (int s = 0; s < N_BUILD_SHARDS; ++s) {
        if (std::fflush(shard_fps[static_cast<size_t>(s)]) != 0 || std::fclose(shard_fps[static_cast<size_t>(s)]) != 0) {
            close_ok = false;
        }
        shard_fps[static_cast<size_t>(s)] = nullptr;
    }
    shard_iobufs.clear();
    if (gen_err || !close_ok) {
        cleanup_tmps();
        std::cerr << "error building shards: " << (gen_err ? gen_err_msg : "I/O flush failed") << "\n";
        return lit::EXIT_INPUT_ERR;
    }

    uint64_t total_bp = 0;
    for (uint32_t g = 0; g < n_genomes; ++g) {
        if (actual_bps[g] > 0) genomes[g].genome_bp = actual_bps[g];
        genomes[g].n_bins_indexable = std::max<uint32_t>(1, popcount_words(idx_bins[g].data(), BIN_WORDS));
        total_bp += genomes[g].genome_bp;
    }
    std::vector<std::array<uint64_t, BIN_WORDS>>().swap(idx_bins);

    // 6. Build AMR index (in-memory, tiny ~11 Mb).
    std::vector<AmrDisk> amr_genes;
    std::vector<uint32_t> amr_prefix;
    std::vector<uint32_t> amr_key_suf;
    std::vector<uint64_t> amr_val;
    std::vector<uint64_t> amr_overflow;
    if (!cfg.amr_path.empty()) {
        lit::SeqReader sr;
        std::string err;
        if (!sr.open(cfg.amr_path, err)) {
            cleanup_tmps();
            std::cerr << "error: " << err << "\n";
            return lit::EXIT_INPUT_ERR;
        }
        struct RawAmr { std::string id; std::string sym; std::string seq; };
        std::vector<RawAmr> raw_amr;
        lit::SeqRecord rec;
        while (sr.next(rec, err)) {
            if (rec.seq.size() < static_cast<size_t>(K_MER)) continue;
            // gene_id = first whitespace token; gene_symbol = 5th '|'-delimited field (0-indexed 4).
            size_t ws = rec.name.find_first_of(" \t");
            std::string gid = (ws == std::string::npos) ? rec.name : rec.name.substr(0, ws);
            std::string sym = gid;
            int bar_cnt = 0;
            size_t f_start = 0;
            for (size_t i = 0; i <= gid.size(); ++i) {
                if (i == gid.size() || gid[i] == '|') {
                    if (bar_cnt == 4) {
                        std::string sub = gid.substr(f_start, i - f_start);
                        if (!sub.empty()) sym = sub;
                        break;
                    }
                    ++bar_cnt;
                    f_start = i + 1;
                }
            }
            raw_amr.push_back({std::move(gid), std::move(sym), std::move(rec.seq)});
        }
        if (!sr.ok()) {
            cleanup_tmps();
            std::cerr << "error reading AMR: " << err << "\n";
            return lit::EXIT_INPUT_ERR;
        }
        std::sort(raw_amr.begin(), raw_amr.end(), [](const RawAmr& a, const RawAmr& b) {
            return a.id < b.id;
        });
        amr_genes.resize(raw_amr.size());
        std::vector<std::pair<uint64_t, uint64_t>> amr_recs;
        amr_recs.reserve(raw_amr.size() * 256);

        for (uint32_t a = 0; a < raw_amr.size(); ++a) {
            const auto& ra = raw_amr[a];
            uint32_t nb = compute_n_amr_bins(ra.seq.size());
            amr_genes[a].gene_bp = ra.seq.size();
            amr_genes[a].n_bins_total = nb;
            auto [io, il] = spool.add(ra.id);
            auto [so, sl] = spool.add(ra.sym);
            amr_genes[a].id_str_off = io;
            amr_genes[a].id_str_len = il;
            amr_genes[a].sym_str_off = so;
            amr_genes[a].sym_str_len = sl;
            uint64_t bmask[4] = {0, 0, 0, 0};
            extract_open_syncmers(ra.seq.data(), ra.seq.size(),
                [&](uint32_t pos, bool is_rev, uint64_t h) {
                    if (bview.valid && bview.contains(h)) return;
                    uint32_t bid = static_cast<uint32_t>(std::min<uint64_t>(nb - 1, (static_cast<uint64_t>(pos) * nb) / ra.seq.size()));
                    bmask[bid >> 6] |= (1ULL << (bid & 63));
                    uint32_t pq = pos >> POS_SHIFT;
                    amr_recs.push_back({h >> AMR_KEY50_SHIFT, pack_posting(a, false, is_rev, pq, bid)});
                });
            extract_open_syncmers_reversed(ra.seq.data(), ra.seq.size(),
                [&](uint32_t pos, bool is_rev, uint64_t h) {
                    if (bview.valid && bview.contains(h)) return;
                    uint32_t bid = static_cast<uint32_t>(std::min<uint64_t>(nb - 1, (static_cast<uint64_t>(pos) * nb) / ra.seq.size()));
                    uint32_t pq = pos >> POS_SHIFT;
                    amr_recs.push_back({h >> AMR_KEY50_SHIFT, pack_posting(a, true, is_rev, pq, bid)});
                });
            amr_genes[a].n_bins_indexable = std::max<uint32_t>(1, popcount_words(bmask, 4));
        }
        std::vector<RawAmr>().swap(raw_amr);

        std::sort(amr_recs.begin(), amr_recs.end());
        amr_prefix.assign(AMR_PREFIX_SIZE + 1, 0);
        std::vector<uint64_t> tposts, dposts, kept;
        size_t i = 0, nr = amr_recs.size();
        while (i < nr) {
            uint64_t k50 = amr_recs[i].first;
            size_t j = i + 1;
            while (j < nr && amr_recs[j].first == k50) ++j;
            tposts.clear(); dposts.clear(); kept.clear();
            uint64_t prev_p = UINT64_MAX;
            for (size_t u = i; u < j; ++u) {
                uint64_t p = amr_recs[u].second;
                if (p == prev_p) continue;
                prev_p = p;
                if (post_is_decoy(p)) dposts.push_back(p);
                else tposts.push_back(p);
            }
            const auto& src = tposts.empty() ? dposts : tposts;
            uint32_t last_e = UINT32_MAX, ecnt = 0;
            for (uint64_t p : src) {
                uint32_t e = post_entity(p);
                if (e != last_e) { last_e = e; ecnt = 0; }
                if (ecnt < MAX_OCC_PER_AMR) {
                    kept.push_back(p);
                    ++ecnt;
                }
            }
            if (!kept.empty() && kept.size() <= MAX_AMR_POSTINGS) {
                uint32_t pre = static_cast<uint32_t>(k50 >> 32);
                uint32_t suf = static_cast<uint32_t>(k50 & 0xFFFFFFFFULL);
                amr_prefix[pre + 1] += 1;
                amr_key_suf.push_back(suf);
                if (kept.size() == 1) {
                    amr_val.push_back(kept[0]);
                } else {
                    uint64_t off = amr_overflow.size();
                    amr_val.push_back(pack_overflow(off, static_cast<uint32_t>(kept.size())));
                    amr_overflow.insert(amr_overflow.end(), kept.begin(), kept.end());
                }
            }
            i = j;
        }
        for (uint32_t p = 1; p <= AMR_PREFIX_SIZE; ++p) amr_prefix[p] += amr_prefix[p - 1];
    }

    // 7. Merge each shard sequentially into temp .ks / .vl / .ov streams.
    FILE* f_ks = std::fopen(ks_path.c_str(), "wb");
    FILE* f_vl = std::fopen(vl_path.c_str(), "wb");
    FILE* f_ov = std::fopen(ov_path.c_str(), "wb");
    if (!f_ks || !f_vl || !f_ov) {
        if (f_ks) std::fclose(f_ks);
        if (f_vl) std::fclose(f_vl);
        if (f_ov) std::fclose(f_ov);
        cleanup_tmps();
        std::cerr << "error: cannot create merged output streams\n";
        return lit::EXIT_INPUT_ERR;
    }
    std::vector<char> b_ks(1 << 22), b_vl(1 << 22), b_ov(1 << 22);
    std::setvbuf(f_ks, b_ks.data(), _IOFBF, b_ks.size());
    std::setvbuf(f_vl, b_vl.data(), _IOFBF, b_vl.size());
    std::setvbuf(f_ov, b_ov.data(), _IOFBF, b_ov.size());

    std::vector<uint32_t> prefix(PREFIX_SIZE + 1, 0);
    std::vector<std::vector<uint32_t>> g_sketches(n_genomes);
    uint64_t n_keys = 0;
    uint64_t n_overflow = 0;
    std::vector<ShardRec> sbuf;
    std::vector<uint64_t> tposts, dposts, kept;

    for (int s = 0; s < N_BUILD_SHARDS; ++s) {
        const std::string& sp = shard_paths[static_cast<size_t>(s)];
        struct stat st {};
        if (stat(sp.c_str(), &st) != 0) {
            std::fclose(f_ks); std::fclose(f_vl); std::fclose(f_ov);
            cleanup_tmps();
            return lit::EXIT_INPUT_ERR;
        }
        size_t nrec = static_cast<size_t>(st.st_size) / sizeof(ShardRec);
        sbuf.resize(nrec);
        if (nrec > 0) {
            FILE* fs = std::fopen(sp.c_str(), "rb");
            if (!fs || std::fread(sbuf.data(), sizeof(ShardRec), nrec, fs) != nrec) {
                if (fs) std::fclose(fs);
                std::fclose(f_ks); std::fclose(f_vl); std::fclose(f_ov);
                cleanup_tmps();
                return lit::EXIT_INPUT_ERR;
            }
            std::fclose(fs);
        }
        ::unlink(sp.c_str());

        std::sort(sbuf.begin(), sbuf.end(), [](const ShardRec& a, const ShardRec& b) {
            uint64_t ka = a.h >> KEY54_SHIFT;
            uint64_t kb = b.h >> KEY54_SHIFT;
            if (ka != kb) return ka < kb;
            // Sort by (is_decoy, entity_id, pos_q, is_rev) for deterministic per-genome cap.
            bool da = post_is_decoy(a.posting), db = post_is_decoy(b.posting);
            if (da != db) return da < db;
            uint32_t ea = post_entity(a.posting), eb = post_entity(b.posting);
            if (ea != eb) return ea < eb;
            return a.posting < b.posting;
        });

        size_t i = 0;
        while (i < nrec) {
            uint64_t k54 = sbuf[i].h >> KEY54_SHIFT;
            size_t j = i + 1;
            while (j < nrec && (sbuf[j].h >> KEY54_SHIFT) == k54) ++j;
            tposts.clear(); dposts.clear(); kept.clear();
            uint64_t prev_p = UINT64_MAX;
            for (size_t u = i; u < j; ++u) {
                uint64_t p = sbuf[u].posting;
                if (p == prev_p) continue;
                prev_p = p;
                if (post_is_decoy(p)) dposts.push_back(p);
                else tposts.push_back(p);
            }
            // Self-collision filter: drop decoy postings whenever any target owns this key.
            bool is_target_key = !tposts.empty();
            const auto& src = is_target_key ? tposts : dposts;
            uint32_t last_e = UINT32_MAX, ecnt = 0;
            for (uint64_t p : src) {
                uint32_t e = post_entity(p);
                if (e != last_e) { last_e = e; ecnt = 0; }
                if (ecnt < MAX_OCC_PER_GENOME) {
                    kept.push_back(p);
                    ++ecnt;
                }
            }
            if (kept.size() > MAX_TOTAL_POSTINGS) {
                // Multi-strain collapse: keep at most 1 deterministic representative posting
                // (smallest entity_id, earliest pos) per distinct species_idx. Record which
                // target species actually had >= 2 postings collapsed into one representative.
                std::vector<uint64_t> collapsed;
                collapsed.reserve(std::min<size_t>(kept.size(), MAX_SPECIES_PER_KEY + 1));
                std::vector<std::pair<uint32_t, uint32_t>> sp_cnt;
                for (uint64_t p : kept) {
                    uint32_t g = post_entity(p);
                    uint32_t sp_i = genomes[g].species_idx;
                    bool found = false;
                    for (auto& kv : sp_cnt) {
                        if (kv.first == sp_i) { kv.second += 1; found = true; break; }
                    }
                    if (!found) {
                        sp_cnt.emplace_back(sp_i, 1U);
                        collapsed.push_back(p);
                        if (sp_cnt.size() > MAX_SPECIES_PER_KEY) break;
                    }
                }
                if (sp_cnt.size() <= MAX_SPECIES_PER_KEY) {
                    if (is_target_key) {
                        for (const auto& kv : sp_cnt) {
                            if (kv.second >= 2U) sp_collapsed_keys[kv.first] += 1ULL;
                        }
                    }
                    kept.swap(collapsed);
                } else {
                    kept.clear();
                }
            }
            if (!kept.empty()) {
                uint32_t pre = static_cast<uint32_t>(k54 >> 32);
                uint32_t suf = static_cast<uint32_t>(k54 & 0xFFFFFFFFULL);
                prefix[pre + 1] += 1;
                uint64_t v = 0;
                if (kept.size() == 1) {
                    v = kept[0];
                } else {
                    v = pack_overflow(n_overflow, static_cast<uint32_t>(kept.size()));
                    if (!detail::write_all(f_ov, kept.data(), kept.size() * sizeof(uint64_t))) {
                        std::fclose(f_ks); std::fclose(f_vl); std::fclose(f_ov);
                        cleanup_tmps();
                        return lit::EXIT_INPUT_ERR;
                    }
                    n_overflow += kept.size();
                }
                if (!detail::write_all(f_ks, &suf, sizeof(suf)) || !detail::write_all(f_vl, &v, sizeof(v))) {
                    std::fclose(f_ks); std::fclose(f_vl); std::fclose(f_ov);
                    cleanup_tmps();
                    return lit::EXIT_INPUT_ERR;
                }
                ++n_keys;

                // Track per-genome key counts and containment sub-sketch hashes.
                uint32_t prev_g = UINT32_MAX;
                for (uint64_t p : kept) {
                    uint32_t g = post_entity(p);
                    if (g == prev_g) continue;
                    prev_g = g;
                    if (is_target_key) {
                        genomes[g].n_indexed_keys += 1;
                        if (k54 <= (genomes[g].ani_sketch_thresh >> KEY54_SHIFT) &&
                            g_sketches[g].size() < MAX_SKETCH_SIZE) {
                            g_sketches[g].push_back(suf);
                        }
                    } else {
                        genomes[g].n_decoy_keys += 1;
                    }
                }
            }
            i = j;
        }
        sbuf.clear();
    }
    std::vector<ShardRec>().swap(sbuf);
    if (std::fflush(f_ks) != 0 || std::fclose(f_ks) != 0 ||
        std::fflush(f_vl) != 0 || std::fclose(f_vl) != 0 ||
        std::fflush(f_ov) != 0 || std::fclose(f_ov) != 0) {
        cleanup_tmps();
        return lit::EXIT_INPUT_ERR;
    }
    for (uint32_t p = 1; p <= PREFIX_SIZE; ++p) prefix[p] += prefix[p - 1];

    // Flatten per-genome sorted sub-sketch hashes.
    std::vector<uint32_t> flat_sketches;
    for (uint32_t g = 0; g < n_genomes; ++g) {
        auto& v = g_sketches[g];
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        genomes[g].sketch_offset = static_cast<uint32_t>(flat_sketches.size());
        genomes[g].sketch_size = static_cast<uint32_t>(v.size());
        flat_sketches.insert(flat_sketches.end(), v.begin(), v.end());
        std::vector<uint32_t>().swap(v);
    }

    // 8. Compose inspectable JSON metadata header and compute aligned layout.
    std::string meta_json = "{\"format_version\":" + std::to_string(FORMAT_VERSION)
        + ",\"n_genomes\":" + std::to_string(n_genomes)
        + ",\"n_species\":" + std::to_string(species.size())
        + ",\"total_bp\":" + std::to_string(total_bp)
        + ",\"has_host\":" + std::string(!cfg.host_paths.empty() ? "true" : "false")
        + ",\"has_amr\":" + std::string(!amr_genes.empty() ? "true" : "false")
        + ",\"n_amr\":" + std::to_string(amr_genes.size())
        + ",\"k\":" + std::to_string(K_MER)
        + ",\"s\":" + std::to_string(S_MER)
        + ",\"t\":" + std::to_string(T_OFF)
        + ",\"n_keys\":" + std::to_string(n_keys)
        + ",\"n_overflow\":" + std::to_string(n_overflow)
        + ",\"host_fpr\":" + std::to_string(host_fpr)
        + "}\n";

    for (size_t si = 0; si < species.size(); ++si) {
        uint64_t rbp = species[si].rep_bp;
        uint64_t denom = (rbp < SMALL_GENOME_BP) ? static_cast<uint64_t>(W_SYN) : static_cast<uint64_t>(W_SYN) * 2ULL;
        uint64_t rep_keys = std::max<uint64_t>(1ULL, rbp / denom);
        if (sp_collapsed_keys[si] * 100ULL >= rep_keys) {
            species[si].flags |= SPECIES_FLAG_CORE_COLLAPSED;
        }
    }
    IndexHeaderDisk hdr{};
    hdr.format_version = FORMAT_VERSION;
    hdr.k_mer = K_MER;
    hdr.s_mer = S_MER;
    hdr.t_off = T_OFF;
    hdr.n_genomes = n_genomes;
    hdr.n_species = static_cast<uint32_t>(species.size());
    hdr.n_taxa = static_cast<uint32_t>(taxa.size());
    hdr.n_amr = static_cast<uint32_t>(amr_genes.size());
    hdr.has_host = !cfg.host_paths.empty() ? 1U : 0U;
    hdr.has_amr = !amr_genes.empty() ? 1U : 0U;
    hdr.total_bp = total_bp;
    hdr.total_decoy_bp = total_bp;
    hdr.host_n_blocks = bloom.n_blocks();
    hdr.host_fpr = host_fpr;
    hdr.str_pool_bytes = spool.data.size();
    hdr.total_sketch_hashes = flat_sketches.size();
    hdr.n_keys = n_keys;
    hdr.n_overflow = n_overflow;
    hdr.n_amr_keys = amr_key_suf.size();
    hdr.n_amr_overflow = amr_overflow.size();

    uint64_t cur = sizeof(IDX_MAGIC) + sizeof(uint64_t) + meta_json.size();
    cur = align_up(cur, 8ULL);
    uint64_t hdr_off = cur;
    cur += sizeof(IndexHeaderDisk);

    auto place = [&](uint64_t bytes, uint64_t align) -> uint64_t {
        cur = align_up(cur, align);
        uint64_t off = cur;
        cur += bytes;
        return off;
    };
    hdr.off_genomes = place(genomes.size() * sizeof(GenomeDisk), 8);
    hdr.off_species = place(species.size() * sizeof(SpeciesDisk), 8);
    hdr.off_taxa = place(taxa.size() * sizeof(TaxonDisk), 8);
    hdr.off_amr = place(amr_genes.size() * sizeof(AmrDisk), 8);
    hdr.off_str_pool = place(spool.data.size(), 8);
    hdr.off_sketch_hashes = place(flat_sketches.size() * sizeof(uint32_t), 8);
    hdr.off_host_bloom = place(bloom.byte_size(), 64);
    hdr.off_prefix = place(prefix.size() * sizeof(uint32_t), 8);
    hdr.off_key_suf = place(n_keys * sizeof(uint32_t), 8);
    hdr.off_val = place(n_keys * sizeof(uint64_t), 8);
    hdr.off_overflow = place(n_overflow * sizeof(uint64_t), 8);
    if (hdr.has_amr) {
        hdr.off_amr_prefix = place(amr_prefix.size() * sizeof(uint32_t), 8);
        hdr.off_amr_key_suf = place(amr_key_suf.size() * sizeof(uint32_t), 8);
        hdr.off_amr_val = place(amr_val.size() * sizeof(uint64_t), 8);
        hdr.off_amr_overflow = place(amr_overflow.size() * sizeof(uint64_t), 8);
    }
    cur = align_up(cur, 8ULL);
    uint64_t end_off = cur;
    cur += sizeof(IDX_END_MAGIC);
    hdr.total_file_bytes = cur;
    hdr.body_checksum = 0;
    hdr.header_checksum = 0;

    // 9. Write final single-file index atomically.
    if (lit::is_symlink_path(out_tmp)) { cleanup_tmps(); return lit::EXIT_SAFETY_ERR; }
    FILE* fout = std::fopen(out_tmp.c_str(), "wb");
    if (!fout) {
        cleanup_tmps();
        std::cerr << "error: cannot create final index file\n";
        return lit::EXIT_INPUT_ERR;
    }
    std::vector<char> outbuf(1 << 22);
    std::setvbuf(fout, outbuf.data(), _IOFBF, outbuf.size());
    uint64_t wpos = 0;
    auto pad_to = [&](uint64_t target) -> bool {
        if (target < wpos) return false;
        if (target == wpos) return true;
        bool ok = detail::write_zeros(fout, static_cast<size_t>(target - wpos));
        wpos = target;
        return ok;
    };
    auto emit = [&](const void* data, size_t n) -> bool {
        if (!detail::write_all(fout, data, n)) return false;
        wpos += n;
        return true;
    };

    uint64_t mlen = meta_json.size();
    bool ok = emit(IDX_MAGIC, sizeof(IDX_MAGIC))
           && emit(&mlen, sizeof(mlen))
           && emit(meta_json.data(), meta_json.size())
           && pad_to(hdr_off) && emit(&hdr, sizeof(hdr))
           && pad_to(hdr.off_genomes) && emit(genomes.data(), genomes.size() * sizeof(GenomeDisk))
           && pad_to(hdr.off_species) && emit(species.data(), species.size() * sizeof(SpeciesDisk))
           && pad_to(hdr.off_taxa) && emit(taxa.data(), taxa.size() * sizeof(TaxonDisk))
           && pad_to(hdr.off_amr) && emit(amr_genes.data(), amr_genes.size() * sizeof(AmrDisk))
           && pad_to(hdr.off_str_pool) && emit(spool.data.data(), spool.data.size())
           && pad_to(hdr.off_sketch_hashes) && emit(flat_sketches.data(), flat_sketches.size() * sizeof(uint32_t))
           && pad_to(hdr.off_host_bloom) && emit(bloom.data(), bloom.byte_size());
    bloom.clear(); // free 512 MB before streaming postings
    ok = ok && pad_to(hdr.off_prefix) && emit(prefix.data(), prefix.size() * sizeof(uint32_t))
            && pad_to(hdr.off_key_suf) && detail::copy_file_to(fout, ks_path, n_keys * sizeof(uint32_t));
    wpos = hdr.off_key_suf + n_keys * sizeof(uint32_t);
    ok = ok && pad_to(hdr.off_val) && detail::copy_file_to(fout, vl_path, n_keys * sizeof(uint64_t));
    wpos = hdr.off_val + n_keys * sizeof(uint64_t);
    ok = ok && pad_to(hdr.off_overflow) && detail::copy_file_to(fout, ov_path, n_overflow * sizeof(uint64_t));
    wpos = hdr.off_overflow + n_overflow * sizeof(uint64_t);
    if (hdr.has_amr) {
        ok = ok && pad_to(hdr.off_amr_prefix) && emit(amr_prefix.data(), amr_prefix.size() * sizeof(uint32_t))
                && pad_to(hdr.off_amr_key_suf) && emit(amr_key_suf.data(), amr_key_suf.size() * sizeof(uint32_t))
                && pad_to(hdr.off_amr_val) && emit(amr_val.data(), amr_val.size() * sizeof(uint64_t))
                && pad_to(hdr.off_amr_overflow) && emit(amr_overflow.data(), amr_overflow.size() * sizeof(uint64_t));
    }
    ok = ok && pad_to(end_off) && emit(IDX_END_MAGIC, sizeof(IDX_END_MAGIC));
    ok = ok && (std::fflush(fout) == 0);
    if (std::fclose(fout) != 0) ok = false;

    ::unlink(ks_path.c_str());
    ::unlink(vl_path.c_str());
    ::unlink(ov_path.c_str());
    if (ok && wpos == hdr.total_file_bytes) {
        // Compute full-body checksum and patch header (plus header_checksum) before fsync & atomic rename.
        int rfd = ::open(out_tmp.c_str(), O_RDWR);
        if (rfd < 0) {
            ok = false;
        } else {
            const uint64_t body_start = hdr_off + sizeof(IndexHeaderDisk);
            const uint64_t body_len = end_off - body_start;
            uint64_t bchk = 0;
            if (!fast_body_checksum_fd(rfd, body_start, body_len, bchk)) {
                ok = false;
            } else {
                hdr.body_checksum = bchk;
                hdr.header_checksum = 0;
                hdr.header_checksum = fnv1a_64(&hdr, sizeof(hdr));
                const uint8_t* hp = reinterpret_cast<const uint8_t*>(&hdr);
                size_t wrote = 0;
                while (wrote < sizeof(hdr)) {
                    ssize_t w = ::pwrite(rfd, hp + wrote, sizeof(hdr) - wrote, static_cast<off_t>(hdr_off + wrote));
                    if (w <= 0) {
                        if (w < 0 && errno == EINTR) continue;
                        ok = false;
                        break;
                    }
                    wrote += static_cast<size_t>(w);
                }
            }
            if (::fsync(rfd) != 0) ok = false;
            if (::close(rfd) != 0) ok = false;
        }
    }
    if (!ok || wpos != hdr.total_file_bytes) {
        ::unlink(out_tmp.c_str());
        std::cerr << "error: failed writing index file\n";
        return lit::EXIT_INPUT_ERR;
    }
    if (lit::is_symlink_path(cfg.out_path)) {
        ::unlink(out_tmp.c_str());
        return lit::EXIT_SAFETY_ERR;
    }
    if (std::rename(out_tmp.c_str(), cfg.out_path.c_str()) != 0) {
        ::unlink(out_tmp.c_str());
        std::cerr << "error: atomic rename failed for index: " << cfg.out_path << "\n";
        return lit::EXIT_INPUT_ERR;
    }
    return lit::EXIT_OK;
}

} // namespace litd
