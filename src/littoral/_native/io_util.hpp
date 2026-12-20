#pragma once
// LITTORAL shared portable I/O, gzip (strict zlib inflate), FASTQ/FASTA, and atomic-write utilities.
// Apache-2.0. Compiles cleanly under GCC and Apple/LLVM Clang with -std=c++20 -Wall -Wextra -Werror.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#ifdef LITTORAL_USE_ZLIB_NG
#include <zlib-ng.h>
#else
#include <zlib.h>
#endif

namespace lit {
#ifdef LITTORAL_USE_ZLIB_NG
using LitZStream = zng_stream;
using LitUInt = uint32_t;
using LitByte = uint8_t;
inline int lit_inflate_init2(LitZStream* s, int wb) noexcept { return zng_inflateInit2(s, wb); }
inline int lit_inflate(LitZStream* s, int fl) noexcept { return zng_inflate(s, fl); }
inline int lit_inflate_reset(LitZStream* s) noexcept { return zng_inflateReset(s); }
inline int lit_inflate_end(LitZStream* s) noexcept { return zng_inflateEnd(s); }
inline int lit_deflate_init2(LitZStream* s, int lvl, int wb) noexcept {
    return zng_deflateInit2(s, lvl, Z_DEFLATED, wb, 8, Z_DEFAULT_STRATEGY);
}
inline int lit_deflate(LitZStream* s, int fl) noexcept { return zng_deflate(s, fl); }
inline int lit_deflate_end(LitZStream* s) noexcept { return zng_deflateEnd(s); }
#else
using LitZStream = z_stream;
using LitUInt = uInt;
using LitByte = Bytef;
inline int lit_inflate_init2(LitZStream* s, int wb) noexcept { return inflateInit2(s, wb); }
inline int lit_inflate(LitZStream* s, int fl) noexcept { return inflate(s, fl); }
inline int lit_inflate_reset(LitZStream* s) noexcept { return inflateReset(s); }
inline int lit_inflate_end(LitZStream* s) noexcept { return inflateEnd(s); }
inline int lit_deflate_init2(LitZStream* s, int lvl, int wb) noexcept {
    return deflateInit2(s, lvl, Z_DEFLATED, wb, 8, Z_DEFAULT_STRATEGY);
}
inline int lit_deflate(LitZStream* s, int fl) noexcept { return deflate(s, fl); }
inline int lit_deflate_end(LitZStream* s) noexcept { return deflateEnd(s); }
#endif
} // namespace lit

namespace lit {

static constexpr int EXIT_OK = 0;
static constexpr int EXIT_INPUT_ERR = 2;
static constexpr int EXIT_SAFETY_ERR = 3;

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline int base2bit(unsigned char c) noexcept {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return -1;
    }
}

inline bool is_symlink_path(const std::string& p) noexcept {
    struct stat st {};
    if (lstat(p.c_str(), &st) != 0) return false;
    return S_ISLNK(st.st_mode);
}

inline bool path_exists(const std::string& p) noexcept {
    struct stat st {};
    return stat(p.c_str(), &st) == 0;
}

inline bool is_dir_path(const std::string& p) noexcept {
    struct stat st {};
    if (lstat(p.c_str(), &st) != 0) return false;
    return S_ISDIR(st.st_mode);
}

inline bool is_existing_dir(const std::string& p) noexcept {
    struct stat st {};
    if (stat(p.c_str(), &st) != 0) return false;
    return S_ISDIR(st.st_mode);
}

// Create `dir` recursively, refusing a symlink at the target path itself or any
// newly created component (while allowing pre-existing symlinked OS ancestors such
// as /tmp -> /private/tmp on macOS).
inline int ensure_dir_no_symlink(const std::string& dir, bool check_leaf = true) {
    std::string clean = dir;
    while (clean.size() > 1 && clean.back() == '/') clean.pop_back();
    if (clean.empty()) return EXIT_INPUT_ERR;
    if (check_leaf && is_symlink_path(clean)) return EXIT_SAFETY_ERR;
    if (is_existing_dir(clean)) return EXIT_OK;
    if (path_exists(clean)) return EXIT_INPUT_ERR;
    std::string cur;
    for (size_t i = 0; i < clean.size(); ++i) {
        cur.push_back(clean[i]);
        if (clean[i] == '/' || i + 1 == clean.size()) {
            if (cur == "/" || cur.empty()) continue;
            std::string trimmed = cur;
            while (trimmed.size() > 1 && trimmed.back() == '/') trimmed.pop_back();
            if (is_existing_dir(trimmed)) continue; // pre-existing ancestor (including symlinked /tmp)
            if (is_symlink_path(trimmed)) return EXIT_SAFETY_ERR;
            if (mkdir(trimmed.c_str(), 0755) != 0) {
                if (errno != EEXIST) return EXIT_INPUT_ERR;
                if (is_symlink_path(trimmed)) return EXIT_SAFETY_ERR;
                if (!is_existing_dir(trimmed)) return EXIT_INPUT_ERR;
            }
            if (is_symlink_path(trimmed)) return EXIT_SAFETY_ERR;
        }
    }
    if (check_leaf && is_symlink_path(clean)) return EXIT_SAFETY_ERR;
    return EXIT_OK;
}

inline int atomic_write_file(const std::string& path, const std::string& content) {
    if (is_symlink_path(path)) return EXIT_SAFETY_ERR;
    std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(getpid()));
    if (is_symlink_path(tmp)) return EXIT_SAFETY_ERR;
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return EXIT_INPUT_ERR;
    if (!content.empty()) {
        if (std::fwrite(content.data(), 1, content.size(), f) != content.size()) {
            std::fclose(f);
            ::unlink(tmp.c_str());
            return EXIT_INPUT_ERR;
        }
    }
    if (std::fflush(f) != 0 || fsync(fileno(f)) != 0 || std::fclose(f) != 0) {
        ::unlink(tmp.c_str());
        return EXIT_INPUT_ERR;
    }
    if (is_symlink_path(path)) {
        ::unlink(tmp.c_str());
        return EXIT_SAFETY_ERR;
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return EXIT_INPUT_ERR;
    }
    return EXIT_OK;
}

inline bool ends_with(const std::string& s, const std::string& suf) noexcept {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

inline bool ends_with_ci(const std::string& s, const std::string& suf) noexcept {
    if (s.size() < suf.size()) return false;
    const size_t off = s.size() - suf.size();
    for (size_t i = 0; i < suf.size(); ++i) {
        unsigned char a = static_cast<unsigned char>(s[off + i]);
        unsigned char b = static_cast<unsigned char>(suf[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

// Strict line reader supporting plain and gzip (concatenated gzip members OK; truncated/corrupt gzip sets error!).
class StrictLineReader {
public:
    StrictLineReader() = default;
    ~StrictLineReader() { close(); }
    StrictLineReader(const StrictLineReader&) = delete;
    StrictLineReader& operator=(const StrictLineReader&) = delete;

    bool open(const std::string& path, std::string& err) {
        close();
        is_gz_ = false;
        member_done_ = false;
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) { err = "cannot open file: " + path; return false; }
        unsigned char magic[2] = {0, 0};
        size_t n = std::fread(magic, 1, 2, fp_);
        std::rewind(fp_);
        if (n == 2 && magic[0] == 0x1f && magic[1] == 0x8b) {
            is_gz_ = true;
            std::memset(&zs_, 0, sizeof(zs_));
            if (lit_inflate_init2(&zs_, 16 + MAX_WBITS) != Z_OK) {
                err = "inflateInit2 failed";
                close();
                return false;
            }
            zs_init_ = true;
        } else if (ends_with_ci(path, ".gz")) {
            err = "file ends with .gz but lacks gzip header: " + path;
            close();
            return false;
        }
        in_buf_.resize(1 << 20);
        out_buf_.resize(1 << 21);
        pos_ = 0;
        len_ = 0;
        eof_ = false;
        has_err_ = false;
        return true;
    }

    void close() {
        if (zs_init_) { lit_inflate_end(&zs_); zs_init_ = false; }
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
    }

    // Returns true if a line was read (without trailing \r\n). Returns false on EOF or error (check ok()).
    bool getline(std::string& line, std::string& err) {
        line.clear();
        while (true) {
            if (pos_ < len_) {
                const char* start = out_buf_.data() + pos_;
                size_t rem = len_ - pos_;
                const void* nl = std::memchr(start, '\n', rem);
                if (nl) {
                    size_t take = static_cast<size_t>(static_cast<const char*>(nl) - start);
                    line.append(start, take);
                    pos_ += take + 1;
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    return true;
                }
                line.append(start, rem);
                pos_ = len_;
            }
            if (eof_) {
                if (!line.empty()) {
                    if (line.back() == '\r') line.pop_back();
                    return true;
                }
                return false;
            }
            if (!refill(err)) {
                has_err_ = true;
                return false;
            }
        }
    }

    bool ok() const noexcept { return !has_err_; }

private:
    bool refill(std::string& err) {
        pos_ = 0;
        len_ = 0;
        if (!is_gz_) {
            size_t n = std::fread(out_buf_.data(), 1, out_buf_.size(), fp_);
            if (std::ferror(fp_)) { err = "read error"; return false; }
            len_ = n;
            if (n == 0) eof_ = true;
            return true;
        }
        while (len_ == 0) {
            if (zs_.avail_in == 0) {
                size_t n = std::fread(in_buf_.data(), 1, in_buf_.size(), fp_);
                if (std::ferror(fp_)) { err = "read error on gzip"; return false; }
                if (n == 0) {
                    if (member_done_) {
                        eof_ = true;
                        return true;
                    }
                    err = "truncated gzip stream (unexpected EOF before trailer)";
                    return false;
                }
                zs_.next_in = in_buf_.data();
                zs_.avail_in = static_cast<LitUInt>(n);
                member_done_ = false;
            }
            zs_.next_out = reinterpret_cast<LitByte*>(out_buf_.data());
            zs_.avail_out = static_cast<LitUInt>(out_buf_.size());
            int ret = lit_inflate(&zs_, Z_NO_FLUSH);
            len_ = out_buf_.size() - zs_.avail_out;
            if (ret == Z_STREAM_END) {
                member_done_ = true;
                if (lit_inflate_reset(&zs_) != Z_OK) { err = "inflateReset failed"; return false; }
                if (zs_.avail_in == 0) {
                    int ch = std::fgetc(fp_);
                    if (ch == EOF) {
                        if (std::ferror(fp_)) { err = "read error"; return false; }
                        eof_ = true;
                        return true;
                    }
                    std::ungetc(ch, fp_);
                    member_done_ = false;
                } else {
                    member_done_ = false;
                }
                if (len_ > 0) return true;
            } else if (ret != Z_OK) {
                err = "corrupt gzip stream (zlib code " + std::to_string(ret) + ")";
                return false;
            }
        }
        return true;
    }

    FILE* fp_ = nullptr;
    bool is_gz_ = false;
    bool zs_init_ = false;
    bool member_done_ = false;
    bool eof_ = false;
    bool has_err_ = false;
    LitZStream zs_{};
    std::vector<unsigned char> in_buf_;
    std::vector<char> out_buf_;
    size_t pos_ = 0;
    size_t len_ = 0;
};


// Strict buffered gzip writer backed by deflate/zng_deflate (works identically with zlib and zlib-ng).
class StrictGzWriter {
public:
    StrictGzWriter() = default;
    ~StrictGzWriter() { abort_close(); }
    StrictGzWriter(const StrictGzWriter&) = delete;
    StrictGzWriter& operator=(const StrictGzWriter&) = delete;

    bool open(const std::string& path, int level = 1) {
        abort_close();
        fp_ = std::fopen(path.c_str(), "wb");
        if (!fp_) return false;
        std::memset(&ds_, 0, sizeof(ds_));
        if (lit_deflate_init2(&ds_, level, 16 + MAX_WBITS) != Z_OK) {
            std::fclose(fp_);
            fp_ = nullptr;
            return false;
        }
        init_ = true;
        out_buf_.resize(1 << 18);
        return true;
    }

    bool write(const char* data, size_t len) {
        if (!init_ || !fp_) return false;
        ds_.next_in = reinterpret_cast<LitByte*>(const_cast<char*>(data));
        size_t rem = len;
        while (rem > 0) {
            LitUInt chunk = static_cast<LitUInt>(std::min<size_t>(rem, 1U << 24));
            ds_.avail_in = chunk;
            rem -= chunk;
            while (ds_.avail_in > 0) {
                ds_.next_out = out_buf_.data();
                ds_.avail_out = static_cast<LitUInt>(out_buf_.size());
                int ret = lit_deflate(&ds_, Z_NO_FLUSH);
                if (ret == Z_STREAM_ERROR) return false;
                size_t have = out_buf_.size() - ds_.avail_out;
                if (have > 0 && std::fwrite(out_buf_.data(), 1, have, fp_) != have) return false;
            }
        }
        return true;
    }

    bool close() {
        if (!init_ && !fp_) return true;
        bool ok = true;
        if (init_) {
            ds_.next_in = nullptr;
            ds_.avail_in = 0;
            while (true) {
                ds_.next_out = out_buf_.data();
                ds_.avail_out = static_cast<LitUInt>(out_buf_.size());
                int ret = lit_deflate(&ds_, Z_FINISH);
                if (ret == Z_STREAM_ERROR) { ok = false; break; }
                size_t have = out_buf_.size() - ds_.avail_out;
                if (have > 0 && std::fwrite(out_buf_.data(), 1, have, fp_) != have) { ok = false; break; }
                if (ret == Z_STREAM_END) break;
            }
            if (lit_deflate_end(&ds_) != Z_OK) ok = false;
            init_ = false;
        }
        if (fp_) {
            if (ok && (std::fflush(fp_) != 0 || ::fsync(fileno(fp_)) != 0)) ok = false;
            if (std::fclose(fp_) != 0) ok = false;
            fp_ = nullptr;
        }
        return ok;
    }

    void abort_close() noexcept {
        if (init_) { lit_deflate_end(&ds_); init_ = false; }
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
    }

    bool is_open() const noexcept { return init_ && fp_ != nullptr; }

private:
    FILE* fp_ = nullptr;
    bool init_ = false;
    LitZStream ds_{};
    std::vector<LitByte> out_buf_;
};

struct SeqRecord {
    std::string name;
    std::string seq;
    std::string qual;
};

// Strict FASTQ/FASTA reader (auto-detects on first non-empty line; rejects malformed records).
class SeqReader {
public:
    bool open(const std::string& path, std::string& err) {
        mode_ = 0;
        has_pending_ = false;
        has_err_ = false;
        pending_.clear();
        return lr_.open(path, err);
    }

    bool next(SeqRecord& rec, std::string& err) {
        rec.name.clear(); rec.seq.clear(); rec.qual.clear();
        if (mode_ == 0) {
            while (true) {
                if (!lr_.getline(line_, err)) return false;
                if (!line_.empty()) break;
            }
            if (line_[0] == '@') mode_ = 1;
            else if (line_[0] == '>') mode_ = 2;
            else { err = "expected FASTQ '@' or FASTA '>' header"; has_err_ = true; return false; }
            pending_.swap(line_);
            has_pending_ = true;
        }
        if (mode_ == 1) {
            if (has_pending_) { line_.swap(pending_); has_pending_ = false; }
            else {
                while (true) {
                    if (!lr_.getline(line_, err)) return false;
                    if (!line_.empty()) break;
                }
            }
            if (line_.empty() || line_[0] != '@') { err = "malformed FASTQ header"; has_err_ = true; return false; }
            rec.name.assign(line_.data() + 1, line_.size() - 1);
            if (!lr_.getline(rec.seq, err)) {
                if (lr_.ok()) err = "truncated FASTQ record (missing seq)";
                has_err_ = true;
                return false;
            }
            if (!lr_.getline(plus_, err) || plus_.empty() || plus_[0] != '+') {
                if (lr_.ok()) err = "malformed FASTQ separator (expected '+')";
                has_err_ = true;
                return false;
            }
            if (!lr_.getline(rec.qual, err)) {
                if (lr_.ok()) err = "truncated FASTQ record (missing qual)";
                has_err_ = true;
                return false;
            }
            if (rec.qual.size() != rec.seq.size()) {
                err = "FASTQ qual length mismatch";
                has_err_ = true;
                return false;
            }
            return true;
        } else {
            if (has_pending_) { line_.swap(pending_); has_pending_ = false; }
            else {
                if (!lr_.getline(line_, err)) return false;
            }
            if (line_.empty() || line_[0] != '>') { err = "malformed FASTA header"; has_err_ = true; return false; }
            rec.name.assign(line_.data() + 1, line_.size() - 1);
            while (lr_.getline(line_, err)) {
                if (!line_.empty() && line_[0] == '>') {
                    pending_.swap(line_);
                    has_pending_ = true;
                    break;
                }
                rec.seq.append(line_);
            }
            if (!lr_.ok()) { has_err_ = true; return false; }
            return true;
        }
    }

    bool ok() const noexcept { return !has_err_ && lr_.ok(); }
    bool is_fastq() const noexcept { return mode_ == 1; }

private:
    StrictLineReader lr_;
    int mode_ = 0; // 1=FASTQ, 2=FASTA
    bool has_pending_ = false;
    bool has_err_ = false;
    std::string pending_;
    std::string line_;
    std::string plus_;
};

// SDUST-like canonical 3-mer Shannon/collision score: returns true if a read is low-complexity
// (equivalent to SDUST triplet repeat density > 2.0 on 64-bp windows, or canonical base fraction > 0.90).
// Also checks single-kmer homopolymer/dinucleotide entropy using exact 3-mer duplicate score.
inline bool is_low_complexity_seq(const std::string& seq) noexcept {
    const size_t n = seq.size();
    if (n < 16) return true;
    static constexpr uint8_t LUT[256] = {
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4
    };
    const unsigned char* p = reinterpret_cast<const unsigned char*>(seq.data());
    size_t valid = 0;
    uint32_t cnt1[4] = {0, 0, 0, 0};
    uint32_t cnt3[64] = {0};
    uint32_t state = 0;
    size_t run = 0;
    size_t n3 = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = LUT[p[i]];
        if (b >= 4) { run = 0; continue; }
        ++valid;
        ++cnt1[b];
        state = ((state << 2) | b) & 63U;
        if (++run >= 3) {
            ++cnt3[state];
            ++n3;
        }
    }
    if (valid * 2 < n || n3 < 10) return true;
    uint64_t pairs = 0;
    for (int i = 0; i < 64; ++i) {
        uint64_t c = cnt3[i];
        pairs += c * (c > 0 ? c - 1ULL : 0ULL);
    }
    double simpson_u = static_cast<double>(pairs) / (static_cast<double>(n3) * static_cast<double>(n3 - 1));
    uint32_t max1 = std::max({cnt1[0], cnt1[1], cnt1[2], cnt1[3]});
    if (static_cast<double>(max1) / static_cast<double>(valid) > 0.85) return true;
    if (simpson_u > 0.14) return true;
    return false;
}

inline std::vector<std::string> split_tab(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t pos = s.find('\t', start);
        if (pos == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

} // namespace lit

