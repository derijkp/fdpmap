// fdpmap - exhaustive (full dynamic programming) local aligner for DNA.
//
// No seeds, no k-mers, no heuristics. Every query is compared against every
// reference position on both strands with Smith-Waterman (affine gaps).
//
// Pass 1 (fast, lossless filter): striped SIMD Smith-Waterman (Farrar), 8-bit
//   saturating, over the FULL query x reference matrix. It records every
//   reference block in which some cell reaches the score threshold (or
//   saturates). Saturated blocks are expanded on both sides, so the filter is
//   provably lossless: every local alignment with score >= T lies completely
//   inside a reported region.
// Pass 2 (exact): for each region, full int32 Smith-Waterman matrix with the
//   Waterman-Eggert procedure: report best alignment, forbid its cells,
//   recompute only the affected cells, repeat while best >= T. This yields all
//   non-intersecting local alignments with score >= T (multiple hits per query
//   and per reference locus), with traceback (CIGAR).
//
// Build: g++ -O3 -march=native -std=c++17 -pthread fdpmap.cpp -o fdpmap -lz

#include <immintrin.h>
#include <zlib.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <getopt.h>

#ifndef __AVX2__
#error "fdpmap needs AVX2: compile with -march=native (or -mavx2)"
#endif

static const char *VERSION = "0.1";

// ---------------------------------------------------------------- options
struct Opt {
    int a = 2, b = 3, o = 5, e = 2, n_pen = 1;   // match, mismatch, gap open, gap extend, N penalty
    int T = 40;                                   // minimum alignment score
    int threads = 1;
    int max_hits = 0;                             // per query, 0 = unlimited
    bool paf = false, eqx = false, no_filter = false, fwd_only = false, rev_only = false;
    double mem_gb = 2.0;                          // budget for pass-2 matrices (all threads)
    int64_t batch_bases = 20000000;
    double mask_level = 0.5;
} opt;

// ---------------------------------------------------------------- sequences
static uint8_t nt4[256];
static void init_nt4() {
    memset(nt4, 4, 256);
    nt4['A'] = nt4['a'] = 0; nt4['C'] = nt4['c'] = 1;
    nt4['G'] = nt4['g'] = 2; nt4['T'] = nt4['t'] = 3; nt4['U'] = nt4['u'] = 3;
}

struct Seq { std::string name, seq, qual; };

class Reader {
    gzFile fp; char buf[1 << 16]; int len = 0, pos = 0; bool eof = false;
    int peekc = -2;
    int getc_() {
        if (pos >= len) { if (eof) return -1; len = gzread(fp, buf, sizeof buf); pos = 0; if (len <= 0) { eof = true; return -1; } }
        return (unsigned char)buf[pos++];
    }
    bool getline(std::string &s) {
        s.clear(); int c;
        if (peekc != -2) { c = peekc; peekc = -2; if (c == -1) return false; if (c == '\n') return true; s.push_back((char)c); }
        while ((c = getc_()) != -1 && c != '\n') s.push_back((char)c);
        if (!s.empty() && s.back() == '\r') s.pop_back();
        return !(c == -1 && s.empty());
    }
    std::string pending; bool has_pending = false;
public:
    explicit Reader(const char *fn) {
        fp = strcmp(fn, "-") ? gzopen(fn, "r") : gzdopen(0, "r");
        if (!fp) { fprintf(stderr, "[fdpmap] cannot open %s\n", fn); exit(1); }
    }
    ~Reader() { gzclose(fp); }
    bool next(Seq &r) {
        std::string line;
        if (has_pending) { line = pending; has_pending = false; }
        else { do { if (!getline(line)) return false; } while (line.empty()); }
        if (line[0] != '>' && line[0] != '@') { fprintf(stderr, "[fdpmap] bad FASTA/FASTQ record\n"); exit(1); }
        bool fq = line[0] == '@';
        size_t sp = line.find_first_of(" \t");
        r.name = line.substr(1, sp == std::string::npos ? std::string::npos : sp - 1);
        r.seq.clear(); r.qual.clear();
        while (getline(line)) {
            if (line.empty()) continue;
            if (!fq && line[0] == '>') { pending = line; has_pending = true; break; }
            if (fq && line[0] == '+') {
                while (r.qual.size() < r.seq.size() && getline(line)) r.qual += line;
                break;
            }
            r.seq += line;
        }
        return true;
    }
};

static inline int sc(int q, int r) {
    if (q > 3 || r > 3) return -opt.n_pen;
    return q == r ? opt.a : -opt.b;
}

static std::string revcomp(const std::string &s) {
    std::string r(s.rbegin(), s.rend());
    for (auto &c : r) {
        switch (c) {
            case 'A': c = 'T'; break; case 'T': c = 'A'; break; case 'C': c = 'G'; break; case 'G': c = 'C'; break;
            case 'a': c = 't'; break; case 't': c = 'a'; break; case 'c': c = 'g'; break; case 'g': c = 'c'; break;
            case 'U': c = 'A'; break; case 'u': c = 'a'; break; default: c = 'N';
        }
    }
    return r;
}

// ---------------------------------------------------------------- pass 1: striped 8-bit SIMD SW filter
static const int BLK = 128;   // reference block size of the filter

struct Profile {
    int segLen = 0; int bias = 0; __m256i *v = nullptr;
    Profile() = default;
    Profile(const Profile &) = delete;
    Profile(Profile &&o) noexcept : segLen(o.segLen), bias(o.bias), v(o.v) { o.v = nullptr; }
    void build(const uint8_t *q, int m) {
        segLen = (m + 31) / 32;
        bias = std::max(opt.b, opt.n_pen);
        v = (__m256i *)aligned_alloc(32, sizeof(__m256i) * 5 * segLen);
        uint8_t *p = (uint8_t *)v;
        for (int c = 0; c < 5; c++)
            for (int s = 0; s < segLen; s++)
                for (int l = 0; l < 32; l++) {
                    int pos = l * segLen + s;
                    int val = pos < m ? sc(q[pos], c) + bias : 0;
                    *p++ = (uint8_t)val;
                }
    }
    ~Profile() { free(v); }
};

static inline __m256i shl1(__m256i x) {   // shift whole 256-bit register left by one byte (lane k -> k+1)
    return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, x, 0x08), 15);
}
static inline int hmax8(__m256i x) {
    __m128i y = _mm_max_epu8(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    y = _mm_max_epu8(y, _mm_srli_si128(y, 8));
    y = _mm_max_epu8(y, _mm_srli_si128(y, 4));
    y = _mm_max_epu8(y, _mm_srli_si128(y, 2));
    y = _mm_max_epu8(y, _mm_srli_si128(y, 1));
    return _mm_extract_epi8(y, 0);
}

struct Flag { int64_t blk; bool sat; };

// compute columns [cbeg, oend), record blocks in [obeg, oend) (obeg is a multiple of BLK)
static void pass1(const Profile &P, const uint8_t *ref, int64_t cbeg, int64_t obeg, int64_t oend,
                  int Tf, int Csat, std::vector<Flag> &out, std::vector<__m256i> &work) {
    const int S = P.segLen;
    work.assign((size_t)3 * S, _mm256_setzero_si256());
    __m256i *pvHS = work.data(), *pvHL = pvHS + S, *pvE = pvHL + S;
    const __m256i vGapO = _mm256_set1_epi8((char)std::min(255, opt.o + opt.e));
    const __m256i vGapE = _mm256_set1_epi8((char)std::min(255, opt.e));
    const __m256i vBias = _mm256_set1_epi8((char)P.bias);
    const __m256i vZero = _mm256_setzero_si256();
    __m256i vBlk = vZero;
    for (int64_t j = cbeg; j < oend; j++) {
        const __m256i *vP = P.v + (size_t)ref[j] * S;
        __m256i vF = vZero, vMax = vZero;
        __m256i vH = shl1(_mm256_load_si256(pvHS + S - 1));
        std::swap(pvHS, pvHL);
        for (int i = 0; i < S; i++) {
            vH = _mm256_subs_epu8(_mm256_adds_epu8(vH, _mm256_load_si256(vP + i)), vBias);
            __m256i e = _mm256_load_si256(pvE + i);
            vH = _mm256_max_epu8(vH, e);
            vH = _mm256_max_epu8(vH, vF);
            vMax = _mm256_max_epu8(vMax, vH);
            _mm256_store_si256(pvHS + i, vH);
            vH = _mm256_subs_epu8(vH, vGapO);
            e = _mm256_max_epu8(_mm256_subs_epu8(e, vGapE), vH);
            _mm256_store_si256(pvE + i, e);
            vF = _mm256_max_epu8(_mm256_subs_epu8(vF, vGapE), vH);
            vH = _mm256_load_si256(pvHL + i);
        }
        // lazy-F loop (with E correction, so no cell is ever under-estimated)
        vF = shl1(vF);
        int i = 0;
        for (;;) {
            __m256i h = _mm256_load_si256(pvHS + i);
            __m256i t = _mm256_subs_epu8(vF, _mm256_subs_epu8(h, vGapO));
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(t, vZero)) == -1) break;
            h = _mm256_max_epu8(h, vF);
            _mm256_store_si256(pvHS + i, h);
            vMax = _mm256_max_epu8(vMax, h);
            _mm256_store_si256(pvE + i, _mm256_max_epu8(_mm256_load_si256(pvE + i), _mm256_subs_epu8(h, vGapO)));
            vF = _mm256_subs_epu8(vF, vGapE);
            if (++i >= S) { i = 0; vF = shl1(vF); }
        }
        if (j >= obeg) {
            vBlk = _mm256_max_epu8(vBlk, vMax);
            if ((j + 1) % BLK == 0 || j + 1 == oend) {
                int mx = hmax8(vBlk);
                if (mx >= Tf) out.push_back({j / BLK, mx >= Csat});
                vBlk = vZero;
            }
        }
    }
}

// ---------------------------------------------------------------- pass 2: exact Waterman-Eggert
struct Hit {
    int qi; int strand; int ri;           // query index, 0/1 (1 = reverse complement), ref index
    int qs = 0, qe = 0; int64_t rs = 0, re = 0; // 0-based half-open; q coords on the aligned strand
    int score = 0, nm = 0, nmatch = 0, alen = 0;
    std::string cigar;                    // M/I/D or =/X/I/D
    int flag = 0, mapq = 0; bool primary_set = false;
};

static const int32_t NEG = -1000000000;

struct WEMatrix {
    int m = 0, w = 0; size_t W1 = 0;
    std::vector<int32_t> H, E, F; std::vector<uint8_t> mask;
    std::vector<int32_t> rbest; std::vector<int> rbestj;
    const uint8_t *q = nullptr, *r = nullptr;

    inline size_t ix(int i, int j) const { return (size_t)i * W1 + j; }
    inline bool cell(int i, int j, int32_t &h, int32_t &e, int32_t &f) const {
        // returns new values; true if differs from stored
        size_t k = ix(i, j);
        if (mask[k]) { h = 0; e = NEG; f = NEG; }
        else {
            const int oe = opt.o + opt.e;
            e = std::max(H[k - 1] - oe, E[k - 1] - opt.e);
            f = std::max(H[k - W1] - oe, F[k - W1] - opt.e);
            h = std::max(std::max(0, H[k - W1 - 1] + sc(q[i - 1], r[j - 1])), std::max(e, f));
        }
        return h != H[k] || e != E[k] || f != F[k];
    }
    void rescan_row(int i) {
        int32_t b = 0; int bj = 0; const int32_t *row = &H[ix(i, 0)];
        for (int j = 1; j <= w; j++) if (row[j] > b) { b = row[j]; bj = j; }
        rbest[i] = b; rbestj[i] = bj;
    }
    void init(const uint8_t *q_, int m_, const uint8_t *r_, int w_) {
        q = q_; r = r_; m = m_; w = w_; W1 = (size_t)w + 1;
        size_t N = (size_t)(m + 1) * W1;
        H.assign(N, 0); E.assign(N, NEG); F.assign(N, NEG); mask.assign(N, 0);
        rbest.assign(m + 1, 0); rbestj.assign(m + 1, 0);
        for (int i = 1; i <= m; i++) {
            for (int j = 1; j <= w; j++) {
                int32_t h, e, f; cell(i, j, h, e, f);
                size_t k = ix(i, j); H[k] = h; E[k] = e; F[k] = f;
            }
            rescan_row(i);
        }
    }
    // traceback from (i,j); fills hit (local coords), masks path, recomputes
    void take(int bi, int bj, Hit &h) {
        std::vector<std::pair<int, int>> path;
        std::string ops;   // reversed
        int i = bi, j = bj, state = 0;  // 0 = H, 1 = E (D), 2 = F (I)
        const int oe = opt.o + opt.e;
        int nm = 0, nmatch = 0;
        for (;;) {
            size_t k = ix(i, j);
            if (state == 0) {
                int s = sc(q[i - 1], r[j - 1]);
                if (H[k] == H[k - W1 - 1] + s) {
                    path.push_back({i, j});
                    bool eq = q[i - 1] == r[j - 1] && q[i - 1] < 4;
                    ops.push_back(opt.eqx ? (eq ? '=' : 'X') : 'M');
                    if (eq) nmatch++; else nm++;
                    if (H[k - W1 - 1] == 0) break;
                    i--; j--; continue;
                } else if (H[k] == E[k]) state = 1;
                else state = 2;
            }
            path.push_back({i, j});
            nm++;
            if (state == 1) { ops.push_back('D'); state = (E[k] == H[k - 1] - oe) ? 0 : 1; j--; }
            else { ops.push_back('I'); state = (F[k] == H[k - W1] - oe) ? 0 : 2; i--; }
        }
        h.qs = i - 1; h.qe = bi; h.rs = j - 1; h.re = bj;
        h.score = H[ix(bi, bj)]; h.nm = nm; h.nmatch = nmatch; h.alen = (int)ops.size();
        std::reverse(ops.begin(), ops.end());
        h.cigar.clear();
        for (size_t x = 0; x < ops.size();) {
            size_t y = x; while (y < ops.size() && ops[y] == ops[x]) y++;
            h.cigar += std::to_string(y - x); h.cigar.push_back(ops[x]); x = y;
        }
        // mask path; path cells per row are contiguous
        int i0 = path.back().first, i1 = path.front().first;
        std::vector<int> plo(i1 - i0 + 1, INT_MAX), phi(i1 - i0 + 1, -1);
        for (auto &c : path) {
            mask[ix(c.first, c.second)] = 1;
            int r_ = c.first - i0;
            plo[r_] = std::min(plo[r_], c.second); phi[r_] = std::max(phi[r_], c.second);
        }
        // recompute affected cells only
        int clo_prev = INT_MAX, chi_prev = -1;
        for (int ii = i0; ii <= m; ii++) {
            int lo = clo_prev, hiReq = chi_prev < 0 ? -1 : chi_prev + 1;
            if (ii <= i1) { lo = std::min(lo, plo[ii - i0]); hiReq = std::max(hiReq, phi[ii - i0]); }
            if (lo == INT_MAX) { if (ii >= i1) break; else continue; }
            int clo = INT_MAX, chi = -1; bool prev = false;
            for (int jj = std::max(lo, 1); jj <= w; jj++) {
                if (jj > hiReq && !prev) break;
                int32_t hh, ee, ff;
                prev = cell(ii, jj, hh, ee, ff);
                if (prev) {
                    size_t k = ix(ii, jj); H[k] = hh; E[k] = ee; F[k] = ff;
                    if (clo == INT_MAX) { clo = jj; } chi = jj;
                }
            }
            if (chi >= 0 && rbestj[ii] >= clo && rbestj[ii] <= chi) rescan_row(ii);
            clo_prev = clo; chi_prev = chi;
            if (chi < 0 && ii >= i1) break;
        }
    }
    bool best(int &bi, int &bj, int32_t &bs) const {
        bs = 0; bi = 0;
        for (int i = 1; i <= m; i++) if (rbest[i] > bs) { bs = rbest[i]; bi = i; }
        bj = rbestj[bi];
        return bs > 0;
    }
};

// Run Waterman-Eggert on ref[rb, re); keep hits whose ref end lies in (own_lo, own_hi]
static void run_we(const uint8_t *q, int m, const uint8_t *ref, int64_t rb, int64_t re,
                   int64_t own_lo, int64_t own_hi, int max_hits, Hit tmpl, std::vector<Hit> &out) {
    WEMatrix M;
    M.init(q, m, ref + rb, (int)(re - rb));
    int n = 0;
    for (;;) {
        int bi, bj; int32_t bs;
        if (!M.best(bi, bj, bs) || bs < opt.T) break;
        Hit h = tmpl;
        M.take(bi, bj, h);
        h.rs += rb; h.re += rb;
        if (h.re > own_lo && h.re <= own_hi) { out.push_back(h); n++; }
        if (max_hits > 0 && n >= max_hits) break;
    }
}

// Exact linear-memory score scan: flag[j] = 1 if some cell in column j has H >= T.
// With rev = true, the query and ref window are scanned reversed, so flags mark
// columns where an alignment with score >= T can START.
static void score_scan(const uint8_t *q, int m, const uint8_t *r, int w, bool rev, std::vector<uint8_t> &flag) {
    flag.assign(w, 0);
    std::vector<int32_t> Hc(m + 1, 0), Ec(m + 1, NEG);   // previous column, per query row
    const int oe = opt.o + opt.e;
    for (int jj = 0; jj < w; jj++) {
        int j = rev ? w - 1 - jj : jj;
        int rc_ = r[j];
        int32_t hdiag = 0, hup = 0, f = NEG, mx = 0;
        for (int i = 1; i <= m; i++) {
            int qc = rev ? q[m - i] : q[i - 1];
            int32_t hleft = Hc[i];
            int32_t e = std::max(hleft - oe, Ec[i] - opt.e);
            f = std::max(hup - oe, f - opt.e);
            int32_t h = std::max(std::max(0, hdiag + sc(qc, rc_)), std::max(e, f));
            hdiag = hleft; Hc[i] = h; Ec[i] = e; hup = h;
            mx = std::max(mx, h);
        }
        flag[j] = mx >= opt.T;
    }
}

// Shrink [rb,re) to sub-intervals that provably contain every alignment with score >= T:
// each such alignment spans [s,e] with an end column flagged forward and a start column
// flagged in the reverse scan, e - s < span.
static void refine_region(const uint8_t *q, int m, const uint8_t *ref, int64_t rb, int64_t re, int64_t span,
                          std::vector<std::pair<int64_t, int64_t>> &out) {
    int w = (int)(re - rb);
    std::vector<uint8_t> ef, sf;
    score_scan(q, m, ref + rb, w, false, ef);
    score_scan(q, m, ref + rb, w, true, sf);
    std::vector<std::pair<int64_t, int64_t>> iv;
    int sp = 0;                  // sliding pointer over start flags
    std::vector<int> starts;
    for (int j = 0; j < w; j++) if (sf[j]) starts.push_back(j);
    for (int e = 0; e < w; e++) {
        if (!ef[e]) continue;
        while (sp < (int)starts.size() && starts[sp] < e - span) sp++;
        if (sp < (int)starts.size() && starts[sp] <= e) iv.push_back({rb + starts[sp], rb + e + 1});
    }
    for (size_t x = 0; x < iv.size();) {
        int64_t lo = iv[x].first, hi = iv[x].second; size_t y = x + 1;
        while (y < iv.size() && iv[y].first <= hi) { hi = std::max(hi, iv[y].second); lo = std::min(lo, iv[y].first); y++; }
        out.push_back({lo, hi}); x = y;
    }
}

// ---------------------------------------------------------------- driver
struct Ref { std::string name; std::vector<uint8_t> s; };
static std::vector<Ref> refs;

struct Query {
    Seq rec; std::vector<uint8_t> enc[2]; int m = 0; int64_t span = 0;
    Profile prof[2]; bool strand_on[2] = {false, false};
    std::vector<Hit> hits;
};

struct P1Task { int qi, st, ri; int64_t obeg, oend; std::vector<Flag> flags; };
struct P2Task { int qi, st, ri; int64_t rb, re; std::vector<Hit> hits; };

template <class F> static void parallel_for(size_t n, F f) {
    std::atomic<size_t> next(0);
    auto worker = [&]() { size_t i; while ((i = next++) < n) f(i); };
    std::vector<std::thread> th;
    int nt = std::max(1, std::min<int>(opt.threads, (int)n));
    for (int t = 1; t < nt; t++) th.emplace_back(worker);
    worker();
    for (auto &t : th) t.join();
}

static int64_t span_bound(int m) {
    // max reference columns any alignment with score >= T can cover:
    // q aligned query bases (q <= m), d deleted ref bases: T <= a*q - o - e*d
    int64_t d = ((int64_t)opt.a * m - opt.T - opt.o) / std::max(1, opt.e);
    if (d < 0) d = 0;
    return (int64_t)m + d + 1;
}

static void run_region(const Query &q, const uint8_t *qs, int m, const uint8_t *rs, int64_t rb, int64_t re, int64_t W,
                       const Hit &tmpl, std::vector<Hit> &hits, std::atomic<int> &warned);

static void process_batch(std::vector<Query> &Q) {
    const int bias = std::max(opt.b, opt.n_pen);
    const int Csat = 255 - bias;
    const int Tf = std::min(opt.T, Csat);
    // ---- pass 1
    std::vector<P1Task> t1;
    std::vector<P2Task> t2;
    for (int qi = 0; qi < (int)Q.size(); qi++) {
        Query &q = Q[qi];
        for (int st = 0; st < 2; st++) {
            if (!q.strand_on[st]) continue;
            for (int ri = 0; ri < (int)refs.size(); ri++) {
                int64_t L = refs[ri].s.size();
                if (opt.no_filter) { t2.push_back({qi, st, ri, 0, L, {}}); continue; }
                int64_t chunk = std::max<int64_t>(1 << 20, 8 * q.span);
                chunk = (chunk + BLK - 1) / BLK * BLK;
                for (int64_t b = 0; b < L; b += chunk) t1.push_back({qi, st, ri, b, std::min(L, b + chunk), {}});
            }
        }
    }
    parallel_for(t1.size(), [&](size_t k) {
        static thread_local std::vector<__m256i> work;
        P1Task &t = t1[k]; Query &q = Q[t.qi];
        int64_t cbeg = std::max<int64_t>(0, t.obeg - q.span);
        pass1(q.prof[t.st], refs[t.ri].s.data(), cbeg, t.obeg, t.oend, Tf, Csat, t.flags, work);
    });
    // ---- regions (merge per query/strand/ref; tasks are in coordinate order)
    for (size_t k = 0; k < t1.size();) {
        size_t k2 = k;
        std::vector<std::pair<int64_t, int64_t>> iv;
        const Query &q = Q[t1[k].qi];
        int64_t L = refs[t1[k].ri].s.size();
        while (k2 < t1.size() && t1[k2].qi == t1[k].qi && t1[k2].st == t1[k].st && t1[k2].ri == t1[k].ri) {
            for (auto &f : t1[k2].flags) {
                int64_t s = f.blk * BLK, e = std::min(L, s + BLK);
                int64_t lo = std::max<int64_t>(0, s - q.span);
                int64_t hi = f.sat ? std::min(L, e + q.span) : e;
                iv.push_back({lo, hi});
            }
            k2++;
        }
        std::sort(iv.begin(), iv.end());
        for (size_t x = 0; x < iv.size();) {
            int64_t lo = iv[x].first, hi = iv[x].second; size_t y = x + 1;
            while (y < iv.size() && iv[y].first <= hi) { hi = std::max(hi, iv[y].second); y++; }
            t2.push_back({t1[k].qi, t1[k].st, t1[k].ri, lo, hi, {}});
            x = y;
        }
        k = k2;
    }
    // ---- pass 2
    const double cap_bytes = opt.mem_gb * 1e9 / std::max(1, opt.threads);
    std::atomic<int> warned(0);
    parallel_for(t2.size(), [&](size_t k) {
        P2Task &t = t2[k]; Query &q = Q[t.qi];
        const uint8_t *qs = q.enc[t.st].data(); int m = q.m;
        const uint8_t *rs = refs[t.ri].s.data();
        Hit tmpl; tmpl.qi = t.qi; tmpl.strand = t.st; tmpl.ri = t.ri;
        int64_t W = (int64_t)(cap_bytes / (13.0 * (m + 1))) - 1;
        if (t.re - t.rb <= W) { run_we(qs, m, rs, t.rb, t.re, INT64_MIN, INT64_MAX, opt.max_hits, tmpl, t.hits); return; }
        // region too large for the matrix budget: first shrink it exactly with linear-memory scans
        std::vector<std::pair<int64_t, int64_t>> sub;
        refine_region(qs, m, rs, t.rb, t.re, q.span, sub);
        for (auto &iv : sub) run_region(q, qs, m, rs, iv.first, iv.second, W, tmpl, t.hits, warned);
    });
    for (auto &t : t2) for (auto &h : t.hits) Q[h.qi].hits.push_back(std::move(h));
}

static void run_region(const Query &q, const uint8_t *qs, int m, const uint8_t *rs, int64_t rb, int64_t re, int64_t W,
                       const Hit &tmpl, std::vector<Hit> &hits, std::atomic<int> &warned) {
    if (re - rb <= W) { run_we(qs, m, rs, rb, re, INT64_MIN, INT64_MAX, opt.max_hits, tmpl, hits); return; }
    // still too large for the memory budget: overlapping windows
    int64_t ov = std::min<int64_t>(q.span, W / 2);
    if (ov < q.span && !warned.exchange(1))
        fprintf(stderr, "[fdpmap] WARNING: query %s needs more memory than -m allows for exact pass 2; "
                        "using windows with overlap %lld < %lld (alignments longer than the overlap may be split)\n",
                q.rec.name.c_str(), (long long)ov, (long long)q.span);
    for (int64_t ws = rb;; ws += W - ov) {
        int64_t we = std::min(re, ws + W);
        int64_t own_lo = ws == rb ? INT64_MIN : ws + ov;
        int64_t own_hi = we == re ? INT64_MAX : we;
        run_we(qs, m, rs, ws, we, own_lo, own_hi, opt.max_hits, tmpl, hits);
        if (we == re) break;
    }
}

static int qoverlap(const Hit &x, const Hit &y, int m) {
    int xs = x.strand ? m - x.qe : x.qs, xe = x.strand ? m - x.qs : x.qe;
    int ys = y.strand ? m - y.qe : y.qs, ye = y.strand ? m - y.qs : y.qe;
    return std::max(0, std::min(xe, ye) - std::max(xs, ys));
}

static void finalize_and_print(std::vector<Query> &Q) {
    std::string out;
    for (auto &q : Q) {
        auto &H = q.hits;
        std::sort(H.begin(), H.end(), [](const Hit &x, const Hit &y) {
            if (x.score != y.score) return x.score > y.score;
            if (x.ri != y.ri) return x.ri < y.ri;
            if (x.rs != y.rs) return x.rs < y.rs;
            return x.strand < y.strand;
        });
        if (opt.max_hits > 0 && (int)H.size() > opt.max_hits) H.resize(opt.max_hits);
        // primary / supplementary (query-disjoint set) vs secondary
        std::vector<int> pset;
        for (int k = 0; k < (int)H.size(); k++) {
            bool sec = false;
            for (int p : pset) if (qoverlap(H[k], H[p], q.m) > opt.mask_level * (H[k].qe - H[k].qs)) { sec = true; break; }
            if (!sec) { H[k].primary_set = true; pset.push_back(k); }
        }
        for (int k = 0; k < (int)H.size(); k++) {
            Hit &h = H[k];
            if (h.primary_set) {
                int s2 = 0;
                for (int j = 0; j < (int)H.size(); j++)
                    if (!H[j].primary_set && qoverlap(H[j], h, q.m) > opt.mask_level * (h.qe - h.qs)) { s2 = std::max(s2, H[j].score); }
                h.mapq = (int)std::lround(60.0 * (1.0 - (double)s2 / h.score));
                h.mapq = std::max(0, std::min(60, h.mapq));
                h.flag = k == 0 ? 0 : 2048;
            } else { h.flag = 256; h.mapq = 0; }
            if (h.strand) h.flag |= 16;
        }
        const std::string &S = q.rec.seq, &QL = q.rec.qual;
        std::string Src, Qrc;
        if (!opt.paf && !H.empty()) { Src = revcomp(S); Qrc = std::string(QL.rbegin(), QL.rend()); }
        if (H.empty() && !opt.paf) {
            out += q.rec.name + "\t4\t*\t0\t0\t*\t*\t0\t0\t" + (S.empty() ? "*" : S) + "\t" + (QL.empty() ? "*" : QL) + "\tql:i:" + std::to_string(q.m) + "\n";
        }
        for (auto &h : H) {
            char buf[512];
            if (opt.paf) {
                int fs = h.strand ? q.m - h.qe : h.qs, fe = h.strand ? q.m - h.qs : h.qe;
                snprintf(buf, sizeof buf, "%s\t%d\t%d\t%d\t%c\t%s\t%lld\t%lld\t%lld\t%d\t%d\t%d\tNM:i:%d\tAS:i:%d\ttp:A:%c\tql:i:%d\tcg:Z:",
                         q.rec.name.c_str(), q.m, fs, fe, h.strand ? '-' : '+', refs[h.ri].name.c_str(),
                         (long long)refs[h.ri].s.size(), (long long)h.rs, (long long)h.re, h.nmatch, h.alen, h.mapq,
                         h.nm, h.score, (h.flag & 256) ? 'S' : 'P', q.m);
                out += buf; out += h.cigar; out += '\n';
            } else {
                const std::string &sq = h.strand ? Src : S;
                const std::string &ql = h.strand ? Qrc : QL;
                bool prim = (h.flag & (256 | 2048)) == 0;
                char clip = prim ? 'S' : 'H';
                std::string cig;
                if (h.qs > 0) cig += std::to_string(h.qs) + clip;
                cig += h.cigar;
                if (q.m - h.qe > 0) cig += std::to_string(q.m - h.qe) + clip;
                std::string seq, qual;
                if (h.flag & 256) { seq = "*"; qual = "*"; }
                else if (prim) { seq = sq; qual = ql.empty() ? "*" : ql; }
                else { seq = sq.substr(h.qs, h.qe - h.qs); qual = ql.empty() ? "*" : ql.substr(h.qs, h.qe - h.qs); }
                snprintf(buf, sizeof buf, "%s\t%d\t%s\t%lld\t%d\t", q.rec.name.c_str(), h.flag,
                         refs[h.ri].name.c_str(), (long long)h.rs + 1, h.mapq);
                out += buf; out += cig; out += "\t*\t0\t0\t"; out += seq; out += '\t'; out += qual;
                snprintf(buf, sizeof buf, "\tNM:i:%d\tAS:i:%d\ttp:A:%c\tql:i:%d\n", h.nm, h.score, (h.flag & 256) ? 'S' : 'P', q.m);
                out += buf;
            }
        }
        if (out.size() > (1 << 20)) { fwrite(out.data(), 1, out.size(), stdout); out.clear(); }
    }
    fwrite(out.data(), 1, out.size(), stdout);
}

static void usage() {
    fprintf(stderr,
        "fdpmap %s - exhaustive Smith-Waterman local aligner (no seeds, full DP)\n\n"
        "Usage: fdpmap [options] <ref.fa[.gz]> <query.fa/fq[.gz]>\n\n"
        "Scoring (gap of length k costs o + k*e):\n"
        "  -A INT   match score [%d]\n  -B INT   mismatch penalty [%d]\n"
        "  -O INT   gap open penalty [%d]\n  -E INT   gap extension penalty [%d]\n"
        "  -n INT   penalty for N / ambiguous bases [%d]\n"
        "  -s INT   minimum alignment score to report [%d]\n\n"
        "Output:\n"
        "  -f STR   sam or paf [sam]\n  -N INT   max hits per query, 0 = all [0]\n"
        "  --eqx    use =/X instead of M in CIGAR\n"
        "  --mask-level FLOAT  query-overlap fraction making a hit secondary [0.5]\n\n"
        "Resources:\n"
        "  -t INT   threads [1]\n  -m FLOAT memory budget in GB for exact alignment matrices [2]\n"
        "  -K INT   query bases per batch [20000000]\n\n"
        "Other:\n"
        "  --fwd-only / --rev-only   only align the query forward / reverse-complement strand\n"
        "  --no-filter   skip the (lossless) SIMD prefilter; run exact W-E on the whole matrix\n"
        "                (very memory hungry; for testing)\n",
        VERSION, opt.a, opt.b, opt.o, opt.e, opt.n_pen, opt.T);
}

int main(int argc, char **argv) {
    init_nt4();
    static struct option lo[] = {{"eqx", 0, 0, 1}, {"no-filter", 0, 0, 2}, {"fwd-only", 0, 0, 3},
                                 {"rev-only", 0, 0, 4}, {"mask-level", 1, 0, 5}, {"help", 0, 0, 'h'}, {0, 0, 0, 0}};
    int c;
    while ((c = getopt_long(argc, argv, "A:B:O:E:n:s:f:N:t:m:K:h", lo, 0)) != -1) {
        switch (c) {
            case 'A': opt.a = atoi(optarg); break; case 'B': opt.b = atoi(optarg); break;
            case 'O': opt.o = atoi(optarg); break; case 'E': opt.e = atoi(optarg); break;
            case 'n': opt.n_pen = atoi(optarg); break; case 's': opt.T = atoi(optarg); break;
            case 'f': opt.paf = !strcmp(optarg, "paf"); break; case 'N': opt.max_hits = atoi(optarg); break;
            case 't': opt.threads = atoi(optarg); break; case 'm': opt.mem_gb = atof(optarg); break;
            case 'K': opt.batch_bases = atoll(optarg); break;
            case 1: opt.eqx = true; break; case 2: opt.no_filter = true; break;
            case 3: opt.fwd_only = true; break; case 4: opt.rev_only = true; break;
            case 5: opt.mask_level = atof(optarg); break;
            default: usage(); return c == 'h' ? 0 : 1;
        }
    }
    if (argc - optind != 2) { usage(); return 1; }
    if (opt.a < 1 || opt.b < 1 || opt.o < 0 || opt.e < 1 || opt.n_pen < 0 || opt.T < 1) {
        fprintf(stderr, "[fdpmap] need -A>=1 -B>=1 -O>=0 -E>=1 -n>=0 -s>=1\n"); return 1;
    }
    if (opt.a + std::max(opt.b, opt.n_pen) > 255) { fprintf(stderr, "[fdpmap] scores too large for 8-bit filter\n"); return 1; }
    {
        Reader rr(argv[optind]); Seq s;
        while (rr.next(s)) {
            Ref r; r.name = s.name; r.s.resize(s.seq.size());
            for (size_t i = 0; i < s.seq.size(); i++) r.s[i] = nt4[(unsigned char)s.seq[i]];
            refs.push_back(std::move(r));
        }
    }
    if (!opt.paf) {
        printf("@HD\tVN:1.6\tSO:unsorted\n");
        for (auto &r : refs) printf("@SQ\tSN:%s\tLN:%zu\n", r.name.c_str(), r.s.size());
        printf("@PG\tID:fdpmap\tPN:fdpmap\tVN:%s\tCL:", VERSION);
        for (int i = 0; i < argc; i++) printf("%s%s", i ? " " : "", argv[i]);
        printf("\n");
    }
    Reader qr(argv[optind + 1]);
    for (;;) {
        std::vector<Query> Q; int64_t tot = 0; Seq s;
        while (tot < opt.batch_bases && qr.next(s)) {
            Q.emplace_back(); Query &q = Q.back();
            q.rec = std::move(s); q.m = (int)q.rec.seq.size(); tot += q.m;
            if (!q.rec.qual.empty() && q.rec.qual.size() != q.rec.seq.size()) q.rec.qual.clear();
            q.enc[0].resize(q.m);
            for (int i = 0; i < q.m; i++) q.enc[0][i] = nt4[(unsigned char)q.rec.seq[i]];
            q.enc[1].resize(q.m);
            for (int i = 0; i < q.m; i++) { uint8_t x = q.enc[0][q.m - 1 - i]; q.enc[1][i] = x < 4 ? 3 - x : 4; }
            q.span = span_bound(q.m);
            bool possible = q.m > 0 && (int64_t)opt.a * q.m >= opt.T;
            q.strand_on[0] = possible && !opt.rev_only;
            q.strand_on[1] = possible && !opt.fwd_only;
            for (int st = 0; st < 2; st++) if (q.strand_on[st]) q.prof[st].build(q.enc[st].data(), q.m);
        }
        if (Q.empty()) break;
        process_batch(Q);
        finalize_and_print(Q);
    }
    return 0;
}
