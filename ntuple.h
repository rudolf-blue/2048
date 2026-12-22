#ifndef NTUPLE_H
#define NTUPLE_H

#ifndef NTUPLE_LEN
#define NTUPLE_LEN 5
#endif
#if NTUPLE_LEN != 4 && NTUPLE_LEN != 5 && NTUPLE_LEN != 6 && NTUPLE_LEN != 7
#error "NTUPLE_LEN must be 4, 5, 6 or 7"
#endif

#ifndef NTUPLE_STAGES
#define NTUPLE_STAGES 5
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NTUPLE_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define NTUPLE_ALWAYS_INLINE inline
#endif

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "board_cfg.h"

#ifndef NTUPLE_NS
#define NTUPLE_NS ntuple
#endif
namespace NTUPLE_NS {

#ifdef TILE16
inline int ntup_cell(Board b, int i) { int e = tile_at(b, i); return e < 16 ? e : 15; }
#else
inline int ntup_cell(Board b, int i) { return tile_at(b, i); }
#endif

constexpr int PATTERN_LEN = NTUPLE_LEN;
constexpr int N_SYMMETRY  = 8;
constexpr int N_STAGES    = NTUPLE_STAGES;

#if NTUPLE_LEN == 4
constexpr int N_PATTERNS = 7;
#elif NTUPLE_LEN == 5
constexpr int N_PATTERNS = 4;
#else
constexpr int N_PATTERNS = 6;
#endif

constexpr size_t TABLE_SIZE = size_t(1) << (4 * PATTERN_LEN);
constexpr size_t STAGE_SIZE = size_t(N_PATTERNS) * TABLE_SIZE;
constexpr int N_FEATURES  = N_PATTERNS * N_SYMMETRY;

// first stage covers everything below 2048
constexpr int STAGE_BASE_EXP = 11;

#ifdef NTUPLE_SUM_STAGE
static_assert(N_STAGES >= 2, "NTUPLE_SUM_STAGE needs at least 2 stages");
constexpr uint32_t SUM_STAGE = NTUPLE_SUM_STAGE;
static_assert(SUM_STAGE > 0 && SUM_STAGE < (1u << 24), "NTUPLE_SUM_STAGE must fit in 24 bits");
inline int stage_of(Board b) {
    uint32_t t = 0;
    int mx = 0;
    for (int i = 0; i < 16; ++i) {
        int e = tile_at(b, i);
        t += (1u << e) & ~1u;
        mx = e > mx ? e : mx;
    }
    if (t >= SUM_STAGE) return N_STAGES - 1;
    int s = mx - STAGE_BASE_EXP + 1;
    if (s < 0) s = 0;
    if (s > N_STAGES - 2) s = N_STAGES - 2;
    return s;
}
#else
constexpr uint32_t SUM_STAGE = 0;
inline int stage_of(Board b) {
    int s = max_exp(b) - STAGE_BASE_EXP + 1;
    if (s < 0) s = 0;
    if (s >= N_STAGES) s = N_STAGES - 1;
    return s;
}
#endif

#if NTUPLE_LEN == 4
constexpr int PATTERNS[N_PATTERNS][PATTERN_LEN] = {
    { 0,  1,  2,  3},   { 4,  5,  6,  7},
    { 0,  1,  4,  5},   { 1,  2,  5,  6},
    { 5,  6,  9, 10},   { 0,  1,  2,  4},
    { 4,  5,  6,  8},
};
#elif NTUPLE_LEN == 5
constexpr int PATTERNS[N_PATTERNS][PATTERN_LEN] = {
    { 0,  1,  2,  3,  4},
    { 4,  5,  6,  7,  8},
    { 0,  1,  2,  4,  5},
    { 4,  5,  6,  8,  9},
};
#elif NTUPLE_LEN == 6
constexpr int PATTERNS[N_PATTERNS][PATTERN_LEN] = {
    { 0,  1,  2,  3,  4,  5},
    { 4,  5,  6,  7,  8,  9},
    { 0,  1,  2,  4,  5,  6},
    { 4,  5,  6,  8,  9, 10},
    { 0,  1,  2,  3,  7, 11},
    { 0,  1,  2,  5,  6,  7},
};
#else
constexpr int PATTERNS[N_PATTERNS][PATTERN_LEN] = {
    { 0,  1,  2,  3,  4,  5,  6},
    { 4,  5,  6,  7,  8,  9, 10},
    { 0,  1,  2,  4,  5,  6,  8},
    { 1,  2,  3,  5,  6,  7,  9},
    { 0,  1,  2,  3,  7, 11, 15},
    { 0,  1,  2,  5,  6,  7, 10},
};
#endif

namespace orbit {

struct SymTable { int m[N_SYMMETRY][16]; };

// 4 rotations x mirror
constexpr SymTable dihedral() {
    SymTable s{};
    int i = 0;
    for (int flip = 0; flip < 2; ++flip)
        for (int rot = 0; rot < 4; ++rot, ++i)
            for (int r = 0; r < 4; ++r)
                for (int col = 0; col < 4; ++col) {
                    int rr = r, cc = col;
                    if (flip) cc = 3 - cc;
                    for (int k = 0; k < rot; ++k) { int nr = cc, nc = 3 - rr; rr = nr; cc = nc; }
                    s.m[i][r * 4 + col] = rr * 4 + cc;
                }
    return s;
}

constexpr bool same_cells(const int* a, const int* b) {
    for (int i = 0; i < PATTERN_LEN; ++i) {
        bool found = false;
        for (int j = 0; j < PATTERN_LEN; ++j) if (a[i] == b[j]) found = true;
        if (!found) return false;
    }
    return true;
}

constexpr bool cells_distinct(const int* a) {
    for (int i = 0; i < PATTERN_LEN; ++i) {
        if (a[i] < 0 || a[i] > 15) return false;
        for (int j = i + 1; j < PATTERN_LEN; ++j) if (a[i] == a[j]) return false;
    }
    return true;
}

constexpr bool same_orbit(int p, int r) {
    const SymTable s = dihedral();
    for (int q = 0; q < N_SYMMETRY; ++q) {
        int img[PATTERN_LEN] = {};
        for (int k = 0; k < PATTERN_LEN; ++k) img[k] = s.m[q][PATTERNS[p][k]];
        if (same_cells(img, PATTERNS[r])) return true;
    }
    return false;
}

constexpr bool all_windows_distinct() {
    for (int p = 0; p < N_PATTERNS; ++p) {
        if (!cells_distinct(PATTERNS[p])) return false;
        for (int r = p + 1; r < N_PATTERNS; ++r)
            if (same_orbit(p, r)) return false;
    }
    return true;
}

}

static_assert(orbit::all_windows_distinct(),
              "duplicate window in PATTERNS");

struct Network {
    struct TcPair { float net, abs; };

    std::vector<float>  w;
    std::vector<TcPair> tc_acc;
    bool  tc = false;
    std::atomic<bool> frozen{false};
    int    train_stage = -1;
    size_t tc_off = 0;
    std::atomic<uint64_t> stage_skipped{0};
    float l2 = 0.0f;
    float wd = 0.0f;
    bool  l2_center = false;
    float wclip = 0.0f;
    bool  sround = false;
    float tc_decay = 0.999f;
    float resume_rate = 1.0f;
    bool  trained = false;
    mutable std::mutex io_mutex;
    int   cell[N_PATTERNS][N_SYMMETRY][PATTERN_LEN];
    std::atomic<uint64_t> stage_updates[N_STAGES];

    Network() {
        build_symmetries();
        check_fast_symmetries();
        w.assign(size_t(N_STAGES) * STAGE_SIZE, 0.0f);
        for (auto& u : stage_updates) u.store(0);
    }

    // tc = per weight learning rates
    void enable_tc() {
        if (train_stage >= 0) tc_off = size_t(train_stage) * STAGE_SIZE;
        tc_acc.assign(train_stage >= 0 ? STAGE_SIZE : w.size(), TcPair{0.0f, 0.0f});
        tc = true;
    }

    static size_t bytes_per_stage(bool with_tc) {
        return STAGE_SIZE * sizeof(float) * (with_tc ? 3 : 1);
    }

    void build_symmetries() {
        int sym[N_SYMMETRY][16];
        int s = 0;
        for (int flip = 0; flip < 2; ++flip) {
            for (int rot = 0; rot < 4; ++rot, ++s) {
                for (int r = 0; r < 4; ++r) {
                    for (int col = 0; col < 4; ++col) {
                        int rr = r, cc = col;
                        if (flip) cc = 3 - cc;
                        for (int k = 0; k < rot; ++k) {
                            int nr = cc, nc = 3 - rr;
                            rr = nr; cc = nc;
                        }
                        sym[s][r * 4 + col] = rr * 4 + cc;
                    }
                }
            }
        }
        for (int p = 0; p < N_PATTERNS; ++p)
            for (int q = 0; q < N_SYMMETRY; ++q)
                for (int k = 0; k < PATTERN_LEN; ++k)
                    cell[p][q][k] = sym[q][PATTERNS[p][k]];
    }

    inline uint32_t index(Board b, int p, int q) const {
        uint32_t idx = 0;
        const int* cells = cell[p][q];
        for (int k = 0; k < PATTERN_LEN; ++k)
            idx |= uint32_t(ntup_cell(b, cells[k])) << (4 * k);
        return idx;
    }

#ifdef TILE16
    static inline Board mirror_rows(Board x) {
        Board out = 0;
        for (int r = 0; r < 4; ++r)
            out |= Board(reverse_row(uint32_t((x >> (20 * r)) & 0xFFFFF))) << (20 * r);
        return out;
    }
    static inline Board reverse_rows(Board x) {
        Board out = 0;
        for (int r = 0; r < 4; ++r)
            out |= ((x >> (20 * r)) & Board(0xFFFFF)) << (20 * (3 - r));
        return out;
    }
#else
    static inline Board mirror_rows(Board x) {
        x = ((x & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL);
        return ((x & 0x00FF00FF00FF00FFULL) << 8) | ((x >> 8) & 0x00FF00FF00FF00FFULL);
    }
    static inline Board reverse_rows(Board x) {
        x = (x << 32) | (x >> 32);
        return ((x & 0x0000FFFF0000FFFFULL) << 16) | ((x >> 16) & 0x0000FFFF0000FFFFULL);
    }
#endif

    static inline void symmetries(Board b, Board* sb) {
        const Board t  = transpose(b);
        const Board bv = reverse_rows(b);
        const Board tv = reverse_rows(t);
        sb[0] = b;
        sb[1] = tv;
        sb[2] = mirror_rows(bv);
        sb[3] = mirror_rows(t);
        sb[4] = mirror_rows(b);
        sb[5] = mirror_rows(tv);
        sb[6] = bv;
        sb[7] = t;
    }

#ifdef TILE16
    static inline uint32_t clamp15(uint32_t v) { return v < 16 ? v : 15; }
    template <int P, size_t... K>
    static inline uint32_t window_of(Board x, std::index_sequence<K...>) {
        return (uint32_t(0) | ... |
                (clamp15(uint32_t((x >> (5 * PATTERNS[P][K])) & 0x1F)) << (4 * K)));
    }
#else
    template <int P, size_t... K>
    static inline uint32_t window_of(Board x, std::index_sequence<K...>) {
        return (uint32_t(0) | ... |
                (uint32_t((x >> (4 * PATTERNS[P][K])) & 0xF) << (4 * K)));
    }
#endif
    template <int P>
    static inline uint32_t window(Board x) {
        return window_of<P>(x, std::make_index_sequence<PATTERN_LEN>{});
    }

    template <int P, size_t... Q>
    static NTUPLE_ALWAYS_INLINE float add_syms(const float* table, const Board* sb,
                                               float sum, std::index_sequence<Q...>) {
        ((sum += table[window<P>(sb[Q])]), ...);
        return sum;
    }
    template <size_t... P>
    static NTUPLE_ALWAYS_INLINE float add_patterns(const float* base, const Board* sb,
                                                   std::index_sequence<P...>) {
        float sum = 0.0f;
        ((sum = add_syms<int(P)>(base + P * TABLE_SIZE, sb, sum,
                                 std::make_index_sequence<N_SYMMETRY>{})), ...);
        return sum;
    }

    inline float value(Board b) const {
#ifdef NTUPLE_QUANT16
        return value_q16(b);
#else
        Board sb[N_SYMMETRY];
        symmetries(b, sb);
        const float* base = w.data() + size_t(stage_of(b)) * STAGE_SIZE;
        return add_patterns(base, sb, std::make_index_sequence<N_PATTERNS>{});
#endif
    }

#ifdef NTUPLE_QUANT16
    std::vector<int16_t> wq;
    float quant_scale = 1.0f;

    void build_quantized() {
        float mx = 0.0f;
        for (float v : w) { float a = std::fabs(v); if (a > mx) mx = a; }
        quant_scale = (mx > 0.0f) ? mx / 32767.0f : 1.0f;
        const float inv = 1.0f / quant_scale;
        wq.resize(w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            float s = w[i] * inv;
            wq[i] = int16_t(s >= 0.0f ? s + 0.5f : s - 0.5f);
        }
        std::vector<float>().swap(w);
    }

    template <int P, size_t... Q>
    NTUPLE_ALWAYS_INLINE int32_t add_syms_q(const int16_t* table, const Board* sb,
                                            int32_t sum, std::index_sequence<Q...>) const {
        ((sum += table[window<P>(sb[Q])]), ...);
        return sum;
    }
    template <size_t... P>
    NTUPLE_ALWAYS_INLINE int32_t add_patterns_q(const int16_t* base, const Board* sb,
                                                std::index_sequence<P...>) const {
        int32_t sum = 0;
        ((sum = add_syms_q<int(P)>(base + P * TABLE_SIZE, sb, sum,
                                   std::make_index_sequence<N_SYMMETRY>{})), ...);
        return sum;
    }
    inline float value_q16(Board b) const {
        Board sb[N_SYMMETRY];
        symmetries(b, sb);
        const int16_t* base = wq.data() + size_t(stage_of(b)) * STAGE_SIZE;
        return float(add_patterns_q(base, sb, std::make_index_sequence<N_PATTERNS>{}))
               * quant_scale;
    }
#endif

    // value() depends on this order
    void check_fast_symmetries() const {
        Board marker = 0;
#ifdef TILE16
        for (int i = 0; i < 16; ++i) marker |= Board(i) << (CELL_BITS * i);
#else
        for (int i = 0; i < 16; ++i) marker |= Board(i) << (4 * i);
#endif
        Board sb[N_SYMMETRY];
        symmetries(marker, sb);
        uint32_t got[N_PATTERNS][N_SYMMETRY];
        fill_windows(sb, &got[0][0], std::make_index_sequence<N_PATTERNS>{});
        for (int p = 0; p < N_PATTERNS; ++p)
            for (int q = 0; q < N_SYMMETRY; ++q)
                if (got[p][q] != index(marker, p, q)) {
                    std::fprintf(stderr,
                                 "ntuple: symmetry table mismatch at p=%d q=%d "
                                 "(%u vs %u): the fast path in value() assumes the "
                                 "q ordering built by build_symmetries()\n",
                                 p, q, got[p][q], index(marker, p, q));
                    std::abort();
                }
    }
    template <size_t... P>
    static void fill_windows(const Board* sb, uint32_t* out, std::index_sequence<P...>) {
        ((fill_one<int(P)>(sb, out + P * N_SYMMETRY)), ...);
    }
    template <int P>
    static void fill_one(const Board* sb, uint32_t* out) {
        for (int q = 0; q < N_SYMMETRY; ++q) out[q] = window<P>(sb[q]);
    }

    // a new stage starts from the one below it
    inline void ensure_seeded(int st) {
        if (stage_updates[st].load(std::memory_order_acquire) != 0) return;
        if (stage_updates[st].fetch_add(1, std::memory_order_acq_rel) == 0 && st > 0)
            seed_stage_from_below(st);
    }

    inline void update_toward(Board b, float target, float alpha) {
        int st = stage_of(b);
        if (train_stage >= 0 && st != train_stage) { stage_skipped.fetch_add(1, std::memory_order_relaxed); return; }
        ensure_seeded(st);
        update_raw(b, st, target - value(b), alpha);
    }

    inline void update(Board b, float error, float alpha) {
        int st = stage_of(b);
        if (train_stage >= 0 && st != train_stage) { stage_skipped.fetch_add(1, std::memory_order_relaxed); return; }
        ensure_seeded(st);
        update_raw(b, st, error, alpha);
    }

    // stochastic rounding so tiny updates are not lost
    static float add_sr(float w, float d) {
        static std::atomic<uint64_t> seeds{1};
        thread_local uint64_t s = 0x9e3779b97f4a7c15ull * seeds.fetch_add(1);
        float nw = w + d, r = d - (nw - w);
        if (r == 0.0f) return nw;
        float nb = std::nextafter(nw, r > 0.0f ? INFINITY : -INFINITY);
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = float(s >> 40) * (1.0f / 16777216.0f);
        return u * (nb - nw) * (r > 0.0f ? 1.0f : -1.0f) < std::fabs(r) ? nb : nw;
    }

    inline void update_raw(Board b, int st, float error, float alpha) {
        size_t off = size_t(st) * STAGE_SIZE;

        uint32_t idx[N_PATTERNS][N_SYMMETRY];
        Board sb[N_SYMMETRY];
        symmetries(b, sb);
        fill_windows(sb, &idx[0][0], std::make_index_sequence<N_PATTERNS>{});

        // symmetric boards hit the same weight more than once
        int coeff_sq = 0;
        for (int p = 0; p < N_PATTERNS; ++p) {
            for (int q = 0; q < N_SYMMETRY; ++q)
                for (int r = 0; r < N_SYMMETRY; ++r)
                    if (idx[p][q] == idx[p][r]) ++coeff_sq;
        }

        float step = alpha * error / float(coeff_sq);
        const float decay = alpha * l2;
        const bool move_w = !frozen.load(std::memory_order_relaxed);
        float pull_to = 0.0f;
        if (decay != 0.0f && l2_center) {
            float sum = 0.0f;
            for (int p = 0; p < N_PATTERNS; ++p)
                for (int q = 0; q < N_SYMMETRY; ++q)
                    sum += w[off + size_t(p) * TABLE_SIZE + idx[p][q]];
            pull_to = sum / float(N_FEATURES);
        }

        for (int p = 0; p < N_PATTERNS; ++p) {
            size_t table = off + size_t(p) * TABLE_SIZE;
            for (int q = 0; q < N_SYMMETRY; ++q) {
                size_t i = table + idx[p][q];
                const float g = decay != 0.0f ? step - decay * (w[i] - pull_to) : step;
                if (tc) {
                    TcPair& acc = tc_acc[i - tc_off];
                    float abs_sum = acc.abs;
                    float rate = (abs_sum > 0.0f) ? std::fabs(acc.net) / abs_sum : resume_rate;
                    if (rate > 1.0f) rate = 1.0f;
                    if (move_w) {
                        float d = rate * g - wd * w[i];
                        w[i] = sround ? add_sr(w[i], d) : w[i] + d;
                        if (wclip > 0.0f) w[i] = std::clamp(w[i], -wclip, wclip);
                    }
                    acc.net = tc_decay * acc.net + g;
                    acc.abs = tc_decay * abs_sum + std::fabs(g);
                } else if (move_w) {
                    w[i] = sround ? add_sr(w[i], g - wd * w[i]) : w[i] + g - wd * w[i];
                }
            }
        }
    }

    void reset_to_untrained() {
        std::fill(w.begin(), w.end(), 0.0f);
        if (tc) std::fill(tc_acc.begin(), tc_acc.end(), TcPair{0.0f, 0.0f});
        for (auto& u : stage_updates) u.store(0);
        resume_rate = 1.0f;
        trained = false;
    }

    void seed_stage_from_below(int s) {
        if (s <= 0 || s >= N_STAGES) return;
        std::lock_guard<std::mutex> guard(io_mutex);
        std::memcpy(&w[size_t(s) * STAGE_SIZE], &w[size_t(s - 1) * STAGE_SIZE],
                    STAGE_SIZE * sizeof(float));
        if (tc && tc_acc.size() == w.size())
            std::memcpy(&tc_acc[size_t(s) * STAGE_SIZE], &tc_acc[size_t(s - 1) * STAGE_SIZE],
                        STAGE_SIZE * sizeof(TcPair));
    }

    int promote_stages() {
        int promoted = 0;
        if (train_stage >= 0) return 0;
        for (int s = 1; s < N_STAGES; ++s) {
            if (stage_updates[s].load() != 0) continue;
            if (stage_updates[s - 1].load() == 0) continue;
            seed_stage_from_below(s);
            ++promoted;
        }
        return promoted;
    }

    static constexpr uint32_t MAGIC   = 0x5055544E;
    static constexpr uint32_t VERSION = 2;
    static constexpr uint32_t HEAD_VERSION = VERSION | (SUM_STAGE << 8);

    bool save(const std::string& path) const {
        std::lock_guard<std::mutex> guard(io_mutex);
        std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        uint32_t head[5] = {MAGIC, HEAD_VERSION, uint32_t(N_PATTERNS),
                            uint32_t(PATTERN_LEN), uint32_t(N_STAGES)};
        bool ok = std::fwrite(head, sizeof(head), 1, f) == 1;
        ok = ok && std::fwrite(PATTERNS, sizeof(PATTERNS), 1, f) == 1;
        const size_t CHUNK = size_t(1) << 24;
        for (size_t off = 0; ok && off < w.size(); off += CHUNK) {
            size_t n = std::min(CHUNK, w.size() - off);
            ok = std::fwrite(w.data() + off, sizeof(float), n, f) == n;
        }
        ok = (std::fclose(f) == 0) && ok;
        if (!ok) { std::remove(tmp.c_str()); return false; }
        return std::rename(tmp.c_str(), path.c_str()) == 0;
    }

    bool load(const std::string& path, std::string* err = nullptr) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            if (err) *err = "cannot open " + path;
            return false;
        }
        auto fail = [&](const std::string& msg) {
            if (err) *err = msg;
            std::fclose(f);
            return false;
        };

        uint32_t head[5] = {0, 0, 0, 0, 0};
        if (std::fread(head, sizeof(head), 1, f) != 1) return fail(path + " is truncated");
        if (head[0] != MAGIC)   return fail(path + " is not an n-tuple weight file");
        if ((head[1] & 0xff) != VERSION) return fail(path + " has an incompatible format version");
        const uint32_t file_sum = head[1] >> 8;
        if (file_sum != SUM_STAGE) {
            char buf[220];
            std::snprintf(buf, sizeof(buf), "%s has stage rule sum>=%u, this build sum>=%u "
                          "(0 = max tile only)", path.c_str(), file_sum, SUM_STAGE);
            if (file_sum != 0) return fail(buf);
            std::fprintf(stderr, "ntuple: %s\n", buf);
        }
        if (head[2] != N_PATTERNS || head[3] != PATTERN_LEN ||
            head[4] == 0 || head[4] > uint32_t(N_STAGES)) {
            char buf[220];
            std::snprintf(buf, sizeof(buf),
                          "%s holds %u patterns x %u cells x %u stages, "
                          "this build expects %d x %d x 1..%d",
                          path.c_str(), head[2], head[3], head[4],
                          N_PATTERNS, PATTERN_LEN, N_STAGES);
            return fail(buf);
        }
        const int file_stages = int(head[4]);

        int patterns[N_PATTERNS][PATTERN_LEN];
        if (std::fread(patterns, sizeof(patterns), 1, f) != 1)
            return fail(path + " is truncated");
        if (std::memcmp(patterns, PATTERNS, sizeof(PATTERNS)) != 0)
            return fail(path + " was trained with a different pattern set");

        const size_t have = size_t(file_stages) * STAGE_SIZE;
        const long body = long(sizeof(float)) * long(have);
        const long here = std::ftell(f);
        if (here < 0 || std::fseek(f, 0, SEEK_END) != 0)
            return fail(path + " is not seekable");
        const long end = std::ftell(f);
        if (end - here < body) return fail(path + " is truncated");
        if (std::fseek(f, here, SEEK_SET) != 0) return fail(path + " is not seekable");

        const size_t CHUNK = size_t(1) << 24;
        for (size_t off = 0; off < have; off += CHUNK) {
            size_t n = std::min(CHUNK, have - off);
            if (std::fread(w.data() + off, sizeof(float), n, f) != n)
                return fail(path + " could not be read");
        }
        std::fclose(f);

        for (int s = file_stages; s < N_STAGES; ++s)
            std::memcpy(&w[size_t(s) * STAGE_SIZE], &w[size_t(s - 1) * STAGE_SIZE],
                        STAGE_SIZE * sizeof(float));
        if (file_stages < N_STAGES)
            std::fprintf(stderr, "ntuple: grew %d-stage file to %d stages "
                                 "(new stages seeded from stage %d)\n",
                         file_stages, N_STAGES, file_stages - 1);

        for (int s = 0; s < N_STAGES; ++s) {
            const float* base = &w[size_t(s) * STAGE_SIZE];
            for (size_t i = 0; i < STAGE_SIZE; ++i)
                if (base[i] != 0.0f) { stage_updates[s].store(1); break; }
        }
        resume_rate = 0.05f;
#ifdef NTUPLE_QUANT16
        build_quantized();
#endif
        trained = true;
        return true;
    }

    static constexpr uint32_t TC_MAGIC   = 0x41435450;
    static constexpr uint32_t TC_VERSION = 1;
    static constexpr uint32_t TC_HEAD_VERSION = TC_VERSION | (SUM_STAGE << 8);

    enum class TcLoad { Loaded, Absent, Rejected };

    static std::string tc_path(const std::string& net_path) { return net_path + ".tc"; }

    bool save_tc(const std::string& path) const {
        if (!tc) return false;
        std::lock_guard<std::mutex> guard(io_mutex);
        std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        uint32_t head[6] = {TC_MAGIC, TC_HEAD_VERSION, uint32_t(N_PATTERNS),
                            uint32_t(PATTERN_LEN), uint32_t(tc_acc.size() / STAGE_SIZE),
                            uint32_t(sizeof(TcPair))};
        uint64_t pairs = uint64_t(tc_acc.size());
        bool ok = std::fwrite(head, sizeof(head), 1, f) == 1;
        ok = ok && std::fwrite(&pairs, sizeof(pairs), 1, f) == 1;
        const size_t CHUNK = size_t(1) << 23;
        for (size_t off = 0; ok && off < tc_acc.size(); off += CHUNK) {
            size_t n = std::min(CHUNK, tc_acc.size() - off);
            ok = std::fwrite(tc_acc.data() + off, sizeof(TcPair), n, f) == n;
        }
        ok = (std::fclose(f) == 0) && ok;
        if (!ok) { std::remove(tmp.c_str()); return false; }
        return std::rename(tmp.c_str(), path.c_str()) == 0;
    }

    TcLoad load_tc(const std::string& path, std::string* err = nullptr) {
        if (!tc) {
            if (err) *err = "temporal coherence is disabled";
            return TcLoad::Rejected;
        }
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return TcLoad::Absent;
        auto reject = [&](const std::string& msg) {
            if (err) *err = msg;
            std::fclose(f);
            std::fill(tc_acc.begin(), tc_acc.end(), TcPair{0.0f, 0.0f});
            return TcLoad::Rejected;
        };

        uint32_t head[6] = {0, 0, 0, 0, 0, 0};
        uint64_t pairs = 0;
        if (std::fread(head, sizeof(head), 1, f) != 1 ||
            std::fread(&pairs, sizeof(pairs), 1, f) != 1)
            return reject(path + " is truncated");
        if (head[0] != TC_MAGIC)
            return reject(path + " is not a temporal-coherence sidecar");
        if ((head[1] & 0xff) != TC_VERSION)
            return reject(path + " has an incompatible sidecar version");
        if ((head[1] >> 8) != 0 && (head[1] >> 8) != SUM_STAGE)
            return reject(path + " has a different stage rule");
        if (head[2] != uint32_t(N_PATTERNS) || head[3] != uint32_t(PATTERN_LEN) ||
            head[5] != uint32_t(sizeof(TcPair)) ||
            head[4] == 0 || head[4] > uint32_t(N_STAGES) ||
            pairs != uint64_t(head[4]) * uint64_t(STAGE_SIZE)) {
            char buf[280];
            std::snprintf(buf, sizeof(buf),
                          "%s holds %u patterns x %u cells x %u stages, %u-byte pairs, "
                          "%llu pairs; this build expects %d x %d x 1..%d, %zu-byte pairs",
                          path.c_str(), head[2], head[3], head[4], head[5],
                          (unsigned long long)pairs, N_PATTERNS, PATTERN_LEN, N_STAGES,
                          sizeof(TcPair));
            return reject(buf);
        }

        const long body = long(sizeof(TcPair)) * long(pairs);
        const long here = std::ftell(f);
        if (here < 0 || std::fseek(f, 0, SEEK_END) != 0)
            return reject(path + " is not seekable");
        const long end = std::ftell(f);
        if (end - here != body)
            return reject(path + (end - here < body ? " is truncated"
                                                    : " has trailing bytes"));
        if (std::fseek(f, here, SEEK_SET) != 0) return reject(path + " is not seekable");

        const int file_stages = int(head[4]);
        if (tc_acc.size() != w.size()) {
            long src = long(std::min(train_stage, file_stages - 1)) * long(STAGE_SIZE);
            if (std::fseek(f, here + src * long(sizeof(TcPair)), SEEK_SET) != 0)
                return reject(path + " is not seekable");
        }
        const size_t want = tc_acc.size() != w.size() ? tc_acc.size() : size_t(pairs);
        const size_t CHUNK = size_t(1) << 23;
        for (size_t off = 0; off < want; off += CHUNK) {
            size_t n = std::min(CHUNK, want - off);
            if (std::fread(tc_acc.data() + off, sizeof(TcPair), n, f) != n)
                return reject(path + " could not be read");
        }
        std::fclose(f);

        for (int s = file_stages; s < N_STAGES && tc_acc.size() == w.size(); ++s)
            std::memcpy(&tc_acc[size_t(s) * STAGE_SIZE], &tc_acc[size_t(s - 1) * STAGE_SIZE],
                        STAGE_SIZE * sizeof(TcPair));

        uint64_t scrubbed = 0;
        for (auto& a : tc_acc) {
            if (std::isfinite(a.net) && std::isfinite(a.abs) && a.abs >= 0.0f) continue;
            a = TcPair{0.0f, 0.0f};
            ++scrubbed;
        }
        if (scrubbed)
            std::fprintf(stderr, "ntuple: zeroed %llu non-finite accumulator pair%s from %s\n",
                         (unsigned long long)scrubbed, scrubbed == 1 ? "" : "s", path.c_str());
        if (file_stages < N_STAGES && tc_acc.size() == w.size())
            std::fprintf(stderr, "ntuple: grew %d-stage accumulator sidecar to %d stages\n",
                         file_stages, N_STAGES);

        resume_rate = 1.0f;
        return TcLoad::Loaded;
    }
};

}

#endif
