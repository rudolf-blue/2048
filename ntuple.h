#pragma once

#ifndef NTUPLE_LEN
#define NTUPLE_LEN 5
#endif
#if NTUPLE_LEN != 4 && NTUPLE_LEN != 5 && NTUPLE_LEN != 6
#error "NTUPLE_LEN must be 4, 5 or 6"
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
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "board.h"

namespace ntuple {

constexpr int PATTERN_LEN = NTUPLE_LEN;
constexpr int N_PATTERNS  = 8;
constexpr int N_SYMMETRY  = 8;
constexpr int N_STAGES    = NTUPLE_STAGES;
constexpr size_t TABLE_SIZE = size_t(1) << (4 * PATTERN_LEN);
constexpr size_t STAGE_SIZE = size_t(N_PATTERNS) * TABLE_SIZE;
constexpr int N_FEATURES  = N_PATTERNS * N_SYMMETRY;

constexpr int STAGE_BASE_EXP = 11;

inline int stage_of(Board b) {
    int s = max_exp(b) - STAGE_BASE_EXP + 1;
    if (s < 0) s = 0;
    if (s >= N_STAGES) s = N_STAGES - 1;
    return s;
}

#if NTUPLE_LEN == 4
constexpr int PATTERNS[N_PATTERNS][PATTERN_LEN] = {
    { 0,  1,  2,  3},   { 4,  5,  6,  7},
    { 0,  1,  4,  5},   { 1,  2,  5,  6},
    { 5,  6,  9, 10},   { 0,  1,  2,  4},
    { 4,  5,  6,  8},   { 0,  4,  8, 12},
};
#elif NTUPLE_LEN == 5
constexpr int PATTERNS[N_PATTERNS][PATTERN_LEN] = {
    { 0,  1,  2,  3,  4},
    { 4,  5,  6,  7,  8},
    { 0,  1,  2,  4,  5},
    { 4,  5,  6,  8,  9},
    { 0,  1,  4,  5,  8},
    { 1,  2,  5,  6,  9},
    { 0,  1,  2,  3,  7},
    { 4,  5,  6,  7, 11},
};
#else
constexpr int PATTERNS[N_PATTERNS][PATTERN_LEN] = {
    { 0,  1,  2,  3,  4,  5},
    { 4,  5,  6,  7,  8,  9},
    { 0,  1,  2,  4,  5,  6},
    { 4,  5,  6,  8,  9, 10},
    { 0,  1,  2,  3,  7, 11},
    { 0,  1,  4,  5,  8,  9},
    { 1,  2,  5,  6,  9, 10},
    { 0,  1,  2,  5,  6,  7},
};
#endif

struct Network {
    std::vector<float> w;
    std::vector<float> tc_net, tc_abs;
    bool  tc = false;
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

    void enable_tc() {
        tc_net.assign(w.size(), 0.0f);
        tc_abs.assign(w.size(), 0.0f);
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
            idx |= uint32_t(tile_at(b, cells[k])) << (4 * k);
        return idx;
    }

    static inline Board mirror_rows(Board x) {
        x = ((x & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL);
        return ((x & 0x00FF00FF00FF00FFULL) << 8) | ((x >> 8) & 0x00FF00FF00FF00FFULL);
    }
    static inline Board reverse_rows(Board x) {
        x = (x << 32) | (x >> 32);
        return ((x & 0x0000FFFF0000FFFFULL) << 16) | ((x >> 16) & 0x0000FFFF0000FFFFULL);
    }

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

    template <int P, size_t... K>
    static inline uint32_t window_of(Board x, std::index_sequence<K...>) {
        return (uint32_t(0) | ... |
                (uint32_t((x >> (4 * PATTERNS[P][K])) & 0xF) << (4 * K)));
    }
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
        Board sb[N_SYMMETRY];
        symmetries(b, sb);
        const float* base = w.data() + size_t(stage_of(b)) * STAGE_SIZE;
        return add_patterns(base, sb, std::make_index_sequence<N_PATTERNS>{});
    }

    void check_fast_symmetries() const {
        Board marker = 0;
        for (int i = 0; i < 16; ++i) marker |= Board(i) << (4 * i);
        Board sb[N_SYMMETRY];
        symmetries(marker, sb);
        uint32_t got[N_PATTERNS][N_SYMMETRY];
        fill_windows(sb, &got[0][0], std::make_index_sequence<N_PATTERNS>{});
        for (int p = 0; p < N_PATTERNS; ++p)
            for (int q = 0; q < N_SYMMETRY; ++q)
                if (got[p][q] != index(marker, p, q)) {
                    std::fprintf(stderr,
                                 "ntuple: symmetry table mismatch at p=%d q=%d "
                                 "(%u vs %u), the fast path in value() assumes the "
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

    inline void ensure_seeded(int st) {
        if (stage_updates[st].fetch_add(1, std::memory_order_acq_rel) == 0 && st > 0)
            seed_stage_from_below(st);
    }

    inline void update_toward(Board b, float target, float alpha) {
        int st = stage_of(b);
        ensure_seeded(st);
        update_raw(b, st, target - value(b), alpha);
    }

    inline void update(Board b, float error, float alpha) {
        int st = stage_of(b);
        ensure_seeded(st);
        update_raw(b, st, error, alpha);
    }

    inline void update_raw(Board b, int st, float error, float alpha) {
        size_t off = size_t(st) * STAGE_SIZE;

        uint32_t idx[N_PATTERNS][N_SYMMETRY];
        Board sb[N_SYMMETRY];
        symmetries(b, sb);
        fill_windows(sb, &idx[0][0], std::make_index_sequence<N_PATTERNS>{});

        int coeff_sq = 0;
        for (int p = 0; p < N_PATTERNS; ++p) {
            for (int q = 0; q < N_SYMMETRY; ++q)
                for (int r = 0; r < N_SYMMETRY; ++r)
                    if (idx[p][q] == idx[p][r]) ++coeff_sq;
        }

        float step = alpha * error / float(coeff_sq);

        for (int p = 0; p < N_PATTERNS; ++p) {
            size_t table = off + size_t(p) * TABLE_SIZE;
            for (int q = 0; q < N_SYMMETRY; ++q) {
                size_t i = table + idx[p][q];
                if (tc) {
                    float abs_sum = tc_abs[i];
                    float rate = (abs_sum > 0.0f) ? std::fabs(tc_net[i]) / abs_sum : resume_rate;
                    if (rate > 1.0f) rate = 1.0f;
                    w[i]      += rate * step;
                    tc_net[i] = tc_decay * tc_net[i] + step;
                    tc_abs[i] = tc_decay * tc_abs[i] + std::fabs(step);
                } else {
                    w[i] += step;
                }
            }
        }
    }

    void seed_stage_from_below(int s) {
        if (s <= 0 || s >= N_STAGES) return;
        std::lock_guard<std::mutex> guard(io_mutex);
        std::memcpy(&w[size_t(s) * STAGE_SIZE], &w[size_t(s - 1) * STAGE_SIZE],
                    STAGE_SIZE * sizeof(float));
        if (tc) {
            std::memcpy(&tc_net[size_t(s) * STAGE_SIZE], &tc_net[size_t(s - 1) * STAGE_SIZE],
                        STAGE_SIZE * sizeof(float));
            std::memcpy(&tc_abs[size_t(s) * STAGE_SIZE], &tc_abs[size_t(s - 1) * STAGE_SIZE],
                        STAGE_SIZE * sizeof(float));
        }
    }

    int promote_stages() {
        int promoted = 0;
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

    bool save(const std::string& path) const {
        std::lock_guard<std::mutex> guard(io_mutex);
        std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        uint32_t head[5] = {MAGIC, VERSION, uint32_t(N_PATTERNS),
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
        if (head[1] != VERSION) return fail(path + " has an incompatible format version");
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

        const size_t CHUNK = size_t(1) << 24;
        const size_t have = size_t(file_stages) * STAGE_SIZE;
        for (size_t off = 0; off < have; off += CHUNK) {
            size_t n = std::min(CHUNK, have - off);
            if (std::fread(w.data() + off, sizeof(float), n, f) != n)
                return fail(path + " is truncated");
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
            bool nonzero = false;
            for (size_t i = 0; i < STAGE_SIZE && !nonzero; i += 4096)
                if (base[i] != 0.0f) nonzero = true;
            if (nonzero) stage_updates[s].store(1);
        }
        resume_rate = 0.05f;
        trained = true;
        return true;
    }
};

}
