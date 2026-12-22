#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "board_cfg.h"
#ifndef TILE16
#include "mlp.h"
#endif
#include "ntuple.h"

#ifndef TILE16
namespace heur {

// weights from nneonneo's 2048-ai
constexpr float LOST_PENALTY  = 200000.0f;
constexpr float EMPTY_WEIGHT  = 270.0f;
constexpr float MERGES_WEIGHT = 700.0f;
constexpr float MONO_WEIGHT   = 47.0f;
constexpr float MONO_POWER    = 4.0f;
constexpr float SUM_WEIGHT    = 11.0f;
constexpr float SUM_POWER     = 3.5f;

inline float row_table[65536];

inline void init() {
    static bool done = false;
    if (done) return;
    done = true;

    for (unsigned row = 0; row < 65536; ++row) {
        int t[4];
        for (int i = 0; i < 4; ++i) t[i] = int((row >> (i * 4)) & 0xF);

        float sum = 0.0f;
        int empty = 0, merges = 0, counter = 0;
        for (int i = 0; i < 4; ++i) {
            int rank = t[i];
            sum += std::pow(float(rank), SUM_POWER);
            if (rank == 0) {
                ++empty;
            } else {
                if (counter > 0 && t[i - 1] == rank) ++counter;
                else counter = 1;
                if (counter == 2) { ++merges; counter = 0; }
            }
        }

        float mono_left = 0.0f, mono_right = 0.0f;
        for (int i = 0; i < 3; ++i) {
            float a = std::pow(float(t[i]),     MONO_POWER);
            float b = std::pow(float(t[i + 1]), MONO_POWER);
            if (a > b) mono_left  += a - b;
            else       mono_right += b - a;
        }

        row_table[row] = LOST_PENALTY
                       + EMPTY_WEIGHT  * float(empty)
                       + MERGES_WEIGHT * float(merges)
                       - MONO_WEIGHT   * std::min(mono_left, mono_right)
                       - SUM_WEIGHT    * sum;
    }
}

struct Evaluator {
    static constexpr bool score_units = false;

    float value(Board b) const {
        Board t = transpose(b);
        return row_table[(b >>  0) & 0xFFFF] + row_table[(b >> 16) & 0xFFFF]
             + row_table[(b >> 32) & 0xFFFF] + row_table[(b >> 48) & 0xFFFF]
             + row_table[(t >>  0) & 0xFFFF] + row_table[(t >> 16) & 0xFFFF]
             + row_table[(t >> 32) & 0xFFFF] + row_table[(t >> 48) & 0xFFFF];
    }
};

}

#else
namespace heur {
inline void init() {}
inline float row_value(const int* t) {
    float sum = 0.0f, ml = 0.0f, mr = 0.0f;
    int empty = 0, merges = 0, counter = 0;
    for (int i = 0; i < 4; ++i) {
        sum += std::pow(float(t[i]), 3.5f);
        if (t[i] == 0) { ++empty; continue; }
        counter = (counter > 0 && t[i - 1] == t[i]) ? counter + 1 : 1;
        if (counter == 2) { ++merges; counter = 0; }
    }
    for (int i = 0; i < 3; ++i) {
        float a = std::pow(float(t[i]), 4.0f), b = std::pow(float(t[i + 1]), 4.0f);
        if (a > b) ml += a - b; else mr += b - a;
    }
    return 200000.0f + 270.0f * empty + 700.0f * merges - 47.0f * std::min(ml, mr) - 11.0f * sum;
}
struct Evaluator {
    static constexpr bool score_units = false;
    float value(Board b) const {
        float v = 0.0f;
        for (int r = 0; r < 4; ++r) {
            int row[4], col[4];
            for (int i = 0; i < 4; ++i) { row[i] = tile_at(b, 4 * r + i); col[i] = tile_at(b, 4 * i + r); }
            v += row_value(row) + row_value(col);
        }
        return v;
    }
};
}
#endif

struct NTupleEvaluator {
    static constexpr bool score_units = true;
    const ntuple::Network* net;
    float value(Board b) const { return net->value(b); }
};

#ifndef TILE16
struct MlpEvaluator {
    static constexpr bool score_units = true;
    const mlp::Network* net;
    float value(Board b) const { return net->value(b); }
};
#endif

template <class Eval>
class Search {
public:
    Search(const Eval& eval, int tt_bits, int tt_ways = 1, bool tt_keep = false,
           bool tt_max = false, bool tt_stats = false, Search* from = nullptr)
        : ev_(eval), mask_((size_t(1) << tt_bits) - 1), ways_(tt_ways),
          keep_(tt_keep), tt_max_(tt_max), count_stats_(tt_stats) {
        if (from) {
            if (!from->locks_) from->locks_.reset(new Lock[kLocks]);
            from->lk_ = lk_ = from->locks_.get();
            tt_ = from->tt_;
        } else {
            own_.assign((mask_ + 1) * size_t(ways_), Entry{});
            tt_ = own_.data();
        }
    }

    int   depth      = 3;
    float leaf_floor = -1e30f;
    float cutoff     = 3e-3f;
    int   leaf_dg    = 0;
    bool  leaf_low   = false;
    float goal_value = 0.0f;
    int   ext_empty  = 0;
    float ext_cut    = 0.0f;
    float apart_pen  = 0.0f;
    float layout_pen = 0.0f;
    int   layout_mask = 3;
    bool  use_dead   = false;
    float dead_value = 0.0f;
    uint64_t leaves  = 0;
    uint64_t visits  = 0;

    uint64_t tt_probes     = 0;
    uint64_t tt_hits       = 0;
    uint64_t tt_collisions = 0;

    void  begin() { new_search(); }
    float max_value(Board b, int depth, float cprob) { return max_node(b, depth, cprob); }
    float chance_value(Board b, int depth, float cprob) { return expect(b, depth, cprob); }

    int best_move(Board b) {
        float out[4];
        bool  legal[4];
        return best_move_values(b, out, legal);
    }

    int best_move_values(Board b, float* out, bool* legal) {
        new_search();
        int best_dir = -1;
        float best_val = -1e30f;
        for (int dir = 0; dir < 4; ++dir) {
            MoveOut m = apply_move(dir, b);
            legal[dir] = m.moved;
            if (!m.moved) continue;
            float v = expect(m.board, depth, 1.0f);
            if (Eval::score_units) v += float(m.reward);
            out[dir] = v;
            if (v > best_val) { best_val = v; best_dir = dir; }
        }
        return best_dir;
    }

private:
    float leaf(Board b) const {
        if (goal_value != 0.0f && max_exp(b) >= 16) return goal_value;
        float pen = apart_pen != 0.0f && top_apart(b) ? apart_pen : 0.0f;
        if (layout_pen != 0.0f && layout_bad(b)) pen += layout_pen;
        if (leaf_dg) b = downgrade(b, leaf_dg, leaf_low);
        return std::max(leaf_floor, ev_.value(b)) - pen;
    }

    // big tile stuck behind a full edge row
    bool layout_bad(Board b) const {
        int e[16], mx = 0, p = 0, nmx = 0;
        for (int i = 0; i < 16; ++i) {
            e[i] = tile_at(b, i);
            if (e[i] > mx) { mx = e[i]; p = i; nmx = 1; } else if (e[i] == mx) ++nmx;
        }
        const int r = p >> 2, c = p & 3;
        const bool row = (r == 0 || r == 3) && (c == 1 || c == 2);
        const bool col = (c == 0 || c == 3) && (r == 1 || r == 2);
        if (nmx != 1 || !(row || col)) return false;
        const int t = row ? 1 : 4, ls = row ? (r ? -4 : 4) : (c ? -1 : 1), b0 = row ? 4 * r : c;
        int lo[4], hi[4];
        for (int l = 0; l < 4; ++l) {
            lo[l] = 99; hi[l] = 0;
            for (int i = 0; i < 4; ++i) {
                const int v = e[b0 + l * ls + i * t];
                lo[l] = std::min(lo[l], v); hi[l] = std::max(hi[l], v);
            }
        }
        const int far = std::max(hi[2], hi[3]);
        if ((layout_mask & 1) && lo[0] > 0 && lo[0] < std::max(hi[1], far)) return true;
        return (layout_mask & 2) && lo[1] > 0 && lo[1] < far;
    }

    // top two tiles not touching
    static bool top_apart(Board b) {
        const int mx = max_exp(b);
        int p = 0; unsigned second = 0;
        for (int i = 0; i < 16; ++i) {
            const int e = tile_at(b, i);
            if (e == mx) p = i; else if (e == mx - 1) second |= 1u << i;
        }
        const unsigned around = (p % 4 ? 1u << (p - 1) : 0) | (p % 4 < 3 ? 1u << (p + 1) : 0)
                              | (p > 3 ? 1u << (p - 4) : 0) | (p < 12 ? 1u << (p + 4) : 0);
        return second && !(second & around);
    }

    struct Entry {
        Board    board  = ~Board(0);
        float    value  = 0.0f;
        uint16_t stamp  = 0;
        uint8_t  depth  = 0;
        bool     is_max = false;
    };
#ifndef TILE16
    static_assert(sizeof(Entry) == 16,
                  "Entry should stay 16 bytes");
#endif

    // keeps max and chance nodes apart in the table
    static constexpr Board kMaxNodeSalt = 0xBF58476D1CE4E5B9ULL;

    const Eval& ev_;
    size_t mask_;
    int ways_;
    std::vector<Entry> own_;
    Entry* tt_ = nullptr;
    static constexpr size_t kLocks = 4096;
    struct alignas(64) Lock { std::atomic<uint8_t> f{0}; };
    std::unique_ptr<Lock[]> locks_;
    Lock* lk_ = nullptr;
    struct Guard {
        std::atomic<uint8_t>* f;
        Guard(Lock* l, size_t bucket, int ways) : f(l ? &l[(bucket / ways) & (kLocks - 1)].f : nullptr) {
            while (f && f->exchange(1, std::memory_order_acquire)) while (f->load(std::memory_order_relaxed)) {}
        }
        void unlock() { if (f) f->store(0, std::memory_order_release); f = nullptr; }
        ~Guard() { unlock(); }
    };
    uint16_t stamp_ = 0;
    bool keep_;
    bool tt_max_;
    bool count_stats_;

    void new_search() {
        if (keep_) {
            if (stamp_ == 0) stamp_ = 1;
            return;
        }
        if (++stamp_ == 0) {
            std::fill(own_.begin(), own_.end(), Entry{});
            stamp_ = 1;
        }
    }

    static inline size_t hash(Board b) {
#ifdef TILE16
        uint64_t h = (uint64_t(b) ^ (uint64_t(b >> 64) * 0xC2B2AE3D27D4EB4FULL)) * 0x9E3779B97F4A7C15ULL;
#else
        uint64_t h = b * 0x9E3779B97F4A7C15ULL;
#endif
        h ^= h >> 32;
        h *= 0xD6E8FEB86659FD93ULL;
        h ^= h >> 32;
        return size_t(h);
    }

    // chance node
    float expect(Board b, int depth, float cprob) {
        const float cut = ext_empty && board_popcount(empty_mask(b)) <= ext_empty ? ext_cut : cutoff;
        if (depth <= 0 || cprob < cut) {
            ++leaves;
            return leaf(b);
        }

        if (count_stats_) ++tt_probes;
        size_t bucket = (hash(b) & mask_) * size_t(ways_);
        Entry* target = nullptr;
        if (lk_) __builtin_prefetch(&tt_[bucket]);
        Guard g(lk_, bucket, ways_);

        if (ways_ == 1) {
            Entry& e = tt_[bucket];
            if (e.board == b && e.stamp == stamp_ && !e.is_max && e.depth >= depth) {
                if (count_stats_) ++tt_hits;
                return e.value;
            }
            if (count_stats_ && e.stamp == stamp_ && (e.board != b || e.is_max))
                ++tt_collisions;
            target = &e;
        } else {
            Entry* stale = nullptr;
            Entry* same  = nullptr;
            Entry* shallow = nullptr;
            for (int i = 0; i < ways_; ++i) {
                Entry& e = tt_[bucket + i];
                if (e.stamp != stamp_) {
                    if (!stale) stale = &e;
                    continue;
                }
                if (e.board == b && !e.is_max) {
                    if (e.depth >= depth) {
                        if (count_stats_) ++tt_hits;
                        return e.value;
                    }
                    same = &e;
                    continue;
                }
                if (!shallow || e.depth < shallow->depth) shallow = &e;
            }
            target = same ? same : (stale ? stale : shallow);
            if (count_stats_ && target == shallow) ++tt_collisions;
        }

        g.unlock();
        ++visits;
        Board em = empty_mask(b);
        int empties = board_popcount(em);
        if (empties == 0) {
            ++leaves;
            return leaf(b);
        }

        float share = cprob / float(empties);
        float total = 0.0f;
        for (Board m = em; m; m &= m - 1) {
            int shift = board_ctz(m);
            total += 0.9f * max_node(b | (Board(1) << shift), depth - 1, share * 0.9f);
            total += 0.1f * max_node(b | (Board(2) << shift), depth - 1, share * 0.1f);
        }
        float value = total / float(empties);

        Guard w(lk_, bucket, ways_);
        target->board  = b;
        target->value  = value;
        target->stamp  = stamp_;
        target->depth  = uint8_t(depth);
        target->is_max = false;
        return value;
    }

    void store_max_entry(size_t bucket, Board b, int depth, float value) {
        Guard g(lk_, bucket, ways_);
        if (ways_ == 1) {
            Entry& e = tt_[bucket];
            if (count_stats_ && e.stamp == stamp_ && (e.board != b || !e.is_max))
                ++tt_collisions;
            e.board = b; e.value = value; e.stamp = stamp_;
            e.depth = uint8_t(depth); e.is_max = true;
            return;
        }
        Entry* stale = nullptr;
        Entry* same  = nullptr;
        Entry* shallow = nullptr;
        for (int i = 0; i < ways_; ++i) {
            Entry& e = tt_[bucket + i];
            if (e.stamp != stamp_) {
                if (!stale) stale = &e;
                continue;
            }
            if (e.board == b && e.is_max) { same = &e; continue; }
            if (!shallow || e.depth < shallow->depth) shallow = &e;
        }
        Entry* target = same ? same : (stale ? stale : shallow);
        if (count_stats_ && target == shallow) ++tt_collisions;
        target->board = b; target->value = value; target->stamp = stamp_;
        target->depth = uint8_t(depth); target->is_max = true;
    }

    // player node
    float max_node(Board b, int depth, float cprob) {
        size_t bucket = 0;
        if (tt_max_) {
            if (count_stats_) ++tt_probes;
            bucket = (hash(b ^ kMaxNodeSalt) & mask_) * size_t(ways_);
            if (lk_) __builtin_prefetch(&tt_[bucket]);
            Guard g(lk_, bucket, ways_);
            if (ways_ == 1) {
                Entry& e = tt_[bucket];
                if (e.board == b && e.stamp == stamp_ && e.is_max && e.depth >= depth) {
                    if (count_stats_) ++tt_hits;
                    return e.value;
                }
            } else {
                for (int i = 0; i < ways_; ++i) {
                    Entry& e = tt_[bucket + i];
                    if (e.board == b && e.stamp == stamp_ && e.is_max && e.depth >= depth) {
                        if (count_stats_) ++tt_hits;
                        return e.value;
                    }
                }
            }
        }

        float best = -1e30f;
        for (int dir = 0; dir < 4; ++dir) {
            MoveOut m = apply_move(dir, b);
            if (!m.moved) continue;
            float v = expect(m.board, depth, cprob);
            if (Eval::score_units) v += float(m.reward);
            if (v > best) best = v;
        }
        if (best == -1e30f) {
            ++leaves;
            best = use_dead ? dead_value : 0.0f;
        }

        if (tt_max_) store_max_entry(bucket, b, depth, best);
        return best;
    }
};
