#include "etable.h"
#include <cstdio>

static int fails = 0;
static void check(const char* what, double got, double want, double tol = 1e-4) {
    bool ok = fabs(got - want) <= tol;
    printf("  %-44s %.6f  want %.6f  %s\n", what, got, want, ok ? "ok" : "FAIL");
    fails += !ok;
}
static Board put(Board b, std::vector<std::pair<int, int>> cells) {
    for (auto& c : cells) b = with_tile(b, c.first, c.second);
    return b;
}

static void ranked_vs_dense(const char* name, int g, int smax, int goal, std::vector<std::pair<int, int>> fx, int nrand) {
    ETable d, r;
    d.setup(g, smax, goal, fx); r.setup(g, smax, goal, fx, true);
    d.build(4); r.build(4);
    uint64_t valid = 0, bad = 0;
    std::vector<bool> seen(r.n, false);
    for (uint64_t k = 0; k < d.n; ++k) {
        Board b = d.base;
        uint64_t q = k; int s = 0;
        for (int i = 0; i < d.nfree; ++i, q /= g + 1) { b = with_tile(b, d.free_[i], int(q % (g + 1))); s += tile_value(int(q % (g + 1))); }
        if (s > smax) continue;
        uint64_t ix, jx; int s2;
        ++valid;
        if (!r.index(b, jx, s2) || s2 != s || jx >= r.n || seen[jx]) { ++bad; continue; }
        seen[jx] = true;
        d.index(b, ix, s2);
        bad += d.v[ix] != r.v[jx];
    }
    std::mt19937_64 rg(7);
    uint64_t looked = 0;
    for (int it = 0; it < nrand; ++it) {
        Board b = d.base;
        int mx = g + (rg() % 4 == 0);
        for (int i = 0; i < d.nfree; ++i) if (rg() % 3) b = with_tile(b, d.free_[i], int(rg() % (mx + 1)));
        b = ETable::sym(b, int(rg() % 8));
        double p[4], q[4]; int o[4], o2[4];
        bool a = d.lookup(b, p, o), c = r.lookup(b, q, o2);
        bool same = a == c;
        for (int k = 0; same && a && k < 4; ++k) same = p[k] == q[k] && o[k] == o2[k];
        bad += !same; looked += a;
    }
    const char* path = "etable_test.et";
    ETable l, l2;
    bool io = r.save(path) && l.load(path) && l.rk && l.n == r.n && !memcmp(l.v, r.v, r.n * 2);
    bool dio = d.save(path) && l2.load(path) && !l2.rk && l2.n == d.n && !memcmp(l2.v, d.v, d.n * 2);
    remove(path);
    bool ok = !bad && valid == r.n && io && dio && looked > 0;
    printf("  %-10s dense %llu ranked %llu slots, %llu valid, %llu mismatches, %llu/%d lookups matched, save/load %s  %s\n", name,
           (unsigned long long)d.n, (unsigned long long)r.n, (unsigned long long)valid, (unsigned long long)bad, (unsigned long long)looked, nrand, io && dio ? "ok" : "FAIL", ok ? "ok" : "FAIL");
    fails += !ok;
}

int main() {
    init_tables();
    puts("minitable README example (3x3 block fixed, goal 64 at cell 10)");
    {
        ETable t;
        t.setup(6, 448, 10, {{0, 14}, {1, 13}, {2, 10}, {4, 12}, {5, 11}, {6, 9}, {8, 8}, {9, 7}, {10, 6}});
        t.build(4);
        check("empty region", t.after(t.base), 0.209532);
        check("32 right of the 64", t.after(put(t.base, {{11, 5}})), 0.498346);
        check("32 below the 64", t.after(put(t.base, {{14, 5}})), 0.498346);
        check("32 right, 16 under it", t.after(put(t.base, {{11, 5}, {15, 4}})), 0.727483);
        check("32 16 8 4 snake", t.after(put(t.base, {{3, 2}, {7, 3}, {11, 5}, {15, 4}})), 0.026214);
    }
    puts("minitable brute-force case (rows 0-2 fixed, bottom row free)");
    for (int ge = 2; ge <= 3; ++ge) {
        int rows[12] = {15, 14, 13, 12, 8, 9, 10, 11, 7, 6, 5, ge};
        std::vector<std::pair<int, int>> fx;
        for (int i = 0; i < 12; ++i) fx.push_back({i, rows[i]});
        ETable t; t.setup(ge, 4 << ge, 11, fx); t.build(4);
        check(ge == 2 ? "goal 4" : "goal 8", t.after(t.base), ge == 2 ? 1.0 : 0.899722);
    }
    puts("T(3) on the real template (row 0 = 16384 32768 4096 8192, 8 at (1,2), 16 at (1,3))");
    std::vector<std::pair<int, int>> fx = {{0, 14}, {1, 15}, {2, 12}, {3, 13}, {6, 3}, {7, 4}};
    ETable t; t.setup(3, 80, 6, fx); t.build(4);
    check("empty region", t.after(t.base), 0.611206);
    check("4 at (2,2)", t.after(put(t.base, {{10, 2}})), 0.684151);
    check("9 tiles, crowded", t.after(put(t.base, {{4, 1}, {5, 2}, {8, 2}, {9, 1}, {10, 2}, {11, 1}, {12, 1}, {13, 2}, {14, 1}})), 0.9);
    check("4 2 in row 1, 2 at (2,2)", t.after(put(t.base, {{4, 2}, {5, 1}, {10, 1}})), 1.0);
    {
        auto fy = fx; fy[0].second = 13; fy[1].second = 12; fy[2].second = 15; fy[3].second = 14;
        auto fz = fx; fz[5].second = 5;
        ETable u, z; u.setup(3, 80, 6, fy); u.build(2); z.setup(3, 80, 6, fz); z.build(2);
        bool same = !memcmp(t.v, u.v, t.n * 2) && !memcmp(t.v, z.v, t.n * 2);
        printf("  row 0 = 13 12 15 14, or 32 at (1,3): tables identical %s\n", same ? "ok" : "FAIL");
        fails += !same;
    }
    {
        std::mt19937_64 r(5);
        int bad = 0, tried = 0, matched = 0;
        for (int it = 0; it < 20000; ++it) {
            Board b = t.base;
            for (int i = 0; i < t.nfree; ++i) if (r() % 3) b = with_tile(b, t.free_[i], 1 + int(r() % 3));
            double p[4], q[4];
            if (!t.lookup(b, p)) { ++bad; continue; }
            for (int d = 0; d < 4; ++d) {
                MoveOut m = apply_move(d, b);
                uint64_t ix; int o = m.moved ? t.classify(b, m.board, ix) : -2;
                if (o == 2 && fabs(t.after(m.board) - p[d]) > 1e-12) ++bad;
            }
            int k = int(r() % 8);
            Board w = put(b, {{0, 13}, {1, 12}, {2, 15}, {3, 14}});
            Board mb = ETable::sym(w, k);
            ++tried;
            if (!t.lookup(mb, q)) continue;
            ++matched;
            for (int d = 0; d < 4; ++d) {
                MoveOut m = apply_move(d, mb);
                for (int e = 0; e < 4; ++e) {
                    MoveOut n = apply_move(e, w);
                    if (m.moved && n.moved && ETable::sym(n.board, k) == m.board && fabs(q[d] - p[e]) > 1e-12) ++bad;
                }
            }
        }
        printf("  symmetry lookups: %d/%d matched, %d mismatches  %s\n", matched, tried, bad, bad || matched < tried / 2 ? "FAIL" : "ok");
        fails += bad || matched < tried / 2;
    }
    {
        ETable t; t.setup(6, 448, 10, {{0, 14}, {1, 13}, {2, 10}, {4, 12}, {5, 11}, {6, 9}, {8, 8}, {9, 7}, {10, 6}});
        t.build(4);
        int n = 40000; double w = 0, mp = 0, var = 0;
        seed_rng(11);
        for (int i = 0; i < n; ++i) {
            Board b = t.base;
            b = spawn_tile(spawn_tile(b));
            double p[4]; int o[4];
            if (!t.lookup(b, p, o)) { --i; continue; }
            double best = -1;
            for (double x : p) best = std::max(best, x);
            mp += std::max(0.0, best); var += std::max(0.0, best) * (1 - std::max(0.0, best));
            for (;;) {
                int d = 0; double bp = -1; bool goal = false;
                for (int k = 0; k < 4; ++k) { if (p[k] > bp) { bp = p[k]; d = k; } goal |= o[k] == 1; }
                if (goal) { ++w; break; }
                if (bp <= 0) break;
                b = spawn_tile(apply_move(d, b).board);
                if (!t.lookup(b, p, o)) break;
            }
        }
        w /= n; mp /= n;
        double se = sqrt(var) / n;
        bool ok = fabs(w - mp) < 3 * se;
        printf("  play %d: success %.4f +- %.4f vs mean P %.4f  %s\n", n, w, se, mp, ok ? "ok" : "FAIL");
        fails += !ok;
    }
    puts("ranked index vs dense");
    ranked_vs_dense("T(3)", 3, 80, 6, {{0, 14}, {1, 15}, {2, 12}, {3, 13}, {6, 3}, {7, 4}}, 20000);
    ranked_vs_dense("U(4)", 4, 16, 7, {{0, 14}, {1, 15}, {2, 12}, {3, 13}, {7, 4}}, 20000);
    ranked_vs_dense("U(3)", 3, 8, 7, {{0, 14}, {1, 15}, {2, 12}, {3, 13}, {7, 3}}, 20000);
    printf(fails ? "etable: %d FAILED\n" : "etable: all ok\n", fails);
    return fails != 0;
}
