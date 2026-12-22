#pragma once
#include "board16.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

// exact win odds for a fixed corner of the endgame
struct ETable {
    int g = 0, smax = 0, goal = -1, nfix = 0, nfree = 0;
    int fcell[16], fexp[16], free_[16];
    bool fixed[16] = {};
    Board base = 0;
    uint64_t n = 0, pw[17];
    bool rk = false;
    int h = 0;
    std::vector<uint32_t> pos_lo;
    std::vector<uint64_t> off_hi;
    uint16_t* v = nullptr;
    size_t maplen = 0;
    void* map = nullptr;
    bool chained = false;
    const ETable* nx = nullptr;

    struct Hdr { char magic[8]; int32_t g, smax, goal, nfix; int8_t cell[16], exp[16]; uint64_t n, sum; };

    void setup(int g_, int smax_, int goal_, const std::vector<std::pair<int, int>>& fx, bool rk_ = false) {
        rk = rk_; g = g_; smax = smax_; goal = goal_; nfix = int(fx.size()); nfree = 0; base = 0;
        memset(fixed, 0, sizeof fixed);
        for (int k = 0; k < nfix; ++k) {
            fcell[k] = fx[k].first; fexp[k] = fx[k].second;
            fixed[fcell[k]] = true; base = with_tile(base, fcell[k], fexp[k]);
        }
        for (int i = 0; i < 16; ++i) if (!fixed[i]) free_[nfree++] = i;
        pw[0] = 1;
        for (int i = 0; i < nfree; ++i) pw[i + 1] = pw[i] * uint64_t(g + 1);
        n = pw[nfree]; h = nfree / 2;
        if (rk) rank_setup();
        init_tables();
    }

    int dsum(uint64_t k, int cnt) const {
        int s = 0;
        for (int i = 0; i < cnt; ++i, k /= g + 1) s += tile_value(int(k % (g + 1)));
        return s;
    }

    void rank_setup() {
        uint64_t nl = pw[h], nh = pw[nfree - h];
        std::vector<int> ls(nl), ord(nl);
        for (uint64_t k = 0; k < nl; ++k) { ls[k] = dsum(k, h); ord[k] = int(k); }
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ls[a] < ls[b]; });
        pos_lo.assign(nl, 0);
        for (uint64_t j = 0; j < nl; ++j) pos_lo[ord[j]] = uint32_t(j);
        std::vector<uint64_t> pre(smax / 2 + 1, 0);
        for (uint64_t k = 0; k < nl; ++k) if (ls[k] <= smax) pre[ls[k] / 2]++;
        for (size_t s = 1; s < pre.size(); ++s) pre[s] += pre[s - 1];
        off_hi.assign(nh, 0);
        uint64_t run = 0;
        for (uint64_t k = 0; k < nh; ++k) {
            int s = dsum(k, nfree - h);
            off_hi[k] = run;
            if (s <= smax) run += pre[smax / 2 - s / 2];
        }
        n = run;
    }

    bool index(Board b, uint64_t& ix, int& sum) const {
        ix = 0; sum = 0;
        if (rk) {
            uint64_t lo = 0, hi = 0;
            for (int i = 0; i < nfree; ++i) {
                int e = tile_at(b, free_[i]);
                if (e > g) return false;
                if (i < h) lo += uint64_t(e) * pw[i]; else hi += uint64_t(e) * pw[i - h];
                sum += tile_value(e);
            }
            if (sum <= smax) ix = off_hi[hi] + pos_lo[lo];
            return true;
        }
        for (int i = 0; i < nfree; ++i) {
            int e = tile_at(b, free_[i]);
            if (e > g) return false;
            ix += uint64_t(e) * pw[i]; sum += tile_value(e);
        }
        return true;
    }

    int classify(Board x, Board nb, uint64_t& ix) const {
        if (nb == x) return -2;
        for (int k = 0; k < nfix; ++k) {
            int c = fcell[k];
            if (tile_at(nb, c) == tile_at(x, c)) continue;
            if (c != goal || tile_at(nb, c) != tile_at(x, c) + 1) return -1;
            for (int j = 0; j < nfix; ++j) if (tile_at(nb, fcell[j]) != tile_at(x, fcell[j]) && j != k) return -1;
            return 1;
        }
        int s;
        return index(nb, ix, s) && s <= smax ? 2 : 0;
    }

    double val(uint64_t ix) const { return v[ix] / 65535.0; }

    bool chain(const ETable* o) {
        bool ok = o->nfree == nfree && o->goal == goal && o->nfix == nfix && o->g >= g;
        for (int i = 0; ok && i < nfree; ++i) ok = o->free_[i] == free_[i];
        for (int k = 0; ok && k < nfix; ++k) {
            bool f = false;
            for (int j = 0; j < o->nfix; ++j) f |= o->fcell[j] == fcell[k] && o->fexp[j] == fexp[k] + (fcell[k] == goal);
            ok = f;
        }
        if (ok) nx = o;
        return ok;
    }

    double gval(Board nb) const {
        if (!nx) return 1;
        uint64_t ix; int s;
        return nx->index(nb, ix, s) && s <= nx->smax ? nx->val(ix) : 0;
    }

    double best(Board x) const {
        double bv = 0;
        for (int d = 0; d < 4; ++d) {
            uint64_t ix;
            int o = classify(x, apply_move(d, x).board, ix);
            double p = o == 1 ? gval(apply_move(d, x).board) : o == 2 ? val(ix) : 0;
            if (p > bv) bv = p;
        }
        return bv;
    }

    double expect(Board a) const {
        int ne = 0; double t = 0;
        for (int i = 0; i < 16; ++i) {
            if (tile_at(a, i)) continue;
            ++ne;
            t += 0.9 * best(a | Board(1) << (5 * i)) + 0.1 * best(a | Board(2) << (5 * i));
        }
        return ne ? t / ne : 0;
    }

    void build(int threads) {
        v = (uint16_t*)mmap(nullptr, n * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (v == MAP_FAILED) { perror("mmap"); exit(1); }
        map = v; maplen = n * 2;
        int B = smax / 2 + 1;
        struct Half { uint64_t ix; Board b; int s; };
        std::vector<std::vector<Half>> lo(B), hi(B);
        auto fill = [&](std::vector<std::vector<Half>>& out, int from, int cnt) {
            uint64_t m = 1;
            for (int i = 0; i < cnt; ++i) m *= uint64_t(g + 1);
            for (uint64_t k = 0; k < m; ++k) {
                uint64_t r = k; int s = 0; Board b = 0;
                for (int i = 0; i < cnt; ++i, r /= g + 1) {
                    int e = int(r % (g + 1));
                    s += tile_value(e); b = with_tile(b, free_[from + i], e);
                }
                uint64_t ix = !rk ? k * pw[from] : from ? off_hi[k] : pos_lo[k];
                if (s <= smax) out[s / 2].push_back({ix, b, s / 2});
            }
        };
        fill(lo, 0, h); fill(hi, h, nfree - h);
        std::vector<const Half*> his;
        for (auto& bk : hi) for (auto& x : bk) his.push_back(&x);
        for (int s = smax / 2; s >= 0; --s) {
            std::atomic<size_t> next(0);
            auto work = [&]() {
                for (size_t k; (k = next++) < his.size();) {
                    const Half* a = his[k];
                    if (a->s > s) continue;
                    for (auto& l : lo[s - a->s])
                        v[a->ix + l.ix] = uint16_t(expect(base | a->b | l.b) * 65535 + 0.5);
                }
            };
            std::vector<std::thread> ts;
            for (int t = 0; t < threads; ++t) ts.emplace_back(work);
            for (auto& t : ts) t.join();
        }
    }

    uint64_t checksum() const {
        uint64_t c = 1469598103934665603ull;
        for (uint64_t i = 0; i < n; ++i) c = (c ^ v[i]) * 1099511628211ull;
        return c;
    }

    bool save(const char* path) const {
        Hdr hd = {};
        memcpy(hd.magic, rk ? "ETABLE2" : "ETABLE1", 8);
        hd.magic[7] = nx ? 1 : 0;
        hd.g = g; hd.smax = smax; hd.goal = goal; hd.nfix = nfix; hd.n = n; hd.sum = checksum();
        for (int k = 0; k < nfix; ++k) { hd.cell[k] = int8_t(fcell[k]); hd.exp[k] = int8_t(fexp[k]); }
        FILE* f = fopen(path, "wb");
        if (!f) return false;
        bool ok = fwrite(&hd, sizeof hd, 1, f) == 1;
        for (uint64_t i = 0; ok && i < n; i += 1 << 24) { size_t m = std::min<uint64_t>(n - i, 1 << 24); ok = fwrite(v + i, 2, m, f) == m; }
        return fclose(f) == 0 && ok;
    }

    bool load(const char* path, bool verify = true) {
        int fd = open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st; fstat(fd, &st);
        Hdr hd;
        if (pread(fd, &hd, sizeof hd, 0) != sizeof hd || (memcmp(hd.magic, "ETABLE1", 7) && memcmp(hd.magic, "ETABLE2", 7))) { close(fd); return false; }
        std::vector<std::pair<int, int>> fx;
        for (int k = 0; k < hd.nfix; ++k) fx.push_back({hd.cell[k], hd.exp[k]});
        setup(hd.g, hd.smax, hd.goal, fx, !memcmp(hd.magic, "ETABLE2", 7));
        chained = hd.magic[7] == 1;
        if (n != hd.n || uint64_t(st.st_size) != sizeof hd + 2 * n) { close(fd); return false; }
        int fl = MAP_SHARED;
#ifdef MAP_POPULATE
        fl |= MAP_POPULATE;
#endif
        map = mmap(nullptr, st.st_size, PROT_READ, fl, fd, 0);
        close(fd);
        if (map == MAP_FAILED) { map = nullptr; return false; }
        maplen = st.st_size;
        v = (uint16_t*)((char*)map + sizeof hd);
        return !verify || checksum() == hd.sum;
    }

    ~ETable() { if (map) munmap(map, maplen); }

    static int src(int k, int i) {
        int r = i / 4, c = i % 4;
        if (k & 4) std::swap(r, c);
        if (k & 1) r = 3 - r;
        if (k & 2) c = 3 - c;
        return 4 * r + c;
    }
    static Board sym(Board b, int k) {
        Board o = 0;
        for (int i = 0; i < 16; ++i) o = with_tile(o, i, tile_at(b, src(k, i)));
        return o;
    }

    bool match(Board t) const {
        uint32_t seen = 0;
        for (int k = 0; k < nfix; ++k) {
            int e = tile_at(t, fcell[k]);
            if (fcell[k] != goal && fexp[k] > g) {
                if (e <= g || (seen >> e & 1)) return false;
                seen |= 1u << e;
            } else if (e != fexp[k]) return false;
        }
        uint64_t ix; int s;
        return index(t, ix, s);
    }

    bool lookup(Board b, double p[4], int* kind = nullptr) const {
        for (int k = 0; k < 8; ++k) {
            Board t = sym(b, k);
            if (!match(t)) continue;
            for (int d = 0; d < 4; ++d) {
                MoveOut m = apply_move(d, b);
                uint64_t ix;
                Board nb = sym(m.board, k);
                int o = m.moved ? classify(t, nb, ix) : -2;
                p[d] = o < 0 ? -1 : o == 1 ? gval(nb) : o == 2 ? val(ix) : 0;
                if (kind) kind[d] = o;
            }
            return true;
        }
        return false;
    }

    double after(Board a) const {
        uint64_t ix; int s;
        for (int k = 0; k < nfix; ++k) if (tile_at(a, fcell[k]) != fexp[k]) return -1;
        if (!index(a, ix, s) || s > smax) return -1;
        return val(ix);
    }
};
