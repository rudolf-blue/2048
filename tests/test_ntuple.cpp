#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "board.h"
#include "ntuple.h"

static Board transform(Board b, int flip, int rot) {
    Board out = 0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            int rr = r, cc = c;
            if (flip) cc = 3 - cc;
            for (int k = 0; k < rot; ++k) { int nr = cc, nc = 3 - rr; rr = nr; cc = nc; }
            out = with_tile(out, rr * 4 + cc, tile_at(b, r * 4 + c));
        }
    return out;
}

int main() {
    init_tables();
    seed_rng(999);
    static ntuple::Network net;

    for (size_t i = 0; i < net.w.size(); ++i)
        net.w[i] = float(((i * 2654435761u) % 20011)) / 10007.0f - 1.0f;

    int fails = 0;

    int sym_fail = 0;
    for (int t = 0; t < 20000; ++t) {
        Board b = 0;
        for (int i = 0; i < 16; ++i)
            if (rand64() % 3) b = with_tile(b, i, int(rand64() % 16));
        float v0 = net.value(b);
        for (int flip = 0; flip < 2; ++flip)
            for (int rot = 0; rot < 4; ++rot) {
                float v = net.value(transform(b, flip, rot));
                if (std::fabs(v - v0) > 1e-3f * (1.0f + std::fabs(v0))) {
                    if (sym_fail++ < 3)
                        std::printf("  FAIL symmetry flip=%d rot=%d: %.6f vs %.6f\n",
                                    flip, rot, v, v0);
                }
            }
    }
    std::printf("symmetry invariance   20000 boards x 8 transforms, %d failures\n", sym_fail);
    fails += sym_fail;

    std::string tmpdir = std::getenv("NTUPLE_TMPDIR") ? std::getenv("NTUPLE_TMPDIR") : ".";
    std::string pathbuf = tmpdir + "/_nt_roundtrip.bin";
    const char* path = pathbuf.c_str();
    if (!net.save(path)) { std::printf("  FAIL save\n"); return 1; }
    static ntuple::Network net2;
    std::string err;
    if (!net2.load(path, &err)) { std::printf("  FAIL load: %s\n", err.c_str()); return 1; }
    int rt_fail = 0;
    for (int t = 0; t < 50000; ++t) {
        Board b = rand64();
        if (net.value(b) != net2.value(b)) ++rt_fail;
    }
    std::printf("save/load round-trip  50000 boards, %d mismatches\n", rt_fail);
    std::remove(path);
    fails += rt_fail;

    int st_fail = 0;
    for (int e = 0; e < 16; ++e) {
        Board b = with_tile(0, 5, e);
        int want = e - ntuple::STAGE_BASE_EXP + 1;
        if (want < 0) want = 0;
        if (want >= ntuple::N_STAGES) want = ntuple::N_STAGES - 1;
        if (ntuple::stage_of(b) != want) {
            std::printf("  FAIL stage_of(2^%d) = %d, want %d\n", e, ntuple::stage_of(b), want);
            ++st_fail;
        }
    }
    std::printf("stage assignment      16 exponents, %d failures\n", st_fail);
    fails += st_fail;

    for (int e = 0; e < 16; ++e) net.update(with_tile(0, 0, e), 0.0f, 0.0f);

    int up_fail = 0;
    double worst = 0;
    for (int t = 0; t < 4000; ++t) {
        Board b = 0;
        if (t % 3 == 0) {
            int e = int(rand64() % 6);
            for (int i = 0; i < 16; ++i) b = with_tile(b, i, e);
        } else {
            for (int i = 0; i < 16; ++i)
                if (rand64() % 2) b = with_tile(b, i, int(rand64() % 12));
        }
        float before = net.value(b);
        float error = 100.0f, alpha = 0.25f;
        net.update(b, error, alpha);
        float after = net.value(b);
        double moved = after - before, want = alpha * error;
        double rel = std::fabs(moved - want) / want;
        if (rel > worst) worst = rel;
        if (rel > 1e-3) {
            if (up_fail++ < 3)
                std::printf("  FAIL update moved %.4f, wanted %.4f (board %016llx)\n",
                            moved, want, (unsigned long long)b);
        }
    }
    std::printf("update step size      4000 updates, %d failures, worst rel err %.2e\n",
                up_fail, worst);
    fails += up_fail;

    std::printf("\n%s\n", fails == 0 ? "ALL NTUPLE CHECKS PASSED" : "NTUPLE FAILURES PRESENT");
    return fails == 0 ? 0 : 1;
}
