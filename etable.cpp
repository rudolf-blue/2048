#include "etable.h"
#include <chrono>
#include <cstdlib>

static std::vector<Board> read_boards(const char* path) {
    std::vector<Board> v;
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    for (Board x; fread(&x, sizeof x, 1, f) == 1;) v.push_back(x);
    fclose(f);
    return v;
}

static double best_p(const double p[4], int* d = nullptr) {
    double b = -1;
    for (int k = 0; k < 4; ++k) if (p[k] > b) { b = p[k]; if (d) *d = k; }
    return b;
}

static int play(const ETable& t, Board b) {
    for (;;) {
        double p[4]; int o[4], d = 0;
        if (!t.lookup(b, p, o)) return 0;
        for (int k = 0; k < 4; ++k) if (o[k] == 1) return 1;
        if (best_p(p, &d) <= 0) return 0;
        b = spawn_tile(apply_move(d, b).board);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: etable build OUT --g G --smax S --fixed \"r,c=exp;...\" --goal r,c [--ranked] [--next FILE] [--threads N]\n"
                                   "       etable probe TABLE BOARDS.bin [--next FILE]\n       etable play TABLE BOARDS.bin [--next FILE] [--n N] [--seed S] [--threads N]\n"); return 1; }
    std::string cmd = argv[1];
    int g = 0, smax = 0, goal = -1, threads = int(std::thread::hardware_concurrency()), n = 10000;
    bool rk = false;
    uint64_t seed = 1;
    const char* nextf = nullptr;
    std::vector<std::pair<int, int>> fx;
    std::vector<const char*> pos;
    for (int i = 2; i < argc; ++i) {
        auto arg = [&](const char* s) { return strcmp(argv[i], s) == 0 && i + 1 < argc; };
        if      (arg("--g"))       g = atoi(argv[++i]);
        else if (arg("--smax"))    smax = atoi(argv[++i]);
        else if (arg("--threads")) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ranked") == 0) rk = true;
        else if (arg("--next"))    nextf = argv[++i];
        else if (arg("--n"))       n = atoi(argv[++i]);
        else if (arg("--seed"))    seed = strtoull(argv[++i], nullptr, 10);
        else if (arg("--goal"))    { int r, c; sscanf(argv[++i], "%d,%d", &r, &c); goal = 4 * r + c; }
        else if (arg("--fixed")) {
            std::string s = argv[++i];
            for (size_t a = 0; a < s.size();) {
                size_t z = s.find(';', a); if (z == std::string::npos) z = s.size();
                int r, c, e;
                if (sscanf(s.c_str() + a, "%d,%d=%d", &r, &c, &e) == 3) fx.push_back({4 * r + c, e});
                a = z + 1;
            }
        }
        else pos.push_back(argv[i]);
    }
    ETable nxt;
    auto link = [&](ETable& t) {
        if (!nextf) { if (t.chained) { fprintf(stderr, "table is chained, pass --next FILE\n"); exit(1); } return; }
        if (cmd != "build" && !t.chained) { fprintf(stderr, "table is not chained, drop --next\n"); exit(1); }
        if (!nxt.load(nextf)) { fprintf(stderr, "cannot load %s (or bad checksum)\n", nextf); exit(1); }
        if (!t.chain(&nxt)) { fprintf(stderr, "%s: walls, free cells or goal tile do not match, cannot chain\n", nextf); exit(1); }
    };
    if (cmd == "build") {
        bool gok = false;
        for (auto& f : fx) gok |= f.first == goal && f.second == g;
        if (pos.size() != 1 || g < 1 || smax < 2 || !gok) { fprintf(stderr, "build: need OUT, --g, --smax, --fixed with the goal cell = g\n"); return 1; }
        ETable t; t.setup(g, smax, goal, fx, rk);
        link(t);
        fprintf(stderr, "g %d smax %d free %d slots %llu (%.2f GB) threads %d\n", g, smax, t.nfree, (unsigned long long)t.n, t.n * 2 / 1e9, threads);
        auto t0 = std::chrono::steady_clock::now();
        t.build(threads);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!t.save(pos[0])) { perror(pos[0]); return 1; }
        fprintf(stderr, "built in %.1fs; empty region P = %.6f\n", sec, t.after(t.base));
        return 0;
    }
    if (pos.size() != 2) { fprintf(stderr, "%s: need TABLE BOARDS.bin\n", cmd.c_str()); return 1; }
    ETable t;
    if (!t.load(pos[0])) { fprintf(stderr, "cannot load %s (or bad checksum)\n", pos[0]); return 1; }
    link(t);
    std::vector<Board> bs = read_boards(pos[1]);
    std::vector<Board> hit;
    int hist[11] = {};
    double sp = 0;
    for (Board b : bs) {
        double p[4];
        if (!t.lookup(b, p)) continue;
        double q = std::max(0.0, best_p(p));
        hit.push_back(b); sp += q; hist[int(q * 10)]++;
    }
    printf("boards %zu matched %zu (%.1f%%) mean best P %.4f\n", bs.size(), hit.size(), 100.0 * hit.size() / std::max<size_t>(1, bs.size()), sp / std::max<size_t>(1, hit.size()));
    if (nextf) printf("chained to %s: mean best P is the chained probability\n", nextf);
    if (cmd == "probe") {
        for (int k = 0; k < 10; ++k) printf("  P %.1f-%.1f %6d\n", k / 10.0, (k + 1) / 10.0, hist[k]);
        printf("  P 1.0     %6d\n", hist[10]);
        return 0;
    }
    if (cmd != "play" || hit.empty()) return hit.empty();
    std::vector<int> win(n);
    std::vector<double> pp(n);
    std::atomic<int> next(0);
    auto work = [&]() {
        for (int i; (i = next++) < n;) {
            Board b = hit[i % hit.size()];
            double p[4]; t.lookup(b, p); pp[i] = std::max(0.0, best_p(p));
            seed_rng(seed * 1000003 + i);
            win[i] = play(t, b);
        }
    };
    std::vector<std::thread> ts;
    for (int k = 0; k < threads; ++k) ts.emplace_back(work);
    for (auto& x : ts) x.join();
    double w = 0, mp = 0, var = 0;
    for (int i = 0; i < n; ++i) { w += win[i]; mp += pp[i]; var += pp[i] * (1 - pp[i]); }
    w /= n; mp /= n;
    double se = sqrt(var) / n;
    if (nextf) {
        printf("play %d: reached goal %.4f, mean chained P of those starts %.4f (no diff: reach rate is not the chained P)\n", n, w, mp);
        return 0;
    }
    printf("play %d: success %.4f +- %.4f, mean P of those starts %.4f, diff %.1f se\n", n, w, se, mp, se > 0 ? (w - mp) / se : 0.0);
    return 0;
}
