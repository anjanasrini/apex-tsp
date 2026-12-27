// Euclidean TSP heuristic (original code): the tsp6 engine (array 2-level list, LK with
// Mak-Morton moves + depth margin, geometric double-bridge kicks) wrapped as an Engine object and
// run on T geometric parts of the plane in parallel. Outside each part, the tour becomes fixed
// edges; parts are re-cut along a rotating line every epoch; results are validated and applied
// in a fixed order, so runs are deterministic for a fixed epoch count.
// Usage: [env options] ./tsp7 input.tsp seconds [seed] [out.tour] [init.tour]
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_thread_num() { return 0; }
static inline int omp_get_max_threads() { return 1; }
static inline int omp_get_num_threads() { return 1; }
#endif
using namespace std;
// distance rounding: TSPLIB EUC_2D (nearest) or CEIL_2D (round up), chosen from the file header
static bool gCeil = false;
static inline int DR(double s) { return gCeil ? (int)ceil(s) : (int)(s + 0.5); }

static int n, K = 8;
static vector<double> X, Y;
static vector<int> nb;          // n*K neighbour lists
static vector<int> nbd;         // cached candidate distances
static vector<int> qnb;         // n*8 kick neighbours (2 nearest per quadrant), -1 padded (KICKQ)
static int gKickQ = 0, gKqp = 50, gSegPct = 0; static double gArmP = 0.5; static bool gArmAuto = true;
static void buildQuad(int Kq) {
    double mnx = *min_element(X.begin(), X.end()), mxx = *max_element(X.begin(), X.end());
    double mny = *min_element(Y.begin(), Y.end()), mxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0));
    double cw = max(mxx - mnx, 1e-9) / G * 1.000001, ch = max(mxy - mny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - mnx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - mny) / ch)); };
    for (int i = 0; i < n; i++) cell[cy(i) * G + cx(i)].push_back(i);
    qnb.assign((size_t)n * 4 * Kq, -1);
    vector<pair<double,int>> q[4];
    for (int i = 0; i < n; i++) {
        int x0 = cx(i), y0 = cy(i); for (auto& v : q) v.clear();
        for (int r = 0; r <= min(G, 60); r++) {
            for (int yy = y0 - r; yy <= y0 + r; yy++) for (int xx = x0 - r; xx <= x0 + r; xx++) {
                if (max(abs(yy - y0), abs(xx - x0)) != r || xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                for (int j : cell[yy * G + xx]) if (j != i) {
                    double dx = X[j] - X[i], dy = Y[j] - Y[i];
                    int k = (dx > 0 && dy >= 0) ? 0 : (dx <= 0 && dy > 0) ? 1 : (dx < 0 && dy <= 0) ? 2 : 3;
                    q[k].push_back({dx * dx + dy * dy, j});
                }
            }
            double lim = r * min(cw, ch); bool done = true;
            for (auto& v : q) { if ((int)v.size() < Kq) { done = false; break; } nth_element(v.begin(), v.begin() + Kq - 1, v.end()); if (v[Kq-1].first > lim * lim) { done = false; break; } }
            if (done) break;
        }
        int c = 0;
        for (auto& v : q) { int m = min((int)v.size(), Kq); partial_sort(v.begin(), v.begin() + m, v.end()); for (int k = 0; k < m; k++) qnb[(size_t)i * 4 * Kq + c++] = v[k].second; }
    }
}
static vector<int> tour, pos;
static mt19937_64 rng;

static vector<array<double,2>> P;   // packed coordinates (one cache line per lookup)
static inline int D(int a, int b) {
    double dx = P[a][0] - P[b][0], dy = P[a][1] - P[b][1];
    return DR(sqrt(dx * dx + dy * dy));
}
// ---------- neighbour lists via uniform grid ----------
static void buildNeighbours() {
    double minx = *min_element(X.begin(), X.end()), maxx = *max_element(X.begin(), X.end());
    double miny = *min_element(Y.begin(), Y.end()), maxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0));
    double cw = max(maxx - minx, 1e-9) / G * 1.000001, ch = max(maxy - miny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - minx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - miny) / ch)); };
    for (int i = 0; i < n; i++) cell[cy(i) * G + cx(i)].push_back(i);
    nb.assign((size_t)n * K, 0);
    vector<pair<double,int>> cand;
    for (int i = 0; i < n; i++) {
        int x0 = cx(i), y0 = cy(i);
        cand.clear();
        for (int r = 0;; r++) {
            for (int yy = y0 - r; yy <= y0 + r; yy++)
                for (int xx = x0 - r; xx <= x0 + r; xx++) {
                    if (max(abs(yy - y0), abs(xx - x0)) != r) continue;
                    if (xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                    for (int j : cell[yy * G + xx]) if (j != i) {
                        double dx = X[i] - X[j], dy = Y[i] - Y[j];
                        cand.push_back({dx * dx + dy * dy, j});
                    }
                }
            if ((int)cand.size() >= K) {
                nth_element(cand.begin(), cand.begin() + K - 1, cand.end());
                double lim = r * min(cw, ch);
                if (cand[K - 1].first <= lim * lim || r > G) break;
            }
            if (r > G) break;
        }
        partial_sort(cand.begin(), cand.begin() + min((int)cand.size(), K), cand.end());
        for (int k = 0; k < K; k++) nb[(size_t)i * K + k] = cand[k].second;
    }
}

// ---------- greedy edge construction ----------
static void greedyTour() {
    vector<tuple<int,int,int>> E;
    E.reserve((size_t)n * K);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < K; k++) { int j = nb[(size_t)i * K + k]; if (i < j) E.emplace_back(D(i, j), i, j); }
    sort(E.begin(), E.end());
    vector<int> uf(n), deg(n, 0);
    iota(uf.begin(), uf.end(), 0);
    function<int(int)> f = [&](int x) { while (uf[x] != x) x = uf[x] = uf[uf[x]]; return x; };
    vector<array<int,2>> adj(n, {-1, -1});
    for (auto& [d, a, b] : E) {
        if (deg[a] >= 2 || deg[b] >= 2) continue;
        int ra = f(a), rb = f(b);
        if (ra == rb) continue;
        uf[ra] = rb;
        adj[a][deg[a]++] = b; adj[b][deg[b]++] = a;
    }
    // join fragments by nearest free endpoint (grid search over endpoints)
    vector<char> used(n, 0);
    vector<int> endpoints;
    for (int i = 0; i < n; i++) if (deg[i] < 2) endpoints.push_back(i);
    double minx = *min_element(X.begin(), X.end()), maxx = *max_element(X.begin(), X.end());
    double miny = *min_element(Y.begin(), Y.end()), maxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(endpoints.size() / 2.0 + 1));
    double cw = max(maxx - minx, 1e-9) / G * 1.000001, ch = max(maxy - miny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - minx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - miny) / ch)); };
    for (int e : endpoints) cell[cy(e) * G + cx(e)].push_back(e);
    auto walk = [&](int start) {   // walk a fragment from an endpoint, appending to tour
        int prev = -1, cur = start;
        while (true) {
            tour.push_back(cur); used[cur] = 1;
            int nx = -1;
            for (int t = 0; t < deg[cur]; t++) if (adj[cur][t] != prev && !used[adj[cur][t]]) nx = adj[cur][t];
            if (nx < 0) return cur;
            prev = cur; cur = nx;
        }
    };
    tour.clear();
    int start = endpoints.empty() ? 0 : endpoints[0];
    int last = walk(start);
    while ((int)tour.size() < n) {
        int x0 = cx(last), y0 = cy(last), best = -1; double bd = 1e300;
        for (int r = 0; r <= G; r++) {
            for (int yy = y0 - r; yy <= y0 + r; yy++)
                for (int xx = x0 - r; xx <= x0 + r; xx++) {
                    if (max(abs(yy - y0), abs(xx - x0)) != r) continue;
                    if (xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                    auto& c = cell[yy * G + xx];
                    for (size_t t = 0; t < c.size();) {
                        if (used[c[t]]) { c[t] = c.back(); c.pop_back(); continue; }
                        double dx = X[last] - X[c[t]], dy = Y[last] - Y[c[t]], d = dx * dx + dy * dy;
                        if (d < bd) { bd = d; best = c[t]; }
                        t++;
                    }
                }
            double lim = r * min(cw, ch);
            if (best >= 0 && bd <= lim * lim) break;
        }
        last = walk(best);
    }
    pos.assign(n, 0);
    for (int i = 0; i < n; i++) pos[tour[i]] = i;
}


// ======================= Engine (one per part, no shared mutable state) =======================
struct Engine {
    int n = 0, K = 8;
    vector<array<double,2>> P;            // local coordinates
    vector<int> nb, nbd, nbCnt;           // local candidates (-1 padded), cached distances, counts
    int segPct = 0; vector<int> kb, kbCnt; int KB = 0, KQP = 50; double armP = 0.5; int lastArm = 0; double armSum[2] = {0, 0}, armTime[2] = {0, 0}; long long armCnt[2] = {0, 0};    // kick neighbours (local), optional; % of walk steps on them
    vector<int> fx0, fx1;                 // fixed partners (local ids or -1)
    mt19937_64 rng;
    double SF = 0.5, SM = 2.0;
    vector<int> segsBuf, idsBuf;
    static constexpr int BIGC = 1000000000;
    inline bool isFixed(int a, int b) const { return fx0[a] == b || fx1[a] == b; }
    inline int D(int a, int b) const {
        if (isFixed(a, b)) return -BIGC;
        double dx = P[a][0] - P[b][0], dy = P[a][1] - P[b][1];
        return DR(sqrt(dx * dx + dy * dy));
    }
    // ---------- array 2-level doubly-linked list (after Fredman, Johnson, McGeoch, Ostheimer 1995) ----------
    // Original implementation. Each city has physical next/prev pointers, a parent segment and a
    // sequence id; ids increase along `cn` inside a segment. A segment's reverse bit says whether
    // its base direction follows cp (reversed) or cn. Base order = segments by rank, each read in
    // its base direction; the semantic tour is the base order, or its reverse when G is set.
    //  - moving a city between adjacent segments never changes the tour: only parent/id change
    //    (and its two pointers swap if the segments' orientations differ)
    //  - reversing a run of whole segments flips their bits, renumbers their ranks and relinks only
    //    the two outer boundaries
    vector<int> cn, cp, par, cid;
    vector<int> sFirst, sLast, sRank, sSize, rankSeg;
    vector<char> sRev;
    int NS = 0, segTarget = 1, maxP = 4;
    bool G = false;
    long long nRebuild = 0;
    bool balMode = true; int mergeCap = 0;   // kept for CLI compatibility

    inline int baseNext(int a) { return sRev[par[a]] ? cp[a] : cn[a]; }
    inline int basePrev(int a) { return sRev[par[a]] ? cn[a] : cp[a]; }
    inline void setBN(int a, int b) { if (sRev[par[a]]) cp[a] = b; else cn[a] = b; }
    inline void setBP(int b, int a) { if (sRev[par[b]]) cn[b] = a; else cp[b] = a; }
    inline void linkAB(int a, int b) { setBN(a, b); setBP(b, a); }
    inline int bFirst(int s) { return sRev[s] ? sLast[s] : sFirst[s]; }
    inline int bLast(int s) { return sRev[s] ? sFirst[s] : sLast[s]; }
    inline int succ(int c) { return G ? basePrev(c) : baseNext(c); }
    inline int pred(int c) { return G ? baseNext(c) : basePrev(c); }
    inline long long baseKey(int a) {
        int s = par[a];
        return ((long long)sRank[s] << 32) + (sRev[s] ? -(long long)cid[a] : (long long)cid[a]) + (1LL << 31);
    }
    inline bool betweenBase(int a, int b, int c) {
        long long ka = baseKey(a), kb = baseKey(b), kc = baseKey(c);
        if (ka <= kc) return ka <= kb && kb <= kc;
        return kb >= ka || kb <= kc;
    }
    inline bool between(int a, int b, int c) { return G ? betweenBase(c, b, a) : betweenBase(a, b, c); }
    inline int baseIdx(int c) { int s = par[c]; return sRev[s] ? cid[sLast[s]] - cid[c] : cid[c] - cid[sFirst[s]]; }
    inline int nextSeg(int s) { int r = sRank[s] + 1; return rankSeg[r == NS ? 0 : r]; }
    inline int prevSeg(int s) { int r = sRank[s]; return rankSeg[r == 0 ? NS - 1 : r - 1]; }

    void buildList(const vector<int>& seq) {   // seq = semantic tour; sets G=false
        segTarget = max(8, (int)(SF * sqrt((double)n)));
        NS = (n + segTarget - 1) / segTarget;
        maxP = (int)(SM * NS) + 4;
        cn.assign(n, 0); cp.assign(n, 0); par.assign(n, 0); cid.assign(n, 0);
        sFirst.assign(NS, 0); sLast.assign(NS, 0); sRank.assign(NS, 0); sSize.assign(NS, 0); rankSeg.assign(NS, 0); sRev.assign(NS, 0);
        for (int i = 0; i < n; i++) {
            int c = seq[i], s = i / segTarget;
            cn[c] = seq[(i + 1) % n]; cp[c] = seq[(i + n - 1) % n];
            par[c] = s; cid[c] = i % segTarget; sSize[s]++;
            if (i % segTarget == 0) sFirst[s] = c;
            sLast[s] = c;
        }
        for (int s = 0; s < NS; s++) { sRank[s] = s; rankSeg[s] = s; }
        G = false;
    }
    void rebuild() {
        nRebuild++;
        vector<int> seq; seq.reserve(n);
        int c = bFirst(rankSeg[0]);
        for (int i = 0; i < n; i++) { seq.push_back(c); c = baseNext(c); }
        bool g = G; buildList(seq); G = g;
    }

    int bigSeg[8], nBig = 0;
    inline void noteBig(int s) { if (sSize[s] > 2 * segTarget && nBig < 8) bigSeg[nBig++] = s; }
    vector<int> tmpL;
    // move the first `a` cities (base order) of s to the base end of p (= prevSeg(s))
    void moveFrontToPrev(int s, int a, int p) {
        tmpL.clear(); int c = bFirst(s);
        for (int j = 0; j < a; j++) { tmpL.push_back(c); c = baseNext(c); }
        int newFirst = c;
        bool sw = sRev[s] != sRev[p];
        for (int u : tmpL) {
            if (sw) swap(cn[u], cp[u]);
            par[u] = p;
            if (!sRev[p]) { cid[u] = cid[sLast[p]] + 1; sLast[p] = u; }
            else { cid[u] = cid[sFirst[p]] - 1; sFirst[p] = u; }
        }
        if (!sRev[s]) sFirst[s] = newFirst; else sLast[s] = newFirst;
        sSize[s] -= a; sSize[p] += a; noteBig(p);
    }
    // move cities x..bLast(s) (base order) to the base front of q (= nextSeg(s))
    void moveBackToNext(int s, int x, int q) {
        int newLast = basePrev(x);
        tmpL.clear(); int c = x, e = bLast(s);
        while (true) { tmpL.push_back(c); if (c == e) break; c = baseNext(c); }
        bool sw = sRev[s] != sRev[q];
        for (int j = (int)tmpL.size() - 1; j >= 0; j--) {
            int u = tmpL[j];
            if (sw) swap(cn[u], cp[u]);
            par[u] = q;
            if (!sRev[q]) { cid[u] = cid[sFirst[q]] - 1; sFirst[q] = u; }
            else { cid[u] = cid[sLast[q]] + 1; sLast[q] = u; }
        }
        if (!sRev[s]) sLast[s] = newLast; else sFirst[s] = newLast;
        int b = tmpL.size(); sSize[s] -= b; sSize[q] += b; noteBig(q);
    }
    void splitBefore(int x) {          // make x the base-first city of its segment
        int s = par[x]; int bi = baseIdx(x); if (bi == 0) return;
        if (bi <= sSize[s] - bi) moveFrontToPrev(s, bi, prevSeg(s));
        else moveBackToNext(s, x, nextSeg(s));
    }
    void splitAfter(int y, int x) {    // make y base-last of its segment, keeping x base-first of its own
        int s = par[y]; int bi = baseIdx(y), sz = sSize[s]; if (bi == sz - 1) return;
        int sx = par[x];
        bool okA = sx != s, okB = nextSeg(s) != sx;
        bool chooseA = (bi + 1 <= sz - 1 - bi);
        if (chooseA && !okA) chooseA = false;
        if (!chooseA && !okB) chooseA = true;
        if (chooseA) moveFrontToPrev(s, bi + 1, prevSeg(s));
        else moveBackToNext(s, baseNext(y), nextSeg(s));
    }
    // split an oversized segment: its base-back half becomes a new segment right after it
    void splitBig(int s) {
        if (sSize[s] <= 2 * segTarget) return;
        int half = sSize[s] / 2, mid = bFirst(s);
        for (int j = 0; j < sSize[s] - half; j++) mid = baseNext(mid);   // mid starts the back half
        int t = sFirst.size();
        sFirst.push_back(0); sLast.push_back(0); sRank.push_back(0); sSize.push_back(0); sRev.push_back(sRev[s]);
        int newLastS = basePrev(mid), oldBLast = bLast(s);
        int c = mid; int cnt = 0;
        while (true) { par[c] = t; cnt++; if (c == oldBLast) break; c = baseNext(c); }
        if (!sRev[s]) { sFirst[t] = mid; sLast[t] = sLast[s]; sLast[s] = newLastS; }
        else { sLast[t] = mid; sFirst[t] = sFirst[s]; sFirst[s] = newLastS; }
        sSize[t] = cnt; sSize[s] -= cnt;
        int r = sRank[s] + 1;
        rankSeg.insert(rankSeg.begin() + r, t); NS++;
        for (int q = r; q < NS; q++) sRank[rankSeg[q]] = q;
    }
    // reverse k whole segments starting at rank r1 (base order)
    void reverseRun(int r1, int k) {
        int S1 = rankSeg[r1], Sk = rankSeg[(r1 + k - 1) % NS];
        int l = basePrev(bFirst(S1)), r = baseNext(bLast(Sk));
        auto& segs = segsBuf; segs.resize(k);
        for (int j = 0; j < k; j++) segs[j] = rankSeg[(r1 + j) % NS];
        for (int j = 0; j < k; j++) {
            int sg = segs[j]; sRev[sg] ^= 1;
            int nr = (r1 + k - 1 - j) % NS; sRank[sg] = nr; rankSeg[nr] = sg;
        }
        linkAB(l, bFirst(Sk));
        linkAB(bLast(S1), r);
    }
    // reverse a short base path x..y lying inside one segment
    void inSegReverse(int x, int y) {
        int l = basePrev(x), r = baseNext(y), s = par[x];
        tmpL.clear(); int c = x;
        while (true) { tmpL.push_back(c); if (c == y) break; c = baseNext(c); }
        int len = tmpL.size();
        auto& ids = idsBuf; ids.resize(len);
        for (int j = 0; j < len; j++) ids[j] = cid[tmpL[j]];
        for (int j = 0; j < len; j++) { int u = tmpL[j]; cid[u] = ids[len - 1 - j]; swap(cn[u], cp[u]); }
        if (sFirst[s] == x) sFirst[s] = y; else if (sFirst[s] == y) sFirst[s] = x;
        if (sLast[s] == x) sLast[s] = y; else if (sLast[s] == y) sLast[s] = x;
        linkAB(l, y); linkAB(x, r);
    }
    // reverse the base path x..y
    void baseReverse(int x, int y) {
        if (x == y) return;
        if (par[x] == par[y] && baseIdx(x) <= baseIdx(y) && baseIdx(y) - baseIdx(x) + 1 <= 3 * segTarget / 4 && baseIdx(y) - baseIdx(x) + 1 < n - 1) {
            inSegReverse(x, y); return;
        }
        splitBefore(x); splitAfter(y, x);
        int r1 = sRank[par[x]], r2 = sRank[par[y]];
        int k = (r2 - r1 + NS) % NS + 1;
        if (2 * k > NS) { int len = NS - k; if (len > 0) reverseRun((r2 + 1) % NS, len); G = !G; }
        else reverseRun(r1, k);
        for (int j = 0; j < nBig; j++) splitBig(bigSeg[j]);
        nBig = 0;
        if (NS > maxP) rebuild();
    }

    // ---------- logged semantic operations ----------
    vector<array<int,2>> undoLog;   // {a,b}: reversed path a..b ; {-1,-1}: orientation toggle
    bool logging = false;
    void reversePath(int a, int b) {           // reverse semantic path a..b
        if (a == b) return;
        if (G) baseReverse(b, a); else baseReverse(a, b);
        if (logging) undoLog.push_back({a, b});
    }
    inline void toggleRev() { G = !G; if (logging) undoLog.push_back({-1, -1}); }
    void undoAll() {
        for (size_t t = undoLog.size(); t-- > 0;) {
            auto e = undoLog[t];
            if (e[0] < 0) G = !G;
            else { if (G) baseReverse(e[0], e[1]); else baseReverse(e[1], e[0]); }  // path now b..a
        }
        undoLog.clear();
    }

    // ---------- local search ----------
    vector<int> q; vector<char> inQ; size_t qh = 0;
    inline void push(int c) { if (!inQ[c]) { inQ[c] = 1; q.push_back(c); } }

    // move segment s1..s2 between adjacent cc->dd (dd = succ(cc)); insRev = insert reversed
    void moveSegment(int s1, int s2, int cc, int dd, bool insRev) {
        int nx = succ(s2);
        reversePath(s1, cc);          // p S X d -> p X^r S^r d
        reversePath(cc, nx);          //         -> p X S^r d
        if (!insRev) reversePath(s2, s1);
    }

    // ---------- Lin-Kernighan flip chain with Mak-Morton moves (O(sqrt n) per flip) ----------
    // Chain state: open edge (base, end) with end = succ(base). Standard step extends from `end`;
    // a Mak-Morton step extends from `base` (done by flipping orientation and swapping roles).
    struct Step { int kind, a, b; };            // kind 0: flip (undo reversePath(a,b)); kind 1: orientation toggle
    vector<Step> steps;
    vector<array<int,2>> added;
    long long lkBest; size_t lkBestLen;
    int lkSlack = 0, markLevel = 0;
    bool noOr = false;
    int altB = 0;
    int LK_DEPTH = 50, LK_B0 = 5, LK_B1 = 3, LK_B2 = 1, LK_B3 = 1;
    bool useMM = true;
    inline bool isAdded(int u, int v) {
        for (auto& e : added) if ((e[0] == u && e[1] == v) || (e[0] == v && e[1] == u)) return true;
        return false;
    }
    void undoStep() {
        Step s = steps.back(); steps.pop_back();
        if (s.kind == 0) reversePath(s.a, s.b); else toggleRev();
    }
    void lkSearch(int level, int base, int end, long long Gn) {
        struct Cd { long long val; int t3, t4; bool mm; };
        Cd cs[64]; int mm = 0;
        for (int side = 0; side < (useMM ? 2 : 1); side++) {
            int t1 = side == 0 ? base : end, t2 = side == 0 ? end : base;   // MM: roles swapped
            for (int k = 0; k < K; k++) {
                int t3 = nb[(size_t)t2 * K + k]; if (t3 < 0) break;
                long long g = Gn - nbd[(size_t)t2 * K + k];
                if (g <= (long long)level * lkSlack) break;   // deeper chains must keep a growing margin
                if (t3 == t1 || t3 == t2) continue;
                int t4 = side == 0 ? pred(t3) : succ(t3);   // pred in the (possibly flipped) orientation
                if (t4 == t2 || isAdded(t3, t4) || isFixed(t3, t4)) continue;
                cs[mm++] = {g + D(t3, t4), t3, t4, side == 1};
            }
        }
        sort(cs, cs + mm, [](const Cd& x, const Cd& y) { return x.val > y.val || (x.val == y.val && (x.t3 < y.t3 || (x.t3 == y.t3 && x.mm < y.mm))); });
        int breadth = level == 0 ? LK_B0 : level == 1 ? LK_B1 : level == 2 ? LK_B2 : level == 3 ? LK_B3 : 1;
        for (int c = 0; c < mm && c < breadth; c++) {
            int t3 = cs[c].t3, t4 = cs[c].t4, t1 = base, t2 = end;
            size_t mark = steps.size();
            if (cs[c].mm) { toggleRev(); steps.push_back({1, 0, 0}); swap(t1, t2); }   // now succ(t1) = t2
            reversePath(t2, t4);                      // t1 t2..t4 t3 -> t1 t4..t2 t3
            steps.push_back({0, t4, t2}); added.push_back({t2, t3});
            long long close = cs[c].val - D(t1, t4);
            if (close > lkBest) { lkBest = close; lkBestLen = steps.size(); }
            if (level + 1 < LK_DEPTH) lkSearch(level + 1, t1, t4, cs[c].val);
            if (lkBest > 0) return;
            while (steps.size() > mark) undoStep();
            added.pop_back();
        }
        // Alternate first step (t4 = succ(t3)): not closable as a 2-opt, so pick t5 on t2..t3 and t6
        // next to it, which gives a valid sequential 3-exchange; apply it and continue LK from (t1,t6).
        if (level == 0 && altB > 0 && lkBest <= 0) {
            int t1 = base, t2 = end;
            struct Ad { long long val; int t3, t4, t5, t6, w; };
            Ad as[512]; int na = 0;
            for (int k3 = 0; k3 < K; k3++) {
                int t3 = nb[(size_t)t2 * K + k3]; if (t3 < 0) break;
                long long g1 = Gn - nbd[(size_t)t2 * K + k3];
                if (g1 <= 0) break;
                if (t3 == t1 || t3 == t2 || t3 == succ(t2)) continue;
                int t4 = succ(t3); if (t4 == t1 || isFixed(t3, t4)) continue;
                long long g1b = g1 + D(t3, t4);
                for (int k5 = 0; k5 < K; k5++) {
                    int t5 = nb[(size_t)t4 * K + k5]; if (t5 < 0) break;
                    long long g2 = g1b - nbd[(size_t)t4 * K + k5];
                    if (g2 <= lkSlack) break;
                    if (t5 == t1 || t5 == t2 || t5 == t3 || t5 == t4) continue;
                    if (!between(t2, t5, t3)) continue;
                    for (int w = 0; w < 2; w++) {
                        int t6 = w == 0 ? succ(t5) : pred(t5);
                        if (w == 0 && t5 == t3) continue;
                        if (w == 1 && t5 == t2) continue;
                        if (isFixed(t5, t6)) continue;
                        if (na < 512) as[na++] = {g2 + D(t5, t6), t3, t4, t5, t6, w};
                    }
                }
            }
            sort(as, as + na, [](const Ad& x, const Ad& y) { return x.val > y.val || (x.val == y.val && (x.t3 < y.t3 || (x.t3 == y.t3 && (x.t5 < y.t5 || (x.t5 == y.t5 && x.w < y.w))))); });
            for (int c = 0; c < na && c < altB; c++) {
                Ad A = as[c];
                size_t mark = steps.size();
                auto rp = [&](int a, int b) { reversePath(a, b); steps.push_back({0, b, a}); };
                if (A.w == 0) { rp(t2, A.t3); rp(A.t3, A.t6); rp(A.t5, t2); }
                else { rp(t2, A.t6); rp(A.t5, A.t3); }
                bool ok = true;
                if (succ(t1) != A.t6) { if (pred(t1) == A.t6) { toggleRev(); steps.push_back({1, 0, 0}); } else ok = false; }
                if (ok) {
                    added.push_back({t2, A.t3}); added.push_back({A.t4, A.t5});
                    long long close = A.val - D(A.t6, t1);
                    if (close > lkBest) { lkBest = close; lkBestLen = steps.size(); }
                    if (3 < LK_DEPTH) lkSearch(3, t1, A.t6, A.val);
                    if (lkBest > 0) return;
                    added.pop_back(); added.pop_back();
                }
                while (steps.size() > mark) undoStep();
            }
        }
    }
    long long lkFrom(int t1) {
        int t2 = succ(t1);
        lkBest = 0; lkBestLen = 0; steps.clear(); added.clear();
        lkSearch(0, t1, t2, D(t1, t2));
        if (lkBest <= 0) return 0;
        while (steps.size() > lkBestLen) undoStep();
        push(t1); push(t2);
        for (auto& s : steps) if (s.kind == 0) { push(s.a); push(s.b); }
        for (auto& e : added) { push(e[0]); push(e[1]); }
        return lkBest;
    }

    // ---------- sequential 3-opt, evaluate-then-apply (covers the t4 = succ(t3) moves) ----------
    long long threeOptFrom(int t1) {
        int t2 = succ(t1);
        long long d12 = D(t1, t2), best = 0; int bt[7] = {0}, bType = -1;
        for (int k3 = 0; k3 < K; k3++) {
            int t3 = nb[(size_t)t2 * K + k3]; if (t3 < 0) break;
            long long g1 = d12 - D(t2, t3);
            if (g1 <= 0) break;
            if (t3 == t1 || t3 == succ(t2)) continue;
            int t4 = succ(t3);
            if (t4 == t1 || isFixed(t3, t4)) continue;
            long long g1b = g1 + D(t3, t4);
            for (int k5 = 0; k5 < K; k5++) {
                int t5 = nb[(size_t)t4 * K + k5]; if (t5 < 0) break;
                long long g2 = g1b - D(t4, t5);
                if (g2 <= 0) break;
                if (t5 == t1 || t5 == t2 || t5 == t3 || t5 == t4) continue;
                if (!between(t2, t5, t3)) continue;
                for (int w = 0; w < 2; w++) {
                    int t6 = w == 0 ? succ(t5) : pred(t5);
                    if (w == 0 && t5 == t3) continue;
                    if (w == 1 && t5 == t2) continue;
                    if (isFixed(t5, t6)) continue;
                    long long g = g2 + D(t5, t6) - D(t6, t1);
                    if (g > best) { best = g; bType = w; bt[1]=t1; bt[2]=t2; bt[3]=t3; bt[4]=t4; bt[5]=t5; bt[6]=t6; }
                }
            }
        }
        if (best <= 0) return 0;
        int a2=bt[2],a3=bt[3],a5=bt[5],a6=bt[6];
        if (bType == 0) { reversePath(a2, a3); reversePath(a3, a6); reversePath(a5, a2); }  // A B -> B A
        else { reversePath(a2, a6); reversePath(a5, a3); }                                   // A B -> A^r B^r
        for (int i = 1; i <= 6; i++) push(bt[i]);
        return best;
    }
    bool use3 = true;

    inline bool isFixedEdge(int a, int b) const { return isFixed(a, b); }
    // ===================== sequential k-opt submoves (LKH-style; original implementation) =====================
    // Design follows Helsgaun, "General k-opt submoves for the Lin-Kernighan TSP heuristic" (2009):
    //  * a move is t1..t2k: removed edges (t1,t2),(t3,t4),..; added edges (t2,t3),..,(t2k,t1)
    //  * t(2i+1) comes from the candidates of t(2i); positive partial gain; t(2i+2) is either neighbour
    //  * feasibility (single tour) is tested without flipping: sort removed edges by tour position,
    //    then walk the k remaining segments through the added edges, O(k log k)
    //  * the first gainful feasible move is executed as a few reversals (shortest reversal sequence
    //    of the signed segment permutation, found by a tiny BFS)
    //  * if no gainful move exists, the best non-gainful feasible k-move is applied and the search
    //    continues from (t1, t2k) - a chain of submoves - and is rolled back if the chain fails.
    // Requires: n, K, nb, nbd, D, succ, pred, baseKey, G, reversePath, push, isFixedEdge.

    int KOPT = 5, KCHAIN = 3;
    bool kLazy = false;
    int KTOP = 64;
    struct KTopE { long long g; int k; int t[16]; };
    KTopE kTop[64]; int kTopN = 0;
    int kT[16];
    int kEa[8], kEb[8]; long long kEk[8];   // current move: removed edge j as (a, b = succ(a)) with key
    long long kBestG; int kBestT[16]; int kBestLevel;
    vector<array<int,2>> kChainAdded;       // edges added by earlier submoves of the chain
    vector<array<int,2>> kChainLog;         // reversals done by the chain (for rollback)
    bool kChaining = false;
    long long kMoves = 0, kEvals = 0;

    inline long long semKey(int x) { return G ? -baseKey(x) : baseKey(x); }
    inline bool kIsChainAdded(int u, int v) {
        for (auto& e : kChainAdded) if ((e[0] == u && e[1] == v) || (e[0] == v && e[1] == u)) return true;
        return false;
    }
    inline bool kInT(int x, int upto) { for (int i = 1; i <= upto; i++) if (kT[i] == x) return true; return false; }

    // feasibility of the k-move in t[1..2k]; if ok and ord != null, ord receives the new segment order:
    // ord[j] = segment index (0..k-1), sgn[j] = +1 forward / -1 reversed, starting with segment 0 forward.
    // segA/segB receive each segment's first/last city (current semantic orientation).
    int kSegA[16], kSegB[16], kOrd[16], kSgn[16];
    bool kFeasible(int k, const int* t, bool fill) {
        struct RE { long long key; int a, b; } E[8];
        for (int j = 0; j < k; j++) {
            int u = t[2 * j + 1], v = t[2 * j + 2];
            if (succ(u) == v) E[j] = {semKey(u), u, v};
            else if (succ(v) == u) E[j] = {semKey(v), v, u};
            else return false;                         // not a tour edge (should not happen)
        }
        sort(E, E + k, [](const RE& x, const RE& y) { return x.key < y.key; });
        for (int j = 1; j < k; j++) if (E[j].a == E[j - 1].a) return false;   // duplicate removed edge
        // segments: S_j = E[j].b .. E[j+1].a  (semantic forward)
        int sA[8], sB[8];
        for (int j = 0; j < k; j++) { sA[j] = E[j].b; sB[j] = E[(j + 1) % k].a; }
        // endpoint slots: 2j = start (sA[j]), 2j+1 = end (sB[j]); connect slots by added edges
        int slotCity[16], partner[16]; bool used[16];
        for (int j = 0; j < k; j++) { slotCity[2 * j] = sA[j]; slotCity[2 * j + 1] = sB[j]; }
        for (int s = 0; s < 2 * k; s++) { partner[s] = -1; used[s] = false; }
        for (int j = 0; j < k; j++) {
            int x = t[2 * j + 2], y = t[(2 * j + 3) <= 2 * k ? 2 * j + 3 : 1];
            int sx = -1, sy = -1;
            for (int s = 0; s < 2 * k; s++) if (!used[s] && slotCity[s] == x) { sx = s; break; }
            if (sx < 0) return false; used[sx] = true;
            for (int s = 0; s < 2 * k; s++) if (!used[s] && slotCity[s] == y) { sy = s; break; }
            if (sy < 0) return false; used[sy] = true;
            partner[sx] = sy; partner[sy] = sx;
        }
        // walk from the start of segment 0, forward
        int cnt = 0, slot = 0;
        while (true) {
            int seg = slot / 2; bool fwd = (slot % 2 == 0);
            if (fill) { kOrd[cnt] = seg; kSgn[cnt] = fwd ? 1 : -1; }
            cnt++;
            int exitSlot = fwd ? slot + 1 : slot - 1;
            int nxt = partner[exitSlot];
            if (nxt < 0) return false;
            if (nxt == 0) break;
            if (cnt > k) return false;
            slot = nxt;
        }
        if (cnt != k) return false;
        if (fill) for (int j = 0; j < k; j++) { kSegA[j] = sA[j]; kSegB[j] = sB[j]; }
        return true;
    }


    // fast feasibility for the current move kT (uses cached edge orientation / keys)
    bool kFeasibleCur(int k, bool fill) {
        struct RE { long long key; int a, b; } E[8];
        for (int j = 0; j < k; j++) E[j] = {kEk[j], kEa[j], kEb[j]};
        for (int i = 1; i < k; i++) { RE x = E[i]; int j = i - 1; while (j >= 0 && E[j].key > x.key) { E[j + 1] = E[j]; j--; } E[j + 1] = x; }
        for (int j = 1; j < k; j++) if (E[j].a == E[j - 1].a) return false;
        int sA[8], sB[8];
        for (int j = 0; j < k; j++) { sA[j] = E[j].b; sB[j] = E[(j + 1) % k].a; }
        int slotCity[16], partner[16]; bool used[16];
        for (int j = 0; j < k; j++) { slotCity[2 * j] = sA[j]; slotCity[2 * j + 1] = sB[j]; }
        for (int q = 0; q < 2 * k; q++) { partner[q] = -1; used[q] = false; }
        for (int j = 0; j < k; j++) {
            int x = kT[2 * j + 2], y = kT[(2 * j + 3) <= 2 * k ? 2 * j + 3 : 1], sx = -1, sy = -1;
            for (int q = 0; q < 2 * k; q++) if (!used[q] && slotCity[q] == x) { sx = q; break; }
            if (sx < 0) return false; used[sx] = true;
            for (int q = 0; q < 2 * k; q++) if (!used[q] && slotCity[q] == y) { sy = q; break; }
            if (sy < 0) return false; used[sy] = true;
            partner[sx] = sy; partner[sy] = sx;
        }
        int cnt = 0, slot = 0;
        while (true) {
            int seg = slot / 2; bool fwd = (slot % 2 == 0);
            if (fill) { kOrd[cnt] = seg; kSgn[cnt] = fwd ? 1 : -1; }
            cnt++;
            int nxt = partner[fwd ? slot + 1 : slot - 1];
            if (nxt < 0) return false;
            if (nxt == 0) break;
            if (cnt > k) return false;
            slot = nxt;
        }
        if (cnt != k) return false;
        if (fill) for (int j = 0; j < k; j++) { kSegA[j] = sA[j]; kSegB[j] = sB[j]; }
        return true;
    }
    inline void kRev(int a, int b) { reversePath(a, b); if (kChaining) kChainLog.push_back({a, b}); }

    // execute the feasible move described by kOrd/kSgn/kSegA/kSegB with a shortest reversal sequence
    void kExecute(int k) {
        int m = k - 1;                                  // segments after the anchor segment 0
        if (m <= 0) return;
        // target signed permutation over positions 1..m: values 1..m with sign
        int target[8]; for (int j = 1; j < k; j++) target[j - 1] = kSgn[j] * kOrd[j];
        auto enc = [&](const int* p) { int c = 0; for (int i = 0; i < m; i++) c = c * 16 + (p[i] + 8); return c; };
        int start[8]; for (int i = 0; i < m; i++) start[i] = i + 1;
        int goal = enc(target);
        // BFS tree from the identity over signed permutations of size m, built once per m and cached
        static thread_local unordered_map<int, pair<int,int>> prvTab[9];
        static thread_local bool built[9] = {false};
        if (!built[m]) {
            auto& P = prvTab[m];
            vector<array<int,8>> qs;
            array<int,8> s0{}; for (int i = 0; i < m; i++) s0[i] = start[i];
            P[enc(start)] = {-1, -1}; qs.push_back(s0);
            for (size_t qi = 0; qi < qs.size(); qi++) {
                array<int,8> cur = qs[qi]; int ec = enc(cur.data());
                for (int i = 0; i < m; i++) for (int j = i; j < m; j++) {
                    array<int,8> nx = cur;
                    for (int a = i, b = j; a <= b; a++, b--) { int ta = -cur[b], tb = -cur[a]; nx[a] = ta; nx[b] = tb; }
                    int en = enc(nx.data());
                    if (P.count(en)) continue;
                    P[en] = {ec, i * 8 + j}; qs.push_back(nx);
                }
            }
            built[m] = true;
        }
        auto& prv = prvTab[m];
        if (!prv.count(goal)) return;
        vector<int> ops;
        for (int e = goal; prv[e].first >= 0; e = prv[e].first) ops.push_back(prv[e].second);
        reverse(ops.begin(), ops.end());
        // apply: model the current order of segments 1..m with their current first/last cities
        int segFirst[8], segLast[8], order[8];
        for (int i = 0; i < m; i++) { order[i] = i + 1; segFirst[i + 1] = kSegA[i + 1]; segLast[i + 1] = kSegB[i + 1]; }
        for (int op : ops) {
            int i = op / 8, j = op % 8;
            int a = segFirst[order[i]], b = segLast[order[j]];
            kRev(a, b);
            for (int x = i, y = j; x < y; x++, y--) swap(order[x], order[y]);
            for (int x = i; x <= j; x++) swap(segFirst[order[x]], segLast[order[x]]);
        }
    }


    // ---- general (possibly non-sequential) moves given explicit removed / added edge lists ----
    int gSegA[16], gSegB[16], gOrd[16], gSgn[16], gCyc[16]; long long gAKey[16]; int gK = 0;
    // returns number of cycles (1 = feasible); fills order data when exactly one cycle
    int genCycles(int k, const int (*rem)[2], const int (*add)[2], bool fill) {
        struct RE { long long key; int a, b; } E[16];
        for (int j = 0; j < k; j++) {
            int u = rem[j][0], v = rem[j][1];
            if (succ(u) == v) E[j] = {semKey(u), u, v};
            else if (succ(v) == u) E[j] = {semKey(v), v, u};
            else return -1;
        }
        sort(E, E + k, [](const RE& x, const RE& y) { return x.key < y.key; });
        for (int j = 1; j < k; j++) if (E[j].a == E[j - 1].a) return -1;
        int sA[16], sB[16];
        for (int j = 0; j < k; j++) { sA[j] = E[j].b; sB[j] = E[(j + 1) % k].a; gAKey[j] = E[j].key; }
        gK = k;
        int slotCity[32], partner[32]; bool used[32];
        for (int j = 0; j < k; j++) { slotCity[2 * j] = sA[j]; slotCity[2 * j + 1] = sB[j]; }
        for (int q = 0; q < 2 * k; q++) { partner[q] = -1; used[q] = false; }
        for (int j = 0; j < k; j++) {
            int x = add[j][0], y = add[j][1], sx = -1, sy = -1;
            for (int q = 0; q < 2 * k; q++) if (!used[q] && slotCity[q] == x) { sx = q; break; }
            if (sx < 0) return -1; used[sx] = true;
            for (int q = 0; q < 2 * k; q++) if (!used[q] && slotCity[q] == y) { sy = q; break; }
            if (sy < 0) return -1; used[sy] = true;
            partner[sx] = sy; partner[sy] = sx;
        }
        bool seen[16] = {false}; int cycles = 0;
        for (int st = 0; st < k; st++) {
            if (seen[st]) continue;
            int slot = 2 * st, cnt = 0;
            while (true) {
                int seg = slot / 2; bool fwd = (slot % 2 == 0);
                if (seen[seg]) return -1;
                seen[seg] = true; gCyc[seg] = cycles;
                if (cycles == 0 && fill) { gOrd[cnt] = seg; gSgn[cnt] = fwd ? 1 : -1; }
                cnt++;
                int nxt = partner[fwd ? slot + 1 : slot - 1];
                if (nxt < 0) return -1;
                if (nxt == 2 * st) break;
                slot = nxt;
            }
            cycles++;
        }
        if (cycles == 1 && fill) for (int j = 0; j < k; j++) { gSegA[j] = sA[j]; gSegB[j] = sB[j]; }
        return cycles;
    }
    // execute the move described by gOrd/gSgn/gSegA/gSegB (k segments) by a shortest reversal sequence
    void genExecute(int k) {
        if (k <= 7) {
            for (int j = 0; j < k; j++) { kOrd[j] = gOrd[j]; kSgn[j] = gSgn[j]; kSegA[j] = gSegA[j]; kSegB[j] = gSegB[j]; }
            kExecute(k); return;
        }
        // constructive: bring each target segment into place with at most two reversals
        int m = k - 1, cur[16], sgn[16], first[16], last[16];
        for (int i = 0; i < m; i++) { cur[i] = i + 1; sgn[i] = 1; first[i + 1] = gSegA[i + 1]; last[i + 1] = gSegB[i + 1]; }
        for (int p = 0; p < m; p++) {
            int tseg = gOrd[p + 1], tsg = gSgn[p + 1], q = p;
            while (cur[q] != tseg) q++;
            if (q != p) {
                kRev(first[cur[p]], last[cur[q]]);
                for (int x = p, y = q; x < y; x++, y--) { swap(cur[x], cur[y]); swap(sgn[x], sgn[y]); }
                for (int x = p; x <= q; x++) { sgn[x] = -sgn[x]; swap(first[cur[x]], last[cur[x]]); }
            }
            if (sgn[p] != tsg) { kRev(first[cur[p]], last[cur[p]]); sgn[p] = -sgn[p]; swap(first[cur[p]], last[cur[p]]); }
        }
    }
    // which segment (0..k-1, by sorted removed edges) contains city d; E keys sorted ascending
    inline int segOfCity(int k, const long long* aKey, int d) {
        long long kd = semKey(d);
        int j = -1;
        for (int i = 0; i < k; i++) if (aKey[i] < kd) j = i;   // last removed edge strictly before d
        return j < 0 ? k - 1 : j;
    }
    bool kPatchOn = false; long long kPatches = 0; long long kPatchGain = 0;
    // the sequential k-move in kT[1..2k] has positive closing gain `close` but splits the tour into
    // several cycles: repeatedly join the smallest cycle to another one by a 2-exchange
    // (remove (c,c'),(d,d'), add (c,d),(c',d')), keeping the total gain positive
    int kPatchMax = 1;   // patches allowed (1 = only the 2-cycle case, as in v1)
    bool tryPatch(int k, long long close) {
        int rem[16][2], add[16][2];
        for (int j = 0; j < k; j++) { rem[j][0] = kT[2 * j + 1]; rem[j][1] = kT[2 * j + 2]; add[j][0] = kT[2 * j + 2]; add[j][1] = kT[(2 * j + 3) <= 2 * k ? 2 * j + 3 : 1]; }
        int nr = k; long long gain = close;
        auto isRemoved = [&](int u, int v) { for (int j = 0; j < nr; j++) if ((rem[j][0] == u && rem[j][1] == v) || (rem[j][0] == v && rem[j][1] == u)) return true; return false; };
        auto isAddedP = [&](int u, int v) { for (int j = 0; j < nr; j++) if ((add[j][0] == u && add[j][1] == v) || (add[j][0] == v && add[j][1] == u)) return true; return false; };
        for (int it = 0; ; it++) {
            int cyc = genCycles(nr, rem, add, false);
            if (cyc < 0) return false;
            if (cyc == 1) break;
            if (it >= kPatchMax || nr + 2 > 15) return false;
            if (it == 0 && cyc > 2 && kPatchMax == 1) return false;
            // segment -> cycle; cycle sizes (segments) ; pick the smallest cycle as source
            int segCyc[16], csize[16] = {0}; for (int j = 0; j < nr; j++) { segCyc[j] = gCyc[j]; csize[gCyc[j]]++; }
            long long aKey[16]; for (int j = 0; j < nr; j++) aKey[j] = gAKey[j];
            int src = 0; for (int c = 1; c < cyc; c++) if (csize[c] < csize[src]) src = c;
            long long bestG = LLONG_MIN; int bc = -1, bc2 = -1, bd = -1, bd2 = -1;
            for (int j = 0; j < nr; j++) for (int e = 0; e < 2; e++) {
                int c = rem[j][e];
                if (segCyc[segOfCity(nr, aKey, c)] != src) continue;
                for (int cs = 0; cs < 2; cs++) {
                    int c2 = cs == 0 ? succ(c) : pred(c);
                    if (isRemoved(c, c2) || isFixedEdge(c, c2) || kIsChainAdded(c, c2)) continue;
                    long long gc = gain + D(c, c2);
                    for (int kk = 0; kk < K; kk++) {
                        int d = nb[(size_t)c * K + kk]; if (d < 0) break;
                        long long g1 = gc - nbd[(size_t)c * K + kk];
                        if (g1 <= 0) break;
                        int dc = segCyc[segOfCity(nr, aKey, d)];
                        if (dc == src || isAddedP(c, d)) continue;
                        for (int ds = 0; ds < 2; ds++) {
                            int d2 = ds == 0 ? succ(d) : pred(d);
                            if (d2 == c || d2 == c2 || d == c2) continue;
                            if (isRemoved(d, d2) || isFixedEdge(d, d2) || kIsChainAdded(d, d2)) continue;
                            long long g = g1 + D(d, d2) - D(c2, d2);
                            if (g > bestG) { bestG = g; bc = c; bc2 = c2; bd = d; bd2 = d2; }
                        }
                    }
                }
            }
            if (bc < 0 || bestG <= 0) return false;
            rem[nr][0] = bc; rem[nr][1] = bc2; rem[nr + 1][0] = bd; rem[nr + 1][1] = bd2;
            add[nr][0] = bc; add[nr][1] = bd; add[nr + 1][0] = bc2; add[nr + 1][1] = bd2;
            nr += 2; gain = bestG;
        }
        if (gain <= 0) return false;
        if (genCycles(nr, rem, add, true) != 1) return false;
        genExecute(nr);
        for (int j = 0; j < nr; j++) { push(rem[j][0]); push(rem[j][1]); }
        kPatchGain = gain; kPatches++;
        return true;
    }
    // recursive search for t(2i+1), t(2i+2); G = gain so far (removed - added, closing edge excluded)
    bool kSearch(int i, long long Gs, long long& gainOut) {
        int t2i = kT[2 * i], t1 = kT[1];
        for (int kk = 0; kk < K; kk++) {
            int t = nb[(size_t)t2i * K + kk]; if (t < 0) break;
            long long g1 = Gs - nbd[(size_t)t2i * K + kk];
            if (g1 <= 0) break;
            if (t == succ(t2i) || t == pred(t2i) || kInT(t, 2 * i)) continue;
            for (int side = 0; side < 2; side++) {
                int u = side == 0 ? succ(t) : pred(t);
                if (kInT(u, 2 * i) || isFixedEdge(t, u) || kIsChainAdded(t, u)) continue;
                kT[2 * i + 1] = t; kT[2 * i + 2] = u;
                if (side == 0) { kEa[i] = t; kEb[i] = u; kEk[i] = semKey(t); } else { kEa[i] = u; kEb[i] = t; kEk[i] = semKey(u); }
                long long Gi = g1 + D(t, u);
                int k = i + 1;
                kEvals++;
                bool closeOk = !(succ(u) == t1 || pred(u) == t1) || u == kT[2];
                long long close = Gi - D(u, t1);
                if (close > 0 && closeOk) {
                    if (kFeasibleCur(k, true)) {
                        kExecute(k);
                        for (int x = 1; x <= 2 * k; x++) push(kT[x]);
                        gainOut = close; kMoves++;
                        return true;
                    }
                    if (kPatchOn && k >= 3 && tryPatch(k, close)) { gainOut = kPatchGain; kMoves++; return true; }
                }
                if (k < KOPT) { if (kSearch(i + 1, Gi, gainOut)) return true; }
                else if (closeOk && Gi > kBestG) {
                    if (!kLazy) {
                        if (kFeasibleCur(k, false)) { kBestG = Gi; for (int x = 1; x <= 2 * k; x++) kBestT[x] = kT[x]; kBestLevel = k; }
                    } else if (kTopN < KTOP || Gi > kTop[kTopN - 1].g) {   // keep top candidates, test later
                        int pos = kTopN < KTOP ? kTopN++ : KTOP - 1;
                        while (pos > 0 && kTop[pos - 1].g < Gi) { kTop[pos] = kTop[pos - 1]; pos--; }
                        kTop[pos].g = Gi; kTop[pos].k = k; for (int x = 1; x <= 2 * k; x++) kTop[pos].t[x] = kT[x];
                    }
                }
            }
        }
        return false;
    }

    // one LK-style chain of k-opt submoves from (t1, succ(t1)); returns total gain (0 if none)
    long long kOptFrom(int t1) {
        int t2 = succ(t1);
        if (isFixedEdge(t1, t2)) return 0;
        kChainAdded.clear(); kChainLog.clear(); kChaining = true;
        long long Gacc = D(t1, t2);              // gain carried into this submove
        long long total = 0;
        for (int ch = 0; ch < KCHAIN; ch++) {
            kT[1] = t1; kT[2] = t2; kBestG = 0; kTopN = 0;
            kEa[0] = t1; kEb[0] = t2; kEk[0] = semKey(t1);
            long long gain = 0;
            if (kSearch(1, Gacc, gain)) { total = gain; break; }
            if (kLazy) for (int c = 0; c < kTopN; c++) {        // best feasible among the kept candidates
                if (kFeasible(kTop[c].k, kTop[c].t, false)) { kBestG = kTop[c].g; kBestLevel = kTop[c].k; for (int x = 1; x <= 2 * kTop[c].k; x++) kBestT[x] = kTop[c].t[x]; break; }
            }
            // no gainful move: apply the best non-gainful feasible k-move and continue from (t1, t2k)
            if (kBestG <= 0 || ch + 1 == KCHAIN) break;
            int k = kBestLevel;
            for (int x = 1; x <= 2 * k; x++) kT[x] = kBestT[x];
            if (!kFeasible(k, kT, true)) break;
            kExecute(k);
            for (int x = 1; x < 2 * k; x += 2) kChainAdded.push_back({kT[x + 1], kT[(x + 2) <= 2 * k ? x + 2 : 1]});
            Gacc = kBestG;                         // closing edge (t2k, t1) is now in the tour, to be removed next
            t2 = kT[2 * k];
            if (succ(t1) != t2) {                   // keep t2 = succ(t1) orientation for the next submove
                if (pred(t1) == t2) { toggleRev(); if (kChaining) kChainLog.push_back({-1, -1}); }
                else break;
            }
        }
        if (total <= 0) {                           // roll the chain back
            for (size_t x = kChainLog.size(); x-- > 0;) {
                auto e = kChainLog[x];
                if (e[0] < 0) toggleRev(); else reversePath(e[1], e[0]);
            }
            kChaining = false; kChainLog.clear();
            return 0;
        }
        kChaining = false;
        for (auto& e : kChainAdded) { push(e[0]); push(e[1]); }
        push(t1);
        return total;
    }

    bool useKopt = false;
    long long improveCity(int a) {
        if (useKopt) {
            for (int d = 0; d < 2; d++) { long long g = kOptFrom(a); if (g > 0) return g; toggleRev(); }
            if (noOr) return 0;
            goto oropt;
        }
        for (int d = 0; d < 2; d++) {          // both orientations
            long long g = lkFrom(a); if (g > 0) return g;
            if (use3) { g = threeOptFrom(a); if (g > 0) return g; }
            toggleRev();
        }
        if (noOr) return 0;
      oropt:
        // Or-opt: segments of length 1..3 starting at a
        int s2 = a;
        for (int L = 1; L <= 3; L++) {
            if (L > 1) s2 = succ(s2);
            if (L + 3 >= n) break;
            int s1 = a, p = pred(s1), nx = succ(s2);
            long long g0 = (long long)D(p, s1) + D(s2, nx) - D(p, nx);
            if (g0 <= 0) continue;
            for (int e = 0; e < 2; e++) {
                int end = e == 0 ? s1 : s2;
                for (int k = 0; k < K; k++) {
                    int c = nb[(size_t)end * K + k]; if (c < 0) break;
                    if (D(end, c) >= g0) break;
                    if (between(s1, c, s2)) continue;
                    for (int side = 0; side < 2; side++) {
                        int cc = side == 0 ? c : pred(c), dd = side == 0 ? succ(c) : c;
                        if (between(s1, cc, s2) || between(s1, dd, s2)) continue;
                        if (cc == p && dd == nx) continue;
                        long long dcd = D(cc, dd);
                        long long fwd = (long long)D(cc, s1) + D(s2, dd) - dcd;
                        long long rv = (long long)D(cc, s2) + D(s1, dd) - dcd;
                        long long add = min(fwd, rv);
                        if (g0 - add > 0) {
                            moveSegment(s1, s2, cc, dd, rv < fwd);
                            push(p); push(nx); push(s1); push(s2); push(cc); push(dd);
                            return g0 - add;
                        }
                    }
                }
            }
        }
        return 0;
    }

    long long localSearch() {
        long long total = 0;
        while (qh < q.size()) {
            int a = q[qh++]; inQ[a] = 0;
            if (qh > (1u << 20) && qh * 2 > q.size()) { q.erase(q.begin(), q.begin() + qh); qh = 0; }
            long long g;
            while ((g = improveCity(a)) > 0) total += g;
        }
        q.clear(); qh = 0;
        return total;
    }

    vector<int> semanticTour() {
        vector<int> s; s.reserve(n); int c = 0;
        for (int i = 0; i < n; i++) { s.push_back(c); c = succ(c); }
        return s;
    }
    long long tourLen() {
        long long L = 0; int c = 0;
        for (int i = 0; i < n; i++) { int d = succ(c); L += D(c, d); c = d; }
        return L;
    }

    // Localized true double-bridge: from a random city a, segments S1 S2 S3 (total <= W cities)
    // become S3 S2 S1 (no reversal), done as 4 path reversals. Not undoable by sequential 3-opt.
    long long kick() {
        const int W = min(n - 2, 50);
        int o[3];
        while (true) {
            for (int t = 0; t < 3; t++) o[t] = 1 + rng() % W;
            sort(o, o + 3);
            if (o[0] < o[1] && o[1] < o[2]) break;
        }
        int at[64]; at[0] = rng() % n;
        for (int t = 1; t <= o[2] + 1; t++) at[t] = succ(at[t - 1]);
        int a = at[0], s1b = at[1], s1e = at[o[0]], s2b = at[o[0] + 1], s2e = at[o[1]],
            s3b = at[o[1] + 1], s3e = at[o[2]], nx = at[o[2] + 1];
        long long delta = -(long long)D(a, s1b) - D(s1e, s2b) - D(s2e, s3b) - D(s3e, nx)
                          + D(a, s3b) + D(s3e, s2b) + D(s2e, s1b) + D(s1e, nx);
        reversePath(s1b, s3e);        // a S3^r S2^r S1^r nx
        reversePath(s3e, s3b); reversePath(s2e, s2b); reversePath(s1e, s1b);
        push(a); push(s1b); push(s1e); push(s2b); push(s2e); push(s3b); push(s3e); push(nx);
        return delta;
    }

    // Geometric double-bridge (linkern-style): c1 random; c2..c4 reached by short random walks on
    // the neighbour graph, so the 4 removed edges are close in the plane but anywhere in the tour.
    // Segments B=s1..c2, C=s2..c3, D=s3..c4 (in tour order from c1) become D C B.
    int WALK = 4;
    long long kickGeo() {
        lastArm = (KB && (double)(rng() % 1000000) < armP * 1e6) ? 1 : 0;
        while (true) {
            int c[4]; c[0] = rng() % n;
            for (int t = 1; t < 4; t++) {
                int x = c[0];
                for (int s = 0; s < WALK; s++) {
                    if (lastArm && (int)(rng() % 100) < KQP) { int cnt = kbCnt[x]; if (cnt == 0) break; x = kb[(size_t)x * KB + rng() % cnt]; }
                    else { int cnt = nbCnt[x]; if (cnt == 0) break; x = nb[(size_t)x * K + rng() % cnt]; }
                }
                c[t] = x;
            }
            bool bad = false;
            for (int i = 0; i < 4 && !bad; i++) for (int j = i + 1; j < 4; j++) if (c[i] == c[j]) { bad = true; break; }
            if (bad) continue;
            int c1 = c[0];
            int o3[3] = {c[1], c[2], c[3]};
            sort(o3, o3 + 3, [&](int x, int y) { return x != y && between(c1, x, y); });
            int c2 = o3[0], c3 = o3[1], c4 = o3[2];
            int s1 = succ(c1), s2 = succ(c2), s3 = succ(c3), s4 = succ(c4);
            if (isFixed(c1, s1) || isFixed(c2, s2) || isFixed(c3, s3) || isFixed(c4, s4)) continue;
            // all four removed edges must be distinct and segments non-empty (guaranteed by distinct ci)
            long long delta = -(long long)D(c1, s1) - D(c2, s2) - D(c3, s3) - D(c4, s4)
                              + D(c1, s3) + D(c4, s2) + D(c3, s1) + D(c2, s4);
            reversePath(s1, c4);                      // c1 [c4..s3][c3..s2][c2..s1] s4
            reversePath(c4, s3); reversePath(c3, s2); reversePath(c2, s1);
            push(c1); push(s1); push(c2); push(s2); push(c3); push(s3); push(c4); push(s4);
            if (markLevel > 0) for (int e : {c1, s1, c2, s2, c3, s3, c4, s4}) {
                int x = e, y = e;
                for (int k = 0; k < markLevel; k++) { x = succ(x); y = pred(y); push(x); push(y); }
            }
            return delta;
        }
    }
    bool geoKick = false;
    // iterated local search for a fixed number of kicks; returns total gain (>= 0)
    // ---- fragment pairing preservation (lets any number of geometric regions combine) ----
    bool keepPairing = false;
    vector<int> partner;                    // fragment endpoint -> other endpoint of its fragment
    vector<array<int,2>> fixedList;         // fixed virtual edges (local ids)
    vector<tuple<long long,int,int>> fbuf;
    bool pairingOK() {
        int F = fixedList.size(); if (F <= 1) return true;
        fbuf.clear();
        for (auto& e : fixedList) {
            int a = e[0], b = e[1];
            if (baseNext(a) == b) fbuf.emplace_back(baseKey(a), a, b);
            else fbuf.emplace_back(baseKey(b), b, a);
        }
        sort(fbuf.begin(), fbuf.end());
        for (int k = 0; k < F; k++) {
            int sec = get<2>(fbuf[k]), fst = get<1>(fbuf[(k + 1) % F]);
            if (partner[sec] != fst) return false;
        }
        return true;
    }
    double deadline = 0;   // >0: stop at this steady_clock time (seconds since epoch of clock)
    long long tauNow = 0;  // acceptance tolerance: keep a kick if the tour grows by at most tauNow
    bool collectD = false; vector<long long> dlog;   // positive kick deltas (for the automatic tolerance)
    long long run(long long kicks) {
        inQ.assign(n, 0); q.clear(); qh = 0;
        long long gain = 0;
        for (long long it = 0; it < kicks; it++) {
            if (deadline > 0 && (it & 15) == 0 && chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count() > deadline) break;
            undoLog.clear(); logging = true;
            auto kt0 = KB ? chrono::steady_clock::now() : chrono::steady_clock::time_point();
            long long d = (segPct > 0 && (int)(rng() % 100) < segPct) ? kick() : kickGeo();
            d -= localSearch();
            logging = false;
            if (collectD && d > 0 && dlog.size() < 400000) dlog.push_back(d);
            if (d <= tauNow && keepPairing && !pairingOK()) d = LLONG_MAX / 4;   // would re-pair fragments: reject
            if (KB) { armCnt[lastArm]++; armTime[lastArm] += chrono::duration<double>(chrono::steady_clock::now() - kt0).count(); if (d < 0 && d <= tauNow) armSum[lastArm] += -d; }
            if (d <= tauNow) { gain -= d; undoLog.clear(); } else undoAll();
        }
        return gain;
    }
};

// k-d partition of `ids` (rotated coordinates) into leaves of <= S cities
static void kdSplit(vector<int>& ids, int lo, int hi, int S, int depth, const vector<double>& U, const vector<double>& V, vector<pair<int,int>>& leaves) {
    if (hi - lo <= S) { leaves.push_back({lo, hi}); return; }
    int mid = (lo + hi) / 2;
    const vector<double>& A = depth % 2 == 0 ? U : V;
    nth_element(ids.begin() + lo, ids.begin() + mid, ids.begin() + hi, [&](int a, int b){ return A[a] < A[b] || (A[a] == A[b] && a < b); });
    kdSplit(ids, lo, mid, S, depth + 1, U, V, leaves);
    kdSplit(ids, mid, hi, S, depth + 1, U, V, leaves);
}

// ---------- region jobs: build+solve from a read-only snapshot, then apply with validation ----------
struct Job {
    double secs = 0; bool changed = false; vector<long long> dpos; double armTime[2] = {0, 0}; double armSum[2] = {0, 0}; long long armCnt[2] = {0, 0};
    int lo, hi; uint64_t seed;
    vector<int> inOrder;                    // region cities (global ids)
    vector<pair<int,int>> pairs;            // fixed pairs (global ids, min/max), sorted
    vector<int> st;                         // improved cyclic order (global ids)
    long long gain = 0;
};
static vector<pair<int,int>> currentPairs(const vector<int>& cities, vector<int>* sortedOut = nullptr) {
    vector<int> s = cities;
    sort(s.begin(), s.end(), [&](int a, int b){ return pos[a] < pos[b]; });
    vector<pair<int,int>> pr; int m = s.size();
    for (int i = 0; i < m; i++) {
        int a = s[i], b = s[(i + 1) % m];
        if (tour[(pos[a] + 1) % n] != b) pr.push_back({min(a, b), max(a, b)});
    }
    sort(pr.begin(), pr.end());
    if (sortedOut) *sortedOut = s;
    return pr;
}

static vector<int> exitTo, entryFrom;
static long long applyJob(Job& J) {
    if (J.gain <= 0 && !J.changed) return 0;
    vector<int> s;
    if (currentPairs(J.inOrder, &s) != J.pairs) return 0;        // connectivity changed: drop
    int m = s.size();
    if (J.pairs.empty() && m == n) {                              // whole-tour region: take its tour as is
        tour = J.st; for (int i = 0; i < n; i++) pos[tour[i]] = i; return J.gain;
    }
    for (int i = 0; i < m; i++) {
        int a = s[i], b = s[(i + 1) % m];
        if (tour[(pos[a] + 1) % n] != b) { exitTo[a] = b; entryFrom[b] = a; }
    }
    auto isFixed = [&](int a, int b){ return exitTo[a] == b || entryFrom[a] == b; };
    int start = 0;
    for (int i = 0; i < m; i++) if (isFixed(J.st[i], J.st[(i + 1) % m])) { start = (i + 1) % m; break; }
    vector<int> nt; nt.reserve(n);
    for (int k = 0; k < m; k++) {
        int a = J.st[(start + k) % m], b = J.st[(start + k + 1) % m];
        nt.push_back(a);
        if (exitTo[a] == b) { for (int i = (pos[a] + 1) % n; i != pos[b]; i = (i + 1) % n) nt.push_back(tour[i]); }
        else if (entryFrom[a] == b) { for (int i = (pos[a] - 1 + n) % n; i != pos[b]; i = (i - 1 + n) % n) nt.push_back(tour[i]); }
    }
    for (int x : s) { exitTo[x] = -1; entryFrom[x] = -1; }
    if ((int)nt.size() != n) { fprintf(stderr, "rebuild size mismatch\n"); return 0; }
    tour.swap(nt); for (int i = 0; i < n; i++) pos[tour[i]] = i;
    return J.gain;
}



static int gKS = 8, gLKD = 25, gB0 = 5, gB1 = 3, gB2 = 3, gB3 = 2, gSlack = 1, gWalk = 50, gAlt = 0;
static bool gMM = true, g3 = true; static int gKopt = 0, gKchain = 3, gKtop = 64; static bool gPatch = false, gLazy = false; static int gPatchMax = 1;
static double gDeadline = 0;
static long long gTau = 0;
static bool gCollect = false;
static bool gKeepPairing = false;
static void solveJob7(Job& J, const vector<int>& ids, vector<int>& localId, long long kicks) {
    int m = J.hi - J.lo; J.gain = 0;
    if (m < 16) return;
    vector<int> cities(ids.begin() + J.lo, ids.begin() + J.hi);
    J.pairs = currentPairs(cities, &J.inOrder);
    if (J.pairs.empty() && m != n) return;          // (whole tour as one region has no fixed pairs: allowed)
    Engine E; E.n = m; E.K = gKS; E.rng.seed(J.seed);
    E.LK_DEPTH = gLKD; E.LK_B0 = gB0; E.LK_B1 = gB1; E.LK_B2 = gB2; E.LK_B3 = gB3;
    E.useKopt = gKopt > 0; if (gKopt > 0) { E.KOPT = gKopt; E.KCHAIN = gKchain; E.kPatchOn = gPatch; E.kLazy = gLazy; E.KTOP = gKtop; E.kPatchMax = gPatchMax; }
    E.segPct = gSegPct; E.lkSlack = gSlack; E.WALK = gWalk; E.useMM = gMM; E.use3 = g3; E.altB = gAlt;
    E.P.resize(m); for (int i = 0; i < m; i++) { E.P[i] = {X[J.inOrder[i]], Y[J.inOrder[i]]}; localId[J.inOrder[i]] = i; }
    E.fx0.assign(m, -1); E.fx1.assign(m, -1);
    vector<array<int,2>> fixedE;
    for (int i = 0; i < m; i++) {
        int a = J.inOrder[i], b = J.inOrder[(i + 1) % m];
        if (tour[(pos[a] + 1) % n] != b) {
            int la = i, lb = (i + 1) % m;
            (E.fx0[la] < 0 ? E.fx0[la] : E.fx1[la]) = lb;
            (E.fx0[lb] < 0 ? E.fx0[lb] : E.fx1[lb]) = la;
            fixedE.push_back({la, lb});
        }
    }
    int KS = E.K;
    E.nb.assign((size_t)m * KS, -1); E.nbd.assign((size_t)m * KS, INT_MAX / 4); E.nbCnt.assign(m, 0);
    for (int i = 0; i < m; i++) {
        int c = 0, gi = J.inOrder[i];
        for (int k = 0; k < K && c < KS; k++) {
            int j = localId[nb[(size_t)gi * K + k]];
            if (j >= 0 && !E.isFixed(i, j)) { E.nb[(size_t)i * KS + c] = j; E.nbd[(size_t)i * KS + c] = E.D(i, j); c++; }
        }
        E.nbCnt[i] = c;
    }
    if (gKickQ > 0) {
        int QK = 4 * gKickQ; E.KB = QK; E.KQP = gKqp; E.armP = gArmP; E.kb.assign((size_t)m * QK, -1); E.kbCnt.assign(m, 0);
        for (int i = 0; i < m; i++) {
            int c = 0, gi = J.inOrder[i];
            for (int k = 0; k < QK; k++) { int g = qnb[(size_t)gi * QK + k]; if (g < 0) continue; int j = localId[g]; if (j >= 0) E.kb[(size_t)i * QK + c++] = j; }
            E.kbCnt[i] = c;
        }
    }
    for (int i = 0; i < m; i++) localId[J.inOrder[i]] = -1;
    if (gKeepPairing) {
        E.keepPairing = true; E.fixedList = fixedE; E.partner.assign(m, -1);
        int F = fixedE.size();
        for (int k = 0; k < F; k++) {             // fragment after fixed edge k: entry lb_k .. exit la_{k+1}
            int entry = fixedE[k][1], exitc = fixedE[(k + 1) % F][0];
            E.partner[entry] = exitc; E.partner[exitc] = entry;
        }
    }
    vector<int> seq(m); iota(seq.begin(), seq.end(), 0);
    E.buildList(seq);
    E.deadline = gDeadline; E.tauNow = gTau; E.collectD = gCollect;
    long long gain = E.run(kicks);
    for (int a = 0; a < 2; a++) { J.armSum[a] = E.armSum[a]; J.armCnt[a] = E.armCnt[a]; J.armTime[a] = E.armTime[a]; }
    if (gCollect) J.dpos.swap(E.dlog);
    if (getenv("JDBG")) fprintf(stderr, "  job m=%d F=%zu gain=%lld pairOK=%d\n", m, fixedE.size(), gain, E.keepPairing ? (int)E.pairingOK() : -1);
    if (gain <= 0 && gTau == 0) return;
    vector<int> st = E.semanticTour();
    vector<int> sp(m); for (int i = 0; i < m; i++) sp[st[i]] = i;
    for (auto& e : fixedE) { int dp = (sp[e[0]] - sp[e[1]] + m) % m; if (dp != 1 && dp != m - 1) return; }
    J.st.resize(m); for (int i = 0; i < m; i++) J.st[i] = J.inOrder[st[i]];
    J.gain = gain; J.changed = true;
}
static long long tourLenArr() { long long L = 0; for (int i = 0; i < n; i++) L += D(tour[i], tour[(i + 1) % n]); return L; }

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s file.tsp seconds [seed] [out.tour] [init.tour]\n", argv[0]); return 1; }
    double limit = atof(argv[2]);
    uint64_t seed = argc > 3 ? atoll(argv[3]) : 1;
    ifstream in(argv[1]); string line;
    while (getline(in, line)) {
        if (line.find("DIMENSION") != string::npos) n = stoi(line.substr(line.find(':') + 1));
        if (line.find("CEIL_2D") != string::npos) gCeil = true;
        if (line.find("NODE_COORD_SECTION") != string::npos) break;
    }
    X.resize(n); Y.resize(n);
    for (int i = 0; i < n; i++) { int id; in >> id >> X[i] >> Y[i]; }
    P.resize(n); for (int i = 0; i < n; i++) P[i] = {X[i], Y[i]};
    auto t0 = chrono::steady_clock::now();
    auto el = [&] { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };
    K = 10; buildNeighbours();
    if (getenv("CAND")) {    // external candidate lists (0-based ids per line, distance-sorted)
        ifstream cf(getenv("CAND")); string ln; vector<vector<int>> Lc(n); int maxk = 0;
        for (int i = 0; i < n && getline(cf, ln); i++) { istringstream ss(ln); int j; while (ss >> j) Lc[i].push_back(j); maxk = max(maxk, (int)Lc[i].size()); }
        K = maxk; nb.assign((size_t)n * K, 0);
        for (int i = 0; i < n; i++) { auto c = Lc[i]; while ((int)c.size() < K) c.push_back(c.back()); for (int k = 0; k < K; k++) nb[(size_t)i * K + k] = c[k]; }
    }
    auto ge = [](const char* k, int d) { return getenv(k) ? atoi(getenv(k)) : d; };
    int T = ge("THREADS", 2); gKS = ge("KS", min(8, K)); gLKD = ge("LKD", 25); gB0 = ge("LKB0", 5); gB1 = ge("LKB1", 3);
    gB2 = ge("LKB2", 3); gB3 = ge("LKB3", 2); gSlack = ge("SLACK", 1); gWalk = ge("GEO", 50); gAlt = ge("ALT", 0);
    gMM = !getenv("NOMM"); g3 = !getenv("NO3"); gKopt = ge("KOPT", 0); gKchain = ge("KCHAIN", 3); gPatch = getenv("KPATCH") != nullptr; gLazy = ge("KLAZY", 0) != 0; gKtop = min(64, ge("KTOP", 64)); gPatchMax = ge("KPATCHMAX", 1);
    gSegPct = ge("SEGPCT", 0); gKickQ = ge("KICKQ", -1); gKqp = ge("KQP", 75); gArmAuto = ge("ARMAUTO", 0) != 0; gArmP = 1.0; if (getenv("ARMP")) gArmP = atof(getenv("ARMP"));
    if (gKickQ < 0) {   // automatic: quadrant kick walks for grid-like (axis-aligned) or clustered (uneven spacing) inputs
        long long tot = 0, ax = 0; double s1 = 0, s2 = 0; int cntd = 0;
        for (int i = 0; i < n; i++) {
            double best = 1e300;
            for (int k = 0; k < min(K, 5); k++) { int j = nb[(size_t)i * K + k]; if (j < 0 || j == i) continue; tot++;
                if (X[i] == X[j] || Y[i] == Y[j]) ax++;
                best = min(best, hypot(X[i] - X[j], Y[i] - Y[j])); }
            if (best < 1e300) { s1 += best; s2 += best * best; cntd++; }
        }
        double axf = tot ? (double)ax / tot : 0, mean = cntd ? s1 / cntd : 0, cv = mean > 0 ? sqrt(max(0.0, s2 / cntd - mean * mean)) / mean : 0;
        // ring/socket structure: the 3rd-closest of the 4 quadrant-nearest points is far compared to the nearest point
        buildQuad(2);
        vector<double> rr; rr.reserve(n);
        for (int i = 0; i < n; i += max(1, n / 20000)) {
            double q[4] = {1e300, 1e300, 1e300, 1e300}, d1 = 1e300;
            for (int k = 0; k < 8; k++) { int j = qnb[(size_t)i * 8 + k]; if (j < 0) continue;
                double dx = X[j] - X[i], dy = Y[j] - Y[i], d = hypot(dx, dy); if (d <= 0) continue;
                int qq = (dx > 0 && dy >= 0) ? 0 : (dx <= 0 && dy > 0) ? 1 : (dx < 0 && dy <= 0) ? 2 : 3;
                q[qq] = min(q[qq], d); d1 = min(d1, d); }
            sort(q, q + 4); if (d1 < 1e300) rr.push_back(q[2] < 1e300 ? q[2] / d1 : 50.0);
        }
        double ring = 0; if (!rr.empty()) { nth_element(rr.begin(), rr.begin() + rr.size() / 2, rr.end()); ring = rr[rr.size() / 2]; }
        gKickQ = (axf > 0.2 || cv > 0.6 || ring > 3.0) ? 2 : 0;
        fprintf(stderr, "  quadrant ratio %.2f\n", ring);
        if (gKickQ && gKopt > 4 && !getenv("KOPTFIX")) gKopt = 4;   // non-uniform data: 4-opt submoves (more kicks per second) did better
        fprintf(stderr, "kick mode: axis-aligned %.3f, spacing cv %.3f -> %s\n", axf, cv, gKickQ ? "quadrant walks" : "plain walks"); if (gKickQ) fprintf(stderr, "  submove size %d\n", gKopt);
    } if (gKickQ > 0) buildQuad(gKickQ);
    long long EK = ge("EK", 20000);
    bool tourSplit = !getenv("GEOSPLIT"); int splitMix = getenv("SPLITMIX") ? atoi(getenv("SPLITMIX")) : 0, geoEvery = getenv("GEOEVERY") ? atoi(getenv("GEOEVERY")) : 0;   // geo mode: every splitMix-th epoch uses tour stretches
    int NP = ge("PARTS", T);
    int cutOpt = ge("CUTOPT", 0);
    gKeepPairing = getenv("KEEPPAIR") != nullptr;
    double tauPow = getenv("TAUPOW") ? atof(getenv("TAUPOW")) : 1.0;
    double tauAuto = getenv("TAUAUTO") ? atof(getenv("TAUAUTO")) : 0; bool tauSet = false;
    double tau0 = getenv("TAU0") ? atof(getenv("TAU0")) : 0, tauEnd = getenv("TAUEND") ? atof(getenv("TAUEND")) : 0.8;
    double epSecs = getenv("EPSECS") ? atof(getenv("EPSECS")) : 0;                 // kicks per part per epoch
    int maxEpochs = ge("EPOCHS", 1000000);
    if (argc > 5 && argv[5][0]) {
        ifstream tf(argv[5]); tour.clear(); int c; while (tf >> c) tour.push_back(c - 1);
        pos.assign(n, 0); for (int i = 0; i < n; i++) pos[tour[i]] = i;
    } else greedyTour();
    long long L = tourLenArr();
    fprintf(stderr, "start %lld (%.2fs)\n", L, el());
    vector<vector<int>> localIds(T, vector<int>(n, -1));
    exitTo.assign(n, -1); entryFrom.assign(n, -1);
    vector<int> ids(n);
    long long dropped = 0;
    double lastDur = 0;
    for (int ep = 0; ep < maxEpochs; ep++) {
        double epStart = el();
        long long ekNow = EK;
        gCollect = (tauAuto > 0 && !tauSet);
        if (tauAuto > 0 && !tauSet) gTau = 0;                 // first epoch strict: measure kick deltas
        else if (tau0 > 0) { double f = (maxEpochs < 1000000) ? (double)ep / (maxEpochs * tauEnd) : el() / (limit * tauEnd); gTau = f < 1 ? (long long)(tau0 * pow(1 - f, tauPow)) : 0; }
        if (epSecs > 0) {   // time-balanced epochs: every part runs until the same wall-clock deadline
            double rem = limit - el();
            if (rem < 0.5) break;
            double len = min(epSecs, rem);
            gDeadline = chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count() + len;
            ekNow = LLONG_MAX / 4;
        }
        if (epSecs <= 0 && maxEpochs >= 1000000) {           // time mode: hard wall-clock deadline for every epoch
            double rem = limit - el(); if (rem < 0.05) break;
            gDeadline = chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count() + rem;
        }
        if (lastDur > 0 && maxEpochs >= 1000000) {           // time mode: shrink the final epoch to fit
            double rem = limit - el();
            if (rem < 0.5) break;
            if (epSecs <= 0 && rem < lastDur) ekNow = max(1LL, (long long)(EK * (rem / lastDur) * 0.95));
        }
        double th = ep * 2.399963;                           // golden-angle rotation of the cut
        vector<double> U(n), V(n);
        double cs = cos(th), sn = sin(th);
        for (int i = 0; i < n; i++) { U[i] = cs * X[i] - sn * Y[i]; V[i] = sn * X[i] + cs * Y[i]; }
        vector<pair<int,int>> leaves;
        if ((tourSplit && !(geoEvery > 0 && ep % geoEvery == geoEvery - 1)) || (splitMix > 0 && ep % splitMix == 0)) {   // T contiguous stretches of the tour; cut points rotate every epoch
            long long off = (long long)((ep * 0.6180339887 + 0.5 * (seed % 7) / 7.0) * n) % n;
            if (cutOpt > 0 && NP == 2) {   // pick, among cutOpt candidate offsets, the one separating fewest 5-NN pairs
                mt19937_64 cr(seed * 31 + ep);
                long long bestOff = off, bestCut = LLONG_MAX;
                for (int t = 0; t < cutOpt; t++) {
                    long long o = t == 0 ? off : (long long)(cr() % n);
                    long long cut = 0;
                    for (int i = 0; i < n; i++) {
                        int hi = ((pos[i] - o + n) % n) < n / 2;
                        for (int k = 0; k < 5; k++) { int j = nb[(size_t)i * K + k]; if ((((pos[j] - o + n) % n) < n / 2) != hi) cut++; }
                    }
                    if (cut < bestCut) { bestCut = cut; bestOff = o; }
                }
                off = bestOff;
                if (getenv("VERB")) fprintf(stderr, "  cut pairs %lld\n", bestCut);
            }
            for (int i = 0; i < n; i++) ids[i] = tour[(off + i) % n];
            for (int k = 0; k < NP; k++) leaves.push_back({(int)((long long)k * n / NP), (int)((long long)(k + 1) * n / NP)});
        } else {
            iota(ids.begin(), ids.end(), 0);
            kdSplit(ids, 0, n, (n + NP - 1) / NP, 0, U, V, leaves);
        }
        int bs = leaves.size();
        vector<Job> jobs(bs);
        for (int k = 0; k < bs; k++) { jobs[k].lo = leaves[k].first; jobs[k].hi = leaves[k].second; jobs[k].seed = seed * 1000003ULL + ep * 7919ULL + k; }
        #pragma omp parallel for num_threads(T) schedule(dynamic, 1)
        for (int k = 0; k < bs; k++) { auto a0 = chrono::steady_clock::now(); solveJob7(jobs[k], ids, localIds[omp_get_thread_num()], ekNow); jobs[k].secs = chrono::duration<double>(chrono::steady_clock::now() - a0).count(); }
        if (gCollect) {                                         // automatic tolerance = factor x median positive delta
            vector<long long> all; for (auto& j : jobs) all.insert(all.end(), j.dpos.begin(), j.dpos.end());
            if (!all.empty()) { nth_element(all.begin(), all.begin() + all.size() / 2, all.end()); tau0 = tauAuto * all[all.size() / 2]; }
            tauSet = true;
            fprintf(stderr, "automatic tolerance: median positive delta %lld (n=%zu) -> tau0 %.1f\n", all.empty() ? 0LL : all[all.size() / 2], all.size(), tau0);
        }
        if (gKickQ > 0 && gArmAuto) {   // kick-type bandit: mean improvement per kick, quadrant walk vs plain walk
            double S[2] = {0, 0}, Tm[2] = {0, 0}; long long C[2] = {0, 0};
            for (auto& j : jobs) for (int a = 0; a < 2; a++) { S[a] += j.armSum[a]; C[a] += j.armCnt[a]; Tm[a] += j.armTime[a]; }
            if (C[0] > 100 && C[1] > 100) {
                double m0 = S[0] / max(Tm[0], 1e-9), m1 = S[1] / max(Tm[1], 1e-9), target = m1 > m0 ? 0.85 : 0.15;
                gArmP = 0.5 * gArmP + 0.5 * target;
                if (getenv("VERB")) fprintf(stderr, "  arms: plain %.2f quad %.2f -> p(quad)=%.2f\n", m0, m1, gArmP);
            }
        }
        long long eg = 0;
        for (int k = 0; k < bs; k++) { long long g = applyJob(jobs[k]); eg += g; if (jobs[k].gain > 0 && g == 0) dropped++; }
        L -= eg;
        lastDur = el() - epStart;
        if (getenv("VERB")) { fprintf(stderr, "  job secs:"); for (auto& j : jobs) fprintf(stderr, " %.1f", j.secs); fprintf(stderr, "\n"); }
        fprintf(stderr, "epoch %d parts=%d gain %lld L=%lld dropped=%lld (%.1fs)\n", ep, bs, eg, L, dropped, el());
    }
    long long check = tourLenArr();
    vector<char> seen(n, 0); for (int c : tour) seen[c] = 1;
    bool ok = count(seen.begin(), seen.end(), 1) == n && check == L;
    printf("%lld %s dropped=%lld time=%.1f\n", check, ok ? "VALID" : "MISMATCH", dropped, el());
    if (argc > 4 && argv[4][0]) { ofstream o(argv[4]); for (int c : tour) o << c + 1 << "\n"; }
}
