// geaxm.cpp (v12: geaxf + MULTI) — genetic algorithm with an edge-assembly style crossover for the symmetric 2D TSP.
// Own implementation written from the published idea (alternating "AB-cycles" between two parent tours,
// one AB-cycle per child, sub-tours repaired by 2-exchanges); no code taken from other programs.
//
// usage: ./geax inst.tsp seconds seed out.tour [POP] [KIDS] [init1.tour init2.tour ...]
//   Options (env): SMART=2 tabu-searched multi-cycle E-sets in stage 2, REFRESH=k population refreshes on stall,
//   KN neighbour-list size (default 30: rare long optimal edges must be reachable), KNM neighbours used in sub-tour repair (10),
//   GENS=g generation cap (deterministic work budget), SWITCH stage-2 trigger (population spread).
//   MULTI=k (v12): up to k batches of KIDS children per parent pair; the best of each batch is kept and the compatible
//   ones are applied together (spreads the O(n) set-up per pair; large inputs). Default 1 = one change per pair.
//   CKPT=file (v12): save the full state every 5 min and on Ctrl-C/TERM (exit code 75); the same command resumes from it.
//   POP  population size (default 100), KIDS children tried per pair (default 30).
//   Without init tours the population is built from random space-filling-curve tours + 2-opt/Or-opt.
//   Extra init tours are copied into the population and the rest is filled as above
//   (or, with SEEDMUT=k, filled by k random double-bridge kicks + 2-opt on the given tours).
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
#include <csignal>
#include <ctime>
#include <unistd.h>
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
#endif
using namespace std;

static int n; static vector<double> X, Y; static bool gCeil = false;
static bool gFix = false; static vector<int> fx0, fx1; static int FBIG = 10000000; static long long gOff = 0;
static int gPen = 0; static vector<int> pn0, pn1;
static int gSubInt = 0; static int gScale = 1;
static inline bool isFixed(int a, int b) { return gFix && (fx0[a] == b || fx1[a] == b); }
static inline int Dtrue(int a, int b) { double dx = X[a] - X[b], dy = Y[a] - Y[b]; double s = sqrt(dx * dx + dy * dy); return gCeil ? (int)ceil(s) : (int)(s + 0.5); }
static inline int D(int a, int b) {
    if (isFixed(a, b)) return -FBIG;
    double dx = X[a] - X[b], dy = Y[a] - Y[b]; double s = sqrt(dx * dx + dy * dy);
    int d = gCeil ? (int)ceil(s) : (int)(s + 0.5);
    if (gPen && (pn0[a] == b || pn1[a] == b)) d += gPen;
    if (gSubInt) return gScale * d + (int)llround((double)gSubInt * (s - (double)d));
    return d;
}
static int KN = 30, KNM = 10, gMScan = 25, gMScanMin = 0; static vector<int> nbr;   // n*KN nearest neighbours
static thread_local mt19937_64 rng;
static double T0 = 0;   // run-time clock: excludes time the machine is asleep; a resumed run continues from its saved time
static double nowS() { timespec t;
#ifdef __APPLE__
    clock_gettime(CLOCK_UPTIME_RAW, &t);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);
#endif
    return t.tv_sec + t.tv_nsec / 1e9; }
static double el() { return nowS() - T0; }
static volatile sig_atomic_t gStop = 0; static void onStop(int) { gStop = 1; }

static void readTsp(const char* f) {
    ifstream in(f); string s, line;
    while (getline(in, line)) {
        if (line.find("CEIL_2D") != string::npos) gCeil = true;
        if (line.find("DIMENSION") != string::npos) { auto p = line.find(':'); n = stoi(p != string::npos ? line.substr(p + 1) : line.substr(9)); }
        if (line.find("NODE_COORD_SECTION") != string::npos) break;
    }
    X.resize(n); Y.resize(n); for (int i = 0; i < n; i++) { int id; in >> id >> X[i] >> Y[i]; }
}
static void buildKnn() {
    double mnx = *min_element(X.begin(), X.end()), mxx = *max_element(X.begin(), X.end());
    double mny = *min_element(Y.begin(), Y.end()), mxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0)); double cw = max(mxx - mnx, 1e-9) / G * 1.000001, ch = max(mxy - mny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - mnx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - mny) / ch)); };
    for (int i = 0; i < n; i++) cell[cy(i) * G + cx(i)].push_back(i);
    nbr.assign((size_t)n * KN, -1);
    vector<pair<double,int>> c;
    for (int i = 0; i < n; i++) {
        c.clear(); int x0 = cx(i), y0 = cy(i);
        for (int r = 0; r <= G; r++) {
            for (int yy = y0 - r; yy <= y0 + r; yy++) for (int xx = x0 - r; xx <= x0 + r; xx++) {
                if (max(abs(yy - y0), abs(xx - x0)) != r || xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                for (int j : cell[yy * G + xx]) if (j != i) c.push_back({(X[i]-X[j])*(X[i]-X[j]) + (Y[i]-Y[j])*(Y[i]-Y[j]), j});
            }
            if ((int)c.size() >= KN) { nth_element(c.begin(), c.begin() + KN - 1, c.end()); double lim = r * min(cw, ch); if (c[KN-1].first <= lim * lim) break; }
        }
        int m = min((int)c.size(), KN); partial_sort(c.begin(), c.begin() + m, c.end());
        for (int k = 0; k < m; k++) nbr[(size_t)i * KN + k] = c[k].second;
    }
}

// ---------- tours as adjacency (two neighbours per city) ----------
struct Indi { vector<int> lk; long long len = 0; bool ordOk = false; };   // lk[2i], lk[2i+1]
static long long lenOf(const vector<int>& lk) { long long s = 0; for (int i = 0; i < n; i++) s += D(i, lk[2*i]) + D(i, lk[2*i+1]); return s / 2; }
static long long trueLenOf(const vector<int>& lk) { long long s = 0; for (int i = 0; i < n; i++) s += Dtrue(i, lk[2*i]) + Dtrue(i, lk[2*i+1]); return s / 2; }
static vector<int> orderOf(const vector<int>& lk) { vector<int> o; o.reserve(n); int prev = -1, cur = 0; for (int k = 0; k < n; k++) { o.push_back(cur); int nx = lk[2*cur] == prev ? lk[2*cur+1] : lk[2*cur]; prev = cur; cur = nx; } return o; }
static vector<int> lkOf(const vector<int>& o) { vector<int> lk(2 * n); for (int i = 0; i < n; i++) { int a = o[i], b = o[(i+1) % n]; lk[2*a+1] = b; lk[2*b] = a; } return lk; }

// ---------- local search for building the population: 2-opt + Or-opt on an array tour, neighbour lists, don't-look bits ----------
static bool gOr = true;
static void twoOpt(vector<int>& o) {
    vector<int> pos(n); for (int i = 0; i < n; i++) pos[o[i]] = i;
    auto succ = [&](int c) { return o[(pos[c] + 1) % n]; };
    auto pred = [&](int c) { return o[(pos[c] + n - 1) % n]; };
    auto rev = [&](int i, int j) {   // reverse o[i..j] (cyclic, i -> j forward), the shorter side
        int len = (j - i + n) % n + 1;
        if (2 * len > n) { int ni = (j + 1) % n, nj = (i + n - 1) % n; i = ni; j = nj; len = n - len; }
        for (int k = 0; k < len / 2; k++) { int a = (i + k) % n, b = (j - k + n) % n; swap(o[a], o[b]); pos[o[a]] = a; pos[o[b]] = b; }
    };
    vector<char> dl(n, 0); deque<int> q; for (int i = 0; i < n; i++) q.push_back(o[i]);
    while (!q.empty()) {
        int a = q.front(); q.pop_front(); if (dl[a]) continue; dl[a] = 1;
        bool imp = false;
        for (int dir = 0; dir < 2 && !imp; dir++) {
            int b = dir ? pred(a) : succ(a); if (isFixed(a, b)) continue; int dab = D(a, b);
            for (int k = 0; k < KN; k++) {
                int c = nbr[(size_t)a * KN + k]; if (c < 0) break; int dac = D(a, c); if (dac >= dab) break;
                int d = dir ? pred(c) : succ(c); if (d == a || isFixed(c, d)) continue;
                int delta = dac + D(b, d) - dab - D(c, d);
                if (delta < 0) {
                    if (!dir) rev(pos[b], pos[c]); else rev(pos[c], pos[b]);
                    for (int x : {a, b, c, d}) { if (dl[x]) { dl[x] = 0; q.push_back(x); } }
                    imp = true; break;
                }
            }
        }
        if (imp) { dl[a] = 0; q.push_back(a); continue; }
        // Or-opt: move segment of 1..3 starting at a to between c and succ(c) (either orientation)
        for (int L = 1; L <= 3 && !imp && gOr; L++) {
            int s1 = a, e1 = a; for (int t = 1; t < L; t++) e1 = succ(e1);
            int p = pred(s1), nx = succ(e1); if (nx == p || p == e1 || isFixed(p, s1) || isFixed(e1, nx)) continue;
            int remG = D(p, s1) + D(e1, nx) - D(p, nx);
            for (int k = 0; k < KN && !imp; k++) {
                int c = nbr[(size_t)s1 * KN + k]; if (c < 0) break;
                bool inside = false; { int x = s1; for (int t = 0; t < L; t++) { if (x == c) inside = true; x = succ(x); } } if (inside) continue;
                int c2 = succ(c); if (c2 == s1 || isFixed(c, c2)) continue;
                bool in2 = false; { int x = s1; for (int t = 0; t < L; t++) { if (x == c2) in2 = true; x = succ(x); } } if (in2) continue;
                // insert reversed: c - e1 ... s1 - c2? we try both: c-s1..e1-c2 (needs segment reversed relative), c-e1..s1-c2
                int add1 = D(c, s1) + D(e1, c2) - D(c, c2), add2 = D(c, e1) + D(s1, c2) - D(c, c2);
                int add = min(add1, add2);
                if (add - remG < 0) {
                    vector<int> seg; { int x = s1; for (int t = 0; t < L; t++) { seg.push_back(x); x = succ(x); } }
                    // rebuild order: remove seg, insert after c
                    vector<int> no; no.reserve(n);
                    set<int> sg(seg.begin(), seg.end());
                    for (int i = 0; i < n; i++) { int v = o[i]; if (sg.count(v)) continue; no.push_back(v); if (v == c) { if (add1 <= add2) for (int x : seg) no.push_back(x); else for (int t = L - 1; t >= 0; t--) no.push_back(seg[t]); } }
                    o.swap(no); for (int i = 0; i < n; i++) pos[o[i]] = i;
                    for (int x : {p, nx, c, c2, s1, e1}) { if (dl[x]) { dl[x] = 0; q.push_back(x); } }
                    imp = true;
                }
            }
        }
        if (imp) { dl[a] = 0; q.push_back(a); }
    }
}
static vector<int> sfcTour() {   // randomly shifted/rotated grid-curve order (boustrophedon on a fine grid), preserving fixed-edge chains
    double ang = uniform_real_distribution<double>(0, 2 * M_PI)(rng), ca = cos(ang), sa = sin(ang);
    vector<vector<int>> items;
    if (!gFix) {
        items.resize(n);
        for (int i = 0; i < n; i++) items[i] = {i};
    } else {
        vector<char> vis(n, 0);
        for (int i = 0; i < n; i++) {
            if (vis[i]) continue;
            // Only start from endpoints (degree <= 1 in fixed-edge graph)
            int deg = (fx0[i] >= 0) + (fx1[i] >= 0);
            if (deg == 2) continue;
            vector<int> ch;
            int prev = -1, cur = i;
            while (cur >= 0) {
                vis[cur] = 1;
                ch.push_back(cur);
                int nx = (fx0[cur] >= 0 && fx0[cur] != prev) ? fx0[cur] : ((fx1[cur] >= 0 && fx1[cur] != prev) ? fx1[cur] : -1);
                prev = cur; cur = nx;
            }
            if (ch.size() > 1 && (rng() & 1)) reverse(ch.begin(), ch.end());
            items.push_back(std::move(ch));
        }
        // Any remaining cycles (should not happen in valid fixed-edge forests)
        for (int i = 0; i < n; i++) if (!vis[i]) { vis[i] = 1; items.push_back({i}); }
    }
    int M = items.size();
    vector<double> u(M), v(M);
    for (int i = 0; i < M; i++) {
        double cx = 0, cy = 0;
        for (int x : items[i]) { cx += X[x]; cy += Y[x]; }
        cx /= items[i].size(); cy /= items[i].size();
        u[i] = ca * cx - sa * cy; v[i] = sa * cx + ca * cy;
    }
    double mnu = *min_element(u.begin(), u.end()), mxu = *max_element(u.begin(), u.end());
    double mnv = *min_element(v.begin(), v.end()), mxv = *max_element(v.begin(), v.end());
    int S = max(2, (int)sqrt(M / 2.0)); double sh = uniform_real_distribution<double>(0, 1)(rng);
    vector<pair<pair<long long,double>,int>> key(M);
    for (int i = 0; i < M; i++) {
        long long r = (long long)((v[i] - mnv) / max(mxv - mnv, 1e-9) * S + sh); double t = (u[i] - mnu) / max(mxu - mnu, 1e-9);
        key[i] = {{r, (r & 1) ? -t : t}, i};
    }
    sort(key.begin(), key.end()); vector<int> o; o.reserve(n);
    for (int i = 0; i < M; i++) for (int x : items[key[i].second]) o.push_back(x);
    return o;
}

// ---------- crossover ----------
struct ABCycle { vector<int> v; };   // vertices v0 v1 ... v(2m-1): edges (v0,v1) from A, (v1,v2) from B, ... (v(2m-1),v0) from B
static bool hasEdge(const vector<int>& lk, int a, int b) { return lk[2*a] == b || lk[2*a+1] == b; }

static vector<ABCycle> buildABCycles(const vector<int>& A, const vector<int>& B) {
    // remaining A-only and B-only edges per vertex
    static thread_local vector<array<int,2>> ra, rb; static thread_local vector<char> ca, cb;
    if ((int)ra.size() != n) { ra.assign(n, {0, 0}); rb.assign(n, {0, 0}); ca.assign(n, 0); cb.assign(n, 0); }
    vector<int> verts;
    for (int i = 0; i < n; i++) {
        ca[i] = 0; cb[i] = 0;
        for (int k = 0; k < 2; k++) { int j = A[2*i+k]; if (!hasEdge(B, i, j)) ra[i][ca[i]++] = j; }
        for (int k = 0; k < 2; k++) { int j = B[2*i+k]; if (!hasEdge(A, i, j)) rb[i][cb[i]++] = j; }
        if (ca[i]) verts.push_back(i);
    }
    auto takeEdge = [&](vector<array<int,2>>& r, vector<char>& c, int a, int b) {
        for (int k = 0; k < c[a]; k++) if (r[a][k] == b) { r[a][k] = r[a][c[a]-1]; c[a]--; break; }
        for (int k = 0; k < c[b]; k++) if (r[b][k] == a) { r[b][k] = r[b][c[b]-1]; c[b]--; break; }
    };
    shuffle(verts.begin(), verts.end(), rng);
    vector<ABCycle> out; vector<int> path; static thread_local vector<array<int,4>> at; static thread_local vector<char> atc;
    if ((int)at.size() != n) { at.assign(n, {0, 0, 0, 0}); atc.assign(n, 0); }   // positions of a vertex on the path (up to 4)
    for (int s : verts) {
        while (ca[s] > 0) {
            path.clear(); path.push_back(s); at[s][0] = 0; atc[s] = 1;
            int cur = s; bool ok = true;
            while (true) {
                if (path.size() == 1 && ca[s] == 0) break;          // all walks from s closed
                int m = path.size() - 1; bool needA = (m % 2 == 0);
                auto& r = needA ? ra : rb; auto& c = needA ? ca : cb;
                if (c[cur] == 0) { ok = false; break; }
                int nx = r[cur][rng() % c[cur]]; takeEdge(r, c, cur, nx);
                path.push_back(nx); int pm = path.size() - 1;
                // close a cycle if nx appeared earlier at a position with the same parity as pm
                int found = -1;
                for (int k = 0; k < atc[nx]; k++) { int j = at[nx][k]; if ((j % 2) == (pm % 2)) { found = j; break; } }
                if (found >= 0) {
                    ABCycle cyc; for (int t = found; t < pm; t++) cyc.v.push_back(path[t]);
                    // cycle vertices path[found..pm-1]; first edge (path[found],path[found+1]) has type of parity found (A if even)
                    if (found % 2 == 1) { rotate(cyc.v.begin(), cyc.v.begin() + 1, cyc.v.end()); }   // make first edge an A-edge
                    out.push_back(std::move(cyc));
                    for (int t = found + 1; t <= pm; t++) { int w = path[t]; for (int k = 0; k < atc[w]; k++) if (at[w][k] == t) { at[w][k] = at[w][--atc[w]]; break; } }
                    path.resize(found + 1); cur = path.back();
                    continue;
                }
                if (atc[nx] < 4) at[nx][atc[nx]++] = pm;
                cur = nx;
            }
            for (int w : path) atc[w] = 0;
            if (!ok) break;
        }
    }
    return out;
}

// apply AB-cycle to a copy of A, repair sub-tours; returns child length (and the child in 'lk')
static vector<int> comp, compSize; static vector<vector<int>> members;
static thread_local vector<pair<int,int>> chRem, chAdd;   // edge changes of the last child (relative to A)
static long long makeChild(const Indi& A, const ABCycle& E, vector<int>& lk) {
    lk = A.lk; long long len = A.len; chRem.clear(); chAdd.clear();
    int m = E.v.size();
    auto rem = [&](int a, int b) { chRem.push_back({min(a,b), max(a,b)}); if (lk[2*a] == b) lk[2*a] = -1; else lk[2*a+1] = -1; if (lk[2*b] == a) lk[2*b] = -1; else lk[2*b+1] = -1; };
    auto add = [&](int a, int b) { chAdd.push_back({min(a,b), max(a,b)}); if (lk[2*a] < 0) lk[2*a] = b; else lk[2*a+1] = b; if (lk[2*b] < 0) lk[2*b] = a; else lk[2*b+1] = a; };
    for (int t = 0; t < m; t += 2) { int a = E.v[t], b = E.v[(t+1) % m]; rem(a, b); len -= D(a, b); }
    for (int t = 1; t < m; t += 2) { int a = E.v[t], b = E.v[(t+1) % m]; add(a, b); len += D(a, b); }
    // sub-tours
    comp.assign(n, -1); members.clear();
    for (int s = 0; s < n; s++) if (comp[s] < 0) {
        int id = members.size(); members.emplace_back(); int prev = -1, cur = s;
        do { comp[cur] = id; members[id].push_back(cur); int nx = lk[2*cur] == prev ? lk[2*cur+1] : lk[2*cur]; prev = cur; cur = nx; } while (cur != s);
    }
    int nc = members.size(); if (nc == 1) return len;
    vector<char> alive(nc, 1); int left = nc;
    while (left > 1) {
        int S = -1; for (int c = 0; c < nc; c++) if (alive[c] && (S < 0 || members[c].size() < members[S].size())) S = c;
        long long best = LLONG_MAX; int bu = -1, bu2 = -1, bc = -1, bc2 = -1; bool cross = false;
        for (int u : members[S]) for (int ku = 0; ku < 2; ku++) {
            int u2 = lk[2*u+ku]; int duu = D(u, u2);
            for (int k = 0; k < KN; k++) {
                int c = nbr[(size_t)u * KN + k]; if (c < 0) break; if (comp[c] == S) continue;
                for (int kc = 0; kc < 2; kc++) {
                    int c2 = lk[2*c+kc]; int base = -duu - D(c, c2);
                    long long d1 = base + D(u, c) + D(u2, c2), d2 = base + D(u, c2) + D(u2, c);
                    if (d1 < best) { best = d1; bu = u; bu2 = u2; bc = c; bc2 = c2; cross = false; }
                    if (d2 < best) { best = d2; bu = u; bu2 = u2; bc = c; bc2 = c2; cross = true; }
                }
            }
        }
        if (bu < 0) {   // no neighbour outside S: nearest outside point by scan
            int u = members[S][0], u2 = lk[2*u]; long long bd = LLONG_MAX; int c0 = -1;
            for (int c = 0; c < n; c++) if (comp[c] != S) { long long d = D(u, c); if (d < bd) { bd = d; c0 = c; } }
            int c2 = lk[2*c0]; best = D(u, c0) + D(u2, c2) - D(u, u2) - D(c0, c2); bu = u; bu2 = u2; bc = c0; bc2 = c2; cross = false;
        }
        rem(bu, bu2); rem(bc, bc2);
        if (!cross) { add(bu, bc); add(bu2, bc2); } else { add(bu, bc2); add(bu2, bc); }
        len += best;
        int T = comp[bc];
        for (int x : members[S]) comp[x] = T;
        members[T].insert(members[T].end(), members[S].begin(), members[S].end()); members[S].clear(); alive[S] = 0; left--;
    }
    return len;
}


// ---------- fast child evaluation: segments of A between the removed A-edges, overlay on a working copy W ----------
static thread_local vector<int> W, ordA, posA;                    // W = A's adjacency (restored after every child)
static thread_local vector<array<int,3>> ops;                     // op log: {type(0=rem,1=add), a, b}
static thread_local vector<int> cuts, segSub, ufp; static thread_local vector<vector<int>> subSegs; static thread_local vector<long long> subSize;
static inline void wRem(int a, int b) { if (W[2*a] == b) W[2*a] = -1; else W[2*a+1] = -1; if (W[2*b] == a) W[2*b] = -1; else W[2*b+1] = -1; ops.push_back({0, a, b}); chRem.push_back({min(a,b), max(a,b)}); }
static inline void wAdd(int a, int b) { if (W[2*a] < 0) W[2*a] = b; else W[2*a+1] = b; if (W[2*b] < 0) W[2*b] = a; else W[2*b+1] = a; ops.push_back({1, a, b}); chAdd.push_back({min(a,b), max(a,b)}); }
static void wUndo() {
    for (int i = (int)ops.size() - 1; i >= 0; i--) { int a = ops[i][1], b = ops[i][2];
        if (ops[i][0] == 1) { if (W[2*a] == b) W[2*a] = -1; else W[2*a+1] = -1; if (W[2*b] == a) W[2*b] = -1; else W[2*b+1] = -1; }
        else { if (W[2*a] < 0) W[2*a] = b; else W[2*a+1] = b; if (W[2*b] < 0) W[2*b] = a; else W[2*b+1] = a; } }
    ops.clear();
}
static inline int segOf(int p) { int j = lower_bound(cuts.begin(), cuts.end(), p) - cuts.begin(); return j == (int)cuts.size() ? 0 : j; }
static inline int segStart(int j) { int k = cuts.size(); return j == 0 ? (cuts[k-1] + 1) % n : cuts[j-1] + 1; }
static inline int segLen(int j) { int st = segStart(j); return (cuts[j] - st + n) % n + 1; }
static int ufFind(int x) { while (ufp[x] != x) x = ufp[x] = ufp[ufp[x]]; return x; }
static inline int subOf(int v) { return ufFind(segSub[segOf(posA[v])]); }
// number of sub-tours of W, given the removed A-edges in 'cuts' (labels the segments in segSub)
static int walkSegments() {
    auto &W = ::W, &ordA = ::ordA, &posA = ::posA, &cuts = ::cuts, &segSub = ::segSub;
    auto segOf = [&](int p) { int j = lower_bound(cuts.begin(), cuts.end(), p) - cuts.begin(); return j == (int)cuts.size() ? 0 : j; };
    auto segStart = [&](int j) { int k = cuts.size(); return j == 0 ? (cuts[k-1] + 1) % n : cuts[j-1] + 1; };
    auto segLen = [&](int j) { int st = segStart(j); return (cuts[j] - st + n) % n + 1; };
    sort(cuts.begin(), cuts.end()); int k = cuts.size();
    // walk sub-tours over segments: leave a segment at one end, follow the outside edge, enter the next segment, leave at its other end
    segSub.assign(k, -1); int ns = 0;
    auto ext = [&](int z, int jz, int avoid) {   // outside neighbour of endpoint z of segment jz
        if (segLen(jz) == 1) return W[2*z] != avoid ? W[2*z] : W[2*z+1];
        int in = (posA[z] == cuts[jz]) ? ordA[(posA[z] - 1 + n) % n] : ordA[(posA[z] + 1) % n];
        return W[2*z] != in ? W[2*z] : W[2*z+1];
    };
    for (int j0 = 0; j0 < k; j0++) if (segSub[j0] < 0) {
        segSub[j0] = ns; int x = ordA[cuts[j0]], jx = j0;
        int avoid = segLen(j0) == 1 ? W[2*x+1] : -1;            // 1-vertex start: leave via W[2x], come back via W[2x+1]
        for (int guard = 0; guard <= 2 * k + 2; guard++) {
            int y = ext(x, jx, avoid); int jy = segOf(posA[y]);
            if (jy == j0) break;                                 // back to the first segment: sub-tour closed
            segSub[jy] = ns;
            int z; if (segLen(jy) == 1) { z = y; avoid = x; } else { z = (posA[y] == segStart(jy)) ? ordA[cuts[jy]] : ordA[segStart(jy)]; avoid = -1; }
            x = z; jx = jy;
        }
        ns++;
    }
    return ns;
}
// evaluates child = A with AB-cycle E applied and sub-tours merged; leaves the op log in 'ops' (W restored by caller via wUndo)
static bool gAbort = false;
static long long gAbortMargin = 0;
static long long gRepairPol = 0;
static thread_local int lastNs = 0; static thread_local bool countOnly = false;
static inline bool hasW(int a, int b) { return W[2*a] == b || W[2*a+1] == b; }
static bool wIsSingleTour() {
    vector<int> cur; cur.reserve(ops.size());
    for (auto& e : ops) if (e[0] == 0) {
        int a = e[1], b = e[2], pa = posA[a], pb = posA[b];
        int q = (pa + 1) % n == pb ? pa : (pb + 1) % n == pa ? pb : -1;
        if (q >= 0 && W[2*a] != b && W[2*a+1] != b) cur.push_back(q);
    }
    sort(cur.begin(), cur.end()); cur.erase(unique(cur.begin(), cur.end()), cur.end());
    cuts = cur;
    return cuts.empty() || walkSegments() == 1;
}
static void undoLastOps(int kOps, int kRem, int kAdd) {
    for (int i = 0; i < kOps; i++) {
        auto e = ops.back(); ops.pop_back(); int a = e[1], b = e[2];
        if (e[0] == 1) { if (W[2*a] == b) W[2*a] = -1; else W[2*a+1] = -1; if (W[2*b] == a) W[2*b] = -1; else W[2*b+1] = -1; }
        else { if (W[2*a] < 0) W[2*a] = b; else W[2*a+1] = b; if (W[2*b] < 0) W[2*b] = a; else W[2*b+1] = a; }
    }
    chRem.resize(chRem.size() - kRem);
    chAdd.resize(chAdd.size() - kAdd);
}
static void repairPolish(long long& len, const vector<int>& repVerts) {
    // Local 2-opt + Or-opt-1 (3-opt) polish restricted to vertices touched by subtour repair junctions
    vector<int> qv; qv.reserve(repVerts.size() * 3 + 16);
    for (int v : repVerts) {
        qv.push_back(v);
        if (W[2*v] >= 0) qv.push_back(W[2*v]);
        if (W[2*v+1] >= 0) qv.push_back(W[2*v+1]);
    }
    sort(qv.begin(), qv.end()); qv.erase(unique(qv.begin(), qv.end()), qv.end());
    for (int round = 0; round < 2; round++) {
        bool improved = false;
        int lim = (int)qv.size();
        for (int qi = 0; qi < lim; qi++) {
            int u = qv[qi];
            const int* nb = &nbr[(size_t)u * KN];
            // 1. Local 2-opt involving an edge (u, u2)
            bool did = false;
            for (int ku = 0; ku < 2 && !did; ku++) {
                int u2 = W[2*u + ku]; if (u2 < 0 || isFixed(u, u2)) continue;
                int duu = D(u, u2);
                for (int kk = 0; kk < KNM && !did; kk++) {
                    int c = nb[kk]; if (c < 0) break;
                    if (c == u || c == u2) continue;
                    int duc = D(u, c);
                    for (int kc = 0; kc < 2 && !did; kc++) {
                        int c2 = W[2*c + kc]; if (c2 < 0 || c2 == u || c2 == u2 || isFixed(c, c2)) continue;
                        int base = -duu - D(c, c2);
                        int d1 = base + duc + D(u2, c2);
                        int d2 = base + D(u, c2) + D(u2, c);
                        if (d1 < 0 && !hasW(u, c) && !hasW(u2, c2)) {
                            wRem(u, u2); wRem(c, c2); wAdd(u, c); wAdd(u2, c2);
                            if (wIsSingleTour()) { len += d1; improved = did = true; qv.push_back(c); qv.push_back(c2); }
                            else undoLastOps(4, 2, 2);
                        } else if (d2 < 0 && !hasW(u, c2) && !hasW(u2, c)) {
                            wRem(u, u2); wRem(c, c2); wAdd(u, c2); wAdd(u2, c);
                            if (wIsSingleTour()) { len += d2; improved = did = true; qv.push_back(c); qv.push_back(c2); }
                            else undoLastOps(4, 2, 2);
                        }
                    }
                }
            }
            if (did) continue;
            // 2. Local Or-opt-1 (exact 3-opt relocation of single vertex u between c and c2)
            int p = W[2*u], q = W[2*u + 1];
            if (p >= 0 && q >= 0 && p != q && !isFixed(p, u) && !isFixed(u, q) && !hasW(p, q)) {
                int remG = D(p, u) + D(u, q) - D(p, q);
                for (int kk = 0; kk < KNM && !did; kk++) {
                    int c = nb[kk]; if (c < 0) break;
                    if (c == u || c == p || c == q) continue;
                    int dcu = D(c, u);
                    for (int kc = 0; kc < 2 && !did; kc++) {
                        int c2 = W[2*c + kc]; if (c2 < 0 || c2 == u || c2 == p || c2 == q || isFixed(c, c2)) continue;
                        int delta = dcu + D(u, c2) - D(c, c2) - remG;
                        if (delta < 0) {
                            wRem(p, u); wRem(u, q); wRem(c, c2);
                            wAdd(p, q); wAdd(c, u); wAdd(u, c2);
                            len += delta; improved = did = true;
                            qv.push_back(p); qv.push_back(q); qv.push_back(c); qv.push_back(c2);
                        }
                    }
                }
            }
        }
        if (!improved) break;
        sort(qv.begin(), qv.end()); qv.erase(unique(qv.begin(), qv.end()), qv.end());
        if ((int)qv.size() > 28) qv.resize(28);
    }
}
static long long evalChildSet(const Indi& A, const vector<const ABCycle*>& Es) {
    long long len = A.len; chRem.clear(); chAdd.clear(); ops.clear(); cuts.clear();
    vector<int> repVerts;
    for (auto Ep : Es) { const ABCycle& E = *Ep; int m = E.v.size();
        for (int t = 0; t < m; t += 2) { int a = E.v[t], b = E.v[(t+1) % m]; int pa = posA[a], pb = posA[b];
            int c = ((pa + 1) % n == pb) ? pa : pb; cuts.push_back(c); wRem(a, b); len -= D(a, b); } }
    for (auto Ep : Es) { const ABCycle& E = *Ep; int m = E.v.size();
        for (int t = 1; t < m; t += 2) { int a = E.v[t], b = E.v[(t+1) % m]; wAdd(a, b); len += D(a, b); } }
    int ns = walkSegments(), k = cuts.size();
    lastNs = ns; if (ns == 1 || countOnly) return len;
    ufp.resize(ns); iota(ufp.begin(), ufp.end(), 0); subSegs.assign(ns, {}); subSize.assign(ns, 0);
    for (int j = 0; j < k; j++) { subSegs[segSub[j]].push_back(j); subSize[segSub[j]] += segLen(j); }
    const int *oP = ordA.data(), *pP = posA.data(), *cP = cuts.data(), *wP = W.data(), *sP = segSub.data(), *uP = ufp.data();   // plain pointers: thread-local access is slow in this loop
    int left = ns;
    while (left > 1) {
        if (gAbort && len >= A.len + gAbortMargin) return len;   // repairs already cost more than the cycle gained + margin
        int S = -1; for (int c = 0; c < ns; c++) if (ufp[c] == c && (S < 0 || subSize[c] < subSize[S])) S = c;
        long long best = LLONG_MAX; int bu = -1, bu2 = -1, bc = -1, bc2 = -1; bool cross = false;
        for (int j : subSegs[S]) { int st = segStart(j), L = segLen(j);
            for (int q = 0; q < L; q++) {
                if (gMScan > 0 && subSize[S] > gMScanMin && L > 2 * gMScan && q == gMScan) q = L - gMScan;   // only near the segment's ends (where the cuts are)
                int pu = st + q; if (pu >= n) pu -= n; const int u = oP[pu];
                int cl[64], nc = 0;   // neighbours of u in other sub-tours (looked up once per city; same segment = same sub-tour)
                const int* nb = &nbr[(size_t)u * KN];
                for (int kk = 0; kk < KNM && kk < 64; kk++) { int c = nb[kk]; if (c < 0) break;
                    int off = pP[c] - st; if (off < 0) off += n; if (off < L) continue;
                    int sg = (int)(lower_bound(cP, cP + k, pP[c]) - cP); if (sg == k) sg = 0;
                    int f = sP[sg]; while (uP[f] != f) f = uP[f];
                    if (f != S) cl[nc++] = c; }
                if (!nc) continue;
                for (int ku = 0; ku < 2; ku++) { int u2 = wP[2*u+ku]; if (u2 < 0 || isFixed(u, u2)) continue; int duu = D(u, u2);
                    for (int kk = 0; kk < nc; kk++) { int c = cl[kk];
                        for (int kc = 0; kc < 2; kc++) { int c2 = wP[2*c+kc]; if (c2 < 0 || isFixed(c, c2)) continue; int base = -duu - D(c, c2);
                            long long d1 = base + D(u, c) + D(u2, c2), d2 = base + D(u, c2) + D(u2, c);
                            if (d1 < best) { best = d1; bu = u; bu2 = u2; bc = c; bc2 = c2; cross = false; }
                            if (d2 < best) { best = d2; bu = u; bu2 = u2; bc = c; bc2 = c2; cross = true; } } } } } }
        if (bu < 0) {   // fallback: nearest outside point by scan
            int u = ordA[segStart(subSegs[S][0])], u2 = W[2*u] >= 0 ? W[2*u] : W[2*u+1]; long long bd = LLONG_MAX; int c0 = -1;
            for (int c = 0; c < n; c++) if (subOf(c) != S) { long long d = D(u, c); if (d < bd) { bd = d; c0 = c; } }
            int c2 = W[2*c0] >= 0 ? W[2*c0] : W[2*c0+1]; best = D(u, c0) + D(u2, c2) - D(u, u2) - D(c0, c2); bu = u; bu2 = u2; bc = c0; bc2 = c2; cross = false;
        }
        wRem(bu, bu2); wRem(bc, bc2); if (!cross) { wAdd(bu, bc); wAdd(bu2, bc2); } else { wAdd(bu, bc2); wAdd(bu2, bc); }
        if (gRepairPol > 0 && !gAbort) { repVerts.push_back(bu); repVerts.push_back(bu2); repVerts.push_back(bc); repVerts.push_back(bc2); }
        len += best;
        int T = subOf(bc); ufp[S] = T; subSize[T] += subSize[S];
        subSegs[T].insert(subSegs[T].end(), subSegs[S].begin(), subSegs[S].end()); subSegs[S].clear(); left--;
    }
    if (gRepairPol > 0 && !gAbort && lastNs >= 2 && lastNs <= 16 && !repVerts.empty() && len - A.len >= -5LL * gScale && len - A.len <= gRepairPol) repairPolish(len, repVerts);
    return len;
}

// ---------- population edge statistics (for diversity-aware replacement) ----------
static double tAB = 0, tMC = 0, tEN = 0; static long long nMC = 0, nMulti = 0;
static unordered_map<unsigned long long,int> freq; static int gPop = 1;
static inline unsigned long long ek(int a, int b) { if (a > b) swap(a, b); return (unsigned long long)a * 1000003ULL * 4096ULL + b; }
static inline double hf(int f) { if (f <= 0) return 0; double p = (double)f / gPop; return -p * log(p); }
static void addTourEdges(const vector<int>& lk, int sgn) { for (int i = 0; i < n; i++) for (int k = 0; k < 2; k++) { int j = lk[2*i+k]; if (j > i) { auto& f = freq[ek(i, j)]; f += sgn; } } }
static double entropyDelta() {   // change of population edge entropy if A is replaced by the last child
    unordered_map<unsigned long long,int> d; d.reserve(chRem.size() + chAdd.size());
    for (auto& e : chRem) d[ek(e.first, e.second)]--; for (auto& e : chAdd) d[ek(e.first, e.second)]++;
    double dh = 0; for (auto& kv : d) if (kv.second) { auto it = freq.find(kv.first); int f = it == freq.end() ? 0 : it->second; dh += hf(f + kv.second) - hf(f); }
    return dh;
}


// ---------- MULTI: several independent local changes per parent pair (v12) ----------
struct Cand { double score; long long dL; vector<array<int,3>> ops; };
static thread_local vector<int> touchStamp; static thread_local int touchId = 0;
static void applyRaw(const vector<array<int,3>>& o) { for (auto& e : o) { int a = e[1], b = e[2];
    if (e[0] == 0) { if (W[2*a] == b) W[2*a] = -1; else W[2*a+1] = -1; if (W[2*b] == a) W[2*b] = -1; else W[2*b+1] = -1; }
    else { if (W[2*a] < 0) W[2*a] = b; else W[2*a+1] = b; if (W[2*b] < 0) W[2*b] = a; else W[2*b+1] = a; } } }
// Greedy by score: take a change if it shares no city with those taken and all of them together still give one tour.
// Each change is a valid tour on its own, but two of them together need not be, hence the explicit check.
static long long combine(vector<Cand>& cs, vector<array<int,3>>& out) {
    if ((int)touchStamp.size() != n) { touchStamp.assign(n, 0); touchId = 0; }
    touchId++; out.clear(); long long dL = 0; vector<int> base, cur;
    sort(cs.begin(), cs.end(), [](const Cand& x, const Cand& y) { return x.score > y.score; });
    for (auto& c : cs) {
        bool clash = false; for (auto& e : c.ops) if (touchStamp[e[1]] == touchId || touchStamp[e[2]] == touchId) { clash = true; break; }
        if (clash) continue;
        applyRaw(c.ops); cur = base;
        for (auto& e : c.ops) if (e[0] == 0) {   // A-edges that are gone now
            int a = e[1], b = e[2], pa = posA[a], pb = posA[b], q = (pa + 1) % n == pb ? pa : (pb + 1) % n == pa ? pb : -1;
            if (q >= 0 && W[2*a] != b && W[2*a+1] != b) cur.push_back(q); }
        sort(cur.begin(), cur.end()); cur.erase(unique(cur.begin(), cur.end()), cur.end());
        cuts = cur;
        if (out.empty() || walkSegments() == 1) {
            base = cur; dL += c.dL; out.insert(out.end(), c.ops.begin(), c.ops.end());
            for (auto& e : c.ops) touchStamp[e[1]] = touchStamp[e[2]] = touchId;
        } else { ops = c.ops; wUndo(); }
    }
    return dL;
}

static void kickCopy(vector<int>& o, int mut) {   // segment double-bridges on random 100-city windows, preserving fixed edges
    int L = min(n - 1, 100); vector<int> w(L), nw, legal; nw.reserve(L); legal.reserve(L);
    for (int k = 0; k < mut; k++) {
        int s = rng() % n;
        for (int i = 0; i < L; i++) w[i] = o[(s + i) % n];
        if (gFix && isFixed(w[L - 1], o[(s + L) % n])) continue;
        int p[3];
        if (!gFix) {
            for (auto& x : p) x = 1 + rng() % (L - 1);
            sort(p, p + 3);
            if (p[0] == p[1] || p[1] == p[2]) continue;
        } else {
            legal.clear();
            for (int q = 1; q < L; q++) if (!isFixed(w[q - 1], w[q])) legal.push_back(q);
            if ((int)legal.size() < 3) continue;
            for (int t = 0; t < 3; t++) p[t] = legal[rng() % legal.size()];
            sort(p, p + 3);
            if (p[0] == p[1] || p[1] == p[2]) continue;
        }
        nw.clear(); nw.insert(nw.end(), w.begin(), w.begin() + p[0]); nw.insert(nw.end(), w.begin() + p[2], w.end());
        nw.insert(nw.end(), w.begin() + p[1], w.begin() + p[2]); nw.insert(nw.end(), w.begin() + p[0], w.begin() + p[1]);
        for (int i = 0; i < L; i++) o[(s + i) % n] = nw[i];
    }
}
static void writeTour(const char* f, const vector<int>& lk) { FILE* o = fopen(f, "w"); for (int v : orderOf(lk)) fprintf(o, "%d\n", v + 1); fclose(o); }
static vector<int> readTour(const char* f) { vector<int> o; ifstream in(f); long long v; while (in >> v) if (v >= 1) o.push_back((int)v - 1); return o; }

// ---------- checkpoint (CKPT=file): full search state, written to a temporary file and renamed, so a crash never damages it ----------
struct CkHead { char magic[8]; long long n, pop, seed, gen, stage, stall, refreshLeft, lastBest, inst; double lastAvg, elapsed; };
static long long instHash() { unsigned long long h = 1469598103934665603ULL; for (int i = 0; i < n; i++) { h = (h ^ (unsigned long long)(X[i] * 8)) * 1099511628211ULL; h = (h ^ (unsigned long long)(Y[i] * 8)) * 1099511628211ULL; } return (long long)h; }
static bool saveCk(const string& f, CkHead h, const mt19937_64& r, const vector<Indi>& pop) {
    memcpy(h.magic, "GEAXCK1", 8); string t = f + ".tmp"; FILE* o = fopen(t.c_str(), "wb"); if (!o) return false;
    ostringstream os; os << r; string rs = os.str(); long long rl = rs.size();
    bool ok = fwrite(&h, sizeof h, 1, o) == 1 && fwrite(&rl, sizeof rl, 1, o) == 1 && fwrite(rs.data(), 1, rl, o) == (size_t)rl;
    for (auto& I : pop) ok = ok && fwrite(&I.len, sizeof I.len, 1, o) == 1 && fwrite(I.lk.data(), sizeof(int), 2 * (size_t)n, o) == 2 * (size_t)n;
    ok = ok && fflush(o) == 0 && fsync(fileno(o)) == 0; ok = (fclose(o) == 0) && ok;
    return ok && rename(t.c_str(), f.c_str()) == 0;
}
// 1 = loaded, 0 = no checkpoint for this run (missing, or another seed / instance / population size), -1 = damaged
static int loadCk(const string& f, CkHead& h, long long seed, int POP, mt19937_64& r, vector<Indi>& pop) {
    FILE* in = fopen(f.c_str(), "rb"); if (!in) return 0;
    if (fread(&h, sizeof h, 1, in) != 1 || memcmp(h.magic, "GEAXCK1", 8)) { fclose(in); return -1; }
    if (h.n != n || h.pop != POP || h.seed != seed || h.inst != instHash()) { fclose(in); return 0; }
    long long rl = 0; bool ok = fread(&rl, sizeof rl, 1, in) == 1 && rl > 0 && rl < 100000; string rs;
    if (ok) { rs.resize(rl); ok = fread(&rs[0], 1, rl, in) == (size_t)rl; }
    pop.assign(ok ? POP : 0, Indi());
    for (auto& I : pop) { I.lk.resize(2 * (size_t)n); ok = ok && fread(&I.len, sizeof I.len, 1, in) == 1 && fread(I.lk.data(), sizeof(int), 2 * (size_t)n, in) == 2 * (size_t)n;
        if (ok) for (int v : I.lk) if (v < 0 || v >= n) { ok = false; break; }
        ok = ok && lenOf(I.lk) == I.len; if (!ok) break; }
    fclose(in); if (!ok) return -1;
    istringstream is(rs); is >> r; return is.fail() ? -1 : 1;
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: geax inst.tsp seconds seed out.tour [POP] [KIDS] [init tours...]\n"); return 1; }
    T0 = nowS();
    readTsp(argv[1]); double limit = atof(argv[2]); unsigned long long baseSeed = atoll(argv[3]); rng.seed(baseSeed); const char* outF = argv[4];
    int POP = argc > 5 ? atoi(argv[5]) : 100, KIDS = argc > 6 ? atoi(argv[6]) : 30;
    if (getenv("SUBINT")) {
        gSubInt = atoi(getenv("SUBINT"));
        if (gSubInt != 0) { gScale = getenv("SUBSCALE") ? max(1, atoi(getenv("SUBSCALE"))) : 1000; FBIG = 200000000; printf("sub-integer mode: SUBINT=%d SUBSCALE=%d\n", gSubInt, gScale); }
    }
    if (getenv("KN")) KN = atoi(getenv("KN")); KNM = getenv("KNM") ? atoi(getenv("KNM")) : min(KN, 10); if (n <= 50000) gMScan = 0;   // repair-scan window only for large inputs (13k: costs quality, no net gain)
    if (getenv("MSCAN")) gMScan = atoi(getenv("MSCAN")); if (getenv("MSCANMIN")) gMScanMin = atoi(getenv("MSCANMIN")); buildKnn();
    if (getenv("CAND")) {   // optional 0-based Held-Karp alpha-nearness candidate list (prepended to nbr[])
        ifstream cinf(getenv("CAND")); string ln; int li = 0, added = 0;
        vector<vector<int>> cands; cands.reserve(n);
        while (getline(cinf, ln) && li < n) {
            istringstream iss(ln); vector<int> row; int v;
            while (iss >> v) if (v >= 0 && v < n && v != li) row.push_back(v);
            cands.push_back(std::move(row)); li++;
        }
        if (li == n) {
            for (int i = 0; i < n; i++) {
                int* L = &nbr[(size_t)i * KN];
                vector<int> merged; merged.reserve(KN);
                for (int v : cands[i]) {
                    if ((int)merged.size() >= KN) break;
                    if (find(merged.begin(), merged.end(), v) == merged.end()) { merged.push_back(v); added++; }
                }
                for (int q = 0; q < KN && (int)merged.size() < KN; q++) {
                    if (L[q] < 0) break;
                    if (find(merged.begin(), merged.end(), L[q]) == merged.end()) merged.push_back(L[q]);
                }
                for (int q = 0; q < (int)merged.size(); q++) L[q] = merged[q];
                for (int q = merged.size(); q < KN; q++) L[q] = -1;
            }
            printf("loaded HK candidates from %s (avg %.1f/city)\n", getenv("CAND"), (double)added / n);
        }
    }
    if (getenv("FIX")) {   // fixed edges (pairs of 1-based ids): cost -FBIG, put first in the neighbour lists
        gFix = true; fx0.assign(n, -1); fx1.assign(n, -1); ifstream fin(getenv("FIX")); int a, b, k = 0;
        while (fin >> a >> b) { a--; b--; (fx0[a] < 0 ? fx0[a] : fx1[a]) = b; (fx0[b] < 0 ? fx0[b] : fx1[b]) = a; k++; }
        gOff = (long long)FBIG * k;
        for (int i = 0; i < n; i++) for (int f : {fx1[i], fx0[i]}) if (f >= 0) {
            int* L = &nbr[(size_t)i * KN]; int pos = KN - 1; for (int q = 0; q < KN; q++) if (L[q] == f || L[q] < 0) { pos = q; break; }
            for (int q = pos; q > 0; q--) L[q] = L[q-1]; L[0] = f; }
        printf("fixed edges %d\n", k); }
    if (getenv("PEN_EDGES") && getenv("PENALTY")) {
        gPen = atoi(getenv("PENALTY"));
        if (gPen != 0) {
            pn0.assign(n, -1); pn1.assign(n, -1); ifstream pin(getenv("PEN_EDGES")); int a, b, pk = 0;
            while (pin >> a >> b) {
                a--; b--; if (a < 0 || b < 0 || a >= n || b >= n || isFixed(a, b)) continue;
                (pn0[a] < 0 ? pn0[a] : pn1[a]) = b; (pn0[b] < 0 ? pn0[b] : pn1[b]) = a; pk++;
            }
            if (pk > 0) printf("penalty +%d on %d HK-suspect edges\n", gPen, pk); else gPen = 0;
        }
    } else if (getenv("PEN_TOUR") && getenv("PENALTY")) {
        gPen = atoi(getenv("PENALTY"));
        if (gPen != 0) {
            auto pt = readTour(getenv("PEN_TOUR"));
            if ((int)pt.size() == n) {
                pn0.assign(n, -1); pn1.assign(n, -1); int pk = 0;
                for (int i = 0; i < n; i++) {
                    int a = pt[i], b = pt[(i + 1) % n];
                    if (isFixed(a, b)) continue;
                    (pn0[a] < 0 ? pn0[a] : pn1[a]) = b; (pn0[b] < 0 ? pn0[b] : pn1[b]) = a; pk++;
                }
                printf("penalty +%d on %d non-fixed edges of %s\n", gPen, pk, getenv("PEN_TOUR"));
            } else gPen = 0;
        }
    }
    gOr = !getenv("NOOROPT") && (n <= 50000 || getenv("FORCEOR"));
    mt19937_64 mainRng(baseSeed ^ 0x9e3779b97f4a7c15ULL); vector<Indi> pop;
    string ckF = getenv("CKPT") ? getenv("CKPT") : ""; CkHead ck{}; bool resumed = false;
    if (!ckF.empty()) { signal(SIGINT, onStop); signal(SIGTERM, onStop); signal(SIGHUP, onStop);
        int r = loadCk(ckF, ck, (long long)baseSeed, POP, mainRng, pop);
        if (r < 0) { fprintf(stderr, "checkpoint %s is damaged; not starting over it\n", ckF.c_str()); return 2; }
        resumed = r == 1; if (resumed) T0 = nowS() - ck.elapsed; }
    vector<vector<int>> seeds; for (int a = 7; a < argc; a++) { auto o = readTour(argv[a]); if ((int)o.size() == n) seeds.push_back(o); }
    int mut = getenv("SEEDMUT") ? atoi(getenv("SEEDMUT")) : 0;
    if (!resumed) for (auto& o : seeds) if ((int)pop.size() < POP) { Indi I; I.lk = lkOf(o); I.len = lenOf(I.lk); pop.push_back(I); }
    int have = pop.size(); pop.resize(POP);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int pi = have; pi < POP; pi++) {
        rng.seed(baseSeed * 7777ULL + pi); int si = pi;
        vector<int> o;
        if (mut > 0 && !seeds.empty()) {   // kicked copies of the seed tours
            o = seeds[si % seeds.size()]; kickCopy(o, mut);
        } else o = sfcTour();
        twoOpt(o); pop[pi].lk = lkOf(o); pop[pi].len = lenOf(pop[pi].lk);
    }
    auto bestOf = [&]() { int b = 0; for (int i = 1; i < (int)pop.size(); i++) if (pop[i].len < pop[b].len) b = i; return b; };
    { long long s = 0; for (auto& I : pop) s += I.len; printf("%.1f %s pop=%d best=%lld avg=%.0f\n", el(), resumed ? "resumed" : "init", POP, pop[bestOf()].len, (double)s / POP); fflush(stdout); }
    vector<int> child, bestChild; bool greedy = getenv("GREEDY") != nullptr; bool allowTie = getenv("ALLOW_TIE") != nullptr; int stage = getenv("STAGE2") ? 2 : 1, blockMax = getenv("BLOCK") ? atoi(getenv("BLOCK")) : 4; int smartMode = getenv("SMART") ? atoi(getenv("SMART")) : 2; bool smartBlock = smartMode > 0;   // default: tabu-searched E-sets
    int poolK = getenv("POOLK") ? atoi(getenv("POOLK")) : 12, tabuIt = getenv("TABUIT") ? atoi(getenv("TABUIT")) : 8, nbK = getenv("NBK") ? atoi(getenv("NBK")) : 5, kids2 = getenv("KIDS2") ? atoi(getenv("KIDS2")) : 0; int refreshLeft = getenv("REFRESH") ? atoi(getenv("REFRESH")) : 60;
    int multi = getenv("MULTI") ? max(1, atoi(getenv("MULTI"))) : 1;
    int multi2 = getenv("MULTI2") ? max(1, atoi(getenv("MULTI2"))) : multi;
    int mscan1 = gMScan;
    int mscan2 = getenv("MSCAN2") ? atoi(getenv("MSCAN2")) : gMScan;
    long long deSlack = (getenv("DESLACK") ? atoll(getenv("DESLACK")) : 0) * gScale;
    gAbortMargin = (getenv("ABORTMARGIN") ? atoll(getenv("ABORTMARGIN")) : 0) * gScale;
    long long repairPolTarget = (getenv("REPAIR_POL") ? atoll(getenv("REPAIR_POL")) : 0) * gScale;
    gRepairPol = repairPolTarget;
    bool s2Adaptive = (smartMode == 7);
    bool s2Deep = false;
    int s2GateStall = getenv("S2GATE_STALL") ? atoi(getenv("S2GATE_STALL")) : 20;
    gAbort = multi > 1;
    gPop = POP; freq.reserve((size_t)n * 6); for (auto& I : pop) addTourEdges(I.lk, +1);
    long long lastBest = LLONG_MAX; double lastAvg = 1e300; int stall = 0; long long lastSaved = LLONG_MAX; double lastSaveT = -1e9;
    long long maxGens = getenv("GENS") ? atoll(getenv("GENS")) : LLONG_MAX;
    int gen0 = 1; double lastCk = el();
    if (resumed) { gen0 = (int)ck.gen + 1; stage = (int)ck.stage; stall = (int)ck.stall; refreshLeft = (int)ck.refreshLeft; lastBest = ck.lastBest; lastAvg = ck.lastAvg; }
    for (int gen = gen0; el() < limit && gen <= maxGens; gen++) {
        int curMulti = (stage == 1) ? multi : multi2;
        int curSmart = s2Adaptive ? (s2Deep ? 6 : 2) : smartMode;
        gRepairPol = (s2Adaptive && !s2Deep) ? 0 : repairPolTarget;
        gMScan = (stage == 1) ? mscan1 : mscan2;
        gAbort = curMulti > 1;
        vector<int> perm(POP); iota(perm.begin(), perm.end(), 0); shuffle(perm.begin(), perm.end(), mainRng);
        struct Res { bool got = false; long long len = 0; vector<array<int,3>> ops; };
        vector<Res> res(POP);
        unsigned long long gseed = baseSeed * 1000003ULL + (unsigned long long)gen * 7919ULL;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < POP; i++) {
            if (el() >= limit) continue;
            rng.seed(gseed + i);
            const Indi& A = pop[perm[i]]; const Indi& B = pop[perm[(i + 1) % POP]];
            auto cycles = buildABCycles(A.lk, B.lk);
            if (cycles.empty()) continue;
            shuffle(cycles.begin(), cycles.end(), rng);
            W = A.lk; ordA = orderOf(A.lk); posA.resize(n); for (int q = 0; q < n; q++) posA[ordA[q]] = q;
            vector<int> cycOf; vector<long long> cycDE; vector<double> cycX, cycY; vector<int> cycPos;
            if (stage == 2) {
                cycOf.assign(2 * n, -1);
                for (int c = 0; c < (int)cycles.size(); c++) for (int v : cycles[c].v) { if (cycOf[2*v] < 0) cycOf[2*v] = c; else if (cycOf[2*v] != c) cycOf[2*v+1] = c; }
                if (curSmart >= 3) {
                    cycDE.assign(cycles.size(), 0);
                    cycX.assign(cycles.size(), 0.0); cycY.assign(cycles.size(), 0.0);
                    if (curSmart >= 6) cycPos.assign(cycles.size(), 0);
                    const double twoPiOverN = 2.0 * M_PI / (double)n;
                    for (int c = 0; c < (int)cycles.size(); c++) {
                        const auto& v = cycles[c].v; int m = v.size(); long long d = 0; double sx = 0, sy = 0, cs = 0, sn = 0;
                        for (int z = 0; z < m; z++) {
                            d += (z % 2 == 0 ? -1 : 1) * (long long)D(v[z], v[(z + 1) % m]);
                            sx += X[v[z]]; sy += Y[v[z]];
                            if (curSmart >= 6) { double th = twoPiOverN * posA[v[z]]; cs += cos(th); sn += sin(th); }
                        }
                        cycDE[c] = d; cycX[c] = sx / max(1, m); cycY[c] = sy / max(1, m);
                        if (curSmart >= 6) {
                            double ang = atan2(sn, cs); if (ang < 0) ang += 2.0 * M_PI;
                            cycPos[c] = (int)(ang / twoPiOverN) % n;
                        }
                    }
                }
            }
            double bestScore = 0; Res& R = res[i];
            int batch = (stage == 2 && kids2 > 0) ? kids2 : KIDS; int tries = (int)min((long long)cycles.size(), (long long)batch * curMulti);
            vector<Cand> cands; Cand bc; bc.score = 0;
            for (int t = 0; t < tries; t++) {
                if (curMulti > 1 && t > 0 && t % batch == 0) { if (bc.score > 0) cands.push_back(std::move(bc)); bc = Cand(); bc.score = 0; bestScore = 0; }
                if (cycles[t].v.size() < 4) continue;
                vector<const ABCycle*> Es{&cycles[t]};
                if (stage == 2) {
                    auto absorbSubtours = [&](vector<const ABCycle*>& Ecur, vector<char>& usedC, long long& curDE, int maxRounds, bool allowSide) {
                        int bestOvNs = INT_MAX; long long bestOvDE = LLONG_MAX; size_t bestOvLen = Ecur.size();
                        int sideUsed = 0;
                        for (int rd = 0; rd < maxRounds; rd++) {
                            countOnly = true; evalChildSet(A, Ecur); int curNs = lastNs;
                            if (curNs < bestOvNs || (curNs == bestOvNs && curDE < bestOvDE)) { bestOvNs = curNs; bestOvDE = curDE; bestOvLen = Ecur.size(); }
                            if (curNs <= 1) { wUndo(); countOnly = false; break; }
                            vector<long long> ssz(curNs, 0);
                            for (int j = 0; j < (int)cuts.size(); j++) ssz[segSub[j]] += segLen(j);
                            int minS = 0; for (int s = 1; s < curNs; s++) if (ssz[s] < ssz[minS]) minS = s;
                            vector<pair<long long, int>> strad;
                            for (int c = 0; c < (int)cycles.size(); c++) {
                                if (usedC[c] || cycles[c].v.size() < 4) continue;
                                bool hasIn = false, hasOut = false;
                                for (int v : cycles[c].v) {
                                    int s = segSub[segOf(posA[v])];
                                    if (s == minS) hasIn = true; else hasOut = true;
                                    if (hasIn && hasOut) break;
                                }
                                if (hasIn && hasOut) strad.push_back({cycDE[c], c});
                            }
                            wUndo();
                            if (strad.empty()) { countOnly = false; break; }
                            sort(strad.begin(), strad.end());
                            int nTry = min((int)strad.size(), allowSide ? 12 : 8);
                            int bestC = -1, bestNs = curNs; long long bestCde = LLONG_MAX;
                            int sideC = -1; long long sideDe = LLONG_MAX;
                            for (int q = 0; q < nTry; q++) {
                                int c = strad[q].second;
                                if (curDE + cycDE[c] > deSlack + 40LL * gScale) continue;
                                Ecur.push_back(&cycles[c]);
                                evalChildSet(A, Ecur); int ns2 = lastNs; wUndo();
                                Ecur.pop_back();
                                bool imp = (ns2 < bestNs) || (ns2 == bestNs && ns2 < curNs && cycDE[c] < bestCde) || (ns2 == curNs && bestC < 0 && cycDE[c] < 0);
                                if (imp) { bestNs = ns2; bestC = c; bestCde = cycDE[c]; if (ns2 == 1 && cycDE[c] <= 0) break; }
                                else if (allowSide && sideUsed < 2 && ns2 == curNs && cycDE[c] <= 12LL * gScale && cycDE[c] < sideDe) { sideC = c; sideDe = cycDE[c]; }
                            }
                            countOnly = false;
                            if (bestC >= 0) {
                                Ecur.push_back(&cycles[bestC]); usedC[bestC] = 1; curDE += cycDE[bestC];
                                if (bestNs < bestOvNs || (bestNs == bestOvNs && curDE < bestOvDE)) { bestOvNs = bestNs; bestOvDE = curDE; bestOvLen = Ecur.size(); }
                                if (bestNs == 1) break;
                            } else if (sideC >= 0) {
                                Ecur.push_back(&cycles[sideC]); usedC[sideC] = 1; curDE += cycDE[sideC]; sideUsed++;
                            } else break;
                        }
                        if (allowSide && Ecur.size() > bestOvLen) {
                            while (Ecur.size() > bestOvLen) {
                                const ABCycle* backP = Ecur.back(); Ecur.pop_back();
                                int idxC = (int)(backP - cycles.data());
                                if (idxC >= 0 && idxC < (int)cycles.size()) { usedC[idxC] = 0; curDE -= cycDE[idxC]; }
                            }
                        }
                    };
                    int s4roll = (curSmart >= 4) ? (int)(rng() % 20) : -1;
                    if (curSmart >= 5 && (int)cycles.size() >= 4 && (curSmart == 6 ? (s4roll < 5) : (s4roll < 6))) {   // True Nagata EAX-Block2: Iterative Smallest-Subtour Absorption!
                        vector<char> usedC(cycles.size(), 0); usedC[t] = 1;
                        long long curDE = cycDE[t];
                        absorbSubtours(Es, usedC, curDE, curSmart == 6 ? 18 : 14, curSmart == 6);
                    } else if (curSmart == 6 && (int)cycles.size() >= 6 && s4roll < 10) {   // SMART=6: 1D Tour-Order Circular Interval Block (only 2 arc cuts on A!) + Boundary Absorption!
                        vector<pair<int, int>> ord; ord.reserve(cycles.size());
                        int dir = (int)(rng() % 3), p0 = cycPos[t];
                        for (int c = 0; c < (int)cycles.size(); c++) {
                            if (c == t || cycles[c].v.size() < 4) continue;
                            int fwd = (cycPos[c] - p0 + n) % n;
                            int bwd = (p0 - cycPos[c] + n) % n;
                            int key = (dir == 0) ? fwd : (dir == 1 ? bwd : min(fwd, bwd));
                            ord.push_back({key, c});
                        }
                        int cap = min((int)ord.size(), min(250, max(12, (int)cycles.size() * 2 / 3)));
                        if (cap < (int)ord.size()) partial_sort(ord.begin(), ord.begin() + cap, ord.end());
                        else sort(ord.begin(), ord.end());
                        long long cum = cycDE[t];
                        vector<int> goodK; long long bestCum = LLONG_MAX; int bestK = 0;
                        for (int k = 0; k < cap; k++) {
                            cum += cycDE[ord[k].second];
                            if (k >= 1 && cum <= deSlack) {
                                goodK.push_back(k + 1);
                                if (cum < bestCum) { bestCum = cum; bestK = k + 1; }
                            }
                        }
                        int pickK = 0;
                        if (!goodK.empty()) pickK = (rng() & 1) ? bestK : goodK[rng() % goodK.size()];
                        else if (cap >= 4) pickK = 2 + (int)(rng() % min(cap - 1, 40));
                        vector<char> usedC(cycles.size(), 0); usedC[t] = 1; long long curDE = cycDE[t];
                        for (int k = 0; k < pickK; k++) { int c = ord[k].second; Es.push_back(&cycles[c]); usedC[c] = 1; curDE += cycDE[c]; }
                        if (pickK > 0) absorbSubtours(Es, usedC, curDE, 8, true);
                    } else if (curSmart >= 4 && (int)cycles.size() >= 6 && (curSmart == 6 ? (s4roll < 15) : (curSmart == 5 ? (s4roll < 13) : (s4roll < 7)))) {   // True Nagata Spatial-Ball / Half-Plane EAX-Block (up to 250 AB-cycles) + boundary absorption!
                        vector<pair<double, int>> ord; ord.reserve(cycles.size());
                        bool halfPlane = (rng() & 1);
                        double ang = uniform_real_distribution<double>(0, 2 * M_PI)(rng), ca = cos(ang), sa = sin(ang);
                        double x0 = cycX[t], y0 = cycY[t];
                        for (int c = 0; c < (int)cycles.size(); c++) {
                            if (c == t || cycles[c].v.size() < 4) continue;
                            double dx = cycX[c] - x0, dy = cycY[c] - y0;
                            double key = halfPlane ? (ca * dx + sa * dy) : (dx * dx + dy * dy);
                            ord.push_back({key, c});
                        }
                        int cap = min((int)ord.size(), min(250, max(12, (int)cycles.size() * 2 / 3)));
                        if (cap < (int)ord.size()) partial_sort(ord.begin(), ord.begin() + cap, ord.end());
                        else sort(ord.begin(), ord.end());
                        long long cum = cycDE[t];
                        vector<int> goodK; long long bestCum = LLONG_MAX; int bestK = 0;
                        for (int k = 0; k < cap; k++) {
                            cum += cycDE[ord[k].second];
                            if (k >= 2 && cum <= deSlack) {
                                goodK.push_back(k + 1);
                                if (cum < bestCum) { bestCum = cum; bestK = k + 1; }
                            }
                        }
                        int pickK = 0;
                        if (!goodK.empty()) pickK = (rng() & 1) ? bestK : goodK[rng() % goodK.size()];
                        else if (cap >= 4) pickK = 3 + (int)(rng() % min(cap - 2, 40));
                        vector<char> usedC(cycles.size(), 0); usedC[t] = 1; long long curDE = cycDE[t];
                        for (int k = 0; k < pickK; k++) { int c = ord[k].second; Es.push_back(&cycles[c]); usedC[c] = 1; curDE += cycDE[c]; }
                        if (curSmart >= 5 && pickK > 0) absorbSubtours(Es, usedC, curDE, curSmart == 6 ? 8 : 6, curSmart == 6);
                    } else if (curSmart >= 3 && (int)cycles.size() >= 3 && (curSmart >= 5 ? (s4roll >= 18) : (curSmart == 4 ? (s4roll >= 17) : (rng() % 5 == 0)))) {   // Nagata EAX-Rand + SMART=6 Complement-Flip!
                        if (curSmart == 6 && (int)cycles.size() >= 5 && (int)cycles.size() <= 100 && (rng() & 1)) {
                            // Complement-flip: drop a small subset of cycles (1..min(10, sz/3)) and swap ALL others!
                            int nDrop = 1 + (int)(rng() % min(10, max(1, (int)cycles.size() / 3)));
                            vector<char> drop(cycles.size(), 0); drop[t] = 1;
                            for (int q = 1; q < nDrop; q++) drop[rng() % cycles.size()] = 1;
                            Es.clear();
                            for (int c = 0; c < (int)cycles.size(); c++) if (!drop[c] && cycles[c].v.size() >= 4) Es.push_back(&cycles[c]);
                            if (Es.empty()) Es.push_back(&cycles[t]);
                        } else if ((int)cycles.size() <= 40) {
                            for (int c = 0; c < (int)cycles.size(); c++) if (c != t && cycles[c].v.size() >= 4 && (rng() & 1) && (int)Es.size() < 24) Es.push_back(&cycles[c]);
                        } else {
                            vector<int> good;
                            for (int c = 0; c < (int)cycles.size(); c++) if (c != t && cycles[c].v.size() >= 4 && cycDE[c] <= 25LL * gScale) good.push_back(c);
                            if (good.empty()) for (int c = 0; c < (int)cycles.size(); c++) if (c != t && cycles[c].v.size() >= 4) good.push_back(c);
                            shuffle(good.begin(), good.end(), rng);
                            int take = min((int)good.size(), 1 + (int)(rng() % 12));
                            for (int q = 0; q < take; q++) Es.push_back(&cycles[good[q]]);
                        }
                    } else {
                    vector<int> extra; int maxExtra = 1 + rng() % blockMax;
                    if (curSmart >= 3) {   // find distant subtour-bridging AB-cycles anywhere in the tour!
                        countOnly = true; evalChildSet(A, Es); int ns0 = lastNs;
                        if (ns0 >= 2) {
                            vector<pair<long long, int>> bridges;
                            for (int c = 0; c < (int)cycles.size(); c++) {
                                if (c == t || cycles[c].v.size() < 4) continue;
                                int s0 = -1; bool spans = false;
                                for (int v : cycles[c].v) {
                                    int s = segSub[segOf(posA[v])];
                                    if (s0 < 0) s0 = s;
                                    else if (s != s0) { spans = true; break; }
                                }
                                if (spans) bridges.push_back({cycDE[c], c});
                            }
                            sort(bridges.begin(), bridges.end());
                            int bTake = min((int)bridges.size(), max(6, poolK * 2 / 3));
                            for (int q = 0; q < bTake; q++) extra.push_back(bridges[q].second);
                        }
                        wUndo(); countOnly = false;
                    }
                    vector<int> spExtra;
                    for (int v : cycles[t].v) { for (int kk = 0; kk < nbK; kk++) { int w = nbr[(size_t)v * KN + kk]; if (w < 0) break;
                        for (int q = 0; q < 2; q++) { int c = cycOf[2*w+q]; if (c >= 0 && c != t && find(extra.begin(), extra.end(), c) == extra.end() && find(spExtra.begin(), spExtra.end(), c) == spExtra.end()) spExtra.push_back(c); } } }
                    shuffle(spExtra.begin(), spExtra.end(), rng);
                    for (int c : spExtra) extra.push_back(c);
                    if (smartBlock && smartMode >= 2) {   // tabu search over distant bridges + neighbouring AB-cycles: fewest sub-tours, then best gain
                        if ((int)extra.size() > poolK) extra.resize(poolK);
                        int P = extra.size(); vector<char> in(P, 0), bestIn(P, 0); vector<int> tabu(P, -1);
                        auto evalSet = [&](long long& dEout) {
                            vector<const ABCycle*> T{&cycles[t]}; for (int q = 0; q < P; q++) if (in[q]) T.push_back(&cycles[extra[q]]);
                            long long d = 0; for (auto Ep : T) { const auto& v = Ep->v; int m = v.size(); for (int z = 0; z < m; z++) d += (z % 2 == 0 ? -1 : 1) * (long long)D(v[z], v[(z + 1) % m]); }
                            countOnly = true; evalChildSet(A, T); int ns = lastNs; wUndo(); countOnly = false; dEout = d; return ns;
                        };
                        long long dE0; int ns0 = evalSet(dE0); int bestNs = ns0; long long bestDE = dE0;
                        for (int it = 0; it < tabuIt && bestNs > 1; it++) {
                            int bq = -1, bns = INT_MAX; long long bde = LLONG_MAX;
                            for (int q = 0; q < P; q++) {
                                in[q] ^= 1; long long de; int ns = evalSet(de); in[q] ^= 1;
                                bool better = ns < bns || (ns == bns && de < bde);
                                bool aspire = ns < bestNs || (ns == bestNs && de < bestDE);
                                if (tabu[q] > it && !aspire) continue;
                                if (better) { bns = ns; bde = de; bq = q; }
                            }
                            if (bq < 0) break;
                            in[bq] ^= 1; tabu[bq] = it + 2 + (int)(rng() % 3);
                            if (bns < bestNs || (bns == bestNs && bde < bestDE)) { bestNs = bns; bestDE = bde; bestIn = in; }
                        }
                        for (int q = 0; q < P; q++) if (bestIn[q]) Es.push_back(&cycles[extra[q]]);
                    } else if (smartBlock) {   // greedily add the neighbouring AB-cycle that leaves the fewest sub-tours to repair
                        if (extra.size() > 12) extra.resize(12);
                        countOnly = true; evalChildSet(A, Es); int curNs = lastNs; wUndo();
                        vector<char> used(extra.size(), 0);
                        for (int add = 0; add < blockMax && curNs > 1; add++) {
                            int bq = -1, bns = curNs;
                            for (int q = 0; q < (int)extra.size(); q++) if (!used[q]) {
                                Es.push_back(&cycles[extra[q]]); evalChildSet(A, Es); int ns = lastNs; wUndo(); Es.pop_back();
                                if (ns < bns) { bns = ns; bq = q; }
                            }
                            if (bq < 0) break;
                            used[bq] = 1; Es.push_back(&cycles[extra[bq]]); curNs = bns;
                        }
                        countOnly = false;
                    } else for (int q = 0; q < (int)extra.size() && q < maxExtra; q++) Es.push_back(&cycles[extra[q]]);
                    }
                }
                long long dE = 0;
                for (auto Ep : Es) { const auto& v = Ep->v; int m = v.size(); for (int q = 0; q < m; q++) dE += (q % 2 == 0 ? -1 : 1) * (long long)D(v[q], v[(q + 1) % m]); }
                if (dE > (stage == 2 ? deSlack : 0)) continue;
                long long L = evalChildSet(A, Es);
                long long dL = L - A.len; if (dL > 0 || (dL == 0 && !allowTie)) { wUndo(); continue; }
                double score;
                if (dL == 0) { double dH = entropyDelta(); if (dH <= 1e-12) { wUndo(); continue; } score = 1e-9 * dH; }
                else if (greedy) score = (double)-dL;
                else { double dH = entropyDelta(); score = dH >= 0 ? 1e18 - dL : (double)dL / dH; }
                if (score > bestScore) { bestScore = score; if (curMulti > 1) { bc.score = score; bc.dL = dL; bc.ops = ops; } else { R.len = L; R.ops = ops; R.got = true; } }
                wUndo();
            }
            if (curMulti > 1) { if (bc.score > 0) cands.push_back(std::move(bc)); if (!cands.empty()) { R.len = A.len + combine(cands, R.ops); R.got = true; } }
        }
        for (int i = 0; i < POP; i++) if (res[i].got) {   // apply in pair order (each individual is parent A exactly once)
            Indi& A = pop[perm[i]];
            for (auto& e : res[i].ops) { int a = e[1], b = e[2];
                if (e[0] == 0) { if (A.lk[2*a] == b) A.lk[2*a] = -1; else A.lk[2*a+1] = -1; if (A.lk[2*b] == a) A.lk[2*b] = -1; else A.lk[2*b+1] = -1; freq[ek(a, b)]--; }
                else { if (A.lk[2*a] < 0) A.lk[2*a] = b; else A.lk[2*a+1] = b; if (A.lk[2*b] < 0) A.lk[2*b] = a; else A.lk[2*b+1] = a; freq[ek(a, b)]++; } }
            A.len = res[i].len; A.ordOk = false;
            if (getenv("CHECK")) { auto o = orderOf(A.lk); vector<char> sn(n, 0); int cnt = 0; for (int v : o) if (!sn[v]) { sn[v] = 1; cnt++; } if (cnt != n) { fprintf(stderr, "child is not a single tour\n"); exit(1); } }
            if (getenv("CHECK") && lenOf(A.lk) != A.len) { fprintf(stderr, "child length mismatch %lld vs %lld\n", lenOf(A.lk), A.len); exit(1); }
        }
        long long s = 0; for (auto& I : pop) s += I.len; int b = bestOf();
        if (pop[b].len < lastSaved && el() - lastSaveT >= 60) {   // checkpoint: keep the best tour on disk during long runs
            writeTour(outF, pop[b].lk); lastSaved = pop[b].len; lastSaveT = el(); }
        static long long bestTrueInt = LLONG_MAX;
        if (gSubInt != 0) {
            long long tl = trueLenOf(pop[b].lk);
            if (tl < bestTrueInt) { bestTrueInt = tl; if (getenv("TRUE_OUT")) writeTour(getenv("TRUE_OUT"), pop[b].lk); }
            if (gen % 10 == 0) {
                for (int pi = 0; pi < POP; pi++) if (pi != b && pop[pi].len <= pop[b].len + 5LL * gScale) {
                    long long t2 = trueLenOf(pop[pi].lk);
                    if (t2 < bestTrueInt) { bestTrueInt = t2; if (getenv("TRUE_OUT")) writeTour(getenv("TRUE_OUT"), pop[pi].lk); }
                }
            }
            if (getenv("TARGET") && bestTrueInt <= atoll(getenv("TARGET"))) { printf("%.1f true target %lld reached at gen %d\n", el(), bestTrueInt, gen); break; }
        } else {
            if (getenv("TARGET") && pop[b].len + gOff <= atoll(getenv("TARGET"))) { printf("%.1f target reached at gen %d\n", el(), gen); break; }
        }
        int varE = -1;
        auto countVarE = [&]() { if (varE < 0) { varE = 0; for (auto& kv : freq) if (kv.second > 0 && kv.second < POP) varE++; } return varE; };
        if (gen % 10 == 0 || el() >= limit) {
            if (gSubInt != 0) printf("%.1f gen=%d best=%lld true=%lld avg=%.0f var=%d\n", el(), gen, pop[b].len, bestTrueInt, (double)s / POP, countVarE());
            else printf("%.1f gen=%d best=%lld avg=%.0f var=%d\n", el(), gen, pop[b].len, (double)s / POP, countVarE());
            if (getenv("PROF")) printf("   AB %.1fs child %.1fs (%lld, multi %lld) entropy %.1fs\n", tAB, tMC, nMC, nMulti, tEN);
            fflush(stdout);
        }
        int stallMax = getenv("STALL") ? atoi(getenv("STALL")) : 1500 / KIDS;
        if (stage == 1 && getenv("STALL1")) stallMax = atoi(getenv("STALL1"));   // separate stall limit for stage 1 (MULTI generations do much more work each)
        double avgNow = (double)s / POP;
        bool conv = (avgNow - pop[b].len < 0.5 * gScale) && (allowTie || getenv("NOCONV") ? (countVarE() == 0) : true);
        if (pop[b].len < lastBest || avgNow < lastAvg - 0.5 * gScale) { if (pop[b].len < lastBest) lastBest = pop[b].len; lastAvg = min(lastAvg, avgNow); stall = 0; } else stall++;
        double spread = ((double)s / POP - pop[b].len) / (double)(pop[b].len + gOff);
        double sw = getenv("SWITCH") ? atof(getenv("SWITCH")) : 1e-3;
        if (stage == 1 && !getenv("NOSTAGE2") && spread < sw) { stage = 2; stall = 0; lastAvg = avgNow; printf("%.1f stage 2 (block E-sets, spread %.5f) at gen %d best=%lld\n", el(), spread, gen, pop[b].len); fflush(stdout); }
        else if (stage == 2 && s2Adaptive && !s2Deep && (stall >= s2GateStall || el() >= 0.72 * limit || conv)) {
            s2Deep = true; stall = 0; lastAvg = avgNow;
            printf("%.1f stage 2B (SMART=6 + REPAIR_POL=%lld) at gen %d best=%lld\n", el(), repairPolTarget / max(1, gScale), gen, pop[b].len); fflush(stdout);
        }
        else if (stall > stallMax || conv) {
            if (stage == 1 && !conv && !getenv("NOSTAGE2")) { stage = 2; stall = 0; lastAvg = avgNow; printf("%.1f stage 2 (block E-sets) at gen %d best=%lld\n", el(), gen, pop[b].len); fflush(stdout); }
            else if (refreshLeft > 0) {   // rebuild the worse part of the population from kicked copies of the better part
                refreshLeft--;
                vector<int> idx(POP); iota(idx.begin(), idx.end(), 0); sort(idx.begin(), idx.end(), [&](int x, int y) { return pop[x].len < pop[y].len; });
                int keep = POP / 3; int mutK = getenv("RMUT") ? atoi(getenv("RMUT")) : 15;
                #pragma omp parallel for schedule(dynamic, 1)
                for (int r = keep; r < POP; r++) {
                    rng.seed(baseSeed * 99991ULL + gen * 131ULL + r);
                    vector<int> o = orderOf(pop[idx[rng() % keep]].lk); kickCopy(o, mutK); twoOpt(o);
                    pop[idx[r]].lk = lkOf(o); pop[idx[r]].len = lenOf(pop[idx[r]].lk); pop[idx[r]].ordOk = false;
                }
                freq.clear(); for (auto& I : pop) addTourEdges(I.lk, +1);
                stage = 1; stall = 0; lastAvg = 1e300;
                long long s2 = 0; for (auto& I : pop) s2 += I.len;
                printf("%.1f refresh at gen %d best=%lld new avg=%.0f\n", el(), gen, pop[bestOf()].len, (double)s2 / POP); fflush(stdout);
            }
            else break;
        }
        if (!ckF.empty() && (gStop || el() - lastCk >= 300)) {
            bool stopping = gStop; ck.n = n; ck.pop = POP; ck.seed = (long long)baseSeed; ck.inst = instHash(); ck.gen = gen; ck.stage = stage; ck.stall = stall;
            ck.refreshLeft = refreshLeft; ck.lastBest = lastBest; ck.lastAvg = lastAvg; ck.elapsed = el();
            bool ok = saveCk(ckF, ck, mainRng, pop); lastCk = el();
            if (!ok) fprintf(stderr, "could not write checkpoint %s\n", ckF.c_str());
            if (stopping) { writeTour(outF, pop[bestOf()].lk); printf("%.1f paused at gen %d best=%lld checkpoint %s\n", el(), gen, pop[bestOf()].len, ok ? "saved" : "FAILED"); return ok ? 75 : 76; }
        }
    }
    int b = bestOf();
    if (lenOf(pop[b].lk) != pop[b].len) fprintf(stderr, "length mismatch %lld vs %lld\n", lenOf(pop[b].lk), pop[b].len);
    writeTour(outF, pop[b].lk);
    if (getenv("POPDUMP")) {   // write POPDUMPN tours of the final population (best first, then evenly spaced by length) as <prefix><k>.tour
        vector<int> idx(POP); iota(idx.begin(), idx.end(), 0); sort(idx.begin(), idx.end(), [&](int x, int y) { return pop[x].len < pop[y].len; });
        int m = min(POP, getenv("POPDUMPN") ? atoi(getenv("POPDUMPN")) : POP);
        for (int k = 0; k < m; k++) writeTour((string(getenv("POPDUMP")) + to_string(k) + ".tour").c_str(), pop[idx[(long long)k * POP / m]].lk);
    }
    printf("%lld VALID time=%.1f\n", pop[b].len, el());
}
