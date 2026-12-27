// Held-Karp lower bound (1-tree Lagrangian relaxation) for TSPLIB EUC_2D instances.
// Original code, no third-party solver code. Deterministic.
//   Ascent: subgradient on a sparse K-nearest graph (fast).
//   Certificate: final 1-tree recomputed EXACTLY on the complete graph (dense Prim),
//   so the reported bound is valid for every tour, not just tours inside the sparse graph.
// Usage: ./hk file.tsp UB [maxIter] [pi_out]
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

static int n;
static vector<double> X, Y;
static inline int C(int a, int b) {
    double dx = X[a] - X[b], dy = Y[a] - Y[b];
    return DR(sqrt(dx * dx + dy * dy));
}

static vector<int> knn(int K) {
    double minx = *min_element(X.begin(), X.end()), maxx = *max_element(X.begin(), X.end());
    double miny = *min_element(Y.begin(), Y.end()), maxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0));
    double cw = max(maxx - minx, 1e-9) / G * 1.000001, ch = max(maxy - miny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - minx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - miny) / ch)); };
    for (int i = 0; i < n; i++) cell[cy(i) * G + cx(i)].push_back(i);
    vector<int> nb((size_t)n * K);
    vector<pair<double,int>> cand;
    for (int i = 0; i < n; i++) {
        int x0 = cx(i), y0 = cy(i); cand.clear();
        for (int r = 0; r <= G; r++) {
            for (int yy = y0 - r; yy <= y0 + r; yy++) for (int xx = x0 - r; xx <= x0 + r; xx++) {
                if (max(abs(yy - y0), abs(xx - x0)) != r || xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                for (int j : cell[yy * G + xx]) if (j != i) cand.push_back({(X[i]-X[j])*(X[i]-X[j])+(Y[i]-Y[j])*(Y[i]-Y[j]), j});
            }
            if ((int)cand.size() >= K) {
                nth_element(cand.begin(), cand.begin() + K - 1, cand.end());
                double lim = r * min(cw, ch);
                if (cand[K - 1].first <= lim * lim) break;
            }
        }
        partial_sort(cand.begin(), cand.begin() + K, cand.end());
        for (int k = 0; k < K; k++) nb[(size_t)i * K + k] = cand[k].second;
    }
    return nb;
}



// Quadrant neighbours: the Kq nearest points in each of the 4 quadrants around a point (grid search,
// at most 60 rings). Adds "cross-row" edges that plain nearest-neighbour lists miss on grid-like inputs.
static vector<vector<int>> quadNbr(int Kq) {
    double mnx = *min_element(X.begin(), X.end()), mxx = *max_element(X.begin(), X.end());
    double mny = *min_element(Y.begin(), Y.end()), mxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0));
    double cw = max(mxx - mnx, 1e-9) / G * 1.000001, ch = max(mxy - mny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - mnx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - mny) / ch)); };
    for (int i = 0; i < n; i++) cell[cy(i) * G + cx(i)].push_back(i);
    vector<vector<int>> res(n);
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
        for (auto& v : q) { int m = min((int)v.size(), Kq); partial_sort(v.begin(), v.begin() + m, v.end()); for (int k = 0; k < m; k++) res[i].push_back(v[k].second); }
    }
    return res;
}

// Make the sparse neighbour graph connected (nearest-neighbour graphs of clustered inputs can split):
// walk the points in x order (then y) and join consecutive points from different components.
// Node 'skip' is left out of the connectivity test (the 1-tree keeps node 0 aside).
static void connectGraph(vector<vector<int>>& A, int skip) {
    // Join components of the sparse graph by short edges: every component except the largest gets its
    // two shortest edges to points of other components (grid ring search); repeat until connected.
    vector<int> uf(n); iota(uf.begin(), uf.end(), 0);
    function<int(int)> f = [&](int x) { while (uf[x] != x) x = uf[x] = uf[uf[x]]; return x; };
    for (int i = 0; i < n; i++) if (i != skip) for (int j : A[i]) if (j != skip) uf[f(i)] = f(j);
    double mnx = *min_element(X.begin(), X.end()), mxx = *max_element(X.begin(), X.end());
    double mny = *min_element(Y.begin(), Y.end()), mxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0));
    double cw = max(mxx - mnx, 1e-9) / G * 1.000001, ch = max(mxy - mny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - mnx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - mny) / ch)); };
    for (int i = 0; i < n; i++) if (i != skip) cell[cy(i) * G + cx(i)].push_back(i);
    int added = 0;
    for (int round = 0; round < 64; round++) {
        map<int, vector<int>> comp; for (int i = 0; i < n; i++) if (i != skip) comp[f(i)].push_back(i);
        if (comp.size() <= 1) break;
        int big = -1; size_t bs = 0; for (auto& kv : comp) if (kv.second.size() > bs) { bs = kv.second.size(); big = kv.first; }
        vector<array<int,2>> add;
        for (auto& kv : comp) {
            if (kv.first == big) continue;
            int r0 = kv.first; double b1 = 1e300, b2 = 1e300; int e1a = -1, e1b = -1, e2a = -1, e2b = -1;
            for (int p : kv.second) {
                int x0 = cx(p), y0 = cy(p);
                for (int r = 0; r <= G; r++) {
                    double lim = (r - 1) * min(cw, ch); if (lim > 0 && lim * lim > b2) break;
                    for (int yy = y0 - r; yy <= y0 + r; yy++) for (int xx = x0 - r; xx <= x0 + r; xx++) {
                        if (max(abs(yy - y0), abs(xx - x0)) != r || xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                        for (int q : cell[yy * G + xx]) if (f(q) != r0) {
                            double d = (X[p]-X[q])*(X[p]-X[q]) + (Y[p]-Y[q])*(Y[p]-Y[q]);
                            if (d < b1) { if (q != e1b) { b2 = b1; e2a = e1a; e2b = e1b; } b1 = d; e1a = p; e1b = q; }
                            else if (d < b2 && q != e1b) { b2 = d; e2a = p; e2b = q; }
                        }
                    }
                }
            }
            if (e1a >= 0) add.push_back({e1a, e1b});
            if (e2a >= 0) add.push_back({e2a, e2b});
        }
        for (auto& e : add) { A[e[0]].push_back(e[1]); A[e[1]].push_back(e[0]); uf[f(e[0])] = f(e[1]); added++; }
    }
    if (added) fprintf(stderr, "connected sparse graph with %d bridge edges\n", added);
}

// Sparse 1-tree: MST on nodes 1..n-1 over sparse graph (Prim + heap), plus 2 cheapest edges at node 0.
// Returns weight (modified costs) and degrees.
static vector<int> off, adjv;  // CSR (symmetric)
static double oneTreeSparse(const vector<double>& pi, vector<int>& deg) {
    deg.assign(n, 0);
    vector<double> key(n, 1e300); vector<int> par(n, -1); vector<char> in(n, 0);
    priority_queue<pair<double,int>, vector<pair<double,int>>, greater<>> pq;
    double W = 0; int cnt = 0;
    key[1] = 0; pq.push({0, 1});
    in[0] = 1;  // node 0 excluded from MST
    while (!pq.empty()) {
        auto [k, u] = pq.top(); pq.pop();
        if (in[u] || k != key[u]) continue;
        in[u] = 1; cnt++; W += k;
        if (par[u] >= 0) { deg[u]++; deg[par[u]]++; }
        for (int e = off[u]; e < off[u + 1]; e++) {
            int v = adjv[e]; if (in[v]) continue;
            double c = C(u, v) + pi[u] + pi[v];
            if (c < key[v]) { key[v] = c; par[v] = u; pq.push({c, v}); }
        }
    }
    if (cnt != n - 1) return -1;  // sparse graph disconnected (should not happen)
    double b1 = 1e300, b2 = 1e300; int j1 = -1, j2 = -1;
    for (int e = off[0]; e < off[1]; e++) {
        int v = adjv[e]; double c = C(0, v) + pi[0] + pi[v];
        if (c < b1) { b2 = b1; j2 = j1; b1 = c; j1 = v; } else if (c < b2) { b2 = c; j2 = v; }
    }
    deg[0] = 2; deg[j1]++; deg[j2]++;
    return W + b1 + b2;
}

// Exact 1-tree on the COMPLETE graph (dense Prim, O(n^2)) in pure int64 arithmetic.
// Penalties are fixed-point integers p_i = round(pi_i * S). Any penalty vector gives a
// valid Lagrangian bound, so rounding pi costs a hair of bound but keeps it exact.
static const long long S = 1LL << 20;
static long long oneTreeDenseExact(const vector<long long>& p) {
    vector<long long> key(n, LLONG_MAX); vector<char> in(n, 0);
    in[0] = 1;
    int u = 1; in[u] = 1; long long W = 0;
    for (int step = 1; step < n - 1; step++) {
        long long bestK = LLONG_MAX; int bestV = -1;
        #pragma omp parallel
        {
            long long lk = LLONG_MAX; int lv = -1;
            #pragma omp for schedule(static)
            for (int v = 1; v < n; v++) {
                if (in[v]) continue;
                long long c = (long long)C(u, v) * S + p[u] + p[v];
                if (c < key[v]) key[v] = c;
                if (key[v] < lk) { lk = key[v]; lv = v; }
            }
            #pragma omp critical
            { if (lk < bestK || (lk == bestK && lv < bestV)) { bestK = lk; bestV = lv; } }
        }
        in[bestV] = 1; W += bestK; u = bestV;
    }
    vector<long long> c0(n - 1);
    for (int v = 1; v < n; v++) c0[v - 1] = (long long)C(0, v) * S + p[0] + p[v];
    partial_sort(c0.begin(), c0.begin() + 2, c0.end());
    return W + c0[0] + c0[1];   // scaled 1-tree weight
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s file.tsp UB [maxIter] [pi_out]\n", argv[0]); return 1; }
    double UB = atof(argv[2]);           // <= 0: self-calibrating target (best bound + autoEps)
    double autoEps = getenv("HKEPS") ? atof(getenv("HKEPS")) : 0.005;
    int maxIter = argc > 3 ? atoi(argv[3]) : 3000;
    ifstream in(argv[1]); string line;
    while (getline(in, line)) {
        if (line.find("DIMENSION") != string::npos) n = stoi(line.substr(line.find(':') + 1));
        if (line.find("CEIL_2D") != string::npos) gCeil = true;
        if (line.find("NODE_COORD_SECTION") != string::npos) break;
    }
    X.resize(n); Y.resize(n);
    for (int i = 0; i < n; i++) { int id; in >> id >> X[i] >> Y[i]; }
    auto t0 = chrono::steady_clock::now();
    auto el = [&] { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };

    const int K = 12;
    auto nb = knn(K);
    vector<vector<int>> A(n);
    for (int i = 0; i < n; i++) for (int k = 0; k < K; k++) { int j = nb[(size_t)i*K+k]; A[i].push_back(j); A[j].push_back(i); }
    int KQ = getenv("KQ") ? atoi(getenv("KQ")) : (getenv("ADDQ") ? 2 : 0);
    vector<vector<int>> QN; if (KQ > 0) { QN = quadNbr(KQ); for (int i = 0; i < n; i++) for (int j : QN[i]) { A[i].push_back(j); A[j].push_back(i); } }
    connectGraph(A, 0);
    off.assign(n + 1, 0);
    for (int i = 0; i < n; i++) { sort(A[i].begin(), A[i].end()); A[i].erase(unique(A[i].begin(), A[i].end()), A[i].end()); off[i+1] = off[i] + A[i].size(); }
    adjv.reserve(off[n]); for (auto& a : A) for (int j : a) adjv.push_back(j);
    fprintf(stderr, "sparse graph: %d arcs (%.1fs)\n", off[n], el());

    vector<double> pi(n, 0), bestPi(n, 0), vprev(n, 0);
    vector<int> deg;
    double best = -1e300, lambda = 2.0;
    int sinceImp = 0;
    double hkTime = getenv("HKTIME") ? atof(getenv("HKTIME")) : 0;   // optional wall-clock cap for the ascent
    for (int it = 0; it < maxIter && lambda > 1e-5; it++) {
        if (hkTime > 0 && it > 0 && el() > hkTime) { fprintf(stderr, "ascent stopped by HKTIME after %d iterations\n", it); break; }
        double W = oneTreeSparse(pi, deg);
        double sumPi = 0; for (double p : pi) sumPi += p;
        double L = W - 2 * sumPi;
        long long norm = 0; for (int i = 0; i < n; i++) norm += (long long)(deg[i] - 2) * (deg[i] - 2);
        if (L > best + 1e-9) { best = L; bestPi = pi; sinceImp = 0; } else if (++sinceImp >= 30) { lambda /= 2; sinceImp = 0; pi = bestPi; }
        if (norm == 0) { fprintf(stderr, "1-tree is a tour: bound is optimal\n"); break; }
        double target = UB > 0 ? UB : (best > -1e299 ? best : L) * (1 + autoEps);
        double t = lambda * (target - L) / norm;
        for (int i = 0; i < n; i++) { double v = deg[i] - 2; pi[i] += t * (0.7 * v + 0.3 * vprev[i]); vprev[i] = v; }
        if (it % 100 == 0) fprintf(stderr, "it=%d L=%.1f best=%.1f gap=%.4f%% lambda=%.5f (%.0fs)\n", it, L, best, (UB-best)/UB*100, lambda, el());
    }
    fprintf(stderr, "ascent best (sparse) %.2f  (%.0fs)\n", best, el());
    if (getenv("NODENSE")) {   // candidates only: write fixed-point penalties, skip the certificate
        if (argc > 4) { FILE* f = fopen(argv[4], "w"); for (double p : bestPi) fprintf(f, "%lld\n", llround(p * 1048576.0)); fclose(f); }
        printf("ascent-only lower bound (sparse graph, not certified): %.1f  time %.1fs\n", best, el());
        return 0;
    }
    vector<long long> P(n); long long sumP = 0;
    for (int i = 0; i < n; i++) { P[i] = llround(bestPi[i] * S); sumP += P[i]; }
    long long LBs = oneTreeDenseExact(P) - 2 * sumP;          // exact, scaled by S
    long long LBint = LBs >= 0 ? (LBs + S - 1) / S : -((-LBs) / S); // exact ceiling
    printf("CERTIFIED lower bound (complete graph, exact int64): %.6f -> %lld\n", (double)LBs / S, LBint);
    printf("gap to UB %.0f: %.0f (%.4f%%)  time %.0fs\n", UB, UB - LBint, (UB - LBint) / UB * 100, el());
    if (argc > 4) { FILE* f = fopen(argv[4], "w"); for (long long p : P) fprintf(f, "%lld\n", p); fclose(f); }  // integer certificate, scale 2^20
}
