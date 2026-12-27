// Alpha-nearness candidate lists (original code; the idea follows Helsgaun's LKH paper).
// With Held-Karp penalties pi, modified cost c'(i,j) = d(i,j) + pi_i + pi_j. Build the minimum
// spanning tree on a sparse K-nearest graph under c'. alpha(i,j) = c'(i,j) - (largest c' edge on
// the tree path between i and j): the cost increase of forcing edge (i,j) into the tree.
// Path maxima come from binary-lifting ancestor tables. Output: for each city, its KOUT
// lowest-alpha candidates among its KIN nearest neighbours, one line per city (0-based ids),
// sorted by plain distance.
// Usage: ./alpha file.tsp pi_fixedpoint.txt out.cand [KIN=16] [KOUT=8]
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
using namespace std;
// distance rounding: TSPLIB EUC_2D (nearest) or CEIL_2D (round up), chosen from the file header
static bool gCeil = false;
static inline int DR(double s) { return gCeil ? (int)ceil(s) : (int)(s + 0.5); }
static int n; static vector<double> X, Y, PI;
static inline int D(int a, int b) { double dx = X[a]-X[b], dy = Y[a]-Y[b]; return DR(sqrt(dx*dx+dy*dy)); }
static inline double Cm(int a, int b) { return D(a, b) + PI[a] + PI[b]; }

static vector<int> knn(int K) {
    double mnx = *min_element(X.begin(), X.end()), mxx = *max_element(X.begin(), X.end());
    double mny = *min_element(Y.begin(), Y.end()), mxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0));
    double cw = max(mxx - mnx, 1e-9) / G * 1.000001, ch = max(mxy - mny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - mnx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - mny) / ch)); };
    for (int i = 0; i < n; i++) cell[cy(i) * G + cx(i)].push_back(i);
    vector<int> nb((size_t)n * K); vector<pair<double,int>> c;
    for (int i = 0; i < n; i++) {
        int x0 = cx(i), y0 = cy(i); c.clear();
        for (int r = 0; r <= G; r++) {
            for (int yy = y0 - r; yy <= y0 + r; yy++) for (int xx = x0 - r; xx <= x0 + r; xx++) {
                if (max(abs(yy - y0), abs(xx - x0)) != r || xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                for (int j : cell[yy * G + xx]) if (j != i) c.push_back({(X[i]-X[j])*(X[i]-X[j]) + (Y[i]-Y[j])*(Y[i]-Y[j]), j});
            }
            if ((int)c.size() >= K) { nth_element(c.begin(), c.begin() + K - 1, c.end()); double lim = r * min(cw, ch); if (c[K-1].first <= lim * lim) break; }
        }
        partial_sort(c.begin(), c.begin() + K, c.end());
        for (int k = 0; k < K; k++) nb[(size_t)i * K + k] = c[k].second;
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

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s file.tsp pi.txt out.cand [KIN] [KOUT]\n", argv[0]); return 1; }
    int KIN = argc > 4 ? atoi(argv[4]) : 16, KOUT = argc > 5 ? atoi(argv[5]) : 8;
    ifstream in(argv[1]); string line;
    while (getline(in, line)) {
        if (line.find("DIMENSION") != string::npos) n = stoi(line.substr(line.find(':') + 1));
        if (line.find("CEIL_2D") != string::npos) gCeil = true;
        if (line.find("NODE_COORD_SECTION") != string::npos) break;
    }
    X.resize(n); Y.resize(n); PI.assign(n, 0);
    for (int i = 0; i < n; i++) { int id; in >> id >> X[i] >> Y[i]; }
    { ifstream pf(argv[2]); for (int i = 0; i < n; i++) { long long v; pf >> v; PI[i] = v / 1048576.0; } }
    // sparse graph for the MST: 12 nearest (symmetric)
    const int KM = 12;
    auto nbM = knn(max(KM, KIN));
    int KK = max(KM, KIN);
    vector<vector<int>> A(n);
    for (int i = 0; i < n; i++) for (int k = 0; k < KM; k++) { int j = nbM[(size_t)i * KK + k]; A[i].push_back(j); A[j].push_back(i); }
    int KQ = getenv("KQ") ? atoi(getenv("KQ")) : (getenv("ADDQ") ? 2 : 0);
    vector<vector<int>> QN; if (KQ > 0) { QN = quadNbr(KQ); for (int i = 0; i < n; i++) for (int j : QN[i]) { A[i].push_back(j); A[j].push_back(i); } }
    connectGraph(A, -1);
    // Prim on modified costs
    vector<double> key(n, 1e300); vector<int> par(n, -1); vector<char> inT(n, 0);
    priority_queue<pair<double,int>, vector<pair<double,int>>, greater<>> pq;
    key[0] = 0; pq.push({0, 0}); int cnt = 0;
    vector<int> order; order.reserve(n);
    while (!pq.empty()) {
        auto [k, u] = pq.top(); pq.pop();
        if (inT[u] || k != key[u]) continue;
        inT[u] = 1; cnt++; order.push_back(u);
        for (int v : A[u]) if (!inT[v]) { double c = Cm(u, v); if (c < key[v]) { key[v] = c; par[v] = u; pq.push({c, v}); } }
    }
    if (cnt != n) { fprintf(stderr, "sparse graph disconnected (%d)\n", cnt); return 2; }
    // binary lifting: up[l][v], mx[l][v] = max edge on the 2^l steps above v
    int LOG = 1; while ((1 << LOG) < n) LOG++;
    vector<vector<int>> up(LOG, vector<int>(n)); vector<vector<double>> mx(LOG, vector<double>(n, 0));
    vector<int> depth(n, 0);
    for (int u : order) {
        if (par[u] < 0) { up[0][u] = u; mx[0][u] = 0; depth[u] = 0; }
        else { up[0][u] = par[u]; mx[0][u] = Cm(u, par[u]); depth[u] = depth[par[u]] + 1; }
    }
    for (int l = 1; l < LOG; l++) for (int v = 0; v < n; v++) {
        int m = up[l-1][v]; up[l][v] = up[l-1][m]; mx[l][v] = max(mx[l-1][v], mx[l-1][m]);
    }
    auto pathMax = [&](int a, int b) {
        double best = 0;
        if (depth[a] < depth[b]) swap(a, b);
        int diff = depth[a] - depth[b];
        for (int l = 0; diff; l++, diff >>= 1) if (diff & 1) { best = max(best, mx[l][a]); a = up[l][a]; }
        if (a == b) return best;
        for (int l = LOG - 1; l >= 0; l--) if (up[l][a] != up[l][b]) { best = max({best, mx[l][a], mx[l][b]}); a = up[l][a]; b = up[l][b]; }
        return max({best, mx[0][a], mx[0][b]});
    };
    ofstream out(argv[3]);
    long long tree = 0;
    for (int i = 0; i < n; i++) {
        vector<tuple<double,int,int>> c;   // (alpha, dist, j)
        vector<int> pool; for (int k = 0; k < KIN; k++) pool.push_back(nbM[(size_t)i * KK + k]);
        if (KQ > 0) for (int j : QN[i]) if (find(pool.begin(), pool.end(), j) == pool.end()) pool.push_back(j);
        for (int j : pool) {
            double a = (par[i] == j || par[j] == i) ? 0.0 : Cm(i, j) - pathMax(i, j);
            if (a < 1e-9) a = 0;
            c.emplace_back(a, D(i, j), j);
        }
        sort(c.begin(), c.end());
        c.resize(KOUT);
        if (getenv("ADDQ") && KQ > 0) for (int j : QN[i]) { bool f = false; for (auto& t : c) if (get<2>(t) == j) f = true; if (!f) c.emplace_back(1e18, D(i, j), j); }
        sort(c.begin(), c.end(), [](auto& x, auto& y) { return get<1>(x) < get<1>(y) || (get<1>(x) == get<1>(y) && get<2>(x) < get<2>(y)); });
        for (size_t k = 0; k < c.size(); k++) { out << get<2>(c[k]) << (k + 1 < c.size() ? ' ' : '\n'); if (get<0>(c[k]) == 0) tree++; }
    }
    fprintf(stderr, "done: %d cities, KIN=%d KOUT=%d, zero-alpha picks %lld\n", n, KIN, KOUT, tree);
}
