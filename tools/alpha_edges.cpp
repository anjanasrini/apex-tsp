// alpha_edges.cpp: Compute exact Held-Karp alpha-nearness for all 24-kNN + ml.cand edges
// and dump all edges with alpha <= max_alpha (0-based: u v alpha) + histogram.
// Usage: ./alpha_edges file.tsp pi.txt cand.txt tour.tour out_alpha.txt max_alpha
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
using namespace std;

static bool gCeil = false;
static inline int DR(double s) { return gCeil ? (int)ceil(s) : (int)(s + 0.5); }
static int n = 0;
static vector<double> X, Y, PI;
static inline int D(int a, int b) { double dx = X[a] - X[b], dy = Y[a] - Y[b]; return DR(sqrt(dx * dx + dy * dy)); }
static inline double Cm(int a, int b) { return D(a, b) + PI[a] + PI[b]; }
static inline uint64_t ek(int a, int b) { if (a > b) swap(a, b); return (uint64_t)a * 1000000ULL + (uint64_t)b; }

static vector<int> knn(int K) {
    double mnx = *min_element(X.begin(), X.end()), mxx = *max_element(X.begin(), X.end());
    double mny = *min_element(Y.begin(), Y.end()), mxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0));
    double cw = max(mxx - mnx, 1e-9) / G * 1.000001, ch = max(mxy - mny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - mnx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - mny) / ch)); };
    for (int i = 0; i < n; i++) cell[cy(i) * G + cx(i)].push_back(i);
    vector<int> nb((size_t)n * K);
    vector<pair<double, int>> c;
    for (int i = 0; i < n; i++) {
        int x0 = cx(i), y0 = cy(i);
        c.clear();
        for (int r = 0; r <= G; r++) {
            for (int yy = y0 - r; yy <= y0 + r; yy++)
                for (int xx = x0 - r; xx <= x0 + r; xx++) {
                    if (max(abs(yy - y0), abs(xx - x0)) != r || xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                    for (int j : cell[yy * G + xx]) if (j != i)
                        c.push_back({(X[i] - X[j]) * (X[i] - X[j]) + (Y[i] - Y[j]) * (Y[i] - Y[j]), j});
                }
            if ((int)c.size() >= K) {
                nth_element(c.begin(), c.begin() + K - 1, c.end());
                double lim = r * min(cw, ch);
                if (c[K - 1].first <= lim * lim) break;
            }
        }
        partial_sort(c.begin(), c.begin() + K, c.end());
        for (int k = 0; k < K; k++) nb[(size_t)i * K + k] = c[k].second;
    }
    return nb;
}

static void connectGraph(vector<vector<int>>& A) {
    vector<int> uf(n); iota(uf.begin(), uf.end(), 0);
    function<int(int)> f = [&](int x) { while (uf[x] != x) x = uf[x] = uf[uf[x]]; return x; };
    for (int i = 0; i < n; i++) for (int j : A[i]) uf[f(i)] = f(j);
    double mnx = *min_element(X.begin(), X.end()), mxx = *max_element(X.begin(), X.end());
    double mny = *min_element(Y.begin(), Y.end()), mxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0));
    double cw = max(mxx - mnx, 1e-9) / G * 1.000001, ch = max(mxy - mny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - mnx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - mny) / ch)); };
    for (int i = 0; i < n; i++) cell[cy(i) * G + cx(i)].push_back(i);
    for (int round = 0; round < 64; round++) {
        map<int, vector<int>> comp;
        for (int i = 0; i < n; i++) comp[f(i)].push_back(i);
        if (comp.size() <= 1) break;
        int big = -1; size_t bs = 0;
        for (auto& kv : comp) if (kv.second.size() > bs) { bs = kv.second.size(); big = kv.first; }
        vector<array<int, 2>> add;
        for (auto& kv : comp) {
            if (kv.first == big) continue;
            int r0 = kv.first; double b1 = 1e300; int e1a = -1, e1b = -1;
            for (int p : kv.second) {
                int x0 = cx(p), y0 = cy(p);
                for (int r = 0; r <= G; r++) {
                    double lim = (r - 1) * min(cw, ch);
                    if (lim > 0 && lim * lim > b1) break;
                    for (int yy = y0 - r; yy <= y0 + r; yy++)
                        for (int xx = x0 - r; xx <= x0 + r; xx++) {
                            if (max(abs(yy - y0), abs(xx - x0)) != r || xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                            for (int q : cell[yy * G + xx]) if (f(q) != r0) {
                                double d = (X[p] - X[q]) * (X[p] - X[q]) + (Y[p] - Y[q]) * (Y[p] - Y[q]);
                                if (d < b1) { b1 = d; e1a = p; e1b = q; }
                            }
                        }
                }
            }
            if (e1a >= 0) add.push_back({e1a, e1b});
        }
        for (auto& e : add) { A[e[0]].push_back(e[1]); A[e[1]].push_back(e[0]); uf[f(e[0])] = f(e[1]); }
    }
}

int main(int argc, char** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s inst.tsp pi.txt cand.txt tour.tour out.txt max_alpha\n", argv[0]); return 1; }
    ifstream in(argv[1]); string line;
    while (getline(in, line)) {
        if (line.find("DIMENSION") != string::npos) n = stoi(line.substr(line.find(':') + 1));
        if (line.find("CEIL_2D") != string::npos) gCeil = true;
        if (line.find("NODE_COORD_SECTION") != string::npos) break;
    }
    X.resize(n); Y.resize(n); PI.assign(n, 0);
    for (int i = 0; i < n; i++) { int id; in >> id >> X[i] >> Y[i]; }
    { ifstream pf(argv[2]); for (int i = 0; i < n; i++) { long long v; pf >> v; PI[i] = v / 1048576.0; } }
    vector<int> tour; tour.reserve(n);
    { ifstream tf(argv[4]); long long v; while (tf >> v) if (v >= 1) tour.push_back((int)v - 1); }
    unordered_set<uint64_t> tourE; tourE.reserve(n * 2);
    for (int i = 0; i < n; i++) tourE.insert(ek(tour[i], tour[(i + 1) % n]));

    const int KM = 24;
    auto nbM = knn(KM);
    vector<vector<int>> A(n);
    for (int i = 0; i < n; i++) for (int k = 0; k < KM; k++) { int j = nbM[(size_t)i * KM + k]; A[i].push_back(j); A[j].push_back(i); }
    // Also add cand.txt edges to A
    {
        ifstream cf(argv[3]); int li = 0;
        while (getline(cf, line) && li < n) {
            istringstream iss(line); int v;
            while (iss >> v) if (v >= 0 && v < n && v != li) { A[li].push_back(v); A[v].push_back(li); }
            li++;
        }
    }
    connectGraph(A);

    // Prim MST on 1..n-1 (root 1), then 1-tree attaches node 0 via its two cheapest Cm edges
    // Wait: hk_xray used Prim MST on 0..n-1 directly; let's also compute true 1-tree LB!
    vector<double> key(n, 1e300); vector<int> par(n, -1); vector<char> inT(n, 0);
    priority_queue<pair<double, int>, vector<pair<double, int>>, greater<>> pq;
    key[0] = 0; pq.push({0, 0});
    vector<int> order; order.reserve(n);
    double mstCm = 0;
    while (!pq.empty()) {
        auto [k, u] = pq.top(); pq.pop();
        if (inT[u] || k != key[u]) continue;
        inT[u] = 1; order.push_back(u); mstCm += k;
        for (int v : A[u]) if (!inT[v]) {
            double c = Cm(u, v);
            if (c < key[v]) { key[v] = c; par[v] = u; pq.push({c, v}); }
        }
    }
    double sumPi = 0; for (int i = 0; i < n; i++) sumPi += PI[i];
    printf("MST_Cm=%.2f sumPi=%.2f MST_LB_approx=%.2f\n", mstCm, sumPi, mstCm - 2.0 * sumPi);

    int LOG = 1; while ((1 << LOG) < n) LOG++;
    vector<vector<int>> up(LOG, vector<int>(n));
    vector<vector<double>> mx(LOG, vector<double>(n, 0));
    vector<int> depth(n, 0);
    for (int u : order) {
        if (par[u] < 0) { up[0][u] = u; mx[0][u] = 0; depth[u] = 0; }
        else { up[0][u] = par[u]; mx[0][u] = Cm(u, par[u]); depth[u] = depth[par[u]] + 1; }
    }
    for (int l = 1; l < LOG; l++) for (int v = 0; v < n; v++) {
        int m = up[l - 1][v]; up[l][v] = up[l - 1][m]; mx[l][v] = max(mx[l - 1][v], mx[l - 1][m]);
    }
    auto pathMax = [&](int a, int b) {
        double best = 0;
        if (depth[a] < depth[b]) swap(a, b);
        int diff = depth[a] - depth[b];
        for (int l = 0; diff; l++, diff >>= 1) if (diff & 1) { best = max(best, mx[l][a]); a = up[l][a]; }
        if (a == b) return best;
        for (int l = LOG - 1; l >= 0; l--) if (up[l][a] != up[l][b]) {
            best = max({best, mx[l][a], mx[l][b]}); a = up[l][a]; b = up[l][b];
        }
        return max({best, mx[0][a], mx[0][b]});
    };

    double maxA = atof(argv[6]);
    unordered_set<uint64_t> seen; seen.reserve((size_t)n * 20);
    vector<tuple<double, int, int, int>> allE;
    double thrs[] = {0.001, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0};
    int nT = 11;
    vector<int> cntNonTour(nT, 0), cntTour(nT, 0);
    vector<vector<char>> deg3(nT, vector<char>(n, 0));

    for (int u = 0; u < n; u++) {
        for (int v : A[u]) {
            if (u >= v) continue;
            uint64_t k = ek(u, v);
            if (!seen.insert(k).second) continue;
            double a = (par[u] == v || par[v] == u) ? 0.0 : Cm(u, v) - pathMax(u, v);
            if (a < 1e-9) a = 0.0;
            bool inTour = tourE.count(k) > 0;
            for (int ti = 0; ti < nT; ti++) {
                if (a <= thrs[ti]) {
                    if (inTour) cntTour[ti]++;
                    else { cntNonTour[ti]++; deg3[ti][u] = 1; deg3[ti][v] = 1; }
                }
            }
            if (!inTour && a <= maxA) allE.emplace_back(a, u, v, 0);
        }
    }
    sort(allE.begin(), allE.end());
    printf("Global alpha histogram over all 100,000 cities (24-kNN + ml.cand):\n");
    for (int ti = 0; ti < nT; ti++) {
        int activeV = 0; for (int i = 0; i < n; i++) activeV += deg3[ti][i];
        printf("  alpha <= %5.3f : non_tour_edges=%7d  active_branch_verts=%6d  tour_edges_covered=%6d/100000\n",
               thrs[ti], cntNonTour[ti], activeV, cntTour[ti]);
    }
    FILE* out = fopen(argv[5], "w");
    for (auto& [a, u, v, _] : allE) fprintf(out, "%d %d %.4f\n", u, v, a);
    fclose(out);
    printf("Wrote %zu non-tour edges with alpha <= %.2f to %s\n", allE.size(), maxA, argv[5]);
    return 0;
}
