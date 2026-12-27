// tunnel.cpp: Fast Portal-Graph GPX-2 + Component SA + Global Subtour-Tunneling + 2-opt-Split Bridge Repair
// Compile: /usr/local/bin/g++-16 -O3 -std=c++17 -march=native -fopenmp -o tunnel tunnel.cpp
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace std;

static int n = 0;
static vector<double> X, Y;
static bool gCeil = false;
static const int KN = 40;
static vector<int> nbr;

static inline int D(int a, int b) {
    double dx = X[a] - X[b], dy = Y[a] - Y[b];
    double s = sqrt(dx * dx + dy * dy);
    return gCeil ? (int)ceil(s) : (int)(s + 0.5);
}

static void readTsp(const char* f) {
    ifstream in(f);
    string line;
    while (getline(in, line)) {
        if (line.find("CEIL_2D") != string::npos) gCeil = true;
        if (line.find("DIMENSION") != string::npos) {
            auto p = line.find(':');
            n = stoi(p != string::npos ? line.substr(p + 1) : line.substr(9));
        }
        if (line.find("NODE_COORD_SECTION") != string::npos) break;
    }
    X.resize(n);
    Y.resize(n);
    for (int i = 0; i < n; i++) {
        int id;
        in >> id >> X[i] >> Y[i];
    }
}

static void buildKnn() {
    double mnx = *min_element(X.begin(), X.end()), mxx = *max_element(X.begin(), X.end());
    double mny = *min_element(Y.begin(), Y.end()), mxy = *max_element(Y.begin(), Y.end());
    int G = max(1, (int)sqrt(n / 2.0));
    double cw = max(mxx - mnx, 1e-9) / G * 1.000001;
    double ch = max(mxy - mny, 1e-9) / G * 1.000001;
    vector<vector<int>> cell(G * G);
    auto cx = [&](int i) { return min(G - 1, (int)((X[i] - mnx) / cw)); };
    auto cy = [&](int i) { return min(G - 1, (int)((Y[i] - mny) / ch)); };
    for (int i = 0; i < n; i++) cell[cy(i) * G + cx(i)].push_back(i);
    nbr.assign((size_t)n * KN, -1);
    #pragma omp parallel
    {
        vector<pair<double, int>> c;
        #pragma omp for schedule(dynamic, 256)
        for (int i = 0; i < n; i++) {
            c.clear();
            int x0 = cx(i), y0 = cy(i);
            for (int r = 0; r <= G; r++) {
                for (int yy = y0 - r; yy <= y0 + r; yy++) {
                    for (int xx = x0 - r; xx <= x0 + r; xx++) {
                        if (max(abs(yy - y0), abs(xx - x0)) != r || xx < 0 || yy < 0 || xx >= G || yy >= G) continue;
                        for (int j : cell[yy * G + xx]) {
                            if (j != i) {
                                double dx = X[i] - X[j], dy = Y[i] - Y[j];
                                c.push_back({dx * dx + dy * dy, j});
                            }
                        }
                    }
                }
                if ((int)c.size() >= KN) {
                    nth_element(c.begin(), c.begin() + KN - 1, c.end());
                    double lim = r * min(cw, ch);
                    if (c[KN - 1].first <= lim * lim) break;
                }
            }
            int m = min((int)c.size(), KN);
            partial_sort(c.begin(), c.begin() + m, c.end());
            for (int k = 0; k < m; k++) nbr[(size_t)i * KN + k] = c[k].second;
        }
    }
}

static vector<int> readTour(const char* f) {
    vector<int> o;
    o.reserve(n);
    ifstream in(f);
    long long v;
    while (in >> v) if (v >= 1) o.push_back((int)v - 1);
    return o;
}

static void writeTour(const char* f, const vector<int>& o) {
    FILE* out = fopen(f, "w");
    for (int v : o) fprintf(out, "%d\n", v + 1);
    fclose(out);
}

static vector<int> lkOf(const vector<int>& o) {
    vector<int> lk(2 * n);
    for (int i = 0; i < n; i++) {
        int a = o[i], b = o[(i + 1) % n];
        lk[2 * a + 1] = b;
        lk[2 * b] = a;
    }
    return lk;
}

static vector<int> orderOf(const vector<int>& lk) {
    vector<int> o;
    o.reserve(n);
    int prev = -1, cur = 0;
    for (int k = 0; k < n; k++) {
        o.push_back(cur);
        int nx = (lk[2 * cur] == prev) ? lk[2 * cur + 1] : lk[2 * cur];
        if (nx < 0) return {};
        prev = cur;
        cur = nx;
    }
    if (cur != 0) return {};
    return o;
}

static long long lenOfOrder(const vector<int>& o) {
    long long s = 0;
    for (int i = 0; i < n; i++) s += D(o[i], o[(i + 1) % n]);
    return s;
}

static inline bool hasEdge(const vector<int>& lk, int a, int b) {
    return lk[2 * a] == b || lk[2 * a + 1] == b;
}

static inline void lkRem(vector<int>& lk, int a, int b) {
    if (lk[2 * a] == b) lk[2 * a] = -1;
    else if (lk[2 * a + 1] == b) lk[2 * a + 1] = -1;
    if (lk[2 * b] == a) lk[2 * b] = -1;
    else if (lk[2 * b + 1] == a) lk[2 * b + 1] = -1;
}

static inline void lkAdd(vector<int>& lk, int a, int b) {
    if (lk[2 * a] < 0) lk[2 * a] = b;
    else lk[2 * a + 1] = b;
    if (lk[2 * b] < 0) lk[2 * b] = a;
    else lk[2 * b + 1] = a;
}

// Verify single cycle and exact length
static bool verifyOrder(const vector<int>& o, long long& outLen) {
    if ((int)o.size() != n) return false;
    vector<char> seen(n, 0);
    for (int v : o) {
        if (v < 0 || v >= n || seen[v]) return false;
        seen[v] = 1;
    }
    outLen = lenOfOrder(o);
    return true;
}

// Localized 2-opt + Or-opt(1..2) polish seeded around hot cities (in-place on o)
static long long localPolish(vector<int>& o, vector<int>& pos, long long curLen, const vector<int>& seeds) {
    auto succ = [&](int c) { return o[(pos[c] + 1) % n]; };
    auto pred = [&](int c) { return o[(pos[c] + n - 1) % n]; };
    auto rev = [&](int i, int j) {
        int len = (j - i + n) % n + 1;
        if (2 * len > n) {
            int ni = (j + 1) % n, nj = (i + n - 1) % n;
            i = ni; j = nj; len = n - len;
        }
        for (int k = 0; k < len / 2; k++) {
            int a = (i + k) % n, b = (j - k + n) % n;
            swap(o[a], o[b]);
            pos[o[a]] = a;
            pos[o[b]] = b;
        }
    };
    vector<char> inQ(n, 0);
    deque<int> q;
    auto pushHot = [&](int center, int rad) {
        int p = pos[center];
        for (int d = -rad; d <= rad; d++) {
            int c = o[(p + d + n) % n];
            if (!inQ[c]) { inQ[c] = 1; q.push_back(c); }
        }
        for (int k = 0; k < 16; k++) {
            int c = nbr[(size_t)center * KN + k];
            if (c < 0) break;
            if (!inQ[c]) { inQ[c] = 1; q.push_back(c); }
        }
    };
    for (int s : seeds) pushHot(s, 18);

    int steps = 0;
    while (!q.empty() && steps < 8000) {
        steps++;
        int a = q.front();
        q.pop_front();
        inQ[a] = 0;
        bool imp = false;
        for (int dir = 0; dir < 2 && !imp; dir++) {
            int b = dir ? pred(a) : succ(a);
            int dab = D(a, b);
            for (int k = 0; k < KN; k++) {
                int c = nbr[(size_t)a * KN + k];
                if (c < 0) break;
                int dac = D(a, c);
                if (dac >= dab) break;
                int d = dir ? pred(c) : succ(c);
                if (d == a || d == b) continue;
                int delta = dac + D(b, d) - dab - D(c, d);
                if (delta < 0) {
                    if (!dir) rev(pos[b], pos[c]);
                    else rev(pos[c], pos[b]);
                    curLen += delta;
                    for (int x : {a, b, c, d}) pushHot(x, 4);
                    imp = true;
                    break;
                }
            }
        }
        if (imp) continue;
        // Or-opt L=1,2
        for (int L = 1; L <= 2 && !imp; L++) {
            int s1 = a, e1 = (L == 1) ? a : succ(a);
            int p = pred(s1), nx = succ(e1);
            if (nx == p || p == e1) continue;
            int remG = D(p, s1) + D(e1, nx) - D(p, nx);
            for (int k = 0; k < 24 && !imp; k++) {
                int c = nbr[(size_t)s1 * KN + k];
                if (c < 0) break;
                if (c == s1 || c == e1) continue;
                int c2 = succ(c);
                if (c2 == s1 || c2 == e1) continue;
                int add1 = D(c, s1) + D(e1, c2) - D(c, c2);
                int add2 = D(c, e1) + D(s1, c2) - D(c, c2);
                int add = min(add1, add2);
                if (add - remG < 0) {
                    // Splice segment s1..e1 after c cleanly in place using small rotation if needed
                    // Extract indices
                    int ps = pos[s1], pc = pos[c];
                    bool revSeg = (add2 < add1);
                    // Rebuild locally? Easier: remove elements from pos[s1]..pos[e1] and shift slice between ps and pc
                    vector<int> seg;
                    for (int t = 0; t < L; t++) seg.push_back(o[(ps + t) % n]);
                    if (revSeg) reverse(seg.begin(), seg.end());
                    // Shift elements between (ps+L) and pc backward by L (cyclic)
                    int cur = ps;
                    int endp = (pc + 1) % n;
                    while ((cur + L) % n != endp) {
                        int src = (cur + L) % n;
                        o[cur] = o[src];
                        pos[o[cur]] = cur;
                        cur = (cur + 1) % n;
                    }
                    for (int t = 0; t < L; t++) {
                        int dst = (cur + t) % n;
                        o[dst] = seg[t];
                        pos[seg[t]] = dst;
                    }
                    curLen += (add - remG);
                    for (int x : {p, nx, c, c2, s1, e1}) pushHot(x, 4);
                    imp = true;
                }
            }
        }
    }
    return curLen;
}

struct DiffComp {
    long long gain = 0;
    vector<pair<int, int>> remA, addB;
};

struct PairAnalysis {
    int C = 0;
    int NP = 0;
    vector<DiffComp> comps;
    vector<int> compOfPortal;     // size NP
    vector<int> extMatch;         // size NP (portal -> portal via common path)
    vector<int> matchA, matchB;   // size NP (portal -> portal inside its component)
    vector<vector<int>> compPortals; // size C
    vector<vector<int>> adjComp;     // component adjacency via common paths
};

static bool analyzePair(const vector<int>& lkA, const vector<int>& lkB, PairAnalysis& pa) {
    vector<int> par(n);
    iota(par.begin(), par.end(), 0);
    auto find = [&](int x) {
        while (par[x] != x) x = par[x] = par[par[x]];
        return x;
    };
    vector<pair<int, int>> ea, eb;
    vector<int> degAOnly(n, 0), degCommon(n, 0);
    vector<pair<int, int>> commonNbr(n, {-1, -1});
    for (int u = 0; u < n; u++) {
        for (int k = 0; k < 2; k++) {
            int v = lkA[2 * u + k];
            if (hasEdge(lkB, u, v)) {
                if (degCommon[u] == 0) commonNbr[u].first = v;
                else commonNbr[u].second = v;
                degCommon[u]++;
            } else {
                degAOnly[u]++;
                if (v > u) {
                    ea.push_back({u, v});
                    par[find(u)] = find(v);
                }
            }
        }
        for (int k = 0; k < 2; k++) {
            int v = lkB[2 * u + k];
            if (v > u && !hasEdge(lkA, u, v)) {
                eb.push_back({u, v});
                par[find(u)] = find(v);
            }
        }
    }
    if (ea.empty()) return false;

    unordered_map<int, int> cid;
    cid.reserve(ea.size());
    for (auto& e : ea) {
        int r = find(e.first);
        if (cid.find(r) == cid.end()) cid[r] = (int)cid.size();
    }
    for (auto& e : eb) {
        int r = find(e.first);
        if (cid.find(r) == cid.end()) cid[r] = (int)cid.size();
    }
    int C = cid.size();
    pa.C = C;
    pa.comps.assign(C, DiffComp());
    for (auto& e : ea) {
        int c = cid[find(e.first)];
        pa.comps[c].remA.push_back(e);
        pa.comps[c].gain += D(e.first, e.second);
    }
    for (auto& e : eb) {
        int c = cid[find(e.first)];
        pa.comps[c].addB.push_back(e);
        pa.comps[c].gain -= D(e.first, e.second);
    }

    // Portals: vertices with degCommon == 1 and degAOnly == 1
    vector<int> pIdx(n, -1);
    vector<int> pVert;
    vector<int> compOfVert(n, -1);
    for (auto& e : ea) {
        int c = cid[find(e.first)];
        compOfVert[e.first] = c;
        compOfVert[e.second] = c;
    }
    for (int u = 0; u < n; u++) {
        if (degCommon[u] == 1 && degAOnly[u] == 1) {
            int id = pVert.size();
            pIdx[u] = id;
            pVert.push_back(u);
            pa.compOfPortal.push_back(compOfVert[u]);
        }
    }
    int NP = pVert.size();
    pa.NP = NP;
    if (NP == 0) return false;

    pa.compPortals.assign(C, {});
    for (int p = 0; p < NP; p++) pa.compPortals[pa.compOfPortal[p]].push_back(p);

    pa.extMatch.assign(NP, -1);
    for (int p = 0; p < NP; p++) {
        if (pa.extMatch[p] >= 0) continue;
        int prev = pVert[p];
        int cur = commonNbr[prev].first;
        while (pIdx[cur] < 0) {
            int nx = (commonNbr[cur].first == prev) ? commonNbr[cur].second : commonNbr[cur].first;
            prev = cur;
            cur = nx;
        }
        int q = pIdx[cur];
        pa.extMatch[p] = q;
        pa.extMatch[q] = p;
    }

    // Internal matchings matchA and matchB per component
    // Build component-local adjacency for A-only and B-only edges
    vector<array<int, 2>> cA(n, {-1, -1}), cB(n, {-1, -1});
    for (auto& e : ea) {
        int u = e.first, v = e.second;
        cA[u][cA[u][0] < 0 ? 0 : 1] = v;
        cA[v][cA[v][0] < 0 ? 0 : 1] = u;
    }
    for (auto& e : eb) {
        int u = e.first, v = e.second;
        cB[u][cB[u][0] < 0 ? 0 : 1] = v;
        cB[v][cB[v][0] < 0 ? 0 : 1] = u;
    }
    pa.matchA.assign(NP, -1);
    pa.matchB.assign(NP, -1);
    auto traceInternal = [&](const vector<array<int, 2>>& cAdj, vector<int>& matchOut) {
        for (int p = 0; p < NP; p++) {
            if (matchOut[p] >= 0) continue;
            int prev = pVert[p];
            int cur = cAdj[prev][0];
            while (pIdx[cur] < 0) {
                int nx = (cAdj[cur][0] == prev) ? cAdj[cur][1] : cAdj[cur][0];
                prev = cur;
                cur = nx;
            }
            int q = pIdx[cur];
            matchOut[p] = q;
            matchOut[q] = p;
        }
    };
    traceInternal(cA, pa.matchA);
    traceInternal(cB, pa.matchB);

    // Component adjacency graph (via common paths)
    pa.adjComp.assign(C, {});
    for (int p = 0; p < NP; p++) {
        int c1 = pa.compOfPortal[p], c2 = pa.compOfPortal[pa.extMatch[p]];
        if (c1 != c2) pa.adjComp[c1].push_back(c2);
    }
    for (int c = 0; c < C; c++) {
        sort(pa.adjComp[c].begin(), pa.adjComp[c].end());
        pa.adjComp[c].erase(unique(pa.adjComp[c].begin(), pa.adjComp[c].end()), pa.adjComp[c].end());
    }
    return true;
}

// Fast portal-graph cycle count for binary vector x[0..C-1]
static int portalCycles(const PairAnalysis& pa, const vector<char>& x, vector<int>* subOut = nullptr) {
    int NP = pa.NP;
    static thread_local vector<char> vis;
    if ((int)vis.size() < NP) vis.resize(NP);
    fill(vis.begin(), vis.begin() + NP, 0);
    if (subOut) subOut->assign(NP, -1);
    int cyc = 0;
    for (int s = 0; s < NP; s++) {
        if (vis[s]) continue;
        int cur = s;
        while (!vis[cur]) {
            vis[cur] = 1;
            if (subOut) (*subOut)[cur] = cyc;
            int nxt = x[pa.compOfPortal[cur]] ? pa.matchB[cur] : pa.matchA[cur];
            vis[nxt] = 1;
            if (subOut) (*subOut)[nxt] = cyc;
            cur = pa.extMatch[nxt];
        }
        cyc++;
    }
    return cyc;
}

// Pass A: Portal-graph GPX-2 (pairs including negative-gain reconnectors, triples, and component SA)
static bool passA(vector<int>& oA, long long& lenA, const vector<string>& donorFiles, const char* outPath) {
    bool anyImproved = false;
    vector<int> lkA = lkOf(oA);
    for (size_t di = 0; di < donorFiles.size(); di++) {
        vector<int> oB = readTour(donorFiles[di].c_str());
        if ((int)oB.size() != n) continue;
        vector<int> lkB = lkOf(oB);
        PairAnalysis pa;
        if (!analyzePair(lkA, lkB, pa)) continue;
        int C = pa.C;
        vector<int> posComps;
        for (int c = 0; c < C; c++) if (pa.comps[c].gain > 0) posComps.push_back(c);
        if (posComps.empty()) continue;

        vector<char> bestX(C, 0);
        long long bestGain = 0;

        // 1. Singles & Subtour-Filtered Pairs (including negative-gain reconnectors!)
        #pragma omp parallel
        {
            vector<char> x(C, 0), localBestX(C, 0);
            long long localBestGain = 0;
            vector<int> subP;
            #pragma omp for schedule(dynamic, 1)
            for (size_t pi = 0; pi < posComps.size(); pi++) {
                int c1 = posComps[pi];
                x[c1] = 1;
                int ns = portalCycles(pa, x, &subP);
                if (ns == 1 && pa.comps[c1].gain > localBestGain) {
                    localBestGain = pa.comps[c1].gain;
                    localBestX = x;
                } else if (ns > 1) {
                    for (int c2 = 0; c2 < C; c2++) {
                        if (c2 == c1 || (int)pa.compPortals[c2].size() < ns) continue;
                        long long g12 = pa.comps[c1].gain + pa.comps[c2].gain;
                        if (g12 <= localBestGain) continue;
                        // Check if c2 touches >= 2 subtours
                        int firstSub = subP[pa.compPortals[c2][0]];
                        bool bridges = false;
                        for (int p : pa.compPortals[c2]) if (subP[p] != firstSub) { bridges = true; break; }
                        if (!bridges) continue;
                        x[c2] = 1;
                        if (portalCycles(pa, x) == 1) {
                            localBestGain = g12;
                            localBestX = x;
                        }
                        x[c2] = 0;
                    }
                }
                x[c1] = 0;
            }
            #pragma omp critical
            {
                if (localBestGain > bestGain) {
                    bestGain = localBestGain;
                    bestX = localBestX;
                }
            }
        }

        // 2. Triples around positive-gain components (neighborhood along portal paths)
        if (bestGain == 0) {
            #pragma omp parallel
            {
                vector<char> x(C, 0), localBestX(C, 0);
                long long localBestGain = 0;
                #pragma omp for schedule(dynamic, 1)
                for (size_t pi = 0; pi < posComps.size(); pi++) {
                    int c1 = posComps[pi];
                    if (pa.comps[c1].gain < 2) continue;
                    vector<int> cand;
                    vector<char> inCand(C, 0);
                    inCand[c1] = 1;
                    for (int c2 : pa.adjComp[c1]) {
                        if (!inCand[c2]) { inCand[c2] = 1; cand.push_back(c2); }
                        for (int c3 : pa.adjComp[c2]) {
                            if (!inCand[c3]) { inCand[c3] = 1; cand.push_back(c3); }
                        }
                    }
                    sort(cand.begin(), cand.end(), [&](int a, int b) { return pa.comps[a].gain > pa.comps[b].gain; });
                    if (cand.size() > 16) cand.resize(16);
                    x[c1] = 1;
                    for (size_t i = 0; i < cand.size(); i++) {
                        int c2 = cand[i];
                        x[c2] = 1;
                        for (size_t j = i + 1; j < cand.size(); j++) {
                            int c3 = cand[j];
                            long long g = pa.comps[c1].gain + pa.comps[c2].gain + pa.comps[c3].gain;
                            if (g <= localBestGain) continue;
                            x[c3] = 1;
                            if (portalCycles(pa, x) == 1) {
                                localBestGain = g;
                                localBestX = x;
                            }
                            x[c3] = 0;
                        }
                        x[c2] = 0;
                    }
                    x[c1] = 0;
                }
                #pragma omp critical
                {
                    if (localBestGain > bestGain) {
                        bestGain = localBestGain;
                        bestX = localBestX;
                    }
                }
            }
        }

        // 3. Multi-start component SA from top positive-gain components
        if (bestGain == 0) {
            sort(posComps.begin(), posComps.end(), [&](int a, int b) { return pa.comps[a].gain > pa.comps[b].gain; });
            int starts = min((int)posComps.size(), 12);
            vector<char> x(C, 0);
            mt19937_64 rng(12345 + di);
            for (int si = 0; si < starts; si++) {
                int c0 = posComps[si];
                fill(x.begin(), x.end(), 0);
                x[c0] = 1;
                vector<int> pool;
                vector<char> seen(C, 0);
                seen[c0] = 1;
                vector<int> q{c0};
                for (int hop = 0; hop < 3; hop++) {
                    vector<int> nq;
                    for (int u : q) {
                        for (int v : pa.adjComp[u]) {
                            if (!seen[v]) { seen[v] = 1; pool.push_back(v); nq.push_back(v); }
                        }
                    }
                    q.swap(nq);
                }
                if (pool.empty()) continue;
                long long curG = pa.comps[c0].gain;
                int curCyc = portalCycles(pa, x);
                for (int step = 0; step < 150; step++) {
                    int c = pool[rng() % pool.size()];
                    long long dG = x[c] ? -pa.comps[c].gain : pa.comps[c].gain;
                    x[c] ^= 1;
                    int nCyc = portalCycles(pa, x);
                    long long nG = curG + dG;
                    if (nCyc == 1 && nG > bestGain) {
                        bestGain = nG;
                        bestX = x;
                    }
                    double curCost = (curCyc - 1) * 50.0 - curG;
                    double newCost = (nCyc - 1) * 50.0 - nG;
                    double T = max(0.5, 15.0 * (1.0 - step / 150.0));
                    if (newCost <= curCost || uniform_real_distribution<double>(0, 1)(rng) < exp((curCost - newCost) / T)) {
                        curCyc = nCyc;
                        curG = nG;
                    } else {
                        x[c] ^= 1;
                    }
                }
            }
        }

        if (bestGain > 0) {
            vector<int> lkT = lkA;
            int cnt = 0;
            for (int c = 0; c < C; c++) {
                if (!bestX[c]) continue;
                cnt++;
                for (auto& e : pa.comps[c].remA) lkRem(lkT, e.first, e.second);
                for (auto& e : pa.comps[c].addB) lkAdd(lkT, e.first, e.second);
            }
            vector<int> oNew = orderOf(lkT);
            long long newLen = 0;
            if (verifyOrder(oNew, newLen) && newLen < lenA) {
                printf("  [Pass A] donor %s: swapped %d comps -> %lld -> %lld (gain %lld)\n",
                       donorFiles[di].c_str(), cnt, lenA, newLen, lenA - newLen);
                fflush(stdout);
                oA.swap(oNew);
                lkA.swap(lkT);
                lenA = newLen;
                writeTour(outPath, oA);
                anyImproved = true;
            }
        }
    }
    return anyImproved;
}

// Reconnect subtours of lk using full-boundary scan of smallest subtour + localized polish on ns==2 bridges
static bool repairAndPolish(const vector<int>& lkStart, long long startLen, long long targetLen,
                            const vector<int>& hotSeedHint, vector<int>& outOrder, long long& outLen) {
    vector<int> lk = lkStart;
    long long curLen = startLen;
    vector<int> comp(n, -1);
    vector<vector<int>> members;
    for (int s = 0; s < n; s++) {
        if (comp[s] >= 0) continue;
        int id = members.size();
        members.emplace_back();
        int prev = -1, cur = s;
        do {
            comp[cur] = id;
            members[id].push_back(cur);
            int nx = (lk[2 * cur] == prev) ? lk[2 * cur + 1] : lk[2 * cur];
            prev = cur;
            cur = nx;
        } while (cur != s);
    }
    int nc = members.size();
    vector<char> alive(nc, 1);
    int left = nc;
    vector<int> allHot = hotSeedHint;

    struct Bridge { long long delta; int u, u2, v, v2; bool cross; };
    while (left > 2) {
        int S = -1;
        for (int c = 0; c < nc; c++) if (alive[c] && (S < 0 || members[c].size() < members[S].size())) S = c;
        long long best = LLONG_MAX;
        int bu = -1, bu2 = -1, bv = -1, bv2 = -1;
        bool bcross = false;
        for (int u : members[S]) {
            for (int ku = 0; ku < 2; ku++) {
                int u2 = lk[2 * u + ku];
                int duu = D(u, u2);
                for (int k = 0; k < KN; k++) {
                    int v = nbr[(size_t)u * KN + k];
                    if (v < 0) break;
                    if (comp[v] == S) continue;
                    for (int kv = 0; kv < 2; kv++) {
                        int v2 = lk[2 * v + kv];
                        int base = -duu - D(v, v2);
                        long long d1 = base + D(u, v) + D(u2, v2);
                        long long d2 = base + D(u, v2) + D(u2, v);
                        if (d1 < best) { best = d1; bu = u; bu2 = u2; bv = v; bv2 = v2; bcross = false; }
                        if (d2 < best) { best = d2; bu = u; bu2 = u2; bv = v; bv2 = v2; bcross = true; }
                    }
                }
            }
        }
        if (bu < 0) {
            int u = members[S][0], u2 = lk[2 * u];
            long long bd = LLONG_MAX; int c0 = -1;
            for (int c = 0; c < n; c++) if (comp[c] != S) { long long d = D(u, c); if (d < bd) { bd = d; c0 = c; } }
            int c2 = lk[2 * c0];
            best = D(u, c0) + D(u2, c2) - D(u, u2) - D(c0, c2);
            bu = u; bu2 = u2; bv = c0; bv2 = c2; bcross = false;
        }
        lkRem(lk, bu, bu2); lkRem(lk, bv, bv2);
        if (!bcross) { lkAdd(lk, bu, bv); lkAdd(lk, bu2, bv2); }
        else { lkAdd(lk, bu, bv2); lkAdd(lk, bu2, bv); }
        curLen += best;
        allHot.push_back(bu); allHot.push_back(bu2); allHot.push_back(bv); allHot.push_back(bv2);
        int T = comp[bv];
        for (int x : members[S]) comp[x] = T;
        members[T].insert(members[T].end(), members[S].begin(), members[S].end());
        members[S].clear();
        alive[S] = 0;
        left--;
    }

    if (left == 1) {
        vector<int> o = orderOf(lk);
        if (!o.empty()) {
            vector<int> pos(n);
            for (int i = 0; i < n; i++) pos[o[i]] = i;
            curLen = localPolish(o, pos, curLen, allHot);
            if (curLen < targetLen) { outOrder.swap(o); outLen = curLen; return true; }
        }
        return false;
    }

    // left == 2: collect top 20 cheapest bridges across full boundary of smaller subtour
    int S = -1;
    for (int c = 0; c < nc; c++) if (alive[c] && (S < 0 || members[c].size() < members[S].size())) S = c;
    vector<Bridge> topB;
    topB.reserve(256);
    long long worstKeep = LLONG_MAX;
    for (int u : members[S]) {
        for (int ku = 0; ku < 2; ku++) {
            int u2 = lk[2 * u + ku];
            int duu = D(u, u2);
            for (int k = 0; k < KN; k++) {
                int v = nbr[(size_t)u * KN + k];
                if (v < 0) break;
                if (comp[v] == S) continue;
                for (int kv = 0; kv < 2; kv++) {
                    int v2 = lk[2 * v + kv];
                    int base = -duu - D(v, v2);
                    long long d1 = base + D(u, v) + D(u2, v2);
                    long long d2 = base + D(u, v2) + D(u2, v);
                    if (d1 < worstKeep) topB.push_back({d1, u, u2, v, v2, false});
                    if (d2 < worstKeep) topB.push_back({d2, u, u2, v, v2, true});
                }
            }
        }
        if (topB.size() > 512) {
            nth_element(topB.begin(), topB.begin() + 25, topB.end(), [](const Bridge& a, const Bridge& b) { return a.delta < b.delta; });
            topB.resize(25);
            worstKeep = max_element(topB.begin(), topB.end(), [](const Bridge& a, const Bridge& b) { return a.delta < b.delta; })->delta;
        }
    }
    if (topB.empty()) {
        int u = members[S][0], u2 = lk[2 * u];
        long long bd = LLONG_MAX; int c0 = -1;
        for (int c = 0; c < n; c++) if (comp[c] != S) { long long d = D(u, c); if (d < bd) { bd = d; c0 = c; } }
        int c2 = lk[2 * c0];
        topB.push_back({D(u, c0) + D(u2, c2) - D(u, u2) - D(c0, c2), u, u2, c0, c2, false});
    }
    sort(topB.begin(), topB.end(), [](const Bridge& a, const Bridge& b) { return a.delta < b.delta; });
    int tryK = min((int)topB.size(), 20);
    for (int bi = 0; bi < tryK; bi++) {
        const auto& br = topB[bi];
        if (curLen + br.delta >= targetLen + 80) break;
        vector<int> lk2 = lk;
        lkRem(lk2, br.u, br.u2); lkRem(lk2, br.v, br.v2);
        if (!br.cross) { lkAdd(lk2, br.u, br.v); lkAdd(lk2, br.u2, br.v2); }
        else { lkAdd(lk2, br.u, br.v2); lkAdd(lk2, br.u2, br.v); }
        vector<int> o = orderOf(lk2);
        if (o.empty()) continue;
        long long l2 = curLen + br.delta;
        if (l2 < targetLen) { outOrder.swap(o); outLen = l2; return true; }
        vector<int> pos(n);
        for (int i = 0; i < n; i++) pos[o[i]] = i;
        vector<int> seeds = allHot;
        seeds.push_back(br.u); seeds.push_back(br.u2); seeds.push_back(br.v); seeds.push_back(br.v2);
        l2 = localPolish(o, pos, l2, seeds);
        if (l2 < targetLen) { outOrder.swap(o); outLen = l2; return true; }
    }
    return false;
}

// Pass B: Collect unique positive-gain components across all donors, apply + full-boundary bridge repair
static bool passB(vector<int>& oA, long long& lenA, const vector<string>& donorFiles) {
    vector<int> lkA = lkOf(oA);
    vector<DiffComp> pool;
    unordered_set<uint64_t> seenHash;
    for (const auto& df : donorFiles) {
        vector<int> oB = readTour(df.c_str());
        if ((int)oB.size() != n) continue;
        vector<int> lkB = lkOf(oB);
        PairAnalysis pa;
        if (!analyzePair(lkA, lkB, pa)) continue;
        for (auto& c : pa.comps) {
            if (c.gain <= 0) continue;
            uint64_t h = 1469598103934665603ULL;
            auto sc = c.remA;
            sort(sc.begin(), sc.end());
            for (auto& e : sc) {
                h = (h ^ (uint64_t)e.first) * 1099511628211ULL;
                h = (h ^ (uint64_t)e.second) * 1099511628211ULL;
            }
            if (seenHash.insert(h).second) pool.push_back(std::move(c));
        }
    }
    sort(pool.begin(), pool.end(), [](const DiffComp& a, const DiffComp& b) { return a.gain > b.gain; });
    printf("  [Pass B] %zu unique positive-gain components to tunnel\n", pool.size());
    fflush(stdout);

    long long bestFoundLen = lenA;
    vector<int> bestFoundOrder;
    int bestIdx = -1;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int idx = 0; idx < (int)pool.size(); idx++) {
        long long curTarget;
        #pragma omp atomic read
        curTarget = bestFoundLen;
        const auto& c = pool[idx];
        vector<int> lk = lkA;
        vector<int> hint;
        for (auto& e : c.remA) { lkRem(lk, e.first, e.second); hint.push_back(e.first); hint.push_back(e.second); }
        for (auto& e : c.addB) { lkAdd(lk, e.first, e.second); hint.push_back(e.first); hint.push_back(e.second); }
        vector<int> oCand;
        long long candLen = LLONG_MAX;
        if (repairAndPolish(lk, lenA - c.gain, curTarget, hint, oCand, candLen)) {
            long long verLen = 0;
            if (verifyOrder(oCand, verLen) && verLen < curTarget) {
                #pragma omp critical
                {
                    if (verLen < bestFoundLen) {
                        bestFoundLen = verLen;
                        bestFoundOrder = std::move(oCand);
                        bestIdx = idx;
                    }
                }
            }
        }
    }

    if (bestFoundLen < lenA) {
        printf("  [Pass B] IMPROVED via comp #%d (raw gain %lld): %lld -> %lld (net gain %lld)\n",
               bestIdx, pool[bestIdx].gain, lenA, bestFoundLen, lenA - bestFoundLen);
        fflush(stdout);
        oA.swap(bestFoundOrder);
        lenA = bestFoundLen;
        return true;
    }
    return false;
}

// Pass C: Global 2-opt splits on A with min(|S1|, |S2|) >= 4 + fast range-checked bridge repair
static bool passC(vector<int>& oA, long long& lenA) {
    vector<int> posA(n);
    for (int i = 0; i < n; i++) posA[oA[i]] = i;
    struct Split { int dsplit, i, j; };
    vector<Split> splits;
    for (int i = 0; i < n; i++) {
        int a = oA[i], b = oA[(i + 1) % n], dab = D(a, b);
        for (int k = 0; k < 30; k++) {
            int c = nbr[(size_t)a * KN + k];
            if (c < 0) break;
            int j = posA[c];
            if (j <= i) continue;
            int sz1 = j - i, sz2 = n - sz1;
            if (min(sz1, sz2) < 4) continue;
            int d = oA[(j + 1) % n];
            int dsplit = D(a, d) + D(b, c) - dab - D(c, d);
            if (dsplit < 0) splits.push_back({dsplit, i, j});
        }
    }
    sort(splits.begin(), splits.end(), [](const Split& x, const Split& y) { return x.dsplit < y.dsplit; });
    printf("  [Pass C] %zu negative-delta 2-opt splits (min subtour >= 4)\n", splits.size());
    fflush(stdout);

    long long bestFoundLen = lenA;
    vector<int> bestFoundOrder;

    #pragma omp parallel for schedule(dynamic, 8)
    for (int si = 0; si < (int)splits.size(); si++) {
        long long curTarget;
        #pragma omp atomic read
        curTarget = bestFoundLen;
        const auto& sp = splits[si];
        int i = sp.i, j = sp.j;
        int sz1 = j - i, sz2 = n - sz1;
        bool s1Smaller = (sz1 <= sz2);
        // S1 = positions [i+1 .. j], S2 = positions [j+1 .. n-1] U [0 .. i]
        // Fast scan of smaller subtour for top bridges
        struct Br { long long delta; int u, u2, v, v2; bool cross; };
        vector<Br> topB;
        long long worstKeep = LLONG_MAX;
        auto inS1 = [&](int p) { return p > i && p <= j; };

        auto scanPos = [&](int pu) {
            int u = oA[pu];
            int pu2 = (pu == j) ? (i + 1) : (pu == i ? (j + 1) % n : (pu + 1) % n);
            // Actually just use exact subtour successor along split subtour!
            // Subtour 1 cycle: oA[i+1] -> ... -> oA[j] -> oA[i+1]
            // Subtour 2 cycle: oA[0] -> ... -> oA[i] -> oA[j+1] -> ... -> oA[n-1] -> oA[0]
            if (inS1(pu)) pu2 = (pu == j) ? (i + 1) : (pu + 1);
            else pu2 = (pu == i) ? (j + 1) % n : (pu + 1) % n;
            int u2 = oA[pu2];
            int duu = D(u, u2);
            for (int k = 0; k < KN; k++) {
                int v = nbr[(size_t)u * KN + k];
                if (v < 0) break;
                int pv = posA[v];
                if (inS1(pv) == s1Smaller) continue;
                int pv2;
                if (inS1(pv)) pv2 = (pv == j) ? (i + 1) : (pv + 1);
                else pv2 = (pv == i) ? (j + 1) % n : (pv + 1) % n;
                int v2 = oA[pv2];
                int base = -duu - D(v, v2);
                long long d1 = base + D(u, v) + D(u2, v2);
                long long d2 = base + D(u, v2) + D(u2, v);
                if (d1 < worstKeep) topB.push_back({d1, u, u2, v, v2, false});
                if (d2 < worstKeep) topB.push_back({d2, u, u2, v, v2, true});
            }
            if (topB.size() > 256) {
                nth_element(topB.begin(), topB.begin() + 12, topB.end(), [](const Br& x, const Br& y) { return x.delta < y.delta; });
                topB.resize(12);
                worstKeep = max_element(topB.begin(), topB.end(), [](const Br& x, const Br& y) { return x.delta < y.delta; })->delta;
            }
        };

        if (s1Smaller) {
            for (int p = i + 1; p <= j; p++) scanPos(p);
        } else {
            for (int p = 0; p <= i; p++) scanPos(p);
            for (int p = j + 1; p < n; p++) scanPos(p);
        }
        sort(topB.begin(), topB.end(), [](const Br& x, const Br& y) { return x.delta < y.delta; });
        int tryK = min((int)topB.size(), 10);
        if (tryK == 0) continue;
        if ((long long)sp.dsplit + topB[0].delta >= 60) continue;

        int a = oA[i], b = oA[(i + 1) % n], c = oA[j], d = oA[(j + 1) % n];
        for (int bi = 0; bi < tryK; bi++) {
            const auto& br = topB[bi];
            long long dTot = (long long)sp.dsplit + br.delta;
            if (lenA + dTot >= curTarget + 60) break;
            vector<int> lk = lkOf(oA);
            lkRem(lk, a, b); lkRem(lk, c, d); lkAdd(lk, a, d); lkAdd(lk, b, c);
            lkRem(lk, br.u, br.u2); lkRem(lk, br.v, br.v2);
            if (!br.cross) { lkAdd(lk, br.u, br.v); lkAdd(lk, br.u2, br.v2); }
            else { lkAdd(lk, br.u, br.v2); lkAdd(lk, br.u2, br.v); }
            vector<int> o = orderOf(lk);
            if (o.empty()) continue;
            long long l2 = lenA + dTot;
            if (l2 >= curTarget) {
                vector<int> pos(n);
                for (int q = 0; q < n; q++) pos[o[q]] = q;
                l2 = localPolish(o, pos, l2, {a, b, c, d, br.u, br.u2, br.v, br.v2});
            }
            if (l2 < curTarget) {
                long long verLen = 0;
                if (verifyOrder(o, verLen) && verLen < curTarget) {
                    #pragma omp critical
                    {
                        if (verLen < bestFoundLen) {
                            bestFoundLen = verLen;
                            bestFoundOrder = std::move(o);
                        }
                    }
                    break;
                }
            }
        }
    }

    if (bestFoundLen < lenA) {
        printf("  [Pass C] IMPROVED: %lld -> %lld (gain %lld)\n", lenA, bestFoundLen, lenA - bestFoundLen);
        fflush(stdout);
        oA.swap(bestFoundOrder);
        lenA = bestFoundLen;
        return true;
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: tunnel inst.tsp base.tour out.tour donor1.tour [donor2.tour ...]\n");
        return 1;
    }
    auto t0 = chrono::steady_clock::now();
    readTsp(argv[1]);
    buildKnn();
    vector<int> oA = readTour(argv[2]);
    long long lenA = 0;
    if (!verifyOrder(oA, lenA)) {
        fprintf(stderr, "Invalid base tour!\n");
        return 1;
    }
    vector<string> donors;
    for (int i = 4; i < argc; i++) donors.push_back(argv[i]);
    printf("tunnel start: len=%lld, donors=%zu\n", lenA, donors.size());
    fflush(stdout);

    long long startLen = lenA;
    for (int round = 1; ; round++) {
        printf("--- Round %d (len=%lld, elapsed=%.1fs) ---\n", round, lenA,
               chrono::duration<double>(chrono::steady_clock::now() - t0).count());
        fflush(stdout);
        bool imp = false;
        while (passA(oA, lenA, donors, argv[3])) {
            imp = true;
            writeTour(argv[3], oA);
        }
        if (passB(oA, lenA, donors)) {
            imp = true;
            writeTour(argv[3], oA);
            continue;
        }
        if (passC(oA, lenA)) {
            imp = true;
            writeTour(argv[3], oA);
            continue;
        }
        if (!imp) break;
    }
    writeTour(argv[3], oA);
    printf("tunnel done: %lld -> %lld (total gain %lld) in %.1fs\n",
           startLen, lenA, startLen - lenA,
           chrono::duration<double>(chrono::steady_clock::now() - t0).count());
    return 0;
}
