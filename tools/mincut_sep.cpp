// mincut_sep.cpp: Exact Nagamochi-Ibaraki / Padberg-Rinaldi Global Min-Cut Subtour Separator (< 2.0)
// Reads active LP graph from argv[1]: first line "n m", then m lines "u v w" (0-based).
// Writes violated subtour cuts (x(delta(S)) < 2.0 - 1e-4) to argv[2]: one vertex list (space-separated) per line.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;

struct DSU {
    vector<int> p;
    DSU(int n = 0) : p(n) { for (int i = 0; i < n; i++) p[i] = i; }
    int find(int x) { while (p[x] != x) x = p[x] = p[p[x]]; return x; }
    void unite(int a, int b) { a = find(a); b = find(b); if (a != b) p[b] = a; }
};

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s in_graph.txt out_cuts.txt [max_cuts]\n", argv[0]); return 1; }
    int maxCuts = argc >= 4 ? atoi(argv[3]) : 2500;
    FILE* fin = fopen(argv[1], "r");
    if (!fin) { perror("fopen in"); return 1; }
    int n = 0, m = 0;
    if (fscanf(fin, "%d %d", &n, &m) != 2) return 1;

    vector<int> eu(m), ev(m);
    vector<double> ew(m);
    vector<vector<pair<int, double>>> origAdj(n);
    for (int i = 0; i < m; i++) {
        if (fscanf(fin, "%d %d %lf", &eu[i], &ev[i], &ew[i]) != 3) return 1;
        origAdj[eu[i]].push_back({ev[i], ew[i]});
        origAdj[ev[i]].push_back({eu[i], ew[i]});
    }
    fclose(fin);

    // Pre-contract pure degree-2 chains of weight >= 1 - 1e-5 (safe: interior cuts have cap >= 2.0)
    // Wait: contracting an edge (u, v) of weight 1.0 when u has deg==2 merges u into v?
    // CAREFUL! If u has deg=2 with edges (a, u)=1 and (u, b)=1, contracting u into a replaces (a,u)+(u,b) by (a,b)=1.
    // Any cut separating a from b has weight >= 1 (exact same as before); any cut putting a,b on same side and u on other has weight 2 (not < 2).
    // YES! So uniting u with ONE neighbor a when deg(u)==2 and both incident edges have w >= 1-1e-5 is 100% exact!
    DSU dsu(n);
    vector<char> alive(n, 1);
    {
        vector<int> deg(n, 0);
        for (int i = 0; i < n; i++) deg[i] = (int)origAdj[i].size();
        for (int i = 0; i < n; i++) {
            if (deg[i] == 2 && origAdj[i][0].second >= 1.0 - 1e-5 && origAdj[i][1].second >= 1.0 - 1e-5) {
                int a = origAdj[i][0].first, b = origAdj[i][1].first;
                // Only contract if a and b are not already in the same supernode (don't collapse an entire isolated 1-cycle to 1 node before emitting!)
                if (dsu.find(a) != dsu.find(i) && dsu.find(a) != dsu.find(b)) {
                    dsu.unite(a, i);
                }
            }
        }
    }

    vector<vector<int>> emittedCuts;
    unordered_set<uint64_t> seenHash;
    vector<int> inMark(n, 0);
    int markId = 0;

    auto verifyAndAdd = [&](const vector<int>& nodes) {
        if ((int)emittedCuts.size() >= maxCuts) return;
        int sz = (int)nodes.size();
        if (sz <= 1 || sz >= n - 1) return;
        // Always take smaller side
        vector<int> S;
        markId++;
        if (sz * 2 <= n) {
            S = nodes;
            for (int v : S) inMark[v] = markId;
        } else {
            for (int v : nodes) inMark[v] = markId;
            S.reserve(n - sz);
            for (int i = 0; i < n; i++) if (inMark[i] != markId) S.push_back(i);
            markId++;
            for (int v : S) inMark[v] = markId;
        }
        if ((int)S.size() <= 1) return;
        double cutW = 0.0;
        uint64_t h = (uint64_t)S.size() * 1000003ULL;
        for (int u : S) {
            h ^= (uint64_t)(u + 1) * 0x9e3779b97f4a7c15ULL;
            for (auto& [v, w] : origAdj[u]) {
                if (inMark[v] != markId) cutW += w;
            }
        }
        if (cutW < 2.0 - 1e-4) {
            if (seenHash.insert(h).second) {
                emittedCuts.push_back(std::move(S));
            }
        }
    };

    // Iteratively build contracted graph and run Nagamochi-Ibaraki MAO + mass contraction!
    const double THR = 2.0 - 1e-5;
    int lastK = n;
    for (int pass = 0; pass < 400 && (int)emittedCuts.size() < maxCuts; pass++) {
        // Map roots to 0..K-1
        vector<int> root2id(n, -1);
        vector<vector<int>> members;
        for (int i = 0; i < n; i++) {
            int r = dsu.find(i);
            if (root2id[r] < 0) {
                root2id[r] = (int)members.size();
                members.push_back({});
            }
            members[root2id[r]].push_back(i);
        }
        int K = (int)members.size();
        lastK = K;
        if (K <= 1) break;

        // Build simple weighted adjacency on 0..K-1
        vector<unordered_map<int, double>> adjMap(K);
        for (int i = 0; i < m; i++) {
            int a = root2id[dsu.find(eu[i])], b = root2id[dsu.find(ev[i])];
            if (a == b) continue;
            adjMap[a][b] += ew[i];
            adjMap[b][a] += ew[i];
        }
        vector<vector<pair<int, double>>> adj(K);
        vector<double> degW(K, 0.0);
        for (int i = 0; i < K; i++) {
            adj[i].reserve(adjMap[i].size());
            for (auto& kv : adjMap[i]) {
                adj[i].push_back(kv);
                degW[i] += kv.second;
            }
        }

        // 1. Check any single supernode with degW < 2.0 - 1e-4!
        for (int i = 0; i < K; i++) {
            if (degW[i] < 2.0 - 1e-4 && (int)members[i].size() > 1) {
                verifyAndAdd(members[i]);
            }
        }

        // 2. Padberg-Rinaldi fast contractions: PR-1 w(u,v) >= 2.0, and PR-2 triangle common-neighbor sum >= 2.0
        int contracted = 0;
        for (int u = 0; u < K; u++) {
            for (auto& [v, w] : adj[u]) {
                if (u >= v) continue;
                if (w >= THR) {
                    dsu.unite(members[u][0], members[v][0]);
                    contracted++;
                } else if (w >= 0.5 && adj[u].size() <= 16 && adj[v].size() <= 16) {
                    double cap = w;
                    for (auto& [t, wu] : adj[u]) {
                        auto it = adjMap[v].find(t);
                        if (it != adjMap[v].end()) {
                            cap += min(wu, it->second);
                            if (cap >= THR) break;
                        }
                    }
                    if (cap >= THR) {
                        dsu.unite(members[u][0], members[v][0]);
                        contracted++;
                    }
                }
            }
        }
        if (contracted > 0) continue;

        // 3. Nagamochi-Ibaraki Maximum Adjacency Ordering (MAO) across all connected components!
        vector<char> vis(K, 0);
        vector<double> key(K, 0.0);
        vector<int> ordPos(K, -1);
        int nOrd = 0;
        int maoContracts = 0;

        for (int start0 = 0; start0 < K; start0++) {
            int start = (start0 + pass * 997) % K;
            if (vis[start]) continue;
            priority_queue<pair<double, int>> pq;
            pq.push({0.0, start});
            vector<int> compOrd;
            double prefCut = 0.0;
            int curCompStart = nOrd;

            while (!pq.empty()) {
                auto [kw, u] = pq.top(); pq.pop();
                if (vis[u]) continue;
                vis[u] = 1;
                ordPos[u] = nOrd++;
                compOrd.push_back(u);

                vector<pair<int, double>> backEdges;
                for (auto& [v, w] : adj[u]) {
                    if (vis[v] && ordPos[v] >= curCompStart) backEdges.push_back({ordPos[v], w});
                    else if (!vis[v]) {
                        key[v] += w;
                        pq.push({key[v], v});
                    }
                }
                sort(backEdges.begin(), backEdges.end());
                double cumR = 0.0;
                for (auto& [pv, w] : backEdges) {
                    cumR += w;
                    if (cumR >= THR) {
                        int v = compOrd[pv - curCompStart];
                        dsu.unite(members[u][0], members[v][0]);
                        maoContracts++;
                    }
                }

                // Also emit small prefix cuts (avoid gigantic O(K) copies every step!)
                prefCut += degW[u] - 2.0 * cumR;
                if (prefCut < 2.0 - 1e-4 && (int)compOrd.size() >= 1 && (int)compOrd.size() < K) {
                    vector<int> nodes;
                    for (int cid : compOrd) nodes.insert(nodes.end(), members[cid].begin(), members[cid].end());
                    verifyAndAdd(nodes);
                }
            }
            if ((int)compOrd.size() < K) {
                vector<int> nodes;
                for (int cid : compOrd) nodes.insert(nodes.end(), members[cid].begin(), members[cid].end());
                verifyAndAdd(nodes);
            }
            // Stoer-Wagner exact last-two contraction: ALWAYS contract (s, t) after checking t's cut!
            // Wait: if degW[t] >= 2.0 (already checked above), lambda(s, t) == degW[t] >= 2.0, so uniting (s, t) is ALWAYS 100% EXACT!
            if ((int)compOrd.size() >= 2) {
                int a = compOrd[compOrd.size() - 2], b = compOrd[compOrd.size() - 1];
                dsu.unite(members[a][0], members[b][0]);
                maoContracts++;
            }
        }
        if (maoContracts == 0) break;
    }

    FILE* fout = fopen(argv[2], "w");
    for (auto& S : emittedCuts) {
        for (size_t i = 0; i < S.size(); i++) {
            if (i) fputc(' ', fout);
            fprintf(fout, "%d", S[i]);
        }
        fputc('\n', fout);
    }
    fclose(fout);
    fprintf(stderr, "[mincut_sep] K_end=%d emitted=%zu cuts\n", lastK, emittedCuts.size());
    return 0;
}
