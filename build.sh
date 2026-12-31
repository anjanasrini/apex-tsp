#!/usr/bin/env bash
set -euo pipefail
CXX="${CXX:-g++}"
$CXX -O3 -std=c++17 -march=native -fopenmp -o geaxm2 geaxm2.cpp
$CXX -O3 -std=c++17 -march=native -fopenmp -o tsp7 tsp7.cpp
$CXX -O3 -std=c++17 -march=native -o hk hk.cpp
$CXX -O3 -std=c++17 -march=native -o alpha alpha.cpp
$CXX -O3 -std=c++17 -march=native -fopenmp -o tunnel tunnel.cpp
$CXX -O3 -std=c++17 -march=native -o hk_xray hk_xray.cpp
$CXX -O3 -std=c++17 -march=native -o tools/alpha_edges tools/alpha_edges.cpp
$CXX -O3 -std=c++17 -march=native -o tools/mincut_sep tools/mincut_sep.cpp
echo "All APEX-TSP core and tool C++ engines compiled cleanly."
