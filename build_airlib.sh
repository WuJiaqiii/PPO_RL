#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
lib=${AIRSIM_ROOT:-../AirSim}/AirLib
mkdir -p build
eigen=${EIGEN_INCLUDE:-build/eigen/usr/include/eigen3}
if [[ ! -f "$eigen/Eigen/Core" ]]; then
  if [[ -f /usr/include/eigen3/Eigen/Core ]]; then eigen=/usr/include/eigen3
  else (cd build && apt download libeigen3-dev && dpkg-deb -x libeigen3-dev*.deb eigen)
  fi
fi
g++ -std=c++17 -O3 -DNDEBUG -fPIC -shared -pthread -Wl,-z,defs \
  -I"$lib/include" -I"$eigen" native/airlib.cpp -o build/airlib.tmp.so
mv build/airlib.tmp.so build/airlib.so
