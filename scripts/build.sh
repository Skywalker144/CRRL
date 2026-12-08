#!/usr/bin/env bash
set -euo pipefail
crrl_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
crrl_python=${CRRL_PYTHON:-/home/sky/miniconda3/envs/pytorch/bin/python}
if (( $# )); then
    if [[ $# == 1 && ( $1 == -h || $1 == --help ) ]]; then
        printf '%s\n' 'Usage: scripts/build.sh'
        exit 0
    fi
    printf '%s\n' 'Usage: scripts/build.sh' >&2
    exit 2
fi
cd "$crrl_root"
extension=$("$crrl_python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
header=$("$crrl_python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
numpy=$("$crrl_python" -c 'import numpy; print(numpy.get_include())')
build_folder=$(mktemp -d "$crrl_root/.native-build.XXXXXX")
trap 'rm -rf -- "$build_folder"' EXIT
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -DNDEBUG -fPIC -shared -I"$header" -I"$numpy" \
    cpp/cr_packing/packing.cpp -o "$build_folder/_packing$extension"
mv -- "$build_folder/_packing$extension" "python/crrl/games/cr/_packing$extension"
