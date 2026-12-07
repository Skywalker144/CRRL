#!/usr/bin/env bash
set -euo pipefail
splab_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
splab_python=${SPLAB_PYTHON:-/home/sky/miniconda3/envs/pytorch/bin/python}
if (( $# )); then
    if [[ $# == 1 && ( $1 == -h || $1 == --help ) ]]; then
        printf '%s\n' 'Usage: scripts/build.sh'
        exit 0
    fi
    printf '%s\n' 'Usage: scripts/build.sh' >&2
    exit 2
fi
cd "$splab_root"
extension=$("$splab_python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
header=$("$splab_python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
numpy=$("$splab_python" -c 'import numpy; print(numpy.get_include())')
build_folder=$(mktemp -d "$splab_root/.native-build.XXXXXX")
trap 'rm -rf -- "$build_folder"' EXIT
"${CXX:-c++}" -std=c++17 -O3 -DNDEBUG -fPIC -shared -I"$header" -I"$numpy" \
    cpp/cr_packing/packing.cpp -o "$build_folder/_packing$extension"
mv -- "$build_folder/_packing$extension" "python/splab/games/cr/_packing$extension"
