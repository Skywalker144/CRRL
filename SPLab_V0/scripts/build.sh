#!/usr/bin/env bash
set -euo pipefail
splab_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
splab_python=${SPLAB_PYTHON:-/home/sky/miniconda3/envs/pytorch/bin/python}
build_lol=0
build_cr=0
if [[ $# -eq 0 ]]; then build_lol=1; build_cr=1; fi
for argument in "$@"; do
    case "$argument" in
        --lol) build_lol=1 ;;
        --cr) build_cr=1 ;;
        -h|--help) printf '%s\n' 'Usage: scripts/build.sh [--lol] [--cr]'; exit 0 ;;
        *) printf 'Unknown build option: %s\n' "$argument" >&2; exit 2 ;;
    esac
done
cd "$splab_root"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
extension=$("$splab_python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
header=$("$splab_python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
build_folder=$(mktemp -d "$splab_root/.native-build.XXXXXX")
trap 'rm -rf -- "$build_folder"' EXIT
if (( build_lol )); then
    pybind=$("$splab_python" -c 'from importlib.util import find_spec; from pathlib import Path; spec = find_spec("pybind11"); print(Path(spec.origin).parent / "include" if spec else Path(find_spec("torch").origin).parent / "include")')
    "${CXX:-c++}" -std=c++17 -O3 -DNDEBUG -fPIC -shared -fopenmp -I"$header" -I"$pybind" \
        cpp/lol_arena/arena.cpp cpp/lol_arena/bindings.cpp -o "$build_folder/_arena$extension"
    mv -- "$build_folder/_arena$extension" "python/splab/games/lol/_arena$extension"
    "$splab_python" cpp/lol_toplane/build_toplane.py
fi
if (( build_cr )); then
    numpy=$("$splab_python" -c 'import numpy; print(numpy.get_include())')
    "${CXX:-c++}" -std=c++17 -O3 -DNDEBUG -fPIC -shared -I"$header" -I"$numpy" \
        cpp/cr_packing/packing.cpp -o "$build_folder/_packing$extension"
    mv -- "$build_folder/_packing$extension" "python/splab/games/cr/_packing$extension"
fi
