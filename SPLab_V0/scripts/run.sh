#!/usr/bin/env bash
set -euo pipefail
splab_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
splab_prefix=${CONDA_PREFIX:-}
if [[ "${splab_prefix##*/}" != pytorch ]]; then
    splab_conda="${SPLAB_CONDA:-/home/sky/miniconda3/bin/conda}"
    set +u
    source "$("$splab_conda" info --base)/etc/profile.d/conda.sh"
    conda activate pytorch
    set -u
fi
export PYTHONPATH="$splab_root/python${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -eq 0 || ${1:-} == --* && ${1:-} != --help && ${1:-} != --version ]]; then
    set -- run "$@"
fi
exec python -m splab "$@"
