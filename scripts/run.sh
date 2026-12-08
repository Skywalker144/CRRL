#!/usr/bin/env bash
set -euo pipefail
crrl_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
crrl_prefix=${CONDA_PREFIX:-}
if [[ "${crrl_prefix##*/}" != pytorch ]]; then
    crrl_conda="${CRRL_CONDA:-/home/sky/miniconda3/bin/conda}"
    set +u
    source "$("$crrl_conda" info --base)/etc/profile.d/conda.sh"
    conda activate pytorch
    set -u
fi
export PYTHONPATH="$crrl_root/python${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -eq 0 || ${1:-} == --* && ${1:-} != --help && ${1:-} != --version ]]; then
    set -- run "$@"
fi
exec python -m crrl "$@"
