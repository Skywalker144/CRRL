#!/usr/bin/env bash
set -euo pipefail
splab_scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$splab_scripts/run.sh" experiment "$@"
