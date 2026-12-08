#!/usr/bin/env bash
set -euo pipefail
crrl_scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$crrl_scripts/run.sh" experiment "$@"
