#!/usr/bin/env bash
set -euo pipefail

version_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
version_name=${version_dir##*/}
destination="sky-5090:~/RL/SPLab/$version_name/"
dry_run=false
build=false
uncommitted=false
for arg in "$@"; do
    case "$arg" in
        --uncommitted) uncommitted=true ;;
        --dry-run) dry_run=true ;;
        --build) build=true ;;
        -h|--help) echo 'Usage: scripts/sync_5090.sh [--dry-run] [--uncommitted] [--build]'; exit 0 ;;
        *) echo "Unknown argument: $arg" >&2; exit 2 ;;
    esac
done

cd "$version_dir"
source_files() {
    local options=(--cached --deduplicate) paths=(.) dir pattern
    if "$uncommitted"; then options+=(--others); fi
    for dir in .git data runs tmp __pycache__ .pytest_cache .ruff_cache .mypy_cache '.native-build.*'; do
        # Prune untracked output trees during traversal and filter tracked entries too.
        options+=("--exclude=$dir/")
        paths+=(":(exclude,glob)**/$dir/**")
    done
    for pattern in '*.so' '*.so.*' '*.pyc' '*.pt' '*.pth' '*.ckpt'; do
        paths+=(":(exclude,glob)**/$pattern")
    done
    git ls-files "${options[@]}" -z -- "${paths[@]}" |
    while IFS= read -r -d '' file; do
        if [[ -f $file || -L $file ]]; then printf '%s\0' "$file"; fi
    done
}

if "$dry_run"; then
    label='Tracked files'
    if "$uncommitted"; then label='Working-tree files'; fi
    printf '%s for %s\n' "$label" "$destination"
    source_files | tr '\0' '\n'
    if "$build"; then echo "Build on sky-5090 in ~/RL/SPLab/$version_name"; fi
else
    source_files | rsync -a --mkpath --from0 --files-from=- ./ "$destination"
    if "$build"; then
        ssh -o BatchMode=yes sky-5090 "cd ~/RL/SPLab/$version_name && bash scripts/build.sh"
    fi
fi
