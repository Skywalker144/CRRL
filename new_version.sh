#!/usr/bin/env bash

set -euo pipefail

usage() {
    printf 'Usage: %s VERSION\n' "${0##*/}"
    printf 'Example: %s 1.0\n' "${0##*/}"
    printf 'Copies tracked source files from the highest SPLab_V* version.\n'
    printf 'The source version directory must have a clean Git status.\n'
}

die() {
    printf 'Error: %s\n' "$1" >&2
    exit 1
}

version_is_greater() {
    local LC_ALL=C
    local -a candidate_parts reference_parts
    local index candidate reference
    IFS='.' read -r -a candidate_parts <<< "$1"
    IFS='.' read -r -a reference_parts <<< "$2"
    for ((index = 0; index < ${#candidate_parts[@]} || index < ${#reference_parts[@]}; index++)); do
        candidate=${candidate_parts[index]:-0}
        reference=${reference_parts[index]:-0}
        candidate=${candidate#"${candidate%%[!0]*}"}
        reference=${reference#"${reference%%[!0]*}"}
        candidate=${candidate:-0}
        reference=${reference:-0}
        if (( ${#candidate} != ${#reference} )); then
            (( ${#candidate} > ${#reference} ))
            return
        fi
        if [[ $candidate != "$reference" ]]; then
            [[ $candidate > $reference ]]
            return
        fi
    done
    return 1
}

excluded_path() {
    case "$1" in
        build|build/*|data|data/*|runs|runs/*|tmp|tmp/*|\
        __pycache__/*|*/__pycache__/*|.pytest_cache/*|*/.pytest_cache/*|*.cfg.local)
            return 0 ;;
        *) return 1 ;;
    esac
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi

[[ $# -eq 1 ]] || {
    usage >&2
    exit 2
}

target_version=$1
version_pattern='^[0-9]+([.][0-9]+)*$'
[[ $target_version =~ $version_pattern ]] || die "invalid version '$target_version'; use a numeric version such as 0.1, 1.0, or 2"

command -v git >/dev/null 2>&1 || die 'git is required'
command -v flock >/dev/null 2>&1 || die 'flock is required'

repo_root=$(git rev-parse --show-toplevel 2>/dev/null) || die 'not inside a Git repository'
[[ $(pwd -P) == $(cd "$repo_root" && pwd -P) ]] || die 'run this script from the Git repository root'
exec {repo_lock}<"$repo_root"
flock -x "$repo_lock"

prefix=SPLab_V
target_dir="$prefix$target_version"
[[ ! -e $target_dir && ! -L $target_dir ]] || die "target '$target_dir' already exists"

source_version=
for directory in "$prefix"*; do
    version=${directory#"$prefix"}
    if [[ -d $directory && ! -L $directory && $version =~ $version_pattern ]]; then
        if [[ -z $source_version ]] || version_is_greater "$version" "$source_version"; then
            source_version=$version
        fi
    fi
done
[[ -n $source_version ]] || die "no mainline ${prefix}<version>/ directory found"
version_is_greater "$target_version" "$source_version" || die "target version $target_version must be greater than current version $source_version"

source_dir="$prefix$source_version"
status=$(git status --porcelain=v1 --untracked-files=all -- "$source_dir/")
if [[ -n $status ]]; then
    printf 'Error: source version %s has uncommitted changes:\n%s\n' "$source_dir" "$status" >&2
    exit 1
fi

staging_root=$(mktemp -d "$repo_root/.new_version.XXXXXX")
staging_dir="$staging_root/$target_dir"
trap 'rm -rf -- "$staging_root"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

git ls-files -z -- "$source_dir/" > "$staging_root/files"
[[ -s $staging_root/files ]] || die "current version directory '$source_dir' has no tracked files"

copied_files=0
while IFS= read -r -d '' source_path; do
    [[ -f $source_path || -L $source_path ]] || die "tracked path '$source_path' is not a file or symlink"
    relative_path=${source_path#"$source_dir/"}
    if excluded_path "$relative_path"; then
        continue
    fi
    destination_path="$staging_dir/$relative_path"
    mkdir -p "${destination_path%/*}"
    cp -a -- "$repo_root/$source_path" "$destination_path"
    ((copied_files += 1))
done < "$staging_root/files"

root_readme="$staging_dir/README.md"
if [[ -f $root_readme && ! -L $root_readme ]]; then
    IFS= read -r first_line < "$root_readme" || first_line=
    if [[ $first_line == "# SPLab V$source_version" ]]; then
        {
            printf '# SPLab V%s\n' "$target_version"
            tail -n +2 -- "$root_readme"
        } > "$staging_root/README.md"
        cat -- "$staging_root/README.md" > "$root_readme"
    fi
fi

mv -nT -- "$staging_dir" "$repo_root/$target_dir"
[[ ! -e $staging_dir ]] || die "target '$target_dir' already exists"
printf 'Created %s from %s\n' "$target_dir" "$source_dir"
printf 'Copied tracked files: %d\n' "$copied_files"
