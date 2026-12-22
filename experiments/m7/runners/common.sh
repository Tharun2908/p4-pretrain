# Source from a capture script while in the measured checkout.
set -euo pipefail
: "${M7_ROOT:?Set M7_ROOT to a fresh directory outside the measured checkout}"
root=$(realpath -m "$M7_ROOT")
case "$root/" in "$PWD/"*) echo "Use an external output directory" >&2; exit 1;; esac
[[ -f train.py && -f bench.py ]]
if [[ $(git rev-parse HEAD) != 759f9c05e6e10741ef3fb5fabd0653e333f91512 || -n $(git status --porcelain) ]]; then
    echo "Expected a clean checkout of 759f9c0" >&2
    exit 1
fi
python -c 'if not __debug__: raise RuntimeError("Enable Python assertions")'
mkdir -p "$root"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export M7_CACHE="${M7_CACHE:-$root/cache}"

publish_archive() {
    local source=$1 target="$root/$2"
    tar -tzf "$source" >/dev/null
    ln "$source" "$target"
    echo "Archive $target"
}
