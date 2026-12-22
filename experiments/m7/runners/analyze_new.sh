#!/usr/bin/env bash
# Run analysis on a fresh capture set without overwriting tracked measurements.
set -euo pipefail
D=$(realpath "${1:?Supply the M7_ROOT containing the new inputs}")
source_dir=$(cd "$(dirname "$0")/.." && pwd)
out=$(mktemp -d "$D/analysis-XXXXXXXX")
echo "Analysis output $out"
python -c 'if not __debug__: raise RuntimeError("Enable Python assertions")'
cd "$out"
while read -r digest file; do
    sha256sum "$D/$file"
done < "$source_dir/SHA256SUMS" > INPUTS.sha256
for step in step107 step109 step110 step112 step113 step114; do
    mkdir "$step"
    cp "$source_dir/$step/"*.py "$step/"
done
cp "$source_dir/chart.py" .
python step107/analyze.py "$D" --out step107/results
python step109/compare.py "$D"
python step110/profile110.py "$D"
python step112/analyze.py "$D"
python step113/analyze.py "$D/m7-sweep.tar.gz"
python step114/overlap.py "$D/m7-overlap.tar.gz" "$D/m7-sweep.tar.gz"
python chart.py
