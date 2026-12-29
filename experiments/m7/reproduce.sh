#!/usr/bin/env bash
set -euo pipefail
D=$(realpath "${1:?Supply the directory containing the archived inputs}")
cd "$(dirname "$0")"
manifest="$PWD/SHA256SUMS"
(cd "$D" && sha256sum -c "$manifest")
python -c 'if not __debug__: raise RuntimeError("Enable Python assertions")'
python step107/analyze.py "$D" --out step107/results
python step109/compare.py "$D"
python step110/profile110.py "$D"
python step112/analyze.py "$D"
python step113/analyze.py "$D/m7-sweep.tar.gz"
python step114/overlap.py "$D/m7-overlap.tar.gz" "$D/m7-sweep.tar.gz"
python chart.py
