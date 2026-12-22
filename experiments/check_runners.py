"""Offline checks for M6 diagnostics and M7 profiling. Run with python -B."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "m6"), str(root / "m7/runners")]
import diagnostics
from m7_profile_train import instrument
from m7_profile_warm import CASES, filename, verify


def main():
    for path in (root / "m7").rglob("*.sh"):
        subprocess.run(["bash", "-n", path], check=True)
    source = (root.parent / "train.py").read_text()
    generated = instrument(source)
    if generated.count("loss = train_step(measured)") != 1:
        raise RuntimeError("Missing profile loop")
    if len({filename(*case) for case in CASES}) != 7:
        raise RuntimeError("Trace filename collision")
    if len(sys.argv) > 1:
        for case in CASES:
            verify(Path(sys.argv[1]) / filename(*case))
    for study, prefix in [("smoke", "smoke"), ("calibration", "cal")]:
        baseline = None
        for arm in diagnostics.SUITES[study]:
            folder = root / "m6/records" / prefix / arm
            baseline = diagnostics.verify(folder, study, arm, baseline, archived=True)
    print("PASS archived diagnostic records, capture builder and Bash syntax")


if __name__ == "__main__":
    main()
