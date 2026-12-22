"""Audit committed results without network access, GPU hardware or raw traces."""
import csv
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CAPS = (25, 50, 100, 250)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(record, key, expected):
    value = float(record[key])
    require(math.isfinite(value) and math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9),
            f"{key}: expected {expected}, found {value} in {record}")


def indexed(path, *keys):
    rows = {}
    with (ROOT / "m7" / path).open(newline="", encoding="utf-8") as file:
        for record in csv.DictReader(file):
            key = tuple(int(record[k]) for k in keys)
            require(key not in rows, f"{path}: duplicate {key}")
            rows[key] = record
    return rows


def check_m6():
    # Keep the published outputs out of the scratch tree so stale files cannot pass.
    source = ROOT / "m6"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copyfile(source / "analyze.py", work / "analyze.py")
        shutil.copytree(source / "records", work / "records")
        subprocess.run([sys.executable, "analyze.py"], cwd=work, check=True)
        tables = {p.name for p in (source / "results").glob("*.csv")}
        require(tables and tables == {p.name for p in (work / "results").glob("*.csv")},
                "M6: generated CSV file set differs")
        for name in sorted(tables):
            old = (source / "results" / name).read_text(encoding="utf-8")
            new = (work / "results" / name).read_text(encoding="utf-8")
            require(old == new, f"M6: {name} differs from regenerated results")
        print(f"PASS M6: {len(tables)} regenerated tables")


def check_pairs():
    pairs = indexed("step109/pairs.csv", "pair")
    require(set(pairs) == {(1,), (2,), (3,)}, "M7: expected three backend pairs")
    for row in pairs.values():
        flash, cudnn = float(row["flash_tps"]), float(row["cudnn_tps"])
        require(min(flash, cudnn) > 0, "Invalid throughput")
        close(row, "gain_pct", 100 * (cudnn / flash - 1))
        close(row, "saved_ms", 128 * 1024 * 1000 * (1 / flash - 1 / cudnn))
        close(row, "mfu_pp", float(row["cudnn_mfu_pct"]) - float(row["flash_mfu_pct"]))
    print("PASS M7: three Flash/cuDNN pairs")


def check_ddp():
    runs = indexed("step113/runs.csv", "cap_MiB", "round")
    summary = indexed("step113/summary.csv", "cap_MiB")
    sizes = indexed("step113/layouts.csv", "cap_MiB", "index")
    events = indexed("step114/buckets.csv", "cap", "rank", "step", "bucket")
    ranks = indexed("step114/ranks.csv", "cap", "rank")
    require(len(summary) == 4 and len(runs) == 16 and len(ranks) == 8, "Unexpected DDP coverage")
    for cap, count in zip(CAPS, (13, 7, 4, 2)):
        stats = summary[cap,]
        close(stats, "count", count)
        gains, typical = [], []
        for i in range(1, 5):
            row, base = runs[cap, i], runs[25, i]
            gains.append(100 * (float(row["tok_s"]) / float(base["tok_s"]) - 1))
            typical.append(100 * (float(base["p50_ms"]) / float(row["p50_ms"]) - 1))
            close(row, "paired_pct", gains[-1])
            close(row, "typical_window_gain_pct", typical[-1])
        close(stats, "median_paired_pct", median(gains))
        close(stats, "median_typical_gain_pct", median(typical))
        close(stats, "wins", sum(g > 0 for g in gains))
        layout = [int(sizes[cap, j]["bytes"]) for j in range(1, count + 1)]
        require(min(layout) > 0 and sum(layout) == 497903616, f"{cap}: wrong gradient size")
        for rank in range(2):
            total = shared = tail = 0.0
            for step in range(51, 56):
                for j, size in enumerate(layout, 1):
                    row = events[cap, rank, step, j]
                    close(row, "MiB", size / 2**20)
                    duration, overlap = float(row["nccl_us"]), float(row["kernel_us"])
                    require(0 <= overlap <= duration and duration > 0, f"Bad overlap: {row}")
                    total += duration
                    shared += overlap
                    if j == count:
                        tail += duration
            # Five profiled steps, with durations in microseconds.
            row = ranks[cap, rank]
            close(row, "nccl_ms", total / 5000)
            close(row, "kernel_pct", 100 * shared / total)
            close(row, "outside_kernel_ms", (total - shared) / 5000)
            close(row, "last_ms", tail / 5000)
    require(len(sizes) == 26 and len(events) == 260, "Unexpected layout or trace records")
    print("PASS M7: 16 sweep runs, eight rank profiles and 260 collective records")


if __name__ == "__main__":
    check_m6()
    check_pairs()
    check_ddp()
