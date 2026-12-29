"""Audit the published four-B200 tables, optionally replaying both private archives."""
import argparse
import csv
import hashlib
import json
import math
import re
import struct
import tarfile
import tempfile
from pathlib import Path
from statistics import median

from analysis import CAPS, MODES, analyze, cases, check, plot, read, table

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
INPUTS = {
    "m6-four-b200-state.tar.gz": "5aa29292ffe86dc950c987e4e12085ee5e5a350c3c2338828d3501706f5a94cd",
    "m7-four-b200-v2.tar.gz": "0c4b82ff6e7317017e636e189248ce151fcf4936928bbefbd8fe0ef9cc48a587",
}
REVISION = "634d2fb4e5a5d4264e29cdd33ff330b69356a294"
COUNTER = hashlib.sha256(struct.pack("<f", 101)).hexdigest()


def groups(mode):
    for key in ("step", "exp_avg", "exp_avg_sq"):
        yield key, 292
    if mode == "fp8":
        for side in ("scaling_fwd", "scaling_bwd"):
            for key in ("scale", "amax_history"):
                yield side + "/" + key, 96


def digest(values):
    data = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def states(root):
    for mode in MODES:
        for rank in range(4):
            tensors = read(root / mode / f"state{rank}.json")["tensors"]
            for field, count in groups(mode):
                subset = {k: v for k, v in tensors.items() if k.endswith("/" + field)}
                check(len(subset) == count, field)
                for value in subset.values():
                    if field == "step":
                        check(value == dict(shape=[], dtype="torch.float32", sha256=COUNTER),
                              "unexpected counter")
                    elif field.startswith("scaling"):
                        width = 3 if "fwd" in field else 2
                        shape = [width] if field.endswith("scale") else [16, width]
                        check(value["shape"] == shape, field)
                yield dict(mode=mode, rank=rank, field=field, count=count, sha256=digest(subset))


def windows(root):
    for name, kind, _, _ in cases("m7", 4):
        if kind != "sweep":
            continue
        log = (root / name / "run.log").read_text(encoding="utf-8")
        matches = re.findall(r"^step\s+(\d+)\s+\|\s*([\d,]+) tok/s", log, re.M)
        for step, rate in matches:
            yield dict(name=name, end_step=int(step), cumulative_tps=int(rate.replace(",", "")))


def starts(root):
    # Keep offsets only, relative to the earliest first collective of each step.
    for cap in CAPS:
        times = []
        for rank in range(4):
            trace = read(root / f"profile-{cap}" / f"rank{rank}.json")
            kernels = sorted(e["ts"] for e in trace["traceEvents"]
                             if e.get("cat") == "kernel" and "nccl" in e["name"].lower())
            times.append(kernels[::len(kernels)//5])
        for step, column in enumerate(zip(*times), 51):
            for rank, ts in enumerate(column):
                yield dict(cap=cap, step=step, rank=rank, offset_us=ts-min(column))


def replay(folder, tmp):
    for filename, expected in INPUTS.items():
        path = folder / filename
        check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, filename)
        dest = tmp / filename[:2]
        with tarfile.open(path) as archive:
            archive.extractall(dest, filter="data")
        root, = dest.iterdir()
        plan = read(root / "protocol.json")
        check(plan["world"] == 4 and plan["suite"] == filename[:2]
              and plan["environment"]["git"] == REVISION, "protocol")
        check(analyze(root), filename)
        if plan["suite"] == "m6":
            table(tmp / "states.csv", list(states(root)))
        else:
            for name in ("runs", "pairs", "summary", "ranks", "buckets"):
                (root / f"{name}.csv").replace(tmp / f"{name}.csv")
            table(tmp / "windows.csv", list(windows(root)))
            table(tmp / "starts.csv", list(starts(root)))


def rows(root, name):
    with (root / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(actual, expected, label):
    check(len(actual) == len(expected), label)
    for a, b in zip(actual, expected):
        check(a.keys() == b.keys(), label)
        for key, value in b.items():
            if a[key] != str(value):
                check(key != "sha256" and math.isclose(float(a[key]), float(value),
                      rel_tol=1e-10, abs_tol=1e-9), f"{label} {key}")


def verify(root, tmp, write):
    records = rows(root, "states")
    expected = []
    for mode in MODES:
        ref = {r["field"]: r["sha256"] for r in records if r["mode"] == mode and r["rank"] == "0"}
        for rank in range(4):
            for field, count in groups(mode):
                check(re.fullmatch("[0-9a-f]{64}", ref[field]), field)
                expected.append(dict(mode=mode, rank=rank, field=field, count=count, sha256=ref[field]))
    compare(records, expected, "rank state digests")
    data = rows(root, "runs")
    plan = [(name, world, cap) for name, kind, world, cap in cases("m7", 4) if kind != "profile"]
    check([(r["name"], int(r["world"]), int(r["cap"])) for r in data] == plan, "run order")
    runs = {r["name"]: r for r in data}
    pairs, summaries, ranks = [], [], []
    buckets = rows(root, "buckets")
    starts_by_step = rows(root, "starts")
    check(len(buckets) == 520 and len(starts_by_step) == 80, "profile coverage")
    timings = rows(root, "windows")
    check(len(timings) == 240, "timing coverage")
    for cap, count, expected_slow in zip(CAPS, (13, 7, 4, 2), (10, 7, 5, 10)):
        sizes = json.loads(runs[f"r1-{cap}"]["sizes"])
        check(len(sizes) == count and sum(sizes) == 497903616, "payload")
        slow = 0
        for i in range(1, 5):
            name = f"r{i}-{cap}"
            row, ref = runs[name], runs[f"r{i}-25"]
            single = float(runs[f"r{i}-single"]["tps"])
            check(json.loads(row["sizes"]) == sizes, "layout")
            tps = float(row["tps"])
            pairs.append(dict(round=i, cap=cap, tps=tps, mfu_pct=float(row["mfu_pct"]),
                              gain_pct=100*(tps/float(ref["tps"])-1),
                              p50_gain_pct=100*(float(ref["p50_ms"])/float(row["p50_ms"])-1),
                              single_tps=single, efficiency_pct=25*tps/single))
            elapsed = 0
            samples = [r for r in timings if r["name"] == name]
            check([int(r["end_step"]) for r in samples] == list(range(60, 201, 10)), name)
            for r in samples:
                end = (int(r["end_step"])-50)*65536000/int(r["cumulative_tps"])
                check(end > elapsed, "window duration")
                slow += (end-elapsed)/10 > 40
                elapsed = end
            check(abs(int(samples[-1]["cumulative_tps"])-tps) <= 0.51, "final throughput")
        check(slow == expected_slow, "slow window count")
        subset = pairs[-4:]
        summaries.append(dict(cap=cap, buckets=count, wins=sum(p["gain_pct"] > 0 for p in subset),
                              **{k: median(p[k] for p in subset) for k in
                                 ("tps", "mfu_pct", "gain_pct", "p50_gain_pct", "efficiency_pct")}))
        outside = []
        for step in range(51, 56):
            offsets = [r for r in starts_by_step if int(r["cap"]) == cap and int(r["step"]) == step]
            spans = [float(r["offset_us"]) for r in offsets]
            check([int(r["rank"]) for r in offsets] == list(range(4)) and min(spans) == 0, "starts")
            if cap == 250 and step == 51:
                check(round(max(spans)/1000, 3) == 21.128, "first collective span")
                print(f"250 MiB first launch span {max(spans)/1000:.3f} ms")
            block = [r for r in buckets if int(r["cap"]) == cap and int(r["step"]) == step]
            outside.append(sum(float(r["us"])-float(r["compute_us"]) for r in block)/4000)
        print(f"{cap} MiB: {slow}/60 windows >40 ms, mean outside (ms) {sum(outside)/5:.4f}, "
              f"steps 51-52 {sum(outside[:2])/2:.4f}, 53-55 {sum(outside[2:])/3:.4f}")
        for rank in range(4):
            group = [r for r in buckets if int(r["cap"]) == cap and int(r["rank"]) == rank]
            check([(int(r["step"]), int(r["bucket"]), int(r["bytes"])) for r in group] ==
                  [(s, j, size) for s in range(51, 56) for j, size in enumerate(sizes, 1)], "sequence")
            check(all(0 <= float(r["compute_us"]) <= float(r["us"])+1e-3
                      and "AllReduce_Sum_f32_RING_LL(" in r["kernel"] for r in group), "NCCL")
            tail = group[count-1::count]
            check(all(float(r["compute_us"]) == 0 for r in tail), "final overlap")
            total = sum(float(r["us"]) for r in group)
            both = sum(float(r["compute_us"]) for r in group)
            final = sum(float(r["us"]) for r in tail)/5000
            ranks.append(dict(cap=cap, rank=rank, buckets=count, nccl_ms=total/5000,
                              overlap_pct=100*both/total, outside_compute_ms=(total-both)/5000,
                              final_ms=final, final_outside_ms=final))
    for name, values in (("pairs", pairs), ("summary", summaries), ("ranks", ranks)):
        compare(rows(root, name), values, name)
    # Python 3.12 changed float summation. Render from the verified published
    # rank values so tiny differences do not change SVG opacity strings.
    display = [dict(cap=int(r["cap"]), rank=int(r["rank"]),
                    outside_compute_ms=float(r["outside_compute_ms"]))
               for r in rows(root if write else OUT, "ranks")]
    plot(tmp, 4, pairs, display)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--write", action="store_true", help="rebuild tables from both pinned archives")
    args = parser.parse_args()
    if args.write and not args.archives:
        parser.error("--write requires --archives")
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        if args.archives:
            replay(args.archives, tmp)
        verify(tmp if args.archives else OUT, tmp, args.write)
        for path in sorted(tmp.glob("*.csv")) + [tmp / "overview.svg"]:
            dest = OUT / path.name
            if args.write:
                dest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
            elif path.suffix == ".csv":
                compare(rows(OUT, path.stem), rows(tmp, path.stem), path.name)
            else:
                check(path.read_text() == dest.read_text(), "figure")
    print("PASS four-B200 state, paired scaling, windows, overlap and figure")


if __name__ == "__main__":
    main()
