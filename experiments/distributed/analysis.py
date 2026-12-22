"""Check saved evidence and compute paired and per-rank statistics without a GPU."""
import csv
import json
import math
from pathlib import Path
from statistics import median

CAPS = (25, 50, 100, 250)
ORDERS = ((25,50,250,100), (50,100,25,250), (100,250,50,25), (250,25,100,50))
MODES = ("te-bf16", "fp8", "nvfp4")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cases(suite, world):
    if suite == "m6":
        for mode in MODES:
            yield mode, "state", world, 0
    else:
        for i, order in enumerate(ORDERS, 1):
            yield f"r{i}-single", "single", 1, 0
            for cap in order:
                yield f"r{i}-{cap}", "sweep", world, cap
        for cap in CAPS:
            yield f"profile-{cap}", "profile", world, cap


def states(folder, mode, world):
    ref = None
    diff = {}
    for rank in range(world):
        record = read(folder / f"state{rank}.json")
        check(record["rank"] == rank and record["mode"] == mode, "state identity")
        values = record["tensors"]
        for field in ("step", "exp_avg", "exp_avg_sq"):
            check(sum(k.startswith("adam/") and k.endswith("/"+field) for k in values) == 292,
                  "incomplete AdamW state")
        for side in ("scaling_fwd", "scaling_bwd"):
            for field in ("scale", "amax_history"):
                keys = [k for k in values if k.startswith("fp8/") and k.endswith(f"/{side}/{field}")]
                check(len(keys) == (96 if mode == "fp8" else 0), "incomplete metadata")
        check(len(values) == (1260 if mode == "fp8" else 876), "unexpected state keys")
        check(all(len(v["sha256"]) == 64 and len(bytes.fromhex(v["sha256"])) == 32
                  and v["dtype"] and isinstance(v["shape"], list) for v in values.values()), "invalid digest")
        if ref is None:
            ref = values
        else:
            diff[str(rank)] = sorted(k for k in ref.keys() | values.keys() if ref.get(k) != values.get(k))
    return dict(mode=mode, tensors_per_rank=len(ref), match=not any(diff.values()), differences=diff)


def union(events):
    spans = []
    for a,b in sorted((e["ts"], e["ts"] + e["dur"]) for e in events):
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a,b])
    return spans


def overlap(trace, sizes, cap, rank):
    events = trace["traceEvents"]
    marks = [e["name"] for e in events if e.get("cat") == "user_annotation"
             and e.get("name","").startswith("M7/step_")]
    check(sorted(marks) == [f"M7/step_{s}" for s in range(51,56)], "profile step markers")
    kernels = [e for e in events if e.get("cat") == "kernel"]
    comm = sorted([e for e in kernels if "nccl" in e["name"].lower()], key=lambda e:e["ts"])
    compute = union(e for e in kernels if "nccl" not in e["name"].lower())
    check(compute and len(comm) == len(union(comm)) == 5*len(sizes), "unexpected NCCL count or overlap")
    check(all(e["args"]["dtype"] == "Float" and e["args"]["Collective name"] == "allreduce"
              for e in comm), "unexpected collective")
    check([4*e["args"]["In msg nelems"] for e in comm] == sizes*5, "bucket sequence")
    rows = []
    for i,e in enumerate(comm):
        step, bucket = divmod(i, len(sizes))
        start, stop = e["ts"], e["ts"] + e["dur"]
        shared = sum(min(stop,b)-max(start,a) for a,b in compute if a < stop and b > start)
        rows.append(dict(cap=cap, rank=rank, step=51+step, bucket=bucket+1, bytes=sizes[bucket],
                         us=e["dur"], compute_us=shared, kernel=e["name"]))
    total = sum(r["us"] for r in rows)
    both = sum(r["compute_us"] for r in rows)
    tail = rows[len(sizes)-1::len(sizes)]
    return dict(cap=cap, rank=rank, buckets=len(sizes), nccl_ms=total/5000,
                overlap_pct=100*both/total, outside_compute_ms=(total-both)/5000,
                final_ms=sum(r["us"] for r in tail)/5000,
                final_outside_ms=sum(r["us"]-r["compute_us"] for r in tail)/5000), rows


def inspect(folder, case):
    name, kind, world, cap = case
    result = read(folder / "result.json")
    c, m = result["config"], result["metrics"]
    state = kind == "state"
    steps, warm, log = {"state": (100,20,10), "profile": (70,60,5)}.get(kind,(200,50,10))
    batch = 8 if state else 16
    expected = dict(model="gpt-1.3b" if state else "gpt-125m", precision=name if state else "bf16",
                    world_size=world, micro_bs=batch, grad_accum=1, block_size=1024, steps=steps,
                    bench_warmup=warm, log_every=log, tokens_per_step=1024*batch*world,
                    compile=False, backend="auto" if state else "flash", seed=1337,
                    data="synthetic", strategy="ddp", device="cuda")
    check(all(c[k] == v for k,v in expected.items()), name+" configuration")
    check(m["measured_steps"] == steps-warm and m["warmup_steps_discarded"] == warm
          and math.isfinite(m["final_loss"]) and m["tokens_per_sec"] > 0, name+" metrics")
    if world > 1:
        marker = f"{292 if state else 148} parameter tensors identical across {world} ranks; all parameters finite"
        check(marker in (folder / "run.log").read_text(), name+" replica check")
    if state:
        return states(folder, name, world)
    check(all("aten::_scaled_dot_product_flash_attention"+s in m["attn_kernels_observed"]
              for s in ("", "_backward")), "Flash dispatch")
    check(0 < m["mfu"] <= 1 and m["step_time_p50_ms"] > 0, "invalid MFU or latency")
    sizes = None
    for rank in range(world if cap else 0):
        r = read(folder / f"layout{rank}.json")
        check(r["rank"] == rank and r["cap"] == cap and sum(r["sizes"]) == 497903616
              and min(r["sizes"]) > 0, "rank or payload")
        check(sizes is None or sizes == r["sizes"], "layouts differ")
        sizes = r["sizes"]
    return dict(name=name, world=world, cap=cap, sizes=sizes, tps=m["tokens_per_sec"],
                mfu_pct=100*m["mfu"], p50_ms=m["step_time_p50_ms"], p95_ms=m["step_time_p95_ms"],
                peak_gb=m["peak_mem_gb"], final_loss=m["final_loss"])



def plot(root, world, pairs, ranks):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="420" '
           'font-family="sans-serif" font-size="15" fill="#162844">',
           '<rect width="900" height="420" fill="#f7fafc"/>']

    def label(x, y, text, size=15):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{text}</text>')

    label(30, 40, f"GPT-125M   /   {world} B200s   /   eager BF16 Flash", 22)
    label(30, 83, "Throughput gain vs 25 MiB by round (%)", 17)
    label(480, 83, "NCCL outside other kernels (ms/step)", 17)
    limit = max(1, max(abs(r["gain_pct"]) for r in pairs))
    high = max(0.001, max(r["outside_compute_ms"] for r in ranks))
    for j in range(4):
        label(125+j*78,118,f"R{j+1}")
    for j in range(world):
        label(562+j*78,118,f"Rank {j}")
    for i,cap in enumerate(CAPS):
        y = 159+51*i
        for offset in (30,480):
            label(offset,y,f"{cap} MiB")
        for j,r in enumerate(p for p in pairs if p["cap"] == cap):
            v = r["gain_pct"]
            color = "#0e9488" if v >= 0 else "#d56538"
            x = 106+j*78
            svg.append(f'<rect x="{x}" y="{y-24}" width="73" height="38" rx="4" '
                       f'fill="{color}" fill-opacity="{0.08+0.38*abs(v)/limit}"/>')
            label(x+8,y,f"{v:+.2f}")
        for r in (r for r in ranks if r["cap"] == cap):
            x = 557+r["rank"]*78
            v = r["outside_compute_ms"]
            svg.append(f'<rect x="{x}" y="{y-24}" width="73" height="38" rx="4" '
                       f'fill="#4285c5" fill-opacity="{0.06+0.44*v/high}"/>')
            label(x+9,y,f"{v:.3f}")
    label(30,373,"Left shows unprofiled runs. Right shows five profiled updates per rank.")
    label(30,398,"Time outside non-NCCL kernels can overlap copies or host work. It does not measure critical-path delay.")
    (root/"overview.svg").write_text("\n".join(svg+["</svg>"]))


def analyze(root):
    plan = read(root / "protocol.json")
    suite, world = plan["suite"], plan["world"]
    check(suite in ("m6","m7") and world in (2,4), "invalid protocol")
    results = {c[0]:inspect(root/c[0], c) for c in cases(suite, world)}
    if suite == "m6":
        write(root/"state_comparison.json", results)
        return all(r["match"] for r in results.values())
    ranks, buckets, summary, pairs = [], [], [], []
    for cap in CAPS:
        p = f"profile-{cap}"
        sizes = results[p]["sizes"]
        for rank in range(world):
            stats, rows = overlap(read(root/p/f"rank{rank}.json"), sizes, cap, rank)
            ranks.append(stats)
            buckets.extend(rows)
        subset = []
        for i in range(1,5):
            item = results[f"r{i}-{cap}"]
            check(sizes == item["sizes"], "profile and benchmark layouts differ")
            base = results[f"r{i}-25"]
            single = results[f"r{i}-single"]["tps"]
            subset.append(dict(round=i, cap=cap, tps=item["tps"], mfu_pct=item["mfu_pct"],
                               gain_pct=100*(item["tps"]/base["tps"]-1),
                               p50_gain_pct=100*(base["p50_ms"]/item["p50_ms"]-1),
                               single_tps=single, efficiency_pct=100*item["tps"]/(world*single)))
        pairs.extend(subset)
        summary.append(dict(cap=cap, buckets=len(sizes), wins=sum(x["gain_pct"]>0 for x in subset),
                            **{k:median(r[k] for r in subset) for k in
                               ("tps","mfu_pct","gain_pct","p50_gain_pct","efficiency_pct")}))
    table(root/"runs.csv", [r for k,r in results.items() if not k.startswith("profile")])
    for key, rows in [("pairs",pairs),("summary",summary),("ranks",ranks),("buckets",buckets)]:
        table(root/(key+".csv"), rows)
    plot(root, world, pairs, ranks)
    print(json.dumps(summary, indent=2))
    return True


if __name__ == "__main__":
    import sys
    raise SystemExit(0 if analyze(Path(sys.argv[1])) else 2)
