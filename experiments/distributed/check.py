"""Portable offline tests. Optionally supply the directory of original M7 archives."""
import csv
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from statistics import median

import analysis as a
import capture
import launch

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = Path(sys.argv.pop(1)) if __name__ == "__main__" and len(sys.argv)>1 else None
SIZES = [300000000,197903616]


def trace():
    events = []
    for i in range(51,56):
        events.append(dict(cat="user_annotation", name=f"M7/step_{i}"))
        events.append(dict(cat="kernel", name="gemm", ts=i*100, dur=15))
        for j,size in enumerate(SIZES):
            args = {"dtype":"Float","Collective name":"allreduce","In msg nelems":size//4}
            events.append(dict(cat="kernel", name="ncclAllReduce", ts=i*100+10+30*j, dur=10, args=args))
    return dict(traceEvents=events)


def fixture(folder, case):
    name, kind, world, cap = case
    state = kind == "state"
    steps,warm,log = {"profile":(70,60,5),"state":(100,20,10)}.get(kind,(200,50,10))
    batch = 8 if state else 16
    c = dict(model="gpt-1.3b" if state else "gpt-125m", precision=name if state else "bf16",
             world_size=world, micro_bs=batch, grad_accum=1, block_size=1024, steps=steps,
             bench_warmup=warm, log_every=log, tokens_per_step=1024*batch*world, device="cuda",
             compile=False, backend="auto" if state else "flash", seed=1337,
             data="synthetic", strategy="ddp")
    m = dict(measured_steps=steps-warm, warmup_steps_discarded=warm, final_loss=5,
             tokens_per_sec=world*100, mfu=0.15, peak_mem_gb=18, step_time_p50_ms=37,
             step_time_p95_ms=38, attn_kernels_observed=["aten::_scaled_dot_product_flash_attention"+s
                                                          for s in ("","_backward")])
    a.write(folder/"result.json",dict(config=c,metrics=m))
    for rank in range(world):
        if cap:
            a.write(folder/f"layout{rank}.json",dict(cap=cap,rank=rank,sizes=SIZES))
        if kind == "profile":
            a.write(folder/f"rank{rank}.json",trace())
        if state:
            keys = [f"adam/p{i}/{k}" for i in range(292) for k in ("step","exp_avg","exp_avg_sq")]
            if name == "fp8":
                keys += [f"fp8/m{i}/scaling_{side}/{k}" for i in range(96)
                         for side in ("fwd","bwd") for k in ("scale","amax_history")]
            values = {k:dict(shape=[1],dtype="torch.float32",sha256="0"*64) for k in keys}
            a.write(folder/f"state{rank}.json",dict(rank=rank,mode=name,tensors=values))
    return f"{292 if state else 148} parameter tensors identical across {world} ranks; all parameters finite"


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def test_build(self):
        src = (ROOT/"train.py").read_text(encoding="utf-8")
        for world in (2,4):
            for suite in ("m6","m7"):
                for case in a.cases(suite,world):
                    name,kind,n,cap = case
                    code = capture.build(src,kind,cap)
                    self.assertEqual("audit.snapshot(" in code, kind=="state")
                    self.assertEqual("--verify-ddp-replicas" in launch.command(case,"x"), n>1)
                    if cap:
                        self.assertIn(f"bucket_cap_mb={cap},",code)
        with self.assertRaises(ValueError):
            capture.build(src+" ","profile",25)
        for column in zip(*a.ORDERS):
            self.assertEqual(sorted(column),list(a.CAPS))

    def test_four_ranks(self):
        case = ("profile-25","profile",4,25)
        marker = fixture(self.d,case)
        (self.d/"run.log").write_text(marker)
        launch.validate(self.d,case)
        row,_ = a.overlap(trace(),SIZES,25,3)
        self.assertEqual(row["overlap_pct"],25)
        self.assertEqual(row["final_outside_ms"],0.01)
        a.write(self.d/"layout3.json",dict(rank=3,cap=25,sizes=SIZES[::-1]))
        with self.assertRaisesRegex(ValueError,"layouts differ"):
            launch.validate(self.d,case)
        a.write(self.d/"layout3.json",dict(rank=3,cap=25,sizes=SIZES))
        bad = trace()
        bad["traceEvents"][-1]["args"]["In msg nelems"] += 1
        a.write(self.d/"rank3.json",bad)
        with self.assertRaisesRegex(ValueError,"bucket sequence"):
            launch.validate(self.d,case)
        (self.d/"rank3.json").unlink()
        with self.assertRaises(FileNotFoundError):
            launch.validate(self.d,case)

    def test_state(self):
        fixture(self.d,("fp8","state",4,0))
        self.assertTrue(a.states(self.d,"fp8",4)["match"])
        path = self.d/"state3.json"
        record = a.read(path)
        key = "fp8/m95/scaling_bwd/amax_history"
        record["tensors"][key]["sha256"] = "1"*64
        a.write(path,record)
        self.assertEqual(a.states(self.d,"fp8",4)["differences"]["3"],[key])
        del record["tensors"]["adam/p2/step"]
        a.write(path,record)
        with self.assertRaisesRegex(ValueError,"incomplete AdamW"):
            a.states(self.d,"fp8",4)

    @unittest.skipUnless(ARCHIVES,"optional original archives")
    def test_archive_replay(self):
        with (ROOT/"experiments/m7/step114/ranks.csv").open() as f:
            expected = {(int(r["cap"]),int(r["rank"])):r for r in csv.DictReader(f)}
        speeds = {}
        with tarfile.open(ARCHIVES/"m7-sweep.tar.gz") as sweep, tarfile.open(ARCHIVES/"m7-overlap.tar.gz") as prof:
            for name,kind,n,cap in a.cases("m7",2):
                if kind != "sweep":
                    continue
                data = json.load(sweep.extractfile(f"./{name}.json"))
                a.write(self.d/"result.json",data)
                (self.d/"run.log").write_bytes(sweep.extractfile(f"./{name}.log").read())
                for rank in range(2):
                    prefix = f"cap{cap}/rank{rank}"
                    meta = json.load(prof.extractfile(prefix+"-buckets.json"))
                    sizes = list(map(int,meta["rebuilt_bucket_sizes"].split(",")))
                    self.assertEqual(sizes,data["sizes"])
                    a.write(self.d/f"layout{rank}.json",dict(cap=cap,rank=rank,sizes=sizes))
                    if name.startswith("r1-"):
                        stats,_ = a.overlap(json.load(prof.extractfile(prefix+".json")),sizes,cap,rank)
                        for field,old in [("nccl_ms","nccl_ms"),("overlap_pct","kernel_pct"),
                                          ("outside_compute_ms","outside_kernel_ms"),("final_ms","last_ms")]:
                            self.assertAlmostEqual(stats[field],float(expected[cap,rank][old]),places=5)
                speeds[name] = a.inspect(self.d,(name,kind,n,cap))["tps"]
        for cap,gain in zip(a.CAPS,[0,-0.043,0.828,-0.040]):
            paired = [100*(speeds[f"r{i}-{cap}"]/speeds[f"r{i}-25"]-1) for i in range(1,5)]
            self.assertAlmostEqual(median(paired),gain,places=3)


if __name__=="__main__":
    unittest.main()
