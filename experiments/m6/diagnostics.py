"""First-step projection comparisons shared by the two M6 diagnostic suites."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import run

check = run.require

SUITES = {
    "smoke": ("te-bf16", "fp8", "bf16", "nvfp4", "fp8-replay"),
    "calibration": ("te-bf16", "fp8", "fp8-calibrated"),
}

class Probe:
    def __init__(self,model,mode,out):
        self.params={n:p for n,p in model.named_parameters()
                     if n.startswith('transformer.h.') and n.endswith('.weight') and p.ndim==2}
        check(len(self.params)==48,'Expected 48 internal projection weights')
        self.mode=mode
        self.out=out
    def snapshot(self):
        self.before={n:p.detach().clone() for n,p in self.params.items()}
    def measure(self,kind):
        import torch
        if kind=='update':
            values={n:p.detach()-self.before[n] for n,p in self.params.items()}
            del self.before
        else:
            values={n:p.grad.detach() for n,p in self.params.items()}
        ref_path=Path(os.environ['M6_REF'])/('update.pt' if kind=='update' else 'gradient.pt')
        if self.mode=='te-bf16':
            torch.save(values,ref_path)
            refs=values
        else:
            refs=torch.load(ref_path,weights_only=True,map_location='cuda:0')
        check(refs.keys()==values.keys(),'Projection names mismatch')
        stats=[]
        for name,x in values.items():
            r=refs[name].float().flatten()
            a=x.float().flatten()
            stats.append(torch.stack([a.dot(a),r.dot(r),a.dot(r),(a-r).square().sum(),(a==0).float().sum()]))
        mat=torch.stack(stats).double().cpu()
        check(bool(torch.isfinite(mat).all()),'Nonfinite comparison')
        def metrics(row,count):
            aa,rr,ar,dd,z=row.tolist()
            check(rr>0,'Zero reference norm')
            return dict(ratio=(aa/rr)**.5,rel_L2=(dd/rr)**.5,cosine=ar/(aa*rr)**.5 if aa else None,
                        zeros_pct=z*100/count)
        by_layer={n:metrics(row,values[n].numel()) for n,row in zip(values,mat)}
        total=metrics(mat.sum(0),sum(v.numel() for v in values.values()))
        worst=min(by_layer,key=lambda n:by_layer[n]['cosine'] if by_layer[n]['cosine'] is not None else -2)
        report={'aggregate':total,'lowest_cosine_layer':worst,'by_layer':by_layer}
        (self.out/(kind+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
        print('PROBE',kind,json.dumps(total),'lowest cosine:',worst,by_layer[worst]['cosine'],flush=True)

def verify(folder, study, arm, baseline, *, archived=False):
    cfg = run.read(folder / "config.json")
    rows = list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))
    vals = [r for r in rows if r["event"] == "val"]
    steps = [r for r in rows if r["event"] == "train"]
    key = [cfg[k] for k in ("initial_sha256", "order_sha256", "data", "git",
                            "seed", "batch", "length", "runner_sha256")]
    if baseline is None:
        baseline = (key, vals[0]["val_loss"])
    check(key == baseline[0] and abs(vals[0]["val_loss"] - baseline[1]) < 1e-5,
          "Initialization, order or initial loss mismatch")
    replay = arm == "fp8-replay"
    check([r["step"] for r in vals] == ([0] if replay else [0,5,10]), "Validation schedule")
    check(all(r["val_tokens"] == 33792 for r in vals), "Validation token count")
    kinds = ["gradient", "repeat" if replay else "update"]
    if replay:
        check(not steps and (archived or "FROZEN_REPLAY_PASS" in (folder / "run.log").read_text()),
              "Incomplete frozen replay")
    else:
        check(run.read(folder / "summary.json")["tokens"] == 163840, "Update count")
        check([r["step"] for r in steps] == list(range(1,11)), "Training schedule")
        if study == "calibration":
            check(all(abs(r["lr"] - 3e-6*r["step"]) < 1e-14 for r in steps), "Warmup LR")
    extra = [r for r in rows if r["event"] == "calibration"]
    check(len(extra) == int(arm == "fp8-calibrated"), "Calibration count")
    if extra:
        check(extra[0]["optimizer_steps"] == 0 and extra[0]["extra_tokens"] == 16384,
              "Calibration budget")
        kinds.append("discarded")
    for kind in kinds:
        record = run.read(folder / (kind + ".json"))
        matrices = record["by_layer"]
        check(len(matrices) == 48, "Missing projection matrices")
        zeros = sum(row["zeros_pct"] == 100 for row in matrices.values())
        print(arm, kind, record["aggregate"], "fully zero matrices", zeros, flush=True)
    return baseline


def launch(study):
    if not os.getenv("P4_M6_DATA") or not os.getenv("P4_M6_OUTPUT"):
        raise SystemExit("Set P4_M6_DATA and P4_M6_OUTPUT as for run.py")
    run.HOME.mkdir(parents=True, exist_ok=True)
    check(shutil.disk_usage(run.HOME).free > 2*2**30, "Need space for temporary tensors")
    root = Path(tempfile.mkdtemp(prefix=study+"-", dir=run.HOME))
    print("Results", root, flush=True)
    baseline = None
    with tempfile.TemporaryDirectory(dir=root) as ref:
        for arm in SUITES[study]:
            folder = root / arm
            folder.mkdir()
            env = dict(os.environ, M6_REF=ref)
            env.setdefault("CUDA_VISIBLE_DEVICES", "0")
            cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), study, arm, str(folder)]
            log = folder / "run.log"
            with log.open("w") as stream:
                ret = subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if ret.returncode:
                raise RuntimeError(f"{log}\n" + "\n".join(log.read_text().splitlines()[-30:]))
            baseline = verify(folder, study, arm, baseline)
    archive = root.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(root, arcname=root.name)
    print("Archive", archive, run.digest(archive))


if __name__ == "__main__":
    study, arm, target = sys.argv[1:]
    folder = Path(target)
    check(arm in SUITES[study] and set(folder.iterdir()) == {folder / "run.log"},
          "Unexpected child or output directory")
    run.setup(1337)
    run.train(arm, folder, diagnostic=study, probe_factory=Probe)
