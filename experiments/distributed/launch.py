"""One-node B200 experiments. Run this file from the P4 repository root."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import traceback

import analysis as a
from capture import build

HERE = Path(__file__).resolve().parent
SOURCES = ("launch.py", "analysis.py", "capture.py")
BASE = "759f9c05e6e10741ef3fb5fabd0653e333f91512"
DEPS = ["train.py", "bench.py", "model.py", "model_configs.py", "m6_precision.py"]
PREDICTIONS = {
    "m7": "At four ranks, all three median paired throughput gains versus 25 MiB "
          "will be within +/-3%, given the small two-rank effects and large final bucket. "
          "Expect 100 MiB to win at least three rounds. Report all four caps, p50 sensitivity, "
          "individual ranks and matched weak scaling. A two-rank run is a pilot only.",
    "m6": "After step zero and 100 additional steps, all AdamW counters and moments "
          "should match bitwise across ranks after gradient reduction. With WORLD amax "
          "reduction, expect identical FP8 forward and backward scales and 16-row histories."
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def metadata(suite, world):
    a.check(Path("train.py").exists(), "Run from the P4 checkout")
    a.check(not output("git", "status", "--porcelain"), "Use a clean checkout")
    for p in DEPS:
        a.check(output("git", "hash-object", p) == output("git", "rev-parse", BASE+":"+p),
                f"{p} differs from measured revision")
    import torch
    a.check(str(torch.__version__) == "2.8.0+cu128", "Expected PyTorch 2.8.0+cu128")
    a.check(torch.cuda.device_count() >= world, "Insufficient visible GPUs")
    devices = [torch.cuda.get_device_name(i) for i in range(world)]
    a.check(all("B200" in name for name in devices), "Expected B200 devices")
    import numpy
    versions = dict(torch=str(torch.__version__), python=sys.version, numpy=numpy.__version__,
                    nccl=torch.cuda.nccl.version())
    if suite == "m6":
        import transformer_engine.pytorch
        from importlib.metadata import version
        versions["te"] = version("transformer-engine")
        a.check(versions["te"] == "2.19.0", "Expected TE 2.19.0")
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        a.check(key not in os.environ, "Launch directly outside torchrun")
    a.check(not os.getenv("NCCL_ALGO") and not os.getenv("NCCL_PROTO"), "Unset forced NCCL algorithm/protocol")
    return dict(suite=suite, world=world, git=output("git","rev-parse","HEAD"),
                measured_base=BASE, devices=devices, visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                gpu_inventory=output("nvidia-smi","--query-gpu=index,name,uuid,driver_version",
                                     "--format=csv,noheader"),
                versions=versions, scripts={f:digest(HERE/f) for f in SOURCES},
                commands={c[0]:command(c, "measured.py") for c in a.cases(suite, world)},
                cases=list(a.cases(suite, world)), prediction=PREDICTIONS[suite],
                seed=1337, omp_threads=1)


def command(case, trainer):
    name, kind, world, cap = case
    state = kind == "state"
    steps, warm, log = {"state":(100,20,10), "profile":(70,60,5)}.get(kind,(200,50,10))
    cmd = [sys.executable, "-B", "-u"]
    if world > 1:
        cmd.extend(["-m","torch.distributed.run","--standalone",f"--nproc-per-node={world}"])
    cmd.extend([str(trainer), "--model", "gpt-1.3b" if state else "gpt-125m",
                "--strategy","ddp","--device","cuda","--precision",name if state else "bf16",
                "--backend","auto" if state else "flash","--micro-bs","8" if state else "16",
                "--grad-accum","1","--seed","1337","--steps",str(steps),"--bench-warmup",str(warm),
                "--log-every",str(log),"--dry-run"])
    if world > 1:
        cmd.append("--verify-ddp-replicas")
    return cmd


def validate(folder, case):
    result = a.inspect(folder, case)
    if case[1] == "profile":
        for rank in range(case[2]):
            a.overlap(a.read(folder/f"rank{rank}.json"), result["sizes"], case[3], rank)
    return result


def execute(root, case):
    name, kind, world, cap = case
    final = root / name
    if final.exists():
        validate(final, case)
        print("Verified existing", name, flush=True)
        return
    folder = Path(tempfile.mkdtemp(prefix="attempt-"+name+"-", dir=root))
    print(now(), "Starting", name, folder, flush=True)
    trainer = folder / "measured.py"
    trainer.write_text(build(Path("train.py").read_text(), kind, cap))
    cmd = command(case, trainer)
    a.write(folder/"command.json", cmd)
    env = dict(os.environ, P4_CASE=str(folder), OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join((str(HERE),str(Path.cwd()),os.getenv("PYTHONPATH",""))))
    with (folder/"run.log").open("w") as log:
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        print("\n".join((folder/"run.log").read_text(errors="replace").splitlines()[-30:]))
        raise RuntimeError(f"Failed {name}, see {folder}/run.log")
    result = validate(folder, case)
    folder.rename(final)
    print("Validated", name, result.get("match", result.get("tps")), flush=True)


def package(root):
    archive = root.with_name(root.name+".tar.gz")
    temp = root.with_name(root.name+".partial")
    with tarfile.open(temp, "w:gz") as tar:
        for path in sorted(root.iterdir()):
            if path.name.startswith("attempt-") or path.name in ("status.json","progress.log"):
                continue
            tar.add(path,arcname=root.name+"/"+path.name)
    with tarfile.open(temp) as tar:
        for m in tar:
            if m.isfile():
                with tar.extractfile(m) as stream:
                    a.check(hashlib.file_digest(stream,"sha256").hexdigest() == digest(root.parent/m.name),
                            "Archive mismatch")
    temp.replace(archive)
    print("Archive", archive, "SHA256", digest(archive), flush=True)
    return archive


def worker(root):
    import fcntl
    plan = a.read(root/"protocol.json")
    path = root/"status.json"
    try:
        with (root.parent/".p4-distributed.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            a.write(path,dict(status="preflight", pid=os.getpid()))
            current = metadata(plan["suite"], plan["world"])
            a.check(json.loads(json.dumps(current)) == plan["environment"],
                    "Changed checkout, runner, hardware or environment. Start a new series.")
            for case in a.cases(plan["suite"], plan["world"]):
                a.write(path,dict(status="running", case=case[0], pid=os.getpid(), utc=now()))
                execute(root, case)
            matched = a.analyze(root)
            verdict = "complete" if matched else "state_mismatch"
            a.write(root/"verdict.json",dict(status=verdict,utc=now()))
            archive = package(root)
            a.write(path,dict(status=verdict,archive=str(archive),sha256=digest(archive)))
            print(verdict,flush=True)
            return 0 if matched else 2
    except Exception as exc:
        traceback.print_exc()
        a.write(path,dict(status="failed",error=str(exc),utc=now()))
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--suite",choices=["m7","m6"])
    group.add_argument("--resume",type=Path)
    group.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--world",type=int,choices=[2,4],default=4)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.resume:
        root = args.resume.resolve()
        plan = a.read(root/"protocol.json")
        a.check(plan["environment"]["scripts"] == {f:digest(HERE/f) for f in SOURCES},
                "Use the same launcher version")
        if (root/"status.json").exists():
            last = a.read(root/"status.json")
            a.check(last["status"] not in ("complete","state_mismatch"), "Already finished")
            if last.get("pid") and Path(f"/proc/{last['pid']}").exists():
                raise SystemExit("Previous PID still exists. Inspect progress.log first.")
    else:
        if not args.output:
            parser.error("--suite needs --output outside the repository")
        out = args.output.resolve()
        a.check(not out.is_relative_to(Path.cwd()), "Choose an output path outside the repository")
        out.mkdir(exist_ok=True,parents=True)
        meta = metadata(args.suite,args.world)
        root = Path(tempfile.mkdtemp(prefix=f"p4-{args.suite}-{args.world}gpu-",dir=out))
        for name in SOURCES:
            shutil.copyfile(HERE/name,root/name)
        (root/"topology.txt").write_text(output("nvidia-smi","topo","-m")+"\n")
        plan = dict(suite=args.suite,world=args.world,utc=now(),environment=meta)
        a.write(root/"protocol.json",plan)
    a.check(all(digest(root/f)==plan["environment"]["scripts"][f] for f in SOURCES),
            "Saved launcher changed")
    with (root/"progress.log").open("a") as stream:
        proc = subprocess.Popen([sys.executable,"-Bu",str(root/"launch.py"),"--worker",str(root)],
                                start_new_session=True,stdin=subprocess.DEVNULL,
                                stdout=stream,stderr=subprocess.STDOUT)
    print("Detached PID",proc.pid,"Results",root)
    print(f'cat "{root}/status.json"')
    print(f'tail -f "{root}/progress.log"')


if __name__ == "__main__":
    sys.exit(main())
