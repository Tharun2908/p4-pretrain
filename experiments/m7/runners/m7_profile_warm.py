"""Collect the seven M7 single-B200 profiles from a clean measured checkout."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from m7_profile_train import instrument

CASES = [("125m", "flash", b) for b in (16, 32, 64, 128)] + [
    ("125m", "cudnn", 128), ("1.3b", "flash", 16), ("1.3b", "cudnn", 16)
]


def filename(size, backend, batch):
    tag = "compiled" if (size, backend) == ("125m", "flash") else backend
    return f"m7-{size}-{tag}-b{batch}-warm.json"


def verify(path):
    events = json.loads(path.read_bytes())["traceEvents"]
    labels = [e["name"] for e in events if e.get("cat") == "user_annotation"]
    required = {"M7/window": 1, **{f"M7/step_{i}": 1 for i in range(101, 121)}}
    required.update({f"M7/{k}": 20 for k in ("forward","backward","clip","adamw","zero_grad")})
    for key, count in required.items():
        if labels.count(key) != count:
            raise ValueError(f"{path}: unexpected {key} count")
    if not any(e.get("cat") == "kernel" for e in events):
        raise ValueError("Missing GPU activity")


def main():
    root = Path(os.environ["M7_ROOT"]).resolve()
    if root.is_relative_to(Path.cwd()):
        raise SystemExit("Use an external M7_ROOT")
    if subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip() != "759f9c05e6e10741ef3fb5fabd0653e333f91512" or subprocess.check_output(["git","status","--porcelain"]):
        raise SystemExit("Expected a clean checkout of 759f9c0")
    root.mkdir(exist_ok=True, parents=True)
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["PYTHONPATH"] = str(Path.cwd()) + os.pathsep + env.get("PYTHONPATH", "")
    cache = Path(env.get("M7_CACHE", root / "cache")).resolve()
    run = Path(tempfile.mkdtemp(prefix="warm-", dir=root))
    trainer = run / "profile_train.py"
    trainer.write_text(instrument(Path("train.py").read_text()))
    print("Capture logs", run, flush=True)
    for size, backend, batch in CASES:
        name = filename(size, backend, batch)
        target = root / name
        if target.exists():
            verify(target)
            print("Keeping existing trace", name, flush=True)
            continue
        env["M7_TRACE"] = str(run / name)
        env["TORCHINDUCTOR_CACHE_DIR"] = str(cache / backend)
        cmd = [sys.executable, "-Bu", str(trainer), "--model", "gpt-"+size,
               "--device", "cuda", "--precision", "bf16", "--compile", "--backend", backend,
               "--micro-bs", str(batch), "--grad-accum", "1", "--steps", "200",
               "--bench-warmup", "50", "--log-every", "10", "--seed", "1337", "--dry-run"]
        print("Profiling", name, flush=True)
        with (run / (name+".log")).open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        verify(run / name)
        os.link(run / name, target)


if __name__ == "__main__":
    main()
