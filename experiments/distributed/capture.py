"""Generate a private copy of the measured trainer. No imports of torch at build time."""
import hashlib
import json
import os
from pathlib import Path


def save(name, value):
    path = Path(os.environ["P4_CASE"]) / name
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def tensor_record(t):
    import torch

    t = t.detach().contiguous()
    h = hashlib.sha256()
    for chunk in t.reshape(-1).split(4_194_304):
        if not torch.isfinite(chunk).all().item():
            raise ValueError("nonfinite tensor")
        h.update(chunk.view(torch.uint8).cpu().numpy().tobytes())
    return {"shape": list(t.shape), "dtype": str(t.dtype), "sha256": h.hexdigest()}


def snapshot(model, opt, mode, rank, steps):
    """Compare on CPU after all ranks exit. No rank can silently skip a field."""
    import torch

    params = dict(model.named_parameters())
    if len(params) != 292 or set(opt.state) != set(params.values()):
        raise ValueError("Unexpected GPT-1.3B parameter or AdamW state coverage")
    records = {}
    for name, p in params.items():
        state = opt.state[p]
        if state["step"].item() != steps + 1:
            raise ValueError(f"{name}: expected {steps+1} updates including step zero")
        for key in ("step", "exp_avg", "exp_avg_sq"):
            value = state[key]
            if key != "step" and value.shape != p.shape:
                raise ValueError(f"{name}: wrong {key} shape")
            records[f"adam/{name}/{key}"] = tensor_record(value)
    if mode == "fp8":
        from m6_precision import BF16InputLinear
        modules = {n: m for n, m in model.named_modules() if isinstance(m, BF16InputLinear)}
        if len(modules) != 96:
            raise ValueError("Expected 96 converted projections")
        for name, mod in modules.items():
            meta = mod.fp8_meta
            if not meta["recipe"].reduce_amax:
                raise ValueError(f"{name}: amax reduction disabled")
            for direction in ("scaling_fwd", "scaling_bwd"):
                state = meta[direction]
                scale, hist = state.scale, state.amax_history
                if tuple(hist.shape) != (16, scale.numel()) or not torch.any(hist > 0).item():
                    raise ValueError(f"{name}/{direction}: missing or inactive history")
                if not torch.all(scale > 0).item():
                    raise ValueError(f"{name}/{direction}: invalid scale")
                for key, value in (("scale", scale), ("amax_history", hist)):
                    records[f"fp8/{name}/{direction}/{key}"] = tensor_record(value)
    save(f"state{rank}.json", {"rank": rank, "mode": mode, "tensors": records})


def layout(ddp, rank, cap):
    stats = ddp._get_ddp_logging_data()
    sizes = [int(x) for x in stats["rebuilt_bucket_sizes"].split(",")]
    if not stats.get("has_rebuilt_buckets") or stats["bucket_cap_bytes"] != cap * 2**20:
        raise ValueError("Incorrect DDP cap or missing rebuild")
    if sum(sizes) != stats["total_parameter_size_bytes"] or sum(sizes) != 497903616:
        raise ValueError("Unexpected gradient payload")
    save(f"layout{rank}.json", {"rank": rank, "cap": cap, "sizes": sizes})


def build(source, kind, cap):
    if hashlib.sha256(source.encode()).hexdigest() != "35eb074ea0318ebc804210e19fb9bb08e19bf281f64f18212a6e50d0322a18f5":
        raise ValueError("Expected measured train.py from 759f9c0")

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("Trainer patch anchor changed: " + old)
        source = source.replace(old, new)

    if kind in ("sweep", "profile"):
        anchor = "ddp_model = model = DDP(\n                model,"
        replace(anchor, anchor + f" bucket_cap_mb={cap},")
    if kind == "profile":
        replace("        loss = train_step(step)\n", '''        if step == 51:
            from torch.profiler import profile, ProfilerActivity, record_function
            dist.barrier()
            sync()
            capture = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            capture.start()
        if 51 <= step <= 55:
            with record_function(f"M7/step_{step}"):
                loss = train_step(step)
        else:
            loss = train_step(step)
''')
        anchor = "            dt = time.perf_counter() - t_last\n"
        replace(anchor, anchor + '''            if step == 55:
                capture.stop()
                capture.export_chrome_trace(os.path.join(os.environ["P4_CASE"], f"rank{rank}.json"))
                dist.barrier()
                sync()
''')
    hook = "    import capture as audit\n"
    if kind == "state":
        hook += "    audit.snapshot(raw_model, opt, args.precision, rank, args.steps)\n"
    if kind in ("sweep", "profile"):
        hook += f"    audit.layout(ddp_model, rank, {cap})\n"
    hook += '''    if master:
        audit.save("result.json", {"config": config, "metrics": out})
'''
    anchor = "    if rec is not None:\n        rec.finish"
    replace(anchor, hook + anchor)
    compile(source, "measured.py", "exec")
    return source
