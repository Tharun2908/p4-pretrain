"""Render the README figure from the eight matched M1 and M3 records."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def throughput(stage, index, model, compiled):
    run = f"M{stage}-{index:03d}"
    record = json.loads((HERE.parent / "runs" / f"{run}.json").read_bytes())
    cfg, metrics = record["config"], record["metrics"]
    world = 1 if stage == 1 else 4
    expected = dict(model=model, compile=compiled, world_size=world, precision="bf16",
                    micro_bs=16, grad_accum=1, block_size=1024, backend="flash",
                    data="synthetic", tokens_per_step=16384 * world)
    if record["run_id"] != run or any(cfg[k] != v for k, v in expected.items()):
        raise ValueError(f"{run} does not match the weak-scaling protocol")
    if metrics["measured_steps"] != 150 or metrics["tokens_per_sec"] <= 0:
        raise ValueError(f"Unexpected timing record in {run}")
    return metrics["tokens_per_sec"]


def render():
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="375" '
           'viewBox="0 0 1000 375" font-family="DejaVu Sans, Arial, sans-serif">',
           '<title>Throughput and weak-scaling efficiency on four NVIDIA B200 GPUs</title>',
           '<rect width="1000" height="375" fill="#f3f6fa" rx="14"/>']

    def label(x, y, value, size=16, color="#19304a", weight=400, align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{value}</text>')

    label(30, 42, "DDP throughput on four B200s", 26, weight=700)
    label(30, 73, "BF16 Flash   /   16 sequences per GPU   /   1,024 tokens per sequence", 16)
    for x, name in [(30,"MODEL"),(174,"EXECUTION"),(410,"1 GPU · TOK/S"),(620,"4 GPUS · TOK/S")]:
        label(x, 119, name, 14, "#48617b", 700, "end" if x >= 410 else "start")
    label(670, 119, "WEAK-SCALING EFFICIENCY", 14, "#48617b", 700)
    for i in range(1, 5):
        model = "gpt-125m" if i <= 2 else "gpt-1.3b"
        compiled = i % 2 == 0
        single, ddp = [throughput(stage, i, model, compiled) for stage in (1, 3)]
        ratio = ddp / (4 * single)
        y = 110 + i * 49
        color = "#006c68" if compiled else "#305da0"
        label(30, y, model.upper(), 18, weight=700)
        label(174, y, "Compiled" if compiled else "Eager", 17, color)
        label(410, y, f"{single:,.0f}", 18, align="end")
        label(620, y, f"{ddp:,.0f}", 19, color, 700, "end")
        for width, fill in [(209, "#dce4ee"), (209 * ratio, color)]:
            svg.append(f'<rect x="670" y="{y-15}" width="{width:.2f}" height="15" rx="3" fill="{fill}"/>')
        label(968, y, f"{ratio:.2%}", 17, color, 700, "end")
    label(30, 352, "Efficiency = aggregate throughput / (4 × matched single-GPU throughput). Bars span 0–100%.",
          15, "#48617b")
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    path = HERE / "scaling.svg"
    if sys.argv[1:] == ["--check"]:
        if path.read_text(encoding="utf-8") != render():
            raise SystemExit("Regenerate the figure with python docs/scaling.py")
        print("PASS matched M1/M3 records and scaling.svg")
    elif not sys.argv[1:]:
        path.write_text(render(), encoding="utf-8", newline="\n")
    else:
        raise SystemExit("Usage: python docs/scaling.py [--check]")
