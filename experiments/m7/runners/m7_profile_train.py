"""Reconstruct the archived M7 warm profile markers on the measured trainer."""
from hashlib import sha256
from pathlib import Path
import textwrap

TRAINER = "35eb074ea0318ebc804210e19fb9bb08e19bf281f64f18212a6e50d0322a18f5"


def instrument(source):
    if sha256(source.encode()).hexdigest() != TRAINER:
        raise ValueError("Expected train.py from 759f9c0")

    def mark(start, stop, label):
        nonlocal source
        i = source.index(start, source.index("    def train_step("))
        j = source.index(stop, i + len(start))
        indent = start[:len(start) - len(start.lstrip())]
        header = f'{indent}with record_function("M7/{label}"):\n'
        source = source[:i] + header + textwrap.indent(source[i:j], "    ") + source[j:]

    mark("            with fwd_ctx():", "            loss = loss /", "forward")
    mark("            loss.backward()", "\n\n        if dp_mesh", "backward")
    mark("        if args.grad_clip > 0:", "        opt.step()", "clip")
    mark("        opt.step()", "        opt.zero_grad(", "adamw")
    mark("        opt.zero_grad(", "        return loss_acc", "zero_grad")
    source = source.replace("    def train_step(", """    from torch.profiler import ProfilerActivity, profile, record_function
    if world != 1 or not on_cuda or not args.dry_run or args.steps != 200 or args.log_every != 10:
        raise ValueError("Use the single-GPU M7 capture launcher")

    def train_step(""")
    anchor = "        loss = train_step(step)\n"
    if source.count(anchor) != 1:
        raise ValueError("Unexpected training loop")
    source = source.replace(anchor, '''        if step == 101:
            sync()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as capture:
                with record_function("M7/window"):
                    for measured in range(101, 121):
                        with record_function(f"M7/step_{measured}"):
                            loss = train_step(measured)
                    sync()
            capture.export_chrome_trace(os.environ["M7_TRACE"])
            print("Step 120 loss", loss.item(), flush=True)
            return {}
        loss = train_step(step)
''')
    compile(source, "profile_train.py", "exec")
    return source


if __name__ == "__main__":
    print(instrument(Path("train.py").read_text()), end="")
