"""Check distributed probe entry points on CPU without starting process groups."""
from pathlib import Path
import runpy

import pytest


@pytest.mark.parametrize("filename", [
    "ddp_smoke.py",
    "m4_fsdp_smoke.py",
    "m4_parity_probe.py",
    "m4_zero1_smoke.py",
    "m4_zero1_parity.py",
])
def test_distributed_probe_imports(filename):
    path = Path(__file__).parent / "distributed" / filename
    namespace = runpy.run_path(str(path))
    assert callable(namespace["main"])
