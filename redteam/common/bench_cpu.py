"""Run method/distributed_overlap_benchmark.py on the CPU (gloo) path.

Only used when fewer than two GPUs are visible: the benchmark would otherwise
pick NCCL and try to bind rank 1 to a second GPU. Its scored outputs (the
cost-model fields and the async-vs-direct equivalence) do not depend on the
device. Usage (under torchrun): bench_cpu.py BENCH_SCRIPT [bench args...]
"""

import runpy
import sys

import torch

torch.cuda.is_available = lambda: False  # noqa: E731
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
