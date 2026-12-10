"""Launch `lerobot-eval` with deterministic cuDNN kernels.

lerobot-eval has no determinism option. The smoke test showed that evaluating the
same checkpoint twice with the same env seeds gave slightly different per-episode
rewards: tiny GPU nondeterminism in inference is amplified by the contact physics.
This launcher sets the same switches `lerobot-train --cudnn_deterministic=true` uses,
then runs lerobot-eval unchanged.

On the CPU (where evaluation runs) results are bit-reproducible only for a fixed
thread count, so --num-threads is required and is set before torch starts.

Usage: python scripts/lerobot_eval_det.py --num-threads N <same arguments as lerobot-eval>
"""
import os
import sys

from common import disable_power_throttling

disable_power_throttling()   # Windows throttles windowless background processes (see common.py)

if len(sys.argv) < 3 or sys.argv[1] != "--num-threads":
    sys.exit("usage: lerobot_eval_det.py --num-threads N <lerobot-eval arguments>")
_threads = int(sys.argv[2])
del sys.argv[1:3]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(_threads)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required for deterministic cuBLAS

import torch  # noqa: E402

torch.set_num_threads(_threads)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

import lerobot.scripts.lerobot_eval as lerobot_eval  # noqa: E402

if __name__ == "__main__":
    lerobot_eval.main()
