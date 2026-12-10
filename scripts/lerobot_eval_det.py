"""Launch `lerobot-eval` with deterministic cuDNN kernels.

lerobot-eval has no determinism option. The smoke test showed that evaluating the
same checkpoint twice with the same env seeds gave slightly different per-episode
rewards: tiny GPU nondeterminism in inference is amplified by the contact physics.
This launcher sets the same switches `lerobot-train --cudnn_deterministic=true` uses,
then runs lerobot-eval unchanged.

Usage: python scripts/lerobot_eval_det.py <same arguments as lerobot-eval>
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required for deterministic cuBLAS

import torch  # noqa: E402

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

import lerobot.scripts.lerobot_eval as lerobot_eval  # noqa: E402

if __name__ == "__main__":
    lerobot_eval.main()
