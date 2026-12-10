"""Launch `lerobot-train` on Windows without symlink privileges.

LeRobot 0.7.0 marks the newest checkpoint with a `checkpoints/last` symlink
(`lerobot.common.train_utils.update_last_checkpoint`). Creating symlinks on Windows
needs Developer Mode or admin rights; without them training crashes at the first
checkpoint save with WinError 1314. This launcher replaces only that function with
one that writes `checkpoints/last.txt` (the step directory name). Training itself is
unchanged. Our scripts address checkpoints by step directory, never via `last`.

Usage: python scripts/lerobot_train_win.py <same arguments as lerobot-train>
"""
from pathlib import Path

from common import disable_power_throttling

# Module level, so DataLoader workers (which re-import this module under 'spawn') are covered too.
disable_power_throttling()

import lerobot.scripts.lerobot_train as lerobot_train  # noqa: E402


def _write_last_marker(checkpoint_dir: Path) -> None:
    (Path(checkpoint_dir).parent / "last.txt").write_text(Path(checkpoint_dir).name, encoding="utf-8")


lerobot_train.update_last_checkpoint = _write_last_marker

if __name__ == "__main__":
    lerobot_train.main()
