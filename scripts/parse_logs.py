"""Parse a lerobot-train log into a per-log-step CSV (T2.8).

LeRobot 0.7.0 logs one line every `log_freq` steps (MetricsTracker.__str__):
    step:1K smpl:8K ep:64 epch:0.59 loss:0.512 grdn:3.1 lr:1.0e-05 data_s:0.003 ...
`step`, `smpl` and `ep` are rounded with K/M suffixes, so the exact step is
reconstructed as (line number) * log_freq; the rounded value is kept as `step_str`
and cross-checked. Policy sub-losses (e.g. l1_loss, kld_loss) appear as extra
`name:value` tokens and are kept as extra columns.

Usage: python scripts/parse_logs.py <train.log> <out.csv> --log-freq 100 --steps 20000
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

LINE_RE = re.compile(r"\bstep:(\S+) smpl:\S+ ep:\S+ epch:(\S+)(.*)$")
TOKEN_RE = re.compile(r"(\S+?):(\S+)")
RENAME = {"grdn": "grad_norm", "data_s": "data_s", "prep_s": "prep_s", "updt_s": "update_s",
          "step_s": "step_s", "smp/s": "samples_per_s", "mem_gb": "gpu_mem_gb", "scale": "grad_scale"}
BASE_COLS = ["step", "step_str", "epoch", "loss", "l1_loss", "kld_loss", "grad_norm", "lr",
             "data_s", "prep_s", "update_s", "step_s", "samples_per_s", "gpu_mem_gb"]
SUFFIX = {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def _rounded(s: str) -> float | None:
    m = re.fullmatch(r"(-?[\d.]+)([KMB]?)", s)
    return float(m.group(1)) * SUFFIX[m.group(2)] if m else None


def parse(log_path: Path, log_freq: int, start_step: int = 0) -> list[dict]:
    rows = []
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE_RE.search(line.strip())
            if not m:
                continue
            step = start_step + (len(rows) + 1) * log_freq
            row = {"step": step, "step_str": m.group(1), "epoch": _num(m.group(2))}
            for k, v in TOKEN_RE.findall(m.group(3)):
                row[RENAME.get(k, k)] = _num(v)
            rows.append(row)
    return rows


def validate(rows: list[dict], log_freq: int, steps: int | None, start_step: int = 0) -> list[str]:
    problems = []
    if steps is not None:
        expected = (steps - start_step) // log_freq
        if abs(len(rows) - expected) > 1:
            problems.append(f"parsed {len(rows)} log lines, expected {expected} (steps/log_freq)")
    for r in rows:
        approx = _rounded(r["step_str"])
        # step_str is rounded to 0 decimals after the K/M suffix, e.g. 1500 -> "2K"
        unit = 1e3 if r["step"] >= 1e3 else 1
        if approx is not None and abs(approx - r["step"]) > unit / 2 + 1e-9:
            problems.append(f"step {r['step']} disagrees with logged '{r['step_str']}'")
            break
        loss = r.get("loss")
        if loss is None or math.isnan(loss) or math.isinf(loss):
            problems.append(f"bad loss at step {r['step']}: {loss}")
            break
    return problems


def write_csv(rows: list[dict], out: Path) -> None:
    extra = sorted({k for r in rows for k in r} - set(BASE_COLS))
    cols = BASE_COLS + extra
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("out")
    ap.add_argument("--log-freq", type=int, required=True)
    ap.add_argument("--steps", type=int, help="last training step")
    ap.add_argument("--start-step", type=int, default=0, help="step the log starts after (resumed training)")
    a = ap.parse_args()
    rows = parse(Path(a.log), a.log_freq, a.start_step)
    write_csv(rows, Path(a.out))
    problems = validate(rows, a.log_freq, a.steps, a.start_step)
    print(f"parsed {len(rows)} rows -> {a.out}")
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
