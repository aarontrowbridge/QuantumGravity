#!/usr/bin/env python3
"""Run all 20 publication-grade Master Figure generators into paper/figures/.

Usage:
    python numerics/run_all_figures.py                    # Generate all 20 figures
    python numerics/run_all_figures.py --only 1 18 19 20  # Generate selected figures
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

NUMERICS_DIR = Path(__file__).resolve().parent
REPO_ROOT = NUMERICS_DIR.parent
FIGURES_SCRIPTS_DIR = NUMERICS_DIR / "figures"
FIGURES_OUT_DIR = REPO_ROOT / "paper" / "figures"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate publication vector PDFs into paper/figures/."
    )
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        metavar="N",
        help="Optional figure numbers (1..20) to run instead of all 20.",
    )
    args = parser.parse_args()

    if args.only:
        targets = [FIGURES_SCRIPTS_DIR / f"make_fig{n:02d}.py" for n in args.only]
    else:
        targets = sorted(FIGURES_SCRIPTS_DIR.glob("make_fig*.py"))

    missing = [p for p in targets if not p.exists()]
    if missing:
        for m in missing:
            print(f"ERROR: Figure script not found: {m}", file=sys.stderr)
        return 1

    FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    for idx, script in enumerate(targets, 1):
        t0 = time.perf_counter()
        print(f"[{idx}/{len(targets)}] Running {script.name} ...", flush=True)
        res = subprocess.run([sys.executable, str(script)], check=False)
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            print(
                f"FAILED: {script.name} exited with code {res.returncode} ({dt:.1f}s)",
                file=sys.stderr,
            )
            return res.returncode
        print(f"    OK ({dt:.1f}s)", flush=True)

    total = time.perf_counter() - t_start
    print(f"\nCompleted {len(targets)} figure script(s) into {FIGURES_OUT_DIR} in {total:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
