#!/usr/bin/env python3
"""Run all 26 publication-grade figure generators (4 main-body + 22 appendix) into paper/figures/.

Usage:
    python numerics/run_all_figures.py                             # Generate all 26 figures
    python numerics/run_all_figures.py --main                      # Generate all 4 main-body figures
    python numerics/run_all_figures.py --only 1 19 20 21 22        # Generate selected appendix figures
    python numerics/run_all_figures.py --main --only 1 21 22       # Generate 4 main-body + selected appendix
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
        "--main",
        action="store_true",
        help="Include the 4 main-body conceptual schematic figures (make_main_fig01..04).",
    )
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        metavar="N",
        help="Optional appendix figure numbers (1..22) to run instead of all 26.",
    )
    args = parser.parse_args()

    targets: list[Path] = []
    if args.main or not args.only:
        targets.extend(sorted(FIGURES_SCRIPTS_DIR.glob("make_main_fig*.py")))
    if args.only:
        targets.extend(FIGURES_SCRIPTS_DIR / f"make_fig{n:02d}.py" for n in args.only)
    elif not args.main:
        targets.extend(sorted(FIGURES_SCRIPTS_DIR.glob("make_fig*.py")))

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
