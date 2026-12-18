"""Run the full analysis and write results/metrics.json and figures/*.png.

Usage:
    python scripts/run_analysis.py
    python scripts/run_analysis.py --repeats 10 --human-accuracy 0.8 0.9 0.95
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustcal.pipeline import DEFAULT_HUMAN_ACCURACIES, run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=5, help="repeats of stratified k-fold CV (default 5)")
    parser.add_argument("--folds", type=int, default=5, help="number of CV folds (default 5)")
    parser.add_argument("--human-accuracy", type=float, nargs="+", default=list(DEFAULT_HUMAN_ACCURACIES),
                        help="assumed accuracy of the human reviewer on deferred cases")
    parser.add_argument("--bins", type=int, default=10, help="number of equal-width bins for ECE")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="smaller ensembles, for a quick check")
    args = parser.parse_args()

    run(
        figures_dir=ROOT / "figures",
        results_dir=ROOT / "results",
        repeats=args.repeats,
        n_splits=args.folds,
        human_accuracies=tuple(args.human_accuracy),
        n_bins=args.bins,
        fast=args.fast,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
