"""Make the figures, LaTeX tables and number macros of the report from results/.

Every number in the report text is a LaTeX macro written here from a result file, so
the text can't get out of sync with the data. If a result is missing (or was made with
the old curvature step) its macro becomes \\pending{}, which shows up red in the PDF,
and it is listed at the end.

Writes <out>/figures/fig_*.pdf and <out>/generated/{numbers,tab_*}.tex.

    python3 -m scripts.report.report_assets          # writes into report/
"""
import argparse

import matplotlib.pyplot as plt

from landscape.paths import PROJECT_ROOT
from scripts.report.assets import figures, numbers, tables
from scripts.report.assets.context import Assets


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mlp", default="mnist", help="results/<mlp>/ has the MLP results")
    parser.add_argument("--tfm", default="transformer", help="results/<tfm>/ has the transformer results")
    parser.add_argument("--out", default="report", help="report folder (relative to the project root)")
    return parser.parse_args()


def main():
    args = parse_args()
    assets = Assets(PROJECT_ROOT / args.out, mlp=args.mlp, tfm=args.tfm)
    plt.rcParams.update(figures.STYLE)

    figures.trajectory_figure(assets)
    figures.scale_figure(assets)
    figures.budget_figure(assets)

    tables.symmetry_table(assets)
    tables.train_vs_val_table(assets)
    tables.sharpness_table(assets)

    numbers.trajectory_numbers(assets)
    numbers.symmetry_numbers(assets)
    numbers.train_vs_val_numbers(assets)
    numbers.budget_numbers(assets)
    numbers.interpolation_numbers(assets)
    numbers.final_accuracy(assets)
    assets.write_numbers()

    print(f"wrote {len(assets.macros)} macros, tables and figures to {assets.out_dir}/")
    if assets.missing:
        print("pending (red in the PDF):\n  " + "\n  ".join(sorted(set(assets.missing))))


if __name__ == "__main__":
    main()
