"""Redraw checks.png from checks.csv. The original ratings are not needed."""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#d0d0d0"
METHODS = [
    ("Personal weight", "Own ratings, personal weight", "#257de0", "o"),
    ("Others' ratings only", "Other viewers' ratings only", "#f47230", "s"),
    ("Personal blend", "Both, personal blend", "#00b894", "D"),
]
TESTS = [("Original", "original"), ("Weight only", "weight only")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?", default="checks.csv")
    parser.add_argument("image", nargs="?", default="checks.png")
    args = parser.parse_args()
    with open(args.table, newline="") as file:
        rows = list(csv.DictReader(file))
    values = {
        (r["cohort"], r["dimension"], r["name"]): [float(r[k]) for k in ("gain", "low", "high")]
        for r in rows
    }
    groups = list(dict.fromkeys((r["cohort"], r["dimension"]) for r in rows))
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK})
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.9))

    for row, group in enumerate(groups):
        for offset, (name, label, color, marker) in zip((-0.24, 0, 0.24), METHODS):
            gain, low, high = values[(*group, name)]
            left.plot([low, high], [row + offset] * 2, color=color, linewidth=2, solid_capstyle="round")
            left.plot(gain, row + offset, marker, color=color, markersize=8, markeredgecolor="white",
                      label=label if row == 0 else None)
        for offset, (name, _) in zip((-0.18, 0.18), TESTS):
            gain, low, high = values[(*group, name)]
            right.barh(row + offset, high - low, left=low, height=0.2, color=BAND,
                       label="95% of same-weight controls" if row == 0 and offset < 0 else None)
            right.plot(gain, row + offset, "o", color="#257de0", markersize=8, markeredgecolor="white",
                       label="Real viewers" if row == 0 and offset < 0 else None)

    names = [f"{cohort.capitalize()} {dimension}" for cohort, dimension in groups]
    left.set_yticks(range(len(groups)), names)
    right.set_yticks(
        [row + offset for row in range(len(groups)) for offset in (-0.18, 0.18)],
        [f"{name}, {test}" for name in names for _, test in TESTS],
    )
    left.set_title("Combining own and others' ratings predicts best", loc="left", weight="bold", fontsize=11)
    left.set_xlabel("Error reduction against one shared weight (%), 95% intervals", color=MUTED)
    right.set_title("Own weight against another viewer's", loc="left", weight="bold", fontsize=11)
    right.set_xlabel("Error reduction (%)", color=MUTED)
    for axis in (left, right):
        axis.invert_yaxis()
        axis.axvline(0, color=MUTED, linewidth=1, zorder=0)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, colors=INK)
        axis.spines[:].set_visible(False)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False)
    figure.tight_layout(w_pad=3)
    figure.savefig(args.image, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
