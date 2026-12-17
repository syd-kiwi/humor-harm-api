"""Plot humor type by stand-up status using TWISTEDHUMOR counts or a CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

GROUPS = ("Stand-up", "Non-stand-up")
LABELS = ("Regular humor", "Dark humor", "None of these")
COLORS = ("#137C9B", "#814487", "#69788B")
PAPER_COUNTS = ((78, 96, 2), (323, 103, 606))
INK = "#182638"
MUTED = "#49566A"


def load_counts(path):
    """Count the labels used in the paper table, excluding blank stand-up labels."""
    groups = {"yes": 0, "no": 1}
    labels = {label.lower(): index for index, label in enumerate(LABELS)}
    counts = [[0] * len(LABELS) for _ in GROUPS]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        required = {"stand_up", "humor_type"}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError("CSV must include stand_up and humor_type columns.")
        for row in rows:
            group = (row["stand_up"] or "").strip().lower()
            label = (row["humor_type"] or "").strip().lower()
            if not group:
                continue
            if group not in groups or label not in labels:
                raise ValueError(
                    f"Unexpected label on CSV line {rows.line_num}: "
                    f"stand_up={group!r}, humor_type={label!r}."
                )
            counts[groups[group]][labels[label]] += 1
    if not all(map(sum, counts)):
        raise ValueError("CSV must contain at least one video in each stand-up group.")
    return counts


def save_figure(fig, folder, name):
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{extension}", dpi=300, bbox_inches="tight",
                    pad_inches=0.25, facecolor="white")
    plt.close(fig)


def plot_bars(counts, folder):
    fig, ax = plt.subplots(figsize=(8, 4.9), layout="constrained")
    width = 0.23
    for index, (label, color) in enumerate(zip(LABELS, COLORS)):
        offsets = [group + (index - 1) * width for group in range(len(GROUPS))]
        bars = ax.bar(offsets, [row[index] for row in counts], width=width,
                      color=color, label=label, zorder=3)
        ax.bar_label(bars, padding=4, fontsize=10, color=INK,
                     labels=[f"{bar.get_height():,.0f}" for bar in bars])
    ax.set_xticks(range(len(GROUPS)), [
        f"{label}\n(n = {sum(row):,})" for label, row in zip(GROUPS, counts)
    ])
    ax.set_ylim(0, max(map(max, counts)) * 1.17)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.set_ylabel("Number of videos")
    ax.set_title("Humor type by stand-up status", loc="left", pad=18, weight="bold")
    ax.grid(axis="y", color="#DFE5EC", linewidth=0.8)
    ax.tick_params(axis="both", length=0, pad=7, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    save_figure(fig, folder, "humor_type_grouped_bar")


def plot_donuts(counts, folder):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained")
    fig.suptitle("Humor type within each video group", fontsize=16,
                 fontweight="bold", x=0.02, ha="left")
    for ax, group, row in zip(axes, GROUPS, counts):
        total = sum(row)
        wedges, _ = ax.pie(row, colors=COLORS, startangle=90, counterclock=False,
                           wedgeprops={"width": 0.32, "edgecolor": "white", "linewidth": 1.7})
        ax.set_title(group, fontsize=13, weight="bold")
        ax.text(0, 0.08, f"{total:,}", ha="center", va="center", fontsize=21,
                fontweight="bold", color=INK)
        ax.text(0, -0.18, "videos", ha="center", va="center", color=MUTED)
        ax.legend(wedges, [f"{label}  {value / total:.1%}" for label, value in zip(LABELS, row)],
                  loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False,
                  fontsize=10, handlelength=1.1)
    save_figure(fig, folder, "humor_type_donuts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Recalculate counts from a dataset CSV.")
    parser.add_argument("--out-dir", type=Path, default=Path("figures"),
                        help="Output folder. Defaults to figures.")
    args = parser.parse_args()
    try:
        counts = load_counts(args.csv) if args.csv else PAPER_COUNTS
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": INK, "axes.labelcolor": INK,
                         "axes.titlecolor": INK, "pdf.fonttype": 42}):
        plot_bars(counts, args.out_dir)
        plot_donuts(counts, args.out_dir)
    print(f"Saved both figures as PNG and PDF in {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
