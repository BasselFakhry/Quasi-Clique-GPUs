#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


COMPONENTS = [
    "ENQUEUE",
    "DEQUEUE",
    "BOUND",
    "EXTEND_CLIQUE",
    "GET_CANDIDATES",
    "PREPARE_LEFT_CHILD",
    "PREPARE_RIGHT_CHILD",
    "PUSH_TO_STACK",
    "POP_FROM_STACK",
    "TERMINATE",
]

CLUSTERS = {
    "Bounding Function": [
        "BOUND",
    ],
    "Clique Expansion": [
        "EXTEND_CLIQUE",
        "GET_CANDIDATES",
    ],
    "Branching": [
        "PREPARE_LEFT_CHILD",
        "PREPARE_RIGHT_CHILD",
    ],
    "Work Distribution": [
        "ENQUEUE",
        "DEQUEUE",
        "PUSH_TO_STACK",
        "POP_FROM_STACK",
        "TERMINATE",
    ],
}

LEGEND = {
    "ENQUEUE": "Add to worklist",
    "DEQUEUE": "Remove from worklist",
    "BOUND": "Find bound",
    "EXTEND_CLIQUE": "Extend clique",
    "GET_CANDIDATES": "Get candidates",
    "PREPARE_LEFT_CHILD": "Prepare left child",
    "PREPARE_RIGHT_CHILD": "Prepare right child",
    "PUSH_TO_STACK": "Push to stack",
    "POP_FROM_STACK": "Pop from stack",
    "TERMINATE": "Terminate",
}

COMPONENT_COLORS = {
    # Bounding
    "BOUND": "#54A24B",

    # Clique Expansion
    "EXTEND_CLIQUE": "#E45756",
    "GET_CANDIDATES": "#F28E8C",

    # Branching
    "PREPARE_LEFT_CHILD": "#4C78A8",
    "PREPARE_RIGHT_CHILD": "#72A6D9",

    # Work Distribution
    "ENQUEUE": "#B279A2",
    "DEQUEUE": "#D4A6C8",
    "PUSH_TO_STACK": "#9D755D",
    "POP_FROM_STACK": "#C7A27C",
    "TERMINATE": "#BAB0AC",
}

PLOT_ORDER = [comp for cluster in CLUSTERS.values() for comp in cluster]

assert set(PLOT_ORDER) == set(COMPONENTS), "Mismatch between COMPONENTS and CLUSTERS"
assert set(COMPONENT_COLORS.keys()) == set(COMPONENTS), "Missing colors for some components"
assert set(LEGEND.keys()) == set(COMPONENTS), "Missing legend entries for some components"


def make_grouped_legend_handles():
    handles = []

    for cluster_name, comps in CLUSTERS.items():
        handles.append(Line2D([], [], linestyle="none", label=cluster_name))

        for comp in comps:
            handles.append(
                Patch(
                    facecolor=COMPONENT_COLORS[comp],
                    edgecolor="black",
                    label=f"  {LEGEND.get(comp, comp)}",
                )
            )

    return handles


def read_graph_breakdown(csv_path: Path):
    df = pd.read_csv(csv_path)

    missing = [col for col in COMPONENTS if col not in df.columns]
    if missing:
        raise ValueError(f"File '{csv_path}' is missing required columns: {missing}")

    component_sums = df[COMPONENTS].sum(axis=0)
    total_cycles = component_sums.sum()

    if total_cycles == 0:
        raise ValueError(f"File '{csv_path}' has total cycles = 0.")

    percentages = (component_sums / total_cycles) * 100.0
    return percentages, total_cycles



def collect_all_graphs(folder: Path) -> pd.DataFrame:
    csv_files = list(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in folder: {folder}")

    graph_data = []

    for csv_file in csv_files:
        percentages, total_cycles = read_graph_breakdown(csv_file)
        graph_data.append((csv_file.stem, percentages, total_cycles))

    graph_data.sort(key=lambda x: x[2])  # sort by total_cycles, increasing

    rows = [item[1] for item in graph_data]
    names = [item[0] for item in graph_data]

    return pd.DataFrame(rows, index=names)


def plot_breakdown(data: pd.DataFrame, output_path: Path, title: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(max(10, len(data) * 0.8), 6))

    bottom = pd.Series([0.0] * len(data), index=data.index)

    for component in reversed(PLOT_ORDER):
        ax.bar(
            data.index,
            data[component],
            bottom=bottom,
            color=COMPONENT_COLORS[component],
            edgecolor="black",
            linewidth=0.4,
        )
        bottom += data[component]

    ax.set_ylabel("Percentage of total execution time (%)")
    ax.set_xlabel("Graph instance")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 10))
    ax.grid(axis="y", linestyle=":", linewidth=0.8)
    ax.set_axisbelow(True)

    if title:
        ax.set_title(title)

    legend_handles = make_grouped_legend_handles()
    legend = ax.legend(
        handles=legend_handles,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0,
        frameon=True,
        handlelength=1.4,
        handletextpad=0.6,
        labelspacing=0.5,
    )

    for text, handle in zip(legend.get_texts(), legend.legend_handles):
        if isinstance(handle, Line2D):
            text.set_weight("bold")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Generate stacked bar plot of GPU kernel time breakdown from CSV files."
    )
    parser.add_argument(
        "folder",
        type=str,
        help="Path to folder containing CSV files, one per graph instance.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="gpu_kernel_breakdown.png",
        help="Output plot filename.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="GPU Kernel Time Breakdown",
        help="Plot title.",
    )

    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists() or not folder.is_dir():
        raise NotADirectoryError(f"Invalid folder path: {folder}")

    data = collect_all_graphs(folder)
    plot_breakdown(data, Path(args.output), args.title)

    print(f"Saved plot to: {args.output}")


if __name__ == "__main__":
    main()
