#!/usr/bin/env python3

import argparse
import subprocess
import sys
from pathlib import Path
import csv

def run_command(cmd, cwd=None, check=True):
    print(f"[RUN] {' '.join(map(str, cmd))}")
    result = subprocess.run(cmd, cwd=cwd)
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(map(str, cmd))}")
    return result


def parse_graph_list(graph_list_path: Path):
    entries = []

    with graph_list_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid format at line {line_no}: {raw_line.strip()}\n"
                    f"Expected: <graph_path> <gamma>"
                )

            graph_path, gamma = parts
            entries.append((graph_path, gamma))

    if not entries:
        raise ValueError(f"No valid graph entries found in {graph_list_path}")

    return entries


def compile_with_counters(src_dir: Path):
    run_command(["make", "clean"], cwd=src_dir)
    run_command(["make", "USE_COUNTERS=1"], cwd=src_dir)


def run_program_for_graphs(src_dir: Path, program_path: Path, graph_entries, instance: str):
    failed = []

    if instance == "SeqPeel":
        version = "sequential"
        real_instance = "peeling"
    elif instance == "SeqCons":
        version = "sequential"
        real_instance = "construction"
    else:
        version = "parallel"
        real_instance = "construction" if instance == "ParCons" else "peeling"

    for graph_path, gamma in graph_entries:
        print(f"\n[INFO] Processing graph: {graph_path} gamma={gamma}")

        cmd = [
            str(program_path),
            "-f", graph_path,
            "-g", gamma,
            "-v", version,
            "-i", real_instance,
        ]

        result = run_command(cmd, cwd=src_dir, check=False)

        if result.returncode != 0:
            failed.append((graph_path, gamma, result.returncode))

    return failed

def run_breakdown_plot(
    src_dir: Path,
    artifact_dir: Path,
    results_dir: Path,
    instance: str,
    output_name: str | None,
):
    if instance == "construction":
        counters_dir = src_dir / "Counters"
        plot_script = artifact_dir / "breakdown_construction.py"
        default_output = "breakdown_construction.png"
        title = "GPU Kernel Time Breakdown (Construction)"
    else:
        counters_dir = src_dir / "Counters_P"
        plot_script = artifact_dir / "breakdown_peeling.py"
        default_output = "breakdown_peeling.png"
        title = "GPU Kernel Time Breakdown (Peeling)"

    if not counters_dir.is_dir():
        raise FileNotFoundError(f"Expected counters folder not found: {counters_dir}")

    if not plot_script.exists():
        raise FileNotFoundError(f"Plot script not found: {plot_script}")

    output_file = results_dir / (output_name if output_name else default_output)

    cmd = [
        sys.executable,
        str(plot_script),
        str(counters_dir),
        "-o",
        str(output_file),
        "--title",
        title,
    ]

    run_command(cmd, cwd=src_dir)


def run_nodes_summary(
    src_dir: Path,
    artifact_dir: Path,
    results_dir: Path,
    instance: str,
    output_name: str | None,
):
    nodes_sum_script = artifact_dir / "nodes_sum.py"

    if instance == "construction":
        input_folder = src_dir / "NodesPerSM"
        default_output = "ParCons_nodes.csv"
    else:
        input_folder = src_dir / "NodesPerSM_P"
        default_output = "ParPeel_nodes.csv"

    output_file = results_dir / (output_name if output_name else default_output)

    if not nodes_sum_script.exists():
        raise FileNotFoundError(f"nodes_sum.py not found: {nodes_sum_script}")

    if not input_folder.is_dir():
        raise FileNotFoundError(f"NodesPerSM folder not found: {input_folder}")

    cmd = [
        sys.executable,
        str(nodes_sum_script),
        str(input_folder),
        "-o",
        str(output_file),
    ]

    run_command(cmd, cwd=src_dir)

def run_sequential_nodes_summary(src_dir: Path, results_dir: Path, instance: str, output_name: str | None):
    if instance == "SeqPeel":
        input_folder = src_dir / "NodesSeqPeel"
        default_output = "SeqPeel_nodes.csv"
    else:
        input_folder = src_dir / "NodesSeqCons"
        default_output = "SeqCons_nodes.csv"

    if not input_folder.is_dir():
        raise FileNotFoundError(f"Sequential nodes folder not found: {input_folder}")

    output_file = results_dir / (output_name if output_name else default_output)

    with output_file.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["filename", "num_nodes"])

        for csv_path in sorted(input_folder.glob("*.csv")):
            with csv_path.open("r", encoding="utf-8") as f:
                reader = csv.reader(f)

                # skip header: num_nodes
                next(reader, None)

                # read first value row
                row = next(reader, None)

                if row and len(row) > 0:
                    writer.writerow([csv_path.stem, row[0]])

    print(f"[INFO] Sequential nodes summary saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(
        description="Compile, run graph instances, and generate evaluation results."
    )

    parser.add_argument(
        "graph_list",
        type=str,
        help="Path to graph.txt containing: graph_file_path gamma",
    )

    parser.add_argument(
        "-i",
        "--instance",
        type=str,
        required=True,
        choices=["ParPeel", "ParCons", "SeqPeel", "SeqCons"],
        help="Which instance to run.",
    )

    parser.add_argument(
        "-o_b",
        "--output-breakdown",
        type=str,
        default=None,
        help="Output filename for the breakdown plot.",
    )

    parser.add_argument(
        "-o_n",
        "--output-nodes",
        type=str,
        default=None,
        help="Output filename for the nodes summary CSV.",
    )

    args = parser.parse_args()

    artifact_dir = Path(__file__).resolve().parent
    src_dir = artifact_dir.parent
    results_dir = artifact_dir / "Results"
    results_dir.mkdir(exist_ok=True)

    graph_list_path = (src_dir / args.graph_list).resolve()
    program_path = src_dir / "mqc"

    if not graph_list_path.exists():
        raise FileNotFoundError(f"Graph list file not found: {graph_list_path}")

    graph_entries = parse_graph_list(graph_list_path)

    print("[INFO] Compiling with USE_COUNTERS=1")
    compile_with_counters(src_dir)

    if not program_path.exists():
        raise FileNotFoundError(f"Program executable not found: {program_path}")

    print("[INFO] Running program on all graph instances")
    failed = run_program_for_graphs(src_dir, program_path, graph_entries, args.instance)
    if args.instance in ["SeqPeel", "SeqCons"]:
        print("[INFO] Generating sequential nodes summary")
        run_sequential_nodes_summary(
            src_dir,
            results_dir,
            args.instance,
            args.output_nodes,
        )
    else:
        print("[INFO] Generating breakdown plot")
        instance_type = "construction" if args.instance == "ParCons" else "peeling"
        run_breakdown_plot(
            src_dir,
            artifact_dir,
            results_dir,
            instance_type,
            args.output_breakdown,
        )

        print("[INFO] Generating nodes-per-SM summary")
        run_nodes_summary(
            src_dir,
            artifact_dir,
            results_dir,
            instance_type,
            args.output_nodes,
        )

    if failed:
        print("\n[WARNING] Some graphs failed:")
        for graph_path, gamma, code in failed:
            print(f"  - {graph_path} gamma={gamma} exit_code={code}")

    print(f"\n[DONE] Results saved in: {results_dir}")


if __name__ == "__main__":
    main()
