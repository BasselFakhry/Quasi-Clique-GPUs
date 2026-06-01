# A Peeling-based Algorithm and Parallel Implementations for Finding Maximum Quasi-Cliques

A GPU-accelerated solver for the Maximum Quasi-Clique problem, with parallel branch-and-bound, peeling, and construction search strategies.

## Repository Structure

```text
├── data/                     # Benchmark graph instances (raw edge list .txt files)
├── ExtraMaterial/            # Additional experimental results omitted from the paper due to space constraints
├── src/                      # Source code
│   ├── *.cu / *.cuh          # CUDA kernels and device code
│   ├── *.cpp / *.hpp         # Host code
│   ├── Makefile
│   └── artifacts/            # Python scripts for generating evaluation results
```
## Requirements

To reproduce the experiments, the following are required:

- NVIDIA GPU with CUDA support (A100 recommended)
- NVIDIA drivers installed on the host machine
- CUDA Toolkit (tested with CUDA 13.0)
- GCC / G++
- GNU Make
- Python 3
- Python packages:
  - pandas
  - matplotlib


## Build

All commands below assume you are in the `src/` directory:

```bash
cd src
make clean && make
```

This produces the executable `mqc`.

## Usage

```bash
./mqc -f <graph_file> -g <gamma_value> -v <version> -i <algorithm>
```

| Flag | Description |
|------|-------------|
| `-f` | Path to the input graph file |
| `-g` | Gamma value (quasi-clique density threshold, e.g. `0.9`) |
| `-v` | Execution variant: `parallel`, `sequential` |
| `-i` | Search mode: `hybrid`, `peeling`, or `construction` |

Example:
```bash
./mqc -f ../data/brock200-1.txt -g 0.9 -v parallel -i hybrid
```
## Reproducing the Paper's Results

All commands are run from the `src/` directory.

### Table 1 – Execution Time (s)

The execution times reported in Table 1 can be reproduced by running the corresponding algorithmic variants on the desired graph instance and density threshold (`γ`).

#### SeqCons (Sequential Construction-Based)

```bash
./mqc -f ../data/<graph_filename> -g <gamma_value> -v sequential -i construction
```

#### ParCons (Parallel Construction-Based)

```bash
./mqc -f ../data/<graph_filename> -g <gamma_value> -v parallel -i construction
```

#### SeqPeel (Sequential Peeling-Based)

```bash
./mqc -f ../data/<graph_filename> -g <gamma_value> -v sequential -i peeling
```

#### ParPeel (Parallel Peeling-Based)

```bash
./mqc -f ../data/<graph_filename> -g <gamma_value> -v parallel -i peeling
```

#### Hybrid Algorithm

The hybrid approach automatically selects between the construction-based and peeling-based algorithms using the heuristic described in the paper.

```bash
./mqc -f ../data/<graph_filename> -g <gamma_value> -v <parallel|sequential> -i hybrid
```

### Table 1 – Number of Search Tree Nodes Explored & Figure 6 – Execution Time Breakdown

To reproduce the search tree node counts reported in Table 1 and the execution time breakdowns shown in Figure 6, first create a file named `graph.txt` containing the graph instances and corresponding density thresholds (`γ`) to evaluate, one per line:

```text
../data/brock200-1.txt 0.9
../data/keller4.txt 0.8
...
```

#### ParCons (Parallel Construction-Based)

Generates the number of search tree nodes explored and the execution time breakdown.

```bash
python3 -u artifact/generate_evaluation.py graph.txt \
    -i ParCons \
    -o_b <breakdown_image_name>.png \
    -o_n <num_nodes_file_name>.csv
```

#### ParPeel (Parallel Peeling-Based)

Generates the number of search tree nodes explored and the execution time breakdown.

```bash
python3 -u artifact/generate_evaluation.py graph.txt \
    -i ParPeel \
    -o_b <breakdown_image_name>.png \
    -o_n <num_nodes_file_name>.csv
```

#### SeqCons (Sequential Construction-Based)

Generates the number of search tree nodes explored.

```bash
python3 -u artifact/generate_evaluation.py graph.txt \
    -i SeqCons \
    -o_n <num_nodes_file_name>.csv
```

#### SeqPeel (Sequential Peeling-Based)

Generates the number of search tree nodes explored.

```bash
python3 -u artifact/generate_evaluation.py graph.txt \
    -i SeqPeel \
    -o_n <num_nodes_file_name>.csv
```
The generated files can be found in:

```text
src/artifacts/Results/
```

Outputs:

- **Breakdown chart (`.png`)**: execution time spent in each algorithmic phase (Figure 6).
- **Search tree statistics (`.csv`)**: number of explored search tree nodes per instance (Table 1).

### Table 2 — Effect of Optimizations

Recompile with the optimization you want to disable, then run with the peeling algorithm:

| Optimization to Disable | Build Command |
|-------------------------|---------------|
| Reduction rules         | `make clean && make DISABLE_RULES=1` |
| Domination              | `make clean && make DISABLE_DOMINATION=1` |
| Optimistic peeling bound| `make clean && make DISABLE_PEELING_BOUND=1` |
| X-aware RR bound        | `make clean && make DISABLE_RIBEIRO_BOUND=1` |

Then run:

```bash
./mqc -f ../data/<graph_filename> -g <gamma_value> -v parallel -i peeling
```



