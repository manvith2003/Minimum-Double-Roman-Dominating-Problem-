# MDRDP: Approximation Results for Double Roman Domination Problem

**Author:** Manvith M. (2022BCS0066)  
**Institution:** Indian Institute of Information Technology Kottayam  
**Supervisor:** Dr. Chakradhar Padamutham  
**Date:** April 2025

## Project Overview

This project implements and benchmarks approximation algorithms for the Minimum Double Roman Domination Problem (MDRDP) in graphs. The project includes:

- **Theoretical Results:** APX-completeness proof via L-reduction
- **Approximation Algorithms:** 3(1 + ln(Δ+1))-approximation
- **Exact Solvers:** Backtracking and ILP formulations
- **Heuristics:** Local search, simulated annealing, genetic algorithms
- **Comprehensive Benchmarking:** Testing on diverse graph families
- **Visualization Tools:** Performance analysis and result visualization

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone/Download the Project

```bash
git clone <your-repo-url>
cd mdrdp-project
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv

# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Requirements File Contents

Create a file named `requirements.txt` with:

```
networkx>=3.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scipy>=1.10.0
pulp>=2.7.0
```

### Optional (for advanced features):

```bash
# For Gurobi (requires academic license)
pip install gurobipy

# For additional analysis
pip install scikit-learn
pip install plotly
```

## Project Structure

```
mdrdp-project/
│
├── mdrdp_implementation.py      # Core algorithms and solvers
├── mdrdp_dataset_gen.py         # Dataset generation and visualization
├── mdrdp_ilp_solver.py          # ILP and advanced heuristics
├── mdrdp_main_runner.py         # Main benchmark orchestrator
│
├── datasets/                    # Generated graph datasets
│   ├── dataset_info.csv
│   └── *.graphml
│
├── results/                     # Benchmark results
│   ├── benchmark_results_*.json
│   ├── results_table.tex
│   └── analysis_report.txt
│
├── visualizations/              # Generated plots
│   ├── weight_comparison.png
│   ├── time_comparison.png
│   ├── approximation_ratios.png
│   └── ...
│
├── requirements.txt
├── README.md
└── paper/                       # Your LaTeX paper
    └── MDRDP_APX.pdf
```

## Quick Start Guide

### 1. Generate Datasets

```bash
python mdrdp_main_runner.py --generate-datasets --max-nodes 50
```

This creates various graph types:
- Complete graphs (K_n)
- Path graphs (P_n)
- Cycle graphs (C_n)
- Grid graphs
- Random graphs (Erdős-Rényi)
- Scale-free graphs (Barabási-Albert)
- Small-world graphs (Watts-Strogatz)
- Trees, stars, wheels
- Bounded degree graphs
- Planar graphs

### 2. Run Benchmarks

```bash
python mdrdp_main_runner.py --run-benchmark
```

This runs all algorithms on all datasets and generates:
- JSON results file
- LaTeX table for paper
- Detailed analysis report

### 3. Generate Visualizations

```bash
python mdrdp_main_runner.py --visualize
```

Creates plots:
- Weight comparison across algorithms
- Computation time comparison
- Approximation ratios
- Scalability analysis
- Performance heatmaps

### 4. Run Complete Pipeline

```bash
python mdrdp_main_runner.py --full --max-nodes 50
```

This runs everything: dataset generation → benchmarking → visualization

## Algorithm Descriptions

### 1. APPROX-MDRDP-BASIC
- **Description:** Basic approximation from your paper
- **Method:** Compute dominating set D, set f(v) = 3 for v ∈ D
- **Ratio:** 3(1 + ln(Δ+1))
- **Time:** O(|V| log |V|)

### 2. APPROX-MDRDP-OPTIMIZED
- **Description:** Improved version that tries to reduce 3s to 2s
- **Method:** Start with basic, then downgrade labels where possible
- **Ratio:** ≤ 3(1 + ln(Δ+1))
- **Time:** O(|V|²)

### 3. GREEDY-MDRDP
- **Description:** Pure greedy approach
- **Method:** Iteratively fix DRDF violations
- **Time:** O(|V|³)

### 4. EXACT-BACKTRACK
- **Description:** Exact solution via backtracking
- **Limitation:** Only for graphs with n ≤ 15
- **Time:** O(4^n)

### 5. ILP-PULP
- **Description:** Integer Linear Programming formulation
- **Solver:** CBC (open source)
- **Optimal:** Yes (if terminates)
- **Time:** Varies (time limit: 300s)

### 6. LOCAL-SEARCH
- **Description:** Local search with 2-opt moves
- **Method:** Iteratively improve by downgrading labels
- **Time:** O(iterations × |V|²)

### 7. SIMULATED-ANNEALING
- **Description:** Metaheuristic with probabilistic acceptance
- **Parameters:** Initial temp = 50, cooling = 0.95
- **Time:** O(iterations × |V|)

### 8. GENETIC-ALGORITHM
- **Description:** Evolutionary approach
- **Parameters:** Population = 30, Generations = 50
- **Time:** O(population × generations × |V|)

## Usage Examples

### Example 1: Test on a Single Graph

```python
import networkx as nx
from mdrdp_implementation import MDRDPSolver, BenchmarkRunner

# Create a graph
G = nx.karate_club_graph()

# Run benchmark
runner = BenchmarkRunner()
results = runner.run_benchmark(G, "Karate Club")

# Results saved to benchmark_results.json
```

### Example 2: Compare Algorithms

```python
from mdrdp_ilp_solver import ComprehensiveBenchmark

G = nx.grid_2d_graph(5, 5)
G = nx.convert_node_labels_to_integers(G)

benchmark = ComprehensiveBenchmark(G)
results = benchmark.run_all(include_ilp=True, include_heuristics=True)

# Print summary
for name, result in results.items():
    print(f"{name}: weight = {result.weight}")
```

### Example 3: Custom Dataset

```python
from mdrdp_dataset_gen import GraphDatasetGenerator
import networkx as nx

generator = GraphDatasetGenerator("my_datasets")

# Add your own graphs
my_graph = nx.read_edgelist("my_graph.txt")
generator._save_graph(my_graph, "my_custom_graph")
```

## Interpreting Results

### Benchmark Output Files

1. **benchmark_results_TIMESTAMP.json**
   - Raw results for all graphs and algorithms
   - Fields: graph_name, nodes, edges, max_degree, algorithms[]
   - Each algorithm: name, weight, time, valid, approximation_ratio

2. **results_table.tex**
   - LaTeX table for inclusion in paper
   - Columns: Graph, n, Δ, Basic, Optimized, Greedy

3. **analysis_report.txt**
   - Detailed statistical analysis
   - Algorithm comparisons
   - Graph type analysis
   - Key findings

### Visualization Plots

1. **weight_comparison.png**: Bar chart of solution weights
2. **time_comparison.png**: Computation time comparison (log scale)
3. **approximation_ratios.png**: Ratio compared to optimal (small graphs only)
4. **scalability.png**: How algorithms scale with graph size
5. **weight_vs_properties.png**: Scatter plots of weight vs. graph parameters
6. **performance_heatmap.png**: Heatmap of weights across all tests

## Expected Performance

### Small Graphs (n ≤ 15)
- **Exact solvers:** Find optimal solution
- **Approximation:** Usually within 1.2-1.5× optimal
- **Time:** < 1 second for approximation, < 30s for exact

### Medium Graphs (15 < n ≤ 50)
- **Approximation:** Primary method
- **Heuristics:** Often improve on basic approximation
- **Time:** < 1 second for most algorithms

### Large Graphs (n > 50)
- **Approximation only:** ILP and exact solvers become impractical
- **Time:** Seconds to minutes depending on algorithm

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'X'"
**Solution:** Install missing package: `pip install X`

### Issue: PuLP CBC solver not working
**Solution:** PuLP comes with CBC bundled. If issues persist:
```bash
pip install --upgrade pulp
```

### Issue: Out of memory
**Solution:** Reduce max_nodes parameter:
```bash
python mdrdp_main_runner.py --full --max-nodes 30
```

### Issue: Graphs too large for exact solver
**Solution:** This is expected. Exact solver only works for n ≤ 15

### Issue: Visualizations not generating
**Solution:** Check matplotlib backend:
```python
import matplotlib
matplotlib.use('Agg')  # For headless systems
```

## Extending the Project

### Adding a New Algorithm

1. **Create solver class** in `mdrdp_implementation.py`:
```python
def my_new_algorithm(self) -> DRDFSolution:
    start_time = time.time()
    
    # Your algorithm here
    f = {}  # vertex -> label mapping
    
    # ... compute f ...
    
    weight = self.validator.compute_weight(f)
    is_valid = self.validator.validate(self.G, f)
    computation_time = time.time() - start_time
    
    return DRDFSolution(
        function=f,
        weight=weight,
        is_valid=is_valid,
        computation_time=computation_time,
        algorithm_name="MY-NEW-ALGO"
    )
```

2. **Add to benchmark** in `run_benchmark()`:
```python
algorithms.append(("My New Algorithm", solver.my_new_algorithm))
```

### Adding New Graph Types

In `mdrdp_dataset_gen.py`, add to `generate_all_datasets()`:
```python
# Your new graph type
print("N. My Custom Graphs")
for param in [values]:
    G = generate_my_graph(param)
    self._save_graph(G, f"mycustom_{param}")
```

## Performance Optimization Tips

1. **Parallel Processing:** Benchmark multiple graphs in parallel
```python
from multiprocessing import Pool
with Pool(4) as p:
    results = p.map(run_single_benchmark, graph_list)
```

2. **Caching:** Save intermediate results
3. **Time Limits:** Set reasonable timeouts for slow algorithms
4. **Incremental Runs:** Process datasets in batches

## Citation

If you use this code in your research, please cite:

```bibtex
@thesis{manvith2025mdrdp,
  author = {Manvith M.},
  title = {Approximation Results for Double Roman Domination Problem},
  school = {Indian Institute of Information Technology Kottayam},
  year = {2025},
  type = {B.Tech Honors Project}
}
```

## License

[Specify your license here]

## Contact

**Manvith M.**  
Email: [your-email]  
Institution: IIIT Kottayam

**Supervisor: Dr. Chakradhar Padamutham**  
Email: [supervisor-email]

## Acknowledgments

- Dr. Chakradhar Padamutham for supervision
- IIIT Kottayam for facilities and support
- NetworkX and PuLP communities for excellent tools

## Future Work

As mentioned in your paper (Section 4.3), potential extensions include:
- Parameterized complexity analysis (FPT algorithms)
- Tighter approximation bounds
- Practical applications in real networks
- Dynamic and probabilistic variants
- Distributed algorithms for large graphs

---

**Version:** 1.0  
**Last Updated:** April 2025
