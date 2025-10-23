"""
Main Benchmark Runner for MDRDP Project
Coordinates dataset generation, benchmarking, and analysis
"""

import os
import sys
import argparse
import pandas as pd
from datetime import datetime

# Import your modules (assuming they're in the same directory)
# from mdrdp_implementation import BenchmarkRunner, MDRDPSolver
# from mdrdp_dataset_gen import GraphDatasetGenerator, ResultVisualizer

# ============================================================================
# CONFIGURATION
# ============================================================================

class BenchmarkConfig:
    """Configuration for benchmark runs"""
    
    def __init__(self):
        self.dataset_dir = "datasets"
        self.results_dir = "results"
        self.viz_dir = "visualizations"
        
        # Benchmark parameters
        self.max_nodes_for_exact = 12
        self.exact_solver_timeout = 30.0
        
        # Dataset generation
        self.max_dataset_nodes = 50
        
        # Create directories
        for d in [self.dataset_dir, self.results_dir, self.viz_dir]:
            os.makedirs(d, exist_ok=True)
    
    def get_timestamp(self):
        return datetime.now().strftime("%Y%m%d_%H%M%S")


# ============================================================================
# COMPREHENSIVE BENCHMARK RUNNER
# ============================================================================

def run_full_benchmark(config: BenchmarkConfig):
    """Run complete benchmark pipeline"""
    
    print("="*70)
    print("MDRDP COMPREHENSIVE BENCHMARK")
    print("="*70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset Directory: {config.dataset_dir}")
    print(f"Results Directory: {config.results_dir}")
    print("="*70 + "\n")
    
    # Step 1: Load or generate datasets
    dataset_info_path = os.path.join(config.dataset_dir, "dataset_info.csv")
    
    if os.path.exists(dataset_info_path):
        print("Loading existing datasets...")
        dataset_info = pd.read_csv(dataset_info_path)
        print(f"Found {len(dataset_info)} graphs\n")
    else:
        print("No datasets found. Please generate datasets first.")
        return
    
    # Step 2: Run benchmarks
    print("\n" + "="*70)
    print("RUNNING BENCHMARKS")
    print("="*70 + "\n")
    
    # Import after checking setup
    import networkx as nx
    from mdrdp_implementation import BenchmarkRunner
    
    runner = BenchmarkRunner()
    
    # Process each graph
    for idx, row in dataset_info.iterrows():
        graph_name = row['name']
        filepath = row['filepath']
        
        try:
            # Load graph
            G = nx.read_graphml(filepath)
            G = nx.convert_node_labels_to_integers(G)
            
            # Run benchmark
            print(f"\n[{idx+1}/{len(dataset_info)}] Processing {graph_name}...")
            runner.run_benchmark(G, graph_name)
            
        except Exception as e:
            print(f"ERROR processing {graph_name}: {e}")
            continue
    
    # Step 3: Save results
    timestamp = config.get_timestamp()
    results_file = os.path.join(config.results_dir, f"benchmark_results_{timestamp}.json")
    runner.save_results(results_file)
    
    # Also save as latest
    latest_file = os.path.join(config.results_dir, "benchmark_results_latest.json")
    runner.save_results(latest_file)
    
    print("\n" + "="*70)
    print("BENCHMARK COMPLETE")
    print("="*70)
    print(f"Results saved to: {results_file}")
    print(f"Latest results: {latest_file}")
    
    return latest_file


def generate_visualizations(results_file: str, config: BenchmarkConfig):
    """Generate all visualizations from results"""
    
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70 + "\n")
    
    from mdrdp_dataset_gen import ResultVisualizer
    
    viz = ResultVisualizer(results_file)
    viz.create_all_visualizations()
    viz.generate_summary_report()
    
    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70)


def generate_latex_table(results_file: str, config: BenchmarkConfig):
    """Generate LaTeX table for paper"""
    
    print("\nGenerating LaTeX table...")
    
    import json
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    latex_file = os.path.join(config.results_dir, "results_table.tex")
    
    with open(latex_file, 'w') as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\caption{MDRDP Algorithm Performance Comparison}\n")
        f.write("\\label{tab:mdrdp_results}\n")
        f.write("\\begin{tabular}{|l|r|r|r|r|r|}\n")
        f.write("\\hline\n")
        f.write("Graph & $n$ & $\\Delta$ & Basic & Optimized & Greedy \\\\\n")
        f.write("\\hline\n")
        
        for result in results[:20]:  # Limit to first 20 for paper
            name = result['graph_name'].replace('_', '\\_')
            n = result['nodes']
            delta = result['max_degree']
            
            weights = {}
            for algo in result['algorithms']:
                if 'BASIC' in algo['name']:
                    weights['basic'] = algo['weight']
                elif 'OPTIMIZED' in algo['name']:
                    weights['opt'] = algo['weight']
                elif 'GREEDY' in algo['name']:
                    weights['greedy'] = algo['weight']
            
            f.write(f"{name} & {n} & {delta} & ")
            f.write(f"{weights.get('basic', '-')} & ")
            f.write(f"{weights.get('opt', '-')} & ")
            f.write(f"{weights.get('greedy', '-')} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print(f"LaTeX table saved to: {latex_file}")


def generate_analysis_report(results_file: str, config: BenchmarkConfig):
    """Generate detailed analysis report"""
    
    print("\nGenerating analysis report...")
    
    import json
    import numpy as np
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    report_file = os.path.join(config.results_dir, "analysis_report.txt")
    
    with open(report_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("MDRDP DETAILED ANALYSIS REPORT\n")
        f.write("="*70 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Graphs: {len(results)}\n\n")
        
        # Algorithm comparison
        f.write("\n" + "="*70 + "\n")
        f.write("ALGORITHM COMPARISON\n")
        f.write("="*70 + "\n\n")
        
        algorithms = list(set([a['name'] for r in results for a in r['algorithms']]))
        
        for algo in algorithms:
            f.write(f"\n{algo}\n")
            f.write("-" * len(algo) + "\n")
            
            weights = []
            times = []
            ratios = []
            valid_count = 0
            
            for result in results:
                algo_result = next((a for a in result['algorithms'] if a['name'] == algo), None)
                if algo_result:
                    weights.append(algo_result['weight'])
                    times.append(algo_result['time'] * 1000)  # ms
                    if algo_result['approximation_ratio']:
                        ratios.append(algo_result['approximation_ratio'])
                    if algo_result['valid']:
                        valid_count += 1
            
            f.write(f"  Graphs Solved: {len(weights)}/{len(results)}\n")
            f.write(f"  Valid Solutions: {valid_count}/{len(weights)}\n")
            f.write(f"  Weight Statistics:\n")
            f.write(f"    Mean: {np.mean(weights):.2f}\n")
            f.write(f"    Median: {np.median(weights):.2f}\n")
            f.write(f"    Std Dev: {np.std(weights):.2f}\n")
            f.write(f"    Min: {np.min(weights):.0f}\n")
            f.write(f"    Max: {np.max(weights):.0f}\n")
            
            f.write(f"  Time Statistics (ms):\n")
            f.write(f"    Mean: {np.mean(times):.4f}\n")
            f.write(f"    Median: {np.median(times):.4f}\n")
            f.write(f"    Std Dev: {np.std(times):.4f}\n")
            f.write(f"    Min: {np.min(times):.4f}\n")
            f.write(f"    Max: {np.max(times):.4f}\n")
            
            if ratios:
                f.write(f"  Approximation Ratio Statistics:\n")
                f.write(f"    Mean: {np.mean(ratios):.3f}\n")
                f.write(f"    Median: {np.median(ratios):.3f}\n")
                f.write(f"    Max: {np.max(ratios):.3f}\n")
                f.write(f"    Min: {np.min(ratios):.3f}\n")
        
        # Graph type analysis
        f.write("\n\n" + "="*70 + "\n")
        f.write("ANALYSIS BY GRAPH TYPE\n")
        f.write("="*70 + "\n\n")
        
        graph_types = {}
        for result in results:
            graph_type = result['graph_name'].split('_')[0]
            if graph_type not in graph_types:
                graph_types[graph_type] = []
            graph_types[graph_type].append(result)
        
        for gtype, glist in graph_types.items():
            f.write(f"\n{gtype.upper()} Graphs ({len(glist)} instances)\n")
            f.write("-" * (len(gtype) + 20) + "\n")
            
            avg_nodes = np.mean([g['nodes'] for g in glist])
            avg_edges = np.mean([g['edges'] for g in glist])
            
            f.write(f"  Average Size: {avg_nodes:.1f} nodes, {avg_edges:.1f} edges\n")
            
            # Get best algorithm for this graph type
            algo_performance = {}
            for algo in algorithms:
                weights = []
                for g in glist:
                    algo_result = next((a for a in g['algorithms'] if a['name'] == algo), None)
                    if algo_result:
                        weights.append(algo_result['weight'])
                if weights:
                    algo_performance[algo] = np.mean(weights)
            
            if algo_performance:
                best_algo = min(algo_performance, key=algo_performance.get)
                f.write(f"  Best Algorithm: {best_algo} (avg weight: {algo_performance[best_algo]:.2f})\n")
        
        # Key findings
        f.write("\n\n" + "="*70 + "\n")
        f.write("KEY FINDINGS\n")
        f.write("="*70 + "\n\n")
        
        # Find graphs where optimized beats basic significantly
        improvements = []
        for result in results:
            basic = next((a for a in result['algorithms'] if 'BASIC' in a['name']), None)
            opt = next((a for a in result['algorithms'] if 'OPTIMIZED' in a['name']), None)
            
            if basic and opt:
                improvement = (basic['weight'] - opt['weight']) / basic['weight'] * 100
                if improvement > 5:  # More than 5% improvement
                    improvements.append((result['graph_name'], improvement))
        
        f.write(f"1. Graphs with significant improvement (>5%) using optimized algorithm:\n")
        if improvements:
            for gname, imp in sorted(improvements, key=lambda x: x[1], reverse=True)[:10]:
                f.write(f"   - {gname}: {imp:.1f}% improvement\n")
        else:
            f.write("   None found\n")
        
        f.write(f"\n2. Total graphs tested: {len(results)}\n")
        f.write(f"3. Graphs with exact solution: {len([r for r in results if any(a['name'] == 'EXACT-BACKTRACK' for a in r['algorithms'])])}\n")
    
    print(f"Analysis report saved to: {report_file}")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='MDRDP Benchmark Runner')
    parser.add_argument('--generate-datasets', action='store_true',
                       help='Generate graph datasets')
    parser.add_argument('--run-benchmark', action='store_true',
                       help='Run benchmark on datasets')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualizations')
    parser.add_argument('--full', action='store_true',
                       help='Run complete pipeline (generate + benchmark + visualize)')
    parser.add_argument('--results-file', type=str,
                       help='Specific results file to visualize')
    parser.add_argument('--max-nodes', type=int, default=50,
                       help='Maximum nodes for dataset generation')
    
    args = parser.parse_args()
    
    config = BenchmarkConfig()
    config.max_dataset_nodes = args.max_nodes
    
    # If no arguments, show help
    if not any([args.generate_datasets, args.run_benchmark, args.visualize, args.full]):
        parser.print_help()
        return
    
    # Full pipeline
    if args.full:
        print("Running FULL PIPELINE")
        
        # Step 1: Generate datasets
        print("\n\nSTEP 1: GENERATING DATASETS")
        from mdrdp_dataset_gen import GraphDatasetGenerator
        generator = GraphDatasetGenerator(config.dataset_dir)
        generator.generate_all_datasets(max_nodes=config.max_dataset_nodes)
        
        # Step 2: Run benchmark
        print("\n\nSTEP 2: RUNNING BENCHMARKS")
        results_file = run_full_benchmark(config)
        
        # Step 3: Visualize
        print("\n\nSTEP 3: GENERATING VISUALIZATIONS")
        generate_visualizations(results_file, config)
        
        # Step 4: Generate reports
        print("\n\nSTEP 4: GENERATING REPORTS")
        generate_latex_table(results_file, config)
        generate_analysis_report(results_file, config)
        
        print("\n\n" + "="*70)
        print("FULL PIPELINE COMPLETE!")
        print("="*70)
        print(f"\nResults in: {config.results_dir}")
        print(f"Visualizations in: {config.viz_dir}")
        
        return
    
    # Individual steps
    if args.generate_datasets:
        from mdrdp_dataset_gen import GraphDatasetGenerator
        generator = GraphDatasetGenerator(config.dataset_dir)
        generator.generate_all_datasets(max_nodes=config.max_dataset_nodes)
    
    if args.run_benchmark:
        results_file = run_full_benchmark(config)
        generate_latex_table(results_file, config)
        generate_analysis_report(results_file, config)
    
    if args.visualize:
        results_file = args.results_file or os.path.join(config.results_dir, "benchmark_results_latest.json")
        if not os.path.exists(results_file):
            print(f"ERROR: Results file not found: {results_file}")
            return
        generate_visualizations(results_file, config)


if __name__ == "__main__":
    main()