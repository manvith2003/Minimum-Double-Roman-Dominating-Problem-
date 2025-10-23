"""
Paper Results Generator for MDRDP Project
Generates tables, figures, and statistics for academic paper
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import os

# ============================================================================
# LATEX TABLE GENERATORS
# ============================================================================

class LaTeXTableGenerator:
    """Generate publication-ready LaTeX tables"""
    
    def __init__(self, results_file: str):
        with open(results_file, 'r') as f:
            self.results = json.load(f)
    
    def generate_main_results_table(self, output_file: str = "table_main_results.tex",
                                   max_rows: int = 20):
        """
        Generate main results comparison table
        Table 1: Algorithm Performance on Representative Graphs
        """
        
        with open(output_file, 'w') as f:
            f.write("% Main Results Table\n")
            f.write("% Compile with: pdflatex your_paper.tex\n\n")
            
            f.write("\\begin{table*}[t]\n")
            f.write("\\centering\n")
            f.write("\\caption{Performance Comparison of MDRDP Algorithms on Representative Graph Instances}\n")
            f.write("\\label{tab:main_results}\n")
            f.write("\\begin{tabular}{|l|r|r|r|r|r|r|r|}\n")
            f.write("\\hline\n")
            f.write("\\textbf{Graph} & \\textbf{$n$} & \\textbf{$m$} & \\textbf{$\\Delta$} & ")
            f.write("\\textbf{Basic} & \\textbf{Optimized} & \\textbf{Greedy} & \\textbf{Exact} \\\\\n")
            f.write("\\hline\n")
            
            # Select diverse representative graphs
            selected_results = self._select_representative_graphs(max_rows)
            
            for result in selected_results:
                name = self._format_graph_name(result['graph_name'])
                n = result['nodes']
                m = result['edges']
                delta = result['max_degree']
                
                # Get algorithm weights
                weights = self._extract_weights(result)
                
                f.write(f"{name} & {n} & {m} & {delta} & ")
                f.write(f"{weights.get('basic', '--')} & ")
                f.write(f"{weights.get('optimized', '--')} & ")
                f.write(f"{weights.get('greedy', '--')} & ")
                f.write(f"{weights.get('exact', '--')} \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table*}\n")
        
        print(f"Generated: {output_file}")
    
    def generate_approximation_ratio_table(self, output_file: str = "table_approx_ratios.tex"):
        """
        Generate table showing approximation ratios
        Table 2: Approximation Ratios Compared to Optimal
        """
        
        # Filter results with exact solutions
        results_with_exact = [r for r in self.results 
                             if any(a.get('approximation_ratio') is not None 
                                   for a in r['algorithms'])]
        
        if not results_with_exact:
            print("No exact solutions available for approximation ratio table")
            return
        
        with open(output_file, 'w') as f:
            f.write("% Approximation Ratio Table\n\n")
            
            f.write("\\begin{table}[h]\n")
            f.write("\\centering\n")
            f.write("\\caption{Approximation Ratios Achieved on Small Graphs}\n")
            f.write("\\label{tab:approx_ratios}\n")
            f.write("\\begin{tabular}{|l|r|r|r|r|}\n")
            f.write("\\hline\n")
            f.write("\\textbf{Graph} & \\textbf{$\\gamma_{dR}$} & ")
            f.write("\\textbf{Basic} & \\textbf{Optimized} & \\textbf{Greedy} \\\\\n")
            f.write("\\hline\n")
            
            for result in results_with_exact[:15]:  # Limit to 15 rows
                name = self._format_graph_name(result['graph_name'])
                
                # Get exact value
                exact = next((a['weight'] for a in result['algorithms'] 
                            if 'EXACT' in a['name']), None)
                
                if exact:
                    ratios = self._extract_ratios(result)
                    
                    f.write(f"{name} & {exact} & ")
                    f.write(f"{ratios.get('basic', '--')} & ")
                    f.write(f"{ratios.get('optimized', '--')} & ")
                    f.write(f"{ratios.get('greedy', '--')} \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        print(f"Generated: {output_file}")
    
    def generate_time_comparison_table(self, output_file: str = "table_time_comparison.tex"):
        """
        Generate computation time comparison table
        Table 3: Computation Time Analysis
        """
        
        with open(output_file, 'w') as f:
            f.write("% Computation Time Table\n\n")
            
            f.write("\\begin{table}[h]\n")
            f.write("\\centering\n")
            f.write("\\caption{Average Computation Time by Graph Size (milliseconds)}\n")
            f.write("\\label{tab:time_comparison}\n")
            f.write("\\begin{tabular}{|l|r|r|r|r|}\n")
            f.write("\\hline\n")
            f.write("\\textbf{Size Range} & \\textbf{Graphs} & ")
            f.write("\\textbf{Basic} & \\textbf{Optimized} & \\textbf{Greedy} \\\\\n")
            f.write("\\hline\n")
            
            # Group by size
            size_ranges = [
                (1, 10, "1-10"),
                (11, 20, "11-20"),
                (21, 30, "21-30"),
                (31, 50, "31-50")
            ]
            
            for min_size, max_size, label in size_ranges:
                subset = [r for r in self.results 
                         if min_size <= r['nodes'] <= max_size]
                
                if subset:
                    avg_times = self._compute_average_times(subset)
                    
                    f.write(f"{label} & {len(subset)} & ")
                    f.write(f"{avg_times.get('basic', '--'):.2f} & ")
                    f.write(f"{avg_times.get('optimized', '--'):.2f} & ")
                    f.write(f"{avg_times.get('greedy', '--'):.2f} \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        print(f"Generated: {output_file}")
    
    def generate_graph_family_analysis_table(self, output_file: str = "table_graph_families.tex"):
        """
        Generate analysis by graph family
        Table 4: Performance by Graph Family
        """
        
        # Group by graph type
        families = {}
        for result in self.results:
            family = result['graph_name'].split('_')[0]
            if family not in families:
                families[family] = []
            families[family].append(result)
        
        with open(output_file, 'w') as f:
            f.write("% Graph Family Analysis Table\n\n")
            
            f.write("\\begin{table}[h]\n")
            f.write("\\centering\n")
            f.write("\\caption{Average Performance by Graph Family}\n")
            f.write("\\label{tab:graph_families}\n")
            f.write("\\begin{tabular}{|l|r|r|r|r|}\n")
            f.write("\\hline\n")
            f.write("\\textbf{Family} & \\textbf{Count} & ")
            f.write("\\textbf{Avg $n$} & \\textbf{Avg Weight} & \\textbf{Best Algo} \\\\\n")
            f.write("\\hline\n")
            
            for family, graphs in sorted(families.items()):
                avg_n = np.mean([g['nodes'] for g in graphs])
                
                # Find best algorithm for this family
                algo_weights = {}
                for algo_name in ['basic', 'optimized', 'greedy']:
                    weights = []
                    for g in graphs:
                        w = self._extract_weights(g).get(algo_name)
                        if w != '--':
                            weights.append(w)
                    if weights:
                        algo_weights[algo_name] = np.mean(weights)
                
                best_algo = min(algo_weights, key=algo_weights.get) if algo_weights else '--'
                avg_weight = algo_weights.get(best_algo, 0)
                
                family_display = family.capitalize()
                f.write(f"{family_display} & {len(graphs)} & {avg_n:.1f} & ")
                f.write(f"{avg_weight:.1f} & {best_algo.capitalize()} \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        print(f"Generated: {output_file}")
    
    def _select_representative_graphs(self, max_rows: int) -> List[Dict]:
        """Select diverse representative graphs"""
        # Try to get one from each family
        families = {}
        for result in self.results:
            family = result['graph_name'].split('_')[0]
            if family not in families:
                families[family] = []
            families[family].append(result)
        
        selected = []
        for family, graphs in families.items():
            if graphs:
                # Pick medium-sized graph from family
                sorted_graphs = sorted(graphs, key=lambda x: x['nodes'])
                mid_idx = len(sorted_graphs) // 2
                selected.append(sorted_graphs[mid_idx])
        
        return selected[:max_rows]
    
    def _format_graph_name(self, name: str) -> str:
        """Format graph name for LaTeX"""
        # Replace underscores and format nicely
        name = name.replace('_', ' ')
        parts = name.split()
        
        if len(parts) >= 2:
            family = parts[0].capitalize()
            params = ' '.join(parts[1:])
            return f"{family} {params}"
        return name.capitalize()
    
    def _extract_weights(self, result: Dict) -> Dict[str, str]:
        """Extract algorithm weights from result"""
        weights = {}
        
        for algo in result['algorithms']:
            name = algo['name'].lower()
            if 'basic' in name:
                weights['basic'] = algo['weight']
            elif 'optimized' in name:
                weights['optimized'] = algo['weight']
            elif 'greedy' in name:
                weights['greedy'] = algo['weight']
            elif 'exact' in name:
                weights['exact'] = algo['weight']
        
        return weights
    
    def _extract_ratios(self, result: Dict) -> Dict[str, str]:
        """Extract approximation ratios"""
        ratios = {}
        
        for algo in result['algorithms']:
            name = algo['name'].lower()
            ratio = algo.get('approximation_ratio')
            
            if ratio is not None:
                if 'basic' in name:
                    ratios['basic'] = f"{ratio:.2f}"
                elif 'optimized' in name:
                    ratios['optimized'] = f"{ratio:.2f}"
                elif 'greedy' in name:
                    ratios['greedy'] = f"{ratio:.2f}"
        
        return ratios
    
    def _compute_average_times(self, subset: List[Dict]) -> Dict[str, float]:
        """Compute average times for subset"""
        times = {'basic': [], 'optimized': [], 'greedy': []}
        
        for result in subset:
            for algo in result['algorithms']:
                name = algo['name'].lower()
                time_ms = algo['time'] * 1000
                
                if 'basic' in name:
                    times['basic'].append(time_ms)
                elif 'optimized' in name:
                    times['optimized'].append(time_ms)
                elif 'greedy' in name:
                    times['greedy'].append(time_ms)
        
        return {k: np.mean(v) if v else 0 for k, v in times.items()}


# ============================================================================
# STATISTICAL ANALYSIS
# ============================================================================

class StatisticalAnalyzer:
    """Generate statistical analysis for paper"""
    
    def __init__(self, results_file: str):
        with open(results_file, 'r') as f:
            self.results = json.load(f)
    
    def generate_full_analysis(self, output_file: str = "statistical_analysis.txt"):
        """Generate comprehensive statistical analysis"""
        
        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("MDRDP STATISTICAL ANALYSIS FOR PAPER\n")
            f.write("="*70 + "\n\n")
            
            # Overall statistics
            f.write("1. DATASET OVERVIEW\n")
            f.write("-" * 70 + "\n")
            f.write(f"Total graphs tested: {len(self.results)}\n")
            f.write(f"Graph size range: {self._get_size_range()}\n")
            f.write(f"Degree range: {self._get_degree_range()}\n\n")
            
            # Algorithm comparison
            f.write("2. ALGORITHM PERFORMANCE SUMMARY\n")
            f.write("-" * 70 + "\n")
            self._write_algorithm_stats(f)
            
            # Approximation ratios
            f.write("\n3. APPROXIMATION RATIO ANALYSIS\n")
            f.write("-" * 70 + "\n")
            self._write_approximation_analysis(f)
            
            # Time complexity
            f.write("\n4. EMPIRICAL TIME COMPLEXITY\n")
            f.write("-" * 70 + "\n")
            self._write_time_complexity_analysis(f)
            
            # Graph family analysis
            f.write("\n5. PERFORMANCE BY GRAPH FAMILY\n")
            f.write("-" * 70 + "\n")
            self._write_family_analysis(f)
            
            # Key findings
            f.write("\n6. KEY FINDINGS FOR PAPER\n")
            f.write("-" * 70 + "\n")
            self._write_key_findings(f)
        
        print(f"Generated: {output_file}")
    
    def _get_size_range(self) -> str:
        sizes = [r['nodes'] for r in self.results]
        return f"{min(sizes)} to {max(sizes)} nodes"
    
    def _get_degree_range(self) -> str:
        degrees = [r['max_degree'] for r in self.results]
        return f"{min(degrees)} to {max(degrees)}"
    
    def _write_algorithm_stats(self, f):
        algorithms = ['basic', 'optimized', 'greedy']
        
        for algo in algorithms:
            weights = []
            times = []
            
            for result in self.results:
                for a in result['algorithms']:
                    if algo in a['name'].lower():
                        weights.append(a['weight'])
                        times.append(a['time'] * 1000)
            
            if weights:
                f.write(f"\n{algo.upper()}:\n")
                f.write(f"  Weight: μ={np.mean(weights):.2f}, ")
                f.write(f"σ={np.std(weights):.2f}, ")
                f.write(f"median={np.median(weights):.2f}\n")
                f.write(f"  Time (ms): μ={np.mean(times):.4f}, ")
                f.write(f"σ={np.std(times):.4f}, ")
                f.write(f"median={np.median(times):.4f}\n")
    
    def _write_approximation_analysis(self, f):
        ratios = {'basic': [], 'optimized': [], 'greedy': []}
        
        for result in self.results:
            for algo in result['algorithms']:
                name = algo['name'].lower()
                ratio = algo.get('approximation_ratio')
                
                if ratio is not None:
                    if 'basic' in name:
                        ratios['basic'].append(ratio)
                    elif 'optimized' in name:
                        ratios['optimized'].append(ratio)
                    elif 'greedy' in name:
                        ratios['greedy'].append(ratio)
        
        if any(ratios.values()):
            for algo, vals in ratios.items():
                if vals:
                    f.write(f"\n{algo.upper()} approximation ratios:\n")
                    f.write(f"  Mean: {np.mean(vals):.3f}\n")
                    f.write(f"  Max: {np.max(vals):.3f}\n")
                    f.write(f"  Min: {np.min(vals):.3f}\n")
                    f.write(f"  Std: {np.std(vals):.3f}\n")
        else:
            f.write("\nNo exact solutions available for ratio computation.\n")
    
    def _write_time_complexity_analysis(self, f):
        # Group by size and compute average times
        size_bins = [(1, 10), (11, 20), (21, 30), (31, 50)]
        
        f.write("\nAverage time by graph size:\n")
        for min_size, max_size in size_bins:
            subset = [r for r in self.results 
                     if min_size <= r['nodes'] <= max_size]
            
            if subset:
                basic_times = []
                for r in subset:
                    for a in r['algorithms']:
                        if 'basic' in a['name'].lower():
                            basic_times.append(a['time'] * 1000)
                
                if basic_times:
                    f.write(f"  {min_size}-{max_size} nodes: {np.mean(basic_times):.4f} ms\n")
    
    def _write_family_analysis(self, f):
        families = {}
        for result in self.results:
            family = result['graph_name'].split('_')[0]
            if family not in families:
                families[family] = []
            families[family].append(result)
        
        for family, graphs in sorted(families.items()):
            f.write(f"\n{family.upper()} ({len(graphs)} graphs):\n")
            
            # Get average improvement of optimized over basic
            improvements = []
            for g in graphs:
                basic_w = None
                opt_w = None
                
                for a in g['algorithms']:
                    if 'basic' in a['name'].lower():
                        basic_w = a['weight']
                    elif 'optimized' in a['name'].lower():
                        opt_w = a['weight']
                
                if basic_w and opt_w:
                    improvement = (basic_w - opt_w) / basic_w * 100
                    improvements.append(improvement)
            
            if improvements:
                f.write(f"  Avg improvement (opt vs basic): {np.mean(improvements):.2f}%\n")
    
    def _write_key_findings(self, f):
        # Find most significant improvements
        improvements = []
        for result in self.results:
            basic_w = None
            opt_w = None
            
            for a in result['algorithms']:
                if 'basic' in a['name'].lower():
                    basic_w = a['weight']
                elif 'optimized' in a['name'].lower():
                    opt_w = a['weight']
            
            if basic_w and opt_w and basic_w > opt_w:
                improvement = (basic_w - opt_w) / basic_w * 100
                if improvement > 5:
                    improvements.append((result['graph_name'], improvement))
        
        f.write("\n• Graphs with >5% improvement using optimized algorithm:\n")
        if improvements:
            for name, imp in sorted(improvements, key=lambda x: x[1], reverse=True)[:5]:
                f.write(f"  - {name}: {imp:.1f}%\n")
        else:
            f.write("  None found (basic algorithm is already near-optimal)\n")
        
        # Find best algorithm overall
        f.write("\n• Overall best performing algorithm:\n")
        algo_scores = {'basic': [], 'optimized': [], 'greedy': []}
        
        for result in self.results:
            for a in result['algorithms']:
                name = a['name'].lower()
                if 'basic' in name:
                    algo_scores['basic'].append(a['weight'])
                elif 'optimized' in name:
                    algo_scores['optimized'].append(a['weight'])
                elif 'greedy' in name:
                    algo_scores['greedy'].append(a['weight'])
        
        avg_scores = {k: np.mean(v) for k, v in algo_scores.items() if v}
        best = min(avg_scores, key=avg_scores.get)
        f.write(f"  {best.upper()} (average weight: {avg_scores[best]:.2f})\n")


# ============================================================================
# PUBLICATION-QUALITY FIGURES
# ============================================================================

class PaperFigureGenerator:
    """Generate publication-quality figures"""
    
    def __init__(self, results_file: str, output_dir: str = "paper_figures"):
        with open(results_file, 'r') as f:
            self.results = json.load(f)
        
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Set publication style
        plt.style.use('seaborn-v0_8-paper')
        sns.set_palette("husl")
    
    def generate_all_paper_figures(self):
        """Generate all figures for paper"""
        print("Generating publication-quality figures...")
        
        self.figure_algorithm_comparison()
        self.figure_approximation_ratios()
        self.figure_scalability_analysis()
        self.figure_family_comparison()
        
        print(f"Figures saved to {self.output_dir}/")
    
    def figure_algorithm_comparison(self):
        """Figure 1: Algorithm weight comparison"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Select representative graphs
        selected = self.results[:20]
        
        graph_labels = [r['graph_name'].split('_')[0][:10] for r in selected]
        x = np.arange(len(graph_labels))
        width = 0.25
        
        basic_weights = []
        opt_weights = []
        greedy_weights = []
        
        for r in selected:
            basic_w = next((a['weight'] for a in r['algorithms'] if 'BASIC' in a['name']), 0)
            opt_w = next((a['weight'] for a in r['algorithms'] if 'OPTIMIZED' in a['name']), 0)
            greedy_w = next((a['weight'] for a in r['algorithms'] if 'GREEDY' in a['name']), 0)
            
            basic_weights.append(basic_w)
            opt_weights.append(opt_w)
            greedy_weights.append(greedy_w)
        
        ax.bar(x - width, basic_weights, width, label='Basic', alpha=0.8)
        ax.bar(x, opt_weights, width, label='Optimized', alpha=0.8)
        ax.bar(x + width, greedy_weights, width, label='Greedy', alpha=0.8)
        
        ax.set_xlabel('Graph Instance', fontsize=12)
        ax.set_ylabel('Solution Weight', fontsize=12)
        ax.set_title('Algorithm Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(graph_labels, rotation=45, ha='right', fontsize=9)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'fig1_algorithm_comparison.pdf'), 
                   dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir, 'fig1_algorithm_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("  Generated: Figure 1 - Algorithm Comparison")
    
    def figure_approximation_ratios(self):
        """Figure 2: Approximation ratios box plot"""
        # Filter results with exact solutions
        results_with_exact = [r for r in self.results 
                             if any(a.get('approximation_ratio') is not None 
                                   for a in r['algorithms'])]
        
        if not results_with_exact:
            print("  Skipped: Figure 2 (no exact solutions)")
            return
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ratios = {'Basic': [], 'Optimized': [], 'Greedy': []}
        
        for r in results_with_exact:
            for a in r['algorithms']:
                ratio = a.get('approximation_ratio')
                if ratio is not None:
                    if 'BASIC' in a['name']:
                        ratios['Basic'].append(ratio)
                    elif 'OPTIMIZED' in a['name']:
                        ratios['Optimized'].append(ratio)
                    elif 'GREEDY' in a['name']:
                        ratios['Greedy'].append(ratio)
        
        data_to_plot = [ratios[k] for k in ['Basic', 'Optimized', 'Greedy'] if ratios[k]]
        labels = [k for k in ['Basic', 'Optimized', 'Greedy'] if ratios[k]]
        
        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', alpha=0.7),
                       medianprops=dict(color='red', linewidth=2))
        
        ax.axhline(y=1.0, color='green', linestyle='--', linewidth=2, 
                  label='Optimal Ratio', alpha=0.7)
        
        ax.set_ylabel('Approximation Ratio', fontsize=12)
        ax.set_title('Approximation Ratios Compared to Optimal Solution', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'fig2_approximation_ratios.pdf'), 
                   dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir, 'fig2_approximation_ratios.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("  Generated: Figure 2 - Approximation Ratios")
    
    def figure_scalability_analysis(self):
        """Figure 3: Scalability with graph size"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        algorithms = ['BASIC', 'OPTIMIZED', 'GREEDY']
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        for algo, color in zip(algorithms, colors):
            nodes = []
            weights = []
            times = []
            
            for r in self.results:
                algo_result = next((a for a in r['algorithms'] if algo in a['name']), None)
                if algo_result:
                    nodes.append(r['nodes'])
                    weights.append(algo_result['weight'])
                    times.append(algo_result['time'] * 1000)
            
            # Sort by nodes
            sorted_data = sorted(zip(nodes, weights, times))
            if sorted_data:
                nodes, weights, times = zip(*sorted_data)
                
                label = algo.capitalize()
                ax1.scatter(nodes, weights, alpha=0.6, s=30, color=color, label=label)
                ax2.scatter(nodes, times, alpha=0.6, s=30, color=color, label=label)
        
        ax1.set_xlabel('Number of Nodes', fontsize=12)
        ax1.set_ylabel('Solution Weight', fontsize=12)
        ax1.set_title('(a) Weight vs. Graph Size', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(alpha=0.3, linestyle='--')
        
        ax2.set_xlabel('Number of Nodes', fontsize=12)
        ax2.set_ylabel('Time (milliseconds)', fontsize=12)
        ax2.set_title('(b) Time vs. Graph Size', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(alpha=0.3, linestyle='--')
        ax2.set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'fig3_scalability.pdf'), 
                   dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir, 'fig3_scalability.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("  Generated: Figure 3 - Scalability Analysis")
    
    def figure_family_comparison(self):
        """Figure 4: Performance by graph family"""
        families = {}
        for r in self.results:
            family = r['dataset'].split('_')[0]
            if family not in families:
                families[family] = {'basic': [], 'optimized': [], 'greedy': []}
            
            for a in r['algorithms']:
                if 'basic' in a['name'].lower():
                    families[family]['basic'].append(a['weight'])
                elif 'optimized' in a['name'].lower():
                    families[family]['optimized'].append(a['weight'])
                elif 'greedy' in a['name'].lower():
                    families[family]['greedy'].append(a['weight'])
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        family_names = sorted(families.keys())
        x = np.arange(len(family_names))
        width = 0.25
        
        basic_avgs = [np.mean(families[f]['basic']) if families[f]['basic'] else 0 
                      for f in family_names]
        opt_avgs = [np.mean(families[f]['optimized']) if families[f]['optimized'] else 0 
                    for f in family_names]
        greedy_avgs = [np.mean(families[f]['greedy']) if families[f]['greedy'] else 0 
                       for f in family_names]
        
        ax.bar(x - width, basic_avgs, width, label='Basic', alpha=0.8)
        ax.bar(x, opt_avgs, width, label='Optimized', alpha=0.8)
        ax.bar(x + width, greedy_avgs, width, label='Greedy', alpha=0.8)
        
        ax.set_xlabel('Graph Family', fontsize=12)
        ax.set_ylabel('Average Solution Weight', fontsize=12)
        ax.set_title('Average Performance by Graph Family', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f.capitalize() for f in family_names], 
                           rotation=45, ha='right', fontsize=9)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'fig4_family_comparison.pdf'), 
                    dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.output_dir, 'fig4_family_comparison.png'), 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        print("  Generated: Figure 4 - Family Comparison")
        