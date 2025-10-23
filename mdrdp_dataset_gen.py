"""
Dataset Generator and Visualization for MDRDP Benchmarking
Generates various graph types and visualizes results
"""

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from typing import List, Dict
import json
import os

# ============================================================================
# DATASET GENERATOR
# ============================================================================

class GraphDatasetGenerator:
    """Generate diverse graph datasets for benchmarking"""
    
    def __init__(self, output_dir: str = "datasets"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.datasets = []
    
    def generate_all_datasets(self, max_nodes: int = 50):
        """Generate comprehensive dataset collection"""
        print("Generating graph datasets...")
        
        # 1. Complete Graphs
        print("\n1. Complete Graphs (K_n)")
        for n in [5, 10, 15, 20]:
            if n <= max_nodes:
                G = nx.complete_graph(n)
                self._save_graph(G, f"complete_K{n}")
        
        # 2. Path Graphs
        print("2. Path Graphs (P_n)")
        for n in [10, 20, 30, 50]:
            if n <= max_nodes:
                G = nx.path_graph(n)
                self._save_graph(G, f"path_P{n}")
        
        # 3. Cycle Graphs
        print("3. Cycle Graphs (C_n)")
        for n in [6, 10, 15, 20, 30]:
            if n <= max_nodes:
                G = nx.cycle_graph(n)
                self._save_graph(G, f"cycle_C{n}")
        
        # 4. Grid Graphs
        print("4. Grid Graphs")
        for size in [(3,3), (4,4), (5,5), (6,6), (7,7)]:
            if size[0] * size[1] <= max_nodes:
                G = nx.grid_2d_graph(size[0], size[1])
                G = nx.convert_node_labels_to_integers(G)
                self._save_graph(G, f"grid_{size[0]}x{size[1]}")
        
        # 5. Random Graphs (Erdős-Rényi)
        print("5. Random Graphs G(n,p)")
        for n in [10, 20, 30, 40]:
            if n <= max_nodes:
                for p in [0.2, 0.3, 0.5]:
                    G = nx.gnp_random_graph(n, p, seed=42+n)
                    self._save_graph(G, f"random_G{n}_p{int(p*100)}")
        
        # 6. Barabási-Albert (Scale-free)
        print("6. Scale-free Graphs (Barabási-Albert)")
        for n in [20, 30, 40, 50]:
            if n <= max_nodes:
                for m in [2, 3, 4]:
                    G = nx.barabasi_albert_graph(n, m, seed=42+n)
                    self._save_graph(G, f"scalefree_BA{n}_m{m}")
        
        # 7. Watts-Strogatz (Small-world)
        print("7. Small-world Graphs (Watts-Strogatz)")
        for n in [20, 30, 40]:
            if n <= max_nodes:
                for k in [4, 6]:
                    G = nx.watts_strogatz_graph(n, k, 0.3, seed=42+n)
                    self._save_graph(G, f"smallworld_WS{n}_k{k}")
        
        # 8. Tree Graphs
        print("8. Tree Graphs")
        for n in [10, 15, 20, 30]:
            if n <= max_nodes:
                G = nx.star_graph(n-1)
                self._save_graph(G, f"tree_T{n}")
        
        # 9. Star Graphs
        print("9. Star Graphs")
        for n in [5, 10, 15, 20]:
            if n <= max_nodes:
                G = nx.star_graph(n)
                self._save_graph(G, f"star_S{n}")
        
        # 10. Wheel Graphs
        print("10. Wheel Graphs")
        for n in [5, 10, 15, 20]:
            if n <= max_nodes:
                G = nx.wheel_graph(n)
                self._save_graph(G, f"wheel_W{n}")
        
        # 11. Bounded Degree Random Graphs
        print("11. Bounded Degree Random Graphs (max degree 5)")
        for n in [20, 30, 40, 50]:
            if n <= max_nodes:
                G = self._generate_bounded_degree_graph(n, max_degree=5)
                self._save_graph(G, f"bounded5_B{n}")
        
        # 12. Planar Graphs
        print("12. Planar Graphs")
        for n in [15, 20, 25, 30]:
            if n <= max_nodes:
                G = self._generate_planar_graph(n)
                self._save_graph(G, f"planar_PL{n}")
        
        print(f"\nGenerated {len(self.datasets)} graphs")
        self._save_dataset_info()
    
    def _generate_bounded_degree_graph(self, n: int, max_degree: int) -> nx.Graph:
        """Generate random graph with bounded maximum degree"""
        G = nx.Graph()
        G.add_nodes_from(range(n))
        
        degrees = {i: 0 for i in range(n)}
        max_attempts = n * max_degree * 2
        
        for _ in range(max_attempts):
            u = np.random.randint(0, n)
            v = np.random.randint(0, n)
            
            if u != v and not G.has_edge(u, v):
                if degrees[u] < max_degree and degrees[v] < max_degree:
                    G.add_edge(u, v)
                    degrees[u] += 1
                    degrees[v] += 1
        
        # Ensure connectivity
        if not nx.is_connected(G):
            components = list(nx.connected_components(G))
            for i in range(len(components) - 1):
                u = list(components[i])[0]
                v = list(components[i+1])[0]
                if degrees[u] < max_degree and degrees[v] < max_degree:
                    G.add_edge(u, v)
                    degrees[u] += 1
                    degrees[v] += 1
        
        return G
    
    def _generate_planar_graph(self, n: int) -> nx.Graph:
        """Generate a random planar graph"""
        # Use a simple triangulation method
        G = nx.Graph()
        if n < 3:
            G.add_nodes_from(range(n))
            return G
        
        # Start with triangle
        G.add_edges_from([(0, 1), (1, 2), (2, 0)])
        
        # Add remaining vertices
        for i in range(3, n):
            # Pick random edge to subdivide
            edges = list(G.edges())
            if edges:
                u, v = edges[np.random.randint(0, len(edges))]
                G.add_edge(u, i)
                G.add_edge(v, i)
        
        return G
    
    def _save_graph(self, G: nx.Graph, name: str):
        """Save graph to file and record metadata"""
        filepath = os.path.join(self.output_dir, f"{name}.graphml")
        nx.write_graphml(G, filepath)
        
        metadata = {
            'name': name,
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'max_degree': max(dict(G.degree()).values()) if G.number_of_nodes() > 0 else 0,
            'avg_degree': np.mean(list(dict(G.degree()).values())) if G.number_of_nodes() > 0 else 0,
            'density': nx.density(G),
            'is_connected': nx.is_connected(G),
            'filepath': filepath
        }
        self.datasets.append(metadata)
        print(f"  Generated: {name} (n={metadata['nodes']}, m={metadata['edges']}, Δ={metadata['max_degree']})")
    
    def _save_dataset_info(self):
        """Save dataset metadata"""
        df = pd.DataFrame(self.datasets)
        df.to_csv(os.path.join(self.output_dir, "dataset_info.csv"), index=False)
        print(f"\nDataset info saved to {self.output_dir}/dataset_info.csv")
    
    def load_dataset(self, name: str) -> nx.Graph:
        """Load a graph from the dataset"""
        filepath = os.path.join(self.output_dir, f"{name}.graphml")
        return nx.read_graphml(filepath)


# ============================================================================
# VISUALIZATION TOOLS
# ============================================================================

class ResultVisualizer:
    """Visualize benchmark results"""
    
    def __init__(self, results_file: str = "benchmark_results.json"):
        with open(results_file, 'r') as f:
            self.results = json.load(f)
        
        self.output_dir = "visualizations"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def create_all_visualizations(self):
        """Generate all visualization plots"""
        print("\nGenerating visualizations...")
        
        self.plot_weight_comparison()
        self.plot_time_comparison()
        self.plot_approximation_ratios()
        self.plot_scalability()
        self.plot_weight_vs_graph_size()
        self.plot_algorithm_performance_heatmap()
        
        print(f"\nVisualizations saved to {self.output_dir}/")
    
    def plot_weight_comparison(self):
        """Compare solution weights across algorithms"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        graph_names = [r['graph_name'] for r in self.results]
        algorithms = list(set([a['name'] for r in self.results for a in r['algorithms']]))
        
        x = np.arange(len(graph_names))
        width = 0.8 / len(algorithms)
        
        for i, algo in enumerate(algorithms):
            weights = []
            for result in self.results:
                algo_result = next((a for a in result['algorithms'] if a['name'] == algo), None)
                weights.append(algo_result['weight'] if algo_result else 0)
            
            ax.bar(x + i * width, weights, width, label=algo)
        
        ax.set_xlabel('Graph')
        ax.set_ylabel('Solution Weight')
        ax.set_title('Solution Weight Comparison Across Algorithms')
        ax.set_xticks(x + width * (len(algorithms) - 1) / 2)
        ax.set_xticklabels(graph_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'weight_comparison.png'), dpi=300)
        plt.close()
    
    def plot_time_comparison(self):
        """Compare computation times"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        graph_names = [r['graph_name'] for r in self.results]
        algorithms = list(set([a['name'] for r in self.results for a in r['algorithms']]))
        
        x = np.arange(len(graph_names))
        width = 0.8 / len(algorithms)
        
        for i, algo in enumerate(algorithms):
            times = []
            for result in self.results:
                algo_result = next((a for a in result['algorithms'] if a['name'] == algo), None)
                times.append(algo_result['time'] * 1000 if algo_result else 0)  # Convert to ms
            
            ax.bar(x + i * width, times, width, label=algo)
        
        ax.set_xlabel('Graph')
        ax.set_ylabel('Time (milliseconds)')
        ax.set_title('Computation Time Comparison')
        ax.set_xticks(x + width * (len(algorithms) - 1) / 2)
        ax.set_xticklabels(graph_names, rotation=45, ha='right')
        ax.legend()
        ax.set_yscale('log')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'time_comparison.png'), dpi=300)
        plt.close()
    
    def plot_approximation_ratios(self):
        """Plot approximation ratios (where exact solution available)"""
        # Filter results with exact solutions
        results_with_exact = [r for r in self.results 
                             if any(a['approximation_ratio'] is not None 
                                   for a in r['algorithms'])]
        
        if not results_with_exact:
            print("  Skipping approximation ratio plot (no exact solutions)")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        graph_names = [r['graph_name'] for r in results_with_exact]
        algorithms = [a['name'] for a in results_with_exact[0]['algorithms'] 
                     if a['name'] != 'EXACT-BACKTRACK']
        
        x = np.arange(len(graph_names))
        width = 0.8 / len(algorithms)
        
        for i, algo in enumerate(algorithms):
            ratios = []
            for result in results_with_exact:
                algo_result = next((a for a in result['algorithms'] 
                                  if a['name'] == algo), None)
                ratio = algo_result['approximation_ratio'] if algo_result else None
                ratios.append(ratio if ratio else 0)
            
            ax.bar(x + i * width, ratios, width, label=algo)
        
        ax.set_xlabel('Graph')
        ax.set_ylabel('Approximation Ratio')
        ax.set_title('Approximation Ratios (compared to optimal)')
        ax.set_xticks(x + width * (len(algorithms) - 1) / 2)
        ax.set_xticklabels(graph_names, rotation=45, ha='right')
        ax.legend()
        ax.axhline(y=1.0, color='red', linestyle='--', label='Optimal')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'approximation_ratios.png'), dpi=300)
        plt.close()
    
    def plot_scalability(self):
        """Plot how algorithms scale with graph size"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Get unique algorithms
        algorithms = list(set([a['name'] for r in self.results for a in r['algorithms']]))
        
        for algo in algorithms:
            nodes = []
            times = []
            weights = []
            
            for result in self.results:
                algo_result = next((a for a in result['algorithms'] if a['name'] == algo), None)
                if algo_result:
                    nodes.append(result['nodes'])
                    times.append(algo_result['time'] * 1000)  # ms
                    weights.append(algo_result['weight'])
            
            # Sort by nodes
            sorted_data = sorted(zip(nodes, times, weights))
            if sorted_data:
                nodes, times, weights = zip(*sorted_data)
                
                ax1.plot(nodes, times, marker='o', label=algo)
                ax2.plot(nodes, weights, marker='s', label=algo)
        
        ax1.set_xlabel('Number of Nodes')
        ax1.set_ylabel('Time (ms)')
        ax1.set_title('Scalability: Time vs Graph Size')
        ax1.legend()
        ax1.grid(alpha=0.3)
        ax1.set_yscale('log')
        
        ax2.set_xlabel('Number of Nodes')
        ax2.set_ylabel('Solution Weight')
        ax2.set_title('Scalability: Weight vs Graph Size')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'scalability.png'), dpi=300)
        plt.close()
    
    def plot_weight_vs_graph_size(self):
        """Scatter plot of weight vs graph properties"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        algorithms = list(set([a['name'] for r in self.results for a in r['algorithms']]))
        
        for algo in algorithms:
            nodes = []
            edges = []
            max_degrees = []
            weights = []
            
            for result in self.results:
                algo_result = next((a for a in result['algorithms'] if a['name'] == algo), None)
                if algo_result:
                    nodes.append(result['nodes'])
                    edges.append(result['edges'])
                    max_degrees.append(result['max_degree'])
                    weights.append(algo_result['weight'])
            
            axes[0, 0].scatter(nodes, weights, alpha=0.6, label=algo)
            axes[0, 1].scatter(edges, weights, alpha=0.6, label=algo)
            axes[1, 0].scatter(max_degrees, weights, alpha=0.6, label=algo)
        
        axes[0, 0].set_xlabel('Number of Nodes')
        axes[0, 0].set_ylabel('Solution Weight')
        axes[0, 0].set_title('Weight vs Nodes')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        axes[0, 1].set_xlabel('Number of Edges')
        axes[0, 1].set_ylabel('Solution Weight')
        axes[0, 1].set_title('Weight vs Edges')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        axes[1, 0].set_xlabel('Maximum Degree')
        axes[1, 0].set_ylabel('Solution Weight')
        axes[1, 0].set_title('Weight vs Maximum Degree')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'weight_vs_properties.png'), dpi=300)
        plt.close()
    
    def plot_algorithm_performance_heatmap(self):
        """Create heatmap of algorithm performance"""
        # Create matrix of weights
        graph_names = [r['graph_name'] for r in self.results]
        algorithms = list(set([a['name'] for r in self.results for a in r['algorithms']]))
        
        matrix = np.zeros((len(algorithms), len(graph_names)))
        
        for i, algo in enumerate(algorithms):
            for j, result in enumerate(self.results):
                algo_result = next((a for a in result['algorithms'] if a['name'] == algo), None)
                matrix[i, j] = algo_result['weight'] if algo_result else 0
        
        fig, ax = plt.subplots(figsize=(14, 6))
        sns.heatmap(matrix, annot=True, fmt='.0f', cmap='YlOrRd', 
                   xticklabels=graph_names, yticklabels=algorithms,
                   ax=ax, cbar_kws={'label': 'Solution Weight'})
        
        ax.set_title('Algorithm Performance Heatmap (Solution Weights)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'performance_heatmap.png'), dpi=300)
        plt.close()
    
    def generate_summary_report(self):
        """Generate text summary of results"""
        report_file = os.path.join(self.output_dir, 'summary_report.txt')
        
        with open(report_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("MDRDP BENCHMARK SUMMARY REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Total Graphs Tested: {len(self.results)}\n\n")
            
            # Algorithm statistics
            algorithms = list(set([a['name'] for r in self.results for a in r['algorithms']]))
            
            for algo in algorithms:
                f.write(f"\n{algo}\n")
                f.write("-" * len(algo) + "\n")
                
                weights = []
                times = []
                ratios = []
                
                for result in self.results:
                    algo_result = next((a for a in result['algorithms'] if a['name'] == algo), None)
                    if algo_result:
                        weights.append(algo_result['weight'])
                        times.append(algo_result['time'])
                        if algo_result['approximation_ratio']:
                            ratios.append(algo_result['approximation_ratio'])
                
                f.write(f"  Average Weight: {np.mean(weights):.2f}\n")
                f.write(f"  Average Time: {np.mean(times)*1000:.4f} ms\n")
                if ratios:
                    f.write(f"  Average Approximation Ratio: {np.mean(ratios):.3f}\n")
                    f.write(f"  Max Approximation Ratio: {np.max(ratios):.3f}\n")
        
        print(f"\nSummary report saved to {report_file}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("MDRDP Dataset Generator and Visualizer")
    print("="*60)
    
    # Generate datasets
    generator = GraphDatasetGenerator()
    generator.generate_all_datasets(max_nodes=50)
    
    print("\n" + "="*60)
    print("Dataset generation complete!")
    print("Next steps:")
    print("1. Run benchmark on all datasets")
    print("2. Generate visualizations")