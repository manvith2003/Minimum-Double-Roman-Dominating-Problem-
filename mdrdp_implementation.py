"""
MDRDP (Minimum Double Roman Domination Problem) Implementation
Author: Manvith M.
Project: Approximation Results for Double Roman Domination Problem
"""

import networkx as nx
import numpy as np
from typing import Dict, Set, Tuple, List
import time
import json
from dataclasses import dataclass
from enum import Enum

# ============================================================================
# CORE CLASSES AND UTILITIES
# ============================================================================

@dataclass
class DRDFSolution:
    """Represents a Double Roman Dominating Function solution"""
    function: Dict[int, int]  # vertex -> {0, 1, 2, 3}
    weight: int
    is_valid: bool
    computation_time: float
    algorithm_name: str
    
    def to_dict(self):
        return {
            'function': self.function,
            'weight': self.weight,
            'is_valid': self.is_valid,
            'computation_time': self.computation_time,
            'algorithm_name': self.algorithm_name
        }


class DRDFValidator:
    """Validates if a function is a valid DRDF"""
    
    @staticmethod
    def validate(G: nx.Graph, f: Dict[int, int]) -> bool:
        for v in G.nodes():
            label = f.get(v, 0)
            neighbors = list(G.neighbors(v))
            neighbor_labels = [f.get(u, 0) for u in neighbors]
        
        # Special case: isolated node with label >= 1 is valid
            if len(neighbors) == 0:
                if label >= 1:
                    continue
                else:
                    return False  # Isolated node with label 0 is invalid
            
            if label == 0:
                # Need one neighbor with 3, or two neighbors with 2
                has_three = 3 in neighbor_labels
                twos_count = neighbor_labels.count(2)
                
                if not (has_three or twos_count >= 2):
                    return False
                    
            elif label == 1:
                # Need at least one neighbor with >= 2
                if not any(l >= 2 for l in neighbor_labels):
                    return False
    
        return True
    
    @staticmethod
    def compute_weight(f: Dict[int, int]) -> int:
        """Compute total weight of DRDF"""
        return sum(f.values())


# ============================================================================
# DOMINATING SET ALGORITHMS
# ============================================================================

class DominatingSetSolver:
    """Various algorithms for computing dominating sets"""
    
    @staticmethod
    def greedy_dominating_set(G: nx.Graph) -> Set[int]:
        """
        Greedy algorithm for dominating set
        Approximation ratio: 1 + ln(Δ + 1)
        """
        dominated = set()
        dominating_set = set()
        nodes = list(G.nodes())
        
        while dominated != set(nodes):
            # Find vertex that dominates most undominated vertices
            best_vertex = None
            best_count = 0
            
            for v in nodes:
                if v in dominating_set:
                    continue
                
                # Count how many undominated vertices this dominates
                closed_neighborhood = set([v]) | set(G.neighbors(v))
                new_dominated = closed_neighborhood - dominated
                
                if len(new_dominated) > best_count:
                    best_count = len(new_dominated)
                    best_vertex = v
            
            if best_vertex is not None:
                dominating_set.add(best_vertex)
                dominated |= set([best_vertex]) | set(G.neighbors(best_vertex))
        
        return dominating_set
    
    @staticmethod
    def minimum_degree_first(G: nx.Graph) -> Set[int]:
        """Alternative heuristic: pick minimum degree vertices first"""
        dominated = set()
        dominating_set = set()
        nodes = sorted(G.nodes(), key=lambda v: G.degree(v))
        
        for v in nodes:
            if v not in dominated:
                dominating_set.add(v)
                dominated.add(v)
                dominated.update(G.neighbors(v))
        
        return dominating_set


# ============================================================================
# MDRDP ALGORITHMS
# ============================================================================

class MDRDPSolver:
    """Implementation of MDRDP algorithms"""
    
    def __init__(self, G: nx.Graph):
        self.G = G
        self.validator = DRDFValidator()
    
    def approx_mdrdp_basic(self) -> DRDFSolution:
        """
        Basic approximation algorithm from the paper
        Algorithm: APPROX-MDRDP
        1. Compute dominating set D
        2. Set f(v) = 3 for v in D, f(v) = 0 otherwise
        """
        start_time = time.time()
        
        # Step 1: Compute dominating set
        D = DominatingSetSolver.greedy_dominating_set(self.G)
        
        # Step 2: Define function f
        f = {}
        for v in self.G.nodes():
            if v in D:
                f[v] = 3
            else:
                f[v] = 0
        
        weight = self.validator.compute_weight(f)
        is_valid = self.validator.validate(self.G, f)
        computation_time = time.time() - start_time
        
        return DRDFSolution(
            function=f,
            weight=weight,
            is_valid=is_valid,
            computation_time=computation_time,
            algorithm_name="APPROX-MDRDP-BASIC"
        )
    
    def approx_mdrdp_optimized(self) -> DRDFSolution:
        """
        Improved approximation: try to use 2s instead of all 3s where possible
        """
        start_time = time.time()
        
        # Start with basic solution
        D = DominatingSetSolver.greedy_dominating_set(self.G)
        f = {v: 3 if v in D else 0 for v in self.G.nodes()}
        
        # Try to downgrade some 3s to 2s
        for v in D:
            # Try changing v from 3 to 2
            f[v] = 2
            if self.validator.validate(self.G, f):
                # Keep the change
                pass
            else:
                # Revert
                f[v] = 3
        
        weight = self.validator.compute_weight(f)
        is_valid = self.validator.validate(self.G, f)
        computation_time = time.time() - start_time
        
        return DRDFSolution(
            function=f,
            weight=weight,
            is_valid=is_valid,
            computation_time=computation_time,
            algorithm_name="APPROX-MDRDP-OPTIMIZED"
        )
    
    def greedy_mdrdp(self) -> DRDFSolution:
        """
        Pure greedy approach: iteratively assign labels to maximize coverage
        """
        start_time = time.time()
        
        # Start with all zeros
        f = {v: 0 for v in self.G.nodes()}
        
        # Iteratively fix violations
        max_iterations = len(self.G.nodes()) * 4  # Increased iterations
        iteration = 0
    
        while not self.validator.validate(self.G, f) and iteration < max_iterations:
            iteration += 1
            
            # Find all violated vertices
            violated = []
            for v in self.G.nodes():
                if not self._is_vertex_satisfied(v, f):
                    violated.append(v)
            
            if not violated:
                break
            
            # Fix the first violated vertex by upgrading it or a neighbor
            v = violated[0]
            self._fix_vertex_properly(v, f)
        
        weight = self.validator.compute_weight(f)
        is_valid = self.validator.validate(self.G, f)
        computation_time = time.time() - start_time
        
        return DRDFSolution(
            function=f,
            weight=weight,
            is_valid=is_valid,
            computation_time=computation_time,
            algorithm_name="GREEDY-MDRDP"
        )

    def _fix_vertex_properly(self, v: int, f: Dict[int, int]):
        """Fix a violated vertex more carefully"""
        label = f[v]
        neighbors = list(self.G.neighbors(v))
        
        if not neighbors:
            # Isolated vertex - must be at least 1
            f[v] = max(f[v], 1)
            return
        
        if label == 0:
            # Option 1: Upgrade a neighbor to 3
            # Option 2: Upgrade two neighbors to 2
            # Choose option that minimizes cost
            
            # Try upgrading highest degree neighbor to 3
            best_neighbor = max(neighbors, key=lambda u: self.G.degree(u))
            f[best_neighbor] = 3
            
        elif label == 1:
            # Upgrade best neighbor to at least 2
            best_neighbor = max(neighbors, key=lambda u: self.G.degree(u))
            f[best_neighbor] = max(f[best_neighbor], 2)
        
        # If still not satisfied, upgrade v itself
        if not self._is_vertex_satisfied(v, f):
            f[v] = 2
    
    def _is_vertex_satisfied(self, v: int, f: Dict[int, int]) -> bool:
        """Check if vertex v satisfies DRDF constraints"""
        label = f[v]
        neighbors = list(self.G.neighbors(v))
        neighbor_labels = [f[u] for u in neighbors]
        
        if label == 0:
            has_three = 3 in neighbor_labels
            twos_count = neighbor_labels.count(2)
            return has_three or twos_count >= 2
        elif label == 1:
            return any(l >= 2 for l in neighbor_labels)
        else:
            return True
    
    def _fix_vertex(self, v: int, f: Dict[int, int]):
        """Fix a violated vertex by upgrading it or a neighbor"""
        label = f[v]
        neighbors = list(self.G.neighbors(v))
        
        if label == 0:
            # Upgrade the neighbor with highest degree
            if neighbors:
                best = max(neighbors, key=lambda u: self.G.degree(u))
                f[best] = max(f[best], 2)
        elif label == 1:
            # Upgrade a neighbor to at least 2
            if neighbors:
                best = max(neighbors, key=lambda u: self.G.degree(u))
                f[best] = max(f[best], 2)


# ============================================================================
# EXACT SOLVER (for small graphs)
# ============================================================================

class ExactMDRDPSolver:
    """Brute force exact solver for small graphs (for comparison)"""
    
    def __init__(self, G: nx.Graph):
        self.G = G
        self.validator = DRDFValidator()
        self.best_solution = None
        self.best_weight = float('inf')
    
    def solve_exact(self, max_time: float = 60.0) -> DRDFSolution:
        """
        Exact solution using backtracking
        Warning: Only works for small graphs (n <= 15)
        """
        start_time = time.time()
        
        if len(self.G.nodes()) > 15:
            raise ValueError("Graph too large for exact solver (n > 15)")
        
        nodes = list(self.G.nodes())
        f = {v: 0 for v in nodes}
        
        self._backtrack(nodes, 0, f, start_time, max_time)
        
        computation_time = time.time() - start_time
        
        if self.best_solution is None:
            # Fallback to approximation
            solver = MDRDPSolver(self.G)
            return solver.approx_mdrdp_basic()
        
        return DRDFSolution(
            function=self.best_solution,
            weight=self.best_weight,
            is_valid=True,
            computation_time=computation_time,
            algorithm_name="EXACT-BACKTRACK"
        )
    
    def _backtrack(self, nodes, idx, f, start_time, max_time):
        """Backtracking to find optimal solution"""
        if time.time() - start_time > max_time:
            return
        
        if idx == len(nodes):
            # Check if valid and better
            if self.validator.validate(self.G, f):
                weight = self.validator.compute_weight(f)
                if weight < self.best_weight:
                    self.best_weight = weight
                    self.best_solution = f.copy()
            return
        
        # Prune if already worse than best
        current_weight = sum(f.values())
        if current_weight >= self.best_weight:
            return
        
        # Try all labels for current node
        v = nodes[idx]
        for label in [0, 1, 2, 3]:
            f[v] = label
            self._backtrack(nodes, idx + 1, f, start_time, max_time)


# ============================================================================
# BENCHMARKING FRAMEWORK
# ============================================================================

class BenchmarkRunner:
    """Run and compare multiple algorithms"""
    
    def __init__(self):
        self.results = []
    
    def run_benchmark(self, G: nx.Graph, graph_name: str = "unknown"):
        """Run all algorithms on a graph and collect results"""
        print(f"\n{'='*60}")
        print(f"Benchmarking: {graph_name}")
        print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
        print(f"Max Degree: {max(dict(G.degree()).values())}")
        print(f"{'='*60}")
        
        solver = MDRDPSolver(G)
        
        # Run approximation algorithms
        algorithms = [
            ("Basic Approximation", solver.approx_mdrdp_basic),
            ("Optimized Approximation", solver.approx_mdrdp_optimized),
            ("Greedy MDRDP", solver.greedy_mdrdp),
        ]
        
        benchmark_results = {
            'graph_name': graph_name,
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'max_degree': max(dict(G.degree()).values()),
            'algorithms': []
        }
        
        # Try exact solver for small graphs
        exact_weight = None
        if G.number_of_nodes() <= 12:
            try:
                print("\nRunning exact solver...")
                exact_solver = ExactMDRDPSolver(G)
                exact_sol = exact_solver.solve_exact(max_time=30.0)
                exact_weight = exact_sol.weight
                print(f"  Optimal weight: {exact_weight}")
                
                benchmark_results['algorithms'].append({
                    'name': exact_sol.algorithm_name,
                    'weight': exact_sol.weight,
                    'time': exact_sol.computation_time,
                    'valid': exact_sol.is_valid,
                    'approximation_ratio': 1.0
                })
            except Exception as e:
                print(f"  Exact solver failed: {e}")
        
        # Run approximation algorithms
        for name, algorithm in algorithms:
            print(f"\nRunning {name}...")
            try:
                solution = algorithm()
                print(f"  Weight: {solution.weight}")
                print(f"  Time: {solution.computation_time:.4f}s")
                print(f"  Valid: {solution.is_valid}")
                
                ratio = None
                if exact_weight:
                    ratio = solution.weight / exact_weight
                    print(f"  Approximation Ratio: {ratio:.3f}")
                
                benchmark_results['algorithms'].append({
                    'name': solution.algorithm_name,
                    'weight': solution.weight,
                    'time': solution.computation_time,
                    'valid': solution.is_valid,
                    'approximation_ratio': ratio
                })
            except Exception as e:
                print(f"  Failed: {e}")
        
        self.results.append(benchmark_results)
        return benchmark_results
    
    def save_results(self, filename: str = "benchmark_results.json"):
        """Save all benchmark results to file"""
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nResults saved to {filename}")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Create sample graphs for testing
    print("MDRDP Approximation Algorithm - Testing Framework")
    print("="*60)
    
    runner = BenchmarkRunner()
    
    # Test 1: Small complete graph
    G1 = nx.complete_graph(5)
    runner.run_benchmark(G1, "Complete Graph K5")
    
    # Test 2: Path graph
    G2 = nx.path_graph(10)
    runner.run_benchmark(G2, "Path Graph P10")
    
    # Test 3: Cycle graph
    G3 = nx.cycle_graph(8)
    runner.run_benchmark(G3, "Cycle Graph C8")
    
    # Test 4: Random graph
    G4 = nx.gnp_random_graph(12, 0.3, seed=42)
    runner.run_benchmark(G4, "Random Graph G(12, 0.3)")
    
    # Test 5: Grid graph
    G5 = nx.grid_2d_graph(3, 3)
    G5 = nx.convert_node_labels_to_integers(G5)
    runner.run_benchmark(G5, "Grid Graph 3x3")
    
    # Save results
    runner.save_results("mdrdp_benchmark_results.json")
    
    print("\n" + "="*60)
    print("Benchmarking Complete!")
    print("="*60)