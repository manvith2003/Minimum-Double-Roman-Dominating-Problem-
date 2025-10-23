"""
Integer Linear Programming Formulation for MDRDP
Plus Advanced Heuristic Algorithms
"""

import networkx as nx
import numpy as np
from typing import Dict, Set, Tuple, List
import time

# ============================================================================
# ILP SOLVER USING PULP (OR-Tools alternative)
# ============================================================================

class ILPSolver:
    """
    ILP Formulation for MDRDP
    
    Variables:
        x_v^i ∈ {0,1} for v ∈ V, i ∈ {0,1,2,3}
        x_v^i = 1 iff f(v) = i
    
    Objective:
        Minimize Σ_v Σ_i (i * x_v^i)
    
    Constraints:
        1. Exactly one label per vertex: Σ_i x_v^i = 1 for all v
        2. DRDF constraints for f(v) = 0
        3. DRDF constraints for f(v) = 1
    """
    
    def __init__(self, G: nx.Graph):
        self.G = G
        self.nodes = list(G.nodes())
        self.n = len(self.nodes)
    
    def solve_with_pulp(self, time_limit: int = 300):
        """Solve using PuLP (open source)"""
        try:
            import pulp
        except ImportError:
            print("PuLP not installed. Install with: pip install pulp")
            return None
        
        start_time = time.time()
        
        # Create problem
        prob = pulp.LpProblem("MDRDP", pulp.LpMinimize)
        
        # Variables: x[v][i] = 1 if f(v) = i
        x = {}
        for v in self.nodes:
            x[v] = {}
            for i in range(4):
                x[v][i] = pulp.LpVariable(f"x_{v}_{i}", cat='Binary')
        
        # Objective: minimize total weight
        prob += pulp.lpSum([i * x[v][i] for v in self.nodes for i in range(4)])
        
        # Constraint 1: Each vertex gets exactly one label
        for v in self.nodes:
            prob += pulp.lpSum([x[v][i] for i in range(4)]) == 1
        
        # Constraint 2: If f(v) = 0, need neighbor with 3 or two neighbors with 2
        for v in self.nodes:
            neighbors = list(self.G.neighbors(v))
            if len(neighbors) > 0:
                # If x[v][0] = 1, then need coverage
                # At least one neighbor with 3, or at least two neighbors with 2
                
                # Helper variables
                has_three = pulp.LpVariable(f"has3_{v}", cat='Binary')
                has_two_twos = pulp.LpVariable(f"has22_{v}", cat='Binary')
                
                # has_three = 1 if at least one neighbor has label 3
                for u in neighbors:
                    prob += has_three >= x[u][3]
                
                # has_two_twos = 1 if at least two neighbors have label 2
                # Sum of neighbors with 2 >= 2 * has_two_twos
                prob += pulp.lpSum([x[u][2] for u in neighbors]) >= 2 * has_two_twos
                prob += has_two_twos <= pulp.lpSum([x[u][2] for u in neighbors]) / 2
                
                # If f(v) = 0, then has_three + has_two_twos >= 1
                prob += has_three + has_two_twos >= x[v][0]
        
        # Constraint 3: If f(v) = 1, need at least one neighbor with >= 2
        for v in self.nodes:
            neighbors = list(self.G.neighbors(v))
            if len(neighbors) > 0:
                # If x[v][1] = 1, then at least one neighbor with label >= 2
                prob += pulp.lpSum([x[u][2] + x[u][3] for u in neighbors]) >= x[v][1]
        
        # Solve
        solver = pulp.PULP_CBC_CMD(timeLimit=time_limit, msg=0)
        prob.solve(solver)
        
        # Extract solution
        if prob.status == pulp.LpStatusOptimal:
            f = {}
            for v in self.nodes:
                for i in range(4):
                    if pulp.value(x[v][i]) > 0.5:
                        f[v] = i
                        break
            
            weight = sum(f.values())
            computation_time = time.time() - start_time
            
            return {
                'function': f,
                'weight': weight,
                'time': computation_time,
                'status': 'optimal',
                'solver': 'PuLP-CBC'
            }
        else:
            return {
                'status': 'failed',
                'time': time.time() - start_time
            }
    
    def solve_with_gurobi(self, time_limit: int = 300):
        """Solve using Gurobi (commercial, but free academic license)"""
        try:
            import gurobipy as gp
            from gurobipy import GRB
        except ImportError:
            print("Gurobi not installed. Install with Gurobi license")
            return None
        
        start_time = time.time()
        
        try:
            # Create model
            model = gp.Model("MDRDP")
            model.setParam('TimeLimit', time_limit)
            model.setParam('OutputFlag', 0)
            
            # Variables
            x = {}
            for v in self.nodes:
                x[v] = {}
                for i in range(4):
                    x[v][i] = model.addVar(vtype=GRB.BINARY, name=f"x_{v}_{i}")
            
            # Objective
            model.setObjective(
                gp.quicksum(i * x[v][i] for v in self.nodes for i in range(4)),
                GRB.MINIMIZE
            )
            
            # Constraint 1: One label per vertex
            for v in self.nodes:
                model.addConstr(gp.quicksum(x[v][i] for i in range(4)) == 1)
            
            # Constraint 2 & 3: DRDF constraints (similar to PuLP)
            for v in self.nodes:
                neighbors = list(self.G.neighbors(v))
                if len(neighbors) > 0:
                    # If f(v) = 0
                    has_three = model.addVar(vtype=GRB.BINARY, name=f"has3_{v}")
                    has_two_twos = model.addVar(vtype=GRB.BINARY, name=f"has22_{v}")
                    
                    for u in neighbors:
                        model.addConstr(has_three >= x[u][3])
                    
                    model.addConstr(
                        gp.quicksum(x[u][2] for u in neighbors) >= 2 * has_two_twos
                    )
                    
                    model.addConstr(has_three + has_two_twos >= x[v][0])
                    
                    # If f(v) = 1
                    model.addConstr(
                        gp.quicksum(x[u][2] + x[u][3] for u in neighbors) >= x[v][1]
                    )
            
            # Optimize
            model.optimize()
            
            if model.status == GRB.OPTIMAL:
                f = {}
                for v in self.nodes:
                    for i in range(4):
                        if x[v][i].X > 0.5:
                            f[v] = i
                            break
                
                return {
                    'function': f,
                    'weight': int(model.objVal),
                    'time': time.time() - start_time,
                    'status': 'optimal',
                    'solver': 'Gurobi'
                }
            else:
                return {
                    'status': 'failed',
                    'time': time.time() - start_time
                }
        
        except Exception as e:
            print(f"Gurobi error: {e}")
            return None


# ============================================================================
# ADVANCED HEURISTICS
# ============================================================================

class LocalSearchSolver:
    """Local search algorithm for MDRDP"""
    
    def __init__(self, G: nx.Graph):
        self.G = G
        from mdrdp_implementation import DRDFValidator
        self.validator = DRDFValidator()
    
    def solve(self, max_iterations: int = 1000, initial_solution=None):
        """
        Local search with 2-opt style moves
        """
        start_time = time.time()
        
        # Start with a valid solution
        if initial_solution is None:
            from mdrdp_implementation import MDRDPSolver
            solver = MDRDPSolver(self.G)
            initial_sol = solver.approx_mdrdp_basic()
            current_f = initial_sol.function.copy()
        else:
            current_f = initial_solution.copy()
        
        current_weight = self.validator.compute_weight(current_f)
        best_f = current_f.copy()
        best_weight = current_weight
        
        nodes = list(self.G.nodes())
        no_improvement_count = 0
        
        for iteration in range(max_iterations):
            improved = False
            
            # Try downgrading each vertex
            for v in nodes:
                if current_f[v] > 0:
                    old_label = current_f[v]
                    
                    # Try lower labels
                    for new_label in range(old_label - 1, -1, -1):
                        current_f[v] = new_label
                        
                        if self.validator.validate(self.G, current_f):
                            new_weight = self.validator.compute_weight(current_f)
                            if new_weight < current_weight:
                                current_weight = new_weight
                                if new_weight < best_weight:
                                    best_weight = new_weight
                                    best_f = current_f.copy()
                                improved = True
                                break
                        else:
                            current_f[v] = old_label
                    
                    if improved:
                        break
            
            if not improved:
                no_improvement_count += 1
                if no_improvement_count > 50:
                    break
            else:
                no_improvement_count = 0
        
        return {
            'function': best_f,
            'weight': best_weight,
            'time': time.time() - start_time,
            'iterations': iteration + 1,
            'algorithm': 'LocalSearch'
        }


class SimulatedAnnealingSolver:
    """Simulated Annealing for MDRDP"""
    
    def __init__(self, G: nx.Graph):
        self.G = G
        from mdrdp_implementation import DRDFValidator
        self.validator = DRDFValidator()
    
    def solve(self, initial_temp: float = 100.0, cooling_rate: float = 0.95,
              max_iterations: int = 5000):
        """
        Simulated annealing algorithm
        """
        start_time = time.time()
        
        # Initial solution
        from mdrdp_implementation import MDRDPSolver
        solver = MDRDPSolver(self.G)
        initial_sol = solver.approx_mdrdp_basic()
        current_f = initial_sol.function.copy()
        current_weight = self.validator.compute_weight(current_f)
        
        best_f = current_f.copy()
        best_weight = current_weight
        
        temp = initial_temp
        nodes = list(self.G.nodes())
        
        for iteration in range(max_iterations):
            # Generate neighbor solution
            neighbor_f = current_f.copy()
            
            # Random move: change one vertex's label
            v = np.random.choice(nodes)
            old_label = neighbor_f[v]
            new_label = np.random.randint(0, 4)
            neighbor_f[v] = new_label
            
            # Check validity and compute delta
            if self.validator.validate(self.G, neighbor_f):
                neighbor_weight = self.validator.compute_weight(neighbor_f)
                delta = neighbor_weight - current_weight
                
                # Accept if better or with probability based on temperature
                if delta < 0 or np.random.random() < np.exp(-delta / temp):
                    current_f = neighbor_f
                    current_weight = neighbor_weight
                    
                    if current_weight < best_weight:
                        best_f = current_f.copy()
                        best_weight = current_weight
            
            # Cool down
            temp *= cooling_rate
            
            if temp < 0.01:
                break
        
        return {
            'function': best_f,
            'weight': best_weight,
            'time': time.time() - start_time,
            'iterations': iteration + 1,
            'algorithm': 'SimulatedAnnealing'
        }


class GeneticAlgorithmSolver:
    """Genetic Algorithm for MDRDP"""
    
    def __init__(self, G: nx.Graph):
        self.G = G
        from mdrdp_implementation import DRDFValidator
        self.validator = DRDFValidator()
        self.nodes = list(G.nodes())
        self.n = len(self.nodes)
    
    def _random_solution(self):
        """Generate random valid solution"""
        from mdrdp_implementation import MDRDPSolver
        solver = MDRDPSolver(self.G)
        sol = solver.approx_mdrdp_basic()
        return sol.function
    
    def _mutate(self, f: Dict[int, int], mutation_rate: float = 0.1):
        """Mutate a solution"""
        new_f = f.copy()
        for v in self.nodes:
            if np.random.random() < mutation_rate:
                new_f[v] = np.random.randint(0, 4)
        return new_f
    
    def _crossover(self, f1: Dict[int, int], f2: Dict[int, int]):
        """Single-point crossover"""
        crossover_point = np.random.randint(1, self.n)
        
        child = {}
        for i, v in enumerate(self.nodes):
            if i < crossover_point:
                child[v] = f1[v]
            else:
                child[v] = f2[v]
        
        return child
    
    def _fitness(self, f: Dict[int, int]):
        """Fitness = -weight if valid, else large penalty"""
        if self.validator.validate(self.G, f):
            return -self.validator.compute_weight(f)
        else:
            return -10000
    
    def solve(self, population_size: int = 50, generations: int = 100,
              mutation_rate: float = 0.1):
        """
        Genetic algorithm
        """
        start_time = time.time()
        
        # Initialize population
        population = [self._random_solution() for _ in range(population_size)]
        
        best_f = None
        best_weight = float('inf')
        
        for gen in range(generations):
            # Evaluate fitness
            fitness_scores = [(f, self._fitness(f)) for f in population]
            fitness_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Update best
            for f, score in fitness_scores:
                if score > -10000:  # Valid solution
                    weight = self.validator.compute_weight(f)
                    if weight < best_weight:
                        best_weight = weight
                        best_f = f.copy()
            
            # Selection (top 50%)
            selected = [f for f, _ in fitness_scores[:population_size//2]]
            
            # Create new population
            new_population = selected.copy()
            
            while len(new_population) < population_size:
                # Select two parents
                p1, p2 = np.random.choice(len(selected), 2, replace=False)
                parent1 = selected[p1]
                parent2 = selected[p2]
                
                # Crossover
                child = self._crossover(parent1, parent2)
                
                # Mutate
                child = self._mutate(child, mutation_rate)
                
                new_population.append(child)
            
            population = new_population
        
        return {
            'function': best_f,
            'weight': best_weight,
            'time': time.time() - start_time,
            'generations': generations,
            'algorithm': 'GeneticAlgorithm'
        }


# ============================================================================
# ENHANCED BENCHMARK RUNNER WITH ALL ALGORITHMS
# ============================================================================

class ComprehensiveBenchmark:
    """Run all algorithms including ILP and heuristics"""
    
    def __init__(self, G: nx.Graph):
        self.G = G
    
    def run_all(self, include_ilp: bool = True, include_heuristics: bool = True):
        """Run all available algorithms"""
        results = {}
        
        # Basic algorithms
        from mdrdp_implementation import MDRDPSolver, ExactMDRDPSolver
        solver = MDRDPSolver(self.G)
        
        print("Running basic approximation...")
        results['basic'] = solver.approx_mdrdp_basic()
        
        print("Running optimized approximation...")
        results['optimized'] = solver.approx_mdrdp_optimized()
        
        print("Running greedy...")
        results['greedy'] = solver.greedy_mdrdp()
        
        # Exact solver for small graphs
        if self.G.number_of_nodes() <= 12:
            print("Running exact solver...")
            exact_solver = ExactMDRDPSolver(self.G)
            results['exact'] = exact_solver.solve_exact(max_time=30)
        
        # ILP solvers
        if include_ilp:
            ilp_solver = ILPSolver(self.G)
            
            print("Running ILP (PuLP)...")
            pulp_result = ilp_solver.solve_with_pulp(time_limit=300)
            if pulp_result and pulp_result['status'] == 'optimal':
                results['ilp_pulp'] = pulp_result
        
        # Heuristics
        if include_heuristics:
            print("Running local search...")
            ls_solver = LocalSearchSolver(self.G)
            results['local_search'] = ls_solver.solve(max_iterations=500)
            
            print("Running simulated annealing...")
            sa_solver = SimulatedAnnealingSolver(self.G)
            results['simulated_annealing'] = sa_solver.solve(
                initial_temp=50, max_iterations=2000
            )
            
            # Only for smaller graphs due to time
            if self.G.number_of_nodes() <= 30:
                print("Running genetic algorithm...")
                ga_solver = GeneticAlgorithmSolver(self.G)
                results['genetic'] = ga_solver.solve(
                    population_size=30, generations=50
                )
        
        return results


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("Advanced MDRDP Solvers Testing")
    print("="*60)
    
    # Test graph
    G = nx.karate_club_graph()
    print(f"Testing on Karate Club graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    benchmark = ComprehensiveBenchmark(G)
    results = benchmark.run_all(include_ilp=True, include_heuristics=True)
    
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    
    for name, result in results.items():
        if isinstance(result, dict):
            weight = result.get('weight', 'N/A')
            time_taken = result.get('time', result.get('computation_time', 0))
            print(f"{name:20s}: Weight = {weight:5}, Time = {time_taken:.4f}s")
        else:
            print(f"{name:20s}: Weight = {result.weight:5}, Time = {result.computation_time:.4f}s")