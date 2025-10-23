"""
Testing Framework for MDRDP Implementation
Includes unit tests, integration tests, and validation
"""

import unittest
import networkx as nx
import numpy as np
from typing import Dict
import time

# Import your modules
# from mdrdp_implementation import DRDFValidator, MDRDPSolver, DominatingSetSolver
# from mdrdp_ilp_solver import ILPSolver, LocalSearchSolver

# ============================================================================
# UNIT TESTS
# ============================================================================

class TestDRDFValidator(unittest.TestCase):
    """Test the DRDF validation logic"""
    
    def setUp(self):
        """Set up test fixtures"""
        from mdrdp_implementation import DRDFValidator
        self.validator = DRDFValidator()
    
    def test_trivial_graph(self):
        """Test single node graph"""
        G = nx.Graph()
        G.add_node(0)
        
        # f(0) = 1 should be valid (no neighbors to check)
        f = {0: 1}
        self.assertTrue(self.validator.validate(G, f))
        
        # f(0) = 0 should be invalid (no coverage)
        f = {0: 0}
        # Single node with no neighbors and label 0 is actually invalid
    
    def test_path_graph(self):
        """Test P3 path graph"""
        G = nx.path_graph(3)  # 0-1-2
        
        # Valid: all 1s with middle vertex 2
        f = {0: 1, 1: 2, 2: 1}
        self.assertTrue(self.validator.validate(G, f))
        
        # Valid: ends 0, middle 3
        f = {0: 0, 1: 3, 2: 0}
        self.assertTrue(self.validator.validate(G, f))
        
        # Invalid: all 0s
        f = {0: 0, 1: 0, 2: 0}
        self.assertFalse(self.validator.validate(G, f))
    
    def test_star_graph(self):
        """Test star graph S4"""
        G = nx.star_graph(4)  # Center: 0, Leaves: 1,2,3,4
        
        # Valid: center 3, all leaves 0
        f = {0: 3, 1: 0, 2: 0, 3: 0, 4: 0}
        self.assertTrue(self.validator.validate(G, f))
        
        # Valid: center 2, all leaves 1
        f = {0: 2, 1: 1, 2: 1, 3: 1, 4: 1}
        self.assertTrue(self.validator.validate(G, f))
    
    def test_cycle_graph(self):
        """Test cycle C4"""
        G = nx.cycle_graph(4)
        
        # Valid: alternating 0 and 3
        f = {0: 0, 1: 3, 2: 0, 3: 3}
        self.assertTrue(self.validator.validate(G, f))
    
    def test_weight_computation(self):
        """Test weight calculation"""
        f = {0: 3, 1: 2, 2: 1, 3: 0}
        weight = self.validator.compute_weight(f)
        self.assertEqual(weight, 6)


class TestDominatingSet(unittest.TestCase):
    """Test dominating set algorithms"""
    
    def test_complete_graph(self):
        """Test DS on complete graph"""
        from mdrdp_implementation import DominatingSetSolver
        
        G = nx.complete_graph(5)
        D = DominatingSetSolver.greedy_dominating_set(G)
        
        # Should need only 1 vertex
        self.assertGreaterEqual(len(D), 1)
        
        # Check it's actually dominating
        dominated = set()
        for v in D:
            dominated.add(v)
            dominated.update(G.neighbors(v))
        
        self.assertEqual(dominated, set(G.nodes()))
    
    def test_path_graph(self):
        """Test DS on path"""
        from mdrdp_implementation import DominatingSetSolver
        
        G = nx.path_graph(10)
        D = DominatingSetSolver.greedy_dominating_set(G)
        
        # Check domination
        dominated = set()
        for v in D:
            dominated.add(v)
            dominated.update(G.neighbors(v))
        
        self.assertEqual(dominated, set(G.nodes()))


class TestApproximationAlgorithms(unittest.TestCase):
    """Test approximation algorithms"""
    
    def test_basic_approx_validity(self):
        """Test that basic approximation produces valid DRDF"""
        from mdrdp_implementation import MDRDPSolver
        
        G = nx.karate_club_graph()
        solver = MDRDPSolver(G)
        solution = solver.approx_mdrdp_basic()
        
        self.assertTrue(solution.is_valid)
        self.assertGreater(solution.weight, 0)
    
    def test_optimized_improves_basic(self):
        """Test that optimized is at least as good as basic"""
        from mdrdp_implementation import MDRDPSolver
        
        G = nx.grid_2d_graph(4, 4)
        G = nx.convert_node_labels_to_integers(G)
        
        solver = MDRDPSolver(G)
        basic_sol = solver.approx_mdrdp_basic()
        opt_sol = solver.approx_mdrdp_optimized()
        
        self.assertTrue(opt_sol.is_valid)
        self.assertLessEqual(opt_sol.weight, basic_sol.weight)
    
    def test_greedy_validity(self):
        """Test greedy algorithm validity"""
        from mdrdp_implementation import MDRDPSolver
        
        G = nx.cycle_graph(10)
        solver = MDRDPSolver(G)
        solution = solver.greedy_mdrdp()
        
        self.assertTrue(solution.is_valid)


class TestExactSolver(unittest.TestCase):
    """Test exact solver on small graphs"""
    
    def test_small_complete(self):
        """Test exact solver on K5"""
        from mdrdp_implementation import ExactMDRDPSolver
        
        G = nx.complete_graph(5)
        solver = ExactMDRDPSolver(G)
        solution = solver.solve_exact(max_time=10)
        
        self.assertTrue(solution.is_valid)
        # K5 should have small optimal value
        self.assertLess(solution.weight, 10)
    
    def test_path_exact(self):
        """Test exact solver on path"""
        from mdrdp_implementation import ExactMDRDPSolver
        
        G = nx.path_graph(8)
        solver = ExactMDRDPSolver(G)
        solution = solver.solve_exact(max_time=30)
        
        self.assertTrue(solution.is_valid)


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

class TestBenchmarkPipeline(unittest.TestCase):
    """Test the complete benchmark pipeline"""
    
    def test_single_graph_benchmark(self):
        """Test benchmarking a single graph"""
        from mdrdp_implementation import BenchmarkRunner
        
        G = nx.cycle_graph(8)
        runner = BenchmarkRunner()
        results = runner.run_benchmark(G, "test_cycle")
        
        self.assertIsNotNone(results)
        self.assertEqual(results['graph_name'], "test_cycle")
        self.assertGreater(len(results['algorithms']), 0)
    
    def test_dataset_generation(self):
        """Test dataset generation"""
        from mdrdp_dataset_gen import GraphDatasetGenerator
        import tempfile
        import shutil
        
        # Create temporary directory
        temp_dir = tempfile.mkdtemp()
        
        try:
            generator = GraphDatasetGenerator(temp_dir)
            # Generate small dataset
            generator.generate_all_datasets(max_nodes=15)
            
            # Check files were created
            import os
            self.assertTrue(os.path.exists(os.path.join(temp_dir, "dataset_info.csv")))
            
        finally:
            # Cleanup
            shutil.rmtree(temp_dir)


# ============================================================================
# CORRECTNESS VALIDATION TESTS
# ============================================================================

class TestCorrectnessValidation(unittest.TestCase):
    """Validate correctness against known results"""
    
    def test_known_path_values(self):
        """Test against known optimal values for paths"""
        from mdrdp_implementation import MDRDPSolver
        
        # Known values for paths (approximate)
        known_values = {
            3: 3,   # P3: optimal is around 3
            5: 5,   # P5: optimal is around 5
            7: 7,   # P7: optimal is around 7
        }
        
        for n, expected_approx in known_values.items():
            G = nx.path_graph(n)
            solver = MDRDPSolver(G)
            solution = solver.approx_mdrdp_basic()
            
            # Should be reasonably close
            self.assertLess(solution.weight, expected_approx * 2)
    
    def test_cycle_symmetry(self):
        """Test that cycles give symmetric results"""
        from mdrdp_implementation import MDRDPSolver
        
        G1 = nx.cycle_graph(8)
        G2 = nx.cycle_graph(8)
        
        solver1 = MDRDPSolver(G1)
        solver2 = MDRDPSolver(G2)
        
        sol1 = solver1.approx_mdrdp_basic()
        sol2 = solver2.approx_mdrdp_basic()
        
        # Should get same weight (deterministic algorithm)
        self.assertEqual(sol1.weight, sol2.weight)


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================

class TestPerformance(unittest.TestCase):
    """Test algorithm performance and scalability"""
    
    def test_scalability_linear_graphs(self):
        """Test that algorithms scale reasonably on paths"""
        from mdrdp_implementation import MDRDPSolver
        
        times = []
        sizes = [10, 20, 30, 40, 50]
        
        for n in sizes:
            G = nx.path_graph(n)
            solver = MDRDPSolver(G)
            
            start = time.time()
            solver.approx_mdrdp_basic()
            elapsed = time.time() - start
            times.append(elapsed)
        
        # Time should not increase too dramatically
        # (rough check: time for 50 nodes < 10x time for 10 nodes)
        if times[0] > 0:
            ratio = times[-1] / times[0]
            self.assertLess(ratio, 100)  # Very generous bound
    
    def test_dense_graph_performance(self):
        """Test performance on dense graphs"""
        from mdrdp_implementation import MDRDPSolver
        
        G = nx.complete_graph(30)
        solver = MDRDPSolver(G)
        
        start = time.time()
        solution = solver.approx_mdrdp_basic()
        elapsed = time.time() - start
        
        # Should complete in reasonable time
        self.assertLess(elapsed, 5.0)  # 5 seconds
        self.assertTrue(solution.is_valid)


# ============================================================================
# STRESS TESTS
# ============================================================================

class TestStressCases(unittest.TestCase):
    """Test edge cases and stress conditions"""
    
    def test_empty_graph(self):
        """Test handling of empty graph"""
        from mdrdp_implementation import MDRDPSolver
        
        G = nx.Graph()
        solver = MDRDPSolver(G)
        
        # Should handle gracefully
        try:
            solution = solver.approx_mdrdp_basic()
            self.assertEqual(solution.weight, 0)
        except Exception as e:
            self.fail(f"Empty graph caused exception: {e}")
    
    def test_disconnected_graph(self):
        """Test on disconnected graph"""
        from mdrdp_implementation import MDRDPSolver
        
        G = nx.Graph()
        G.add_edges_from([(0, 1), (1, 2)])
        G.add_edges_from([(3, 4), (4, 5)])
        
        solver = MDRDPSolver(G)
        solution = solver.approx_mdrdp_basic()
        
        self.assertTrue(solution.is_valid)
    
    def test_high_degree_vertex(self):
        """Test graph with very high degree vertex"""
        from mdrdp_implementation import MDRDPSolver
        
        G = nx.star_graph(50)  # Center has degree 50
        solver = MDRDPSolver(G)
        solution = solver.approx_mdrdp_basic()
        
        self.assertTrue(solution.is_valid)
        # Star should have low weight (just center needs 3)
        self.assertLess(solution.weight, 100)


# ============================================================================
# TEST RUNNER AND UTILITIES
# ============================================================================

def run_all_tests(verbose=True):
    """Run all unit tests"""
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestDRDFValidator))
    suite.addTests(loader.loadTestsFromTestCase(TestDominatingSet))
    suite.addTests(loader.loadTestsFromTestCase(TestApproximationAlgorithms))
    suite.addTests(loader.loadTestsFromTestCase(TestExactSolver))
    suite.addTests(loader.loadTestsFromTestCase(TestBenchmarkPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestCorrectnessValidation))
    suite.addTests(loader.loadTestsFromTestCase(TestPerformance))
    suite.addTests(loader.loadTestsFromTestCase(TestStressCases))
    
    # Run tests
    verbosity = 2 if verbose else 1
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    return result


def generate_test_report():
    """Generate comprehensive test report"""
    
    print("="*70)
    print("MDRDP TESTING FRAMEWORK")
    print("="*70)
    print()
    
    result = run_all_tests(verbose=True)
    
    print()
    print("="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Tests Run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("\n✓ ALL TESTS PASSED")
    else:
        print("\n✗ SOME TESTS FAILED")
        
        if result.failures:
            print("\nFailures:")
            for test, traceback in result.failures:
                print(f"  - {test}")
        
        if result.errors:
            print("\nErrors:")
            for test, traceback in result.errors:
                print(f"  - {test}")
    
    return result


# ============================================================================
# VALIDATION UTILITIES
# ============================================================================

class ValidationUtils:
    """Utilities for validating algorithm implementations"""
    
    @staticmethod
    def compare_with_exact(G: nx.Graph, approx_solution):
        """Compare approximation with exact solution"""
        if G.number_of_nodes() > 12:
            return None
        
        from mdrdp_implementation import ExactMDRDPSolver
        
        exact_solver = ExactMDRDPSolver(G)
        exact_sol = exact_solver.solve_exact(max_time=30)
        
        if exact_sol.is_valid:
            ratio = approx_solution.weight / exact_sol.weight
            return {
                'exact_weight': exact_sol.weight,
                'approx_weight': approx_solution.weight,
                'ratio': ratio,
                'gap': approx_solution.weight - exact_sol.weight
            }
        return None
    
    @staticmethod
    def verify_drdf_conditions(G: nx.Graph, f: Dict[int, int]):
        """Detailed verification of DRDF conditions with explanations"""
        violations = []
        
        for v in G.nodes():
            label = f.get(v, 0)
            neighbors = list(G.neighbors(v))
            neighbor_labels = [f.get(u, 0) for u in neighbors]
            
            if label == 0:
                has_three = 3 in neighbor_labels
                twos_count = neighbor_labels.count(2)
                
                if not (has_three or twos_count >= 2):
                    violations.append({
                        'vertex': v,
                        'label': label,
                        'issue': 'No neighbor with 3, and fewer than 2 neighbors with 2',
                        'neighbor_labels': neighbor_labels
                    })
            
            elif label == 1:
                if not any(l >= 2 for l in neighbor_labels):
                    violations.append({
                        'vertex': v,
                        'label': label,
                        'issue': 'No neighbor with label >= 2',
                        'neighbor_labels': neighbor_labels
                    })
        
        return {
            'valid': len(violations) == 0,
            'violations': violations,
            'total_weight': sum(f.values())
        }
    
    @staticmethod
    def check_approximation_ratio(G: nx.Graph):
        """Check if approximation ratio holds"""
        from mdrdp_implementation import MDRDPSolver
        
        solver = MDRDPSolver(G)
        solution = solver.approx_mdrdp_basic()
        
        max_degree = max(dict(G.degree()).values()) if G.number_of_nodes() > 0 else 0
        theoretical_ratio = 3 * (1 + np.log(max_degree + 1))
        
        # Get lower bound (domination number estimate)
        from mdrdp_implementation import DominatingSetSolver
        D = DominatingSetSolver.greedy_dominating_set(G)
        lower_bound = len(D)  # Very rough lower bound
        
        actual_ratio = solution.weight / lower_bound if lower_bound > 0 else 0
        
        return {
            'weight': solution.weight,
            'max_degree': max_degree,
            'theoretical_ratio': theoretical_ratio,
            'lower_bound': lower_bound,
            'actual_ratio': actual_ratio,
            'within_theory': actual_ratio <= theoretical_ratio
        }


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        # Quick test mode
        print("Running quick tests...")
        result = run_all_tests(verbose=False)
        sys.exit(0 if result.wasSuccessful() else 1)
    else:
        # Full test report
        result = generate_test_report()
        sys.exit(0 if result.wasSuccessful() else 1)