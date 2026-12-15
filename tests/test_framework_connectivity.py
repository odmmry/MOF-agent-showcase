import unittest

from pymatgen.analysis.graphs import StructureGraph
from pymatgen.core import Lattice, Structure

from scripts.audit_framework_connectivity import compare_methods, summarize_graph


class FrameworkConnectivityTests(unittest.TestCase):
    def test_disconnected_carbon_does_not_make_an_inorganic_chain_a_framework(self):
        structure = Structure(Lattice.cubic(10), ["Cu", "O", "C", "Cu"],
                              [[0, 0, 0], [0, 0, 0.2], [0.5, 0.5, 0.5], [0.5, 0.5, 0.7]])
        graph = StructureGraph.from_empty_graph(structure)
        graph.add_edge(0, 1, from_jimage=(0, 0, 0), to_jimage=(0, 0, 0))
        graph.add_edge(0, 1, from_jimage=(0, 0, 0), to_jimage=(0, 0, 1))
        graph.add_edge(2, 3, from_jimage=(0, 0, 0), to_jimage=(0, 0, 0))
        result = summarize_graph(graph)
        self.assertEqual(result["components_by_dimension"], {0: 1, 1: 1})
        self.assertEqual(result["maximum_metal_and_carbon_component_dimension"], 0)

    def test_disagreement_and_failed_graph_cannot_become_conclusive_dimensions(self):
        a = {"status": "success", "maximum_metal_and_carbon_component_dimension": 2}
        b = dict(a, maximum_metal_and_carbon_component_dimension=3)
        self.assertEqual(compare_methods({"A": a, "B": b}), "dimensionality_disagreement")
        self.assertEqual(compare_methods({"A": a, "B": {"status": "failed"}}), "method_incomplete")
