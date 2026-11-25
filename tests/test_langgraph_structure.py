"""Static graph-contract tests. Runtime graph tests in test_benchmark require real LangGraph."""
import ast
import unittest
from pathlib import Path


class LangGraphStructureTests(unittest.TestCase):
    def test_real_langgraph_import_and_graph_compilation(self):
        path = Path(__file__).resolve().parent.parent / 'cogport/langgraph_agent.py'
        tree = ast.parse(path.read_text())
        source = path.read_text()
        self.assertIn('from langgraph.graph import StateGraph, START, END', source)
        self.assertIn('builder = StateGraph(AgentState)', source)
        self.assertIn('builder.compile(checkpointer=', source)
        self.assertIn('builder.add_conditional_edges', source)
        self.assertIn('from langgraph.checkpoint.memory import InMemorySaver', source)
        self.assertIn('LangGraph is REQUIRED', source)

    def test_benchmark_invokes_real_graph(self):
        path = Path(__file__).resolve().parent.parent / 'cogport/benchmark.py'
        source = path.read_text()
        self.assertIn('graph = build_graph(', source)
        self.assertIn('graph.invoke(', source)


if __name__ == '__main__':
    unittest.main()
