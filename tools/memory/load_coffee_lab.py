"""Import the coffee-lab semantic map into Neo4j memory as authored priors (source='layout'), then print the demo query.

    .venv_crossbot/bin/python tools/memory/load_coffee_lab.py                       # live store, namespace 'shared'
    .venv_crossbot/bin/python tools/memory/load_coffee_lab.py --env ~/.config/crossbot/neo4j-test.env --ns test:layout
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from crossbot.memory.store_neo4j import Neo4jStore
from crossbot.memory.graph import MemoryGraph
from crossbot.memory.layout import load_semantic_map, DEMO_QUERY

ap = argparse.ArgumentParser()
ap.add_argument("--env", default=None, help="Neo4j env file (default: live ~/.config/crossbot/neo4j.env)")
ap.add_argument("--ns", default="shared")
ap.add_argument("--map", default=os.path.join(os.path.dirname(__file__), "..", "..", "envs", "coffee_lab", "maps", "coffee_lab_semantic.json"))
a = ap.parse_args()
st = Neo4jStore.from_env(a.env)
g = MemoryGraph(st, a.ns)
print(json.dumps(load_semantic_map(g, os.path.abspath(a.map))))
for r in st.run(DEMO_QUERY, ns=a.ns):
    print(json.dumps(r))
st.close()
