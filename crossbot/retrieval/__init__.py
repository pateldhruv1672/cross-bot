from .base import Retriever, Hit
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever, TemporalRetriever, RecencyRetriever, REGISTRY
from .graphrag import GraphRAGRetriever
REGISTRY["graphrag"] = GraphRAGRetriever
REGISTRY["graphrag_notemporal"] = lambda **kw: GraphRAGRetriever(temporal=False, **kw)

def _register_neo4j():
    """Neo4j-backed retrievers (need the neo4j driver; imported lazily so in-memory use has no driver dependency)."""
    try:
        from .neo4j_retrievers import REGISTRY_N4J
    except ImportError:
        return
    REGISTRY.update(REGISTRY_N4J)


_register_neo4j()
