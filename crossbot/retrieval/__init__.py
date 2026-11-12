from .base import Retriever, Hit
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever, TemporalRetriever, RecencyRetriever, REGISTRY
from .graphrag import GraphRAGRetriever
REGISTRY["graphrag"] = GraphRAGRetriever
REGISTRY["graphrag_notemporal"] = lambda **kw: GraphRAGRetriever(temporal=False, **kw)
