"""Explicit lightweight retrieval for protocol tests. Production can inject GraphRAGRetriever into RobotRuntime."""
class RecentRetriever:
    class Hit:
        def __init__(self, fid): self.fact_id = fid
    def index(self, graph): self.g = graph
    def search(self, query, now, k):
        facts = sorted((f for f in self.g.facts.values() if f.valid_to is None), key=lambda f: f.valid_from, reverse=True)[:k]
        return [self.Hit(f.id) for f in facts]
