"""Fix 4: relations are not cut. Ranking is by board distance and evidence;
frequency is a reading, never a truncation rule."""
import semantic_board_chain as board
from order_v2 import ChainGraph

def rank_relations(graph, unit, limit=None):
    edges = list(graph._index.get(unit, ()))
    def key(e):
        pa, pb = board.locate(e.source), board.locate(e.target)
        dist = board.distance(pa, pb) if pa and pb else 9.0
        evidence = len(e.provenance)
        return (dist, -evidence, -e.strength)
    ranked = sorted(edges, key=key)
    return ranked[:limit] if limit else ranked  # limit is a view, data stays

def relation_report(graph, unit):
    ranked = rank_relations(graph, unit)
    return {"unit": unit, "total_relations": len(ranked),
            "cut": 0,
            "top": [(e.target, e.relation, e.strength, e.provenance)
                    for e in ranked[:5]]}

if __name__ == "__main__":
    g = ChainGraph()
    for i in range(20):
        g.add("混沌", "next", f"候補{i}", strength=1.0, provenance=(f"s{i}",))
    g.add("混沌", "next", "競技", strength=0.1, provenance=("src",))
    rep = relation_report(g, "混沌")
    assert rep["total_relations"] == 21 and rep["cut"] == 0
    assert rep["top"][0][0] == "競技"  # near on board beats frequent
    print("fix4 PASS", rep)
