import json
import networkx as nx
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

@dataclass
class ConceptNode:
    id: str
    name: str
    type: str = "concept"
    
    # 認識軸（誰の視点か）
    perspectives: List[str] = field(default_factory=list)
    # 例: ["消費側", "生産側", "保存側"]
    
    # ベクトル方向（始点/終点/保存点）
    directions: List[str] = field(default_factory=list)
    # 例: ["始点", "終点", "保存点"]
    
    # 助詞スロット（関係の種類）
    particles: List[str] = field(default_factory=list)
    # 例: ["が", "を", "に", "から", "で", "は"]
    
    # Torsor的関係（差分・方向で保存）
    relations: List[Tuple] = field(default_factory=list)
    
    # A/逆A境界ペア
    boundaries: List[Tuple[str, str]] = field(default_factory=list)

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "perspectives": self.perspectives,
            "directions": self.directions,
            "particles": self.particles,
            "relations": self.relations,
            "boundaries": self.boundaries,
        }


# ── サンプル定義 ──────────────────────────

inventory = ConceptNode(
    id="inventory",
    name="在庫",
    perspectives=["消費側", "生産側", "保存側"],
    directions=["始点", "終点", "保存点"],
    particles=["が", "を", "に", "から", "で"],
    relations=[
        ("消費側", "used_for", "販売",    0.9),
        ("生産側", "used_for", "製造原料", 0.8),
        ("保存側", "used_for", "資産",    0.7),
    ],
    boundaries=[
        ("消費価格", "生産コスト"),
        ("枯渇リスク", "過剰リスク"),
    ]
)


# ── グラフ構築 ────────────────────────────

G = nx.DiGraph()

def add_node(G, node: ConceptNode):
    G.add_node(node.id, **node.to_dict())

def add_relations(G, node: ConceptNode):
    for (perspective, rel_type, target, weight) in node.relations:
        G.add_edge(
            node.id, target,
            relation=rel_type,
            perspective=perspective,
            weight=weight
        )

add_node(G, inventory)
add_relations(G, inventory)

# ── 視点フィルタ検索 ──────────────────────

def search_by_perspective(G, node_id: str, perspective: str):
    """指定視点のエッジだけ返す"""
    edges = G.edges(node_id, data=True)
    return [
        (u, v, d) for u, v, d in edges
        if d.get("perspective") == perspective
    ]

# 動作確認
print("=== 消費側から見た在庫 ===")
for u, v, d in search_by_perspective(G, "inventory", "消費側"):
    print(f"  {u} --[{d['relation']}]--> {v}  (weight={d['weight']})")

print("\n=== 生産側から見た在庫 ===")
for u, v, d in search_by_perspective(G, "inventory", "生産側"):
    print(f"  {u} --[{d['relation']}]--> {v}  (weight={d['weight']})")
