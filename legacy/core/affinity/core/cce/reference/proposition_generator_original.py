from typing import List, Tuple

import random

class PropositionGenerator:

    def __init__(self):
        self.particle_templates = {
            "used_for": [
                "{subject}{particle}{object}は{perspective}にとって重要だ",
                "{perspective}視点では、{subject}{particle}{object}が主軸になる",
                "{subject}{particle}{object}という関係が{perspective}を支えている",
            ],
            "opposite": [
                "{subject}{particle}{object}ではなく、むしろ{reverse}である",
                "{perspective}では{subject}{particle}{object}の逆が真実味を持つ",
            ],
            # 他のrelationタイプも追加可能
        }

    def generate(self, node: ConceptNode, perspective: str = None, num: int = 3) -> List[str]:
        if perspective is None and node.perspectives:
            perspective = random.choice(node.perspectives)

        propositions = []

        for rel in node.relations:
            # rel = (perspective, rel_type, target, weight)
            if len(rel) >= 3 and (perspective is None or rel[0] == perspective):
                rel_type = rel[1]
                target = rel[2]
                templates = self.particle_templates.get(rel_type, ["{subject}{particle}{object}"])

                for tmpl in templates[:num]:
                    # 助詞スロット簡易マッピング
                    particle = "を" if rel_type == "used_for" else "と"
                    prop = tmpl.format(
                        subject=node.name,
                        particle=particle,
                        object=target,
                        perspective=perspective or "一般"
                    )
                    propositions.append(prop)

        return propositions
