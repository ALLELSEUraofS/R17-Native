"""Fix 2: subject frame as structure; the 14-dim vector is only a projection."""
from dataclasses import dataclass, field, asdict
import hashlib

@dataclass
class SubjectFrame:
    subject: str
    target: str = ""
    purpose: str = ""
    scope: str = ""
    authority: str = ""
    standpoint: str = ""
    history: list = field(default_factory=list)
    def project14(self):
        """Lossy view for components that need a vector. The frame remains
        the original; this never replaces it."""
        vec = [0.0] * 14
        for i, key in enumerate(("subject", "target", "purpose", "scope",
                                 "authority", "standpoint")):
            val = getattr(self, key)
            if val:
                h = int(hashlib.sha256(val.encode()).hexdigest()[:8], 16)
                vec[i] = 1.0
                vec[6 + (h % 8)] += ((h % 1000) / 1000.0 - 0.5)
        return vec
    def projection_loss(self):
        return {"kept_in_frame": [k for k, v in asdict(self).items() if v],
                "in_projection": "presence + hash spread only",
                "lost_in_projection": ["wording", "history", "relations between fields"]}
    def move(self, **changes):
        old = asdict(self)
        for k, v in changes.items():
            setattr(self, k, v)
        self.history.append({"from": {k: old[k] for k in changes}, "to": changes})
        return self

if __name__ == "__main__":
    f = SubjectFrame("allelse", target="deg17", purpose="育成",
                     scope="R17", authority="author", standpoint="作者")
    assert len(f.project14()) == 14
    f.move(standpoint="外交相手")
    assert f.history and f.standpoint == "外交相手"
    print("fix2 PASS", f.projection_loss())
