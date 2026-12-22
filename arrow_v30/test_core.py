import json
import tempfile
import unittest
from pathlib import Path
from arrow.core import Ref
from arrow_v30.core import Graph
from arrow_v30.parser import observe,parse,Unresolved
from arrow_v30.bridge import capture,append
from particle_power.core import ParticlePower
from tns.core import TrueNameSystem


class V30Tests(unittest.TestCase):
    def setUp(self):
        self.g=Graph()
        self.a,self.b,self.c,self.d=map(lambda x:Ref("concept",x),"ABCD")

    def activate(self):
        self.g.enabled=True
        return self.g

    def test_disabled(self):
        with self.assertRaises(RuntimeError):
            self.g.add(self.a,self.b)

    def test_four_observers(self):
        g=self.activate()
        d=observe(g,"D→(C→(A→(B→C)))")
        row=g.get(d.root)
        for label in "DCA":
            self.assertTrue(row.source.id.endswith(":"+label))
            row=g.get(row.target)
        self.assertTrue(row.source.id.endswith(":B"))
        self.assertTrue(row.target.id.endswith(":C"))
        self.assertEqual(len(g.arrows()),4)

    def test_left_group(self):
        g=self.activate()
        d=observe(g,"(A→B)→C")
        self.assertEqual(g.get(d.root).source.kind,"arrow")

    def test_chain_and_plain_unresolved(self):
        g=self.activate()
        for raw in ("A→B→C","Hello, what do you do?", "(A→B"):
            d=observe(g,raw)
            self.assertIsNone(d.root)
            self.assertEqual(g.export()["events"][-1]["metadata"]["raw"],raw)
        self.assertEqual(g.arrows(),())

    def test_no_cross_document_identity(self):
        g=self.activate()
        a=observe(g,"A→B"); b=observe(g,"A→B")
        self.assertNotEqual(g.get(a.root).source,g.get(b.root).source)

    def test_direction_and_relation_types(self):
        g=self.activate()
        p=g.add(self.a,self.b,kind="observe",metadata={"observer":"C"})
        q=g.add(self.a,self.b,kind="intervene",metadata={"observer":"D"})
        r=g.add(self.b,self.a,kind="observe")
        self.assertEqual(len(g.arrows(source=self.a)),2)
        self.assertNotEqual(g.get(p).kind,g.get(q).kind)
        self.assertNotEqual(p,r)

    def test_cycles_and_atomic_batch(self):
        g=self.activate()
        a,b=Ref("arrow","a"),Ref("arrow","b")
        g.add_batch(arrows=[dict(id="a",source=self.a,target=b),
                            dict(id="b",source=self.b,target=a)])
        self.assertEqual(g.get(a).target,b)
        before=g.export()
        with self.assertRaises(KeyError):
            g.add_batch(arrows=[dict(id="c",source=self.c,target=Ref("arrow","missing"))])
        self.assertEqual(g.export(),before)

    def test_group_views_do_not_change_base(self):
        g=self.activate()
        r=g.add(self.a,self.b)
        v=g.view([g.group([self.a,self.b]),g.group([self.c,self.d])])
        w=g.view([g.group([self.a,self.c]),g.group([self.b,self.d])])
        self.assertTrue(g.classify(r,v)["shared_groups"])
        self.assertFalse(g.classify(r,w)["shared_groups"])
        self.assertEqual(len(g.arrows()),1)

    def test_composition_is_not_automatic_entailment(self):
        g=self.activate()
        a=g.add(self.a,self.b,kind="observe")
        b=g.add(self.b,self.c,kind="intervene")
        p=g.path([a,b],conditions={"intersection":[]})
        self.assertEqual(p["metadata"]["endpoint_matches"],[True])
        self.assertEqual(p["metadata"]["semantic_status"],"unconfirmed")
        self.assertEqual(len(g.arrows()),2)

    def test_outer_bridge(self):
        g=self.activate()
        p=g.propose_bridge(self.a,self.d,proposal={"idea":"new path"})
        self.assertEqual(p["type"],"bridge-candidate")
        self.assertFalse(g.arrows())

    def test_immutable_metadata(self):
        g=self.activate(); source={"values":[1,2]}
        r=g.add(self.a,self.b,metadata=source);source["values"].append(3)
        self.assertEqual(g.get(r).export()["metadata"],{"values":[1,2]})

    def test_tns_and_pcs(self):
        g=self.activate(); tns=TrueNameSystem("mate",object())
        tns.set_enabled(True)
        d=observe(g,"A→B",origin_frame=tns.frame(meaning_subject="A"))
        p=ParticlePower(g);p.enabled=True
        x=p.observe(language="ja",text="を",span=(0,1),arrow=d.root,provenance="test")
        self.assertEqual(x.arrow,d.root)
        self.assertEqual(g.get(d.root).export()["metadata"]["origin"]["meaning_subject"],"A")
        self.assertIsNone(tns.snapshot().true_name)

    def test_append_preserves_raw(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"events.jsonl"
            for s in ("A→(B→C)","unknown"):
                append(p,capture(s))
            lines=[json.loads(x) for x in p.read_text().splitlines()]
        self.assertEqual([x["document"]["raw"] for x in lines],["A→(B→C)","unknown"])


if __name__ == "__main__":
    unittest.main()
