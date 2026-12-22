import pathlib
import importlib.util
import tempfile
import unittest
import numpy as np
import r17_reasoning09a as r
from tns.core import TrueNameSystem

class ReasoningTests(unittest.TestCase):
    def test_gate_exact_threshold_and_persistence(self):
        x = r.LossGate()
        for step in range(1, 21):
            self.assertFalse(x.observe(4.0, step))
        self.assertTrue(x.observe(3.9, 21))
        self.assertTrue(x.enabled())
        self.assertFalse(x.enabled("off"))
        y = r.LossGate(x.export())
        self.assertEqual(x.export(), y.export())
        self.assertFalse(r.LossGate(x.export(), threshold=3.0).enabled())

    def test_old_checkpoint_and_forced_modes(self):
        x = r.LossGate()
        self.assertFalse(x.enabled())
        self.assertTrue(x.enabled("on"))
        self.assertFalse(x.enabled("off"))
        self.assertFalse(x.observe(float("nan"), 1))

    def test_direction_is_not_collapsed(self):
        right = r.structure("A→(B→C)")
        left = r.structure("(A→B)→C")
        self.assertNotEqual(r.features(right), r.features(left))
        self.assertEqual(len(right["graph"]["arrows"]), 2)
        self.assertEqual(len(left["graph"]["arrows"]), 2)

    def test_candidate_not_entailment(self):
        p = r.structure("(A→B)→(B→C)")
        paths = [e for e in p["graph"]["events"] if e["type"]=="composition-candidate"]
        self.assertTrue(paths)
        self.assertTrue(all(e["metadata"]["semantic_status"]=="unconfirmed" for e in paths))
        self.assertEqual(len(p["graph"]["arrows"]), 3)

    def test_tns_pcs_are_explicit_and_independent(self):
        t = TrueNameSystem("test-identity", object())
        t.set_enabled(True)
        p = r.structure("A→B", origin_frame=t.frame(meaning_subject="A"), bindings=[
            dict(language="ja", text="を", span=(0,1), provenance="synthetic-test", bind_root=True)])
        self.assertIsNone(t.snapshot().true_name)
        self.assertEqual(p["tns_frame"]["meaning_subject"], "A")
        self.assertEqual(p["pcs"]["observations"][0]["surface"], "を")
        self.assertFalse(r.structure("unknown")["pcs"]["observations"])

    def test_segment_roles_not_labels(self):
        p = r.structure("A→B\nC", segments=(("received-input","A→B"),("native-generated-prefix","C")))
        self.assertEqual(len(p["graph"]["arrows"]), 1)
        self.assertEqual([x["role"] for x in p["segment_roles"]], ["received-input","native-generated-prefix"])

    def test_actual_cce_bridge_and_intermediate_callback(self):
        class Bridge:
            def observe(self, prefix, affinity, dialogue):
                return np.array([affinity, dialogue]+[0]*12), []
        with tempfile.TemporaryDirectory() as td:
            x = r.IntermediateReasoner(Bridge(), td, stride=2)
            self.assertIsNone(x.generation_callback("A→B", StubVocab())([9]))
            res = x.generation_callback("A→B", StubVocab())([9,10])
            self.assertEqual(len(res[2]), len(r.FEATURE_KEYS))
            self.assertEqual(len(x.last["graph"]["arrows"]), 1)
            self.assertIn("active_cce", x.last["cce"])
            self.assertTrue((pathlib.Path(td)/"reasoning-09a.jsonl").exists())

    def test_cpu_structural_adapter_learns_and_keeps_old_path(self):
        import native as n
        v = n.Vocab(n.SPECIAL+n.BYTES)
        graph = n.RelationGraph(v)
        ids, weights = graph.compile()
        m = n.Native(v, ids, weights, dim=8, hidden=8)
        x = np.array([v.encode("a")], dtype=np.int32).reshape(1,1)
        y = np.array([v.encode("b")], dtype=np.int32).reshape(1,1)
        frame = np.zeros((1, n.F), dtype=np.float32)
        mask = np.ones((1,1), dtype=np.float32)
        m.train_batch(x,y,mask,frame,0.001)
        self.assertEqual(float(np.linalg.norm(m.p["R09_in"])), 0.0)
        feat = np.array(r.features(r.structure("A→(B→C)")), np.float32).reshape(1,1,-1)
        m.train_batch(x,y,mask,frame,0.001,structures=feat)
        self.assertGreater(float(np.linalg.norm(m.p["R09_in"])), 0.0)
        h,g,field=m.zero(1)
        anchor=np.zeros((1,n.sb.N),np.float32)
        a=m.forward(x[:,0],frame,h,g,field,anchor)[0]
        b=m.forward(x[:,0],frame,h,g,field,anchor,structure=feat[:,0])[0]
        self.assertFalse(np.array_equal(a,b))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_torch_device_paths_simulated_on_cpu(self):
        import native as n
        from r17_device import DeviceEngine
        for mode in ("GPU", "BOTH"):
            v=n.Vocab(n.SPECIAL+n.BYTES)
            ids,weights=n.RelationGraph(v).compile()
            m=n.Native(v,ids,weights,dim=8,hidden=8)
            e=DeviceEngine(m,mode,_test_cpu=True)
            x=np.array(v.encode("a"),np.int32).reshape(1,1)
            y=np.array(v.encode("b"),np.int32).reshape(1,1)
            frame=np.zeros((1,1,n.F),np.float32)
            anchors=n.sb.anchors_for_batch(v,x)
            features=np.array(r.features(r.structure("A→B")),np.float32).reshape(1,1,-1)
            loss=e.train_batch(x,y,np.ones((1,1),np.float32),frame,0.001,anchors,features)
            self.assertTrue(np.isfinite(loss))
            e.sync()
            self.assertGreater(float(np.linalg.norm(m.p["R09_in"])),0.0)

class StubVocab:
    def decode(self, tokens):
        return "C"

if __name__ == "__main__":
    unittest.main()
