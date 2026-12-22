import json
import unittest
from arrow.core import ArrowSystem, Ref
from tns.core import TrueNameSystem


class ArrowTests(unittest.TestCase):
    def setUp(self):
        self.g = ArrowSystem()
        self.a, self.b, self.c = (Ref("concept", x) for x in "ABC")

    def test_disabled(self):
        with self.assertRaises(RuntimeError):
            self.g.add(self.a, self.b)

    def test_direction(self):
        self.g.enabled = True
        a = self.g.add(self.a, self.b)
        b = self.g.add(self.b, self.a)
        self.assertNotEqual(a, b)
        self.assertEqual(self.g.find(source=self.a), (self.g.get(a),))

    def test_nested_group(self):
        self.g.enabled = True
        bc = self.g.add(self.b, self.c)
        abc = self.g.add(self.a, bc)
        group = self.g.group([bc, abc])
        d = self.g.add(group, self.a)
        self.assertEqual(self.g.get(d).source, group)
        self.assertEqual(self.g.get(abc).target, bc)
        json.dumps(self.g.export())

    def test_unknown_and_dangling(self):
        self.g.enabled = True
        x = self.g.add(self.a, self.b)
        self.assertIsNone(self.g.get(x).relation)
        with self.assertRaises(KeyError):
            self.g.add(self.a, Ref("arrow", "missing"))

    def test_observer_and_evidence(self):
        self.g.enabled = True
        x = self.g.add(self.a, self.b, observer=self.c)
        y = self.g.add(self.a, self.b, observer=self.b)
        self.g.evidence(x, source="A", verdict="support")
        self.g.evidence(x, source="B", verdict="oppose")
        self.assertNotEqual(x, y)
        self.assertEqual(len(self.g.export()["evidence"]), 2)

    def test_tns_readonly_and_unknown(self):
        tns = TrueNameSystem("mate", object())
        self.g.enabled = True
        x = self.g.add(self.a, self.b, origin_frame=tns.frame())
        self.assertIsNone(self.g.get(x).origin_frame)
        tns.set_enabled(True)
        frame = tns.frame(meaning_subject="B")
        y = self.g.add(self.a, self.b, origin_frame=frame)
        self.assertEqual(self.g.get(y).origin_frame.meaning_subject, "B")
        self.assertIsNone(tns.snapshot().true_name)
        json.dumps(self.g.export())


if __name__ == "__main__":
    unittest.main()
