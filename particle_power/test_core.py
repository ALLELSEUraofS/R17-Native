import json
import unittest
from arrow.core import ArrowSystem, Ref
from particle_power.core import ParticlePower


class ParticleTests(unittest.TestCase):
    def setUp(self):
        self.g = ArrowSystem()
        self.g.enabled = True
        self.a = self.g.add(Ref("subject", "A"), Ref("concept", "book"), relation="read")
        self.p = ParticlePower(self.g)

    def observe(self, **kw):
        return self.p.observe(**dict(language="ja", text="私は本を読む",
                                     provenance="test", arrow=self.a, **kw))

    def test_disabled(self):
        with self.assertRaises(RuntimeError):
            self.observe(span=(1, 2))

    def test_cross_language(self):
        self.p.enabled = True
        ja = self.observe(span=(3, 4), function="object-marker")
        en = self.p.observe(language="en", text="I read a book", span=(7, 8),
                            provenance="test", arrow=self.a, function="article")
        self.assertEqual(ja.surface, "を")
        self.assertEqual(en.surface, "a")
        self.assertEqual(self.p.candidates(arrow=self.a), (ja, en))
        self.assertEqual(self.p.candidates(surface="を"), (ja,))
        json.dumps(self.p.export())

    def test_unknown_zero_and_span(self):
        self.p.enabled = True
        x = self.observe(span=None)
        y = self.observe(span=(0, 0))
        self.assertIsNone(x.surface)
        self.assertEqual(y.surface, "")
        with self.assertRaises(ValueError):
            self.observe(span=(1, 99))

    def test_conflict_preserved(self):
        self.p.enabled = True
        x = self.observe(span=(1, 2))
        self.p.evidence(x.id, source="one", verdict="support")
        self.p.evidence(x.id, source="two", verdict="oppose")
        self.assertEqual(len(self.p.export()["evidence"]), 2)

    def test_independent_unknown_language(self):
        p = ParticlePower()
        p.enabled = True
        x = p.observe(language="enoch", text="OD", provenance="test", span=(0, 2))
        self.assertIsNone(x.arrow)
        self.assertEqual(x.surface, "OD")

    def test_no_mutation_of_arrow(self):
        self.p.enabled = True
        before = self.g.export()
        self.observe(span=(1, 2))
        self.assertEqual(before, self.g.export())


if __name__ == "__main__":
    unittest.main()
