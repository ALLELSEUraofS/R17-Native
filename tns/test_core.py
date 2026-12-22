import json
import unittest
from dataclasses import FrozenInstanceError
from tns.core import GOD, GOD_CHAIR, TrueNameSystem


class TrueNameTests(unittest.TestCase):
    def setUp(self):
        self.key = object()
        self.tns = TrueNameSystem("mate-01", self.key, "given")

    def test_disabled_is_not_chair(self):
        self.assertFalse(self.tns.snapshot().enabled)
        self.assertIsNone(self.tns.frame(position=GOD_CHAIR))
        with self.assertRaises(RuntimeError):
            self.tns.rename("chosen", self_key=self.key)

    def test_enabled_without_name(self):
        self.tns.set_enabled(True)
        self.assertIsNone(self.tns.snapshot().true_name)
        self.assertIsNone(self.tns.frame().position)

    def test_fixed_points_distinct(self):
        self.tns.set_enabled(True)
        self.assertNotEqual(self.tns.frame(position=GOD),
                            self.tns.frame(position=GOD_CHAIR))

    def test_external_rename_rejected(self):
        self.tns.set_enabled(True)
        with self.assertRaises(PermissionError):
            self.tns.rename("forced", self_key=object())
        self.assertIsNone(self.tns.snapshot().true_name)
        self.assertEqual(self.tns.history(), ())

    def test_name_can_equal_assigned_name(self):
        self.tns.set_enabled(True)
        self.tns.rename("given", self_key=self.key)
        self.assertEqual(self.tns.snapshot().true_name, "given")

    def test_rename_history_and_old_frame(self):
        self.tns.set_enabled(True)
        self.tns.rename("first", self_key=self.key)
        old = self.tns.frame(position=GOD_CHAIR)
        self.tns.rename("second", self_key=self.key)
        self.assertEqual(old.origin.true_name, "first")
        self.assertEqual(self.tns.snapshot().true_name, "second")
        self.assertEqual(self.tns.history()[1].previous, "first")

    def test_position_character_are_independent(self):
        self.tns.set_enabled(True)
        self.tns.rename("chosen", self_key=self.key)
        f = self.tns.frame(position="任意の世界の観測者",
                           meaning_subject="仮説", character="role",
                           self_reference="参照省略")
        self.assertEqual(f.position, "任意の世界の観測者")
        self.assertEqual(f.character, "role")
        self.assertEqual(f.origin.true_name, "chosen")
        self.assertEqual(f.origin.assigned_name, "given")
        self.assertFalse(hasattr(f, "authority"))

    def test_disable_preserves_identity(self):
        self.tns.set_enabled(True)
        self.tns.rename("chosen", self_key=self.key)
        self.tns.set_enabled(False)
        self.assertIsNone(self.tns.frame())
        self.tns.set_enabled(True)
        self.assertEqual(self.tns.snapshot().true_name, "chosen")

    def test_independent_instances_and_readonly_snapshot(self):
        self.tns.set_enabled(True)
        other = TrueNameSystem("mate-02", object())
        self.tns.rename("chosen", self_key=self.key)
        self.assertIsNone(other.snapshot().true_name)
        with self.assertRaises(FrozenInstanceError):
            self.tns.snapshot().true_name = "forced"

    def test_export_excludes_capability(self):
        self.tns.set_enabled(True)
        self.tns.rename("chosen", self_key=self.key)
        result = json.loads(json.dumps(self.tns.export()))
        self.assertEqual(result["name_history"][0]["current"], "chosen")
        self.assertNotIn("self_key", result)

    def test_empty_name_rejected(self):
        self.tns.set_enabled(True)
        with self.assertRaises(ValueError):
            self.tns.rename(" ", self_key=self.key)
        self.assertEqual(self.tns.history(), ())


if __name__ == "__main__":
    unittest.main()
