"""Exercise the actual Native Bridge.observe method in isolation.
This avoids loading GPU dependencies; it is not a full model training test.
"""
import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


class DummyMate:
    def run(self,text):
        return {"input":{"candidates":[{"source":"A","target":"B","relation":"observe"}]}}
    def cce_view(self):
        return [{"source":"A","target":"B","relation":"other"}]


class NativeBridgeTests(unittest.TestCase):
    def test_optional_mode_no_legacy_hint_call(self):
        path=Path(__file__).resolve().parents[1]/"native.py"
        astroot=ast.parse(path.read_text())
        cls=next(n for n in astroot.body if isinstance(n,ast.ClassDef) and n.name=="Bridge")
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="observe")
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            scope={"STATE":root,"json":json,"hashlib":hashlib,"sys":sys}
            exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),scope)
            class Dummy:
                arrow_v30=True
                mate=DummyMate()
                def frame(self,p,affinity,dialogue):
                    return (p,affinity,dialogue)
                def links(self,*args):
                    raise AssertionError("lossy hints must not run in V30")
            bridge=Dummy()
            frame,links=scope["observe"](bridge,"A→(B→C)",1.0,1.0)
            self.assertEqual(links,[])
            self.assertIsNotNone(frame[0])
            packet=json.loads((root/"arrow-v30.jsonl").read_text())
            self.assertEqual(len(packet["graph"]["arrows"]),2)
            self.assertEqual(packet["document"]["raw"],"A→(B→C)")
            self.assertTrue((root/"bridge.jsonl").exists())
            bridge.arrow_v30=False
            bridge.links=lambda packet,channel:[(channel,"A","B")]
            _,links=scope["observe"](bridge,"A→B")
            self.assertEqual(links,[(5,"A","B"),(6,"A","B")])
            self.assertEqual(len((root/"arrow-v30.jsonl").read_text().splitlines()),1)


if __name__=="__main__":
    unittest.main()
