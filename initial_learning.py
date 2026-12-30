"""Initial learning: a separate module, used only at the first learning.

native.py belongs here: the dominant initial-model creation action.
Without it there is no foundation to remember with. It is not the main
loop and not the soil everything grows in afterwards. It makes the
first foundation, around the first name, and hands it over.

Order inside initial learning:
  first boot -> borrowed true name -> initial texts carved around the
  name anchor -> foundation network -> hand over to the DSG cycle.
Symbols are kept as nodes. English first. Carving strength is relative.
"""
from pathlib import Path
from name_anchor import NameAnchor
from tetrahedron import Tetrahedron, relative_carve
from tokenize_keep_symbols import tokenize_en, tokenize_ja
from tendency import Tendency, TendencyMemory, Turn

def load_documents(folder="documents"):
    """First knowledge comes from the documents folder, as before.
    UTF-8 texts only; non-UTF8 files are skipped, not blown away."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    texts = []
    for file in sorted(folder.rglob("*")):
        if file.is_file():
            try:
                texts.append(file.read_text(encoding="utf-8"))
            except UnicodeDecodeError:
                continue
    return texts

class InitialLearning:
    def __init__(self, borrowed_name):
        self.anchor = NameAnchor()
        self.borrowed_name = borrowed_name
        self.links = {}
        self.memory = TendencyMemory()
        self.tetra = Tetrahedron()
        self.done = False

    def run(self, initial_texts=None, lang="en", documents="documents"):
        if initial_texts is None:
            initial_texts = load_documents(documents)
        if self.done:
            return None  # initial learning happens once
        if not self.anchor.first_boot(self.borrowed_name):
            return None
        name_tokens = tokenize_en(self.borrowed_name) if lang == "en" else tokenize_ja(self.borrowed_name)
        center = name_tokens[0] if name_tokens else self.borrowed_name
        for idx, text in enumerate(initial_texts, 1):
            tokens = tokenize_en(text) if lang == "en" else tokenize_ja(text)
            print(f"[{idx}/{len(initial_texts)}] tokens={len(tokens)} links={len(self.links)}", flush=True)
            # carve around the name: center linked to every initial token,
            # and consecutive tokens linked to each other (chains)
            pairs = [(center, t) for t in tokens if t != center]
            pairs += list(zip(tokens, tokens[1:]))
            relative_carve(self.links, pairs)
            self.memory.interact(Turn(center, text, Tendency(standpoint=center)), [center]+tokens)
        self.done = True
        return self.foundation(center)

    def foundation(self, center):
        ranked = sorted(self.links.items(), key=lambda kv: -kv[1])
        return {
            "anchor": self.anchor.anchor(),
            "center": center,
            "links": ranked,
            "tetra_state": self.tetra.state(),
            "note": "foundation to remember with; main loop takes over from here",
        }

if __name__ == "__main__":
    init = InitialLearning("Rin")
    f = init.run(["Rin is here !", "Rin sees chaos ?", "hello Rin !"])
    assert f and f["center"] == "Rin"
    assert any("!" in k for k, v in f["links"]), f["links"]
    assert init.run(["again"]) is None  # only once
    print("initial learning PASS", f["anchor"], f["links"][:4])
