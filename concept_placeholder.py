"""Provisional placeholder for an unknown concept. Not a formal adoption.

The place for a concept is secured first, because something should be
there even though it does not exist yet. Near names are coined and
moved closer over time by small changes. Every placeholder
carries formal=False until a subject explicitly resolves it. Existing
words can also be marked as possibly shifted, without renaming them.
"""

_SUFFIXES = ("ing", "ed", "er", "ness", "ly", "s")

def near_names(base):
    """Coin near names by small changes, a few characters at a time."""
    names = []
    for suf in _SUFFIXES:
        cand = base + suf
        if cand != base and cand not in names:
            names.append(cand)
    if base.endswith("e") and len(base) > 2:
        names.insert(0, base[:-1] + "ing")
    if len(base) > 3:
        names.append(base[:-1] + "ing")
        names.append(base + base[-1] + "ing")
    return names

class PlaceholderBook:
    def __init__(self, saved=None):
        self.items = {}
        self.counter = 0
        for item in (saved or []):
            self.items[item["id"]] = item
            n = int(item["id"][1:]) if item["id"][1:].isdigit() else 0
            self.counter = max(self.counter, n)

    def place(self, base, context="", path=None):
        """Secure a place for an unknown concept with a provisional name.
        Same notation arriving by a different path/direction is a
        different provisional concept; the board match history (path)
        is what separates them, kept during the conversation."""
        for item in self.items.values():
            if item["base"] == base and item["status"] == "provisional":
                if path is None or item.get("path") == path:
                    return item
                # same word, different direction: mark shifted, keep both
                item["shifted_mark"] = True
                break
        self.counter += 1
        item = {
            "id": f"X{self.counter}",
            "base": base,
            "name": base,
            "near_names": near_names(base),
            "context": context,
            "status": "provisional",
            "formal": False,
            "shifted_mark": False,
            "path": path,
            "history": [base],
        }
        self.items[item["id"]] = item
        return item

    def rename_near(self, pid, new_name):
        """Move the provisional name a few characters closer. Still not formal."""
        item = self.items[pid]
        item["history"].append(new_name)
        item["name"] = new_name
        item["near_names"] = near_names(new_name)
        return item

    def mark_shifted(self, word, context="", path=None):
        """Mark an existing word as possibly shifted in meaning.
        The word itself is not renamed; only the mark is recorded."""
        item = self.place(word, context=context, path=path)
        item["shifted_mark"] = True
        return item

    def resolve(self, pid, meaning, by_subject):
        """Formal adoption happens only here, by an explicit subject."""
        item = self.items[pid]
        item.update(status="resolved", formal=True, meaning=meaning,
                    resolved_by=by_subject)
        return item

    def to_list(self):
        return list(self.items.values())

if __name__ == "__main__":
    book = PlaceholderBook()
    x = book.place("Searchbase", context="searching")
    assert x["formal"] is False and x["near_names"]
    print(x["id"], x["name"], x["near_names"][:3], "formal:", x["formal"])
    book.rename_near(x["id"], x["near_names"][0])
    y = book.mark_shifted("競技", context="maybe shifted")
    assert y["shifted_mark"] is True and y["formal"] is False
    print("placeholder self-test PASS", book.to_list())
