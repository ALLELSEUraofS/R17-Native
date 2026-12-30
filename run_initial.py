"""Run initial learning: specify the first name, put source files in
documents/, register Name Entry, carve the foundation, save it.
Usage:
  python3 run_initial.py --name Rin --documents documents --lang en
"""
import argparse, json
from pathlib import Path
from initial_learning import InitialLearning, load_documents
from name_entry import NameEntry

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="borrowed true name for initial learning")
    p.add_argument("--documents", default="documents")
    p.add_argument("--lang", default="en", choices=["en", "ja"])
    p.add_argument("--out", default="state/foundation.json")
    args = p.parse_args()
    texts = load_documents(args.documents)
    if not texts:
        print(f"no source files in {args.documents}/ - put UTF-8 texts there first")
        return 1
    entry = NameEntry(args.name)
    entry.register(args.name, "name")
    entry.register_symbols()
    if args.lang == "en":
        entry.register_prepositions()
    else:
        entry.register_particles()
    foundation = InitialLearning(args.name).run(texts, lang=args.lang)
    result = {"name_entry": entry.finish_foundation(), "foundation": foundation}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("initial learning done:", args.name, "documents:", len(texts), "saved:", out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
