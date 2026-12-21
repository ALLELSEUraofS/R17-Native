#!/usr/bin/env python3
"""Copy an existing R17 documents/state pair into an empty v0.5 installation."""
import argparse, hashlib, os, shutil, tempfile
from pathlib import Path
os.umask(0o077)
root=Path(__file__).resolve().parent

def digest(p):
    if not p.is_file():
        return None
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def empty_dir(p):
    return p.is_dir() and not p.is_symlink() and not any(
        x.is_symlink() or not x.is_dir() for x in p.rglob("*"))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path,help="existing R17-native-v0.x folder (stop training first)")
    a=ap.parse_args()
    src=a.source.resolve()
    if src==root or src in root.parents or root in src.parents:
        ap.error("source and destination must be separate directories")
    if not (src/"native.py").is_file():
        ap.error("source must be an R17 Native directory")
    names=("documents","state")
    for name in names:
        d=src/name
        if not d.is_dir() or d.is_symlink() or any(p.is_symlink() or not(p.is_file() or p.is_dir()) for p in d.rglob("*")):
            ap.error(f"invalid source {name}: symbolic links/special files not supported")
        if not empty_dir(root/name):
            ap.error(f"destination {name} is not empty; refusing to overwrite")
    if (src/"state/model.tmp").exists():
        ap.error("source model.tmp exists; stop training and finish saving")
    ckpt=src/"state/model.npz"
    before=digest(ckpt)
    with tempfile.TemporaryDirectory(prefix=".r17-import-",dir=root) as tmp:
        tmp=Path(tmp); staged=tmp/"new"; staged.mkdir()
        for name in names:
            shutil.copytree(src/name, staged/name, ignore=shutil.ignore_patterns("model.tmp","__pycache__"))
        if digest(ckpt)!=before or digest(staged/"state/model.npz")!=before or (src/"state/model.tmp").exists():
            ap.error("source checkpoint changed during copy; stop training first")
        if not all(empty_dir(root/name) for name in names):
            ap.error("destination modified during copy")
        moved=[]
        installed=[]
        try:
            for name in names:
                (root/name).rename(tmp/("old-"+name)); moved.append(name)
                (staged/name).rename(root/name); installed.append(name)
        except BaseException:
            for name in reversed(installed):
                (root/name).rename(staged/name)
            for name in reversed(moved):
                (tmp/("old-"+name)).rename(root/name)
            raise
    print("Copied documents and state. Source unchanged:",src)
    print("Checkpoint:", "copied intact" if before else "not present")
    print("Existing v0.4 board parameters are preserved. Older v0.1-v0.3 checkpoints init a zero board readout.")
if __name__=="__main__":
    main()
