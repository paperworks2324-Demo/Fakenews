"""Rebuild clean train/val/test folders from dataset/raw (replaces the corrupted processed/, train/, test/ folders).
Uses the patient-level split in split.json, so it matches the published model exactly.
Usage: python make_clean_dataset.py <project_folder>  ->  <project_folder>/dataset/clean/{train,val,test}/{real,fake}"""
import sys, os, json, shutil
here = os.path.dirname(os.path.abspath(__file__)); proj = sys.argv[1]
raw = os.path.join(proj, "dataset", "raw"); out = os.path.join(proj, "dataset", "clean")
split = json.load(open(os.path.join(here, "split.json")))
for s, items in split.items():
    for rel, label in items:
        dst = os.path.join(out, s, "fake" if label == 1 else "real"); os.makedirs(dst, exist_ok=True)
        shutil.copy2(os.path.join(raw, rel), dst)   # copied byte-for-byte: no re-encoding, no uint8 overflow
    print(s, len(items), "images")
print("Clean dataset written to", out)
