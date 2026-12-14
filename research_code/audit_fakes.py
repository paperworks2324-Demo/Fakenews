"""Audit how each fake image in dataset/raw was produced by comparing it with the real image of the same file name.
Usage: python audit_fakes.py <project_folder>   ->  writes fake_categories.json"""
import sys, os, json, collections
import numpy as np
from PIL import Image
raw = os.path.join(sys.argv[1], "dataset", "raw"); R = set(os.listdir(os.path.join(raw, "real"))); cat = {}
for f in sorted(os.listdir(os.path.join(raw, "fake"))):
    b = np.asarray(Image.open(os.path.join(raw, "fake", f)).convert("L")).astype(int)
    rgb = np.asarray(Image.open(os.path.join(raw, "fake", f)).convert("RGB")).astype(int)
    colour = np.abs(rgb[..., 0] - rgb[..., 1]).mean() > 1
    if f not in R: cat[f] = "no-real-pair"; continue
    a = np.asarray(Image.open(os.path.join(raw, "real", f)).convert("L")).astype(int)
    if a.shape != b.shape: c = "resized"
    elif (a == b).all(): c = "IDENTICAL to real"
    elif (a[:, ::-1] == b).all(): c = "mirror LR"
    elif (a[::-1] == b).all(): c = "mirror UD"
    elif any((np.rot90(a, k) == b).all() for k in (1, 2, 3)): c = "rotation 90/180/270"
    elif np.array_equal(np.sort(a.ravel()), np.sort(b.ravel())): c = "other pixel rearrangement"
    else:
        d = (np.abs(a - b) > 10).mean(); hf = np.abs(np.diff(b, axis=1)).mean()
        c = "colour/noise artefacts" if (colour or hf > 8) else ("local edit (<5% pixels)" if d < 0.05 else "global intensity/texture change")
    cat[f] = c
json.dump(cat, open("fake_categories.json", "w"), indent=0)
for k, v in collections.Counter(cat.values()).most_common(): print(f"{v:5d}  {k}")
