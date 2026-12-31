"""Build the five data files used by the experiments.
Usage: python experiments/prepare_data.py RAW_FOLDER data

RAW_FOLDER must contain (see data/README.md for the sources)
  indianpinearray.npy, IPgt.npy   Indian Pines cube (145 x 145 x 200) and labels
  pavia.npy                       Pavia Centre cube (1096 x 715 x 102)
  obj<i>__<angle>.png             the 7,200 COIL-100 images, in any subfolder
The digits come with scikit-learn. The synthetic matrix is part of this repository."""
import csv, os, re, sys
import numpy as np
from PIL import Image
from sklearn.datasets import load_digits

RAW, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)

def write(name, head, labels, X, fmt):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(head)
        for a, x in zip(labels, X): w.writerow([int(i) for i in a]+[fmt % v for v in x])
    print(name, X.shape)

def grid(shape, s):
    r, c = np.meshgrid(np.arange(0, shape[0], s), np.arange(0, shape[1], s), indexing="ij")
    return np.column_stack([r.ravel()+1, c.ravel()+1])

d = load_digits()
write("digits_1797x64.csv", ["label"]+["pixel_%d" % i for i in range(1, 65)], d.target[:, None], d.data, "%d")

ip, gt = (np.load(os.path.join(RAW, f), allow_pickle=False) for f in ("indianpinearray.npy", "IPgt.npy"))
assert ip.shape == (145, 145, 200) and gt.shape == (145, 145)
write("indian_pines_5329x200.csv", ["row", "column", "class"]+["band_%d" % i for i in range(1, 201)],
      np.column_stack([grid(ip.shape, 2), gt[::2, ::2].ravel()]), ip[::2, ::2].reshape(-1, 200), "%d")

pv = np.load(os.path.join(RAW, "pavia.npy"), allow_pickle=False)
assert pv.shape == (1096, 715, 102)
write("pavia_centre_21960x102.csv", ["row", "column"]+["band_%d" % i for i in range(1, 103)], grid(pv.shape, 6), pv[::6, ::6].reshape(-1, 102), "%d")

files = {}
for folder, _, names in os.walk(RAW):
    for n in names:
        m = re.fullmatch(r"obj(\d+)__(\d+)\.png", n)
        if m: files[int(m[1]), int(m[2])] = os.path.join(folder, n)
assert len(files) == 7200, "COIL-100: expected 7,200 images, found %d" % len(files)
X = []
for k in sorted(files):      # gray = 0.299 R + 0.587 G + 0.114 B, then 4 x 4 block averages
    im = np.asarray(Image.open(files[k]).convert("RGB"), float)@np.array([.299, .587, .114])
    X.append(im.reshape(32, 4, 32, 4).mean((1, 3)).ravel())
write("coil100_gray_7200x1024.csv", ["object", "angle_degrees"]+["pixel_%d" % i for i in range(1, 1025)], sorted(files), np.array(X), "%.3f")
