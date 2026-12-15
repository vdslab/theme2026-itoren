import sys, zipfile, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
from matplotlib.collections import LineCollection
def ln(t): return t.rsplit('}', 1)[-1]
out = sys.argv[1]; files = sys.argv[2:]
fig, axes = plt.subplots(1, len(files), figsize=(4.5 * len(files), 4.5))
for ax, f in zip(axes, files):
    root = ET.fromstring(zipfile.ZipFile(f).read(zipfile.ZipFile(f).namelist()[0]))
    pos = {}; E = []
    for el in root.iter():
        if ln(el.tag) == 'node':
            for c in el.iter():
                if ln(c.tag) == 'position': pos[el.get('id')] = (float(c.get('x')), float(c.get('y')))
        elif ln(el.tag) == 'edge': E.append((el.get('source'), el.get('target')))
    segs = [(pos[a], pos[b]) for a, b in E if a in pos and b in pos and a != b]
    P = np.array(list(pos.values()))
    ax.add_collection(LineCollection(segs, lw=0.2, alpha=0.3, colors='#1f4e9a'))
    ax.scatter(P[:, 0], P[:, 1], s=1, c='#c0392b'); ax.set_aspect('equal'); ax.autoscale(); ax.axis('off')
    ax.set_title(f.split('/')[-1].split('.')[0])
fig.tight_layout(); fig.savefig(out, dpi=80)
