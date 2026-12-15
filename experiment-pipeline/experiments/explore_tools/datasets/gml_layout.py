import re, sys, zipfile, io, numpy as np, networkx as nx, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
out = sys.argv[1]; files = sys.argv[2:]
fig, axes = plt.subplots(1, len(files), figsize=(5 * len(files), 5))
for ax, f in zip(axes, files):
    z = zipfile.ZipFile(f); txt = z.read([n for n in z.namelist() if n.endswith('.gml')][0]).decode('latin-1')
    U = nx.Graph()
    U.add_nodes_from(int(m) for m in re.findall(r'node\s*\[\s*id\s+(\d+)', txt))
    U.add_edges_from((int(a), int(b)) for a, b in re.findall(r'source\s+(\d+)\s+target\s+(\d+)', txt) if a != b)
    U = U.subgraph(max(nx.connected_components(U), key=len)).copy()
    comms = nx.community.louvain_communities(U, seed=0)
    q = nx.community.modularity(U, comms)
    pos = nx.forceatlas2_layout(U, seed=0, max_iter=300) if hasattr(nx, 'forceatlas2_layout') else nx.spring_layout(U, seed=0)
    P = np.array([pos[n] for n in U.nodes()])
    ax.add_collection(LineCollection([(pos[a], pos[b]) for a, b in U.edges()], lw=0.15, alpha=0.25, colors='#1f4e9a'))
    ax.scatter(P[:, 0], P[:, 1], s=1, c='#c0392b'); ax.set_aspect('equal'); ax.autoscale(); ax.axis('off')
    ax.set_title(f"{f.split('/')[-1].split('.')[0]}: largest CC {U.number_of_nodes()} nodes, {U.number_of_edges()} edges, Q={q:.2f}")
    print(ax.get_title(), 'layout', 'forceatlas2' if hasattr(nx, 'forceatlas2_layout') else 'spring')
fig.tight_layout(); fig.savefig(out, dpi=80)
