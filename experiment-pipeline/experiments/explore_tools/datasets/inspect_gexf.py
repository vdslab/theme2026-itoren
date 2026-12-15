import sys, zipfile, networkx as nx
import xml.etree.ElementTree as ET
def ln(t): return t.rsplit('}', 1)[-1]
for f in sys.argv[1:]:
    z = zipfile.ZipFile(f); data = z.read(z.namelist()[0])
    root = ET.fromstring(data)
    pos = {}; nodes = []; edges = []
    for el in root.iter():
        if ln(el.tag) == 'node':
            nid = el.get('id'); nodes.append(nid)
            for c in el.iter():
                if ln(c.tag) == 'position' and c.get('x') is not None:
                    pos[nid] = (float(c.get('x')), float(c.get('y')))
        elif ln(el.tag) == 'edge':
            edges.append((el.get('source'), el.get('target')))
    U = nx.Graph(); U.add_nodes_from(nodes); U.add_edges_from((u, v) for u, v in edges if u != v)
    cc = max(nx.connected_components(U), key=len)
    comms = nx.community.louvain_communities(U, seed=0)
    print(f"{f.split('/')[-1]:28s} nodes {U.number_of_nodes():5d} edges {U.number_of_edges():6d} "
          f"pos {len(pos)}/{len(nodes)} largestCC {len(cc):5d} modularity {nx.community.modularity(U, comms):.2f} comms {len(comms)}")
