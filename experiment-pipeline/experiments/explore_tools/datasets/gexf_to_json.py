"""Gephi 配布の GEXF（zip）を evaluate.py 形式の JSON にする（ノード座標は GEXF のレイアウトのまま）。
自己ループを除き、無向として重複エッジを 1 本にまとめる（reports/14 と同じ扱い）。
    python experiments/explore_tools/datasets/gexf_to_json.py <in.gexf.zip> <out.json>
"""
import json, sys, zipfile
import xml.etree.ElementTree as ET


def ln(t):
    return t.rsplit('}', 1)[-1]


def main():
    src, out = sys.argv[1], sys.argv[2]
    z = zipfile.ZipFile(src)
    root = ET.fromstring(z.read(z.namelist()[0]))
    nodes, seen, edges = [], set(), []
    for el in root.iter():
        if ln(el.tag) == 'node':
            for c in el.iter():
                if ln(c.tag) == 'position':
                    nodes.append({"id": el.get('id'), "x": float(c.get('x')), "y": float(c.get('y'))})
                    break
        elif ln(el.tag) == 'edge':
            a, b = el.get('source'), el.get('target')
            k = tuple(sorted((a, b)))
            if a != b and k not in seen:
                seen.add(k); edges.append({"source": a, "target": b})
    json.dump({"nodes": nodes, "edges": edges}, open(out, 'w'))
    print(f"{out}: {len(nodes)} nodes, {len(edges)} edges")


if __name__ == '__main__':
    main()
