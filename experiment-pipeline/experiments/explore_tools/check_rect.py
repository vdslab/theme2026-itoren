# 長方形の外を回る経路が、見つけた経路より速くなりえないかを確かめる
# 下界: n>=1 なので時間>=長さ。外に出る経路の長さ >= 端点を辺で折り返した距離（＋大域グリッドの縁も）
import sys, json, math, numpy as np
sys.path.insert(0, '.')
from gravity_lens_eb import load_dataset
from fermat_grid_eb import layout_scale, kernel
from evaluate import WINDOW_SIZE
ds, edges_path, rg_rel, eps_rel, scr_rel, mrel, mmin = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:8])
_, pos, src, tgt = load_dataset(ds)
d = layout_scale(pos); m = rg_rel*d; eps = eps_rel*d; R = scr_rel*d
E = json.load(open(edges_path))
E = E['edges'] if isinstance(E, dict) and 'edges' in E else E
pad = 0.15*WINDOW_SIZE; glo, ghi = -pad, WINDOW_SIZE+pad
def ntime(P, s, t):
    # 経路を細かく取り直して n_st を正確な式で積分
    P = np.asarray(P, float); seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)]); L = cum[-1]
    k = max(400, int(L/(0.05*d)))
    u = np.linspace(0, L, k); X = np.interp(u, cum, P[:,0]); Y = np.interp(u, cum, P[:,1])
    n = np.ones(k)
    lo = np.array([X.min(), Y.min()])-40*R; hi = np.array([X.max(), Y.max()])+40*R
    near = np.where(np.all((pos>=lo)&(pos<=hi), axis=1))[0]
    near = near[(near!=s)&(near!=t)]
    for i in near:
        dx = X-pos[i,0]; dy = Y-pos[i,1]
        n += m*kernel(dx*dx+dy*dy, eps, R)
    return np.trapz(n, u), L
def bound(ps, pt):
    L = np.linalg.norm(pt-ps); mg = max(mrel*L, mmin*d)
    lo = np.maximum(np.minimum(ps, pt)-mg, glo); hi = np.minimum(np.maximum(ps, pt)+mg, ghi)
    b = []
    for ax in (0, 1):
        for wall in (lo[ax], hi[ax]):
            q = pt.copy(); q[ax] = 2*wall-q[ax]; b.append(np.linalg.norm(q-ps))
    return min(b)
bad = []; ratio = []
for j, P in enumerate(E):
    s, t = src[j], tgt[j]; ps, pt = pos[s], pos[t]
    T, L = ntime(P, s, t); B = bound(ps, pt); ratio.append(T/B)
    if T > B: bad.append(j)
ratio = np.array(ratio)
print(f"{ds}: edges={len(E)}  T>bound(=外を回る経路が速い可能性あり): {len(bad)} ({100*len(bad)/len(E):.2f}%)  max T/bound={ratio.max():.3f}  median={np.median(ratio):.3f}")
