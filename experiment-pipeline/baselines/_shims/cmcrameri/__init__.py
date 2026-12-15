"""公式 EPB/S-EPB が import する cmcrameri の代役。色付け（描画）でしか使わない。"""
from types import SimpleNamespace

from matplotlib import cm as _mcm

cm = SimpleNamespace(romaO=_mcm.get_cmap("twilight"))
