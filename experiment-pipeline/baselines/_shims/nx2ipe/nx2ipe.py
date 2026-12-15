"""公式 EPB/S-EPB（OSF t4h6j）が import する nx2ipe の代役。

公式のコードは SplineC を「制御点の入れ物（.points）」としてだけ使い、IpeConverter は
描画（Ipe ファイルの出力）でしか使わない。束ねる計算には関わらないので、最小限で置き換える。
"""


class SplineC:
    def __init__(self, points):
        self.points = list(points)


class IpeConverter:  # 描画専用。呼ばれたら止める
    def __init__(self, *a, **k):
        raise RuntimeError("IpeConverter は使わない（描画専用）")
