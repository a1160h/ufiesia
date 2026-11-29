# safe_np.py (generated from pyaino)
from ufiesia.Config import *

#### 数値的に安定な演算 ################################################
# safe_npは、NumPy/CuPy間の実装上の差異を吸収するとともに、
# オーバーフローや桁落ちなどの数値演算上の問題を回避するための
# 共通の数値演算を提供する。
# ここでは数値演算のみを定義し、自動微分機構は持たせない。
# 順伝播・逆伝播の定義はFunctionsやActivatorsなどで行う。

def sigmoid(x):
    # expの引数を常に0以下にすることでオーバーフローを防止
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1, e) / (1 + e)


def softplus(x):
    # 数学的に等価な式への変形によりオーバーフローを防止
    # log1pを用いることで微小値に対する計算精度も確保
    return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))

