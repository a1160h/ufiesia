# safe_np.py (generated from pyaino)
from ufiesia.Config import *

#### 数値的に安定な演算 ################################################
# safe_npは、NumPy/CuPy間の実装上の差異を吸収するとともに、
# オーバーフローや桁落ちなどの数値演算上の問題を回避するための
# 共通の数値演算を提供する。
# ここでは数値演算のみを定義し、自動微分機構は持たせない。
# 順伝播・逆伝播の定義はFunctionsやActivatorsなどで行う。

def erf(x):
    """誤差関数。backend の差異を吸収し、浮動小数点入力の dtype を維持する。"""
    x = np.asarray(x)
    dtype = x.dtype
    lowp = dtype.name in ('float16', 'bfloat16')
    v = x.astype('float32') if lowp else x
    if np.__name__ == 'cupy':
        from cupyx.scipy.special import erf as backend_erf
        y = backend_erf(v)
    else:
        try:
            from scipy.special import erf as backend_erf
        except ImportError:
            y = _erf_approx(v)
        else:
            y = backend_erf(v)
    if dtype.kind == 'f' or lowp:
        y = y.astype(dtype, copy=False)
    return y


def _erf_approx(x):
    # Abramowitz–Stegun approximation (SciPy がない NumPy 環境)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p  = 0.3275911
    ax = np.abs(x)
    t = 1.0 / (1.0 + p * ax)
    poly = (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t
    return np.sign(x) * (1.0 - poly * np.exp(-ax * ax))


def sigmoid(x):
    # expの引数を常に0以下にすることでオーバーフローを防止
    # np.whereによる型昇格の対応
    e = np.exp(-np.abs(x))
    y = np.where(x >= 0, 1, e).astype(x.dtype, copy=False)
    return y / (1 + e)

def softplus(x):
    # 数学的に等価な式への変形によりオーバーフローを防止
    # log1pを用いることで微小値に対する計算精度も確保
    return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))

# 有限の疑似無限大（finite pseudo-infinity）
# np.inf では 0 * np.inf が NaN となるため、
# 無限大の代用となる十分に大きな有限値を用いる。
# Config.dtype に応じた値を参照時に動的に返す。

def __getattr__(name):
    if name == 'inf':
        return 1e4 if np.dtype(Config.dtype) == np.dtype('float16') else 1e30
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")




def matmul(x, w):
    if (np.__name__ == 'cupy'
            and x.dtype.name == 'bfloat16'
            and w.dtype.name == 'bfloat16'):

        if x.ndim > 2 and w.ndim == 2:
            y = np.matmul(x.reshape(-1, x.shape[-1]), w)
            return y.reshape(*x.shape[:-1], w.shape[-1])

        if x.ndim > 2 or w.ndim > 2:
            y = np.matmul(x.astype('float32'),
                          w.astype('float32'))
            return y.astype(x.dtype)

    return np.matmul(x, w)
