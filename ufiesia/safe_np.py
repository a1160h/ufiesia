# safe_np.py (generated from pyaino)
from ufiesia.Config import *

import numpy as _numpy

if np.__name__ == "cupy":
    from functools import lru_cache
    _cupy = np
    _cupy_asarray = np.asarray
    try:
        import cupyx as _cupyx
    except ImportError:
        _cupyx = None

    @lru_cache(maxsize=2)
    def _bf16_add_kernels(bf16_input):
        """BF16値はビット列のまま受け渡す。他の型は加算時に1要素ずつ変換する。"""
        from pathlib import Path
        options = ['--std=c++17']
        root = _cupy.cuda.get_cuda_path()
        if root:
            inc = Path(root) / 'include'
            for path in (inc, inc / 'cccl'):
                if path.is_dir():
                    options.append('-I' + str(path))

        read = ('__ushort_as_bfloat16(src[i])' if bf16_input
                else '__float2bfloat16((float)src[i])')
        settings = dict(preamble='#include <cuda_bf16.h>',
                        options=tuple(options), reduce_dims=False)
        basic = _cupy.ElementwiseKernel(
            'raw T src', 'raw uint16 dst',
            f'__nv_bfloat16 v = {read};' + r"""
            dst[i] = __bfloat16_as_ushort(__hadd(__ushort_as_bfloat16(dst[i]), v));
            """, 'pyaino_bf16_basic', **settings)
        scatter = _cupy.ElementwiseKernel(
            'raw I idx, raw T src, int64 rows, int64 width', 'raw uint16 dst',
            f'__nv_bfloat16 v = {read};' + r"""
            const long long k = (long long)i;
            long long row = (long long)idx[k / width] % rows;
            if (row < 0) row += rows;
            const long long pos = row * width + k % width;
            atomicAdd(reinterpret_cast<__nv_bfloat16*>(&dst[pos]), v);
            """, 'pyaino_bf16_scatter', **settings)
        return basic, scatter

    def add_at(a, slices, value):
        """重複添字を含む加算。BF16の加算先は同じ記憶領域のまま更新する。"""
        from builtins import all
        from math import prod
        cp = _cupy
        bf16 = _numpy.dtype(Config.dtype).name == 'bfloat16'
        if not bf16 or a.dtype.name != 'bfloat16':
            if hasattr(cp.add, 'at'):
                return cp.add.at(a, slices, value)
            if hasattr(_cupyx, 'scatter_add'):
                return _cupyx.scatter_add(a, slices, value)
            raise NotImplementedError('CuPy requires add.at or cupyx.scatter_add')

        # CuPy 13.3 でも BF16 を転送できるよう、型変換せずにビット列を渡す。
        dst = a.view(cp.uint16)
        if not isinstance(value, cp.ndarray):
            value = _numpy.asarray(value)
        bf16_input = value.dtype.name == 'bfloat16'
        if bf16_input:
            value = value.view(_numpy.uint16)
        elif value.dtype.kind not in 'biuf':
            raise TypeError('BF16 add_at requires real values')
        if not isinstance(value, cp.ndarray):
            value = _cupy_asarray(value)
        if cp.may_share_memory(dst, value):
            value = value.copy()
        add_basic, add_scatter = _bf16_add_kernels(bf16_input)

        # 基本添字はビューを作り、整数配列とマスクは後で加算先を指定する。
        def normalize(s):
            if s is None or s is Ellipsis or isinstance(s, slice):
                return s
            if isinstance(s, (int, _numpy.integer)) and not isinstance(s, (bool, _numpy.bool_)):
                return int(s)
            if isinstance(s, (tuple, list)) and not len(s):
                return _cupy_asarray(s, dtype=cp.int32)
            s = _cupy_asarray(s)
            if s.dtype.kind not in 'biu' or s.dtype == cp.uint64:
                raise TypeError('expected mask or integer index up to signed 64 bits')
            return s

        if not isinstance(slices, tuple):
            slices = (slices,)
        key = tuple(normalize(s) for s in slices)
        arrays = [s for s in key if isinstance(s, cp.ndarray)]
        if not arrays:
            dst = dst[key]
            src = cp.broadcast_to(value, dst.shape)
            if dst.size:
                add_basic(src, dst, size=dst.size)
            return

        # 整数配列だけなら、対象軸はすでに先頭に並んでいる。
        if len(arrays) == len(key) and all(s.dtype.kind != 'b' for s in arrays):
            if len(key) > dst.ndim:
                raise IndexError("invalid key")
            indices, n_axes, start = key, len(key), 0
        else:
            dst, indices, n_axes, start = _prepare_scatter_view(dst, key, len(arrays))

        # 対象軸を行番号、残りの軸を1行の幅として扱う。
        dims, tail = dst.shape[:n_axes], dst.shape[n_axes:]
        rows, width = prod(dims), prod(tail)
        if rows == 0:
            if prod(_numpy.broadcast_shapes(*(s.shape for s in indices))) == 0:
                return
            raise IndexError('index into empty axis')

        if len(indices) == 1:
            idx = indices[0]
        else:
            idx = cp.ravel_multi_index(indices, dims, mode='wrap')

        # 順伝播の出力形状に合わせてから、加算先と同じ軸順にする。
        shape = tail[:start] + idx.shape + tail[start:]
        src = cp.broadcast_to(value, shape)
        if start and idx.ndim:
            axes = tuple(range(start, start + idx.ndim))
            src = cp.moveaxis(src, axes, tuple(range(idx.ndim)))
        if src.size:
            add_scatter(idx, src, _numpy.int64(rows), _numpy.int64(width), dst, size=src.size)

    def _prepare_scatter_view(dst, key, array_count):
        """基本添字でビューを作り、そのビュー上で加算対象の軸を先頭に集める。"""
        cp = _cupy

        # 整数も連続性の判定に含める。幅が 0 の ... も添字群を分ける。
        positions = [i for i, s in enumerate(key) if isinstance(s, (int, cp.ndarray))]
        adjacent = positions[-1] - positions[0] + 1 == len(positions)

        # basic はビューを作る添字。layout は各軸に対応する配列添字を記録する。
        basic, layout = [], []
        ellipsis_at = None
        for s in key:
            if isinstance(s, cp.ndarray):
                n = s.ndim if s.dtype.kind == 'b' else 1
                if n == 0:
                    basic.append(None)  # 0次元マスクには長さ1の軸を用意する。
                else:
                    basic.extend([slice(None)] * n)
                layout.append(s)
                if n > 1:
                    layout.extend([None] * (n - 1))
                continue

            basic.append(s)
            if s is Ellipsis:
                ellipsis_at = len(layout)
            elif not isinstance(s, int):
                layout.append(None)

        dst = dst[tuple(basic)]
        if ellipsis_at is not None:
            gap = dst.ndim - len(layout)
            layout[ellipsis_at:ellipsis_at] = [None] * gap

        # ここからはビューの軸番号だけでマスクの形状と加算位置が決まる。
        axes, indices = [], []
        for axis, s in enumerate(layout):
            if s is None:
                continue
            if s.dtype.kind != 'b':
                axes.append(axis)
                indices.append(s)
                continue

            mask = s if s.ndim else s.reshape(1)
            stop = axis + mask.ndim
            if mask.shape != dst.shape[axis:stop]:
                raise IndexError('boolean mask shape mismatch')
            axes.extend(range(axis, stop))
            if array_count == 1:
                indices.append(cp.flatnonzero(mask))
            else:
                indices.extend(cp.nonzero(mask))

        front = tuple(range(len(axes)))
        if tuple(axes) != front:
            dst = cp.moveaxis(dst, tuple(axes), front)
        start = axes[0] if adjacent else 0
        return dst, tuple(indices), len(axes), start

else:
    add_at = _numpy.add.at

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
