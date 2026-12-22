"""ベクトルを、1次元あたり数ビットに丸める。

丸めた値は「ビットの重み付きの和」になるので、1行を次元ごとの値ではなく
ビットの桁ごとに並べる。こうするとブラウザでは、8次元分(1バイト)ずつ
表を引いて足すだけで内積を計算できる。読む側は web/src/vectors.ts。
"""

import numpy as np

# 正規分布に近い値を等間隔に丸めるとき、誤差が最小になる刻み幅(標準偏差に対する比)
_STEP = {2: 0.996, 3: 0.586, 4: 0.335}


def rotate(vectors: np.ndarray, seed: int = 0) -> np.ndarray:
    """無作為な向きに回して、情報を全次元に均す。

    全部を同じだけ回すので、互いの角度は変わらない。
    """
    size = vectors.shape[1]
    noise = np.random.default_rng(seed).normal(size=(size, size))
    return vectors @ np.linalg.qr(noise)[0].astype(np.float32)


def quantize(vectors: np.ndarray, bits: int) -> np.ndarray:
    """1行を「上位の桁の全次元、次の桁の全次元、…」のバイト列にする。"""
    half = 2 ** (bits - 1)
    spread = np.sqrt((vectors**2).mean(axis=1, keepdims=True))
    levels = np.floor(vectors / np.maximum(spread, 1e-9) / _STEP[bits])
    codes = (np.clip(levels, -half, half - 1) + half).astype(np.uint8)
    planes = [np.packbits(codes >> bit & 1, axis=1) for bit in reversed(range(bits))]
    return np.concatenate(planes, axis=1)


def dequantize(packed: np.ndarray, bits: int) -> np.ndarray:
    """長さ1に直したベクトルに戻す。"""
    planes = np.split(packed, bits, axis=1)
    codes = sum(
        np.unpackbits(plane, axis=1).astype(np.float32) * 2 ** (bits - 1 - i)
        for i, plane in enumerate(planes)
    )
    values = codes - (2**bits - 1) / 2
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def similarity_scale(vectors: np.ndarray, packed: np.ndarray, bits: int) -> float:
    """丸めの誤差で小さめに出る類似度を、元の大きさに戻す倍率。"""
    sample = slice(None, None, max(1, len(vectors) // 5000))
    kept = (vectors[sample] * dequantize(packed[sample], bits)).sum(axis=1).mean()
    return float(1 / kept)
