"""二次元の地図で、各候補を中心から見てどの方向に置くかを決める。

距離はスコアで決まるので、ここで選べるのは方向だけ。
互いに似た候補が隣り合うように円周上の順番を決め、似ていない境目は広く空ける。
"""

import numpy as np

# 隣同士がまったく似ていないとき、よく似たときの何倍広く空けるか
_WIDEST_GAP = 4.0


def circular_order(similarity: np.ndarray) -> list[int]:
    """隣同士の類似度の合計が大きくなる、円周上の順番を返す。"""
    n = len(similarity)
    if n <= 3:
        return list(range(n))

    # 似ている組から順に鎖をつなぎ、最後に1本の順番にする
    chains = [[i] for i in range(n)]
    while len(chains) > 1:
        best = None
        for a in range(len(chains)):
            for b in range(a + 1, len(chains)):
                score = similarity[np.ix_(chains[a], chains[b])].mean()
                if best is None or score > best[0]:
                    best = (score, a, b)
        _, a, b = best
        right = chains.pop(b)
        left = chains[a]
        # つなぎ目が一番似るように、それぞれの向きを選ぶ
        chains[a] = max(
            (x + y for x in (left, left[::-1]) for y in (right, right[::-1])),
            key=lambda c: similarity[c[len(left) - 1], c[len(left)]],
        )
    return _untangle(chains[0], similarity)


def _untangle(order: list[int], similarity: np.ndarray) -> list[int]:
    """区間を裏返すと良くなる場所がなくなるまで直す(2-opt法)。"""
    n = len(order)
    s = similarity.tolist()
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n if i else n - 1):
                a, b, c, d = order[i], order[i + 1], order[j], order[(j + 1) % n]
                if s[a][c] + s[b][d] > s[a][b] + s[c][d] + 1e-6:
                    order[i + 1 : j + 1] = order[i + 1 : j + 1][::-1]
                    improved = True
    return order


def directions(vectors: np.ndarray, center: np.ndarray) -> np.ndarray:
    """各候補の方向を、真上を0とした時計回りの角度(0以上1未満、1で一周)で返す。

    vectors と center は長さ1のベクトル。
    """
    n = len(vectors)
    if n == 0:
        return np.zeros(0)
    # 入力語に似ている分は全候補に共通なので、除いてから互いを比べる
    rest = vectors - np.outer(vectors @ center, center)
    rest /= np.maximum(np.linalg.norm(rest, axis=1, keepdims=True), 1e-9)
    similarity = rest @ rest.T

    order = circular_order(similarity)
    after = np.array([similarity[order[i], order[(i + 1) % n]] for i in range(n)])
    # 類似度0.4以上は最小の間隔、0以下は最大の間隔にする
    gaps = 1 + (_WIDEST_GAP - 1) * np.clip(1 - after / 0.4, 0, 1)

    # 一番大きな境目が真上に来るように始点を選ぶ
    start = (int(gaps.argmax()) + 1) % n
    order = order[start:] + order[:start]
    gaps = np.roll(gaps, -start)
    ends = np.cumsum(gaps)
    result = np.empty(n)
    result[order] = (ends - gaps + gaps[-1] / 2) / ends[-1]
    return result
