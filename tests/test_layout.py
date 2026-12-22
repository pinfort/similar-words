import numpy as np

from similar_words.layout import circular_order, directions


def unit(rows):
    rows = np.asarray(rows, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


# 入力語は z 方向。候補は「x に近い組」と「y に近い組」を交互に並べたもの
CENTER = np.array([0, 0, 1], dtype=np.float32)
GROUPS = unit([[1, 0, 1], [0, 1, 1], [1, 0.1, 2], [0.1, 1, 1], [1, 0.2, 1], [0.2, 1, 3]])


def test_similar_words_are_placed_side_by_side():
    order = np.argsort(directions(GROUPS, CENTER)).tolist()
    start = order.index(0)
    around = [i % 2 for i in order[start:] + order[:start]]
    changes = sum(a != b for a, b in zip(around, around[1:] + around[:1]))
    assert changes == 2


def test_gap_between_groups_is_wider_than_inside():
    d = directions(GROUPS, CENTER)
    order = np.argsort(d)
    gaps = np.diff(np.append(d[order], d[order[0]] + 1))
    border = [order[i] % 2 != order[(i + 1) % 6] % 2 for i in range(6)]
    assert gaps[border].min() > gaps[~np.array(border)].max()


def test_directions_fit_in_one_turn():
    rng = np.random.default_rng(0)
    for n in (0, 1, 2, 3, 4, 40):
        d = directions(unit(rng.normal(size=(n, 8))) if n else np.zeros((0, 8)), unit(np.ones(8)))
        assert len(set(d.tolist())) == n
        assert ((d >= 0) & (d < 1)).all()


def test_order_contains_everyone_once():
    s = np.random.default_rng(1).normal(size=(12, 12))
    assert sorted(circular_order(s + s.T)) == list(range(12))
